#include "Nrf52PwmLedStrip.h"

#ifdef BLINKY_PLATFORM_NRF52840

extern "C" {
#include <nrf_sdm.h>  // sd_softdevice_is_enabled
#include <nrf_soc.h>  // sd_ppi_*: the PPI belongs to the SoftDevice while it's enabled
}
#include "../nrf52840/PresentClock.h"  // armStillInTime(): the hardware start's deadline

static_assert(PWM_COUNT == 4, "nRF52840 MDK: PWM0..PWM3");

namespace {

NRF_PWM_Type* const kPwm[4] = {NRF_PWM0, NRF_PWM1, NRF_PWM2, NRF_PWM3};
const IRQn_Type kPwmIrq[4] = {PWM0_IRQn, PWM1_IRQn, PWM2_IRQn, PWM3_IRQn};

// Encode table: one nibble (MSB first) -> four duty values, as two little-endian words
// (the lower halfword goes out first). 6|0x8000 = T0H, 13|0x8000 = T1H (see the header).
#define BLINKY_H(bit) ((bit) ? 0x800DUL : 0x8006UL)
#define BLINKY_NIB(v) BLINKY_H((v) & 8) | (BLINKY_H((v) & 4) << 16), BLINKY_H((v) & 2) | (BLINKY_H((v) & 1) << 16)
const uint32_t kNibble[32] = {
    BLINKY_NIB(0),  BLINKY_NIB(1),  BLINKY_NIB(2),  BLINKY_NIB(3),
    BLINKY_NIB(4),  BLINKY_NIB(5),  BLINKY_NIB(6),  BLINKY_NIB(7),
    BLINKY_NIB(8),  BLINKY_NIB(9),  BLINKY_NIB(10), BLINKY_NIB(11),
    BLINKY_NIB(12), BLINKY_NIB(13), BLINKY_NIB(14), BLINKY_NIB(15),
};
#undef BLINKY_NIB
#undef BLINKY_H
static_assert(sizeof(kNibble) / sizeof(kNibble[0]) == 32, "nibble table: 16 nibbles x 2 words");

}  // namespace

static_assert((6 | 0x8000) == 0x8006 && (13 | 0x8000) == 0x800D, "kNibble must match T0H/T1H");

extern "C" {
void PWM0_IRQHandler(void) { Nrf52PwmLedStrip::onPwmIrq(0); }
void PWM1_IRQHandler(void) { Nrf52PwmLedStrip::onPwmIrq(1); }
void PWM2_IRQHandler(void) { Nrf52PwmLedStrip::onPwmIrq(2); }
void PWM3_IRQHandler(void) { Nrf52PwmLedStrip::onPwmIrq(3); }
}

// ---------------------------------------------------------------------------
// Construction / Destruction
// ---------------------------------------------------------------------------

Nrf52PwmLedStrip::Nrf52PwmLedStrip(uint16_t numPixels, int16_t pin, uint32_t ledType)
    : Base(numPixels, pin, ledType),
      pwmBuffer_(nullptr), pwmBufferLen_(0), pwm_(nullptr), pwmIndex_(-1) {
    if (!colorOrderOk()) return;  // logged; isValid() stays false

    const uint32_t numBytes = (uint32_t)numPixels * 3;
    allocFrames();
    // 8 duty values per byte, then the reset tail. EasyDMA reads RAM only: heap is RAM.
    pwmBufferLen_ = numBytes * 8 + RESET_PERIODS;
    pwmBuffer_ = new(std::nothrow) uint16_t[pwmBufferLen_];
    if (pwmBuffer_) {
        for (uint32_t i = numBytes * 8; i < pwmBufferLen_; i++) pwmBuffer_[i] = DUTY_LOW;
    }
    if (!isValid()) logOutOfMemory(numBytes * 2 + pwmBufferLen_ * 2);
}

Nrf52PwmLedStrip::~Nrf52PwmLedStrip() {
    if (pwm_) {
        dropStaged();  // nothing new starts (the task runs only while the loop waits)
        while (onWire_) vTaskDelay(1);
        pwm_->INTENCLR = PWM_INTENCLR_SEQEND0_Msk;
        NVIC_DisableIRQ(kPwmIrq[pwmIndex_]);
        unregisterStrip(pwmIndex_);
        pwm_->ENABLE = 0;
        pwm_->PSEL.OUT[0] = 0xFFFFFFFFUL;
    }
    delete[] pwmBuffer_;
}

// ---------------------------------------------------------------------------
// begin(): claim a PWM peripheral
// ---------------------------------------------------------------------------

void Nrf52PwmLedStrip::begin() {
    if (begun_) return;
    if (!readyToBegin()) return;

    // PWM SEQ[n].CNT is 15 bits (max 32767): 24 duty values per LED plus the reset tail.
    // Check before claiming the PWM peripheral to avoid leaking the slot on error.
    if (pwmBufferLen_ > 32767) {
        BLINKY_SERIAL.print(F("[ERROR] Too many LEDs for PWM DMA ("));
        BLINKY_SERIAL.print(numPixels_);
        BLINKY_SERIAL.print(F(", max "));
        BLINKY_SERIAL.print((32767 - RESET_PERIODS) / 24);
        BLINKY_SERIAL.println(F(")"));
        return;
    }

    if (!ensureTxTask()) return;

    pwmIndex_ = findFreePwm();
    if (pwmIndex_ < 0) {
        BLINKY_SERIAL.println(F("[ERROR] No free PWM peripheral for LED strip"));
        return;
    }
    pwm_ = kPwm[pwmIndex_];

    // Configure PWM — persistent, not re-done per frame
    pwm_->MODE = (PWM_MODE_UPDOWN_Up << PWM_MODE_UPDOWN_Pos);
    pwm_->PRESCALER = (PWM_PRESCALER_PRESCALER_DIV_1 << PWM_PRESCALER_PRESCALER_Pos);
    pwm_->COUNTERTOP = (CTOP << PWM_COUNTERTOP_COUNTERTOP_Pos);
    pwm_->LOOP = (PWM_LOOP_CNT_Disabled << PWM_LOOP_CNT_Pos);
    pwm_->DECODER = (PWM_DECODER_LOAD_Common << PWM_DECODER_LOAD_Pos) |
                    (PWM_DECODER_MODE_RefreshCount << PWM_DECODER_MODE_Pos);
    pwm_->SEQ[0].REFRESH = 0;
    pwm_->SEQ[0].ENDDELAY = 0;

    // Map Arduino pin to nRF GPIO
    uint32_t gpio = g_ADigitalPinMap[pin_];
    pwm_->PSEL.OUT[0] = gpio;
    pwm_->ENABLE = 1;

    // SEQEND interrupt: the ISR only marks the wire free and wakes the task. Lowest app
    // priority (7, the PDM's level; 0, 1 and 4 belong to the SoftDevice), at or below
    // configMAX_SYSCALL_INTERRUPT_PRIORITY (2) as FreeRTOS FromISR calls require.
    registerStrip(pwmIndex_);  // the strip slot is the PWM instance (the ISR looks it up)
    pwm_->EVENTS_SEQEND[0] = 0;
    pwm_->INTENSET = PWM_INTENSET_SEQEND0_Msk;
    NVIC_ClearPendingIRQ(kPwmIrq[pwmIndex_]);
    NVIC_SetPriority(kPwmIrq[pwmIndex_], PWM_IRQ_PRIORITY);
    NVIC_EnableIRQ(kPwmIrq[pwmIndex_]);

    BLINKY_SERIAL.print(F("[INFO] Nrf52PwmLedStrip: ready, pin=D"));
    BLINKY_SERIAL.print(pin_);
    BLINKY_SERIAL.print(F(" (GPIO 0x"));
    BLINKY_SERIAL.print(gpio, HEX);
    BLINKY_SERIAL.print(F("), PWM"));
    BLINKY_SERIAL.print(pwmIndex_);
    BLINKY_SERIAL.print(F(", "));
    BLINKY_SERIAL.print(numPixels_);
    BLINKY_SERIAL.print(F(" LEDs, PWM buf="));
    BLINKY_SERIAL.print(pwmBufferLen_ * 2);
    BLINKY_SERIAL.println(F(" bytes"));
}

// ---------------------------------------------------------------------------
// Wire
// ---------------------------------------------------------------------------

void Nrf52PwmLedStrip::onPwmIrq(uint8_t instance) {
    NRF_PWM_Type* p = kPwm[instance];
    if (!p->EVENTS_SEQEND[0]) return;
    p->EVENTS_SEQEND[0] = 0;
    (void)p->EVENTS_SEQEND[0];  // read back: the clear lands before the ISR returns (no re-entry)
    portYIELD_FROM_ISR(onWireDoneFromIsr(stripAt(instance)));
}

void Nrf52PwmLedStrip::captureStaged() {
    // Two table words per nibble: 4 stores per byte instead of 8 compare-and-stores.
    // pwmBuffer_ comes from new[] (8-byte aligned), and each byte fills 16 bytes.
    const uint32_t numBytes = (uint32_t)numPixels_ * 3;
    uint32_t* out = reinterpret_cast<uint32_t*>(pwmBuffer_);
    const uint8_t* in = staged_;
    for (uint32_t n = 0; n < numBytes; n++) {
        const uint8_t v = in[n];
        const uint32_t* hi = &kNibble[(v >> 4) * 2];
        const uint32_t* lo = &kNibble[(v & 0x0F) * 2];
        out[0] = hi[0];
        out[1] = hi[1];
        out[2] = lo[0];
        out[3] = lo[1];
        out += 4;
    }
    // The reset tail after the data was written once at construction and never changes.
}

// ---------------------------------------------------------------------------
// Hardware start (PPI): the frame clock's compare starts the wire
// ---------------------------------------------------------------------------

namespace {
bool sdEnabled() {
    uint8_t en = 0;
    sd_softdevice_is_enabled(&en);
    return en != 0;
}
}  // namespace

bool Nrf52PwmLedStrip::setupHardwareStart(volatile uint32_t* presentEvent) {
    uint32_t strips = 0;  // the strip channels, one per begun strip (its PWM instance)
    for (uint8_t i = 0; i < PWM_COUNT; i++) {
        if (stripAt(i)) strips |= 1u << (kPpiFirstChannel + i);
    }
    if (!strips || !presentEvent) return false;
    const uint32_t ours = strips | (1u << kPpiDisableChannel);
    const bool sd = sdEnabled();
    // Refuse channels or a group anything else already uses.
    uint32_t enabled = 0, group = 0;
    if (sd) {
        if (sd_ppi_channel_enable_get(&enabled) != NRF_SUCCESS ||
            sd_ppi_group_get(kPpiGroup, &group) != NRF_SUCCESS) return false;
    } else {
        enabled = NRF_PPI->CHEN;
        group = NRF_PPI->CHG[kPpiGroup];
    }
    if ((enabled & ours) || group) return false;
    for (uint8_t i = 0; i < PWM_COUNT; i++) {
        Nrf52PwmLedStrip* s = static_cast<Nrf52PwmLedStrip*>(stripAt(i));
        if (!s) continue;
        const uint8_t ch = kPpiFirstChannel + i;
        // The sequence the PPI starts: set once, never changes (startWire() writes the same).
        s->pwm_->SEQ[0].PTR = (uint32_t)s->pwmBuffer_;
        s->pwm_->SEQ[0].CNT = s->pwmBufferLen_;
        s->pwm_->EVENTS_SEQSTARTED[0] = 0;
        if (sd) {
            if (sd_ppi_channel_assign(ch, presentEvent, &s->pwm_->TASKS_SEQSTART[0]) != NRF_SUCCESS) return false;
        } else {
            NRF_PPI->CH[ch].EEP = (uint32_t)presentEvent;
            NRF_PPI->CH[ch].TEP = (uint32_t)&s->pwm_->TASKS_SEQSTART[0];
        }
    }
    if (sd) {
        if (sd_ppi_channel_assign(kPpiDisableChannel, presentEvent,
                                  &NRF_PPI->TASKS_CHG[kPpiGroup].DIS) != NRF_SUCCESS ||
            sd_ppi_group_assign(kPpiGroup, strips) != NRF_SUCCESS ||
            sd_ppi_group_task_disable(kPpiGroup) != NRF_SUCCESS ||
            sd_ppi_channel_enable_set(1u << kPpiDisableChannel) != NRF_SUCCESS) return false;
    } else {
        NRF_PPI->CH[kPpiDisableChannel].EEP = (uint32_t)presentEvent;
        NRF_PPI->CH[kPpiDisableChannel].TEP = (uint32_t)&NRF_PPI->TASKS_CHG[kPpiGroup].DIS;
        NRF_PPI->CHG[kPpiGroup] = strips;
        NRF_PPI->TASKS_CHG[kPpiGroup].DIS = 1;
        NRF_PPI->CHENSET = 1u << kPpiDisableChannel;
    }
    BLINKY_SERIAL.print(F("[INFO] Nrf52PwmLedStrip: the frame clock starts the wire (PPI channels 0x"));
    BLINKY_SERIAL.print(ours, HEX);
    BLINKY_SERIAL.println(F(")"));
    return true;
}

// The transmit task: arm every strip for the coming present (the group's ENABLE), if it is still
// ahead. The deadline check and the enable aren't atomic: an enable a SoftDevice event pushes past
// the compare stays armed and starts at the next slot (one late slot, counted).
bool Nrf52PwmLedStrip::armAll() {
    if (!nrf52840::PresentClock::armStillInTime()) return false;
    const bool sd = sdEnabled();
    if (sd) {
        if (sd_ppi_group_task_enable(kPpiGroup) != NRF_SUCCESS) return false;
    } else {
        NRF_PPI->TASKS_CHG[kPpiGroup].EN = 1;
    }
    // The check and the enable aren't atomic: a SoftDevice event between them can push the enable
    // past the compare, and the stale frame would start a slot late. Still in time: armed. Not, and
    // nothing started: take it back (the frame returns to staged_ for the next slot).
    if (nrf52840::PresentClock::armStillInTime()) return true;
    // Disable the group first, then ask whether the compare started it: sampled with the group still
    // on, a compare between the sample and the disable started PWM while the frame was released for
    // reuse under the running EasyDMA (2026-12-08). Once disabled nothing more can start; a start the
    // compare made already disabled the group itself (the present event's PPI channel).
    disarmAll();
    bool anyStarted = false;
    for (uint8_t i = 0; i < PWM_COUNT; i++) {
        Nrf52PwmLedStrip* s = static_cast<Nrf52PwmLedStrip*>(stripAt(i));
        if (s && s->pwm_->EVENTS_SEQSTARTED[0]) anyStarted = true;
    }
    return anyStarted;  // the compare fired with the group on: it did start
}

void Nrf52PwmLedStrip::disarmAll() {
    if (sdEnabled()) {
        sd_ppi_group_task_disable(kPpiGroup);
    } else {
        NRF_PPI->TASKS_CHG[kPpiGroup].DIS = 1;
    }
}

int8_t Nrf52PwmLedStrip::findFreePwm() {
    for (uint8_t i = 0; i < PWM_COUNT; i++) {
        NRF_PWM_Type* p = kPwm[i];
        if (slotFree(i) &&
            (p->ENABLE == 0) &&
            (p->PSEL.OUT[0] & PWM_PSEL_OUT_CONNECT_Msk) &&
            (p->PSEL.OUT[1] & PWM_PSEL_OUT_CONNECT_Msk) &&
            (p->PSEL.OUT[2] & PWM_PSEL_OUT_CONNECT_Msk) &&
            (p->PSEL.OUT[3] & PWM_PSEL_OUT_CONNECT_Msk)) {
            return (int8_t)i;
        }
    }
    return -1;
}

#endif // BLINKY_PLATFORM_NRF52840
