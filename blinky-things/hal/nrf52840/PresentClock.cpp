#include "PresentClock.h"

#ifdef BLINKY_PLATFORM_NRF52840

#include <Arduino.h>
#include "../../inputs/SerialOut.h"  // BLINKY_SERIAL (#23)
#include "../../core/diag/PresentStats.h"
#include "../../render/RenderClock.h"

namespace nrf52840 {

bool PresentClock::started_ = false;
TaskHandle_t PresentClock::loopTask_ = nullptr;
PresentClock::PresentHook PresentClock::hook_ = nullptr;
uint64_t PresentClock::t0Us_ = 0;
uint64_t PresentClock::extBase_ = 0;
uint64_t PresentClock::slot_ = 0;
bool PresentClock::nextIsPresent_ = false;
volatile uint64_t PresentClock::renderSlotUs_ = 0;
uint32_t PresentClock::waitTimeouts_ = 0;
uint32_t PresentClock::pastSlotWakes_ = 0;
volatile uint32_t PresentClock::leadUs_ = PresentClock::kLeadStartUs;

namespace {
// The tick the armed compare is for (ISR and begin()): the ISR acts only once it's due, so a
// manual pend (arm(), below) can never render or present early.
uint64_t armedAt = 0;
// RTC2's priority: above the PWM and PDM interrupts (7), so neither holds off a present; 2 (the
// FreeRTOS syscall ceiling) is the most urgent level that may still call FromISR functions, and
// 0, 1 and 4 are the SoftDevice's.
constexpr uint8_t kIrqPriority = 3;
}  // namespace

uint64_t PresentClock::nowTicks() {
    const uint32_t c = NRF_RTC2->COUNTER;
    const uint64_t ext = extBase_ + ((c - static_cast<uint32_t>(extBase_ & kMask)) & kMask);
    extBase_ = ext;
    return ext;
}

uint64_t PresentClock::leadTicks() {
    return (static_cast<uint64_t>(leadUs_) * kTickHz + 999999ULL) / 1000000ULL;
}

void PresentClock::arm(uint64_t at) {
    armedAt = at;
    NRF_RTC2->CC[0] = static_cast<uint32_t>(at & kMask);
    // Written within a tick of the counter, the compare may never fire: run the ISR now instead
    // (it finds the event due and handles it).
    if (nowTicks() + 1 >= at) NVIC_SetPendingIRQ(RTC2_IRQn);
}

bool PresentClock::begin(PresentHook hook) {
    if (started_ || !hook) return false;
    // The slot clock is only as good as the crystal: an RC LFCLK is off by percent, which would
    // make every animation visibly fast or slow. Refuse it rather than pace on it.
    const uint32_t lf = NRF_CLOCK->LFCLKSTAT;
    if (!(lf & CLOCK_LFCLKSTAT_STATE_Msk) ||
        ((lf & CLOCK_LFCLKSTAT_SRC_Msk) >> CLOCK_LFCLKSTAT_SRC_Pos) != CLOCK_LFCLKSTAT_SRC_Xtal) {
        BLINKY_SERIAL.println(F("[ERROR] PresentClock: the 32.768 kHz clock isn't the crystal (LFXO): not pacing on it"));
        return false;
    }
    hook_ = hook;
    loopTask_ = xTaskGetCurrentTaskHandle();
    NRF_RTC2->TASKS_STOP = 1;
    NRF_RTC2->TASKS_CLEAR = 1;
    NRF_RTC2->PRESCALER = 0;  // 32768 Hz
    NRF_RTC2->EVTENCLR = 0xFFFFFFFFu;
    NRF_RTC2->INTENCLR = 0xFFFFFFFFu;
    NRF_RTC2->EVENTS_COMPARE[0] = 0;
    NRF_RTC2->INTENSET = RTC_INTENSET_COMPARE0_Msk;
    NVIC_SetPriority(RTC2_IRQn, kIrqPriority);
    NVIC_ClearPendingIRQ(RTC2_IRQn);
    NVIC_EnableIRQ(RTC2_IRQn);
    slot_ = 0;
    nextIsPresent_ = false;
    extBase_ = 0;
    PresentStats::setClock(kHz, 1000000u / kHz);
    PresentStats::seedRenderPeak(kRenderPeakSeedUs);
    NRF_RTC2->CC[0] = static_cast<uint32_t>(presentAt(0) - leadTicks());
    armedAt = presentAt(0) - leadTicks();
    NRF_RTC2->TASKS_START = 1;
    // Map ticks onto millis()'s base: tick 0 is now (to the millisecond; only differences and
    // the audio's millis() timestamps are compared with it).
    t0Us_ = static_cast<uint64_t>(millis()) * 1000ULL;
    started_ = true;  // active() from here
    return true;
}

void PresentClock::waitRenderSlot() {
    // The lead for the coming slots, from the measured render time (see kLeadStartUs).
    const uint32_t peak = PresentStats::renderPeakUs();
    if (peak) {
        uint32_t lead = peak + peak / 2 + 1000;
        if (lead < kLeadMinUs) lead = kLeadMinUs;
        if (lead > kLeadMaxUs) lead = kLeadMaxUs;
        leadUs_ = lead;
    }
    if (ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(100)) == 0) {
        // The clock stopped: render anyway (a frozen slot time would stop every animation's
        // clock too), and say so once: presents have stopped, the LEDs hold.
        if (waitTimeouts_++ == 0) {
            BLINKY_SERIAL.println(F("[ERROR] PresentClock: no render event for 100 ms (the frame clock stopped): rendering on the loop's own time, frames not presented"));
        }
        // millis() (RTC1), not RTC2's counter: the counter is what may have stopped, and a frozen
        // slot time would freeze every animation too.
        RenderClock::setSlot(static_cast<uint64_t>(millis()) * 1000ULL);
        return;
    }
    // A render woken for a slot whose present has already passed (the loop reached its wait
    // late, after the event fired): render for the next slot instead, as on the ESP32-S3.
    // Under the critical section: a 64-bit read isn't atomic on the Cortex-M4, and the ISR
    // (masked here: its priority is under the syscall ceiling) writes both.
    taskENTER_CRITICAL();
    uint64_t slotUs = renderSlotUs_;
    const uint64_t nowUs = t0Us_ + nowTicks() * 1000000ULL / kTickHz;
    taskEXIT_CRITICAL();
    while (slotUs <= nowUs) {
        slotUs += 1000000ULL / kHz;
        pastSlotWakes_++;
    }
    RenderClock::setSlot(slotUs);
}

void PresentClock::onCompare() {
    NRF_RTC2->EVENTS_COMPARE[0] = 0;
    (void)NRF_RTC2->EVENTS_COMPARE[0];  // the write lands before the ISR returns (no re-entry)
    const uint64_t now = nowTicks();
    if (now < armedAt) {  // pended early (arm()) or a stale event: not due yet
        arm(armedAt);
        return;
    }
    BaseType_t woken = pdFALSE;
    if (!nextIsPresent_) {
        if (now + kMinAheadTicks >= presentAt(slot_)) {
            // The render event ran too close to (or after) its slot's present (the SoftDevice
            // held the interrupt off): too late to render for it. The slot is late; the
            // skip-ahead below finds the next render event.
            PresentStats::lateSlotFromIsr();
            slot_++;
        } else {
            renderSlotUs_ = slotUsAt(slot_);
            if (loopTask_) vTaskNotifyGiveFromISR(loopTask_, &woken);
            nextIsPresent_ = true;
        }
    } else if (now + kMinAheadTicks >= presentAt(slot_ + 1)) {
        // The present ran so late that the next slot's time has come: this frame is obsolete
        // and showing it now would be early for nothing. Count the slot late, start nothing.
        PresentStats::lateSlotFromIsr();
        slot_++;
        nextIsPresent_ = false;
    } else {
        if (hook_ && hook_()) woken = pdTRUE;
        slot_++;
        nextIsPresent_ = false;
    }
    // The next event. If it has already passed, skip ahead: every skipped slot is late, and a
    // render event in the past becomes the next slot's, so the schedule never runs fast.
    const uint64_t lead = leadTicks();
    uint64_t next = nextIsPresent_ ? presentAt(slot_) : presentAt(slot_) - lead;
    while (next <= now + kMinAheadTicks) {
        if (nextIsPresent_) {
            PresentStats::lateSlotFromIsr();
            slot_++;
            nextIsPresent_ = false;
        } else {
            nextIsPresent_ = true;  // too late to render for it: wait for its present
        }
        next = nextIsPresent_ ? presentAt(slot_) : presentAt(slot_) - lead;
    }
    arm(next);
    portYIELD_FROM_ISR(woken);
}

}  // namespace nrf52840

extern "C" void RTC2_IRQHandler(void) {
    nrf52840::PresentClock::onCompare();
}

#endif  // BLINKY_PLATFORM_NRF52840
