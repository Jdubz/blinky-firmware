#include "PresentClock.h"

#ifdef BLINKY_PLATFORM_NRF52840

#include <Arduino.h>
#include "../../inputs/SerialOut.h"  // BLINKY_SERIAL (#23)
#include "../../core/diag/PresentStats.h"
#include "../../render/RenderClock.h"

namespace nrf52840 {

bool PresentClock::started_ = false;
const PresentClock::HardwareStart* PresentClock::hw_ = nullptr;
uint64_t PresentClock::prepareTicks_ = 0;
TaskHandle_t PresentClock::loopTask_ = nullptr;
PresentClock::PresentHook PresentClock::hook_ = nullptr;
uint64_t PresentClock::t0Us_ = 0;
uint64_t PresentClock::extBase_ = 0;
uint64_t PresentClock::slot_ = 0;
bool PresentClock::nextIsPrepare_ = false;
uint64_t PresentClock::presentSlot_ = 0;
volatile uint64_t PresentClock::armDeadline_ = 0;
volatile uint64_t PresentClock::renderSlotUs_ = 0;
uint32_t PresentClock::waitTimeouts_ = 0;
uint32_t PresentClock::pastSlotWakes_ = 0;
volatile uint32_t PresentClock::leadUs_ = PresentClock::kLeadStartUs;

namespace {
// The tick each compare is armed for: the ISR acts only once it's due, so a manual pend (arm(),
// below) can never render, prepare or present early.
uint64_t armedAt[2] = {0, 0};
// RTC2's priority: above the PWM and PDM interrupts (7), so neither holds off the clock; 2 (the
// FreeRTOS syscall ceiling) is the most urgent level that may still call FromISR functions, and
// 0, 1 and 4 are the SoftDevice's. This interrupt never calls the SoftDevice (its SVC can't be
// taken from here): the PPI is armed by the transmit task and disarmed by the hardware.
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

void PresentClock::arm(uint8_t cc, uint64_t at) {
    armedAt[cc] = at;
    NRF_RTC2->CC[cc] = static_cast<uint32_t>(at & kMask);
    // Written within a tick of the counter, the compare may never fire: run the ISR now instead
    // (it finds the event due and handles it). The PPI start then doesn't happen for that slot
    // (counted late), which is why every event is scheduled kMinAheadTicks ahead.
    if (nowTicks() + 1 >= at) NVIC_SetPendingIRQ(RTC2_IRQn);
}

bool PresentClock::begin(PresentHook hook, const HardwareStart* hw) {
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
    NRF_RTC2->EVENTS_COMPARE[1] = 0;
    // The hardware start: compare 1's event routed (EVTEN) to the PPI, which starts every strip.
    hw_ = nullptr;
    if (hw && hw->setup) {
        NRF_RTC2->EVTENSET = RTC_EVTENSET_COMPARE1_Msk;
        if (hw->setup(&NRF_RTC2->EVENTS_COMPARE[1])) {
            hw_ = hw;
        } else {
            NRF_RTC2->EVTENCLR = RTC_EVTENCLR_COMPARE1_Msk;
            BLINKY_SERIAL.println(F("[WARN] PresentClock: no PPI for the hardware start: the transmit task starts the wire (up to ~1 ms of jitter)"));
        }
    }
    prepareTicks_ = hw_ ? (static_cast<uint64_t>(kPrepareUs) * kTickHz + 999999ULL) / 1000000ULL : 0;
    NRF_RTC2->INTENSET = RTC_INTENSET_COMPARE0_Msk | (hw_ ? RTC_INTENSET_COMPARE1_Msk : 0u);
    NVIC_SetPriority(RTC2_IRQn, kIrqPriority);
    NVIC_ClearPendingIRQ(RTC2_IRQn);
    NVIC_EnableIRQ(RTC2_IRQn);
    slot_ = 0;
    nextIsPrepare_ = false;
    presentSlot_ = 0;
    extBase_ = 0;
    PresentStats::setClock(kHz, 1000000u / kHz);
    PresentStats::seedRenderPeak(kRenderPeakSeedUs);
    armedAt[0] = prepareAt(0) - leadTicks();
    NRF_RTC2->CC[0] = static_cast<uint32_t>(armedAt[0]);
    if (hw_) {
        armedAt[1] = presentAt(0);
        NRF_RTC2->CC[1] = static_cast<uint32_t>(armedAt[1]);
    }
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
        PresentStats::noteLead(lead);
    }
    const TickType_t before = xTaskGetTickCount();
    if (ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(100)) == 0) {
        // The clock stopped: render anyway (a frozen slot time would stop every animation's
        // clock too), and say so once: presents have stopped, the LEDs hold. From millis()
        // (RTC1), not RTC2's counter, which is what may have stopped.
        if (waitTimeouts_++ == 0) {
            BLINKY_SERIAL.println(F("[ERROR] PresentClock: no render event for 100 ms (the frame clock stopped): rendering on the loop's own time, frames not presented"));
        }
        RenderClock::setSlot(static_cast<uint64_t>(millis()) * 1000ULL);
        return;
    }
    // A render woken for a slot whose present has already passed (the loop reached its wait
    // late, after the event fired): render for the next slot instead, as on the ESP32-S3.
    // Under the critical section: a 64-bit read isn't atomic on the Cortex-M4, and the ISR
    // (masked here: its priority is under the syscall ceiling) writes both.
    taskENTER_CRITICAL();
    uint64_t slotUs = renderSlotUs_;
    const uint64_t nowUs = tickUs(nowTicks());
    taskEXIT_CRITICAL();
    // With the hardware start a slot can't be armed after its prepare: render for one whose prepare
    // is still ahead.
    const uint64_t prepUs = hw_ ? kPrepareUs : 0;
    while (slotUs <= nowUs + prepUs) {
        slotUs += 1000000ULL / kHz;
        pastSlotWakes_++;
    }
    // millis() is the FreeRTOS tick count in ms, and the 32-bit count wraps every 48.5 days, which
    // makes millis() jump back. The audio is stamped with millis(), so follow the jump: re-anchor
    // tick 0 when the two bases part by more than a second (once per wrap; logged).
    const int64_t drift = static_cast<int64_t>(static_cast<uint64_t>(millis()) * 1000ULL) - static_cast<int64_t>(nowUs);
    if (drift > 1000000 || drift < -1000000) {
        // Under the critical section: RTC2's ISR reads the 64-bit anchor (slotUsAt, tickUs).
        taskENTER_CRITICAL();
        t0Us_ = static_cast<uint64_t>(static_cast<int64_t>(t0Us_) + drift);
        taskEXIT_CRITICAL();
        slotUs = static_cast<uint64_t>(static_cast<int64_t>(slotUs) + drift);
        BLINKY_SERIAL.println(F("[INFO] PresentClock: millis() wrapped; slot times re-anchored to it"));
    }
    RenderClock::setSlot(slotUs);
    // The loop is the listener's only way to the CPU (it sits below the loop): a wait that didn't
    // block (the loop overran its slot, e.g. at a large LED count) gives it a tick, or the listener
    // would starve, its heartbeat stale, and the watchdog reset the chip. The frame is late already.
    if (xTaskGetTickCount() == before) vTaskDelay(1);
}

bool PresentClock::armStillInTime() {
    taskENTER_CRITICAL();
    const bool ok = nowTicks() + kMinAheadTicks < armDeadline_;
    taskEXIT_CRITICAL();
    return ok;
}

void PresentClock::onIrq() {
    // Each compare's work when its event fired, or when it's due with no event (arm() pended the
    // interrupt by hand: a compare written within a tick may never fire). Compare 1 only with the
    // hardware start (its event still sets without it: cleared, nothing to do).
    // A compare neither fired nor due (pended a tick early) is armed again, so it can't be lost:
    // arm() re-pends it while it's within a tick, until it's due.
    if (hw_) {
        if (NRF_RTC2->EVENTS_COMPARE[1] || nowTicks() >= armedAt[1]) {
            onPresentCompare();
        } else {
            arm(1, armedAt[1]);
        }
    } else {
        NRF_RTC2->EVENTS_COMPARE[1] = 0;
    }
    if (NRF_RTC2->EVENTS_COMPARE[0] || nowTicks() >= armedAt[0]) {
        onSlotCompare();
    } else {
        arm(0, armedAt[0]);
    }
}

void PresentClock::onSlotCompare() {
    NRF_RTC2->EVENTS_COMPARE[0] = 0;
    (void)NRF_RTC2->EVENTS_COMPARE[0];  // the write lands before the ISR returns (no re-entry)
    const uint64_t now = nowTicks();
    if (now < armedAt[0]) {  // pended early (arm()) or a stale event: not due yet
        arm(0, armedAt[0]);
        return;
    }
    BaseType_t woken = pdFALSE;
    if (!nextIsPrepare_) {
        if (now + kMinAheadTicks >= prepareAt(slot_)) {
            // The render event ran too close to (or after) its slot's prepare (the SoftDevice
            // held the interrupt off): too late to render for it. The slot is late; the
            // skip-ahead below finds the next render event.
            PresentStats::lateSlotFromIsr(PresentStats::Late::RenderHeldOff);
            slot_++;
        } else {
            renderSlotUs_ = slotUsAt(slot_);
            if (loopTask_) vTaskNotifyGiveFromISR(loopTask_, &woken);
            nextIsPrepare_ = true;
        }
    } else if (now + kMinAheadTicks >= prepareAt(slot_ + 1)) {
        // The prepare ran so late that the next slot's own prepare has come: this frame is
        // obsolete. Count the slot late, open nothing.
        PresentStats::lateSlotFromIsr(PresentStats::Late::PrepareLate);
        slot_++;
        nextIsPrepare_ = false;
    } else {
        armDeadline_ = presentAt(slot_);  // the transmit task arms only before this
        if (hook_ && hook_()) woken = pdTRUE;
        slot_++;
        nextIsPrepare_ = false;
    }
    // The next event. If it has already passed, skip ahead: every skipped slot is late, and a
    // render event in the past becomes the next slot's, so the schedule never runs fast.
    const uint64_t lead = leadTicks();
    uint64_t next = nextIsPrepare_ ? prepareAt(slot_) : prepareAt(slot_) - lead;
    while (next <= now + kMinAheadTicks) {
        if (nextIsPrepare_) {
            PresentStats::lateSlotFromIsr(PresentStats::Late::Skipped);
            slot_++;
            nextIsPrepare_ = false;
        } else {
            nextIsPrepare_ = true;  // too late to render for it: wait for its prepare
        }
        next = nextIsPrepare_ ? prepareAt(slot_) : prepareAt(slot_) - lead;
    }
    arm(0, next);
    portYIELD_FROM_ISR(woken);
}

void PresentClock::onPresentCompare() {
    // The PPI has already started the armed strips at P(presentSlot_), in hardware; this is only
    // the bookkeeping, at the tick's exact time.
    NRF_RTC2->EVENTS_COMPARE[1] = 0;
    (void)NRF_RTC2->EVENTS_COMPARE[1];
    const uint64_t now = nowTicks();
    if (now < armedAt[1]) {  // not due yet: armed again (onIrq), nothing to book
        arm(1, armedAt[1]);
        return;
    }
    if (hw_ && hw_->presented) hw_->presented(static_cast<uint32_t>(tickUs(presentAt(presentSlot_))));
    presentSlot_++;
    // A present held off past the next slot's: that slot had no compare, so nothing started in
    // it. Not counted here: compare 0's state machine counts every slot it couldn't serve, and
    // counting here too would count one slot twice.
    uint64_t next = presentAt(presentSlot_);
    while (next <= now + kMinAheadTicks) {
        presentSlot_++;
        next = presentAt(presentSlot_);
    }
    arm(1, next);
}

}  // namespace nrf52840

extern "C" void RTC2_IRQHandler(void) {
    nrf52840::PresentClock::onIrq();
}

#endif  // BLINKY_PLATFORM_NRF52840
