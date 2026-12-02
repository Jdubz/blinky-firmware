#pragma once
#include "../Platform.h"

#ifdef BLINKY_PLATFORM_NRF52840

#include <Arduino.h>

/**
 * PresentClock — the nRF52840's hardware frame clock: exactly 60 frames a second (owner,
 * 2026-11-30: "the leds need to be consistent - our goal is exactly 60 fps"; design in
 * docs/LED_FRAME_PACING_RESEARCH_2026_11.md, §1 and §2). The ESP32-S3's interface and state machine
 * (hal/esp32s3/PresentClock.h), on RTC2, with the wire started by the hardware.
 *
 * RTC2, clocked from the 32.768 kHz crystal (LFXO: USE_LFXO in every XIAO nRF52840 variant; RTC0
 * is the SoftDevice's, RTC1 FreeRTOS's). Slot n is presented at
 *   P(n) = P(0) + floor(n * 8192 / 15) ticks:
 * 60 Hz isn't a whole number of ticks (546.13), but 15 slots are exactly 8192 ticks, so the steps
 * run 546, 546, 547, ... in a fixed pattern, at most one tick (30.5 us) off the ideal grid, and
 * nothing accumulates. Per slot:
 *   - render (compare 0, P(n) - lead): wakes the loop task blocked in waitRenderSlot(), which
 *     sets RenderClock to the slot's time and renders it with the newest audio (§3);
 *   - prepare (compare 0, P(n) - kPrepareUs): the LED driver's hook (StagedFrameStrip::
 *     presentFromIsr) opens the slot: its transmit task applies the late hit layer, encodes the
 *     frame into the PWM buffer and arms the PPI before P(n), or the slot is counted late;
 *   - present (compare 1, P(n)): a PPI channel starts the PWM sequence: the wire starts on the
 *     crystal, with no CPU in between, so no interrupt, SoftDevice radio event or task can delay
 *     it (§2). The channel is one-shot (a PPI group the same event disables), so a buffer being
 *     re-encoded is never started. The interrupt that follows only does the bookkeeping
 *     (presented, booked at the compare's tick: the hardware starts the wire then, so
 *     presentIntervalUs shows the tick grid, not a measured jitter; or late).
 * Without the hardware start (the PPI channels taken), prepare runs at P(n) itself and the
 * transmit task starts the wire, as on the ESP32-S3.
 *
 * The slot's time for the renderer is the ideal grid, t0 + n * 1e6 / 60 us, on millis()'s base
 * (FreeRTOS's tick, RTC1, the same crystal: the two can't drift apart), so dt is exact.
 *
 * Never early, never caught up: an event held off past its time counts each slot whose present
 * has passed as late and the schedule continues from the next slot ahead.
 *
 *   setup():  PresentClock::begin(hook, hw)   on the loop task, after the LEDs began; false: RTC2
 *                                             didn't start (the caller logs it; the loop free-runs)
 *   loop():   PresentClock::waitRenderSlot()  before rendering
 *
 * The loop task's notifications are this clock's. Compiled through BlinkyImplementations.h.
 */
namespace nrf52840 {

class PresentClock {
public:
    static constexpr uint32_t kHz = 60;
    // The render lead, sized as on the ESP32-S3 (its PresentClock.h has the measurements): the
    // render peak x 1.5 + 1 ms, within [kLeadMinUs, kLeadMaxUs], counted back from the prepare (the
    // render event is at prepare - lead, so the frame is staged before the prepare event). Measured
    // on the box's nRF52840 at 64 LEDs (2026-12-01): renderMaxUs 5.9 ms, renderLeadUs 9.7 ms.
    static constexpr uint32_t kLeadStartUs = 8000;
    static constexpr uint32_t kRenderPeakSeedUs = 6000;
    static constexpr uint32_t kLeadMinUs = 2000;
    static constexpr uint32_t kLeadMaxUs = 12000;
    // Prepare before the present: the transmit task's wake (a SoftDevice radio event can hold it
    // off) plus the encode (~0.5 ms at 1024 LEDs). A frame not armed by P(n) is late.
    static constexpr uint32_t kPrepareUs = 2000;
    static uint32_t leadUs() { return leadUs_; }
    // The first slot this long after begin(): setup's tail runs first (ticks, ~50 ms).
    static constexpr uint32_t kFirstTicks = 1638;

    using PresentHook = BaseType_t (*)();
    // The LED driver's hardware start (Nrf52PwmLedStrip via StagedFrameStrip): setup() wires the
    // present compare's event to every strip's PWM; presented() is the present interrupt's
    // bookkeeping (startUs: the slot's exact start, micros()-scale).
    struct HardwareStart {
        bool (*setup)(volatile uint32_t* presentEvent);
        void (*presented)(uint32_t startUs);
    };

    static bool begin(PresentHook hook, const HardwareStart* hw = nullptr);
    static bool active() { return started_; }
    // The wire starts on the crystal (PPI), not from the transmit task.
    static bool hardwareStart() { return hw_ != nullptr; }
    // Block until the next render event (at most 100 ms: the watchdog), then set RenderClock to
    // that slot's presentation time. A render that missed its slot finds the next event already
    // pending and returns at once: it renders for the next slot, never the missed one.
    static void waitRenderSlot();
    // The transmit task, before it arms the PPI: is the opened slot's present still ahead (with
    // a margin)? Arming after it would start a stale frame at the next slot instead.
    static bool armStillInTime();
    // Render waits that timed out (the clock stopped; logged once): json info, never expected.
    static uint32_t waitTimeouts() { return waitTimeouts_; }
    // Renders woken for a slot already past, moved to the next slot (the loop overran): json info.
    static uint32_t pastSlotWakes() { return pastSlotWakes_; }

    // RTC2 interrupt entry (RTC2_IRQHandler); not for callers.
    static void onIrq();

private:
    static constexpr uint32_t kTickHz = 32768;
    static constexpr uint32_t kMask = 0xFFFFFFu;  // RTC2's 24-bit counter
    // A compare written within one tick of the counter may not fire (nRF52840 RTC, "COMPARE"):
    // an event this close is treated as already passed.
    static constexpr uint64_t kMinAheadTicks = 2;
    static uint64_t presentAt(uint64_t n) { return kFirstTicks + (n * 8192u) / 15u; }
    static uint64_t prepareAt(uint64_t n) { return presentAt(n) - prepareTicks_; }
    static uint64_t slotUsAt(uint64_t n) { return t0Us_ + (kFirstTicks * 1000000ULL) / kTickHz + (n * 1000000ULL) / kHz; }
    static uint64_t tickUs(uint64_t ticks) { return t0Us_ + ticks * 1000000ULL / kTickHz; }
    static uint64_t leadTicks();
    static uint64_t nowTicks();        // the counter, extended past its 24 bits
    static void arm(uint8_t cc, uint64_t at);
    static void onSlotCompare();       // compare 0: render / prepare
    static void onPresentCompare();    // compare 1: the hardware start's bookkeeping

    static bool started_;
    static const HardwareStart* hw_;
    static uint64_t prepareTicks_;
    static TaskHandle_t loopTask_;
    static PresentHook hook_;
    static uint64_t t0Us_;               // millis() base, us, at tick 0
    static uint64_t extBase_;            // the extended count at the last nowTicks()
    static uint64_t slot_;               // the slot compare 0's next event belongs to (ISR)
    static bool nextIsPrepare_;          // which of its two events is next (ISR)
    static uint64_t presentSlot_;        // the slot compare 1's next event is (ISR)
    static volatile uint64_t armDeadline_;   // P(n) of the slot prepare last opened (ticks)
    static volatile uint64_t renderSlotUs_;  // presentation time (us) of the slot woken for
    static uint32_t waitTimeouts_;
    static uint32_t pastSlotWakes_;
    static volatile uint32_t leadUs_;    // the current render lead (the loop sets, the ISR reads)
};

}  // namespace nrf52840

#endif  // BLINKY_PLATFORM_NRF52840
