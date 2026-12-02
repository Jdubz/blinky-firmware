#pragma once
#include "../Platform.h"

#ifdef BLINKY_PLATFORM_NRF52840

#include <Arduino.h>

/**
 * PresentClock — the nRF52840's hardware frame clock: exactly 60 frames a second (owner,
 * 2026-11-30: "the leds need to be consistent - our goal is exactly 60 fps"; design in
 * docs/LED_FRAME_PACING_RESEARCH_2026_11.md, §1). The same interface and state machine as the
 * ESP32-S3's (hal/esp32s3/PresentClock.h), on RTC2 instead of a GPTimer.
 *
 * RTC2, clocked from the 32.768 kHz crystal (LFXO: USE_LFXO in every XIAO nRF52840 variant; RTC0
 * is the SoftDevice's, RTC1 FreeRTOS's), raises two events per slot n on one compare register:
 *   - render (P(n) - lead): wakes the loop task blocked in waitRenderSlot(), which sets
 *     RenderClock to the slot's presentation time and renders it with the newest audio (§3);
 *   - present (P(n)): the LED driver's hook (StagedFrameStrip::presentFromIsr) starts the staged
 *     frame on the wire, or counts the slot late if it isn't there (§2, §5).
 * P(n) = P(0) + floor(n * 8192 / 15) ticks: 60 Hz isn't a whole number of ticks (546.13), but
 * 15 slots are exactly 8192 ticks (a quarter second), so the steps run 546, 546, 547, ... in a
 * fixed pattern, at most one tick (30.5 us) off the ideal grid, and nothing accumulates. The
 * crystal's +-20-50 ppm is the only rate error.
 *
 * The slot's time for the renderer is the ideal grid, t0 + n * 1e6 / 60 us, on millis()'s base
 * (FreeRTOS's tick, RTC1, the same crystal: the two can't drift apart). So animation time and dt
 * are exact (16667, 16667, 16666 us, ...), and the audio read (millis() timestamps) lines up.
 *
 * Never early, never caught up: an event held off past its time (the SoftDevice's radio events
 * outrank every application interrupt) counts each slot whose present has passed as late and the
 * schedule continues from the next slot ahead, as on the ESP32-S3.
 *
 *   setup():  PresentClock::begin(hook)   on the loop task, after the LEDs began; false: RTC2
 *                                         didn't start (the caller logs it; the loop free-runs)
 *   loop():   PresentClock::waitRenderSlot()   before rendering
 *
 * The loop task's notifications are this clock's. Compiled through BlinkyImplementations.h.
 */
namespace nrf52840 {

class PresentClock {
public:
    static constexpr uint32_t kHz = 60;
    // The render lead, sized as on the ESP32-S3 (its PresentClock.h has the measurements): the
    // render peak x 1.5 + 1 ms, within [kLeadMinUs, kLeadMaxUs]. Measured on the box's nRF52840
    // at 64 LEDs (2026-12-01, free-running): renderMaxUs 5.9 ms, so the lead starts near 10 ms.
    static constexpr uint32_t kLeadStartUs = 8000;
    static constexpr uint32_t kRenderPeakSeedUs = 6000;
    static constexpr uint32_t kLeadMinUs = 2000;
    static constexpr uint32_t kLeadMaxUs = 12000;
    static uint32_t leadUs() { return leadUs_; }
    // The first slot this long after begin(): setup's tail runs first (ticks, ~50 ms).
    static constexpr uint32_t kFirstTicks = 1638;

    using PresentHook = BaseType_t (*)();

    static bool begin(PresentHook hook);
    static bool active() { return started_; }
    // Block until the next render event (at most 100 ms: the watchdog), then set RenderClock to
    // that slot's presentation time. A render that missed its slot finds the next event already
    // pending and returns at once: it renders for the next slot, never the missed one.
    static void waitRenderSlot();
    // Render waits that timed out (the clock stopped; logged once): json info, never expected.
    static uint32_t waitTimeouts() { return waitTimeouts_; }
    // Renders woken for a slot already past, moved to the next slot (the loop overran): json info.
    static uint32_t pastSlotWakes() { return pastSlotWakes_; }

    // RTC2 interrupt entry (RTC2_IRQHandler); not for callers.
    static void onCompare();

private:
    static constexpr uint32_t kTickHz = 32768;
    static constexpr uint32_t kMask = 0xFFFFFFu;  // RTC2's 24-bit counter
    // A compare written within one tick of the counter may not fire (nRF52840 RTC, "COMPARE"):
    // an event this close is treated as already passed.
    static constexpr uint64_t kMinAheadTicks = 2;
    static uint64_t presentAt(uint64_t n) { return kFirstTicks + (n * 8192u) / 15u; }
    static uint64_t slotUsAt(uint64_t n) { return t0Us_ + (kFirstTicks * 1000000ULL) / kTickHz + (n * 1000000ULL) / kHz; }
    static uint64_t leadTicks();
    static uint64_t nowTicks();        // the counter, extended past its 24 bits
    static void arm(uint64_t at);

    static bool started_;
    static TaskHandle_t loopTask_;
    static PresentHook hook_;
    static uint64_t t0Us_;               // millis() base, us, at tick 0
    static uint64_t extBase_;            // the extended count at the last nowTicks()
    static uint64_t slot_;               // the slot the next event belongs to (ISR)
    static bool nextIsPresent_;          // which of its two events is next (ISR)
    static volatile uint64_t renderSlotUs_;  // presentation time (us) of the slot woken for
    static uint32_t waitTimeouts_;
    static uint32_t pastSlotWakes_;
    static volatile uint32_t leadUs_;    // the current render lead (the loop sets, the ISR reads)
};

}  // namespace nrf52840

#endif  // BLINKY_PLATFORM_NRF52840
