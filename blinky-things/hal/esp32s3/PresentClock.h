#pragma once
#include "../Platform.h"

#ifdef BLINKY_PLATFORM_ESP32S3

#include <Arduino.h>
#include <driver/gptimer.h>

/**
 * PresentClock — the ESP32-S3's hardware frame clock: exactly 60 frames a second (owner,
 * 2026-11-30: "the leds need to be consistent - our goal is exactly 60 fps"; design in
 * docs/LED_FRAME_PACING_RESEARCH_2026_11.md).
 *
 * A GPTimer counting microseconds from the crystal raises two events per slot n:
 *   - render (T(n) - leadUs(), sized from the measured render time): wakes the loop task blocked in waitRenderSlot(), which sets
 *     RenderClock to T(n) (the moment the frame will appear) and renders it with the newest
 *     audio (the late latch, §3);
 *   - present (T(n)): the LED driver's hook (StagedFrameStrip::presentFromIsr) starts the
 *     staged frame on the wire, or counts the slot late if it isn't there (§2, §5).
 * T(n) = T(0) + n * 1e6 / kHz in integer microseconds: at 60 Hz three slots are exactly 50000 us
 * (16667, 16667, 16666, ...), so the rate is the crystal's and nothing accumulates.
 *
 * Never early, never caught up: if the ISR runs late (a flash write turns the cache off, and
 * neither this ISR nor the RMT's is IRAM-resident), every slot whose present time has passed
 * is counted late and the schedule continues from the next slot ahead, so frames are never
 * shown faster to make up.
 *
 *   setup():  PresentClock::begin(hook)   on the loop task, after the LEDs began; false: no
 *                                         timer (the caller asserts it, and nothing is rendered)
 *   loop():   PresentClock::waitRenderSlot()   before rendering
 *
 * The loop task's notifications are this clock's.
 * Compiled through BlinkyImplementations.h (PresentClock.cpp).
 */
namespace esp32s3 {

class PresentClock {
public:
    static constexpr uint32_t kHz = 60;
    // Render lead: the slot's frame is rendered this long before it appears, sized from the
    // measured render time (render + show(), PresentStats' decaying peak): peak x 1.5 + 1 ms,
    // within [kLeadMinUs, kLeadMaxUs]. Generous on purpose: a few ms of latency aren't visible
    // (owner, 2026-11-30), a late frame is. With x 1.25 + 0.5 ms and a 17 s peak, Fire's rare
    // 2.9 ms renders found a 3.4 ms lead and one slot went late. Measured on the box's S3 at 64 LEDs (2026-11-30), window
    // max per generator under steady bursts: Fire 3.05 ms, Water 2.0, PlasmaGlobe 0.9, Audio
    // 0.5, so a fixed 4 ms left Fire under 1 ms; render time also grows with the LED count. It
    // starts from kRenderPeakSeedUs (a 7 ms lead) and decays to the measured peak; kLeadStartUs
    // only until the first wait. json info: renderLeadUs, renderMaxUs.
    static constexpr uint32_t kLeadStartUs = 5000;
    // The render peak's seed at start (decays to the measured one): a 7 ms lead at first.
    static constexpr uint32_t kRenderPeakSeedUs = 4000;
    static constexpr uint32_t kLeadMinUs = 2000;
    static constexpr uint32_t kLeadMaxUs = 10000;
    static uint32_t leadUs() { return leadUs_; }
    // The first slot this long after begin(): setup's tail runs first.
    static constexpr uint32_t kFirstUs = 50000;

    using PresentHook = BaseType_t (*)();

    static bool begin(PresentHook hook);
    static bool active() { return timer_ != nullptr; }
    // Block until the next render event (at most 100 ms: the watchdog), then set RenderClock to
    // that slot's presentation time. A render that missed its slot finds the next event already
    // pending and returns at once: it renders for the next slot, never the missed one.
    // False: no event came (the clock stopped, asserted once): there is no slot to render for.
    static bool waitRenderSlot();
    // Render waits that timed out (the clock stopped; asserted once): json info, never expected.
    static uint32_t waitTimeouts() { return waitTimeouts_; }
    // Renders woken for a slot already past, moved to the next slot (the loop overran): json info.
    static uint32_t pastSlotWakes() { return pastSlotWakes_; }

private:
    static bool onAlarm(gptimer_handle_t timer, const gptimer_alarm_event_data_t* edata, void* ctx);
    static uint64_t presentAt(uint64_t n) { return kFirstUs + (n * 1000000ULL) / kHz; }

    static gptimer_handle_t timer_;
    static TaskHandle_t loopTask_;
    static PresentHook hook_;
    static int64_t t0Us_;                 // esp_timer time at timer count 0
    static uint64_t slot_;                // the slot the next event belongs to (ISR)
    static bool nextIsPresent_;           // which of its two events is next (ISR)
    static volatile uint64_t renderSlotUs_;  // presentation time (esp_timer us) of the slot woken for
    static uint32_t waitTimeouts_;
    static uint32_t pastSlotWakes_;
    static volatile uint32_t leadUs_;     // the current render lead (the loop sets, the ISR reads)
};

}  // namespace esp32s3

#endif  // BLINKY_PLATFORM_ESP32S3
