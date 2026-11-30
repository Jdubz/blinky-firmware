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
 *   - render (T(n) - kLeadUs): wakes the loop task blocked in waitRenderSlot(), which sets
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
 *                                         timer (the caller logs it and the loop free-runs)
 *   loop():   PresentClock::waitRenderSlot()   instead of LoopTick::wait()
 *
 * The loop task's notifications are this clock's (LoopTick is not started alongside it).
 * Compiled through BlinkyImplementations.h (PresentClock.cpp).
 */
namespace esp32s3 {

class PresentClock {
public:
    static constexpr uint32_t kHz = 60;
    // Render lead: the slot's frame is rendered this long before it appears. The S3 renders 64
    // LEDs in 0.4-1.4 ms; json info renderLeadUs and framesLate show the margin.
    static constexpr uint32_t kLeadUs = 4000;
    // The first slot this long after begin(): setup's tail runs first.
    static constexpr uint32_t kFirstUs = 50000;

    using PresentHook = BaseType_t (*)();

    static bool begin(PresentHook hook);
    static bool active() { return timer_ != nullptr; }
    // Block until the next render event (at most 100 ms: the watchdog), then set RenderClock to
    // that slot's presentation time. A render that missed its slot finds the next event already
    // pending and returns at once: it renders for the next slot, never the missed one.
    static void waitRenderSlot();
    // Render waits that timed out (the clock stopped): json info, never expected.
    static uint32_t waitTimeouts() { return waitTimeouts_; }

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
};

}  // namespace esp32s3

#endif  // BLINKY_PLATFORM_ESP32S3
