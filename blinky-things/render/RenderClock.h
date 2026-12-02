#pragma once
#include <Arduino.h>
#include <stdint.h>

/**
 * RenderClock — the time a frame is rendered for (owner, 2026-11-30: exactly 60 fps;
 * docs/LED_FRAME_PACING_RESEARCH_2026_11.md, §4: animation time is the slot's time).
 *
 * On a hardware frame clock (hal/PresentClock.h: the ESP32-S3's GPTimer, the nRF52840's RTC2) it
 * is the presentation time of the slot being rendered: the moment the frame will appear, on
 * millis()'s base (the ESP32-S3's esp_timer; the nRF52840's FreeRTOS tick, on the same crystal as
 * its RTC2). Generators advance by it (FrameClock), so dt is exactly the slot
 * period and motion speed is exact; the renderer reads the audio at it (AudioListener::read).
 *
 * Free-running (a chip whose clock didn't start) it is millis(), in
 * microseconds: the same dt as before the frame clock, to the millisecond, so those builds
 * behave exactly as they did.
 *
 * The loop task only (the renderer): setSlot() before rendering, nowUs()/nowMs() while it does.
 */
namespace RenderClock {

struct State {
    volatile bool clocked = false;
    volatile uint64_t slotUs = 0;  // the slot's presentation time, esp_timer microseconds
};

inline State& state() {
    static State s;
    return s;
}

// The frame clock, each slot: the presentation time of the frame about to be rendered.
inline void setSlot(uint64_t presentUs) {
    State& s = state();
    s.slotUs = presentUs;
    s.clocked = true;
}

inline bool clocked() { return state().clocked; }

// For FrameClock: modular microseconds (only differences are used).
inline uint32_t nowUs() {
    const State& s = state();
    return s.clocked ? static_cast<uint32_t>(s.slotUs) : static_cast<uint32_t>(millis() * 1000u);
}

// For millisecond consumers on the same base as millis() (the audio read's staleness and phase).
inline uint32_t nowMs() {
    const State& s = state();
    return s.clocked ? static_cast<uint32_t>(s.slotUs / 1000u) : static_cast<uint32_t>(millis());
}

}  // namespace RenderClock
