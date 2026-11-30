#pragma once
#include <Arduino.h>
#include <stdint.h>

/**
 * PresentStats — how the frames a hardware frame clock presents actually reach the wire
 * (owner, 2026-11-30: exactly 60 fps; docs/LED_FRAME_PACING_RESEARCH_2026_11.md).
 *
 *   frameClockHz      the clock's rate (0: free-running, no frame clock)
 *   framesLate        slots since boot with no new frame (a repeated frame): the renderer
 *                     hadn't staged one, or the wire was still busy. Never caught up later.
 *   presentIntervalUs mean interval between frames starting on the wire, last closed window
 *   presentErrMaxUs   the window's largest |interval - period| over frames that started on
 *                     consecutive slots (a late slot's double interval is framesLate's to count)
 *
 * Writers: the clock's ISR (lateSlotFromIsr) and the transmit task (noteStart); readers: json
 * info on the loop. Windows of WINDOW_US, like LoopMetrics'.
 */
namespace PresentStats {

constexpr uint32_t WINDOW_US = 5000000;

struct State {
    volatile uint32_t hz = 0;
    volatile uint32_t periodUs = 0;
    volatile uint32_t framesLate = 0;
    // The transmit task's window.
    uint32_t prevStartUs = 0;
    bool havePrev = false;
    uint32_t windowStartUs = 0;
    uint64_t intervalSum = 0;
    uint32_t intervalN = 0;
    uint32_t errMax = 0;
    // The last closed window (read by json info).
    volatile uint32_t lastIntervalUs = 0;
    volatile uint32_t lastErrMaxUs = 0;
};

inline State& state() {
    static State s;
    return s;
}

// The clock, once it runs.
inline void setClock(uint32_t hz, uint32_t periodUs) {
    state().periodUs = periodUs;
    state().hz = hz;
}

// The clock's ISR: a slot with no new frame.
inline void lateSlotFromIsr() { state().framesLate = state().framesLate + 1; }

// The transmit task: a clocked frame started on the wire at nowUs (micros()).
inline void noteStart(uint32_t nowUs) {
    State& s = state();
    if (s.havePrev) {
        const uint32_t interval = nowUs - s.prevStartUs;
        s.intervalSum += interval;
        s.intervalN++;
        const uint32_t period = s.periodUs;
        // Consecutive slots only: an interval near two periods is a late slot, counted there.
        if (period && interval < period + period / 2) {
            const uint32_t err = interval > period ? interval - period : period - interval;
            if (err > s.errMax) s.errMax = err;
        }
    } else {
        s.windowStartUs = nowUs;
    }
    s.prevStartUs = nowUs;
    s.havePrev = true;
    if (nowUs - s.windowStartUs >= WINDOW_US && s.intervalN) {
        s.lastIntervalUs = static_cast<uint32_t>(s.intervalSum / s.intervalN);
        s.lastErrMaxUs = s.errMax;
        s.intervalSum = 0;
        s.intervalN = 0;
        s.errMax = 0;
        s.windowStartUs = nowUs;
    }
}

inline uint32_t hz() { return state().hz; }
inline uint32_t framesLate() { return state().framesLate; }
inline uint32_t intervalUs() { return state().lastIntervalUs; }
inline uint32_t errMaxUs() { return state().lastErrMaxUs; }

}  // namespace PresentStats
