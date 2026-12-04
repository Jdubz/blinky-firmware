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
 *
 * Why each late slot was late (lateBy, diagnostics, 2026-12-04: rare framesLate=1 on the box's
 * nRF52840 with no firmware change in the render path), and the render timing at the last one:
 *   RenderHeldOff  the render event ran too close to (or after) its slot's prepare/present: its
 *                  interrupt was held off (the SoftDevice, a flash write)
 *   PrepareLate    the prepare/present event ran so late the next slot's had come
 *   Skipped        an event's time passed before the ISR ran at all (skip-ahead)
 *   NotStaged      at the prepare the renderer hadn't staged a fresh frame (the render ran past
 *                  its lead: started late, or took longer than the lead)
 *   WireBusy       at the prepare the previous frame was still on the wire
 *   ArmedTooLate   armed for the hardware start, but after the present had passed
 */
namespace PresentStats {

enum class Late : uint8_t { RenderHeldOff = 0, PrepareLate, Skipped, NotStaged, WireBusy, ArmedTooLate, kCount };
constexpr uint8_t kLateKinds = static_cast<uint8_t>(Late::kCount);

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
    // The renderer's work per frame (render + show(), the loop task): the render lead must
    // cover it. Window max (WINDOW_US) and the max since boot.
    uint32_t renderWindowStartUs = 0;
    uint32_t renderMax = 0;
    volatile uint32_t lastRenderMaxUs = 0;
    volatile uint32_t renderMaxEverUs = 0;
    // A decaying peak of the render time (each frame: max(this frame, peak - peak/16384), so a
    // peak fades over ~16k frames, ~4.5 min at 60 fps: long enough that Fire's rare bursts stay
    // covered between them): what the frame clock sizes its lead from. In us << 8: in whole us
    // the decay step (peak >> 14) is 0 for any peak under 16 ms, and the peak never fell.
    volatile uint32_t renderPeakQ8 = 0;
    // Late-slot attribution (diagnostics).
    volatile uint32_t lateBy[kLateKinds] = {0};
    volatile uint32_t lastRenderUs = 0;        // the loop's last frame (render + show)
    volatile uint32_t leadUs = 0;              // the frame clock's render lead in force
    volatile uint8_t lastLateWhy = 0xFF;       // 0xFF: none yet
    volatile uint32_t lastLateRenderUs = 0;    // the last render before the late slot
    volatile uint32_t lastLateRenderPeakUs = 0;
    volatile uint32_t lastLateLeadUs = 0;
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

// The clock's ISR: a slot with no new frame, and why.
inline void lateSlotFromIsr(Late why) {
    State& s = state();
    s.framesLate = s.framesLate + 1;
    const uint8_t k = static_cast<uint8_t>(why);
    if (k < kLateKinds) s.lateBy[k] = s.lateBy[k] + 1;
    s.lastLateWhy = k;
    s.lastLateRenderUs = s.lastRenderUs;
    s.lastLateRenderPeakUs = s.renderPeakQ8 >> 8;
    s.lastLateLeadUs = s.leadUs;
}

// The frame clock: the render lead it now schedules with.
inline void noteLead(uint32_t us) { state().leadUs = us; }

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

// The loop task: one frame's render took `us` (ending at nowUs).
inline void noteRender(uint32_t us, uint32_t nowUs) {
    State& s = state();
    const uint32_t decayed = s.renderPeakQ8 - (s.renderPeakQ8 >> 14);
    const uint32_t q = (us > 0xFFFFFFu ? 0xFFFFFFu : us) << 8;  // a render past 16 s saturates
    s.renderPeakQ8 = q > decayed ? q : decayed;
    s.lastRenderUs = us;
    if (us > s.renderMax) s.renderMax = us;
    if (us > s.renderMaxEverUs) s.renderMaxEverUs = us;
    if (nowUs - s.renderWindowStartUs >= WINDOW_US) {
        s.lastRenderMaxUs = s.renderMax;
        s.renderMax = 0;
        s.renderWindowStartUs = nowUs;
    }
}

inline uint32_t renderMaxUs() { return state().lastRenderMaxUs; }
inline uint32_t renderPeakUs() { return state().renderPeakQ8 >> 8; }
// The frame clock, at start: the peak begins conservative and decays toward the measured one.
// From zero, the first quiet frames (no hits yet) would size the lead to its minimum and the
// first burst would miss its slot (one late frame per boot, seen on the box 2026-11-30).
inline void seedRenderPeak(uint32_t us) {
    const uint32_t q = (us > 0xFFFFFFu ? 0xFFFFFFu : us) << 8;
    if (q > state().renderPeakQ8) state().renderPeakQ8 = q;
}
inline uint32_t renderMaxEverUs() { return state().renderMaxEverUs; }
inline uint32_t hz() { return state().hz; }
inline uint32_t framesLate() { return state().framesLate; }
inline uint32_t lateBy(uint8_t k) { return k < kLateKinds ? state().lateBy[k] : 0; }
inline uint8_t lastLateWhy() { return state().lastLateWhy; }
inline uint32_t lastLateRenderUs() { return state().lastLateRenderUs; }
inline uint32_t lastLateRenderPeakUs() { return state().lastLateRenderPeakUs; }
inline uint32_t lastLateLeadUs() { return state().lastLateLeadUs; }
inline uint32_t intervalUs() { return state().lastIntervalUs; }
inline uint32_t errMaxUs() { return state().lastErrMaxUs; }

}  // namespace PresentStats
