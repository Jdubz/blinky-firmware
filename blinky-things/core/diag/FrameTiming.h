#pragma once

#include <Arduino.h>
#include <math.h>

/**
 * FrameTiming — the render loop's frame interval in microseconds: count, mean, standard
 * deviation (the jitter), min and max over windows of WINDOW_US, for `json frametime`.
 *
 * json info's fps / minFrameMs / maxFrameMs (LoopMetrics) are whole milliseconds; the
 * dual-core split's bench gate 1 (docs/NEXTGEN_ESP32S3_PLAN.md: render fps and frame-time
 * jitter with the listener at full load match a build with audio disabled) needs the spread
 * at the ESP32-S3's ~4 ms frame. On the nRF52840 micros() is the FreeRTOS tick (1024 Hz,
 * ~977 us steps; the DWT cycle counter stays off), so there these figures are quantized to ~1 ms.
 *
 * Loop task only (tick() and the reader): no locking.
 */
namespace FrameTiming {

constexpr uint32_t WINDOW_US = 5000000;

struct Window {
    uint32_t frames;    // intervals measured
    uint32_t spanUs;    // how long the window ran
    uint32_t meanUs;
    uint32_t sdUs;      // standard deviation of the interval
    uint32_t minUs;
    uint32_t maxUs;
};

struct State {
    uint32_t prevUs = 0;
    bool havePrev = false;
    uint32_t startUs = 0;
    uint32_t n = 0;
    uint64_t sum = 0;
    uint64_t sumSq = 0;
    uint32_t minUs = UINT32_MAX;
    uint32_t maxUs = 0;
    Window last = {0, 0, 0, 0, 0, 0};  // the last closed window (all 0 until one closes)
};

inline State& state() {
    static State s;
    return s;
}

// Once per loop iteration, with micros().
inline void tick(uint32_t nowUs) {
    State& s = state();
    if (!s.havePrev) {
        s.havePrev = true;
        s.prevUs = nowUs;
        s.startUs = nowUs;
        return;
    }
    const uint32_t d = nowUs - s.prevUs;
    s.prevUs = nowUs;
    s.n++;
    s.sum += d;
    s.sumSq += static_cast<uint64_t>(d) * d;
    if (d < s.minUs) s.minUs = d;
    if (d > s.maxUs) s.maxUs = d;
    const uint32_t span = nowUs - s.startUs;
    if (span < WINDOW_US) return;
    const double mean = static_cast<double>(s.sum) / s.n;  // n >= 1: this tick counted
    double var = static_cast<double>(s.sumSq) / s.n - mean * mean;
    if (var < 0.0) var = 0.0;  // rounding of a near-constant interval: the true variance is ~0
    s.last.frames = s.n;
    s.last.spanUs = span;
    s.last.meanUs = static_cast<uint32_t>(mean + 0.5);
    s.last.sdUs = static_cast<uint32_t>(sqrt(var) + 0.5);
    s.last.minUs = s.minUs;
    s.last.maxUs = s.maxUs;
    s.startUs = nowUs;
    s.n = 0;
    s.sum = 0;
    s.sumSq = 0;
    s.minUs = UINT32_MAX;
    s.maxUs = 0;
}

inline const Window& last() { return state().last; }

// {"frames":N,"spanUs":..,"fps":..,"meanUs":..,"sdUs":..,"minUs":..,"maxUs":..}
inline void printJson(Print& out) {
    const Window& w = last();
    out.print(F("{\"frames\":"));
    out.print(w.frames);
    out.print(F(",\"spanUs\":"));
    out.print(w.spanUs);
    out.print(F(",\"fps\":"));
    out.print(w.spanUs ? w.frames * 1e6f / w.spanUs : 0.0f, 1);  // 0 = no window closed yet
    out.print(F(",\"meanUs\":"));
    out.print(w.meanUs);
    out.print(F(",\"sdUs\":"));
    out.print(w.sdUs);
    out.print(F(",\"minUs\":"));
    out.print(w.minUs);
    out.print(F(",\"maxUs\":"));
    out.print(w.maxUs);
    out.println(F("}"));
}

}  // namespace FrameTiming
