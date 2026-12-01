#pragma once
#include "RenderClock.h"
#include <Arduino.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/**
 * HitLayer — the late hit layer and the hit clock (owner, 2026-11-30: "prototype the hit layer
 * with timestamps and catch-up"; docs/LED_FRAME_PACING_RESEARCH_2026_11.md §6 (b)).
 *
 * On the frame clock a frame's body is rendered PresentClock::leadUs() before its slot. A hit decided after
 * that would wait a whole slot. The layer shows it in this frame anyway: at the present event the
 * LED transmit task asks liftFor() for the newest hit the body hasn't drawn, and lifts every
 * pixel of the staged frame toward the strip's brightness by
 *     a = strength% x hit strength x exp(-(now - hit time) / tau)
 * a flash that costs a few microseconds. The body draws the hit's full response from the next
 * frame, from the hit's own time (HitClock::since): envelopes start already decayed by the time
 * since the hit, so the layer hands over to them rather than adding a second pulse.
 *
 * A prototype: one global flash for every generator. Generator-specific instant layers are a
 * visual decision for later.
 *
 * Console (runtime only, not saved):  hitlayer            the strength %, tau and stats
 *                                     hitlayer <0-100>    set the strength % (0: off)
 */
namespace HitLayer {

struct State {
    volatile uint8_t strengthPct = 35;
    float tauS = 0.06f;
    volatile uint32_t applied = 0;     // frames the layer lifted
    volatile uint64_t ageSumUs = 0;    // sum of (present - hit) over those, us
    volatile uint32_t ageMaxUs = 0;
};

inline State& state() {
    static State s;
    return s;
}

// The lift for a hit of `strength` that happened at hitUs, shown at nowUs: 0..1 (0: none).
// Counted when non-zero (the transmit task applies it).
inline float liftFor(float strength, uint32_t hitUs, uint32_t nowUs) {
    State& st = state();
    if (st.strengthPct == 0 || !(strength > 0.0f)) return 0.0f;
    const uint32_t age = nowUs - hitUs;
    if (age > 200000u) return 0.0f;  // a stale or wrapped time: no flash
    float a = (st.strengthPct * 0.01f) * strength * expf(-static_cast<float>(age) * 1e-6f / st.tauS);
    if (a > 1.0f) a = 1.0f;
    if (a < 0.01f) return 0.0f;
    st.applied = st.applied + 1;
    st.ageSumUs = st.ageSumUs + age;
    if (age > st.ageMaxUs) st.ageMaxUs = age;
    return a;
}

inline bool handleCommand(const char* cmd, Print& out) {
    if (strncmp(cmd, "hitlayer", 8) != 0 || (cmd[8] != '\0' && cmd[8] != ' ')) return false;
    State& st = state();
    const char* arg = cmd + 8;
    while (*arg == ' ') arg++;
    if (*arg) {
        char* end = nullptr;
        const long v = strtol(arg, &end, 10);
        if (end == arg || *end != '\0' || v < 0 || v > 100) {
            out.println(F("{\"error\":\"usage: hitlayer [0-100]\"}"));
            return true;
        }
        st.strengthPct = static_cast<uint8_t>(v);
    }
    // active: whether the layer runs at all (only on the frame clock; free-running builds,
    // the nRF52840 among them, have no late layer whatever the strength says).
    out.print(F("{\"active\":"));
    out.print(RenderClock::clocked() ? F("true") : F("false"));
    out.print(F(",\"strengthPct\":"));
    out.print(st.strengthPct);
    out.print(F(",\"tauMs\":"));
    out.print(static_cast<uint32_t>(st.tauS * 1000.0f));
    out.print(F(",\"applied\":"));
    out.print(st.applied);
    out.print(F(",\"ageMeanUs\":"));
    out.print(static_cast<uint32_t>(st.applied ? st.ageSumUs / st.applied : 0));
    out.print(F(",\"ageMaxUs\":"));
    out.print(st.ageMaxUs);
    out.println(F("}"));
    return true;
}

}  // namespace HitLayer

#include "HitClock.h"  // the body's side of the same hit
