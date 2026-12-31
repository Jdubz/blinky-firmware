/**
 * 4f, the phase correction weighted by S5 (blinky-things/audio/PhaseS5.h; docs/COUPLED_RHYTHM_PLAN_2026_12.md 5.3f),
 * native C++: known answers by construction.
 *
 *   1. The coupling: w (100 / pi) sin(pi d / 100) ms. 0 at d = 0; +-31.83 w at +-50 ms (not the linear 50 w); 0 at
 *      and beyond +-100 ms (the window); odd in d; |c| <= 0.95 x 100 / pi = 30.24 ms for any d and w <= CAP; the
 *      slope at 0 is w (9.84 ms at d = 10 ms with w = 1); 0 < c / d <= w inside the window (never past the event).
 *   2. The accuracy: w = 0 before any event and for s <= 0; w = s otherwise (S5's update: 0.95 after events on the
 *      predictions).
 *   3. The fold's gain: g0 under OFF and EVENTS; g0 (1 - w) under ON: 0.3 at w = 0, 0.015 at the cap (its 5% floor).
 *   4. The live offset: the nearest predicted bin (j P / n) and its copies one cycle either side, a tie to the earlier
 *      position; none without a pattern or a period.
 *   5. The closed loop with the fold's pull off: events every period at a constant d0 from the prediction; each event
 *      reads w before its own update, moves the phase by the coupling, and the next event's offset is d less the
 *      correction. The offsets equal the recurrence computed here in double (S5's update and the sine coupling,
 *      written out) and never change sign (no overshoot) for steps of 10, 40, 60 and 90 ms. Up to 60 ms they at least
 *      halve every 3 events once w is above 0.85, and are under 0.05 ms after 24; at 90 ms the accuracy gate closes (w
 *      0 within 6 events, about 60 ms left): an event that far is not trusted, and the fold keeps the step.
 *
 * Must-fail mutants (PS5_MUTANT, PhaseS5.h; CI builds this file once per mutant and requires a failure): 1 the linear
 * coupling (cases 1 and 5), 3 the gain 2 (cases 1 and 5: the loop overshoots), 5 the fold's weight without its floor
 * (case 3), 6 the sign reversed (cases 1 and 5). Mutants 2 (w after the event's own update) and 4 (the stale reference)
 * are in AudioTracker's call: the harness's invariants refuse them (tests/tracker/tracker_harness.cpp, PhaseCheck).
 *
 *   g++ -std=c++17 -O1 -I blinky-things tests/unit/test_phase_s5.cpp -o build/test_phase_s5
 */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "audio/PhaseS5.h"

static int failures = 0;
#define CHECK(cond, ...)                                    \
    do {                                                    \
        if (!(cond)) {                                      \
            failures++;                                     \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                       \
            std::printf("\n");                              \
        }                                                   \
    } while (0)

using PS = PhaseS5;
static bool near(double a, double b, double tol = 1e-4) { return std::fabs(a - b) <= tol; }

static void testCoupling() {
    CHECK(near(PS::eventCorrectionMs(1.0f, 0.0f), 0.0), "0 at d = 0");
    const double half = 100.0 / M_PI;   // 31.83 ms at d = 50 ms, w = 1
    CHECK(near(PS::eventCorrectionMs(1.0f, 50.0f), half, 1e-3), "+50 ms: %g, expected %g",
          PS::eventCorrectionMs(1.0f, 50.0f), half);
    CHECK(near(PS::eventCorrectionMs(0.6f, -50.0f), -0.6 * half, 1e-3), "-50 ms at w 0.6: %g",
          PS::eventCorrectionMs(0.6f, -50.0f));
    CHECK(PS::eventCorrectionMs(1.0f, 100.0f) == 0.0f && PS::eventCorrectionMs(1.0f, -100.0f) == 0.0f,
          "0 at the clamp");
    CHECK(PS::eventCorrectionMs(1.0f, 150.0f) == 0.0f && PS::eventCorrectionMs(1.0f, -400.0f) == 0.0f,
          "0 beyond the clamp (not this kick)");
    const double d = 10.0, want = (100.0 / M_PI) * std::sin(M_PI * d / 100.0);   // 9.84 ms
    CHECK(near(PS::eventCorrectionMs(1.0f, static_cast<float>(d)), want, 1e-3) && want < 10.0 && want > 9.8,
          "the slope near 0 is w: %g", PS::eventCorrectionMs(1.0f, static_cast<float>(d)));
    float worst = 0.0f;
    for (int i = -1200; i <= 1200; i++) {
        const float x = static_cast<float>(i) * 0.25f;
        const float c = PS::eventCorrectionMs(PS::CAP, x);
        CHECK(near(c, -PS::eventCorrectionMs(PS::CAP, -x), 1e-5), "odd in d at %g", x);
        if (x != 0.0f && std::fabs(x) < 100.0f)
            CHECK(c / x > 0.0f && c / x <= PS::CAP + 1e-6f, "0 < c / d <= w at %g: %g", x, c / x);
        if (std::fabs(c) > worst) worst = std::fabs(c);
    }
    CHECK(worst <= 0.95f * 100.0f / 3.14159265f + 1e-4f && worst > 30.0f, "the bound 30.24 ms, got %g", worst);
}

static void testWeight() {
    Synchrony s;
    CHECK(PS::weight(s) == 0.0f, "no event: w = 0");
    s.update(100.0f);   // beyond the clamp: cos(pi) = -1, s = -0.2
    CHECK(s.s < 0.0f && PS::weight(s) == 0.0f, "s <= 0: w = 0 (s %g)", s.s);
    Synchrony t;
    for (int i = 0; i < 60; i++) t.update(0.0f);
    CHECK(near(PS::weight(t), 0.95), "events on the predictions: w = the cap, got %g", PS::weight(t));
}

static void testFoldGain() {
    CHECK(PS::foldGain(PS::OFF, 0.3f, 0.9f) == 0.3f, "OFF: today's gain");
    CHECK(PS::foldGain(PS::EVENTS, 0.3f, 0.9f) == 0.3f, "EVENTS: today's gain");
    CHECK(near(PS::foldGain(PS::ON, 0.3f, 0.0f), 0.3), "ON at w 0: today's");
    CHECK(near(PS::foldGain(PS::ON, 0.3f, 0.5f), 0.15), "ON at w 0.5: 0.15");
    CHECK(near(PS::foldGain(PS::ON, 0.3f, PS::CAP), 0.015, 1e-6), "ON at the cap: the 5%% floor, got %g",
          PS::foldGain(PS::ON, 0.3f, PS::CAP));
}

struct Pattern {
    int n;
    std::vector<int> bins;
    int len() const { return n; }
    bool predicted(int j) const {
        for (int b : bins)
            if (b == j) return true;
        return false;
    }
};

static void testLiveOffset() {
    const Pattern beat{30, {0}}, bar{60, {0, 15, 30, 45}};
    float off = 99.0f;
    CHECK(PS::liveOffset(beat, 2.5f, 30.0f, off) && near(off, 2.5), "2.5 frames late: %g", off);
    CHECK(PS::liveOffset(beat, 28.0f, 30.0f, off) && near(off, -2.0), "2 frames before the next cycle's: %g", off);
    CHECK(PS::liveOffset(beat, 15.0f, 30.0f, off) && near(off, 15.0), "a tie: the earlier position (+15), got %g", off);
    CHECK(PS::liveOffset(bar, 31.0f, 60.0f, off) && near(off, 1.0), "the bar's third kick: %g", off);
    CHECK(PS::liveOffset(bar, 59.0f, 60.0f, off) && near(off, -1.0), "the next bar's first: %g", off);
    CHECK(PS::liveOffset(Pattern{32, {4}}, 0.5f, 64.0f, off) && near(off, -7.5), "bin 4 of 32 at 8 frames: %g", off);
    const Pattern none{0, {}};
    CHECK(!PS::liveOffset(none, 3.0f, 30.0f, off), "no pattern: none");
    CHECK(!PS::liveOffset(Pattern{30, {}}, 3.0f, 30.0f, off), "no predicted bin: none");
    CHECK(!PS::liveOffset(beat, 3.0f, 0.0f, off), "no period: none");
}

// The loop of case 5, written out in double: s' = min(s - 0.2 (s - cos(pi u)), 0.95), c = w (100 / pi) sin(pi u).
static void testLoop() {
    for (double d0 : {10.0, 40.0, 60.0, 90.0}) {
        Synchrony s;
        double ref_s = 0.0;
        long ref_n = 0;
        for (int i = 0; i < 40; i++) s.update(0.0f), ref_s = std::min(ref_s - 0.2 * (ref_s - 1.0), 0.95), ref_n++;
        double d = d0, dRef = d0;
        bool monotone = true, halving = true;
        double prev = d0;
        int zeroAt = -1;
        for (int k = 0; k < 24; k++) {
            const float w = PS::weight(s);
            if (w == 0.0f && zeroAt < 0) zeroAt = k;
            const double wRef = ref_n > 0 && ref_s > 0.0 ? ref_s : 0.0;
            const float c = PS::eventCorrectionMs(w, static_cast<float>(d));
            s.update(static_cast<float>(d));
            const double u = std::max(-1.0, std::min(1.0, dRef / 100.0));
            const double cRef = (std::fabs(u) < 1.0) ? wRef * (100.0 / M_PI) * std::sin(M_PI * u) : 0.0;
            ref_s = std::min(ref_s - 0.2 * (ref_s - std::cos(M_PI * u)), 0.95);
            d -= c;
            dRef -= cRef;
            CHECK(near(d, dRef, 1e-2), "step %g ms, event %d: %g against the recurrence's %g", d0, k, d, dRef);
            if (d * d0 < 0.0) monotone = false;
            if (k % 3 == 2) {
                if (w > 0.85f && std::fabs(d) > 0.5 * std::fabs(prev) + 1e-3) halving = false;
                prev = d;
            }
        }
        CHECK(monotone, "step %g ms: the offset changed sign (an overshoot)", d0);
        CHECK(halving, "step %g ms: the offset didn't halve every 3 events near the cap", d0);
        if (d0 < 80.0) {
            CHECK(std::fabs(d) < 0.05, "step %g ms: %g left after 24 events", d0, d);
            CHECK(zeroAt < 0, "step %g ms: the weight fell to 0 at event %d", d0, zeroAt);
        } else {   // too far for the events to be trusted: the gate closes and leaves the step to the fold
            CHECK(zeroAt >= 0 && zeroAt <= 6, "step %g ms: the weight should reach 0 within 6 events (%d)", d0, zeroAt);
            CHECK(d > 50.0 && d < d0, "step %g ms: %g left (part corrected, then handed back)", d0, d);
        }
    }
}

int main() {
    testCoupling();
    testWeight();
    testFoldGain();
    testLiveOffset();
    testLoop();
    if (failures) {
        std::printf("%d check(s) FAILED\n", failures);
        return 1;
    }
    std::printf("test_phase_s5: all checks passed\n");
    return 0;
}
