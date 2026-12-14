/**
 * OnsetPeakLevel unit tests (blinky-things/audio/OnsetPeakLevel.h; COUPLED_RHYTHM_PLAN 7a), native C++ at -O1 and
 * -Ofast. Known answers from the header's two formulas:
 *   1. Before any peak, and whenever the share of the peak is below it, the delta is DELTA_MIN.
 *   2. The delta for a step comes from the steps before it; a peak sets the level at once, a lower step doesn't.
 *   3. The level falls by e in 4 s of steps (500), and a steady kick's delta stays between its share just after a kick
 *      and its share one period later.
 *   4. Scale-free above the floor: an ODF k times larger gives a delta k times larger.
 *   5. One bang at 2.5 times the music's peaks is forgotten within 4 s; the delta never rises while the ODF is 0.
 *   6. At another rate with its own floor (the kick picker's, 16 ms frames), skipped steps age the level as steps of
 *      silence do.
 * Must-fail mutants: OPL_MUTANT 1-7. CI builds this file once per mutant and requires a failure.
 *
 *   g++ -std=c++17 -O1 -I blinky-things tests/unit/test_onset_peak_level.cpp -o build/test_onset_peak_level
 */
#include <cmath>
#include <cstdio>

#include "audio/OnsetPeakLevel.h"

static int g_total = 0, g_failed = 0;
#define CHECK(c) do { g_total++; if (!(c)) { g_failed++; std::printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)
static bool near(float a, float b, float tol) { return std::fabs(a - b) <= tol; }
static constexpr float W = OnsetPeakLevel::WEIGHT_DEFAULT, FLOOR = OnsetPeakLevel::DELTA_MIN;

// n kicks of height h, `period` steps apart, over an ODF of 2 between them.
static void kicks(OnsetPeakLevel& p, int n, int period, float h) {
    for (int k = 0; k < n; k++) {
        for (int i = 0; i < period - 1; i++) p.step(2.0f);
        p.step(h);
    }
}

int main() {
    {   // 1. the floor
        OnsetPeakLevel p;
        CHECK(p.delta(W) == FLOOR);
        for (int i = 0; i < 2000; i++) p.step(3.0f);      // steady noise's scale: 3 * 0.215 < 4.5
        CHECK(p.delta(W) == FLOOR);
        CHECK(p.delta(0.0f) == FLOOR);
        p.step(40.0f);
        CHECK(p.delta(0.0f) == FLOOR);
        CHECK(p.delta(W) > FLOOR);
    }
    {   // 2. a peak counts from the next step on, whole; a lower step changes only by the decay
        OnsetPeakLevel p;
        CHECK(p.delta(0.5f) == FLOOR);
        p.step(60.0f);
        CHECK(near(p.delta(0.5f), 30.0f, 1e-4f));
        p.step(10.0f);
        CHECK(near(p.level(), 60.0f * OnsetPeakLevel::DECAY, 1e-3f));
        p.step(80.0f);
        CHECK(near(p.level(), 80.0f, 1e-4f));
    }
    {   // 3. the time constant: 500 steps of 8 ms
        OnsetPeakLevel p;
        p.step(100.0f);
        for (int i = 0; i < 500; i++) p.step(0.0f);
        CHECK(near(p.level(), 100.0f / std::exp(1.0f), 0.1f));
        OnsetPeakLevel q;                                  // 128 BPM: a kick every 59 steps
        kicks(q, 20, 59, 48.0f);
        CHECK(near(q.delta(W), W * 48.0f, 1e-3f));
        for (int i = 0; i < 58; i++) q.step(2.0f);
        CHECK(near(q.delta(W), W * 48.0f * std::exp(-58.0f * 0.002f), 0.02f));
    }
    {   // 4. scale-free above the floor
        OnsetPeakLevel a, b;
        kicks(a, 8, 59, 24.0f);
        kicks(b, 8, 59, 72.0f);
        CHECK(a.delta(W) > FLOOR);
        CHECK(near(b.delta(W) / a.delta(W), 3.0f, 1e-3f));
    }
    {   // 5. one bang over music at 40
        OnsetPeakLevel p;
        kicks(p, 10, 59, 40.0f);
        p.step(100.0f);
        float prev = p.delta(W);
        bool rose = false;
        for (int i = 0; i < 470; i++) {                    // 3.76 s
            p.step(0.0f);
            rose = rose || p.delta(W) > prev;
            prev = p.delta(W);
        }
        CHECK(!rose);
        CHECK(p.level() < 40.0f);
        CHECK(p.level() > 35.0f);
    }
    {   // 6. the kick picker's use
        constexpr float D2 = OnsetPeakLevel::DECAY * OnsetPeakLevel::DECAY;
        OnsetPeakLevel a, b;
        CHECK(a.delta(0.4f, 0.02f) == 0.02f);
        a.step(1.0f, D2);
        b.step(1.0f, D2);
        CHECK(near(a.delta(0.4f, 0.02f), 0.4f, 1e-6f));
        for (int i = 0; i < 250; i++) a.step(0.0f, D2);
        b.skip(250, D2);
        CHECK(near(a.level(), std::exp(-1.0f), 1e-3f));
        CHECK(near(a.level(), b.level(), 1e-4f));
        b.skip(40000, D2);
        CHECK(b.delta(0.4f, 0.02f) == 0.02f);
    }
    std::printf("%d/%d onset peak level checks passed\n", g_total - g_failed, g_total);
    return g_failed ? 1 : 0;
}
