/**
 * BandNoiseFloor unit tests (blinky-things/audio/BandNoiseFloor.h; COUPLED_RHYTHM_PLAN 5.3o), native C++. Known answers
 * from the header's formula, a windowed minimum of the smoothed band:
 *   1. Before any step the floor is 0; a constant band's floor is that constant from its first step on.
 *   2. Sounds shorter than the window leave the floor on the level between them, however loud they are.
 *   3. A level that drops is followed as the smoothing lets it; one that rises is followed exactly, within the window
 *      (WINDOWS + 1 sub-windows at most) and not before WINDOWS - 1 of them.
 *   4. One low step barely moves it: the minimum is of the smoothed band.
 *   5. Bands don't mix; reset() forgets.
 * Must-fail mutants: BNF_MUTANT 1-4. CI builds this file once per mutant and requires a failure.
 *
 *   g++ -std=c++17 -O1 -I blinky-things tests/unit/test_band_noise_floor.cpp -o build/test_band_noise_floor
 */
#include <cmath>
#include <cstdio>

#include "audio/BandNoiseFloor.h"

static int g_total = 0, g_failed = 0;
#define CHECK(c) do { g_total++; if (!(c)) { g_failed++; std::printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)
static bool near(float a, float b, float tol) { return std::fabs(a - b) <= tol; }

using Floor = BandNoiseFloor<2>;
static constexpr int SUB = Floor::STEPS, WINDOW = Floor::WINDOWS * SUB;

static void hold(Floor& f, float a, float b, int steps) {
    const float s[2] = {a, b};
    for (int i = 0; i < steps; i++) f.step(s);
}

int main() {
    {   // 1
        Floor f;
        CHECK(f.floor(0) == 0.0f && f.floor(1) == 0.0f);
        hold(f, 3.0f, 7.0f, 1);
        CHECK(f.floor(0) == 3.0f && f.floor(1) == 7.0f);
        hold(f, 3.0f, 7.0f, 3 * WINDOW);
        CHECK(near(f.floor(0), 3.0f, 1e-4f) && near(f.floor(1), 7.0f, 1e-4f));   // 5: bands apart
    }
    {   // 2: a hit of 50 times the level for 10 steps in every 50, over 20 s
        Floor f;
        hold(f, 1.0f, 1.0f, WINDOW);
        float least = 9.0f, most = 0.0f;
        for (int k = 0; k < 50; k++) {
            for (int i = 0; i < 50; i++) {
                hold(f, i < 10 ? 50.0f : 1.0f, 1.0f, 1);
                least = std::fmin(least, f.floor(0));
                most = std::fmax(most, f.floor(0));
            }
        }
        // 40 steps after a hit the smoothed band is back to 1 + 49 * 0.85^40 = 1.07
        CHECK(least >= 0.999f && most < 1.1f);
    }
    {   // 3: up
        Floor f;
        hold(f, 1.0f, 1.0f, 2 * WINDOW);
        hold(f, 4.0f, 1.0f, (Floor::WINDOWS - 1) * SUB);
        CHECK(near(f.floor(0), 1.0f, 0.5f));
        hold(f, 4.0f, 1.0f, 2 * SUB);
        CHECK(near(f.floor(0), 4.0f, 0.01f) && near(f.floor(1), 1.0f, 1e-4f));
        // down: the smoothed band is 1 + 3 * 0.85^n after n steps
        hold(f, 1.0f, 1.0f, 10);
        CHECK(near(f.floor(0), 1.0f + 3.0f * std::pow(Floor::SMOOTH, 10.0f), 0.01f));
        hold(f, 1.0f, 1.0f, 60);
        CHECK(near(f.floor(0), 1.0f, 0.01f));
    }
    {   // 4: one step at 0
        Floor f;
        hold(f, 2.0f, 2.0f, WINDOW);
        hold(f, 0.0f, 2.0f, 1);
        CHECK(near(f.floor(0), 2.0f * Floor::SMOOTH, 1e-3f));
        hold(f, 2.0f, 2.0f, WINDOW + SUB);
        CHECK(near(f.floor(0), 2.0f, 1e-3f));   // and it is forgotten
        f.reset();
        CHECK(f.floor(0) == 0.0f);
    }
    std::printf("%d checks, %d failed (BNF_MUTANT %d)\n", g_total, g_failed, BNF_MUTANT);
    return g_failed ? 1 : 0;
}
