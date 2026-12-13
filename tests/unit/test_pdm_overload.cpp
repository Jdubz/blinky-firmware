/**
 * PdmOverload unit tests (blinky-things/audio/PdmOverload.h) — native C++.
 *
 * On recorded flips of the test box's chip (pdm_overload_samples.h): after the repair the wave
 * never goes from the top to the bottom rail in a few samples, the samples changed are only the
 * flips', and they read the mic's limit. On made signals: below the mic's limit everything comes
 * back bit for bit, the true negative rail stays, a loud high tone is damaged for at most SMEAR
 * samples at a time, a stuck rail is let go after MAX_HOLD, and a splice isn't a flip.
 *
 * Compile and run (CI: pr-validation.yml, "Tracker Harness"):
 *   g++ -std=c++17 -O1 -g -fsanitize=undefined,address -Iblinky-things \
 *     tests/unit/test_pdm_overload.cpp -o build/test_pdm_overload && build/test_pdm_overload
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>

#include "audio/PdmOverload.h"
#include "pdm_overload_samples.h"

static int g_failed = 0;
#define EXPECT(cond, ...) do { if (!(cond)) { g_failed++; std::printf("  FAIL %s:%d ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static constexpr int kRun = 8;  // a flip's smear and a little more; real falls take 20 samples or more

// Falls from above TOP to the rail within kRun samples: what a flip looks like.
static int flipsIn(const int16_t* x, int n) {
    int c = 0;
    for (int i = 1; i < n; i++) {
        if (x[i] > PdmOverload::RAIL || x[i - 1] <= PdmOverload::RAIL) continue;
        int16_t top = -32768;
        for (int k = std::max(0, i - kRun); k < i; k++) top = std::max(top, x[k]);
        if (top > PdmOverload::TOP) c++;
    }
    return c;
}

static void recorded(const char* name, const int16_t* x, int flips) {
    constexpr int N = 768;
    PdmOverload p;
    int16_t y[N];
    int changed = 0, notLimit = 0;
    for (int i = 0; i < N; i++) {
        y[i] = p.next(x[i]);
        if (y[i] != x[i]) { changed++; if (y[i] != PdmOverload::LIMIT) notLimit++; }
    }
    EXPECT(flipsIn(x, N) > 0, "%s: no flip in the recording", name);
    EXPECT(flipsIn(y, N) == 0, "%s: %d flips left", name, flipsIn(y, N));
    EXPECT((int)p.flips() == flips, "%s: %u flips, not %d", name, (unsigned)p.flips(), flips);
    EXPECT(p.falseHolds() == 0, "%s: %u false holds", name, (unsigned)p.falseHolds());
    EXPECT(changed > 0 && notLimit == 0, "%s: %d changed, %d not to the limit", name, changed, notLimit);
    // The true negative peaks stay: the rail is still reached.
    EXPECT(*std::min_element(y, y + N) <= PdmOverload::RAIL, "%s: the negative rail was lost", name);
}

static double sine(double amp, double hz, int n) { return amp * std::sin(2 * M_PI * hz * n / 16000.0); }

int main() {
    recorded("dubstep", kDubstep, 5);
    recorded("dubstep b", kDubstepB, 4);
    recorded("ambience", kAmbience, 4);
    recorded("ambience b", kAmbienceB, 4);

    {   // Loud music under the mic's limit, a snare's highs on top: untouched, nothing counted.
        PdmOverload p;
        int bad = 0;
        for (int i = 0; i < 32000; i++) {
            const int16_t x = (int16_t)std::lround(sine(20000, 55, i) + sine(5000, 1900, i) + sine(2900, 6100, i));
            if (p.next(x) != x) bad++;
        }
        EXPECT(bad == 0 && p.flips() == 0, "%d changed, %u flips", bad, (unsigned)p.flips());
    }
    {   // The negative rail reached the honest way, down through the middle: kept.
        PdmOverload p;
        int bad = 0;
        for (int i = 0; i < 16000; i++) {
            const int16_t x = (int16_t)std::lround(std::max(-31000.0, std::min(28000.0, sine(60000, 50, i))));
            if (p.next(x) != x) bad++;
        }
        EXPECT(bad == 0 && p.flips() == 0, "%d changed, %u flips", bad, (unsigned)p.flips());
    }
    {   // A full-scale 3 kHz tone falls as fast as a flip: the output must still follow it.
        PdmOverload p;
        int run = 0, worst = 0;
        for (int i = 0; i < 16000; i++) {
            const int16_t x = (int16_t)std::lround(sine(27000, 3000, i));
            run = p.next(x) == x ? 0 : run + 1;
            worst = std::max(worst, run);
        }
        EXPECT(p.flips() > 0 && worst <= PdmOverload::SMEAR, "%d samples held in a row", worst);
    }
    {   // A rail that never ends (a dead mic): let go after MAX_HOLD.
        PdmOverload p;
        p.next(27000);
        int held = 0;
        for (int i = 0; i < 2000; i++) if (p.next(-31000) != -31000) held++;
        EXPECT(held == PdmOverload::MAX_HOLD && p.falseHolds() == 1, "held %d", held);
    }
    {   // A click that lands off the rail: held for SMEAR samples, no more.
        PdmOverload p;
        p.next(27000);
        int held = 0;
        for (int i = 0; i < 200; i++) if (p.next(0) != 0) held++;
        EXPECT(held == PdmOverload::SMEAR && p.falseHolds() == 1, "held %d", held);
    }
    {   // A fall just as fast from lower down isn't a flip: only the top flips.
        PdmOverload p;
        p.next(PdmOverload::TOP);
        EXPECT(p.next(-31000) == -31000 && p.flips() == 0, "a fall from below the top was held");
    }
    {   // Audio lost between two samples: not a fall.
        PdmOverload p;
        p.next(27000);
        p.reset();
        EXPECT(p.next(-31000) == -31000 && p.flips() == 0, "a splice was held");
    }
    if (g_failed) { std::printf("%d FAILED\n", g_failed); return 1; }
    std::printf("PdmOverload: all passed\n");
    return 0;
}
