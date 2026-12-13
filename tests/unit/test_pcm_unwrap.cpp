/**
 * PcmUnwrap unit tests (blinky-things/audio/PcmUnwrap.h) — native C++.
 *
 * The converter is modelled as a 16-bit truncation of the true signal. Checked: in range the
 * output is the input; past full scale the true signal comes back exactly, on both sides and at
 * several turns; a kick over a hat keeps the hat; a step that breaks the method's rule is dropped
 * after MAX_HOLD samples; a splice after reset() starts clean; the counters.
 *
 * Compile and run (CI: pr-validation.yml, "Tracker Harness"):
 *   g++ -std=c++17 -O1 -g -fsanitize=undefined,address -Iblinky-things \
 *     tests/unit/test_pcm_unwrap.cpp -o build/test_pcm_unwrap && build/test_pcm_unwrap
 */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>

#include "audio/PcmUnwrap.h"

static int g_failed = 0;
#define EXPECT(cond, ...) do { if (!(cond)) { g_failed++; std::printf("  FAIL %s:%d ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static int16_t wrap(int32_t v) { return (int16_t)(uint16_t)((uint32_t)v & 0xFFFFu); }
static int32_t sine(double amp, double hz, int n) { return (int32_t)std::lround(amp * std::sin(2 * M_PI * hz * n / 16000.0)); }

// Feeds the wrapped signal; returns how many samples came back wrong.
template <class F> static int wrong(PcmUnwrap& u, int n, F truth) {
    int bad = 0;
    for (int i = 0; i < n; i++) if (u.next(wrap(truth(i))) != truth(i)) bad++;
    return bad;
}

int main() {
    {   // In range, to the last count on both sides: untouched, nothing counted.
        PcmUnwrap u;
        EXPECT(wrong(u, 16000, [](int i) { return sine(32767, 440, i); }) == 0, "in range changed");
        EXPECT(u.next(-32768) == -32768, "the lowest sample changed");
        EXPECT(u.excursions() == 0 && u.resyncs() == 0, "counted %u", (unsigned)u.excursions());
    }
    {   // Past full scale, with the S3's DC offset: exact, both sides, up to 3x (more than one turn).
        for (double amp : {40000.0, 65000.0, 98000.0}) {
            for (double hz : {30.0, 60.0, 150.0}) {
                PcmUnwrap u;
                const int bad = wrong(u, 16000, [&](int i) { return sine(amp, hz, i) + 1240; });
                EXPECT(bad == 0, "amp %.0f at %.0f Hz: %d wrong", amp, hz, bad);
                EXPECT(u.resyncs() == 0 && u.excursions() >= 2 * hz - 2, "%.0f Hz: %u excursions", hz, (unsigned)u.excursions());
            }
        }
    }
    {   // A loud kick with a hat on it: the hat's own samples survive.
        PcmUnwrap u;
        EXPECT(wrong(u, 8000, [](int i) { return sine(45000, 50, i) + sine(4000, 7000, i); }) == 0, "the hat was lost");
    }
    {   // A step past half the range can't be told from a wrap: wrong for MAX_HOLD samples, then right.
        PcmUnwrap u;
        u.next(-20000);
        int bad = 0;
        for (int i = 0; i < 1000; i++) if (u.next(20000) != 20000) bad++;
        EXPECT(bad == PcmUnwrap::MAX_HOLD, "off for %d samples", bad);
        EXPECT(u.resyncs() == 1 && u.excursions() == 1, "%u resyncs", (unsigned)u.resyncs());
    }
    {   // Audio lost in between: after reset() the same step is taken as it is.
        PcmUnwrap u;
        u.next(-20000);
        u.reset();
        EXPECT(u.next(20000) == 20000 && u.excursions() == 0, "the splice was unwrapped");
    }
    std::printf(g_failed ? "%d FAILED\n" : "PcmUnwrap: all passed\n", g_failed);
    return g_failed ? 1 : 0;
}
