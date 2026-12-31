/**
 * The online peak picker (blinky-things/audio/PeakPicker.h) against the paper's rule written out over the whole signal: every
 * step's event, its mean and its maximum, on random signals over the windows the chips use, then answers by construction.
 * Each must-fail mutant (PP_MUTANT 1-6) must fail here.
 */
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "audio/PeakPicker.h"

static int failures = 0;
#define CHECK(cond, ...)                                    \
    do {                                                    \
        if (!(cond)) {                                      \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                       \
            std::printf("\n");                              \
            failures++;                                     \
        }                                                   \
    } while (0)

template <int N>
static void against(int preMax, int preAvg, uint32_t gap, unsigned seed) {
    std::mt19937 rng(seed);
    PeakPicker<N> p;
    std::vector<float> x;
    bool any = false;
    uint32_t last = 0, t = 0xFFFFFF00u;   // the gap's clock wraps on the way
    int events = 0;
    for (int i = 0; i < 4000; i++) {
        // whole numbers below 2^24: sums are exact, ties and equalities are common
        x.push_back(rng() % 4 ? static_cast<float>(rng() % 6) : 8.0f * static_cast<float>(rng() % 8));
        t += rng() % 50 ? 1 : 3;   // a skip now and then
        const auto at = [&](int k) { return i - k >= 0 ? x[static_cast<size_t>(i - k)] : 0.0f; };
        bool peak = true;
        for (int k = 1; k <= preMax; k++) peak = peak && at(0) >= at(k);
        float sum = 0.0f;
        const int m = i < preAvg ? i : preAvg;   // the values there are
        for (int k = 0; k <= m; k++) sum += at(k);
        const float mean = preAvg ? sum / static_cast<float>(m + 1) : 0.0f, delta = 4.0f;
        const bool want = peak && at(0) > 0.0f && at(0) >= mean + delta && (!any || t - last >= gap);
        const bool got = p.step(at(0), delta, preMax, preAvg, gap, t);
        CHECK(got == want && p.mean() == mean && p.peak() == peak, "N %d step %d: event %d (%d), mean %g (%g)", N, i, got,
              want, p.mean(), mean);
        if (want) last = t, any = true, events++;
        if (failures > 20) return;
    }
    CHECK(events > 100, "N %d: %d events", N, events);
}

int main() {
    against<32>(4, 12, 5, 1);   // the onsets: 2 steps a frame
    against<6>(2, 6, 3, 2);     // kicks and high-band events: the ring exactly full
    against<8>(8, 3, 4, 3);
    against<4>(2, 0, 2, 4);     // no mean: delta alone
    {
        PeakPicker<6> p;   // a rise: its first step is the event, its top a peak in the gap
        for (uint32_t i = 0; i < 10; i++) p.step(0.0f, 1.0f, 2, 6, 3, i);
        CHECK(p.step(5.0f, 1.0f, 2, 6, 3, 10), "the first step over the threshold");
        CHECK(!p.step(9.0f, 1.0f, 2, 6, 3, 11) && p.peak(), "a higher one in the gap: no event, a peak");
        CHECK(!p.step(3.0f, 1.0f, 2, 6, 3, 12) && !p.peak(), "falling: neither");
        CHECK(!p.step(0.0f, 0.0f, 0, 0, 0, 40), "0 is never an event");
    }
    {
        PeakPicker<6> p;   // a steady sound at power-on
        int n = 0;
        for (uint32_t i = 0; i < 20; i++) n += p.step(5.0f, 1.0f, 2, 6, 3, i);
        CHECK(n == 0, "a steady sound from the first step: %d events", n);
    }
    if (failures) {
        std::printf("%d check(s) FAILED\n", failures);
        return 1;
    }
    std::printf("peak picker: all checks passed\n");
    return 0;
}
