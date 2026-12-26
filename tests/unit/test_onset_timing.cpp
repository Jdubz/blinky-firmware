/**
 * The onset STFT's cost window (SharedSpectralAnalysis::getOnsetUs / getOnsetMaxUs, `json info`):
 * its per-frame mean and maximum over each 5 s window, published when the window closes, the
 * accumulators reset for the next one.
 *
 * test_onset_stft.py runs this path in the tracker harness, whose clock doesn't move during the
 * onset computation, so every measured cost there is 0 and no test read the getters. Here a fake
 * clock gives each frame a known onset cost (process() reads the fine cost clock, costTicks(), before
 * and after the onset frames, at 16 ticks per us as TIMER4 on the nRF52840) and moves millis() 16 ms a
 * frame:
 *   - nothing is published before the first window closes (both getters 0);
 *   - the frame at which 5 s has passed closes the window: mean = sum / frames (integer), max;
 *   - the next window starts empty: its mean and max are its own frames' only (a short cheap
 *     window after an expensive one doesn't carry the old maximum).
 *
 * Build and run (as CI, pr-validation.yml "Onset STFT cost window"):
 *   g++ -std=c++17 -Wall -Wextra -Werror -O1 -g -fsanitize=undefined -fno-sanitize-recover=all \
 *     -DBLINKY_HOST_HARNESS -DARDUINO_ARCH_NRF52 -DBLINKY_PLATFORM_NRF52840 -Iblinky-simulator/include \
 *     -Iblinky-things tests/unit/test_onset_timing.cpp blinky-things/audio/SharedSpectralAnalysis.cpp \
 *     blinky-things/types/BlinkyAssert.cpp -o build/test_onset_timing && build/test_onset_timing
 */
#include <cstdint>
#include <cstdio>

#include "audio/SharedSpectralAnalysis.h"
#include "types/BlinkyAssert.h"

static int g_total = 0;
static int g_failed = 0;
#define CHECK(cond, ...)                                     \
    do {                                                     \
        g_total++;                                           \
        if (!(cond)) {                                       \
            g_failed++;                                      \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                        \
            std::printf("\n");                               \
        }                                                    \
    } while (0)

// process() reads costTicks() twice a frame, around the onset frames: the first read returns the
// frame's start, the second the start plus its cost, in ticks of kTicksPerUs. micros() is never the
// cost clock: a read of it is counted and fails the frame.
class FakeClock : public ISystemTime {
public:
    static constexpr uint32_t kTicksPerUs = 16;
    uint32_t ms = 0;
    uint32_t us = 0;
    uint32_t cost = 0;
    mutable int reads = 0;
    mutable int microsReads = 0;
    uint32_t millis() const override { return ms; }
    uint32_t micros() const override { microsReads++; return us; }
    uint32_t costTicks() const override {
        // The start is offset so that a tick count wraps inside the window (uint32 differences).
        const uint32_t start = us * kTicksPerUs + 0xFFF00000u;
        return (reads++ % 2 == 0) ? start : start + cost * kTicksPerUs + (kTicksPerUs - 1);
    }
    uint32_t costTicksPerUs() const override { return kTicksPerUs; }
    void delay(uint32_t) override {}
    void delayMicroseconds(uint32_t) override {}
    void disableInterrupts() override {}
    void enableInterrupts() override {}
};

static SharedSpectralAnalysis g_sp;   // large: not on the stack

// One spectral frame at `ms` whose onset STFT costs `cost` us.
static void frameAt(FakeClock& clk, uint32_t ms, uint32_t cost) {
    static int16_t zeros[SpectralConstants::FFT_SIZE] = {0};
    clk.ms = ms;
    clk.us = ms * 1000u;
    clk.cost = cost;
    const int reads = clk.reads;
    const int microsReads = clk.microsReads;
    bool ready = false;
    while (!ready) ready = g_sp.addSamples(zeros, g_sp.samplesNeeded());
    g_sp.process();
    CHECK(clk.reads == reads + 2, "process() read costTicks() %d times (want 2)", clk.reads - reads);
    CHECK(clk.microsReads == microsReads, "process() read micros() %d times (want 0: the cost clock times it)",
          clk.microsReads - microsReads);
}

int main() {
    FakeClock clk;
    g_sp.begin();
    g_sp.setClock(&clk);
    const uint32_t window = SharedSpectralAnalysis::ONSET_TIMING_WINDOW_MS;

    // Window 1: frames every 16 ms from 0; costs 100..160 us. The frame at 5008 ms closes it.
    uint64_t sum = 0;
    uint32_t n = 0, mx = 0, t = 0, f = 0;
    for (; t < window; t += 16, f++) {
        const uint32_t c = 100 + (f % 7) * 10;
        frameAt(clk, t, c);
        sum += c;
        n++;
        if (c > mx) mx = c;
        CHECK(g_sp.getOnsetUs() == 0 && g_sp.getOnsetMaxUs() == 0, "published before the window closed (%u ms)", t);
    }
    {
        const uint32_t c = 100 + (f % 7) * 10;   // the closing frame counts in its window
        frameAt(clk, t, c);
        sum += c;
        n++;
        if (c > mx) mx = c;
    }
    CHECK(g_sp.getOnsetUs() == static_cast<uint32_t>(sum / n), "window 1 mean %u (want %u)", g_sp.getOnsetUs(),
          static_cast<uint32_t>(sum / n));
    CHECK(g_sp.getOnsetMaxUs() == mx && mx == 160, "window 1 max %u (want %u)", g_sp.getOnsetMaxUs(), mx);
    CHECK(g_sp.getOnsetUs() != mx, "the mean is not the maximum (%u)", g_sp.getOnsetUs());

    // Window 2: every frame 50 us but one of 900: its own mean and max, nothing of window 1's.
    const uint32_t start2 = t;
    sum = 0;
    n = 0;
    t += 16;
    for (; t - start2 < window; t += 16) {
        const uint32_t c = (n == 40) ? 900 : 50;
        frameAt(clk, t, c);
        sum += c;
        n++;
        CHECK(g_sp.getOnsetMaxUs() == 160, "window 1's values held until window 2 closes (%u ms)", t);
    }
    frameAt(clk, t, 50);
    sum += 50;
    n++;
    CHECK(g_sp.getOnsetUs() == static_cast<uint32_t>(sum / n), "window 2 mean %u (want %u)", g_sp.getOnsetUs(),
          static_cast<uint32_t>(sum / n));
    CHECK(g_sp.getOnsetMaxUs() == 900, "window 2 max %u (want 900)", g_sp.getOnsetMaxUs());

    // Window 3: all 30 us. The accumulators were reset: the max is 30, not 900.
    const uint32_t start3 = t;
    do {
        t += 16;
        frameAt(clk, t, 30);
    } while (t - start3 < window);   // through the frame that closes it
    CHECK(g_sp.getOnsetUs() == 30 && g_sp.getOnsetMaxUs() == 30, "window 3 mean %u max %u (want 30, 30)",
          g_sp.getOnsetUs(), g_sp.getOnsetMaxUs());

    CHECK(BlinkyAssert::failCount == 0, "%u firmware assert(s) fired", static_cast<unsigned>(BlinkyAssert::failCount));
    std::printf("%d/%d onset timing checks passed\n", g_total - g_failed, g_total);
    return g_failed ? 1 : 0;
}
