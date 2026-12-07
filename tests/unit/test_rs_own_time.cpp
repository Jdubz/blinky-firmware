/**
 * RsOwnTime (blinky-things/audio/RsOwnTime.h): RhythmSignals' own time per frame, from each
 * stage's clean spans, not from the clean frames.
 *
 * #320 took own time as the mean over the frames no interrupt landed in. A long span is preempted
 * more often, so the frames carrying the heavy stages were dropped more and the estimate came out
 * low (on the box the decision stage's own time was 33 % of its wall time, 41-51 % for the
 * others). Checked here, on frames with known costs and a known preemption pattern:
 *   - a light stage every frame and a heavy one every 10th frame, the heavy span preempted 2 calls
 *     in 3: own time is the true per-frame cost; the clean-frame mean (#320) is ~38 % low;
 *   - a stage that ran but was preempted on every call is unknown (json null), never a guess, and
 *     so is the total; a stage that didn't run is 0 and known;
 *   - no preemption at all (the ESP32-S3): own time equals wall time;
 *   - the window closes on the frame and time a CostWindow would (rsUs's), and its shares round;
 *   - large tick counts don't overflow.
 *
 * Build and run (as CI, pr-validation.yml "RhythmSignals own time"):
 *   g++ -std=c++17 -Wall -Wextra -Werror -O1 -g -fsanitize=undefined,address -fno-sanitize-recover=all \
 *     -Iblinky-things tests/unit/test_rs_own_time.cpp -o build/test_rs_own_time && build/test_rs_own_time
 */
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "audio/RsOwnTime.h"

static int g_total = 0;
static int g_failed = 0;
#define CHECK(cond)                                                     \
    do {                                                                \
        g_total++;                                                      \
        if (!(cond)) {                                                  \
            g_failed++;                                                 \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                               \
    } while (0)

constexpr uint32_t kWindowMs = 5000;
constexpr uint32_t kTpu = 16;      // the nRF52840's TIMER4: 16 ticks per us
constexpr uint32_t kFrameMs = 16;  // one spectral frame
using Own = RsOwnTime<3, kWindowMs>;

// The window rule rsUs uses (AudioTracker::CostWindow): close on the add whose time is at least
// kWindowMs after the window's start.
struct RefWindow {
    uint32_t startMs = 0;
    bool add(uint32_t nowMs) {
        if (nowMs - startMs < kWindowMs) return false;
        startMs = nowMs;
        return true;
    }
};

static void testHeavyStageIsNotUnderweighted() {
    Own own;
    RefWindow ref;
    const uint32_t light = 160, heavy = 3200;  // 10 us every frame, 200 us every 10th
    uint32_t frames = 0, cleanFrames = 0, heavyCalls = 0, cleanSum = 0;
    bool closedAtRef = true;
    uint32_t f = 1;
    for (;; f++) {
        const uint32_t now = f * kFrameMs;
        const bool lightClean = f % 10 != 3;  // the light span: preempted 1 frame in 10
        own.span(0, light, lightClean);
        uint32_t ticks = light;
        bool frameClean = lightClean;
        if (f % 10 == 0) {  // the heavy span: preempted 2 calls in 3
            const bool heavyClean = heavyCalls % 3 == 0;
            heavyCalls++;
            own.span(1, heavy, heavyClean);
            ticks += heavy;
            frameClean = frameClean && heavyClean;
        }
        frames++;
        if (frameClean) {
            cleanFrames++;
            cleanSum += ticks / kTpu;
        }
        const uint32_t before = own.cleanPct();
        own.frame(frameClean, ticks / kTpu, kTpu, now);
        const bool refClosed = ref.add(now);
        if (refClosed) break;
        closedAtRef = closedAtRef && own.cleanPct() == before && own.ownUs() == 0;  // not closed early
    }
    CHECK(closedAtRef);
    CHECK(f == 313);  // 313 x 16 ms = 5008 ms: the first frame at or past 5 s
    // True per-frame cost: 10 us + 200 us x 31 calls / 313 frames = 29.8 us.
    CHECK(heavyCalls == 31);
    CHECK(own.known());
    CHECK(own.ownUs() == 29);
    CHECK(own.stageOwnUs(0) == 10);
    CHECK(own.stageOwnUs(1) == 19);
    CHECK(own.stageOwnUs(2) == 0 && own.stageKnown(2));  // never ran: 0, known
    // #320's clean-frame mean: ~18 us, 38 % low.
    const uint32_t frameCleanMean = cleanSum / cleanFrames;
    CHECK(frameCleanMean < 20);
    CHECK(own.ownUs() > frameCleanMean + 9);
    CHECK(own.cleanPct() == (cleanFrames * 100 + frames / 2) / frames);
    CHECK(own.interruptedPct() == 100 - own.cleanPct());
    CHECK(own.cleanMaxUs() == 210);
    // The next window starts there and closes at the first frame 5 s later (10016 ms).
    uint32_t g = f + 1;
    for (;; g++) {
        own.span(0, light, true);
        own.frame(true, light / kTpu, kTpu, g * kFrameMs);
        if (ref.add(g * kFrameMs)) break;
    }
    CHECK(g == 626);
    CHECK(own.ownUs() == 10 && own.stageOwnUs(1) == 0 && own.cleanPct() == 100 && own.interruptedPct() == 0);
    CHECK(own.cleanMaxUs() == 10);
}

static void testStageNeverCleanIsUnknown() {
    Own own;
    for (uint32_t f = 1; f <= 313; f++) {
        own.span(0, 160, true);
        if (f % 50 == 0) own.span(2, 8000, false);  // every call preempted
        own.frame(f % 50 != 0, 10, kTpu, f * kFrameMs);
    }
    CHECK(!own.known());
    CHECK(!own.stageKnown(2));
    CHECK(own.stageKnown(0) && own.stageOwnUs(0) == 10);
    CHECK(own.stageKnown(1) && own.stageOwnUs(1) == 0);
    // Once a clean call comes, the next window knows it.
    for (uint32_t f = 314; f <= 626; f++) {
        own.span(0, 160, true);
        if (f % 50 == 0) own.span(2, 8000, f == 350);
        own.frame(f % 50 != 0 || f == 350, 10, kTpu, f * kFrameMs);
    }
    CHECK(own.known() && own.stageKnown(2));
    // 6 calls in 313 frames at 500 us each: 9.58 us per frame, plus 10.
    CHECK(own.stageOwnUs(2) == 9);
    CHECK(own.ownUs() == 19);
}

static void testNoPreemptionIsWall() {
    Own own;
    uint32_t wallSum = 0, n = 0;
    for (uint32_t f = 1; f <= 313; f++) {
        const uint32_t a = 160 + (f % 7) * 16, b = (f % 4 == 0) ? 1600 : 0;
        own.span(0, a, true);
        if (b) own.span(1, b, true);
        wallSum += a + b;
        n++;
        own.frame(true, (a + b) / kTpu, kTpu, f * kFrameMs);
    }
    CHECK(own.known());
    CHECK(own.ownUs() == wallSum / (n * kTpu));
    CHECK(own.cleanPct() == 100 && own.interruptedPct() == 0);
}

static void testBeforeFirstCloseAndLargeCounts() {
    Own own;
    CHECK(own.ownUs() == 0 && own.cleanPct() == 0 && own.interruptedPct() == 0 && own.known());
    // 7 ms decisions at 16 ticks/us, many per window: tick sums near 2^32 x calls stay exact.
    for (uint32_t f = 1; f <= 313; f++) {
        own.span(0, 112000, f % 2 == 0);
        own.frame(f % 2 == 0, 7000, kTpu, f * kFrameMs);
    }
    CHECK(own.stageOwnUs(0) == 7000 && own.ownUs() == 7000);
    CHECK(own.cleanPct() == 50);  // 156 of 313: 49.8 % rounds to 50
}

int main() {
    testHeavyStageIsNotUnderweighted();
    testStageNeverCleanIsUnknown();
    testNoPreemptionIsWall();
    testBeforeFirstCloseAndLargeCounts();
    std::printf("%d/%d checks passed\n", g_total - g_failed, g_total);
    return g_failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
