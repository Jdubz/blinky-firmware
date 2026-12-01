/**
 * LoadGovernor unit tests (blinky-things/core/audio/LoadGovernor.h) — native C++.
 *
 * The audio listener's load governor, against a model of the listener's cost per frame:
 *   base   the work never shed (the S3's measured ~4.3 ms of every 16 ms frame);
 *   E      the expensive per-frame work (the onset NN; `listener burn` on the bench), run on
 *          every frame, every other frame, or none, by level;
 *   tempo  the ACF/PLP slice (~0.9 ms), halved from DeferTempo up.
 * Checked: what each level sheds; a steady affordable load never raises; an overload raises,
 * then keeps the listener's queue inside the mic's DMA ring across a sweep of E (modelled:
 * lateness carries into the next frame), holding one level outright where one suffices and
 * backing off its probes where none does; it raises no faster than its hold; a backlog raises on its own; recovery lowers one level a second
 * back to Full; steps with no frame change nothing.
 *
 * Compile and run (CI: pr-validation.yml, "Tracker Harness"):
 *   g++ -std=c++17 -O1 -g -fsanitize=undefined,address -Iblinky-things \
 *     tests/unit/test_load_governor.cpp -o build/test_load_governor && build/test_load_governor
 */
#include <cstdint>
#include <cstdio>

#include "core/audio/LoadGovernor.h"

static int g_failed = 0;
#define EXPECT(cond, ...) do { if (!(cond)) { g_failed++; std::printf("  FAIL %s:%d ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static constexpr uint32_t kBase = 4300;
static constexpr uint32_t kTempo = 900;

// The modelled cost of frame `n` at the governor's current level.
static uint32_t frameCost(const LoadGovernor& g, uint32_t expensiveUs, uint32_t n) {
    uint32_t c = kBase + (g.deferTempo() ? kTempo / 2 : kTempo);
    const bool runExpensive = !g.noExpensive() && (!g.halfExpensive() || (n & 1u) == 0);
    if (runExpensive) c += expensiveUs;
    return c;
}

static void testLevels() {
    std::printf("levels\n");
    LoadGovernor g;
    EXPECT(g.level() == LoadGovernor::Full, "starts at Full");
    EXPECT(!g.halfExpensive() && !g.noExpensive() && !g.deferTempo() && !g.mustYield(), "Full sheds nothing");
    // Drive it to each level with a cost nothing can absorb.
    uint32_t n = 0;
    int seen = 0;
    while (g.level() != LoadGovernor::Shed && n < 2000) {
        g.noteStep(30000, 1, 1);
        n++;
        if (g.level() == LoadGovernor::HalfExpensive && !(seen & 1)) {
            seen |= 1;
            EXPECT(g.halfExpensive() && !g.noExpensive() && !g.deferTempo() && !g.mustYield(), "HalfExpensive: half the NN only");
        }
        if (g.level() == LoadGovernor::DeferTempo && !(seen & 2)) {
            seen |= 2;
            EXPECT(g.halfExpensive() && !g.noExpensive() && g.deferTempo() && !g.mustYield(), "DeferTempo: + tempo");
        }
    }
    EXPECT(seen == 3, "passes through every level on the way up (seen %d)", seen);
    EXPECT(g.level() == LoadGovernor::Shed, "reaches Shed");
    EXPECT(g.noExpensive() && g.deferTempo() && g.mustYield(), "Shed: no NN, tempo halved, yields");
    EXPECT(!g.halfExpensive(), "Shed is not 'every other frame'");
    // It stops there.
    for (int i = 0; i < 500; i++) g.noteStep(30000, 1, 1);
    EXPECT(g.level() == LoadGovernor::Shed, "no level above Shed");
    EXPECT(g.stats().raises == 3, "three raises (%u)", g.stats().raises);
}

static void testSteadyLoadStays() {
    std::printf("steady affordable load\n");
    LoadGovernor g;
    for (uint32_t n = 0; n < 20000; n++) g.noteStep(frameCost(g, 0, n), 1, 1);
    EXPECT(g.level() == LoadGovernor::Full, "the measured load (5.2 ms) never raises");
    EXPECT(g.stats().raises == 0, "no raise (%u)", g.stats().raises);
    // The heaviest affordable expensive work: E = 6.5 ms keeps the frame at 11.7 ms < 12.
    LoadGovernor h;
    for (uint32_t n = 0; n < 20000; n++) h.noteStep(frameCost(h, 6500, n), 1, 1);
    EXPECT(h.level() == LoadGovernor::Full, "11.7 ms a frame stays at Full");
}

static void testHoldBetweenRaises() {
    std::printf("hold between raises\n");
    LoadGovernor g;
    uint32_t lastRaise = 0, n = 0, minGap = 1u << 30;
    LoadGovernor::Level prev = g.level();
    for (; n < 500 && g.level() != LoadGovernor::Shed; n++) {
        g.noteStep(40000, 1, 1);
        if (g.level() != prev) {
            if (prev != LoadGovernor::Full && n - lastRaise < minGap) minGap = n - lastRaise;
            lastRaise = n;
            prev = g.level();
        }
    }
    EXPECT(minGap >= LoadGovernor::kRaiseHoldFrames, "raises at least %u frames apart (got %u)",
           LoadGovernor::kRaiseHoldFrames, minGap);
}

// The listener's queue: work that runs past its frame delays the next one, and the mic's DMA
// ring (6 buffers of one frame each on the ESP32-S3) holds what waits. backlog = frames' worth of samples waiting
// when a step starts (1 = up to date), what the listener hands the governor.
struct Queue {
    uint32_t lateUs = 0;
    uint32_t backlog() const { return 1 + lateUs / LoadGovernor::kFramePeriodUs; }
    void run(uint32_t costUs) {
        const uint32_t busy = lateUs + costUs;
        lateUs = busy > LoadGovernor::kFramePeriodUs ? busy - LoadGovernor::kFramePeriodUs : 0;
    }
};
static constexpr uint32_t kRingFrames = 6;  // Esp32PdmMic DMA_BUFFERS

// Sweep the expensive work's cost: once settled the backlog must stay well inside the ring
// (no audio lost, little latency added), whatever E is.
static void testSweepSettles() {
    std::printf("sweep: the backlog stays inside the ring\n");
    for (uint32_t e = 0; e <= 30000; e += 250) {
        LoadGovernor g;
        Queue q;
        const uint32_t kFrames = 40000, kSettle = 2000;
        uint32_t worst = 0, lost = 0, behind = 0;
        for (uint32_t n = 0; n < kFrames; n++) {
            const uint32_t c = frameCost(g, e, n);
            const uint32_t b = q.backlog();
            g.noteStep(c, 1, b);
            q.run(c);
            if (q.backlog() > kRingFrames) {
                lost++;
                q.lateUs = (kRingFrames - 1) * LoadGovernor::kFramePeriodUs;  // the ring overflowed
            }
            if (n < kSettle) continue;
            if (b > worst) worst = b;
            if (b > 1) behind++;
        }
        EXPECT(lost == 0, "E=%u: the ring overflowed %u times", e, lost);
        EXPECT(worst <= 3, "E=%u: backlog reached %u frames once settled (level %d)", e, worst,
               static_cast<int>(g.level()));
        EXPECT(behind * 50 < kFrames - kSettle, "E=%u: %u frames started behind (> 2%%)", e, behind);
        EXPECT(g.stats().raises - g.stats().lowers == static_cast<uint32_t>(g.level()),
               "E=%u: raises - lowers must equal the level", e);
    }
    // Where one level is the steady answer and the one below doesn't fit, it sits there and
    // tries the level below only as often as the backoff allows: E = 9 ms, HalfExpensive
    // (4.3 + 0.9 + 4.5 = 9.7 ms) while Full (14.2 ms) is too hot.
    LoadGovernor h;
    uint32_t changesLate = 0, atHalf = 0;
    LoadGovernor::Level prev = h.level();
    const uint32_t kN = 40000, kFrom = 10000;
    for (uint32_t n = 0; n < kN; n++) {
        h.noteStep(frameCost(h, 9000, n), 1, 1);
        if (n >= kFrom) {
            if (h.level() != prev) changesLate++;
            if (h.level() == LoadGovernor::HalfExpensive) atHalf++;
        }
        prev = h.level();
    }
    const uint32_t judged = kN - kFrom;
    EXPECT(atHalf * 100 >= judged * 97, "E=9 ms: at HalfExpensive %u of %u frames", atHalf, judged);
    EXPECT(changesLate <= 2 * (judged / LoadGovernor::kMaxCalmFrames + 1),
           "E=9 ms: %u level changes in %u frames: probing faster than the backoff", changesLate, judged);
}

static void testBackoff() {
    std::printf("backoff\n");
    // E = 20 ms: Shed is calm, DeferTempo is hot. The calm stretch a lower needs doubles with
    // each rebound, up to 32 s.
    LoadGovernor g;
    for (uint32_t n = 0; n < 40000; n++) g.noteStep(frameCost(g, 20000, n), 1, 1);
    EXPECT(g.stats().calmNeeded == LoadGovernor::kMaxCalmFrames, "learned the longest calm stretch (%u)",
           g.stats().calmNeeded);
    // And forgets it after a quiet minute: load gone, back to Full, calm stretch 1 s again.
    for (uint32_t n = 0; n < 12000; n++) g.noteStep(3000, 1, 1);
    EXPECT(g.level() == LoadGovernor::Full, "back to Full once the load is gone (level %d)",
           static_cast<int>(g.level()));
    EXPECT(g.stats().calmNeeded == LoadGovernor::kCalmFrames, "backoff reset after a quiet minute (%u)",
           g.stats().calmNeeded);
}

static void testBacklogRaises() {
    std::printf("backlog raises\n");
    LoadGovernor g;
    for (int i = 0; i < 100; i++) g.noteStep(3000, 1, 1);
    EXPECT(g.level() == LoadGovernor::Full, "cheap and up to date: Full");
    g.noteStep(3000, 3, LoadGovernor::kBacklogFrames);
    EXPECT(g.level() == LoadGovernor::HalfExpensive, "a 2-frame backlog raises at once");
    EXPECT(g.stats().backlogRaises == 1, "counted as a backlog raise");
    EXPECT(g.stats().maxBacklog == LoadGovernor::kBacklogFrames, "worst backlog recorded");
}

static void testRecovery() {
    std::printf("recovery\n");
    LoadGovernor g;
    while (g.level() != LoadGovernor::Shed) g.noteStep(40000, 1, 1);
    // Load gone: cheap frames. One level down per kCalmFrames once the average is below 50%.
    uint32_t n = 0, firstLower = 0;
    while (g.level() != LoadGovernor::Full && n < 5000) {
        const LoadGovernor::Level before = g.level();
        g.noteStep(3000, 1, 1);
        n++;
        if (g.level() != before && firstLower == 0) firstLower = n;
    }
    EXPECT(g.level() == LoadGovernor::Full, "back to Full (after %u frames)", n);
    EXPECT(g.stats().lowers == 3, "three lowers (%u)", g.stats().lowers);
    EXPECT(firstLower >= LoadGovernor::kCalmFrames, "no lower before a calm second (%u)", firstLower);
    EXPECT(n >= 3 * LoadGovernor::kCalmFrames, "one level a calm second (%u frames)", n);
    // Between the thresholds (67.5–75%) it holds its level: neither raise nor lower.
    LoadGovernor h;
    while (h.level() != LoadGovernor::HalfExpensive) h.noteStep(40000, 1, 1);
    for (int i = 0; i < 2000; i++) h.noteStep(11500, 1, 1);  // 71.9% of the frame
    EXPECT(h.level() == LoadGovernor::HalfExpensive, "holds between the thresholds (level %d)",
           static_cast<int>(h.level()));
}

// A short spike must not leave a shed level behind when Full fits: for an expensive cost E
// with base + E under the raise line, the governor must come back to Full after the spike.
static void testSpikeRecovers() {
    std::printf("a spike doesn't stick\n");
    for (uint32_t e = 0; e <= 6700; e += 100) {   // Full = 5.2 + E ms, under 12 up to E = 6.8
        LoadGovernor g;
        for (uint32_t n = 0; n < 200; n++) g.noteStep(frameCost(g, e, n), 1, 1);
        for (uint32_t n = 0; n < 40; n++) g.noteStep(frameCost(g, e, n) + 9000, 1, 1);  // the spike
        EXPECT(g.level() != LoadGovernor::Full, "E=%u: the spike should raise", e);
        for (uint32_t n = 0; n < 20000; n++) g.noteStep(frameCost(g, e, n), 1, 1);
        EXPECT(g.level() == LoadGovernor::Full, "E=%u: still at level %d after the spike", e,
               static_cast<int>(g.level()));
    }
}

static void testPin() {
    std::printf("pinned\n");
    LoadGovernor g;
    g.pin(true);
    for (int i = 0; i < 2000; i++) g.noteStep(40000, 1, 9);
    EXPECT(g.level() == LoadGovernor::Full && g.stats().raises == 0, "pinned: stays at Full");
    g.pin(false);
    for (int i = 0; i < 200; i++) g.noteStep(40000, 1, 1);
    EXPECT(g.level() != LoadGovernor::Full, "released: governs again");
}

static void testNoFrameStep() {
    std::printf("steps without a frame\n");
    LoadGovernor g;
    for (int i = 0; i < 1000; i++) g.noteStep(50000, 0, 1);
    EXPECT(g.level() == LoadGovernor::Full, "a step with no frame changes nothing");
    EXPECT(g.emaUs() == 0, "and doesn't move the average");
    EXPECT(g.stats().framesAt[0] == 0, "and counts no frame");
}

int main() {
    testLevels();
    testSteadyLoadStays();
    testHoldBetweenRaises();
    testSweepSettles();
    testBackoff();
    testBacklogRaises();
    testRecovery();
    testSpikeRecovers();
    testPin();
    testNoFrameStep();
    if (g_failed) {
        std::printf("%d check(s) FAILED\n", g_failed);
        return 1;
    }
    std::printf("all LoadGovernor checks passed\n");
    return 0;
}
