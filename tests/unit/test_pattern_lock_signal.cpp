/**
 * PatternLockSignal unit tests (blinky-things/audio/PatternLockSignal.h; docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.27),
 * native C++ at -O1 and -Ofast. The C++ is the one implementation (owner, 2026-12-09): these known answers, derived
 * from each case's construction, check it directly.
 *
 *   1. Size: the state within its share of R6.
 *   2. K's fold: a steady kick folds to its bin; a kick between two bins goes to the later (the peak rule); fewer than 2
 *      epochs predict nothing; events at or after the cycle start are never read; the kick gate's rejections leave the
 *      events out; silence predicts nothing.
 *   3. K_FREEZE: a 15 s break keeps the pattern (K forgets it); a break reaching past 30 s keeps nothing; without a
 *      break it is K (also at a bar-long cycle); a break needs 2 s, inclusive (124 frames no, 125 yes).
 *   4. K_HOLD: a new pattern is reported one cycle after K reports it; a period change is followed at once; the
 *      same-pattern test (+-1 bin, circular, empty cases).
 *   5. The lock: on at the third hit, off at the eighth miss (the third with --pl-lock-off=3); a steady kick anywhere
 *      in the cycle, also just after its start or in its last 50 ms, is a hit every cycle (the stream's open run
 *      waits for the next report).
 *   6. The check's matching: closest pairs first, then augmenting paths; the outcomes' order.
 *   7. The next predicted hit; the uint32 clock's wrap; a frame jump longer than the ring.
 *
 * Must-fail mutants: PatternLockSignal.h's PL_MUTANT 1-9. CI builds this file once per mutant and requires a failure
 * (pr-validation.yml, "PatternLockSignal unit tests").
 *
 *   g++ -std=c++17 -O1 -I blinky-things tests/unit/test_pattern_lock_signal.cpp -o build/test_pattern_lock_signal
 */
#ifndef ARDUINO_ARCH_NRF52
#define ARDUINO_ARCH_NRF52 1
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "audio/PatternLockSignal.h"
#include "audio/RhythmSignals.h"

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

typedef std::function<bool(uint32_t)> Events;

// Drives one signal frame by frame: kicks where `kick` says, cycle reports where `report` says (back, period).
struct Drive {
    PatternLockSignal pl;
    float a[PatternLockSignal::MAX_BINS], b[PatternLockSignal::MAX_BINS];
    uint32_t next = 0;
    bool started = false;
    explicit Drive(uint8_t variant = PatternLockSignal::K, uint32_t start = 0) : next(start) { pl.setVariant(variant); }
    // frames up to and including `to`
    void run(uint32_t to, const Events& kick) {
        for (;; next++) {
            pl.onFrame(next);
            if (kick(next)) pl.onKick(next);
            if (next == to) { next++; return; }
        }
    }
    void cycle(uint32_t frame, float back, float period) { pl.onCycle(frame, back, period, a, b); }
    std::vector<int> bins() const {
        std::vector<int> v;
        for (int j = 0; j < pl.len(); j++)
            if (pl.predicted(j)) v.push_back(j);
        return v;
    }
};

static std::vector<int> one(int j) { return std::vector<int>(1, j); }
static std::string str(const std::vector<int>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); i++) s += (i ? "," : "") + std::to_string(v[i]);
    return s + "]";
}

struct PatternLockSignalTest {
    // settle() on one run, events and predictions in frames; returns the history bits it pushed, newest last.
    static std::string outcomes(const std::vector<double>& ev, const std::vector<double>& pr) {
        PatternLockSignal pl;
        PatternLockSignal::Item e[PatternLockSignal::RUN], p[PatternLockSignal::RUN];
        for (size_t i = 0; i < ev.size(); i++) e[i].t = (int32_t)std::lround(ev[i] * PatternLockSignal::Q);
        for (size_t j = 0; j < pr.size(); j++) p[j].t = (int32_t)std::lround(pr[j] * PatternLockSignal::Q);
        pl.settle(e, (int)ev.size(), p, (int)pr.size());
        std::string s;
        for (int k = pl.histN_ - 1; k >= 0; k--) s += ((pl.hist_ >> k) & 1u) ? '1' : '0';
        return s;
    }
};

// --- 1 ---
static void testSize() {
    std::printf("sizeof(PatternLockSignal) = %zu, sizeof(RhythmSignals) = %zu\n", sizeof(PatternLockSignal),
                sizeof(RhythmSignals));
    // 648 B on the host (the rings 272 + 136 B, three masks, the open run carried between reports)
    CHECK(sizeof(PatternLockSignal) <= 672, "PatternLockSignal %zu B over its 672 B share", sizeof(PatternLockSignal));
    CHECK(sizeof(RhythmSignals) <= 4096, "RhythmSignals %zu B over R6", sizeof(RhythmSignals));
}

// --- 2 ---
static void testSteadyKick() {
    // kicks at 13 + 32 n; a cycle starting at 1000 (= 8 mod 32): epochs start at 1000 - 32 (k + 1), each holding its
    // kick 5 frames in: bin 5 alone, from 12 epochs (792 frames hold 24)
    Drive d;
    const Events k = [](uint32_t f) { return f >= 13 && (f - 13) % 32 == 0; };
    d.run(1000, k);
    d.cycle(1000, 0.0f, 32.0f);
    CHECK(d.pl.len() == 32 && d.bins() == one(5), "steady kick: len %d bins %s", d.pl.len(), str(d.bins()).c_str());
    CHECK(d.pl.lastEpochs() == 12, "epochs %d", d.pl.lastEpochs());
    // half a frame later the kick sits between bins 5 and 6, equally: the peak rule takes the later bin
    Drive h;
    h.run(1000, k);
    h.cycle(1000, 0.5f, 32.0f);
    CHECK(h.bins() == one(6), "kick between bins: %s", str(h.bins()).c_str());
}

static void testTooFewEpochs() {
    Drive d;
    d.run(40, [](uint32_t f) { return f == 13; });
    d.cycle(40, 0.0f, 32.0f);   // epoch 0 starts at 8; epoch 1 would start before the first frame
    CHECK(d.pl.len() == 1 && d.bins().empty() && d.pl.lastEpochs() == 1, "one epoch: len %d epochs %d", d.pl.len(),
          d.pl.lastEpochs());
}

static void testNeverReadsTheStart() {
    // A cycle starting at 100, reported at 110: three epochs before it, all silent; one kick at 102, known at the
    // report but inside the cycle. Nothing is predicted (mutant 8, reading the cycle itself, predicts bin 2).
    Drive d;
    d.run(110, [](uint32_t f) { return f == 102; });
    d.cycle(110, 10.0f, 32.0f);
    CHECK(d.pl.lastEpochs() == 3 && d.bins().empty(), "a kick after the start: epochs %d bins %s", d.pl.lastEpochs(),
          str(d.bins()).c_str());
    // the same with kicks at 9, 41, 73 (bin 5 of the epochs at 4, 36, 68): bin 5, the kick at 102 unread
    Drive e;
    e.run(110, [](uint32_t f) { return f == 9 || f == 41 || f == 73 || f == 102; });
    e.cycle(110, 10.0f, 32.0f);
    CHECK(e.bins() == one(5), "steady with a kick after the start: %s", str(e.bins()).c_str());
}

static void testKickGate() {
    Drive d;
    d.run(1000, [](uint32_t f) { return f >= 13 && (f - 13) % 32 == 0; });
    for (uint32_t f = 13; f <= 1000; f += 32) d.pl.reject(f);
    d.cycle(1000, 0.0f, 32.0f);
    CHECK(d.bins().empty(), "every kick rejected: %s", str(d.bins()).c_str());
}

static void testSilence() {
    Drive d;
    for (uint32_t c = 64; c <= 2000; c += 32) {
        d.run(c, [](uint32_t) { return false; });
        d.cycle(c, 0.0f, 32.0f);
        CHECK(d.bins().empty() && !d.pl.locked() && d.pl.historyLength() == 0, "silence at %u", (unsigned)c);
    }
    float x = 0.0f;
    CHECK(!d.pl.nextHit(d.next, x), "silence: no next hit");
}

// --- 3 ---
static void testFreeze() {
    // kicks at 13 + 32 n up to 1997, then 955 frames (15.3 s) of silence to the cycle start 2952 (= 8 mod 32)
    const Events k = [](uint32_t f) { return f >= 13 && f <= 1997 && (f - 13) % 32 == 0; };
    Drive kk(PatternLockSignal::K), fz(PatternLockSignal::K_FREEZE);
    kk.run(2952, k);
    fz.run(2952, k);
    kk.cycle(2952, 0.0f, 32.0f);
    fz.cycle(2952, 0.0f, 32.0f);
    CHECK(kk.bins().empty(), "K after 15 s of silence: %s", str(kk.bins()).c_str());
    // epochs from 2920 down to 2024 lie in the break (29 skipped); from 1992 down, 12 epochs hold the kick at bin 5
    CHECK(fz.bins() == one(5) && fz.pl.lastSkipped() == 29 && fz.pl.lastEpochs() == 12,
          "K_FREEZE after 15 s: %s skipped %d epochs %d", str(fz.bins()).c_str(), fz.pl.lastSkipped(), fz.pl.lastEpochs());
    // a silence past 30 s: nothing within reach
    Drive far(PatternLockSignal::K_FREEZE);
    far.run(1997 + 1900, k);
    far.cycle(1997 + 1900, 0.0f, 32.0f);
    CHECK(far.bins().empty(), "K_FREEZE after 30 s: %s", str(far.bins()).c_str());
}

static void testFreezeIsKWithoutABreak() {
    // a bar-long cycle (110 frames: 12 epochs would reach 1320 frames, past the fold's 792) on a steady 3-kick bar
    const Events k = [](uint32_t f) {
        const uint32_t r = f % 110;
        return r == 0 || r == 40 || r == 70;
    };
    for (uint32_t start : {2600u, 3001u}) {
        Drive kk(PatternLockSignal::K), fz(PatternLockSignal::K_FREEZE);
        kk.run(start, k);
        fz.run(start, k);
        kk.cycle(start, 0.5f, 110.0f);
        fz.cycle(start, 0.5f, 110.0f);
        CHECK(kk.bins() == fz.bins() && !kk.bins().empty() && fz.pl.lastSkipped() == 0 &&
                  kk.pl.lastEpochs() == fz.pl.lastEpochs(),
              "no break at %u: K %s K_FREEZE %s skipped %d", (unsigned)start, str(kk.bins()).c_str(),
              str(fz.bins()).c_str(), fz.pl.lastSkipped());
    }
}

static void testFreezeNeedsTwoSeconds() {
    // kicks every 32 frames to b = 1293, a gap of G frames, kicks again every 32 from b + G; an empty epoch fits in
    // either gap, and it is a break only from 125 frames
    for (int G : {124, 125}) {
        const uint32_t b = 13 + 32 * 40, a = b + (uint32_t)G;
        const Events k = [=](uint32_t f) {
            return (f >= 13 && f <= b && (f - 13) % 32 == 0) || (f >= a && (f - a) % 32 == 0);
        };
        Drive fz(PatternLockSignal::K_FREEZE);
        fz.run(a + 300, k);
        fz.cycle(a + 300, 0.0f, 32.0f);
        CHECK((fz.pl.lastSkipped() > 0) == (G >= 125), "gap %d: skipped %d", G, fz.pl.lastSkipped());
    }
}

// --- 4 ---
static void testSamePattern() {
    uint8_t x[PatternLockSignal::MASK_BYTES] = {0}, y[PatternLockSignal::MASK_BYTES] = {0};
    CHECK(PatternLockSignal::samePattern(x, y, 32), "both empty");
    x[0] = 1;   // bin 0
    CHECK(!PatternLockSignal::samePattern(x, y, 32), "one empty");
    y[3] = 0x80;   // bin 31: circular neighbour of 0
    CHECK(PatternLockSignal::samePattern(x, y, 32), "bins 0 and 31 (circular)");
    y[3] = 0x40;   // bin 30: two away
    CHECK(!PatternLockSignal::samePattern(x, y, 32), "bins 0 and 30");
    y[3] = 0;
    y[0] = 2;   // bin 1
    x[1] = 1;   // bin 8: no partner in y
    CHECK(!PatternLockSignal::samePattern(x, y, 32), "bin 8 without a partner");
}

static void testHold() {
    // cycles every 32 frames (starts 0 mod 32); kicks at bin 5 to frame 1500, then at bin 20
    const Events k = [](uint32_t f) {
        return f < 1500 ? (f % 32 == 5) : (f % 32 == 20);
    };
    Drive kk(PatternLockSignal::K), hd(PatternLockSignal::K_HOLD);
    int firstK = -1, firstH = -1;
    for (int c = 0; c < 60; c++) {
        const uint32_t s = 1024 + 32 * (uint32_t)c;
        kk.run(s, k);
        hd.run(s, k);
        kk.cycle(s, 0.0f, 32.0f);
        hd.cycle(s, 0.0f, 32.0f);
        const auto has20 = [](const std::vector<int>& v) {
            for (int j : v) if (j >= 19 && j <= 21) return true;
            return false;
        };
        if (firstK < 0 && has20(kk.bins())) firstK = c;
        if (firstH < 0 && has20(hd.bins())) firstH = c;
    }
    CHECK(firstK >= 0 && firstH == firstK + 1, "K reports bin 20 at cycle %d, K_HOLD at %d (one later)", firstK,
          firstH);
    // a period change is followed at once (the bins differ: not comparable)
    Drive h2(PatternLockSignal::K_HOLD), k2(PatternLockSignal::K);
    const Events k5 = [](uint32_t f) { return f % 32 == 5; };
    for (int c = 0; c < 30; c++) {
        const uint32_t s = 1024 + 32 * (uint32_t)c;
        h2.run(s, k5);
        k2.run(s, k5);
        h2.cycle(s, 0.0f, 32.0f);
        k2.cycle(s, 0.0f, 32.0f);
    }
    h2.run(1024 + 32 * 30, k5);
    k2.run(1024 + 32 * 30, k5);
    h2.cycle(1024 + 32 * 30, 0.0f, 40.0f);
    k2.cycle(1024 + 32 * 30, 0.0f, 40.0f);
    CHECK(h2.pl.len() == 40 && h2.bins() == k2.bins(), "period change: K_HOLD %s, K %s", str(h2.bins()).c_str(),
          str(k2.bins()).c_str());
}

// --- 5 ---
static void testLockOnOff(int off) {
    // kicks at 13 + 32 n to 973; cycles every 32 frames from 64 (bin 13). The first pattern is at the cycle at 64
    // (2 epochs); its check at 96 is the first hit: on at the third (the report at 160). The last kick, 973, is
    // checked at 992; each later cycle predicts bin 13 and misses: off at the off-th miss (the report at
    // 992 + 32 off)
    Drive d;
    d.pl.setLockOff(off);
    const Events k = [](uint32_t f) { return f >= 13 && f <= 973 && (f - 13) % 32 == 0; };
    for (uint32_t s = 64; s <= 1400; s += 32) {
        d.run(s, k);
        d.cycle(s, 0.0f, 32.0f);
        const bool want = s >= 160 && s < 992 + 32u * (uint32_t)off;
        CHECK(d.pl.locked() == want, "off %d: at %u locked %d, want %d (hits %d of %d)", off, (unsigned)s,
              d.pl.locked() ? 1 : 0, want ? 1 : 0, d.pl.hits(), d.pl.historyLength());
    }
}

static void testKicksNearTheCycleBoundaryCount() {
    // a steady kick at offset `off` of 32-frame cycles reported at their starts: 1 frame after the start (its event
    // arrives after the report that adds its prediction: the run waits for the next report), at the start, and 1 and
    // 2 frames before the next start (a prediction in a cycle's last 50 ms: plan 4.27's first rule, checking each
    // cycle against [start - 50 ms, next start - 50 ms), put its event in the next window: two misses). Every outcome
    // is a hit.
    for (uint32_t off : {1u, 0u, 31u, 30u}) {
        Drive d;
        const Events k = [=](uint32_t f) { return f % 32 == off; };
        for (uint32_t s = 64; s <= 1600; s += 32) {
            d.run(s, k);
            d.cycle(s, 0.0f, 32.0f);
        }
        CHECK(d.pl.locked() && d.pl.hits() == d.pl.historyLength() && d.pl.historyLength() == 16,
              "kicks at offset %u: locked %d hits %d of %d", (unsigned)off, d.pl.locked() ? 1 : 0, d.pl.hits(),
              d.pl.historyLength());
    }
}

static void testARunOpenAtAReportWaits() {
    // a steady kick 1 frame before each 32-frame report; once, it comes 2 frames late, 1 frame after the report. The
    // prediction (1 frame before the report) and the late event (1 after) are 2 frames apart: one run, open at the
    // report, carried to the next one and matched there. Settled at the report instead, it would be two misses.
    Drive d;
    const Events k = [](uint32_t f) { return f == 1281 || (f != 1279 && f % 32 == 31); };
    for (uint32_t s = 64; s <= 1376; s += 32) {
        d.run(s, k);
        d.cycle(s, 0.0f, 32.0f);
    }
    CHECK(d.bins() == one(31) && d.pl.hits() == d.pl.historyLength() && d.pl.historyLength() == 16,
          "the late kick across a report: bins %s hits %d of %d", str(d.bins()).c_str(), d.pl.hits(),
          d.pl.historyLength());
}

// --- 6 ---
static void testMatching() {
    // events at -3 and 1.5, predictions at 0 and 3: closest first takes (1.5, 0) (a tie with (1.5, 3): the first
    // prediction), which leaves -3 and 3 apart; the augmenting path moves 1.5 to 3 and pairs -3 with 0: two hits
    CHECK(PatternLockSignalTest::outcomes({-3.0, 1.5}, {0.0, 3.0}) == "11", "augmenting: %s",
          PatternLockSignalTest::outcomes({-3.0, 1.5}, {0.0, 3.0}).c_str());
    // one event between two predictions, equally near: the first prediction takes it; the hit (at the event, 1.5)
    // comes before the unmatched prediction at 3
    CHECK(PatternLockSignalTest::outcomes({1.5}, {0.0, 3.0}) == "10", "tie: %s",
          PatternLockSignalTest::outcomes({1.5}, {0.0, 3.0}).c_str());
    // beyond the tolerance (3.125 frames): two misses, in time order
    CHECK(PatternLockSignalTest::outcomes({0.0}, {3.2}) == "00", "apart");
    CHECK(PatternLockSignalTest::outcomes({0.0}, {3.125}) == "1", "at the tolerance (inclusive)");
}

// --- 7 ---
static void testNextHit() {
    Drive d;
    d.run(1000, [](uint32_t f) { return f >= 13 && (f - 13) % 32 == 0; });
    d.cycle(1000, 0.0f, 32.0f);
    float x = -1.0f;
    CHECK(d.pl.nextHit(1000, x) && std::fabs(x - 5.0f) < 1e-4f, "next hit at the report: %g", x);
    CHECK(d.pl.nextHit(1006, x) && std::fabs(x - 31.0f) < 1e-4f, "next hit past the bin: %g (a period later)", x);
}

static void testClockWrap() {
    // the same steady kick with the uint32 clock wrapping 300 frames before the cycle start
    const uint32_t start = 0xFFFFFFFFu - 2000u;
    Drive d(PatternLockSignal::K, start);
    const uint32_t s = start + 2300u;   // wrapped
    const Events k = [=](uint32_t f) { return ((uint32_t)(f - start) % 32u) == 13u; };
    d.run(s, k);
    d.cycle(s, 0.0f, 32.0f);
    // epochs start at s - 32 (k + 1) = start + 2268 - 32 k: the kicks at start + 13 + 32 n are (13 - 28) mod 32 = 17
    // frames in (2268 = 28 mod 32)
    CHECK(d.bins() == one(17) && d.pl.lastEpochs() == 12, "across the wrap: %s epochs %d", str(d.bins()).c_str(),
          d.pl.lastEpochs());
}

static void testFrameJump() {
    Drive d;
    d.run(1000, [](uint32_t f) { return f >= 13 && (f - 13) % 32 == 0; });
    d.next = 1000 + 3000;   // an overrun longer than the ring: everything before it is gone
    d.run(4000, [](uint32_t) { return false; });
    d.cycle(4000, 0.0f, 32.0f);
    CHECK(d.bins().empty(), "after a jump: %s", str(d.bins()).c_str());
}

int main() {
    testSize();
    testSteadyKick();
    testTooFewEpochs();
    testNeverReadsTheStart();
    testKickGate();
    testSilence();
    testFreeze();
    testFreezeIsKWithoutABreak();
    testFreezeNeedsTwoSeconds();
    testSamePattern();
    testHold();
    testLockOnOff(PatternLockSignal::LOCK_OFF);
    testLockOnOff(3);
    testKicksNearTheCycleBoundaryCount();
    testARunOpenAtAReportWaits();
    testMatching();
    testNextHit();
    testClockWrap();
    testFrameJump();
    if (failures) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("PatternLockSignal: all passed (PL_MUTANT %d)\n", PL_MUTANT);
    return 0;
}
