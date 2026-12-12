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
 *   8. The chip's fold beside it (the reference): its bins by the peak rule from the pattern given at the report
 *      (none without one; a pattern past MAX_BINS refused and counted); its lock by the same rule (on with a fold on
 *      the kick, never with one half a cycle off); the signal's outputs the same with and without it.
 *  10. One prediction per match window (plan §7 item 7b): of two bins closer than 50 ms the higher stays (the later
 *      of two equal), across the cycle's end too; exactly 50 ms apart both stay; greedy from the highest (a chain keeps
 *      its ends when the middle is lower, and only the middle when it is highest); end to end, two kick trains 3
 *      frames (48 ms) apart predict one bin and 4 frames (64 ms) apart two; the fold keeps both (its own rule).
 *   9. The cycle record: false before the first report; every field the signal's own; refused while onCycle runs
 *      (the sequence count); the stream's text exactly, its longest within RECORD_CHARS, its masks read back bit for
 *      bit.
 *
 *  11. The evidence vote (plan 4.29): one source alone predicts its own bins; a kick and snare pattern with hats gives
 *      the kicks and the snares and leaves out the hats only the onsets predict; support crosses the cycle's end; one
 *      weight step worked by hand from the sites; a source that predicted nothing keeps its standing; a break of 2 s
 *      changes no weight; equal weights never move; switching the variant starts afresh; hats and a fold without a
 *      kick or a snare predict nothing; with no report for a while only the predicted
 *      cycle counts, and none once its events have left the rings.
 *
 * Must-fail mutants: PatternLockSignal.h's PL_MUTANT 1-25. CI builds this file once per mutant and requires a failure
 * (pr-validation.yml, "PatternLockSignal unit tests").
 *
 *   g++ -std=c++17 -O1 -I blinky-things tests/unit/test_pattern_lock_signal.cpp -o build/test_pattern_lock_signal
 */
#ifndef ARDUINO_ARCH_NRF52
#define ARDUINO_ARCH_NRF52 1
#endif

#include <climits>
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
    void cycle(uint32_t frame, float back, float period, const float* fold = nullptr, int foldLen = 0) {
        pl.onCycle(frame, back, period, a, b, fold, foldLen);
    }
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
    static void setSeq(PatternLockSignal& pl, uint32_t s) { pl.seq_ = s; }
    static uint32_t seq(const PatternLockSignal& pl) { return pl.seq_; }
    // settle() on one run, events and predictions in frames; returns the history bits it pushed, newest last.
    // The signal's bins of a pattern (the peak rule, then one per match window): nb bins over pQ (Q16).
    static std::vector<int> window(const std::vector<float>& a, int32_t pQ) {
        uint8_t m[PatternLockSignal::MASK_BYTES] = {0};
        const int nb = (int)a.size();
        PatternLockSignal::peakMask(a.data(), nb, m);
        PatternLockSignal::oneMatchWindow(a.data(), nb, pQ, m);
        std::vector<int> v;
        for (int j = 0; j < nb; j++)
            if (PatternLockSignal::bitAt(m, (uint32_t)j)) v.push_back(j);
        return v;
    }
    // a source's support at `t` frames of a cycle of nb one-frame bins with its one predicted hit at bin `hit`
    static double support(int nb, int hit, double t) {
        PatternLockSignal pl;
        pl.srcLen_ = (int16_t)nb;
        PatternLockSignal::set(pl.src_[0], (uint32_t)hit);
        return pl.support(0, (int64_t)(t * PatternLockSignal::Q), nb * PatternLockSignal::Q);
    }
    static std::string outcomes(const std::vector<double>& ev, const std::vector<double>& pr) {
        PatternLockSignal pl;
        PatternLockSignal::Item e[PatternLockSignal::RUN], p[PatternLockSignal::RUN];
        for (size_t i = 0; i < ev.size(); i++) e[i].t = (int32_t)std::lround(ev[i] * PatternLockSignal::Q);
        for (size_t j = 0; j < pr.size(); j++) p[j].t = (int32_t)std::lround(pr[j] * PatternLockSignal::Q);
        pl.settle(pl.sig_, e, (int)ev.size(), p, (int)pr.size());
        std::string s;
        for (int k = pl.sig_.histN - 1; k >= 0; k--) s += ((pl.sig_.hist >> k) & 1u) ? '1' : '0';
        return s;
    }
};

// --- 1 ---
static void testSize() {
    std::printf("sizeof(PatternLockSignal) = %zu, sizeof(RhythmSignals) = %zu\n", sizeof(PatternLockSignal),
                sizeof(RhythmSignals));
    // 1104 B on the host (the rings 272 + 2 x 136 B, seven masks, two checks with their open runs: the signal's and the
    // fold's; the vote is 288 B of it)
    CHECK(sizeof(PatternLockSignal) <= 1120, "PatternLockSignal %zu B over its 1120 B share", sizeof(PatternLockSignal));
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

// --- 8 ---
static std::vector<int> foldBins(const PatternLockSignal& pl) {
    std::vector<int> v;
    for (int j = 0; j < pl.foldLen(); j++)
        if (pl.foldPredicted(j)) v.push_back(j);
    return v;
}

static void testFoldBins() {
    // the peak rule on the pattern given at the report: local maxima >= 0.5, the later of two equal neighbours,
    // circular (bin 0 against bin n - 1)
    Drive d;
    const Events none = [](uint32_t) { return false; };
    d.run(100, none);
    const float p[8] = {0.9f, 0.2f, 0.6f, 0.6f, 0.1f, 0.49f, 0.3f, 1.0f};   // 7 is a peak; 0 isn't (7 is above it)
    d.cycle(100, 0.0f, 32.0f, p, 8);
    std::vector<int> want = {3, 7};
    CHECK(d.pl.foldLen() == 8 && foldBins(d.pl) == want, "fold peaks: len %d bins %s", d.pl.foldLen(),
          str(foldBins(d.pl)).c_str());
    // the next report without a pattern: none (the fold is the pattern at each report, never an older one)
    d.run(132, none);
    d.cycle(132, 0.0f, 32.0f);
    CHECK(d.pl.foldLen() == 0 && foldBins(d.pl).empty(), "no pattern at the report: len %d", d.pl.foldLen());
    // under 3 bins: no peaks, its length kept
    const float two[2] = {1.0f, 0.0f};
    d.run(164, none);
    d.cycle(164, 0.0f, 32.0f, two, 2);
    CHECK(d.pl.foldLen() == 2 && foldBins(d.pl).empty(), "2 bins: len %d bins %s", d.pl.foldLen(),
          str(foldBins(d.pl)).c_str());
    // a pattern longer than the mask: refused and counted, never truncated
    static float big[PatternLockSignal::MAX_BINS + 1];
    for (int j = 0; j <= PatternLockSignal::MAX_BINS; j++) big[j] = (j % 7 == 0) ? 1.0f : 0.0f;
    d.run(196, none);
    d.cycle(196, 0.0f, 32.0f, big, PatternLockSignal::MAX_BINS + 1);
    CHECK(d.pl.foldLen() == 0 && d.pl.foldRefused() == 1, "too long: len %d refused %u", d.pl.foldLen(),
          (unsigned)d.pl.foldRefused());
    // at MAX_BINS it fits: every 7th bin
    d.run(228, none);
    d.cycle(228, 0.0f, 32.0f, big, PatternLockSignal::MAX_BINS);
    const std::vector<int> fb = foldBins(d.pl);
    bool every7 = d.pl.foldLen() == PatternLockSignal::MAX_BINS && !fb.empty();
    for (size_t i = 0; i < fb.size(); i++) every7 = every7 && fb[i] == (int)(7 * i);
    CHECK(every7 && fb.size() == (PatternLockSignal::MAX_BINS + 6) / 7, "MAX_BINS: %zu bins", fb.size());
}

// a fold of n bins with one peak at bin j
static std::vector<float> peakAt(int n, int j) {
    std::vector<float> v((size_t)n, 0.1f);
    v[(size_t)j] = 1.0f;
    return v;
}

static void testFoldLock() {
    // the steady kick of testLockOnOff (13 + 32 n, cycles every 32 frames from 64): a fold peaking on the kick (bin 13)
    // locks at the same report as the signal; one peaking half a cycle off (bin 29, 16 frames from every kick) never
    // does. The signal's outputs are the same with either fold, or none.
    const Events k = [](uint32_t f) { return f >= 13 && (f - 13) % 32 == 0; };
    const std::vector<float> on = peakAt(32, 13), off = peakAt(32, 29);
    Drive bare, good, bad;
    bool same = true, goodAsSig = true, badNever = true;
    for (uint32_t s = 64; s <= 1400; s += 32) {
        bare.run(s, k);
        good.run(s, k);
        bad.run(s, k);
        bare.cycle(s, 0.0f, 32.0f);
        good.cycle(s, 0.0f, 32.0f, on.data(), 32);
        bad.cycle(s, 0.0f, 32.0f, off.data(), 32);
        for (const Drive* d : {&good, &bad})
            same = same && d->bins() == bare.bins() && d->pl.locked() == bare.pl.locked() &&
                   d->pl.hits() == bare.pl.hits() && d->pl.historyLength() == bare.pl.historyLength();
        // from the cycle at 64 on, the fold predicts what the signal does (the signal's first pattern is at 64 too)
        goodAsSig = goodAsSig && good.pl.foldLocked() == good.pl.locked();
        badNever = badNever && !bad.pl.foldLocked();
    }
    CHECK(same, "the signal's outputs changed with the fold given");
    CHECK(goodAsSig && good.pl.foldLocked(), "a fold on the kick locks with the signal (fold %d/%d)",
          good.pl.foldHits(), good.pl.foldHistoryLength());
    CHECK(badNever && bad.pl.foldHistoryLength() == 16 && bad.pl.foldHits() == 0,
          "a fold half a cycle off never locks (fold %d/%d)", bad.pl.foldHits(), bad.pl.foldHistoryLength());
}

// --- 9 ---
static PatternLockSignal::Record decode(const std::string& s);

static void testRecordFields() {
    Drive d(PatternLockSignal::K_SNARE);
    PatternLockSignal::Record r;
    CHECK(!d.pl.record(r), "a record before the first report");
    const Events k = [](uint32_t f) { return f >= 13 && (f - 13) % 32 == 0; };
    const std::vector<float> on = peakAt(33, 13);
    uint32_t seq0 = PatternLockSignalTest::seq(d.pl);
    for (uint32_t s = 64; s <= 1000; s += 32) {
        d.run(s, k);
        d.cycle(s, 0.25f, 32.0f, on.data(), 33);
    }
    CHECK(PatternLockSignalTest::seq(d.pl) == seq0 + 2u * d.pl.cycles(), "the sequence count: %u after %u reports",
          (unsigned)PatternLockSignalTest::seq(d.pl), (unsigned)d.pl.cycles());
    CHECK(d.pl.record(r), "no record after the reports");
    bool bits = true;
    for (int j = 0; j < PatternLockSignal::MAX_BINS; j++)
        bits = bits && ((r.mask[j >> 3] >> (j & 7)) & 1) == (d.pl.predicted(j) ? 1 : 0) &&
               ((r.fold[j >> 3] >> (j & 7)) & 1) == (d.pl.foldPredicted(j) ? 1 : 0);
    CHECK(r.cycle == d.pl.cycles() && r.frame == 992 && r.backQ == 16384 && r.pQ == 32 * 65536 && r.len == 32 &&
              r.foldLen == 33 && r.variant == PatternLockSignal::K_SNARE && r.locked && r.foldLocked && bits,
          "record: cycle %u frame %u back %d p %d len %d fold %d variant %d locks %d %d", (unsigned)r.cycle,
          (unsigned)r.frame, (int)r.backQ, (int)r.pQ, (int)r.len, (int)r.foldLen, (int)r.variant, (int)r.locked,
          (int)r.foldLocked);
    // the text reads back to the same record
    char buf[PatternLockSignal::RECORD_CHARS];
    PatternLockSignal::formatRecord(r, buf);
    const PatternLockSignal::Record back = decode(buf);
    CHECK(back.cycle == r.cycle && back.frame == r.frame && back.backQ == r.backQ && back.pQ == r.pQ &&
              back.len == r.len && back.foldLen == r.foldLen && !std::memcmp(back.mask, r.mask, sizeof r.mask) &&
              !std::memcmp(back.fold, r.fold, sizeof r.fold),
          "read back: %s", buf);
    // while onCycle runs (the sequence count odd) no copy is taken
    const uint32_t even = PatternLockSignalTest::seq(d.pl);
    PatternLockSignalTest::setSeq(d.pl, even + 1u);
    CHECK(!d.pl.record(r), "a record taken while onCycle runs");
    PatternLockSignalTest::setSeq(d.pl, even);
    CHECK(d.pl.record(r), "no record once onCycle is done");
}

static void testRecordText() {
    PatternLockSignal::Record r;
    std::memset(&r, 0, sizeof r);
    r.cycle = 7;
    r.variant = 3;
    r.frame = 1234;
    r.backQ = -5;
    r.pQ = 2162688;   // 33 frames
    r.locked = true;
    r.len = 12;       // bins 0, 4 and 11: bytes 0x11, 0x08
    r.mask[0] = 0x11;
    r.mask[1] = 0x08;
    r.foldLen = 0;
    char buf[PatternLockSignal::RECORD_CHARS];
    const int n = PatternLockSignal::formatRecord(r, buf);
    const std::string want = "[7,3,1234,-5,2162688,1,12,\"1108\",0,\"\",0]";
    CHECK(buf == want && n == (int)want.size(), "text: %s (want %s)", buf, want.c_str());
    // the longest: every counter at its widest, both masks MAX_BINS long
    PatternLockSignal::Record w;
    std::memset(&w, 0xff, sizeof w);
    w.cycle = 4294967295u;
    w.frame = 4294967295u;
    w.backQ = INT32_MIN;
    w.pQ = INT32_MIN;
    w.variant = 3;
    w.locked = w.foldLocked = true;
    w.len = w.foldLen = PatternLockSignal::MAX_BINS;
    static char big[PatternLockSignal::RECORD_CHARS + 64];
    const int nw = PatternLockSignal::formatRecord(w, big);
    CHECK(nw == PatternLockSignal::RECORD_CHARS - 1, "the longest record %d characters, RECORD_CHARS %d", nw,
          PatternLockSignal::RECORD_CHARS);
}

// The stream's text back to a record (the scorer's reading, here only to check the round trip).
static PatternLockSignal::Record decode(const std::string& s) {
    PatternLockSignal::Record r;
    std::memset(&r, 0, sizeof r);
    std::vector<std::string> f;
    std::string cur;
    for (size_t i = 1; i + 1 < s.size(); i++) {
        if (s[i] == ',') {
            f.push_back(cur);
            cur.clear();
        } else if (s[i] != '"') {
            cur += s[i];
        }
    }
    f.push_back(cur);
    if (f.size() != 11) return r;
    r.cycle = (uint32_t)std::stoul(f[0]);
    r.variant = (uint8_t)std::stoi(f[1]);
    r.frame = (uint32_t)std::stoul(f[2]);
    r.backQ = (int32_t)std::stol(f[3]);
    r.pQ = (int32_t)std::stol(f[4]);
    r.locked = f[5] == "1";
    r.len = (int16_t)std::stoi(f[6]);
    for (size_t i = 0; i + 1 < f[7].size(); i += 2) r.mask[i / 2] = (uint8_t)std::stoi(f[7].substr(i, 2), nullptr, 16);
    r.foldLen = (int16_t)std::stoi(f[8]);
    for (size_t i = 0; i + 1 < f[9].size(); i += 2) r.fold[i / 2] = (uint8_t)std::stoi(f[9].substr(i, 2), nullptr, 16);
    r.foldLocked = f[10] == "1";
    return r;
}

// --- 10 ---
static std::vector<float> peaks(int nb, std::initializer_list<std::pair<int, float>> at) {
    std::vector<float> v((size_t)nb, 0.0f);
    for (const auto& p : at) v[(size_t)p.first] = p.second;
    return v;
}

static void testOneMatchWindow() {
    // 32 bins over 32 frames: a bin is a frame (16 ms), TOL 3.125 frames
    const int32_t P = 32 * PatternLockSignal::Q;
    typedef std::vector<int> B;
    const auto w = [&](std::initializer_list<std::pair<int, float>> at, int32_t pQ) {
        return PatternLockSignalTest::window(peaks(32, at), pQ);
    };
    B got;
    CHECK((got = w({{5, 1.0f}, {8, 0.7f}}, P)) == one(5), "3 frames apart, the first higher: %s", str(got).c_str());
    CHECK((got = w({{5, 0.7f}, {8, 1.0f}}, P)) == one(8), "3 frames apart, the second higher: %s", str(got).c_str());
    CHECK((got = w({{5, 0.8f}, {8, 0.8f}}, P)) == one(8), "equal: the later stays: %s", str(got).c_str());
    CHECK((got = w({{5, 1.0f}, {9, 0.7f}}, P)) == B({5, 9}), "4 frames apart: both: %s", str(got).c_str());
    CHECK((got = w({{1, 1.0f}, {30, 0.7f}}, P)) == one(1), "across the cycle's end: %s", str(got).c_str());
    CHECK((got = w({{2, 0.9f}, {5, 1.0f}, {8, 0.9f}}, P)) == one(5), "chain, middle highest: %s", str(got).c_str());
    CHECK((got = w({{2, 1.0f}, {5, 0.9f}, {8, 0.8f}}, P)) == B({2, 8}), "chain, greedy: %s", str(got).c_str());
    // exactly TOL apart (two bins of TOL_Q / 2): not closer than the tolerance, both stay
    CHECK((got = w({{4, 1.0f}, {6, 0.7f}}, 16 * PatternLockSignal::TOL_Q)) == B({4, 6}), "exactly 50 ms: %s",
          str(got).c_str());
    // a single peak and none: unchanged
    CHECK((got = w({{7, 1.0f}}, P)) == one(7) && w({}, P).empty(), "one peak: %s", str(got).c_str());

    // end to end: kicks every cycle at 13 + 32 n (bin 5), and at 16 + 32 n (bin 8, 48 ms later) in the newer epochs
    // only (the newest 6 of 12 epochs), so bin 5 is the higher; the fold given the same two peaks keeps both (the chip's own rule)
    for (int gap = 3; gap <= 4; gap++) {
        Drive d;
        const Events k = [gap](uint32_t f) {
            if (f >= 13 && (f - 13) % 32 == 0) return true;
            return f >= 13 + (uint32_t)gap + 800 && (f - 13 - (uint32_t)gap) % 32 == 0;
        };
        d.run(1000, k);
        const std::vector<float> fold = peaks(32, {{5, 1.0f}, {8, 0.7f}});
        d.cycle(1000, 0.0f, 32.0f, fold.data(), 32);
        const B want = gap == 3 ? one(5) : B({5, 5 + gap});
        CHECK(d.bins() == want, "two trains %d frames apart: %s", gap, str(d.bins()).c_str());
        CHECK(foldBins(d.pl) == B({5, 8}), "the fold keeps both: %s", str(foldBins(d.pl)).c_str());
    }
}

// --- 11: the evidence vote ---
// Kicks, snares and onset candidates at offsets of a cycle of P frames, reported at every cycle start (back 0).
struct VoteDrive {
    PatternLockSignal pl;
    float a[PatternLockSignal::MAX_BINS], b[PatternLockSignal::MAX_BINS], c[PatternLockSignal::MAX_BINS];
    std::vector<int> kicks, snares, onsets;
    std::vector<float> fold;
    int P;
    uint32_t next = 0;
    VoteDrive(uint8_t variant, int period) : P(period) { pl.setVariant(variant); }
    static bool has(const std::vector<int>& v, int x) {
        for (size_t i = 0; i < v.size(); i++)
            if (v[i] == x) return true;
        return false;
    }
    // `n` cycles, each ending in the report at the next cycle's first frame (that frame's events come after it)
    void cycles(int n, bool sound = true) {
        for (int k = 0; k < n * P; k++) {
            const int at = (int)(next % (uint32_t)P);
            pl.onFrame(next);
            if (at == 0 && next > 0) pl.onCycle(next, 0.0f, (float)P, a, b, fold.empty() ? nullptr : fold.data(), (int)fold.size(), c);
            if (sound && has(kicks, at)) pl.onKick(next);
            if (sound && has(snares, at)) pl.onSnare(next);
            pl.onPulse(next, sound && has(onsets, at));
            next++;
        }
    }
    void report() {
        pl.onFrame(next);
        pl.onCycle(next, 0.0f, (float)P, a, b, fold.empty() ? nullptr : fold.data(), (int)fold.size(), c);
    }
    std::vector<int> bins() const {
        std::vector<int> v;
        for (int j = 0; j < pl.len(); j++)
            if (pl.predicted(j)) v.push_back(j);
        return v;
    }
    void pattern(int kick) {   // the tracker's fold: one peak on the kick
        fold.assign((size_t)P, 0.0f);
        fold[(size_t)kick] = 1.0f;
    }
};
static std::vector<int> list(int x, int y) {
    std::vector<int> v(1, x);
    v.push_back(y);
    return v;
}

static void testVoteBins() {
    const uint8_t both[2] = {PatternLockSignal::V_EQ, PatternLockSignal::V_SHARE};
    for (int i = 0; i < 2; i++) {
        VoteDrive one_(both[i], 40);   // the kicks alone: their own bin
        one_.kicks = one(7);
        one_.cycles(8);
        CHECK(one_.bins() == one(7), "variant %d, kicks alone: %s", both[i], str(one_.bins()).c_str());
        VoteDrive d(both[i], 60);      // kick 5, snare 35, hats 20 and 50 (onsets on all four, the fold on the kick)
        d.kicks = one(5);
        d.snares = one(35);
        d.onsets = list(5, 20);
        d.onsets.push_back(35);
        d.onsets.push_back(50);
        d.pattern(5);
        d.cycles(4);
        CHECK(d.bins() == list(5, 35), "variant %d, kick and snare with hats: %s", both[i], str(d.bins()).c_str());
        CHECK(d.pl.sourcePredicted(PatternLockSignal::S_KICK, 5) && !d.pl.sourcePredicted(PatternLockSignal::S_KICK, 35) &&
                  d.pl.sourcePredicted(PatternLockSignal::S_SNARE, 35) && d.pl.sourcePredicted(PatternLockSignal::S_ONSET, 20) &&
                  d.pl.sourcePredicted(PatternLockSignal::S_FOLD, 5) && !d.pl.sourcePredicted(PatternLockSignal::S_FOLD, 20),
              "each source predicts its own bins");
        VoteDrive none(both[i], 60);   // silence: nothing
        none.cycles(8);
        CHECK(none.bins().empty(), "variant %d, silence: %s", both[i], str(none.bins()).c_str());
        VoteDrive few(both[i], 60);    // one cycle heard: too little for a fold, whatever the tracker's pattern says
        few.kicks = one(5);
        few.pattern(5);
        few.cycles(2);
        CHECK(few.bins().empty(), "variant %d, one cycle heard: %s", both[i], str(few.bins()).c_str());
    }
    // Support: 1 at the hit, 1 - d / 50 ms around it, across the cycle's end too, 0 from 50 ms on.
    const double at[6] = {0, 1, 2, 4, 58, 56}, want[6] = {1, 0.68, 0.36, 0, 0.36, 0};
    for (int i = 0; i < 6; i++) {
        const double got = PatternLockSignalTest::support(60, 0, at[i]);
        CHECK(std::fabs(got - want[i]) < 1e-5, "support at %g of a hit at 0: %g, want %g", at[i], got, want[i]);
    }
}

// One weight step by hand. Kick 5 (kick, onset, fold), snare 35 (snare, onset), hats 20 and 50 (onset only), a cycle of
// 60 frames = 0.96 s, equal weights before it. Support V: 0.75 at 5, 0.5 at 35, 0.25 at each hat. Sites: the two events
// (y = 1) and the two hats (y = 0). g = mean over the four of (V - y) for the sources with a hit there.
static void testVoteWeightStep() {
    VoteDrive d(PatternLockSignal::V_SHARE, 60);
    d.kicks = one(5);
    d.snares = one(35);
    d.onsets = list(5, 20);
    d.onsets.push_back(35);
    d.onsets.push_back(50);
    d.pattern(5);
    d.cycles(2);   // reports at 60 (one cycle heard: no sources, so no step follows it)
    d.report();    // at 120: the first vote
    for (int i = 0; i < 4; i++) CHECK(d.pl.weight(i) == 0.25f, "before the first step weight %d is %g", i, d.pl.weight(i));
    d.next++;      // frame 120's report is done: its events, then the rest of its cycle and the report at 180
    for (uint32_t f = 121; f <= 180; f++, d.next++) {
        const int at = (int)(f % 60);
        d.pl.onFrame(f);
        if (at == 0) d.pl.onCycle(f, 0.0f, 60.0f, d.a, d.b, d.fold.data(), 60, d.c);
        if (VoteDrive::has(d.kicks, at)) d.pl.onKick(f);
        if (VoteDrive::has(d.snares, at)) d.pl.onSnare(f);
        d.pl.onPulse(f, VoteDrive::has(d.onsets, at));
    }
    const double g[4] = {-0.25 / 4, -0.5 / 4, (-0.25 - 0.5 + 0.25 + 0.25) / 4, -0.25 / 4};
    double v[4], tot = 0;
    for (int i = 0; i < 4; i++) tot += v[i] = 0.25 * std::exp(-1.601 * 0.96 * 0.5 * (1 + g[i]));
    const double keep = std::pow(15.0 / 16.0, 0.96);
    for (int i = 0; i < 4; i++) {
        const double want = (1 - keep) / 4 + keep * v[i] / tot;
        CHECK(std::fabs(d.pl.weight(i) - want) < 1e-5, "weight %d after one step: %.7f, by hand %.7f", i, d.pl.weight(i), want);
    }
    CHECK(d.pl.weight(1) > d.pl.weight(0), "the snare source adds what the others lack: its weight rises");
}

static void testVoteSleepBreakAndEqual() {
    // no snares at all: the snare source is asleep, so its weight only moves by the share, toward a quarter. The onset
    // source predicts hats nothing answers and loses weight.
    VoteDrive d(PatternLockSignal::V_SHARE, 60);
    d.kicks = one(5);
    d.onsets = list(5, 20);
    d.pattern(5);
    d.cycles(20);
    float tot = 0.0f;
    for (int i = 0; i < 4; i++) tot += d.pl.weight(i);
    CHECK(std::fabs(tot - 1.0f) < 1e-5f, "the weights sum to 1: %g", tot);
    CHECK(std::fabs(d.pl.weight(1) - 0.25f) < 0.01f, "the sleeping source keeps its quarter: %g", d.pl.weight(1));
    CHECK(d.pl.weight(2) < 0.20f && d.pl.weight(0) > 0.25f, "onsets %g, kicks %g", d.pl.weight(2), d.pl.weight(0));
    // a break: once 2 s have passed with nothing heard, no weight moves
    d.cycles(4, false);
    const float before[4] = {d.pl.weight(0), d.pl.weight(1), d.pl.weight(2), d.pl.weight(3)};
    d.cycles(3, false);
    for (int i = 0; i < 4; i++) CHECK(d.pl.weight(i) == before[i], "weight %d moved in a break: %g to %g", i, before[i], d.pl.weight(i));
    // the equal vote's weights never move; a switched variant starts afresh, setting the same one again doesn't
    d.pl.setVariant(PatternLockSignal::V_SHARE);
    CHECK(d.pl.weight(2) == before[2], "the same variant set again keeps the weights");
    d.pl.setVariant(PatternLockSignal::V_EQ);
    CHECK(d.pl.weight(2) == 0.25f, "a new variant starts at equal weights: %g", d.pl.weight(2));
    d.cycles(8);
    for (int i = 0; i < 4; i++) CHECK(d.pl.weight(i) == 0.25f, "equal weight %d is %g", i, d.pl.weight(i));
}

// Onsets and the tracker's fold without a kick or a snare: a hat pattern is not a prediction.
static void testVoteNeedsAKickOrASnare() {
    VoteDrive d(PatternLockSignal::V_EQ, 60);
    d.onsets = list(20, 50);
    d.pattern(5);
    d.cycles(8);
    CHECK(d.bins().empty(), "hats and a fold alone: %s", str(d.bins()).c_str());
}

// No cycle report for a while (the tracker holds no period): only the cycle predicted counts, so after 5 cycles without
// a report the weights are as after one. After 200 its events have left the rings: no weight moves.
static void testVoteLongGap() {
    float w[3][4], before[4] = {0};
    const int gaps[3] = {1, 5, 200};
    for (int i = 0; i < 3; i++) {
        VoteDrive d(PatternLockSignal::V_SHARE, 60);
        d.kicks = one(5);
        d.onsets = list(5, 20);
        d.cycles(6);
        d.report();   // at 360
        for (int k = 0; k < 4; k++) before[k] = d.pl.weight(k);
        // then gaps[i] cycles of sound and the next report
        for (uint32_t f = 361; f <= 360u + 60u * (uint32_t)gaps[i]; f++) {
            d.pl.onFrame(f);
            if (f == 360u + 60u * (uint32_t)gaps[i]) d.pl.onCycle(f, 0.0f, 60.0f, d.a, d.b, nullptr, 0, d.c);
            if (f % 60 == 5) d.pl.onKick(f);
            d.pl.onPulse(f, f % 60 == 5 || f % 60 == 20);
        }
        float tot = 0.0f;
        for (int k = 0; k < 4; k++) tot += w[i][k] = d.pl.weight(k);
        CHECK(tot > 0.999f && tot < 1.001f, "after a gap of %d cycles the weights sum to %g", gaps[i], tot);
    }
    for (int k = 0; k < 4; k++) {
        CHECK(std::fabs(w[0][k] - w[1][k]) < 1e-5f, "weight %d: %g after one cycle, %g after five", k, w[0][k], w[1][k]);
        CHECK(w[2][k] == before[k], "weight %d moved on a cycle whose events are gone: %g to %g", k, before[k], w[2][k]);
    }
    CHECK(w[0][2] != before[2], "one cycle moves the weights");
    // A cycle half gone from the rings: its snare (frame 5 of 120) has left the snares' 1088 frames when the next report
    // comes 1100 after its start, its kick (frame 65) has not. Read as it stands, the snare would count as never heard.
    VoteDrive d(PatternLockSignal::V_SHARE, 120);
    d.kicks = one(65);
    d.snares = one(5);
    d.cycles(6);
    d.report();   // at 720
    CHECK(d.pl.sourcePredicted(PatternLockSignal::S_SNARE, 5) && d.pl.sourcePredicted(PatternLockSignal::S_KICK, 65), "both predicted");
    const float held[2] = {d.pl.weight(0), d.pl.weight(1)};
    for (uint32_t f = 721; f <= 1820; f++) {
        d.pl.onFrame(f);
        if (f == 1820) d.pl.onCycle(f, 0.0f, 120.0f, d.a, d.b, nullptr, 0, d.c);
        if (f % 120 == 65) d.pl.onKick(f);
        if (f % 120 == 5) d.pl.onSnare(f);
    }
    CHECK(d.pl.weight(0) == held[0] && d.pl.weight(1) == held[1], "a half-gone cycle moved the weights: kick %g to %g, snare %g to %g",
          held[0], d.pl.weight(0), held[1], d.pl.weight(1));
}

int main() {
    testVoteBins();
    testVoteNeedsAKickOrASnare();
    testVoteLongGap();
    testVoteWeightStep();
    testVoteSleepBreakAndEqual();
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
    testFoldBins();
    testFoldLock();
    testRecordFields();
    testRecordText();
    testOneMatchWindow();
    if (failures) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("PatternLockSignal: all passed (PL_MUTANT %d)\n", PL_MUTANT);
    return 0;
}
