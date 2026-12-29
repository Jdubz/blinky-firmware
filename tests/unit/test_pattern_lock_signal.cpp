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
 *  8b. S5's input (plan 4.8, foldOffset): an event's offset from the nearest bin the fold predicts, the cycle in
 *      force and its neighbours, on integer and fractional cycles; nothing without a cycle or a fold (mutants 32: this
 *      cycle only; 33: the signal's bins).
 *   9. The cycle record: false before the first report; every field the signal's own; refused while onCycle runs
 *      (the sequence count); the stream's text exactly, its longest within RECORD_CHARS, its masks read back bit for
 *      bit.
 *
 *  11. K_SNARE: its pattern is stage D's events alone; its lock is checked against those and the gated kicks, a kick
 *      within 3 frames of a stage D event counted once, with stage D's 2 and the kick evidence's 4 frames of delay and
 *      a report on any frame of the hit; the fold's lock stays on the gated kicks.
 *
 *  12. K_SOFT: the bar's multiple (powers of two into 1.5-3 s); the candidates folded by their p over the bar and read
 *      over the cycle in force (a strong hit once a bar is predicted in that bar's cycle only; with equal weights, or
 *      at the cycle's own period, it would be every cycle); its lock checked as K_SNARE's; the candidate store (frame
 *      order, the oldest dropped when full, gone after SN_RING frames and after a jump past the ring; p in 1/255);
 *      one prediction per match window on the cycle's circle (the bar's next downbeat just before the period).
 *
 *  13. K_GATE: the switch rate's known answers (none at a steady period or a 3% wobble; a switch every report reads
 *      its rate per minute; one switch reads 2 a minute and decays by e in 30 s); at a steady period it reads K_SNARE,
 *      and with a flapping period it reads K_SOFT's mask once the rate reaches 10 a minute and K_SNARE's before,
 *      report for report against both run on the same input.
 *
 *  14. Fill-ins (plan 5.3m): a confident hit repeated a bar apart is predicted once, a bar on, and by nothing else: not
 *      from one hearing, a low mean score, a repeat 4 frames off, or hits older than the last bar; none within 6 frames
 *      of a prediction already there, across the cycle's edge and the previous cycle's included; off, nothing changes.
 *
 *  15. Beats share their evidence (plan 5.3n): a hit scored too low on some of the bar's beats is silent there without
 *      it and predicted with it; one heard on some beats only is never predicted on the others, whole periods or not; at
 *      a cycle of a whole bar nothing changes; off, nothing changes.
 *
 * Must-fail mutants: PatternLockSignal.h's PL_MUTANT 1-33, 70-83. CI builds this file once per mutant and requires a failure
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
    void run(uint32_t to, const Events& kick, const Events& snare = nullptr) {
        for (;; next++) {
            pl.onFrame(next);
            if (kick(next)) pl.onKick(next);
            if (snare && next >= 2 && snare(next - 2)) {   // stage D decides 2 frames late
                if (pl.variant() == PatternLockSignal::K_SNARE) pl.onCandidate(next - 2, 1.0f);   // read by the lock only
                pl.onSnare(next - 2);
            }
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
    // the evidence rules' chance level at the newest frame, as a check on both kinds of event reads it
    static float chance(const PatternLockSignal& pl) {
        return pl.chanceLevel(PatternLockSignal::Reader(&pl, pl.last_), pl.last_, PatternLockSignal::LATE);
    }
    static void setSeq(PatternLockSignal& pl, uint32_t s) { pl.seq_ = s; }
    static uint32_t seq(const PatternLockSignal& pl) { return pl.seq_; }
    // K_SOFT's candidate k (0 the oldest): its frame and p in 1/P_UNIT
    static uint32_t candFrame(const PatternLockSignal& pl, int k) { return pl.candFrame(k); }
    static int candP(const PatternLockSignal& pl, int k) {
        return pl.candP_[(pl.candHead_ + k) % PatternLockSignal::CANDS];
    }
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
    // 1328 B on the host (the rings 272 + 136 B, three masks, two checks with their open runs: the signal's and the
    // fold's; K_SOFT's 160 candidates of 3 B; K_GATE's switch count and choice; K_MEM's memories and weights, 4 B), and
    // Part C's Design 1, BarCycle's 64 B: 1392 B
    CHECK(sizeof(PatternLockSignal) <= 1392, "PatternLockSignal %zu B over its 1392 B share", sizeof(PatternLockSignal));
    CHECK(sizeof(RhythmSignals) <= 5176, "RhythmSignals %zu B over R6 (5176 B: 5 KB, owner 2026-12-24, + Design 1, 2026-12-26)",
          sizeof(RhythmSignals));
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

// S5's input (plan 4.8): an event's signed offset from the nearest bin the fold predicts, over the cycle in force and
// the one either side. A 40-frame cycle from 990 (reported at 1000, back 10) with the fold's peaks at bins 0 and 20
// (positions 990 and 1010, then 1030, 1050; 950, 970 before): known answers by construction.
static void testFoldOffset() {
    Drive d;
    float off = 99.0f;
    CHECK(!d.pl.foldOffset(1000, off) && off == 99.0f, "no cycle: nothing to place");
    d.run(1000, [](uint32_t) { return false; });
    d.cycle(1000, 10.0f, 40.0f);
    CHECK(!d.pl.foldOffset(1000, off), "a cycle without a fold: nothing to place");
    std::vector<float> fold(40, 0.1f);
    fold[0] = 1.0f;
    fold[20] = 0.9f;
    d.cycle(1000, 10.0f, 40.0f, fold.data(), 40);
    const struct { uint32_t frame; float want; } cases[] = {
        {990, 0.0f},    // on bin 0
        {1011, 1.0f},   // a frame after bin 20
        {1029, -1.0f},  // a frame before the next cycle's bin 0 (1030)
        {975, 5.0f},    // five frames after the last cycle's bin 20 (970)
        {1000, 10.0f},  // halfway between bin 0 (990) and bin 20 (1010): the tie goes to the earlier (late by 10)
        {1020, 10.0f},  // halfway between bin 20 (1010) and the next cycle's bin 0 (1030): the earlier again, across the
                        // cycle boundary, where the bins' scan order isn't time order (review, 2026-12-24)
    };
    for (const auto& c : cases) {
        const bool got = d.pl.foldOffset(c.frame, off);
        CHECK(got && off == c.want, "frame %u: offset %g, want %g", (unsigned)c.frame, got ? off : -999.0f, c.want);
    }
    // A fractional cycle: 40.5 frames from 999.75 (reported at 1000, back 0.25): bin 20 sits at 999.75 + 20.25 = 1020,
    // exactly in Q16.
    d.cycle(1000, 0.25f, 40.5f, fold.data(), 40);
    CHECK(d.pl.foldOffset(1020, off) && off == 0.0f, "fractional cycle: offset %g, want 0", off);
    CHECK(d.pl.foldOffset(1021, off) && off == 1.0f, "fractional cycle: offset %g, want 1", off);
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
        d.run(s, k, k);   // each hit a kick and a stage D event (K_snare's train)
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
    CHECK(!d.pl.live(r.frame).haveNext, "the stream's next hit while onCycle runs");
    PatternLockSignalTest::setSeq(d.pl, even);
    CHECK(d.pl.record(r), "no record once onCycle is done");
    {
        float next = 0.0f;
        const bool have = d.pl.nextHit(r.frame, next);
        const PatternLockSignal::Live v = d.pl.live(r.frame);
        CHECK(have && v.haveNext && v.next == next && v.locked == d.pl.locked() && v.hits == d.pl.hits() &&
                  v.history == d.pl.historyLength() && v.predicted == d.pl.predictedCount(),
              "the stream's fields: next %d %g, want %d %g", v.haveNext, (double)v.next, have, (double)next);
    }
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

// --- 11 ---
static Events every32(uint32_t at) {
    return [at](uint32_t f) { return f >= at && (f - at) % 32 == 0; };
}

static void testSnareTrain() {
    // cycles of 32 frames from 64; stage D's events on bin 13, kicks on bin 21 (8 frames later) or within one hit of 13
    const Events none = [](uint32_t) { return false; };
    const std::vector<float> onKick = peakAt(32, 21);
    const auto drive = [](Drive& d, const Events& k, const Events& s, const float* fold) {
        for (uint32_t c = 64; c <= 1400; c += 32) {
            d.run(c, k, s);
            d.cycle(c, 0.0f, 32.0f, fold, fold ? 32 : 0);
        }
    };
    // the pattern is stage D's alone, and K's is the kicks' alone
    Drive sn(PatternLockSignal::K_SNARE), k(PatternLockSignal::K);
    drive(sn, every32(21), every32(13), onKick.data());
    drive(k, every32(21), every32(13), nullptr);
    CHECK(sn.bins() == one(13), "K_snare reads stage D's events alone: %s", str(sn.bins()).c_str());
    CHECK(k.bins() == one(21), "K reads the kicks alone: %s", str(k.bins()).c_str());
    // the kick it doesn't predict is a miss in the history every cycle, and never costs the lock
    CHECK(sn.pl.locked() && sn.pl.hits() == 8 && sn.pl.historyLength() == 16, "an unpredicted kick is a miss: %d/%d",
          sn.pl.hits(), sn.pl.historyLength());
    // the fold on the kicks locks: its check reads the gated kicks only, so stage D's events aren't its misses
    CHECK(sn.pl.foldLocked() && sn.pl.foldHits() == 16, "the fold's lock stays on the kicks: %d/%d", sn.pl.foldHits(),
          sn.pl.foldHistoryLength());
    // no kicks at all: stage D's own events are the hits
    Drive alone(PatternLockSignal::K_SNARE);
    drive(alone, none, every32(13), nullptr);
    CHECK(alone.bins() == one(13) && alone.pl.locked() && alone.pl.hits() == 16, "stage D's events confirm: %d/%d",
          alone.pl.hits(), alone.pl.historyLength());
    // a kick 1 to 3 frames either side of the stage D event is the same hit; 4 frames away it is its own
    for (int off = -4; off <= 4; off++) {
        Drive d(PatternLockSignal::K_SNARE);
        drive(d, every32((uint32_t)(13 + off)), every32(13), nullptr);
        const bool same = off >= -3 && off <= 3;
        CHECK(d.bins() == one(13) && d.pl.locked() && d.pl.hits() == (same ? 16 : 8),
              "a kick %d frames from the event: %d/%d", off, d.pl.hits(), d.pl.historyLength());
    }
    // a kick the kick evidence rejects (4 frames after it) is no miss, wherever it falls against the report
    for (uint32_t at = 0; at < 32; at++) {
        Drive rej(PatternLockSignal::K_SNARE);
        const Events kicks = every32(32 + at), snares = every32(32 + (at + 16) % 32);
        for (uint32_t f = 0; f <= 1400; f++) {
            rej.run(f, kicks, snares);
            if (f >= 4 && kicks(f - 4)) rej.pl.reject(f - 4);
            if (f >= 64 && f % 32 == 0) rej.cycle(f, 0.0f, 32.0f);
        }
        CHECK(rej.pl.locked() && rej.pl.hits() == 16, "rejected kicks on bin %u: %d/%d", (unsigned)at, rej.pl.hits(),
              rej.pl.historyLength());
    }
    // every place in the cycle, the report on its start or 6.5 frames into it: the stage D event is decided after a
    // report that falls on it or on the next frame, its kick (the same hit, up to 3 frames either side) can fall on the
    // other side of a report, and a prediction of the cycle that ended can wait for the next one. Always one hit.
    for (int late = 0; late < 2; late++) {
        const uint32_t rep = late ? 6 : 0;       // the report's frame in the cycle of 32
        const float back = late ? 6.5f : 0.0f;
        for (uint32_t at = 0; at < 32; at++) {
            for (int off = -3; off <= 4; off++) {   // 4: no kick
                Drive d(PatternLockSignal::K_SNARE);
                const Events ks = off == 4 ? none : every32((uint32_t)(64 + (int)at + off)), sd = every32(64 + at);
                for (uint32_t c = 64 + rep; c <= 1500; c += 32) {
                    d.run(c, ks, sd);
                    d.cycle(c, back, 32.0f);
                }
                CHECK(d.pl.predictedCount() == 1 && d.pl.locked() && d.pl.historyLength() == 16 && d.pl.hits() == 16,
                      "report %u, event %u, kick %d: %d predicted, %d/%d", (unsigned)rep, (unsigned)at, off,
                      d.pl.predictedCount(), d.pl.hits(), d.pl.historyLength());
            }
        }
    }
}

// --- 12 ---
static void testBarMultiple() {
    struct Case { float p; int q; };
    const Case cases[] = {{31.25f, 4}, {32.0f, 4}, {20.0f, 8}, {46.875f, 2}, {46.8f, 4}, {93.75f, 1}, {93.7f, 2},
                          {100.0f, 1}, {200.0f, 1}, {2.0f, 64}, {1.0f, 64}};
    for (const Case& c : cases)
        CHECK(PatternLockSignal::barMultiple(c.p) == c.q, "barMultiple(%g) = %d, want %d", (double)c.p,
              PatternLockSignal::barMultiple(c.p), c.q);
}

// Cycles of 32 frames from 64 (the bar: 4 cycles, 128 frames); a candidate 5 frames into every cycle, decided 2 frames
// late, p 0.9 in every fourth cycle (from the cycle at 64) and 0.1 in the others; with `events`, a stage D event at each
// strong candidate. Returns the signal after the report at `to`.
static void softBar(Drive& d, uint32_t to, bool events) {
    const auto cand = [](uint32_t f) { return f >= 64 && (f - 64) % 32 == 5; };
    for (uint32_t f = 0; f <= to; f++) {
        d.pl.onFrame(f);
        if (f >= 2 && cand(f - 2)) {
            const bool strong = (f - 2 - 64) % 128 == 5;
            d.pl.onCandidate(f - 2, strong ? 0.9f : 0.1f);
            if (events && strong) d.pl.onSnare(f - 2);
        }
        if (f >= 64 && (f - 64) % 32 == 0) d.cycle(f, 0.0f, 32.0f);
    }
}

static void testSoftFold() {
    // each cycle of the last bar: the strong candidate's bin in its own cycle, nothing in the other three
    for (uint32_t k = 0; k < 4; k++) {
        Drive d(PatternLockSignal::K_SOFT);
        const uint32_t at = 64 + 32 * (40 + k);   // cycle 40 + k: the bar's cycle k
        softBar(d, at, false);
        const std::vector<int> want = k == 0 ? one(5) : std::vector<int>();
        CHECK(d.bins() == want && d.pl.len() == 32 && d.pl.lastMultiple() == 4, "the bar's cycle %u: %s (%d bins, x%d)",
              (unsigned)k, str(d.bins()).c_str(), d.pl.len(), d.pl.lastMultiple());
    }
    // K_snare on the same events (stage D's at the strong candidates only): the beat fold of one hit a bar predicts it
    // in every cycle
    Drive ks(PatternLockSignal::K_SNARE);
    softBar(ks, 64 + 32 * 41, true);
    CHECK(ks.bins() == one(5), "K_snare's beat fold: %s", str(ks.bins()).c_str());
    // the lock: K_SOFT's predictions against stage D's events (no kicks): a hit every bar, nothing else predicted
    Drive lk(PatternLockSignal::K_SOFT);
    softBar(lk, 64 + 32 * 120, true);
    CHECK(lk.pl.locked() && lk.pl.hits() == 16 && lk.pl.historyLength() == 16, "K_soft's lock on stage D's events: %d/%d",
          lk.pl.hits(), lk.pl.historyLength());
    // too little history (one bar): nothing
    Drive early(PatternLockSignal::K_SOFT);
    softBar(early, 64 + 32 * 4, false);
    CHECK(early.bins().empty(), "one bar heard: %s", str(early.bins()).c_str());
}

// K_SOFT at a fractional period: cycles of 32.4 frames, a strong candidate at every cycle's start. The bar (4 cycles,
// 129.6 frames) has 129 bins 1.0047 frames apart, so the second cycle's downbeat is bar bin 32 at 32.15 frames, before
// the period: on the cycle it rounds to bin 32, clamped to bin 31, 1 frame from bin 0 across the wrap. One of the two
// is predicted, never both (two in one match window: the second can only be a miss).
static void testSoftWrap() {
    Drive d(PatternLockSignal::K_SOFT);
    const double P = 32.4;
    uint32_t nextRep = 64;
    int reps = 0;
    for (uint32_t f = 0; f <= 64 + 41 * 33; f++) {
        d.pl.onFrame(f);
        // candidates at each cycle start (the nearest frame), decided 2 frames late
        if (f >= 2) {
            const double c = (double)(f - 2) - 64.0;
            const double r = c / P - std::floor(c / P + 0.5);
            if (c >= 0.0 && std::fabs(r * P) < 0.5) d.pl.onCandidate(f - 2, 0.9f);
        }
        if (f == nextRep) {
            const double s = 64.0 + P * reps;
            d.cycle(f, (float)(f - s), (float)P);
            reps++;
            nextRep = (uint32_t)std::ceil(64.0 + P * reps);
        }
    }
    const std::vector<int> v = d.bins();
    const int nb = d.pl.len();
    bool close = false;
    for (size_t i = 0; i < v.size(); i++)
        for (size_t k = i + 1; k < v.size(); k++) {
            double dd = std::fabs((v[k] - v[i]) * P / nb);
            if (P - dd < dd) dd = P - dd;
            if (dd < 3.125) close = true;
        }
    CHECK(nb == 32 && d.pl.lastMultiple() == 4 && v.size() == 1 && (v[0] == 0 || v[0] == 31) && !close,
          "K_soft at the wrap: %s (%d bins, x%d)", str(v).c_str(), nb, d.pl.lastMultiple());
}

static void testCandidates() {
    // frame order: an older or equal frame is ignored; p in 1/255, rounded, clamped
    PatternLockSignal pl;
    pl.onFrame(0);
    for (uint32_t f = 1; f <= 100; f++) pl.onFrame(f);
    pl.onCandidate(98, 0.5f);
    pl.onCandidate(97, 0.9f);
    pl.onCandidate(98, 0.9f);
    pl.onCandidate(99, 1.5f);
    pl.onCandidate(100, -0.2f);
    CHECK(pl.candidates() == 3 && PatternLockSignalTest::candFrame(pl, 0) == 98 &&
              PatternLockSignalTest::candP(pl, 0) == 128 && PatternLockSignalTest::candP(pl, 1) == 255 &&
              PatternLockSignalTest::candP(pl, 2) == 0,
          "frame order and p: %d held, p %d %d %d", pl.candidates(), PatternLockSignalTest::candP(pl, 0),
          PatternLockSignalTest::candP(pl, 1), PatternLockSignalTest::candP(pl, 2));
    // full: the oldest leaves, counted
    PatternLockSignal full;
    for (uint32_t f = 0; f < 400; f++) {
        full.onFrame(f);
        full.onCandidate(f, 0.5f);
    }
    CHECK(full.candidates() == PatternLockSignal::CANDS && full.candDropped() == 400 - PatternLockSignal::CANDS &&
              PatternLockSignalTest::candFrame(full, 0) == 400 - PatternLockSignal::CANDS &&
              PatternLockSignalTest::candFrame(full, PatternLockSignal::CANDS - 1) == 399,
          "full: %d held, %u dropped, oldest %u, newest %u", full.candidates(), (unsigned)full.candDropped(),
          (unsigned)PatternLockSignalTest::candFrame(full, 0),
          (unsigned)PatternLockSignalTest::candFrame(full, full.candidates() - 1));
    // SN_RING frames later they are gone (frame by frame), and after a jump past the ring
    PatternLockSignal aged;
    for (uint32_t f = 0; f < 10; f++) {
        aged.onFrame(f);
        aged.onCandidate(f, 0.5f);
    }
    for (uint32_t f = 10; f < 9 + (uint32_t)PatternLockSignal::SN_RING; f++) aged.onFrame(f);
    const int before = aged.candidates();
    aged.onFrame(9 + (uint32_t)PatternLockSignal::SN_RING);
    CHECK(before == 1 && aged.candidates() == 0, "aged out: %d then %d", before, aged.candidates());
    PatternLockSignal jump;
    jump.onFrame(0);
    jump.onCandidate(0, 0.5f);
    jump.onFrame(70000);
    CHECK(jump.candidates() == 0, "a jump past the ring: %d held", jump.candidates());
}

// --- 13 ---
// Reports at the cumulative frames of `periods` from 64; candidates and stage D events as softBar's (5 frames into
// every 32, the strong one every 128 frames). Returns each report's bins and the gate's state.
struct GateRun {
    std::vector<std::vector<int>> bins;
    std::vector<bool> soft;
    std::vector<float> rate;
};
static GateRun gateRun(uint8_t variant, const std::vector<float>& periods) {
    Drive d(variant);
    GateRun out;
    double at = 64.0;
    size_t k = 0;
    const uint32_t end = 64 + 40 * 128;
    for (uint32_t f = 0; f <= end && k < periods.size(); f++) {
        d.pl.onFrame(f);
        if (f >= 2 && f - 2 >= 64 && (f - 2 - 64) % 32 == 5) {
            const bool strong = (f - 2 - 64) % 128 == 5;
            d.pl.onCandidate(f - 2, strong ? 0.9f : 0.1f);
            if (strong) d.pl.onSnare(f - 2);
        }
        if (f == (uint32_t)std::lround(at)) {
            d.cycle(f, (float)(f - at), periods[k]);
            out.bins.push_back(d.bins());
            out.soft.push_back(d.pl.gateSoft());
            out.rate.push_back(d.pl.switchRate());
            at += periods[k++];
        }
    }
    return out;
}

static void testGate() {
    // the rate's known answers
    const std::vector<float> steady(120, 32.0f);
    GateRun st = gateRun(PatternLockSignal::K_GATE, steady);
    bool none = true;
    for (float r : st.rate) none = none && r == 0.0f;
    CHECK(none, "a steady period: a switch rate");
    std::vector<float> wob;
    for (int i = 0; i < 120; i++) wob.push_back(i % 2 ? 32.0f : 32.96f);   // 3%
    GateRun wb = gateRun(PatternLockSignal::K_GATE, wob);
    none = true;
    for (float r : wb.rate) none = none && r == 0.0f;
    CHECK(none, "a 3%% wobble counted as switches");
    std::vector<float> flap;
    for (int i = 0; i < 120; i++) flap.push_back(i % 2 ? 32.0f : 34.0f);   // 6.25%: a switch at every report
    GateRun fl = gateRun(PatternLockSignal::K_GATE, flap);
    // steady state: one switch per 33 frames on average, decay 1875 frames: 1 / (1 - e^(-33/1875)) switches held
    const double held = 1.0 / (1.0 - std::exp(-33.0 / 1875.0)), want = held * 60.0 * 62.5 / 1875.0;
    // after 119 reports the count is within 13% of its limit (e^(-119 x 33 / 1875) = 0.12)
    CHECK(fl.rate.back() > 0.85 * want && fl.rate.back() < 1.01 * want, "a switch every report: %.1f a minute, limit %.1f",
          (double)fl.rate.back(), want);
    std::vector<float> once(1, 32.0f);
    once.push_back(40.0f);
    for (int i = 0; i < 80; i++) once.push_back(40.0f);
    GateRun on = gateRun(PatternLockSignal::K_GATE, once);
    // one switch: 2 a minute at once, then e^(-dt / 1875 frames)
    const double after = 40.0 * 47;   // 47 reports of 40 frames later
    CHECK(std::fabs(on.rate[1] - 2.0f) < 1e-4f && std::fabs(on.rate[48] - 2.0 * std::exp(-after / 1875.0)) < 1e-3,
          "one switch: %.4f, then %.4f (want 2 and %.4f)", (double)on.rate[1], (double)on.rate[48],
          2.0 * std::exp(-after / 1875.0));
    // the choice: at a steady period K_SNARE's bins at every report, never K_SOFT
    GateRun sn = gateRun(PatternLockSignal::K_SNARE, steady);
    bool same = st.bins == sn.bins, off = true;
    for (bool b : st.soft) off = off && !b;
    CHECK(same && off, "steady: the gate isn't K_snare (bins same %d, never soft %d)", (int)same, (int)off);
    // with a flapping period: K_SOFT's bins from the report where the rate reaches 10 a minute, K_SNARE's before
    GateRun fs = gateRun(PatternLockSignal::K_SOFT, flap), fn = gateRun(PatternLockSignal::K_SNARE, flap);
    int first = -1, wrong = 0, differ = 0;
    for (size_t i = 0; i < fl.bins.size(); i++) {
        const bool soft = fl.rate[i] >= PatternLockSignal::SW_RATE;
        if (soft && first < 0) first = (int)i;
        if (soft != fl.soft[i] || fl.bins[i] != (soft ? fs.bins[i] : fn.bins[i])) wrong++;
        if (fs.bins[i] != fn.bins[i]) differ++;
    }
    CHECK(first > 1 && first < 20 && wrong == 0 && differ > 10, "flapping: soft from report %d, %d reports wrong, the two "
          "variants differ on %d", first, wrong, differ);
}

// --- 14: the lock judges its predictions only (plan 5.3k) ---
struct Xorshift {
    uint32_t s;
    double next() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s / 4294967296.0; }
};
// The owner's case (2026-12-28): a kick on the 1 and a snare on the 3 of a 2 s bar (125 frames), and extra hits at
// random times at `rate` a second. With `random`, the two hits come at random times too, so nothing repeats and only the
// prediction (frozen on the pattern: the cycles before `random` starts) is left. Returns the locked share from the sixth
// bar (of the random part, if there is one).
static double ownersCase(double rate, uint32_t seed, bool random) {
    const uint32_t BAR = 125, BARS = 60;
    PatternLockSignal pl;
    pl.setVariant(PatternLockSignal::K_SNARE);
    static float a[PatternLockSignal::MAX_BINS], b[PatternLockSignal::MAX_BINS];
    Xorshift r{seed * 2654435761u + 1u};
    long on = 0, n = 0;
    bool was = false;     // stage D's event of 2 frames ago, decided now
    bool prev1 = false;
    float pw = 0.0f, p1 = 0.0f;
    for (uint32_t f = 0; f < BAR * BARS; f++) {
        pl.onFrame(f);
        const bool kick = !random && f % BAR == 10, snare = !random && f % BAR == 72;
        const bool extra = r.next() < (rate + (random ? 1.0 : 0.0)) / 62.5;
        const double pe = 0.1 + 0.9 * r.next();
        if (kick) pl.onKick(f);
        if (f >= 2 && was) {
            pl.onCandidate(f - 2, pw);
            pl.onSnare(f - 2);
        }
        was = prev1; pw = p1;
        prev1 = kick || snare || extra;
        p1 = kick || snare ? 0.9f : (float)pe;
        if (f && f % BAR == 0) pl.onCycle(f, 0.0f, (float)BAR, a, b);
        if (f >= 5 * BAR) { n++; on += pl.locked(); }
    }
    return (double)on / (double)n;
}
static void testOwnersCase() {
    for (int random = 0; random < 2; random++)
        for (double rate : {0.0, 0.5, 1.0, 2.0, 4.0}) {
            double m = 0;
            for (uint32_t s = 1; s <= 20; s++) m += ownersCase(rate, s, random != 0) / 20;
            std::printf("%s, %.1f extra hits/s: locked %.0f%%\n", random ? "only random hits" : "kick on 1, snare on 3", rate,
                        100 * m);
            CHECK(random ? m <= 0.05 : m >= 0.95, "%s, %.1f/s: locked %.3f", random ? "random" : "the owner's case", rate, m);
        }
}
// Known answers: one stage D event every 32 frames covers 7 of 32 frames, so q = (sum + 0.5) / 793.
static void testChanceLevel() {
    PatternLockSignal pl;
    int covered = 0;
    const uint32_t last = 2000, end = last - 5;
    for (uint32_t f = 0; f <= last; f++) {
        pl.onFrame(f);
        if (f >= 2 && (f - 2) % 32 == 13) { pl.onSnare(f - 2); pl.onCandidate(f - 2, 0.6f); }
    }
    for (uint32_t f = end - 791; f <= end; f++)
        for (int d = -3; d <= 3; d++) covered += (f + (uint32_t)d) % 32 == 13 && f + (uint32_t)d <= end;
    const double want = (covered * 0.6 + 0.5) / 793.0, got = PatternLockSignalTest::chance(pl);
    CHECK(std::fabs(got - want) < 1e-5, "chance level: %.6f, want %.6f", got, want);
    PatternLockSignal empty;
    empty.onFrame(0);
    CHECK(PatternLockSignalTest::chance(empty) == 0.5f, "nothing heard yet: %.3f", PatternLockSignalTest::chance(empty));
}
// The evidence is capped, so a long lock is lost as fast as a new one.
static void testEvidenceCap() {
    int off[2] = {0, 0};
    for (int k = 0; k < 2; k++) {
        const uint32_t stop = k ? 32u * 200 : 32u * 40;
        Drive d(PatternLockSignal::K_SNARE);
        const Events s = [=](uint32_t f) { return f < stop && f % 32 == 13; }, none = [](uint32_t) { return false; };
        for (uint32_t c = 64; c < stop + 32 * 30; c += 32) {
            d.run(c, none, s);
            d.cycle(c, 0.0f, 32.0f);
            if (c == stop) CHECK(d.pl.locked(), "locked while the event repeats");
            if (c > stop && !d.pl.locked() && !off[k]) off[k] = (int)(c - stop) / 32;
        }
    }
    CHECK(off[0] > 0 && off[0] == off[1], "cycles to lose a lock: %d after 40 cycles, %d after 200", off[0], off[1]);
    PatternLockSignal pl;
    CHECK(pl.setVariant(PatternLockSignal::K_SOFT) && !pl.setVariant(PatternLockSignal::VARIANTS) &&
          pl.variant() == PatternLockSignal::K_SOFT, "an unknown variant is refused, the variant kept");
}

// A prediction just before the check's end waits for its kicks to be final: a repeating event that stops, with a kick
// 3 frames after each later prediction, rejected 4 frames on by the kick evidence, loses its lock as if there were no kicks,
// wherever the reports fall; and an event that goes on keeps its lock wherever they fall.
static void testTrialsWait() {
    for (uint32_t at = 0; at < 32; at++) {
        int off[2] = {0, 0};
        for (int kicks = 0; kicks < 2; kicks++) {
            PatternLockSignal pl;
            pl.setVariant(PatternLockSignal::K_SNARE);
            float a[PatternLockSignal::MAX_BINS], b[PatternLockSignal::MAX_BINS];
            const uint32_t stop = 32 * 40 + 20;
            for (uint32_t f = 0; f < 32 * 80; f++) {
                pl.onFrame(f);
                if (f >= 2 && (f - 2) % 32 == 13 && f < stop) { pl.onCandidate(f - 2, 1.0f); pl.onSnare(f - 2); }
                if (kicks && f >= stop && f % 32 == 16) pl.onKick(f);
                if (kicks && f >= stop + 4 && f % 32 == 20) pl.reject(f - 4);
                if (f >= 64 && f % 32 == at) pl.onCycle(f, 0.0f, 32.0f, a, b);
                if (f == stop) CHECK(pl.locked(), "reports at %u: locked while the event repeats", (unsigned)at);
                if (f > stop && !pl.locked() && !off[kicks]) off[kicks] = (int)f;
            }
        }
        CHECK(off[0] > 0 && off[0] == off[1], "reports at %u: lock lost at %d, with rejected kicks at %d", (unsigned)at,
              off[0], off[1]);
    }
}

// --- 14 ---
// K_SNARE at cycles of 100 frames (the bar is the cycle: 1.6 s), no kicks or snares unless given: every prediction is a
// fill-in. Candidates {frame, p}, each decided 2 frames late; reports at the cycles' starts from 100 to `to`.
struct Cand { uint32_t f; float p; };
static void fillRun(Drive& d, const std::vector<Cand>& cs, uint32_t to, bool on, const Events& kick = nullptr) {
    d.pl.setFill(on);
    for (uint32_t f = d.next; f <= to; f++) {
        d.pl.onFrame(f);
        if (kick && kick(f)) d.pl.onKick(f);
        for (const Cand& c : cs)
            if (c.f + 2 == f) d.pl.onCandidate(c.f, c.p);
        if (f >= 100 && f % 100 == 0) d.cycle(f, 0.0f, 100.0f);
    }
    d.next = to + 1;
}
static std::vector<int> filledBins(const std::vector<Cand>& cs, uint32_t to = 300, bool on = true) {
    Drive d(PatternLockSignal::K_SNARE);
    fillRun(d, cs, to, on);
    return d.bins();
}
static void testFill() {
    const std::vector<int> none;
    struct Case { const char* what; std::vector<Cand> cs; std::vector<int> want; };
    const Case cases[] = {
        {"a repeat of 0.7 and 0.6", {{140, 0.7f}, {240, 0.6f}}, one(40)},
        {"a mean just under 0.65", {{140, 0.7f}, {240, 0.59f}}, none},
        {"heard once", {{240, 0.9f}}, none},
        {"a repeat 3 frames off, placed by the later", {{137, 0.9f}, {240, 0.9f}}, one(40)},
        {"a repeat 4 frames off", {{136, 0.9f}, {240, 0.9f}}, none},
        {"the nearest of two repeats is read", {{138, 0.9f}, {141, 0.2f}, {240, 0.9f}}, none},
        {"two hits 6 frames apart: the first only", {{140, 0.9f}, {146, 0.9f}, {240, 0.9f}, {246, 0.9f}}, one(40)},
        {"two hits 7 frames apart: both", {{140, 0.9f}, {147, 0.9f}, {240, 0.9f}, {247, 0.9f}}, {40, 47}},
        {"across the edge: 97 is 5 from the next cycle's 2", {{102, 0.9f}, {197, 0.9f}, {202, 0.9f}, {297, 0.9f}}, one(2)},
        {"a hit gone since the last bar", {{40, 0.9f}, {140, 0.9f}}, none},
    };
    for (const Case& c : cases) {
        const std::vector<int> got = filledBins(c.cs);
        CHECK(got == c.want, "fill, %s: %s, want %s", c.what, str(got).c_str(), str(c.want).c_str());
        CHECK(filledBins(c.cs, 300, false).empty(), "fill off, %s: a prediction", c.what);
    }
    // the cycle's own predictions stay and keep the fill-ins 6 frames off: kicks at 20 of every cycle (K folds
    // them), hits at 26 (6 from the kick: left out) and 60 (kept)
    std::vector<Cand> cs;
    for (uint32_t c = 0; c < 20; c++) cs.push_back({c * 100 + 26, 0.9f}), cs.push_back({c * 100 + 60, 0.9f});
    const Events kick = [](uint32_t f) { return f % 100 == 20; };
    Drive own(PatternLockSignal::K), with(PatternLockSignal::K);
    fillRun(own, cs, 2000, false, kick);
    fillRun(with, cs, 2000, true, kick);
    CHECK(own.bins() == one(20), "the kicks alone: %s", str(own.bins()).c_str());
    CHECK(with.bins() == (std::vector<int>{20, 60}), "beside the kicks: %s", str(with.bins()).c_str());
    // the previous cycle's prediction just before this one's start: the cycle at 300 predicts its bin 97 (397, not heard);
    // the one at 400 has only the hit at 302 repeating, which would be predicted at 402, 5 frames after it
    const std::vector<Cand> edge = {{197, 0.9f}, {202, 0.9f}, {297, 0.9f}, {302, 0.9f}};
    Drive p(PatternLockSignal::K_SNARE);
    fillRun(p, edge, 300, true);
    CHECK(p.bins() == one(97), "the cycle at 300: %s", str(p.bins()).c_str());
    fillRun(p, edge, 400, true);
    CHECK(p.bins() == none, "the cycle at 400, 5 frames after a prediction: %s", str(p.bins()).c_str());
    // a bar of four cycles of 25 frames: the hit is predicted in its own cycle of the bar only
    for (uint32_t k = 0; k < 4; k++) {
        Drive b(PatternLockSignal::K_SNARE);
        b.pl.setFill(true);
        for (uint32_t f = 0; f <= 400 + 25 * k; f++) {
            b.pl.onFrame(f);
            if (f % 100 == 37) b.pl.onCandidate(f - 2, 0.9f);
            if (f >= 100 && f % 25 == 0) b.cycle(f, 0.0f, 25.0f);
        }
        CHECK(b.bins() == (k == 1 ? one(10) : none), "a bar of four cycles, cycle %u: %s", (unsigned)k, str(b.bins()).c_str());
    }
}

// --- 15 ---
// K_SOFT with a candidate `at` frames into every cycle of `P` frames, its p by the cycle's place in the bar (p[i], 0: none;
// 4 cycles from frame 64). Returns the bins predicted in each of the bar's 4 cycles, after 40 cycles.
static std::vector<std::vector<int>> shareBar(double P, double at, const std::vector<float>& p, bool on) {
    std::vector<std::vector<int>> out;
    Drive d(PatternLockSignal::K_SOFT);
    d.pl.setShare(on);
    const int bar = (int)p.size();
    std::vector<std::pair<uint32_t, float>> cs;
    for (int c = 0; c < 48; c++)
        if (p[(size_t)(c % bar)] > 0.0f) cs.push_back({(uint32_t)std::lround(64.0 + P * c + at), p[(size_t)(c % bar)]});
    int rep = 0;
    for (uint32_t f = 0; out.size() < (size_t)bar; f++) {
        d.pl.onFrame(f);
        for (const auto& c : cs)
            if (c.first + 2 == f) d.pl.onCandidate(c.first, c.second);
        const double s = 64.0 + P * rep;
        if ((double)f < s) continue;
        d.cycle(f, (float)((double)f - s), (float)P);
        if (rep >= 40 - 40 % bar) out.push_back(d.bins());
        rep++;
    }
    return out;
}
static void testShare() {
    const std::vector<int> none;
    const auto near = [](const std::vector<int>& v, int bin) { return v.size() == 1 && std::abs(v[0] - bin) <= 1; };
    for (double P : {32.0, 27.17}) {   // the second as trance-goa's: neither the period nor the bar is a whole frame
        // the bar's four beats, trance-goa's shape: kick alone (scored low), with a snare, kick alone, with a snare
        const std::vector<float> goa{0.27f, 0.83f, 0.27f, 0.83f};
        const auto off = shareBar(P, 5.0, goa, false), on = shareBar(P, 5.0, goa, true);
        CHECK(off[0].empty() && off[2].empty() && near(off[1], 5) && near(off[3], 5), "P %.2f, off: %s | %s | %s | %s", P, str(off[0]).c_str(),
              str(off[1]).c_str(), str(off[2]).c_str(), str(off[3]).c_str());
        for (int k = 0; k < 4; k++)
            CHECK(near(on[(size_t)k], 5), "P %.2f, shared, beat %d: %s, want one near 5", P, k, str(on[(size_t)k]).c_str());
        // heard on one, two and three of the beats: never on another
        for (const std::vector<float>& p : {std::vector<float>{0.9f, 0, 0, 0}, {0.9f, 0, 0.9f, 0}, {0.9f, 0.9f, 0.9f, 0}}) {
            const auto v = shareBar(P, 5.0, p, true);
            for (int k = 0; k < 4; k++)
                CHECK(p[(size_t)k] > 0 ? near(v[(size_t)k], 5) : v[(size_t)k] == none, "P %.2f, heard on %g %g %g %g, beat %d: %s", P,
                      (double)p[0], (double)p[1], (double)p[2], (double)p[3], k, str(v[(size_t)k]).c_str());
        }
    }
    // a cycle of a whole bar (100 frames): nothing to share
    CHECK(shareBar(100.0, 40.0, {0.9f, 0.3f}, true) == shareBar(100.0, 40.0, {0.9f, 0.3f}, false), "a cycle of a bar changed");
    // the longest period with two in the bar (93.7 frames, the most bins the shared mean holds), a hit in its last frames
    const auto longest = shareBar(93.7, 91.0, {0.9f, 0.4f}, true);
    CHECK(near(longest[0], 91) && near(longest[1], 91), "P 93.7: %s | %s", str(longest[0]).c_str(), str(longest[1]).c_str());
}

int main() {
    testShare();
    testFill();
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
    testFoldOffset();
    testRecordFields();
    testRecordText();
    testOneMatchWindow();
    testSnareTrain();
    testBarMultiple();
    testSoftFold();
    testSoftWrap();
    testCandidates();
    testGate();
    testChanceLevel();
    testEvidenceCap();
    testTrialsWait();
    testOwnersCase();
    if (failures) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("PatternLockSignal: all passed (PL_MUTANT %d)\n", PL_MUTANT);
    return 0;
}
