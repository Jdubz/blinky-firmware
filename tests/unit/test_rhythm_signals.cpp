/**
 * RhythmSignals unit tests (blinky-things/audio/RhythmSignals.h), native C++: the long-run cases the parity test
 * (tests/tracker/test_rhythm_signals_parity.py, 60 s clips) can't reach. Review findings of 2026-12-03:
 *
 *   1. Uptime: the same input from frame 0, from 2^25 (~6 days) and across the uint32 wrap gives the same outputs
 *      (no float precision decay, no counter overflow, frame differences across the wrap).
 *   2. A long quiet gap (> 65536 frames) can't alias old supervisor entries back into the window.
 *   3. A halving remap of counts at the ceiling keeps the bin's p (no uint16 wrap on the next hit).
 *   4. A cycle off the lock reports no repPred (hasRepPred false), not the last value.
 *   6. Built with -Ofast too (the firmware core's flags, -ffinite-math-only): "not measured" is a flag, so the
 *      checks hold where NaN tests would be compiled away.
 *   5. A cycle too long for S3's bins is counted (the stream's s3x).
 *   9. The trust Q's rise time constant (2 s) within 10% (plan 4.11).
 *  10. Firmware-only choices pinned: the 88-bin cap's edge, lockSupport's 8 s exponential time constant.
 *  11. S1's re-open reads the last two ended cycles, both scored: cycles off the lock can't re-open it.
 *  12. The 2026-12-04 parity fixes (plan 4.5-4.7), each at its boundary: the event rings (the newest 96: the vote at
 *      the binding edge, every kick of the longest cycle S3 scores, events dropped at 32768 frames); S1 locks at every
 *      decision cadence (acfPeriodMs 50-500) and its window spans T_switch; a re-open that ends keeps the older
 *      entries; the evidence boundary (125 frames, inclusive); exact 4% families, an exact 60% share, an event exactly
 *      8 s old and a 64-frame interval; S3's 30 s silence reset with the cycles off the lock.
 *      tests/tracker/test_rhythm_signals_mirror.py runs the same cases on the Python mirror, with a wrong variant of
 *      each that must fail.
 *   8. Agreement needs kick events in the last 2 s, like S1's decisions (undefined on room noise).
 *  13. The pattern-sequence table (plan 4.18, form (b); PatternSequence.h), the cases of
 *      tests/tracker/test_pattern_sequence.py on the chip's code: A B A B (the next pattern predicted, weights as the
 *      counts give them, the choice by summed repPred, ties to 1x), A B A C, one pattern (a tie: 1x every cycle),
 *      fills, the ceiling over 10,000 cycles, remap within the family, reset across it, the 2-30 s freeze and the
 *      30 s reset, and a cycle off the lock breaking the chain.
 *  14. The cycle choice (plan 4.24; CycleChoice.h), the known answers of tests/tracker/test_cycle_choice.py on the
 *      chip's code: the pool, the matching, a beat-periodic pattern (1x on every cycle), a bar-only pattern (x4 at
 *      cycle 12), x3 meter (x3 at cycle 11), exactly 0.05 of lead never switches, a dormant incumbent hands back,
 *      novelty quarters the counts and restarts the section.
 *   7. The high-band picker fires at the scale of its real input (getHighFlux, a per-bin mean: peaks of 0.003-0.02
 *      on the reviews). Until 2026-12-03 HIGH_DELTA was the kick delta (0.02) and it never fired on the chip.
 *
 * Compile and run (CI: pr-validation.yml, "Tracker Harness"):
 *   g++ -std=c++17 -O1 -I blinky-things tests/unit/test_rhythm_signals.cpp -o build/test_rhythm_signals
 */
#include <cmath>
#include <cstdint>
#include <cstdio>

#ifndef ARDUINO_ARCH_NRF52
#define ARDUINO_ARCH_NRF52 1   // hal/Platform.h: RhythmSignals owns the snare score; the host builds the nRF52840's
#endif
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

struct RhythmSignalsTest {
    static float p(const RhythmSignals& r, int i) { return r.p(i); }
    static int nb(const RhythmSignals& r) { return r.nb_; }
    static void setCounts(RhythmSignals& r, int i, uint16_t a, uint16_t b) { r.alpha_[i] = a; r.beta_[i] = b; }
    static uint16_t alpha(const RhythmSignals& r, int i) { return r.alpha_[i]; }
    static bool ccPeak(const uint16_t* a, const uint16_t* b, int n, int j) { return CycleChoice::peak(a, b, n, j); }
    static uint16_t beta(const RhythmSignals& r, int i) { return r.beta_[i]; }
    static float trustTarget(const RhythmSignals& r) { return r.trustTarget_; }
    static void decide(RhythmSignals& r, uint32_t f, float g, bool reopen) { r.decide(f, g, reopen, true); }
    static float kickVote(const RhythmSignals& r, uint32_t now) { return RhythmSignals::ioiPeriod(r.kicks_, nullptr, now); }
    static void pushKick(RhythmSignals& r, uint32_t f) { r.kicks_.push(f); }
    static int kicksKept(const RhythmSignals& r) { return r.kicks_.count; }
    static const PatternSequence& ps(const RhythmSignals& r) { return r.ps_; }
    static const CycleChoice& cc(const RhythmSignals& r) { return r.cc_; }
    static uint16_t psAlpha(const RhythmSignals& r, int j, int i) { return r.ps_.alpha_[j][i]; }
    static uint16_t psN(const RhythmSignals& r, int j) { return r.ps_.n_[j]; }
    static uint16_t psTable(const RhythmSignals& r, int i, int j) { return r.ps_.table_[i][j]; }
    // the cycle choice's sums: the 1x's and x4's, then its choice rule
    static void ccSet(CycleChoice& cc, float m0, float d0, float m1, float d1) {
        for (int k = 0; k <= CycleChoice::NC; k++) cc.sumM_[k] = cc.sumD_[k] = 0.0f;
        cc.sumM_[0] = m0;
        cc.sumD_[0] = d0;
        cc.sumM_[1] = m1;
        cc.sumD_[1] = d1;
    }
    static void ccChoose(CycleChoice& cc, int nb, float T) { cc.choose(nb, T); }
    static uint32_t oldestWindowAge(const RhythmSignals& r) {
        const int newest = (r.winHead_ + RhythmSignals::SUP_WIN - 1) % RhythmSignals::SUP_WIN;
        const int oldest = (r.winHead_ + RhythmSignals::SUP_WIN - r.winCount_) % RhythmSignals::SUP_WIN;
        return r.winFrame_[newest] - r.winFrame_[oldest];
    }
};

static void frame(RhythmSignals& r, uint32_t f, bool kick) { r.onFrame(f, kick ? 1.0f : 0.0f, 0.0f, kick ? 20.0f : 0.0f); }

// Four-on-the-floor kicks every `period` frames from frame `base`, a decision every 6 frames, a cycle at each kick.
static void drive(RhythmSignals& r, uint32_t base, int frames, int period, float decisionPeriod, int cyclePeriod) {
    const int lag[3] = {period, period, period};
    const float str[3] = {0.5f, 0.5f, 0.5f};
    for (int f = 0; f < frames; f++) {
        const uint32_t fr = base + static_cast<uint32_t>(f);
        const bool kick = f % period == 0;
        r.onFrame(fr, kick ? 1.0f : 0.0f, 0.0f, kick ? 20.0f : 0.0f);
        if (f % 6 == 0) r.onDecision(fr, decisionPeriod, lag, str);
        if (f % cyclePeriod == 0) r.onCycle(fr, 0.0f, static_cast<float>(cyclePeriod));
    }
}

static bool same(float a, float b) { return a == b; }   // no NaN in RhythmSignals: plain equality

// CycleChoice::peak (2026-12-08, a code review; test_cycle_choice.py's test_a_bin_never_hit_is_never_predicted): a bin
// seen once as a miss, quartered (a = 0, b = 64 in Q8: p = 0.4 exactly) and above its neighbours is not predicted; the
// same with a quartered hit (a = 64, b = 0) is.
static void testCycleChoiceNeverHitNotPredicted() {
    const uint16_t a0[4] = {0, 0, 0, 0}, b0[4] = {64, 256, 256, 256};
    CHECK(!RhythmSignalsTest::ccPeak(a0, b0, 4, 0), "a bin never hit is predicted");
    const uint16_t a1[4] = {64, 0, 0, 0}, b1[4] = {0, 256, 256, 256};
    CHECK(RhythmSignalsTest::ccPeak(a1, b1, 4, 0), "a quartered hit is not predicted");
}

// A cycle cut short by the next start (2026-12-08, a code review; plan 4.7): 30-frame cycles (16 bins of 1.875 frames)
// with a kick on each start, no decisions (every cycle on the lock). The cycle from 1500 (kicks at 1500 and 1510) ends
// at 1520, when the next one is reported (a forward phase correction): 20 frames heard, bins b with b x 1.875 < 20, so
// bins 0-10. Only those are learned and scored (bins 11-15 neither hit nor miss), the kick at 1520 is the next cycle's
// alone, the cycle choice learns the same 11 bins of its segment, and the table, which learns whole cycles, skips it
// and breaks its chain. Until the fix the window ran to 1520 + 10 - 1/2 bin: bins 12-15 were learned as misses never
// heard and the kick at 1520 was a hit in bin 11 here and in bin 0 of the next cycle (repPred -0.06).
static void testCutShortCycleLearnsHeardBins() {
    RhythmSignals r;
    for (uint32_t f = 0; f <= 1500; f++) {
        frame(r, f, f % 30 == 0);
        if (f % 30 == 0) r.onCycle(f, 0.0f, 30.0f);
    }
    for (uint32_t f = 1501; f <= 1520; f++) frame(r, f, f == 1510 || f == 1520);
    const int nb = RhythmSignalsTest::nb(r);
    CHECK(nb == 16, "30 frames are 16 bins (%d)", nb);
    uint16_t a[88], b[88];
    float p[88];
    for (int i = 0; i < nb; i++) {
        a[i] = RhythmSignalsTest::alpha(r, i);
        b[i] = RhythmSignalsTest::beta(r, i);
        p[i] = RhythmSignalsTest::p(r, i);
    }
    const CycleChoice& cc = RhythmSignalsTest::cc(r);
    const int ptr = cc.pointer(0), n4 = cc.bins(0);
    uint16_t ca[64], cb[64];
    for (int i = 0; i < n4; i++) { ca[i] = cc.alphaAt(0, i); cb[i] = cc.betaAt(0, i); }
    uint16_t psn[PatternSequence::K];
    for (int j = 0; j < PatternSequence::K; j++) psn[j] = RhythmSignalsTest::psN(r, j);
    // repPred over the heard bins 0-10 with hits at 0 and 5 (1510 / 1.875 = 5.33): each hit scores the best p within
    // +-1 bin, each heard bin not within a bin of a hit (2, 3, 7-10) its miss
    uint32_t sA = 0, sAll = 0;
    for (int i = 0; i < nb; i++) { sA += a[i]; sAll += a[i] + b[i]; }
    const float rr = (sA / 256.0f + 0.5f) / (sAll / 256.0f + 1.0f);
    float ic = -log2f(fmaxf(fmaxf(p[15], p[0]), p[1])) - log2f(fmaxf(fmaxf(p[4], p[5]), p[6]));
    float ic0 = -2.0f * log2f(rr);
    const int gaps[6] = {2, 3, 7, 8, 9, 10};
    for (int g : gaps) { ic -= log2f(1.0f - p[g]); ic0 -= log2f(1.0f - rr); }
    r.onCycle(1520, 0.0f, 30.0f);
    CHECK(r.hasRepPred(), "a cycle cut short is scored on the bins heard");
    CHECK(fabsf(r.repPred() - (1.0f - ic / ic0)) < 1e-4f, "repPred over the heard bins: %f, expected %f", r.repPred(),
          1.0f - ic / ic0);
    bool heard = true, unheard = true;
    for (int i = 0; i < nb; i++) {
        const int da = RhythmSignalsTest::alpha(r, i) - a[i], db = RhythmSignalsTest::beta(r, i) - b[i];
        if (i <= 10) heard = heard && da + db == 256 && (da == 256) == (i == 0 || i == 5);
        else unheard = unheard && da == 0 && db == 0;
    }
    CHECK(heard, "bins 0-10 learned once each, hits at 0 and 5");
    CHECK(unheard, "bins 11-15, after the next start, neither hit nor miss");
    bool ccHeard = true, ccUnheard = true;
    for (int i = 0; i < nb; i++) {
        const int j = (ptr + i) % n4;
        const int d = cc.alphaAt(0, j) + cc.betaAt(0, j) - ca[j] - cb[j];
        if (i <= 10) ccHeard = ccHeard && d == 256;
        else ccUnheard = ccUnheard && d == 0;
    }
    CHECK(ccHeard && ccUnheard, "the cycle choice's x4 learns the same 11 bins of its segment (%d %d)", ccHeard,
          ccUnheard);
    bool psSame = true;
    for (int j = 0; j < PatternSequence::K; j++) psSame = psSame && RhythmSignalsTest::psN(r, j) == psn[j];
    CHECK(psSame && RhythmSignalsTest::ps(r).last() < 0, "the table skips a truncated cycle and breaks its chain");
    const uint16_t a0 = RhythmSignalsTest::alpha(r, 0);
    for (uint32_t f = 1521; f <= 1550; f++) frame(r, f, f == 1550);
    r.onCycle(1550, 0.0f, 30.0f);
    CHECK(r.hasRepPred() && RhythmSignalsTest::alpha(r, 0) == a0 + 256,
          "the next cycle learns the kick at 1520 in bin 0");
}

// A jitter-sized overlap (the next start 1 frame early, 0.53 bin): every bin is heard (15 x 1.875 < 29), but the kick
// at the next start (1529, rel 29 >= 29 - 1/2 bin) is the next cycle's bin 0 only. Until the fix it was also a hit in
// this cycle's bin 15.
static void testOverlapKickLearnedOnce() {
    RhythmSignals r;
    for (uint32_t f = 0; f <= 1500; f++) {
        frame(r, f, f % 30 == 0);
        if (f % 30 == 0) r.onCycle(f, 0.0f, 30.0f);
    }
    for (uint32_t f = 1501; f <= 1529; f++) frame(r, f, f == 1529);
    const int nb = RhythmSignalsTest::nb(r);
    uint16_t a[88], b[88];
    for (int i = 0; i < nb; i++) { a[i] = RhythmSignalsTest::alpha(r, i); b[i] = RhythmSignalsTest::beta(r, i); }
    r.onCycle(1529, 0.0f, 30.0f);
    bool once = true;
    for (int i = 0; i < nb; i++) {
        const int da = RhythmSignalsTest::alpha(r, i) - a[i], db = RhythmSignalsTest::beta(r, i) - b[i];
        once = once && da + db == 256 && (da == 256) == (i == 0);
    }
    CHECK(once, "every bin learned once, the hit at 0 only (bin 15: %d %d)", RhythmSignalsTest::alpha(r, 15) - a[15],
          RhythmSignalsTest::beta(r, 15) - b[15]);
    const uint16_t a0 = RhythmSignalsTest::alpha(r, 0);
    for (uint32_t f = 1530; f <= 1559; f++) frame(r, f, f == 1559);
    r.onCycle(1559, 0.0f, 30.0f);
    CHECK(RhythmSignalsTest::alpha(r, 0) == a0 + 256, "the next cycle learns the kick at 1529 in bin 0");
}

static void testUptime() {
    const uint32_t bases[3] = {0u, 1u << 25, 0xFFFFFFFFu - 3000u};
    RhythmSignals r[3];
    for (int k = 0; k < 3; k++) drive(r[k], bases[k], 6000, 30, 30.0f, 30);
    for (int k = 1; k < 3; k++) {
        CHECK(same(r[k].lockPeriod(), r[0].lockPeriod()), "lock base %d: %f vs %f", k, r[k].lockPeriod(), r[0].lockPeriod());
        CHECK(r[k].hasRepPred() == r[0].hasRepPred() && same(r[k].repPred(), r[0].repPred()),
              "repPred base %d: %f vs %f", k, r[k].repPred(), r[0].repPred());
        CHECK(same(r[k].repN(), r[0].repN()), "repN base %d: %f vs %f", k, r[k].repN(), r[0].repN());
        CHECK(r[k].kickEvents() == r[0].kickEvents(), "events base %d: %u vs %u", k, r[k].kickEvents(), r[0].kickEvents());
        CHECK(r[k].hasAgree() == r[0].hasAgree() && same(r[k].agree(), r[0].agree()), "agree base %d", k);
    }
    CHECK(r[0].hasRepPred() && r[0].repPred() > 0.85f, "steady repPred %f", r[0].repPred());
    CHECK(r[0].locked() && r[0].lockPeriod() == 30.0f, "locked at 30: %f", r[0].lockPeriod());
}

static void testQuietGapCantAlias() {
    RhythmSignals r;
    drive(r, 0, 3000, 30, 30.0f, 30);                 // locked at 30
    CHECK(r.lockPeriod() == 30.0f, "lock %f", r.lockPeriod());
    // 65536 + 100 frames later (aliases to a 100-frame age in 16 bits), a different tempo with evidence: the old
    // entries must not count, so no full window yet and no switch within the first second.
    const uint32_t after = 3000u + 65536u + 100u;
    drive(r, after, 60, 45, 45.0f, 45);
    CHECK(r.switches() == 0, "switched after a quiet gap: %u", r.switches());
}

static void testRemapAtCeilingKeepsP() {
    RhythmSignals r;
    drive(r, 0, 60 * 400, 30, 60.0f, 60);             // a 2-beat cycle (60 frames), kicks on both beats
    const int nb = RhythmSignalsTest::nb(r);
    CHECK(nb > 0, "S3 active");
    for (int i = 0; i < nb; i++) {                    // push every bin to the ceiling, kick bins all hits
        const bool kickBin = (i == 0 || i == nb / 2);
        RhythmSignalsTest::setCounts(r, i, kickBin ? 51200 : 0, kickBin ? 0 : 51200);
    }
    drive(r, 60 * 400, 300, 30, 30.0f, 30);           // the period halves to 30: remap sums both halves
    CHECK(RhythmSignalsTest::p(r, 0) > 0.9f, "kick bin p after the remap and a hit: %f", RhythmSignalsTest::p(r, 0));
}

static void testOffLockReportsNan() {
    RhythmSignals r;
    drive(r, 0, 3000, 30, 30.0f, 30);
    CHECK(r.hasRepPred(), "scored while on the lock");
    // the tracker's cycles wander to 45 (another family) while S1 holds 30: the cycles are skipped
    drive(r, 3000, 300, 30, 30.0f, 45);
    CHECK(!r.hasRepPred(), "off-lock cycles report no repPred (has %d, %f)", r.hasRepPred(), r.repPred());
}

// S3 follows S1's lock in force at a cycle's start (plan 4.5, 4.7; 2026-12-05). Before the first lock L follows g,
// which is not a lock: decisions at 45 while the tracker's cycles are 30 (another family) must not make the cycles
// off-lock. The chip until 2026-12-05 took L (= g) as the lock and reported no repPred here.
static void testNoLockBeforeTheFirstLock() {
    RhythmSignals r;
    drive(r, 0, 240, 30, 45.0f, 30);                  // 3.8 s: S1 isn't locked yet (its window needs 4.5 s)
    CHECK(!r.locked(), "not locked yet");
    CHECK(r.hasRepPred(), "cycles before the first lock are scored, not off a lock that doesn't exist (has %d)",
          r.hasRepPred());
}

// A cycle that started before the decision S1 first locked at (a forward phase correction reports it at the decision,
// `back` frames late) started without a lock: scored. The next cycle, after the lock at 45, is off it. Each has a kick
// (repPred needs one).
static void testCycleStartedBeforeTheLockHasNone() {
    RhythmSignals r;
    const int lag[3] = {30, 30, 30};
    const float str[3] = {0.5f, 0.5f, 0.5f};
    uint32_t lockedAt = 0;
    for (uint32_t f = 0; f < 1000 && !lockedAt; f++) {
        frame(r, f, f % 30 == 0);
        if (f % 30 == 0 && f > 0) r.onCycle(f, 0.0f, 30.0f);
        if (f % 6 == 0) {
            r.onDecision(f, 45.0f, lag, str);
            if (r.locked()) lockedAt = f;
        }
    }
    CHECK(lockedAt > 0 && r.lockPeriod() == 45.0f, "locked at 45 (frame %u)", lockedAt);
    r.onCycle(lockedAt, 4.0f, 30.0f);                 // began 4 frames before the lock
    for (uint32_t f = lockedAt + 1; f <= lockedAt + 26; f++) frame(r, f, f == lockedAt + 10);
    r.onCycle(lockedAt + 26, 0.0f, 30.0f);            // scores the straddling cycle
    CHECK(r.hasRepPred(), "the cycle that began before the lock is scored");
    for (uint32_t f = lockedAt + 27; f <= lockedAt + 56; f++) frame(r, f, f == lockedAt + 40);
    r.onCycle(lockedAt + 56, 0.0f, 30.0f);            // scores the cycle that began after the lock: off it
    CHECK(!r.hasRepPred(), "the cycle that began after the lock at 45 is off it (has %d)", r.hasRepPred());
}

static void testLongCycleCounted() {
    RhythmSignals r;
    drive(r, 0, 2000, 200, 200.0f, 200);              // 200-frame (3.2 s) cycles: more than 88 bins
    CHECK(r.s3SkippedLong() > 0, "long cycles counted: %u", r.s3SkippedLong());
    CHECK(!r.hasRepPred(), "no repPred for them");
}

static void testTrustFallsAtOnceRisesSlowly() {
    RhythmSignals r;
    drive(r, 0, 3000, 30, 30.0f, 30);                 // steady: repPred high, Q up
    const float high = r.trust();
    CHECK(r.hasTrust() && high > 0.3f, "Q on steady kicks %f", high);
    // the pattern goes flat (peakiness 0 -> the map's floor): Q follows down at once
    float flat[30];
    for (float& v : flat) v = 1.0f;
    r.onPattern(flat, 30);
    r.onFrame(3000, 0.0f, 0.0f, 0.0f);
    CHECK(r.trust() <= 0.0001f, "Q after a flat pattern %f", r.trust());
    // a peaked pattern again: Q rises toward its target with a 2 s (125-frame) time constant, so it crosses
    // 1 - 1/e of the target at frame 125; within 10% (plan 4.11 L1)
    float peak[30] = {0};
    peak[0] = 1.0f;
    r.onPattern(peak, 30);
    const float target = RhythmSignalsTest::trustTarget(r);
    CHECK(target > 0.3f, "Q's target after the peaked pattern %f", target);
    int crossed = -1;
    for (int f = 1; f <= 400 && crossed < 0; f++) {
        r.onFrame(3000 + static_cast<uint32_t>(f), 0.0f, 0.0f, 0.0f);
        if (r.trust() >= target * (1.0f - expf(-1.0f))) crossed = f;
    }
    CHECK(crossed >= 113 && crossed <= 137, "Q's rise crossed 1 - 1/e at frame %d, want 125 +- 10%%", crossed);
    for (int f = 401; f <= 2000; f++) r.onFrame(3000 + static_cast<uint32_t>(f), 0.0f, 0.0f, 0.0f);
    CHECK(fabsf(r.trust() - target) < 1e-3f, "Q settles at its target: %f vs %f", r.trust(), target);
}

// The high-band picker at the scale of its real input (getHighFlux, a per-bin mean). Measured on the harness's frame
// dumps of 8 corpus tracks against their ADTOF labels, lone hits (no other drum within 60 ms), peak getHighFlux
// within 3 frames: lone snares median 0.0041, lone hats median 0.00176; the device-level pink noise of synthetic A9
// stays in 0..0.00227 (median 0.00089). Base level: the tracks' median frame, about 0.0001. So at HIGH_DELTA
// (0.002745, the snare fit) a median snare fires, a median hat on a quiet band doesn't, and noise can't (x - mean
// never reaches the delta). Until 2026-12-03 the delta was the kick one (0.02) and the snares didn't fire either.
static int highEventsOn(float hit, float base, bool noise) {
    RhythmSignals r;
    const int period = 30, n = 40;
    uint32_t lcg = 12345u;
    for (int f = 0; f < period * n; f++) {
        float x = base;
        if (noise) {
            lcg = lcg * 1664525u + 1013904223u;
            x = 0.00227f * static_cast<float>(lcg >> 8) / 16777216.0f;   // uniform in [0, 0.00227)
        } else if (f % period == period - 1) {
            x = hit;
        }
        // music present: a SuperFlux onset every period
        r.onFrame(static_cast<uint32_t>(f), 0.0f, x, f % period == period - 1 ? 20.0f : 0.0f);
    }
    return static_cast<int>(r.highEvents()) + (r.kickEvents() ? 1000 : 0);   // no bass flux: never a kick event
}

static void testHighBandFiresAtRealScale() {
    const int snares = highEventsOn(0.0041f, 0.0001f, false);
    CHECK(snares == 40, "high-band events on 40 median snares: %d", snares);
    const int hats = highEventsOn(0.00176f, 0.0001f, false);
    CHECK(hats == 0, "high-band events on 40 median hats: %d", hats);
    const int noise = highEventsOn(0.0f, 0.0f, true);
    CHECK(noise == 0, "high-band events on device-level noise: %d", noise);
    // A steady band (no transient) gives none.
    RhythmSignals q;
    for (int f = 0; f < 1200; f++) q.onFrame(static_cast<uint32_t>(f), 0.0f, 0.0041f, f % 30 == 0 ? 20.0f : 0.0f);
    CHECK(q.highEvents() == 0, "high-band events on a steady band: %u", q.highEvents());
}

// Firmware-only choices of the port (rhythm_xref.py applies them to the reference; these pin them):

// S3 sees every kick of the longest cycle it scores (176 frames, 88 bins) at the densest the picker allows (one per 3
// frames): 58 kicks, each learned as a hit in its own bin. The old 32-event ring kept the newest 32 (frames 24..117
// learned misses). The rings keep the newest EVENT_RING (96): 8 s at 12 events a second.
static void testS3SeesEveryKickOfALongCycle() {
    RhythmSignals r;
    for (int f = 0; f <= 176; f++) {
        if (f % 176 == 0) r.onCycle(static_cast<uint32_t>(f), 0.0f, 176.0f);
        frame(r, static_cast<uint32_t>(f), f % 3 == 0);
    }
    int hits = 0;
    for (int i = 0; i < RhythmSignalsTest::nb(r); i++) hits += RhythmSignalsTest::alpha(r, i) == 256;
    CHECK(r.kickEvents() == 58 && RhythmSignalsTest::nb(r) == 88 && hits == 58,
          "kicks %u, bins %d, bins that learned a hit %d (want 58)", r.kickEvents(), RhythmSignalsTest::nb(r), hits);
}

// The kick vote at the ring's edge (plan 4.6): 97 events in 494 frames, all inside 8 s. Intervals: 9 (the oldest),
// then twenty 7s, twenty 9s and fifty-five 3s (too short to count). Over all 97 the mode is 9 (21 against 20); the
// ring keeps the newest 96, where 7 and 9 tie and the shorter bin wins: 7. rhythm_ref.ioi_period_frames does the same.
static void testKickVoteReadsTheNewest96() {
    int gaps[96], n = 0;
    gaps[n++] = 9;
    for (int i = 0; i < 20; i++) { gaps[n++] = 3; gaps[n++] = 7; }
    for (int i = 0; i < 20; i++) { gaps[n++] = 3; gaps[n++] = 9; }
    while (n < 96) gaps[n++] = 3;
    bool ev[700] = {false};
    uint32_t f = 100;
    ev[f] = true;
    for (int g : gaps) { f += static_cast<uint32_t>(g); ev[f] = true; }
    RhythmSignals r;
    for (uint32_t k = 0; k <= f; k++) frame(r, k, ev[k]);
    CHECK(r.kickEvents() == 97 && RhythmSignalsTest::kicksKept(r) == 96, "events %u kept %d", r.kickEvents(),
          RhythmSignalsTest::kicksKept(r));
    const float v = RhythmSignalsTest::kickVote(r, f);
    CHECK(v == 7.0f, "kick vote at the ring's edge %f, want 7 (the newest 96; all 97 would give 9)", v);
}

// The vote's window and interval boundaries (plan 4.6): an event exactly 500 frames (8 s) old is out, one 499 old is
// in; an interval of exactly 64 frames (IOI_MAX) is out, 63 is in.
static float voteOf(const uint32_t* e, int n, uint32_t now) {
    RhythmSignals r;
    for (int i = 0; i < n; i++) RhythmSignalsTest::pushKick(r, e[i]);
    return RhythmSignalsTest::kickVote(r, now);
}

static void testIoiBoundaries() {
    const uint32_t a[5] = {0, 30, 60, 90, 120}, b[5] = {1, 31, 61, 91, 121};
    const uint32_t c[5] = {0, 64, 128, 192, 256}, d[5] = {0, 63, 126, 189, 252};
    CHECK(voteOf(a, 5, 500) == 0.0f, "the oldest event exactly 500 frames old must be out: vote %f", voteOf(a, 5, 500));
    CHECK(voteOf(b, 5, 500) == 30.0f, "499 frames old is in: vote %f", voteOf(b, 5, 500));
    CHECK(voteOf(c, 5, 300) == 0.0f, "a 64-frame interval is out: vote %f", voteOf(c, 5, 300));
    CHECK(voteOf(d, 5, 300) == 63.0f, "a 63-frame interval is in: vote %f", voteOf(d, 5, 300));
}

// Events are stored mod 65536 and dropped once EVENT_KEEP (32768) frames old, and all of them after a jump that long in
// the frame clock: no stored age is ambiguous. S1's evidence keeps the last kick's full frame.
static void testEventsDroppedAt32768() {
    RhythmSignals r;
    frame(r, 0, false);
    frame(r, 30, true);
    frame(r, 60, true);
    frame(r, 30 + 32767, false);
    CHECK(RhythmSignalsTest::kicksKept(r) == 2, "32767 frames old: kept (%d)", RhythmSignalsTest::kicksKept(r));
    frame(r, 30 + 32768, false);
    CHECK(RhythmSignalsTest::kicksKept(r) == 1, "32768 frames old: dropped (%d)", RhythmSignalsTest::kicksKept(r));
    frame(r, 60 + 32768 + 40000, false);
    CHECK(RhythmSignalsTest::kicksKept(r) == 0 && r.lastKickFrame() == 60, "after a jump: kept %d, last kick %u",
          RhythmSignalsTest::kicksKept(r), r.lastKickFrame());
}

// S3's bin cap (MAX_BINS 88, 32 ms bins): a 176-frame cycle has exactly 88 bins and is scored; 177 frames needs 92
// and is skipped and counted (the stream's s3x).
static void testBinCapEdge() {
    RhythmSignals a, b;
    drive(a, 0, 176 * 12, 176, 176.0f, 176);
    drive(b, 0, 177 * 12, 177, 177.0f, 177);
    CHECK(a.s3SkippedLong() == 0 && a.hasRepPred() && RhythmSignalsTest::nb(a) == 88,
          "176 frames: skipped %u, has %d, bins %d", a.s3SkippedLong(), a.hasRepPred(), RhythmSignalsTest::nb(a));
    CHECK(b.s3SkippedLong() > 0 && !b.hasRepPred(), "177 frames: skipped %u, has %d", b.s3SkippedLong(), b.hasRepPred());
}

// lockSupport is an exponential average with an 8 s time constant (SUPPORT_TAU; the reference's is an 8 s boxcar).
// From 1, after decisions that all disagree with the lock for T frames it is exp(-T / 500) exactly, however the
// decisions are spaced.
static void testLockSupportTimeConstant() {
    RhythmSignals r;
    drive(r, 0, 3000, 30, 30.0f, 30);                 // locked at 30, every decision agreed: support 1
    CHECK(r.hasLockSupport() && r.lockSupport() > 0.999f, "support on steady %f", r.lockSupport());
    const int lag[3] = {45, 45, 45};
    const float str[3] = {0.5f, 0.5f, 0.5f};
    uint32_t last = 2994;                              // drive's last decision
    for (uint32_t f = 3000; f < 3500; f++) {          // 8 s of decisions at 1.5x (another family), no cycle boundary
        const bool kick = f % 30 == 0;
        r.onFrame(f, kick ? 1.0f : 0.0f, 0.0f, kick ? 20.0f : 0.0f);
        if (f % 7 == 0) { r.onDecision(f, 45.0f, lag, str); last = f; }   // uneven spacing vs drive's 6
    }
    const float want = expf(-static_cast<float>(last - 2994) / 500.0f);
    CHECK(fabsf(r.lockSupport() - want) < 1e-3f, "support after %u frames of disagreement %f, want exp(-T/500) %f",
          last - 2994, r.lockSupport(), want);
    CHECK(r.lockPeriod() == 30.0f && r.switches() == 0, "no cycle boundary: the lock holds (%f)", r.lockPeriod());
}

// S1 at every decision cadence (plan 4.5): acfPeriodMs is 50-500 ms (3-31 frames; load shedding doubles it). S1 reads
// at most one decision per 6 frames, so its 48 entries hold the whole T_switch, and the window is full once its run has
// lasted T_switch - 0.15 s. It locks about 4.35 s after the first decision with evidence (the first kick event is at
// frame 30). Until 2026-12-04 it never locked at 3-5 frames (48 entries spanned 235 frames < 272) nor at 15, 18, 19,
// 22, 24 (no entry within 0.15 s of the span's start), silently.
static void testS1LocksAtEveryCadence() {
    const int cadences[15] = {3, 4, 5, 6, 7, 9, 10, 12, 15, 18, 19, 22, 24, 31, 62};
    for (int every : cadences) {
        RhythmSignals r;
        const int lag[3] = {30, 30, 30};
        const float str[3] = {0.5f, 0.5f, 0.5f};
        int lockedAt = -1;
        for (uint32_t f = 0; f < 1250 && lockedAt < 0; f++) {
            frame(r, f, f % 30 == 0);
            if (f % every == 0) {
                r.onDecision(f, 30.0f, lag, str);
                if (r.locked()) lockedAt = static_cast<int>(f);
            }
        }
        const int late = 30 + every + 272 + (every > 10 ? every : 10);
        CHECK(lockedAt >= 300 && lockedAt <= late, "decisions every %d frames: locked at frame %d, want 300..%d", every,
              lockedAt, late);
        for (uint32_t f = 1250; f < 1900; f++) {
            frame(r, f, f % 30 == 0);
            if (f % every == 0) r.onDecision(f, 30.0f, lag, str);
        }
        const uint32_t span = RhythmSignalsTest::oldestWindowAge(r);
        CHECK(span > 281.25f - 6.0f, "decisions every %d frames: the window reaches back %u frames, want T_switch", every,
              span);
    }
}

// An exact 60% share locks (plan 4.5): 45 decisions over 272 frames (full at the last, all 45 in the span), 27 of them
// 30. 5 x 27 >= 3 x 45. The old `top >= 0.6f * n` rounded 0.6f * 45 to 27.000002 and didn't lock. 26 of 45 doesn't.
static bool exactShareLocks(int n30) {
    RhythmSignals r;
    uint32_t f = 1000;
    for (int i = 0; i < 45; i++) {
        if (i > 0) f += i <= 4 ? 8u : 6u;
        RhythmSignalsTest::decide(r, f, i >= 45 - n30 ? 30.0f : 45.0f, false);
    }
    return r.locked();
}

static void testExact60PercentLocks() {
    CHECK(exactShareLocks(27), "27 of 45 (exactly 60%%) must lock");
    CHECK(!exactShareLocks(26), "26 of 45 must not lock");
}

// Families at exactly 4% (plan 4.5): |x - m y| <= 0.04 m y, inclusive and exact in float. The old |r / m - 1| form left
// 48 against 25 (x2 - 4%) out.
static void testFamilyBoundariesExact() {
    CHECK(RhythmSignals::sameFamily(25.0f, 26.0f) && !RhythmSignals::sameFamily(25.0f, 26.001f), "x1 + 4%%");
    CHECK(RhythmSignals::sameFamily(25.0f, 52.0f) && RhythmSignals::sameFamily(25.0f, 48.0f), "x2 +- 4%%");
    CHECK(!RhythmSignals::sameFamily(25.0f, 52.01f) && !RhythmSignals::sameFamily(25.0f, 47.99f), "past x2 +- 4%%");
    CHECK(RhythmSignals::sameFamily(104.0f, 25.0f) && !RhythmSignals::sameFamily(104.01f, 25.0f), "x4 + 4%%");
    CHECK(RhythmSignals::ratioOne(26.0f, 25.0f) && !RhythmSignals::ratioOne(26.001f, 25.0f), "ratio one at 4%%");
}

// A re-open that ends keeps the older entries (plan 4.5): locked at 30 (50 decisions 6 frames apart), then 45 with the
// re-open on for the first n decisions, a cycle boundary before each. With 17 (shorter than the halved window's
// turnover) the switch applies where it does with none, 38 decisions after the change; with 20 it switches during the
// re-open (20). Dropping the older entries at the re-open (the reference before 2026-12-04) switched at 29.
static int switchIndex(int nReopen) {
    RhythmSignals r;
    for (int i = 0; i < 50 + nReopen + 60; i++) {
        const uint32_t f = 6u * static_cast<uint32_t>(i + 1);
        r.onCycle(f, 0.0f, 30.0f);
        RhythmSignalsTest::decide(r, f, i < 50 ? 30.0f : 45.0f, i >= 50 && i < 50 + nReopen);
        if (r.switches() > 0) return i - 50;
    }
    return -1;
}

static void testReopenEndKeepsTheOlderEntries() {
    CHECK(switchIndex(0) == 38, "no re-open: switch at %d, want 38", switchIndex(0));
    CHECK(switchIndex(17) == 38, "a re-open that ends: switch at %d, want 38 (as with none)", switchIndex(17));
    CHECK(switchIndex(20) == 20, "a re-open that lasts: switch at %d, want 20", switchIndex(20));
}

// S1's and S2's evidence (plan 4.5): a kick event at most 125 frames back, inclusive. Seen through agree, which needs it.
static bool agreeAfterGap(uint32_t gap) {
    RhythmSignals r;
    for (uint32_t f = 0; f <= 30 + gap; f++) frame(r, f, f == 30);
    const int lag[3] = {30, 30, 30};
    const float str[3] = {0.5f, 0.5f, 0.5f};
    r.onDecision(30 + gap, 30.0f, lag, str);
    return r.hasAgree();
}

static void testEvidenceInclusiveAt125() {
    CHECK(agreeAfterGap(125) && !agreeAfterGap(126), "evidence at 125 frames %d (want 1), at 126 %d (want 0)",
          agreeAfterGap(125), agreeAfterGap(126));
}

// S3's 30 s silence reset with the tracker's cycles off the lock (plan 4.7): locked at 30 with a kick every 30 frames,
// then 35 s (2190 frames) without kicks or decisions (S1 holds) while the cycles run at 45, then kicks and 30-frame
// cycles again. The first cycle back sees empty counts (repN 0), the next one cycle's worth (1). Before 2026-12-04
// off-lock cycles skipped the silence clock and the new track inherited the old counts. 20 s of silence only freezes.
static void repNAfterSilence(uint32_t silence, float out[3]) {
    RhythmSignals r;
    drive(r, 0, 3000, 30, 30.0f, 30);
    uint32_t f = 3000;
    const uint32_t end = 3000 + silence;
    for (; f < end; f++) {
        frame(r, f, false);
        if ((f - 3000) % 45 == 0) r.onCycle(f, 0.0f, 45.0f);
    }
    for (int n = 0; n < 3; f++) {
        const bool beat = (f - end) % 30 == 0;
        frame(r, f, beat);
        if (beat) { r.onCycle(f, 0.0f, 30.0f); out[n++] = r.repN(); }
    }
}

// S3 follows S1's lock (plan 4.7: "a supervisor lock change: remap within the family; reset across families"). Locked at
// 30 with a kick every 30 frames, the tracker's cycles step to 61.5 frames (x2, 2.5% long: a held decision, as A3's
// breakdown held 60 for 2 x 29.3) and then to 29.25 (x1, 2.5% short), S1's lock at 30 throughout (decisions at 30).
// The kicks follow the cycles (one at each start, and mid-cycle on the 61.5s), so nothing drifts across bins and no
// novelty event intervenes. Both cycles are in the lock's family, so S3 remaps x2 then x1/2 and keeps its counts.
// Until 2026-12-07 S3 compared a new cycle with its own last one (29.25 against 61.5 / 2: 4.9% off) and reset: in-family
// steps of up to 4% each chained past the tolerance with the lock unchanged (A3 under the exact ACF peak lag).
static void s3AcrossLockedSteps(float second, float third, float out[2]) {
    RhythmSignals r;
    drive(r, 0, 3000, 30, 30.0f, 30);                 // locked at 30, S3 on 30-frame cycles
    const int lag[3] = {30, 30, 30};
    const float str[3] = {0.5f, 0.5f, 0.5f};
    double next = 3000.0, mid = -1.0;
    int n = 0;
    for (uint32_t f = 3000; n < 16; f++) {
        bool kick = (double)f >= next;                // a kick at each cycle's start ...
        if (mid >= 0.0 && (double)f >= mid) { kick = true; mid = -1.0; }   // ... and mid-cycle on the long ones
        frame(r, f, kick);
        if (f % 6 == 0) r.onDecision(f, 30.0f, lag, str);
        if ((double)f >= next) {
            const float per = n < 8 ? second : third;
            r.onCycle(f, (float)((double)f - next), per);   // `back`: the fractional cycle's start on its own time
            if (per > 45.0f) mid = next + per / 2.0;
            next += per;
            n++;
            if (n == 8) out[0] = r.repN();             // scored the 7th cycle at `second`
        }
    }
    out[1] = r.repN();
    CHECK(r.lockPeriod() == 30.0f && r.switches() == 0, "the lock stays at 30: %f, %u switches", r.lockPeriod(),
          r.switches());
}

static void testS3RemapFollowsTheLock() {
    float a[2];
    s3AcrossLockedSteps(61.5f, 29.25f, a);
    CHECK(a[0] > 20.0f && a[1] > 20.0f,
          "x2 (61.5) then x1 (29.25) on a lock at 30: repN %f, %f (want the counts kept; a reset leaves under 10)",
          a[0], a[1]);
}

// S3's "same lock" is S1's lock, not its value (plan 4.7: S3 resets only when the lock changes). S1's lock follows its
// in-family decisions step by step (each within the family tolerance of the last), so between two cycle reports it can
// move by more than the tolerance with no switch. Locked at 30, the decisions and cycles move to 29.4 (8 cycles; S3
// remaps "same" and, until 2026-12-08, re-recorded 29.4 as its lock), then two decisions inside the last 29.4 cycle
// (30.0, 30.6) carry the lock to 30.6, 4.1% off 29.4, with no switch, and the cycles follow at 30.6. Until 2026-12-08
// S3 read that as a lock change, compared 30.6 with its own 29.4 (4.1% off: "another family") and reset; found on
// reggaeton-fuego-lento's breakdown (S1's lock 20.37 -> 19.58 -> 20.38 frames, counts 101 -> 1 four seconds before the
// drums came back; the cycle_choice study's return split, run 48072710307, traced in 48081827691 and 48087233616).
static void s3ThroughLockDrift(float out[2], uint16_t& sw, float& lock) {
    RhythmSignals r;
    drive(r, 0, 3000, 30, 30.0f, 30);                 // locked at 30, S3 on 30-frame cycles
    const int lag[3] = {30, 30, 30};
    const float str[3] = {0.5f, 0.5f, 0.5f};
    double next = 3000.0;
    int n = 0;
    float dec = 29.4f;
    for (uint32_t f = 3000; n < 16; f++) {
        const bool kick = (double)f >= next;          // a kick at each cycle's start
        frame(r, f, kick);
        const float per = n < 8 ? 29.4f : 30.6f;
        if (n == 8 && (double)f >= next - 12.0) dec = (double)f >= next - 6.0 ? 30.6f : 30.0f;  // inside the 8th cycle
        if (f % 6 == 0) r.onDecision(f, dec, lag, str);
        if (kick) {
            r.onCycle(f, (float)((double)f - next), per);
            next += per;
            n++;
            if (n == 9) out[0] = r.repN();             // the last 29.4 cycle scored
        }
    }
    out[1] = r.repN();
    sw = r.switches();
    lock = r.lockPeriod();
}

static void testS3KeepsItsCountsThroughLockDrift() {
    float a[2];
    uint16_t sw = 0;
    float lock = 0.0f;
    s3ThroughLockDrift(a, sw, lock);
    CHECK(sw == 0 && lock == 30.6f, "the lock drifts to 30.6 with no switch: %u switches, lock %f", sw, lock);
    CHECK(a[0] > 50.0f && a[1] > 50.0f,
          "S1's lock 30 -> 29.4 -> 30.6 with no switch: repN %f, %f (want the counts kept; a reset leaves under 10)",
          a[0], a[1]);
}

static void testS3ResetsAfterSilenceOffTheLock() {
    float a[3], b[3];
    repNAfterSilence(2190, a);
    CHECK(a[1] == 0.0f && a[2] == 1.0f, "35 s of silence off the lock: repN back %f, %f (want 0, 1)", a[1], a[2]);
    repNAfterSilence(1250, b);
    CHECK(b[1] > 50.0f && b[2] > 50.0f, "20 s of silence freezes: repN back %f, %f (want the counts kept)", b[1], b[2]);
}

// The snare score's normaliser restarts with S3's new-track reset (the review of 2026-12-07): after 35 s of silence the
// snare score has a restart pending; after 20 s (a freeze) it hasn't; RhythmSignals::reset() leaves none.
static bool snareRestartAfterSilence(uint32_t silence) {
    RhythmSignals r;
    drive(r, 0, 3000, 30, 30.0f, 30);
    if (r.snare().restartPending()) return true;    // never before the silence
    for (uint32_t f = 3000; f < 3000 + silence; f++) {
        frame(r, f, false);
        if ((f - 3000) % 45 == 0) r.onCycle(f, 0.0f, 45.0f);
    }
    return r.snare().restartPending();
}

static void testSnareNormaliserRestartsWithS3sNewTrack() {
    CHECK(snareRestartAfterSilence(2190), "35 s of silence: the snare normaliser restart is pending");
    CHECK(!snareRestartAfterSilence(1250), "20 s of silence (a freeze): no snare restart");
    RhythmSignals r;
    CHECK(!r.snare().restartPending(), "a fresh RhythmSignals has none");
}

// S2 needs music (2026-12-04): agree and agreeLock are undefined at a decision without kick events in the last 2 s
// (S1's evidence), even with source votes and a decided period; defined again once kicks return.
static void testAgreeNeedsKickEvents() {
    RhythmSignals r;
    drive(r, 0, 3000, 30, 30.0f, 30);                 // locked, kicks every 30 frames
    CHECK(r.hasAgree() && r.agree() == 1.0f && r.hasAgreeLock(), "agree with kicks: has %d %f", r.hasAgree(), r.agree());
    const int lag[3] = {30, 30, 30};
    const float str[3] = {0.5f, 0.5f, 0.5f};
    uint32_t f = 3000;
    for (; f < 3000 + 125; f++) r.onFrame(f, 0.0f, 0.0f, 0.0f);   // the last kick was at 2970: 155 frames by the end
    r.onDecision(f, 30.0f, lag, str);
    CHECK(!r.hasAgree() && !r.hasAgreeLock(), "agree without kick events in 2 s: has %d / %d", r.hasAgree(), r.hasAgreeLock());
    drive(r, f + 1, 300, 30, 30.0f, 30);              // kicks again
    CHECK(r.hasAgree(), "agree once kicks return");
}

// S1's re-open (plan 4.5) reads the last two ENDED cycles, both scored by the lock-following S3. Locked at 30 with
// kicks on beat 1, the kicks then move off it (10 / 20 frames into alternate cycles: repPred collapses below 0)
// and at frame T the decisions move to 45 (another family). With the tracker's cycles still at 30 the collapse
// re-opens the lock: the window halves and the switch comes about 120 frames after T. With the cycles at 45 (outside
// the lock's family) S3 scores nothing, so the re-open can't fire and the switch waits for the full window (about
// 270 frames). The chip before 2026-12-04 kept the last two scored values across the unscored cycles and switched at
// 135 (plan 4.5: the reference, phase2_study.SectionMemory, does as the chip does now).
static uint32_t reopenSwitchFrame(bool offLock) {
    RhythmSignals r;
    const uint32_t T = 3090;
    const float str[3] = {0.5f, 0.5f, 0.5f};
    for (uint32_t f = 0; f < 4500; f++) {
        const uint32_t c = f / 30;
        const bool kick = f < 3000 ? f % 30 == 0 : f % 30 == (c % 2 ? 10u : 20u);
        r.onFrame(f, kick ? 1.0f : 0.0f, 0.0f, kick ? 20.0f : 0.0f);
        const float g = f <= T ? 30.0f : 45.0f;
        const int lag[3] = {static_cast<int>(g), static_cast<int>(g), static_cast<int>(g)};
        if (f % 6 == 0) r.onDecision(f, g, lag, str);
        if (f <= T || !offLock) {
            if (f % 30 == 0) r.onCycle(f, 0.0f, 30.0f);
        } else if ((f - T) % 45 == 0) {
            r.onCycle(f, 0.0f, 45.0f);
        }
        if (r.switches() > 0) return f - T;
    }
    return 0;
}

static void testReopenNeedsScoredEndedCycles() {
    const uint32_t onLock = reopenSwitchFrame(false), offLock = reopenSwitchFrame(true);
    CHECK(onLock > 0 && onLock <= 160, "re-opened (cycles on the lock): switch %u frames after the change, want <= 160",
          onLock);
    CHECK(offLock >= 230, "cycles off the lock can't re-open: switch %u frames after the change, want the full window "
          "(>= 230)", offLock);
}

// --- the pattern-sequence table (plan 4.18 (b)) ---------------------------------------------------------------------
// Bars of 128 frames: S3's 64 bins of 2 frames, a 16th every 8 frames. No decisions, so no lock: every cycle is scored.

static constexpr int BAR = 128;

// One cycle of `period` frames from frame f: its cycle call (which scores the cycle that just ended), then its frames,
// with kicks at the given frame offsets.
static void runCycle(RhythmSignals& r, uint32_t& f, int period, const int* kicks, int nk) {
    r.onCycle(f, 0.0f, static_cast<float>(period));
    for (int t = 0; t < period; t++, f++) {
        bool k = false;
        for (int i = 0; i < nk; i++) k = k || kicks[i] == t;
        frame(r, f, k);
    }
}

static uint32_t warm(RhythmSignals& r) {   // 16 quiet frames: the pickers' averages have history before the first kick
    for (uint32_t f = 0; f < 16; f++) frame(r, f, false);
    return 16;
}

static const int A11A[3] = {0, 64, 80};    // synth.TWO_BAR's kicks: steps 0, 8, 10
static const int A11B[3] = {0, 24, 64};    // ... bar 2 moves step 10 to 3

static void testTableAbab() {
    RhythmSignals r;
    uint32_t f = warm(r);
    int chosenAt = -1;
    bool flipped = false;
    for (int i = 0; i < 100; i++) {
        runCycle(r, f, BAR, i % 2 ? A11B : A11A, 3);
        // the cycle call at the start of cycle i scored cycle i - 1
        if (i >= 1 && r.psChoice() == 2 && chosenAt < 0) chosenAt = i - 1;
        if (chosenAt >= 0 && r.psChoice() != 2) flipped = true;
    }
    r.onCycle(f, 0.0f, static_cast<float>(BAR));   // scores cycle 99 (B): 100 learned, 50 A, 50 B
    const PatternSequence& ps = RhythmSignalsTest::ps(r);
    CHECK(ps.stored() == 2 && ps.last() == 1, "ABAB: stored %d last %d (want 2, 1)", ps.stored(), ps.last());
    float w[PatternSequence::K] = {0.0f, 0.0f, 0.0f, 0.0f};
    CHECK(ps.weights(1, w), "ABAB: a prediction");
    // 48 B->A transitions (the chain starts at cycle 2, A founded from cycles 0 and 2, B at 3: plan 4.18's founding of
    // 2026-12-07), 0.5 per cell over 2 patterns
    const float wantA = (48 + 0.5f) / (48 + 1.0f);
    CHECK(std::fabs(w[0] - wantA) < 1e-6f, "ABAB: after B, A %f (want %f)", w[0], wantA);
    // the table predicts exactly A's kicks: steps 0, 8, 10 are the mixture's maxima above 0.4; step 3 is not
    for (int i = 0; i < 64; i++) {
        const bool want = i == 0 || i == 32 || i == 40;
        const float pm = ps.mix(w, i), l = ps.mix(w, (i + 63) % 64), rr = ps.mix(w, (i + 1) % 64);
        const bool got = pm >= l && pm > rr && pm >= 0.4f;
        CHECK(got == want, "ABAB: table bin %d predicted %d (want %d), p %f", i, got, want, pm);
    }
    // S3's 1x counts hold the moved kicks at ~0.5: read at 0.4 they predict 4 kicks in every bar
    int n1 = 0;
    for (int i = 0; i < 64; i++) {
        const float pm = RhythmSignalsTest::p(r, i), l = RhythmSignalsTest::p(r, (i + 63) % 64),
                    rr = RhythmSignalsTest::p(r, (i + 1) % 64);
        n1 += pm >= l && pm > rr && pm >= 0.4f;
    }
    CHECK(n1 == 4, "ABAB: 1x predicts %d kicks (want 4)", n1);
    // plan 4.18's choice (repPred summed over the section, ties to 1x): the table passes S3 at cycle 68, derived in
    // closed form by tests/tracker/test_pattern_sequence.py (abab_closed_form), and stays chosen
    CHECK(chosenAt == 68 && !flipped, "ABAB: table chosen from cycle %d, flipped %d (want 68, 0)", chosenAt, flipped);
}

static void testTableAbac() {
    static const int C[3] = {0, 48, 112};
    static const int B2[3] = {0, 32, 96};
    RhythmSignals r;
    uint32_t f = warm(r);
    const int* seq[4] = {A11A, B2, A11A, C};
    for (int i = 0; i < 81; i++) runCycle(r, f, BAR, seq[i % 4], 3);
    // 81 learned, ending on A: 19 A->B, 19 A->C and two A->A (C's first cycle is held as an outlier and joins A)
    r.onCycle(f, 0.0f, static_cast<float>(BAR));
    const PatternSequence& ps = RhythmSignalsTest::ps(r);
    float w[PatternSequence::K] = {0.0f, 0.0f, 0.0f, 0.0f};
    CHECK(ps.stored() == 3 && ps.weights(1, w), "ABAC: stored %d", ps.stored());
    const float want = (19 + 0.5f) / (40 + 1.5f);
    CHECK(std::fabs(w[1] - want) < 1e-6f && std::fabs(w[2] - want) < 1e-6f, "ABAC: after A, B %f C %f (want %f)", w[1],
          w[2], want);
}

static void testTableSteadyTiesTo1x() {
    // off the bar's edges (steps 2, 6, 10, 14): the one stored pattern is S3's counts, so the table's repPred is S3's
    // (the table's tolerance stays inside the cycle since 2026-12-07; with no kick on an edge bin it is S3's circular one)
    static const int OFF[4] = {16, 48, 80, 112};
    RhythmSignals r;
    uint32_t f = warm(r);
    int bad = 0, scored = 0;
    for (int i = 0; i < 100; i++) {
        runCycle(r, f, BAR, OFF, 4);
        if (r.hasRepPred() && r.hasPsPred()) {
            scored++;
            // the same prediction computed in two loops: equal up to float rounding (-Ofast may order them apart)
            if (std::fabs(r.psPred() - r.repPred()) > 1e-5f) bad++;
        }
        if (r.psChoice() != 1) bad++;
    }
    CHECK(scored > 90 && bad == 0 && r.psStored() == 1,
          "steady: %d of %d cycles differ (table repPred == S3's, choice 1x), stored %d", bad, scored, r.psStored());
}

static void testTableFills() {
    static const int BRK[3] = {0, 48, 80};   // A5's breakbeat kicks: steps 0, 6, 10
    static const int FILL[1] = {0};
    RhythmSignals r;
    uint32_t f = warm(r);
    int bad = 0;
    for (int i = 0; i < 200; i++) {
        if (i % 8 == 7) runCycle(r, f, BAR, FILL, 1);
        else runCycle(r, f, BAR, BRK, 3);
        if (r.psChoice() != 1) bad++;
    }
    CHECK(bad == 0 && r.psStored() == 2, "fills: table chosen on %d cycles, stored %d (want 0, 2)", bad, r.psStored());
}

static void testTableCeiling() {
    static const int FOUR[4] = {0, 32, 64, 96};
    static const int THREE[3] = {0, 32, 64};   // the 4th kick (bin 48) hit 3 cycles in 4
    RhythmSignals r;
    uint32_t f = warm(r);
    int over = 0;
    for (int i = 0; i < 10000; i++) {
        runCycle(r, f, BAR, i % 4 == 3 ? THREE : FOUR, i % 4 == 3 ? 3 : 4);
        if (RhythmSignalsTest::psN(r, 0) > PatternSequence::CEIL_Q8) over++;
        uint32_t row = 0;
        for (int j = 0; j < PatternSequence::K; j++) row += RhythmSignalsTest::psTable(r, 0, j);
        if (row > PatternSequence::CEIL_Q8) over++;
    }
    const float n = RhythmSignalsTest::psN(r, 0);
    const float ratio = RhythmSignalsTest::psAlpha(r, 0, 48) / n;
    CHECK(over == 0 && r.psStored() == 1, "ceiling: %d over, stored %d", over, r.psStored());
    CHECK(RhythmSignalsTest::psAlpha(r, 0, 0) == RhythmSignalsTest::psN(r, 0) && RhythmSignalsTest::psAlpha(r, 0, 1) == 0,
          "ceiling: pure bins keep ratio 1 and 0");
    // within one cycle's evidence of 0.75 (2 / (ceiling / 2)), plus the Q8 truncation of ~100 halvings
    CHECK(std::fabs(ratio - 0.75f) <= 2.0f / 100.0f + 0.01f, "ceiling: the mixed bin's ratio %f (want 0.75)", ratio);
}

static void testTableRemapAndReset() {
    // A kick every other beat on a 32-frame beat cycle (16 bins): the table holds two patterns, kick and empty
    static const int K0[1] = {0};
    RhythmSignals r;
    uint32_t f = warm(r);
    for (int i = 0; i < 24; i++) runCycle(r, f, 32, K0, i % 2 ? 0 : 1);
    r.onCycle(f, 0.0f, 128.0f);   // scores beat cycle 23; a 128-frame (bar) cycle starts
    const PatternSequence& ps = RhythmSignalsTest::ps(r);
    const int stored = ps.stored();
    uint16_t a[PatternSequence::K][16] = {{0}}, n[PatternSequence::K] = {0};
    for (int j = 0; j < stored; j++) {
        n[j] = RhythmSignalsTest::psN(r, j);
        for (int i = 0; i < 16; i++) a[j][i] = RhythmSignalsTest::psAlpha(r, j, i);
    }
    for (int t = 0; t < BAR; t++, f++) frame(r, f, t == 0 || t == 64);
    r.onCycle(f, 0.0f, 128.0f);   // the bar ends: S3 remaps x4 (and the table with it), then scores and learns it
    int bad = 0;
    const int joined = ps.last();
    for (int j = 0; j < stored; j++) {   // every pattern the bar didn't join is the old one tiled, divided by 4
        if (j == joined) continue;
        if (RhythmSignalsTest::psN(r, j) != n[j] / 4) bad++;
        for (int i = 0; i < 64; i++) if (RhythmSignalsTest::psAlpha(r, j, i) != a[j][i % 16] / 4) bad++;
    }
    uint32_t tab = 0;
    for (int i = 0; i < PatternSequence::K; i++)
        for (int j = 0; j < PatternSequence::K; j++) tab += RhythmSignalsTest::psTable(r, i, j);
    CHECK(stored == 2 && bad == 0 && tab == 0 && r.psChoice() == 1 && !r.hasPsPred(),
          "remap x4: stored %d (want 2), %d counts not tiled / 4, table %u (want 0: it restarts), choice %d, scored %d",
          stored, bad, tab, r.psChoice(), r.hasPsPred());
    // across the family (x3/4: 96 frames, 48 bins; x3/2 would be 96 bins, past S3's cap, which deactivates S3
    // instead): everything resets, and the cycle that ends is the first learned
    for (int t = 0; t < BAR; t++, f++) frame(r, f, t == 0);
    r.onCycle(f, 0.0f, 96.0f);
    for (int t = 0; t < 96; t++, f++) frame(r, f, t == 0);
    r.onCycle(f, 0.0f, 96.0f);
    CHECK(ps.stored() == 0 && ps.last() == -1 && ps.outliers() == 1,
          "x3/4: stored %d last %d held %d (want 0, -1, 1: reset, then one cycle held)", ps.stored(), ps.last(),
          ps.outliers());
    for (int t = 0; t < 96; t++, f++) frame(r, f, t == 0);
    r.onCycle(f, 0.0f, 96.0f);
    CHECK(ps.stored() == 1 && ps.last() == 0 && RhythmSignalsTest::psN(r, 0) == 512,
          "x3/4: stored %d last %d (want 1, 0: the second cycle founds the pattern from both)", ps.stored(), ps.last());
}

// S3's clock with 128-frame (2.048 s) cycles: every empty cycle is frozen (quiet >= 2 s on the first), and the one that
// takes the frozen time to 30 s resets. 20 s of empty cycles changes nothing in the table; 35 s empties it.
static void testTableSilence() {
    static const int SECS[2] = {20, 35};
    for (int secs : SECS) {
        RhythmSignals r;
        uint32_t f = warm(r);
        for (int i = 0; i < 10; i++) runCycle(r, f, BAR, i % 2 ? A11B : A11A, 3);
        r.onCycle(f, 0.0f, static_cast<float>(BAR));
        const int stored = r.psStored(), last = RhythmSignalsTest::ps(r).last();
        const uint16_t a40 = RhythmSignalsTest::psAlpha(r, 0, 40), n0 = RhythmSignalsTest::psN(r, 0);
        const uint32_t end = f + static_cast<uint32_t>(secs * 62.5f);
        bool changed = false;
        while (f < end) {
            for (int t = 0; t < BAR; t++, f++) frame(r, f, false);
            r.onCycle(f, 0.0f, static_cast<float>(BAR));
            if (r.psStored() && (RhythmSignalsTest::psAlpha(r, 0, 40) != a40 || RhythmSignalsTest::psN(r, 0) != n0 ||
                                 RhythmSignalsTest::ps(r).last() != last)) changed = true;
        }
        if (secs == 20) CHECK(!changed && r.psStored() == stored, "20 s of silence: the table changed");
        else CHECK(r.psStored() == 0 && RhythmSignalsTest::ps(r).last() == -1, "35 s of silence: stored %d (want 0)",
                   r.psStored());
    }
}

static void testTableChainBreaksOffTheLock() {
    RhythmSignals r;
    drive(r, 0, 3000, 30, 30.0f, 30);
    CHECK(r.psStored() >= 1 && RhythmSignalsTest::ps(r).last() >= 0, "on the lock: a chain");
    drive(r, 3000, 300, 30, 30.0f, 45);   // cycles of 45 while S1 holds 30: skipped
    CHECK(RhythmSignalsTest::ps(r).last() == -1, "off the lock: the chain is broken (last %d)",
          RhythmSignalsTest::ps(r).last());
}

// --- the cycle choice (plan 4.24) -----------------------------------------------------------------------------------

// Kicks on bin 0 of the listed beat cycles (period 31.25 frames, 16 bins), S3's 1x counts kept as S3 keeps them for
// such a pattern; returns the choice after each cycle.
static void ccRun(CycleChoice& cc, const bool* kick, int n, int* chosen) {
    uint16_t a1[16] = {0}, b1[16] = {0};
    cc.form(16);
    for (int t = 0; t < n; t++) {
        bool hits[16] = {false};
        hits[0] = kick[t];
        cc.cycle(hits, 16, a1, b1, 31.25f, false, 16);
        for (int i = 0; i < 16; i++) {
            if (hits[i]) a1[i] += 256; else b1[i] += 256;
        }
        chosen[t] = cc.chosen();
    }
}

static void testCycleChoicePoolAndMatching() {
    CycleChoice cc;
    const int nbs[4] = {16, 24, 32, 56};
    const int want[4][3] = {{64, 32, 48}, {96, 48, 72}, {128, 64, 0}, {0, 112, 0}};
    for (int k = 0; k < 4; k++) {
        cc.form(nbs[k]);
        for (int c = 0; c < CycleChoice::NC; c++)
            CHECK((cc.on(c) ? cc.bins(c) : 0) == want[k][c], "pool nb %d cand %d: %d", nbs[k], c, cc.bins(c));
    }
    bool h[8] = {false}, p[8] = {false};
    h[2] = h[3] = true;
    p[1] = p[3] = true;
    CHECK(CycleChoice::matches(h, p, 8) == 2, "2-1 and 3-3");
    bool h2[8] = {false}, p2[8] = {false};
    h2[0] = true;
    p2[7] = true;
    CHECK(CycleChoice::matches(h2, p2, 8) == 0, "not circular");
    bool h3[8] = {false}, p3[8] = {false};
    h3[2] = h3[4] = true;
    p3[3] = p3[5] = true;
    CHECK(CycleChoice::matches(h3, p3, 8) == 2, "2-3 and 4-5");
}

static void testCycleChoiceKnownAnswers() {
    static CycleChoice cc;
    bool kick[80];
    int chosen[80];
    for (int t = 0; t < 80; t++) kick[t] = true;                 // a kick on every beat: 1x every cycle
    ccRun(cc, kick, 80, chosen);
    bool all1x = true;
    for (int t = 0; t < 80; t++) all1x = all1x && chosen[t] == 0;
    CHECK(all1x, "beat-periodic: 1x on every cycle");
    for (int t = 0; t < 80; t++) kick[t] = t % 4 == 0;           // a kick on beat 1 of 4: x4 at cycle 12
    ccRun(cc, kick, 80, chosen);
    CHECK(chosen[11] == 0 && chosen[12] == 1 && chosen[79] == 1, "bar-only: x4 at cycle 12 (%d %d %d)", chosen[11],
          chosen[12], chosen[79]);
    float f = 0.0f;
    CHECK(cc.f(1, f) && f > 0.95f, "x4's F %f", f);
    for (int t = 0; t < 80; t++) kick[t] = t % 3 == 0;           // x3 meter: x3 at cycle 11
    ccRun(cc, kick, 60, chosen);
    CHECK(chosen[10] == 0 && chosen[11] == 3 && chosen[59] == 3, "x3: at cycle 11 (%d %d %d)", chosen[10], chosen[11],
          chosen[59]);
}

static void testCycleChoiceDormantAndNovelty() {
    static CycleChoice cc;
    bool kick[40];
    int chosen[40];
    for (int t = 0; t < 40; t++) kick[t] = t % 2 == 0;           // every other beat: x2 (ties with x4, shorter)
    ccRun(cc, kick, 30, chosen);
    CHECK(chosen[29] == 2, "every other beat: x2 chosen (%d)", chosen[29]);
    uint16_t a1[32] = {0}, b1[32] = {0};
    bool hits[32] = {false};
    hits[0] = true;
    cc.cycle(hits, 32, a1, b1, 62.5f, false, 32);                // S3's cycle doubles: x2 (32 bins) is dormant
    CHECK(cc.chosen() == 0 && cc.sumD(2) == 0.0f, "a dormant incumbent hands back to 1x (%d)", cc.chosen());
    CHECK(cc.bins(0) == 64 && cc.bins(1) == 32 && cc.bins(2) == 48, "lengths fixed");
    const uint16_t a0 = cc.alphaAt(0, 0), b0 = cc.betaAt(0, 0);
    cc.novelty();
    CHECK(cc.alphaAt(0, 0) == a0 / 4 && cc.betaAt(0, 0) == b0 / 4 && cc.sumD(0) == 0.0f && cc.chosen() == 0,
          "novelty: x0.25, new section");
}

// Plan 10 item 7: a slot hit on half the cycles or fewer, jittered across a bin edge (the chip's whole-frame events
// against fractional cycle starts), is learned in one bin. Until the fix the snap needed p > 1/2 in the neighbour, so
// such a slot split into two bins near 1/4 that nothing read; now a hit joins the neighbour that expects it more.
static void testS3SparseSlotJitterJoinsOneBin() {
    RhythmSignals r;
    uint32_t f = warm(r);
    // 32-frame cycles of 16 bins (2 frames): a hit at frame 16 is bin 8, at 17 bin 9 (8.5 rounds away from zero)
    const int at16[1] = {16}, at17[1] = {17};
    for (int i = 0; i < 81; i++) {
        if (i % 2) runCycle(r, f, 32, nullptr, 0);
        else runCycle(r, f, 32, (i / 2) % 2 ? at17 : at16, 1);
    }
    r.onCycle(f, 0.0f, 32.0f);
    // the first hit (bin 8) stays (its neighbours expect no more); every hit at 9 then has bin 8 beside it expecting
    // more and joins it: bin 8 learns 41 hits in 81 cycles, bin 9 none
    const float p8 = RhythmSignalsTest::p(r, 8), p9 = RhythmSignalsTest::p(r, 9);
    CHECK(RhythmSignalsTest::alpha(r, 8) == 41 * 256 && RhythmSignalsTest::alpha(r, 9) == 0,
          "sparse jitter: alpha 8 %u, 9 %u (want 41 x 256, 0)", RhythmSignalsTest::alpha(r, 8), RhythmSignalsTest::alpha(r, 9));
    CHECK(p8 >= 0.5f && p9 < 0.1f, "sparse jitter: p8 %f p9 %f", p8, p9);
}

static void testCycleChoiceSparseSlotJitterJoinsOneBin() {
    // x2's bar (32 bins) sees a hit at bar bins 8 / 9 alternately every other bar (every 4th beat cycle): rate 1/2
    static CycleChoice cc;
    uint16_t a1[16] = {0}, b1[16] = {0};
    cc.form(16);
    for (int t = 0; t < 80; t++) {
        bool hits[16] = {false};
        if (t % 4 == 0) hits[(t / 4) % 2 ? 9 : 8] = true;
        cc.cycle(hits, 16, a1, b1, 31.25f, false, 16);
        for (int i = 0; i < 16; i++) {
            if (hits[i]) a1[i] += 256; else b1[i] += 256;
        }
    }
    CHECK(cc.on(1) && cc.bins(1) == 32, "x2 formed");
    CHECK(cc.alphaAt(1, 8) == 20 * 256 && cc.alphaAt(1, 9) == 0, "x2 sparse jitter: alpha 8 %u, 9 %u (want 20 x 256, 0)",
          cc.alphaAt(1, 8), cc.alphaAt(1, 9));
}

static void testCycleChoiceExactMarginNeverSwitches() {
    // F of a candidate exactly 0.05 above the 1x's for 30 cycles: no switch (ties of the margin stay)
    static CycleChoice cc;
    cc.form(16);
    for (int t = 0; t < 30; t++) {
        RhythmSignalsTest::ccSet(cc, 0.25f, 1.0f, 0.275f, 1.0f);
        RhythmSignalsTest::ccChoose(cc, 16, 0.5f);
        CHECK(cc.chosen() == 0, "exact margin switched at %d", t);
    }
    for (int t = 0; t < 9; t++) {
        RhythmSignalsTest::ccSet(cc, 0.25f, 1.0f, 0.28f, 1.0f);
        RhythmSignalsTest::ccChoose(cc, 16, 0.5f);
        CHECK(cc.chosen() == (t < 8 ? 0 : 1), "a 0.06 lead switches after 4.5 s: cycle %d chose %d", t, cc.chosen());
    }
}

// --- the kick evidence (plan 4.25) ---------------------------------------------------------------------------------
// Known answers at -O1 and -Ofast alike: the levels are integer (a table log2), so fast maths can't move them.

static void keFrame(KickEvidence& ke, uint32_t f, float upper, bool ev) {
    float b[KickEvidence::NB];
    for (int i = 0; i < KickEvidence::NB; i++) b[i] = i < KickEvidence::U0 ? 1.0f : upper;
    ke.push(f, b, ev);
}

static void testKickEvidenceLevels() {
    // powers of two are exact: 2^k -> round(k * 1541.27)
    CHECK(KickEvidence::q8db(1.0f) == 0, "q8db(1) %d", KickEvidence::q8db(1.0f));
    CHECK(KickEvidence::q8db(2.0f) == 1541, "q8db(2) %d", KickEvidence::q8db(2.0f));
    CHECK(KickEvidence::q8db(0.5f) == -1541, "q8db(0.5) %d", KickEvidence::q8db(0.5f));
    CHECK(KickEvidence::q8db(1.0f / 32.0f) == -7706, "q8db(2^-5) %d", KickEvidence::q8db(1.0f / 32.0f));
    CHECK(KickEvidence::q8db(0.0f) == -127 * 256 && KickEvidence::q8db(-1.0f) == -127 * 256, "zero and negative");
    CHECK(KickEvidence::q8db(3.0e38f) == 127 * 256, "clamped high");
    // within 1 Q8 step of 256 * 20 log10(m) over 12 decades
    int worst = 0;
    for (int i = 0; i <= 1200; i++) {
        const float m = powf(10.0f, -6.0f + i * 0.01f);
        const double want = 256.0 * 20.0 * log10(static_cast<double>(m));
        const int err = static_cast<int>(fabs(KickEvidence::q8db(m) - want) * 100.0);
        if (err > worst) worst = err;
    }
    CHECK(worst <= 80, "q8db within 0.8 of a step (worst %d/100)", worst);
}

static void testKickEvidenceKnownAnswers() {
    // an impulse to 2^-2 over a 2^-5 background at t = 20 in every upper band: P = q8(2^-2) - q8(2^-5), decided at 24
    {
        KickEvidence ke;
        int at = -1;
        for (uint32_t f = 0; f < 40; f++) {
            const bool ev = f == 20;
            float b[KickEvidence::NB];
            for (int i = 0; i < KickEvidence::NB; i++) b[i] = i < KickEvidence::U0 ? 1.0f : (f == 20 ? 0.25f : 1.0f / 32.0f);
            if (ke.push(f, b, ev)) at = static_cast<int>(f);
        }
        const int want = KickEvidence::q8db(0.25f) - KickEvidence::q8db(1.0f / 32.0f);
        CHECK(at == 24 && ke.lastFrame() == 20 && ke.lastP() == want && ke.lastN() == 8 && ke.lastKick(),
              "impulse: at %d frame %u P %d (want %d) n %u", at, ke.lastFrame(), ke.lastP(), want, ke.lastN());
        CHECK(ke.hasConf() && ke.conf() == 1.0f, "kcf after one kick %f", ke.conf());
    }
    // a note lasting 5 frames (20..24) after silence: the time median is the note, P = 0
    {
        KickEvidence ke;
        for (uint32_t f = 0; f < 40; f++) keFrame(ke, f, (f >= 20 && f < 25) ? 0.25f : 1.0f / 32.0f, f == 20);
        CHECK(ke.decided() == 1 && ke.lastP() == 0 && !ke.lastKick(), "sustained: decided %u P %d", ke.decided(), ke.lastP());
    }
    // the first K frames: abstained
    {
        KickEvidence ke;
        for (uint32_t f = 0; f < 20; f++) keFrame(ke, f, 0.1f, f == 3);
        CHECK(ke.abstained() == 1 && ke.decided() == 0, "start: abstained %u decided %u", ke.abstained(), ke.decided());
    }
    // RhythmSignals carries it and switches it off (L4)
    {
        RhythmSignals r;
        r.setKickEvidence(false);
        float b[KickEvidence::NB];
        for (int i = 0; i < KickEvidence::NB; i++) b[i] = 0.1f;
        for (uint32_t f = 0; f < 400; f++) r.onFrame(f, (f % 30 == 0) ? 1.0f : 0.0f, 0.0f, (f % 30 == 0) ? 20.0f : 0.0f, b);
        CHECK(r.kickEvidence().decided() == 0 && r.kickEvents() > 5, "off: decided %u, events %u",
              r.kickEvidence().decided(), r.kickEvents());
        RhythmSignals r2;
        for (uint32_t f = 0; f < 400; f++) r2.onFrame(f, (f % 30 == 0) ? 1.0f : 0.0f, 0.0f, (f % 30 == 0) ? 20.0f : 0.0f, b);
        CHECK(r2.kickEvidence().decided() + r2.kickEvidence().abstained() + 1 >= r2.kickEvents() &&
                  r2.kickEvidence().decided() > 5,
              "on: decided %u abstained %u events %u", r2.kickEvidence().decided(), r2.kickEvidence().abstained(),
              r2.kickEvents());
    }
}

int main() {
    testUptime();
    testQuietGapCantAlias();
    testRemapAtCeilingKeepsP();
    testS3RemapFollowsTheLock();
    testS3KeepsItsCountsThroughLockDrift();
    testOffLockReportsNan();
    testNoLockBeforeTheFirstLock();
    testCycleStartedBeforeTheLockHasNone();
    testLongCycleCounted();
    testTrustFallsAtOnceRisesSlowly();
    testHighBandFiresAtRealScale();
    testAgreeNeedsKickEvents();
    testS3SeesEveryKickOfALongCycle();
    testKickVoteReadsTheNewest96();
    testIoiBoundaries();
    testEventsDroppedAt32768();
    testBinCapEdge();
    testLockSupportTimeConstant();
    testS1LocksAtEveryCadence();
    testExact60PercentLocks();
    testFamilyBoundariesExact();
    testReopenEndKeepsTheOlderEntries();
    testEvidenceInclusiveAt125();
    testS3ResetsAfterSilenceOffTheLock();
    testSnareNormaliserRestartsWithS3sNewTrack();
    testReopenNeedsScoredEndedCycles();
    testTableAbab();
    testTableAbac();
    testTableSteadyTiesTo1x();
    testTableFills();
    testTableCeiling();
    testTableRemapAndReset();
    testTableSilence();
    testTableChainBreaksOffTheLock();
    testCycleChoicePoolAndMatching();
    testCycleChoiceKnownAnswers();
    testCycleChoiceDormantAndNovelty();
    testCycleChoiceExactMarginNeverSwitches();
    testS3SparseSlotJitterJoinsOneBin();
    testCycleChoiceSparseSlotJitterJoinsOneBin();
    testKickEvidenceLevels();
    testKickEvidenceKnownAnswers();
    testCutShortCycleLearnsHeardBins();
    testOverlapKickLearnedOnce();
    testCycleChoiceNeverHitNotPredicted();
    std::printf("sizeof(RhythmSignals) %zu B, of which PatternSequence %zu B, CycleChoice %zu B, KickEvidence %zu B\n",
                sizeof(RhythmSignals), sizeof(PatternSequence), sizeof(CycleChoice), sizeof(KickEvidence));
    if (failures) {
        std::printf("%d RhythmSignals check(s) failed\n", failures);
        return 1;
    }
    std::printf("all RhythmSignals checks passed\n");
    return 0;
}
