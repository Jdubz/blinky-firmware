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
 *   9. (The trust Q's rise: gone with Q, plan 5.3t.)
 *  10. Firmware-only choices pinned: the longest cycle's edge, lockSupport's 8 s exponential time constant.
 *  11. S1's re-open reads the last two ended cycles, both scored: cycles off the lock can't re-open it.
 *  12. The 2026-12-04 parity fixes (plan 4.5-4.7), each at its boundary: the event log (the vote over
 *      a crowded window, every kick of the longest cycle S3 scores, nothing left after a clock jump); S1 locks at every
 *      decision cadence (acfPeriodMs 50-500) and its window spans T_switch; a re-open that ends keeps the older
 *      entries; the evidence boundary (125 frames, inclusive); exact 4% families, an exact 60% share, an event exactly
 *      8 s old and a 64-frame interval; S3's 30 s silence reset with the cycles off the lock.
 *   8. Agreement needs kick events in the last 2 s, like S1's decisions (undefined on room noise).
 *  (13 and 14, the pattern-sequence table's and the cycle choice's cases, went with them on 2026-12-08.)
 *  15. S5, phase synchrony (plan 4.8): the cap (an uncapped copy must fail it), +40 ms settles at cos(0.4 pi) and
 *      +40 ms, beyond the clamp counts as the clamp, uniform offsets settle at -(1 - 200 ms / D) at two spacings, no
 *      clock; through RhythmSignals, kicks on the fold's positions reach the cap and no fold places nothing.
 *  16. The 2027-01-01 audit (plan 5.3x), each with its must-fail mutant (RS_MUTANT 1-10): the silence clock counts time, S3
 *      folds 8 beats onto one, S1's pending switch and support, S5 and the evidence gate on kept kicks only, the
 *      event votes.
 *
 * Compile and run (CI: pr-validation.yml, "Tracker Harness"):
 *   g++ -std=c++17 -O1 -I blinky-things tests/unit/test_rhythm_signals.cpp -o build/test_rhythm_signals
 */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>

#ifndef ARDUINO_ARCH_NRF52
#define ARDUINO_ARCH_NRF52 1   // hal/Platform.h: RhythmSignals owns the snare score; the host builds the nRF52840's
#endif
#define BLINKY_RS_UNIT_TEST 1   // RhythmSignals::verifyHook (the verifier's per-pick log)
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
    static uint16_t beta(const RhythmSignals& r, int i) { return r.beta_[i]; }
    static void decide(RhythmSignals& r, uint32_t f, float g, bool reopen) { r.decide(f, g, reopen, true); }
    static float kickVote(const RhythmSignals& r, uint32_t now) { return RhythmSignals::ioiPeriod(r.ev_, DrumEvents::KICKS, now); }
    static void pushSnare(RhythmSignals& r, uint32_t f) { r.ev_.add(DrumEvents::SNARE, f); }
    static void pushKick(RhythmSignals& r, uint32_t f) { r.ev_.onFrame(f), r.ev_.add(DrumEvents::KICK, f); }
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
        if (f % cyclePeriod == 0) r.onCycle(HitHistory(), fr, 0.0f, static_cast<float>(cyclePeriod));
    }
}

static bool same(float a, float b) { return a == b; }   // no NaN in RhythmSignals: plain equality

// A cycle cut short by the next start (2026-12-08, a code review; plan 4.7): 30-frame cycles (16 bins of 1.875 frames)
// with a kick on each start, no decisions (every cycle on the lock). S3's cycle begins 2 bins before the accent, so a
// kick on it is bin 2. The cycle from 1500 (kicks at 1500 and 1510) ends at 1520, when the next one is reported (a forward
// phase correction): 20 frames heard, bins b with b x 1.875 < 20, so bins 0-10. Only those are learned and scored (bins
// 11-15 neither hit nor miss), the kick at 1520 is the next cycle's alone.
static void testCutShortCycleLearnsHeardBins() {
    RhythmSignals r;
    for (uint32_t f = 0; f <= 1500; f++) {
        frame(r, f, f % 30 == 0);
        if (f % 30 == 0) r.onCycle(HitHistory(), f, 0.0f, 30.0f);
    }
    for (uint32_t f = 1501; f <= 1520; f++) frame(r, f, f == 1510 || f == 1520);
    const int nb = RhythmSignalsTest::nb(r);
    CHECK(nb == 16, "30 frames are 16 bins (%d)", nb);
    uint16_t a[RhythmSignals::MAX_BINS], b[RhythmSignals::MAX_BINS];
    float p[RhythmSignals::MAX_BINS];
    for (int i = 0; i < nb; i++) {
        a[i] = RhythmSignalsTest::alpha(r, i);
        b[i] = RhythmSignalsTest::beta(r, i);
        p[i] = RhythmSignalsTest::p(r, i);
    }
    // repPred over the heard bins 0-10 with hits at 2 and 7 (2 + 10 / 1.875 = 7.33): each hit scores the best p within +-1
    // bin, each heard bin not within a bin of a hit (0, 4, 5, 9, 10) its miss
    uint32_t sA = 0, sAll = 0;
    for (int i = 0; i < nb; i++) { sA += a[i]; sAll += a[i] + b[i]; }
    const float rr = (sA / 256.0f + 0.5f) / (sAll / 256.0f + 1.0f);
    float ic = -log2f(fmaxf(fmaxf(p[1], p[2]), p[3])) - log2f(fmaxf(fmaxf(p[6], p[7]), p[8]));
    float ic0 = -2.0f * log2f(rr);
    const int gaps[5] = {0, 4, 5, 9, 10};
    for (int g : gaps) { ic -= log2f(1.0f - p[g]); ic0 -= log2f(1.0f - rr); }
    r.onCycle(HitHistory(), 1520, 0.0f, 30.0f);
    CHECK(r.hasRepPred(), "a cycle cut short is scored on the bins heard");
    CHECK(fabsf(r.repPred() - (1.0f - ic / ic0)) < 1e-4f, "repPred over the heard bins: %f, expected %f", r.repPred(),
          1.0f - ic / ic0);
    bool heard = true, unheard = true;
    for (int i = 0; i < nb; i++) {
        const int da = RhythmSignalsTest::alpha(r, i) - a[i], db = RhythmSignalsTest::beta(r, i) - b[i];
        if (i <= 10) heard = heard && da + db == 256 && (da == 256) == (i == 2 || i == 7);
        else unheard = unheard && da == 0 && db == 0;
    }
    CHECK(heard, "bins 0-10 learned once each, hits at 2 and 7");
    CHECK(unheard, "bins 11-15, after the next start, neither hit nor miss");
    const uint16_t a0 = RhythmSignalsTest::alpha(r, 2);
    for (uint32_t f = 1521; f <= 1550; f++) frame(r, f, f == 1550);
    r.onCycle(HitHistory(), 1550, 0.0f, 30.0f);
    CHECK(r.hasRepPred() && RhythmSignalsTest::alpha(r, 2) == a0 + 256, "the next cycle learns the kick at 1520 in bin 2");
}

// A jitter-sized overlap (the next start 1 frame early, 0.53 bin): every bin is heard (15 x 1.875 < 29), but a kick where
// the next cycle begins (1525, rel 29 >= 29 - 1/2 bin) is the next cycle's bin 0 only, not also a hit in this one's bin 15.
static void testOverlapKickLearnedOnce() {
    RhythmSignals r;
    for (uint32_t f = 0; f <= 1500; f++) {
        frame(r, f, f % 30 == 0);
        if (f % 30 == 0) r.onCycle(HitHistory(), f, 0.0f, 30.0f);
    }
    for (uint32_t f = 1501; f <= 1529; f++) frame(r, f, f == 1525);
    const int nb = RhythmSignalsTest::nb(r);
    uint16_t a[RhythmSignals::MAX_BINS], b[RhythmSignals::MAX_BINS];
    for (int i = 0; i < nb; i++) { a[i] = RhythmSignalsTest::alpha(r, i); b[i] = RhythmSignalsTest::beta(r, i); }
    r.onCycle(HitHistory(), 1529, 0.0f, 30.0f);
    bool once = true;
    for (int i = 0; i < nb; i++) {
        const int da = RhythmSignalsTest::alpha(r, i) - a[i], db = RhythmSignalsTest::beta(r, i) - b[i];
        once = once && da + db == 256 && (da == 256) == (i == 2);
    }
    CHECK(once, "every bin learned once, the hit at 2 only (bin 15: %d %d)", RhythmSignalsTest::alpha(r, 15) - a[15],
          RhythmSignalsTest::beta(r, 15) - b[15]);
    const uint16_t a0 = RhythmSignalsTest::alpha(r, 0);
    for (uint32_t f = 1530; f <= 1559; f++) frame(r, f, false);
    r.onCycle(HitHistory(), 1559, 0.0f, 30.0f);
    CHECK(RhythmSignalsTest::alpha(r, 0) == a0 + 256, "the next cycle learns the kick at 1525 in bin 0");
}

// --- The audit of 2027-01-01 (plan 5.3x) ---------------------------------------------------------------------------

// The silence clock counts time, not periods: 12 s of silence in 240-frame cycles each cut short at 30 frames is 12 s (25
// whole periods: 96 s), no new track; 35 s of it is one.
static bool restartAfterCutCycles(uint32_t silence) {
    RhythmSignals r;
    drive(r, 0, 3000, 30, 240.0f, 240);
    for (uint32_t f = 3000; f < 3000 + silence; f++) {
        frame(r, f, false);
        if ((f - 3000) % 30 == 0) r.onCycle(HitHistory(), f, 0.0f, 240.0f);
    }
    return r.snare().restartPending();
}
static void testSilenceClockCountsTime() {
    CHECK(!restartAfterCutCycles(750), "12 s of silence in cut cycles: no new track");
    CHECK(restartAfterCutCycles(2190), "35 s of silence in cut cycles: a new track");
}

// An 8-beat cycle's memory folds onto its beat (165 frames: 88 bins, 11 a beat) and back, with no reset.
static void testS3FoldsEightBeats() {
    RhythmSignals r;
    drive(r, 0, 165 * 20, 165, 165.0f, 165);
    const int nb8 = RhythmSignalsTest::nb(r);
    const float n8 = r.repN();
    r.onCycle(HitHistory(), 165 * 20, 0.0f, 20.625f);
    frame(r, 165 * 20, true);
    for (uint32_t f = 1; f <= 21; f++) frame(r, 165 * 20 + f, false);
    r.onCycle(HitHistory(), 165 * 20 + 21, 0.375f, 20.625f);
    CHECK(nb8 == 88 && RhythmSignalsTest::nb(r) == 11 && r.repN() > 4.0f * n8, "8 beats %d bins, a beat %d; repN %f then %f",
          nb8, RhythmSignalsTest::nb(r), n8, r.repN());
}

// S1: a switch waiting for the cycle's end is withdrawn when the old tempo comes back first, and a switch that happens
// starts the new lock's support afresh.
static void testPendingSwitchWithdrawnAndSupport() {
    for (bool back : {true, false}) {
        RhythmSignals r;
        drive(r, 0, 3000, 30, 30.0f, 30);
        const int lag[3] = {45, 45, 45};
        const float str[3] = {0.5f, 0.5f, 0.5f};
        uint32_t f = 3000;
        for (; f < 3360; f++) { frame(r, f, f % 30 == 0); if (f % 6 == 0) r.onDecision(f, 45.0f, lag, str); }   // no cycle ends
        if (back) for (; f < 3720; f++) { frame(r, f, f % 30 == 0); if (f % 6 == 0) r.onDecision(f, 30.0f, lag, str); }
        const float old = r.lockSupport();
        r.onCycle(HitHistory(), f, 0.0f, back ? 30.0f : 45.0f);
        if (back) {
            CHECK(r.switches() == 0 && r.lockPeriod() == 30.0f, "the old tempo came back first: %u switches, lock %f",
                  r.switches(), r.lockPeriod());
        } else {
            CHECK(r.switches() == 1 && r.lockPeriod() == 45.0f && !r.hasLockSupport(), "switched: %u, lock %f, support %d (was %f)",
                  r.switches(), r.lockPeriod(), r.hasLockSupport(), old);
        }
    }
}

// Kicks the kick evidence rejects (bass notes: nothing above the kick band) reach neither S5 nor the evidence gate; with a
// column above it they do both.
static void testRejectedKicksLeftOut() {
    for (bool drum : {false, true}) {
        RhythmSignals r;
        HitHistory heard;
        float a[PatternLockSignal::MAX_BINS], b[PatternLockSignal::MAX_BINS], bands[KickEvidence::NB];
        for (uint32_t f = 0; f < 2000; f++) {
            const bool k = f % 30 == 0;
            for (int i = 0; i < KickEvidence::NB; i++) bands[i] = i < KickEvidence::U0 ? (k ? 4.0f : 1.0f) : (k && drum ? 64.0f : 1.0f);
            r.onFrame(f, k ? 1.0f : 0.0f, 0.0f, k ? 20.0f : 0.0f, bands);
            heard.onFrame(f);
            if (k) heard.push(f, 1.0f);
            if (k && f > 0) r.onCycle(heard, f, 0.0f, 30.0f, a, b);
        }
        CHECK(r.kickEvents() > 60, "the kick picker heard them: %u", r.kickEvents());
        CHECK((r.syncEvents() > 50) == drum && (drum || r.syncEvents() == 0) && r.hasEvidence(1999) == drum,
              "%s: %u placed, evidence %d", drum ? "drums" : "bass notes", (unsigned)r.syncEvents(), r.hasEvidence(1999));
    }
}

// The event votes: a period between two frames is their mean, two events a frame or two apart are one, and a fast one
// is doubled into the beat range (16ths of a 240-frame cycle: x32, past a family's reach).
static void testEventVotesBetweenFrames() {
    RhythmSignals r, pairs;
    uint32_t f = 0;
    for (int i = 0; i < 400; i++, f++) {
        frame(r, f, false);
        const double k = f / 7.5;
        if (f >= (uint32_t)std::ceil(std::floor(k) * 7.5) && f < (uint32_t)std::ceil(std::floor(k) * 7.5) + 1) RhythmSignalsTest::pushSnare(r, f);
        frame(pairs, f, false);
        if (f % 20 == 0 || (f % 40 == 1)) RhythmSignalsTest::pushSnare(pairs, f);   // every other one doubled a frame on
    }
    CHECK(fabsf(r.drumVote(399) - 7.5f) < 0.1f, "every 7.5 frames: vote %f", r.drumVote(399));
    CHECK(pairs.drumVote(399) == 20.0f, "pairs a frame apart: vote %f", pairs.drumVote(399));
    const int none[3] = {0, 0, 0};
    const float zero[3] = {0.0f, 0.0f, 0.0f};
    RhythmSignals q;
    for (uint32_t t = 0; t < 2400; t++) {
        frame(q, t, t % 30 == 0);
        if (t % 15 == 0) RhythmSignalsTest::pushSnare(q, t);
        if (t % 6 == 0) q.onDecision(t, 240.0f, none, zero);
    }
    CHECK(q.hasAgree() && q.agree() == 1.0f, "kicks at 30 and drums at 15 agree with an 8-beat cycle of 240: %f", q.agree());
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
        const bool kickBin = (i == 2 || i == nb / 2 + 2);   // the seam: a kick on the accent is 2 bins in
        RhythmSignalsTest::setCounts(r, i, kickBin ? 51200 : 0, kickBin ? 0 : 51200);
    }
    drive(r, 60 * 400, 300, 30, 30.0f, 30);           // the period halves to 30: remap sums both halves
    CHECK(RhythmSignalsTest::p(r, 2) > 0.9f, "kick bin p after the remap and a hit: %f", RhythmSignalsTest::p(r, 2));
}

static void testOffLockReportsNan() {
    RhythmSignals r;
    drive(r, 0, 3000, 30, 30.0f, 30);
    CHECK(r.hasRepPred() && r.hasRepN(), "scored while on the lock");
    // the tracker's cycles wander to 45 (another family) while S1 holds 30: the cycles are skipped, and report neither
    // value (repN kept the last measured one until 2026-12-08)
    drive(r, 3000, 300, 30, 30.0f, 45);
    CHECK(!r.hasRepPred(), "off-lock cycles report no repPred (has %d, %f)", r.hasRepPred(), r.repPred());
    CHECK(!r.hasRepN(), "off-lock cycles report no repN (has %d, %f)", r.hasRepN(), r.repN());
}

// A two-bar cycle and its beat are one rhythm: locked at 240 (8 beats of 30), decisions at the beat neither switch the
// lock nor move it, and they support it.
static void testLockHoldsAtX8() {
    RhythmSignals r;
    drive(r, 0, 3000, 30, 240.0f, 240);
    CHECK(r.locked() && r.lockPeriod() == 240.0f, "locked at 240: %f", r.lockPeriod());
    drive(r, 3000, 1000, 30, 30.0f, 240);
    CHECK(r.switches() == 0 && r.lockPeriod() == 240.0f && r.lockSupport() > 0.99f, "beat decisions: %f, %u switches, support %f",
          r.lockPeriod(), r.switches(), r.lockSupport());
}

// Within the lock's family L tracks the tempo at its own multiple (plan 4.5, 2026-12-08): locked at 30, the decisions
// move to 58.8, x2 of 29.4 (2% off 60: the family), and L follows to 29.4 with no switch. Until then L held 30.
static void testLockTracksTheTempoAtX2() {
    RhythmSignals r;
    drive(r, 0, 3000, 30, 30.0f, 30);
    CHECK(r.locked() && r.lockPeriod() == 30.0f, "locked at 30: %f", r.lockPeriod());
    drive(r, 3000, 600, 30, 58.8f, 30);
    CHECK(r.switches() == 0 && r.lockPeriod() == 58.8f * 0.5f, "L follows x2 decisions at its own level: %f, %u switches",
          r.lockPeriod(), r.switches());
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
        if (f % 30 == 0 && f > 0) r.onCycle(HitHistory(), f, 0.0f, 30.0f);
        if (f % 6 == 0) {
            r.onDecision(f, 45.0f, lag, str);
            if (r.locked()) lockedAt = f;
        }
    }
    CHECK(lockedAt > 0 && r.lockPeriod() == 45.0f, "locked at 45 (frame %u)", lockedAt);
    r.onCycle(HitHistory(), lockedAt, 4.0f, 30.0f);                 // began 4 frames before the lock
    for (uint32_t f = lockedAt + 1; f <= lockedAt + 26; f++) frame(r, f, f == lockedAt + 10);
    r.onCycle(HitHistory(), lockedAt + 26, 0.0f, 30.0f);            // scores the straddling cycle
    CHECK(r.hasRepPred(), "the cycle that began before the lock is scored");
    for (uint32_t f = lockedAt + 27; f <= lockedAt + 56; f++) frame(r, f, f == lockedAt + 40);
    r.onCycle(HitHistory(), lockedAt + 56, 0.0f, 30.0f);            // scores the cycle that began after the lock: off it
    CHECK(!r.hasRepPred(), "the cycle that began after the lock at 45 is off it (has %d)", r.hasRepPred());
}

// Two cycles with different bin widths share one boundary: a 30-frame cycle (16 bins of 1.875 frames), then a 31-frame one
// (16 of 1.9375), the second's accent at 1000 + phase. A kick on any frame around the seam is learned exactly once (from
// their own widths the windows overlap by 0.09 frame one way and leave as much out the other way round).
static void testSeamKickLearnedOnceAcrossBinWidths() {
    for (int order = 0; order < 2; order++) {
        const float first = order ? 31.0f : 30.0f, second = order ? 30.0f : 31.0f;
        for (int phase = 0; phase < 64; phase++) {
            for (uint32_t kick = 992; kick <= 1001; kick++) {
                RhythmSignals r;
                const float back = 1.0f - static_cast<float>(phase) / 64.0f;   // the second's accent, before frame 1001
                const float at = 1001.0f - back;
                for (uint32_t f = 0; f <= 1035; f++) {
                    frame(r, f, f == kick);
                    if (f == 1001) r.onCycle(HitHistory(), f, back, second);
                    else if (f == 972) r.onCycle(HitHistory(), f, 972.0f - (at - first), first);
                    else if (f == 1035) r.onCycle(HitHistory(), f, 1035.0f - (at + second), second);
                }
                int hits = 0;
                for (int i = 0; i < RhythmSignalsTest::nb(r); i++) hits += RhythmSignalsTest::alpha(r, i) / 256;
                CHECK(hits == 1, "%g then %g frames, accent %.3f, a kick at %u: learned %d times", first, second, at, kick, hits);
            }
        }
    }
}

static void testLongCycleCounted() {
    RhythmSignals r;
    drive(r, 0, 3000, 330, 330.0f, 330);              // 330-frame cycles: more than S3's bins (none is offered)
    CHECK(r.s3SkippedLong() > 0, "long cycles counted: %u", r.s3SkippedLong());
    CHECK(!r.hasRepPred(), "no repPred for them");
}

// Firmware-only choices of the design (these pin them):

// S3 sees every kick of the longest cycle the tracker offers (264 frames) at the densest the picker allows (one per 3
// frames), each learned as a hit in its own bin.
static void testS3SeesEveryKickOfALongCycle() {
    RhythmSignals r;
    int want = 0;
    uint32_t seen = 0;
    for (int f = 0; f <= 1000 + 264; f++) {
        if (f == 1000 || f == 1264) r.onCycle(HitHistory(), static_cast<uint32_t>(f), 0.0f, 264.0f);
        frame(r, static_cast<uint32_t>(f), f % 3 == 0);
        if (r.kickEvents() != seen && f >= 996 && f < 1259) want++;   // the cycle: 4 frames before its accent to 4 before the next
        seen = r.kickEvents();
    }
    int hits = 0;
    for (int i = 0; i < RhythmSignalsTest::nb(r); i++) hits += RhythmSignalsTest::alpha(r, i) == 256;
    CHECK(want >= 87 && RhythmSignalsTest::nb(r) == 136 && hits == want, "kicks %d, bins %d, bins that learned a hit %d",
          want, RhythmSignalsTest::nb(r), hits);
}

// The kick vote reads every event in its 8 s, however many (plan 4.6): 97 events in 494 frames. Intervals: 9 (the oldest),
// then twenty 7s, twenty 9s and fifty-five 3s (too short to count). The mode is 9 (21 against 20); without the oldest
// event, 7 and 9 tie and the shorter bin would win.
static void testKickVoteReadsEveryEvent() {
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
    CHECK(r.kickEvents() == 97, "events %u", r.kickEvents());
    const float v = RhythmSignalsTest::kickVote(r, f);
    CHECK(v == 9.0f, "kick vote over 97 events %f, want 9 (without the oldest it would be 7)", v);
}

// The vote's window and interval boundaries (plan 4.6): an event exactly 500 frames (8 s) old is out, one 499 old is
// in; an interval of exactly 64 frames (IOI_MAX) is out, 63 is in.
static float voteOf(const uint32_t* e, int n, uint32_t now) {
    RhythmSignals r;
    for (int i = 0; i < n; i++) RhythmSignalsTest::pushKick(r, e[i]);
    frame(r, now, false);
    return RhythmSignalsTest::kickVote(r, now);
}

static void testIoiBoundaries() {
    const uint32_t a[5] = {0, 30, 60, 90, 120}, b[5] = {1, 31, 61, 91, 121};
    const uint32_t c[5] = {0, 80, 160, 240, 320}, d[5] = {0, 79, 158, 237, 316};
    CHECK(voteOf(a, 5, 500) == 0.0f, "the oldest event exactly 500 frames old must be out: vote %f", voteOf(a, 5, 500));
    CHECK(voteOf(b, 5, 500) == 30.0f, "499 frames old is in: vote %f", voteOf(b, 5, 500));
    // 1.28 s, the ACF votes' longest beat lag (2026-12-08; it was 64 frames, and a kick every two beats below 117 BPM
    // didn't vote)
    CHECK(voteOf(c, 5, 400) == 0.0f, "an 80-frame interval is out: vote %f", voteOf(c, 5, 400));
    CHECK(voteOf(d, 5, 400) == 79.0f, "a 79-frame interval is in: vote %f", voteOf(d, 5, 400));
}

// S2's drum vote and its evidence gate as the harness's --vote-dump reads them: kicks every 30 frames from frame 30 to 570
// with a snare 15 frames after each. The drums' interval is 15 frames (the kicks alone vote 30); too few intervals before
// the fifth event abstain (0); the gate holds while the last kick (570) is at most 125 frames old, inclusive, and the vote
// itself still reads the log after the gate closes.
static void testDrumVoteAndEvidence() {
    RhythmSignals r;
    float v60 = -1.0f, v300 = -1.0f, v594 = -1.0f, kick300 = -1.0f;
    bool ev594 = false, ev695 = false, ev696 = true, ev0 = true;
    for (uint32_t f = 1; f < 800; f++) {
        const bool on = f % 30 == 0 && f < 600, hi = (f + 15) % 30 == 0 && f > 15 && f < 600;
        frame(r, f, on);
        if (hi) RhythmSignalsTest::pushSnare(r, f);
        if (f == 1) ev0 = r.hasEvidence(f);
        if (f == 60) v60 = r.drumVote(f);
        if (f == 300) { v300 = r.drumVote(f); kick300 = RhythmSignalsTest::kickVote(r, f); }
        if (f == 594) { v594 = r.drumVote(f); ev594 = r.hasEvidence(f); }
        if (f == 695) ev695 = r.hasEvidence(f);
        if (f == 696) ev696 = r.hasEvidence(f);
    }
    CHECK(!ev0, "no kick yet: no evidence");
    CHECK(v60 == 0.0f, "three events (two intervals) abstain: vote %f", v60);
    CHECK(v300 == 15.0f && kick300 == 30.0f, "the drums vote 15 (kicks alone 30): %f, %f", v300, kick300);
    CHECK(v594 == 15.0f && ev594, "the vote and the gate 24 frames after the last kick: %f, %d", v594, ev594 ? 1 : 0);
    CHECK(ev695 && !ev696, "the gate: 125 frames after the last kick in, 126 out (%d, %d)", ev695 ? 1 : 0, ev696 ? 1 : 0);
}

// After a jump in the frame clock no event is left to vote or to be learned, and S1's evidence keeps the last kick's full
// frame.
static void testEventsAfterAJump() {
    RhythmSignals r;
    for (uint32_t f = 0; f <= 300; f++) frame(r, f, f % 30 == 0);
    CHECK(RhythmSignalsTest::kickVote(r, 300) == 30.0f, "before the jump: %f", RhythmSignalsTest::kickVote(r, 300));
    // a whole number of the log's spans later: its old bits would sit where the new frames' do
    const uint32_t later = 300 + 60u * DrumEvents::SPAN;
    frame(r, later, false);
    CHECK(RhythmSignalsTest::kickVote(r, later) == 0.0f && r.lastKickFrame() == 300 && !r.hasEvidence(later),
          "after it: vote %f, last kick %u", RhythmSignalsTest::kickVote(r, later), r.lastKickFrame());
}

// The longest cycle the tracker offers (264 frames) has 136 bins and is scored; past S3's bins (320 frames) a cycle is skipped
// and counted (the stream's s3x).
static void testBinCapEdge() {
    RhythmSignals a, b;
    drive(a, 0, 264 * 12, 264, 264.0f, 264);
    drive(b, 0, 321 * 12, 321, 321.0f, 321);
    CHECK(a.s3SkippedLong() == 0 && a.hasRepPred() && RhythmSignalsTest::nb(a) == 136,
          "264 frames: skipped %u, has %d, bins %d", a.s3SkippedLong(), a.hasRepPred(), RhythmSignalsTest::nb(a));
    CHECK(b.s3SkippedLong() > 0 && !b.hasRepPred(), "321 frames: skipped %u, has %d", b.s3SkippedLong(), b.hasRepPred());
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
    CHECK(RhythmSignals::sameFamily(208.0f, 25.0f) && RhythmSignals::sameFamily(25.0f, 192.0f), "x8 +- 4%%");
    CHECK(!RhythmSignals::sameFamily(208.01f, 25.0f) && !RhythmSignals::sameFamily(25.0f, 191.99f), "past x8 +- 4%%");
    CHECK(!RhythmSignals::sameFamily(400.0f, 25.0f) && !RhythmSignals::sameFamily(75.0f, 25.0f), "x16, x3: other families");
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
        r.onCycle(HitHistory(), f, 0.0f, 30.0f);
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
        if ((f - 3000) % 45 == 0) r.onCycle(HitHistory(), f, 0.0f, 45.0f);
    }
    for (int n = 0; n < 3; f++) {
        const bool beat = (f - end) % 30 == 0;
        frame(r, f, beat);
        if (beat) { r.onCycle(HitHistory(), f, 0.0f, 30.0f); out[n++] = r.repN(); }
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
            r.onCycle(HitHistory(), f, (float)((double)f - next), per);   // `back`: the fractional cycle's start on its own time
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
            r.onCycle(HitHistory(), f, (float)((double)f - next), per);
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
        if ((f - 3000) % 45 == 0) r.onCycle(HitHistory(), f, 0.0f, 45.0f);
    }
    return r.snare().restartPending();
}

static void testSnareNormaliserRestartsWithS3sNewTrack() {
    CHECK(snareRestartAfterSilence(2190), "35 s of silence: the snare normaliser restart is pending");
    CHECK(!snareRestartAfterSilence(1250), "20 s of silence (a freeze): no snare restart");
    // the silence's cycles eight times a 50-frame lock (400 frames, past S3's bins): S3 stops, the clock doesn't
    {
        RhythmSignals r;
        drive(r, 0, 3000, 50, 50.0f, 50);
        CHECK(r.s3Active() && !r.snare().restartPending(), "locked at 50, S3 active");
        for (uint32_t f = 3000; f < 3000 + 2700; f++) {
            frame(r, f, false);
            if ((f - 3000) % 400 == 0) r.onCycle(HitHistory(), f, 0.0f, 400.0f);
        }
        CHECK(!r.s3Active() && r.snare().restartPending(), "43 s of silence in 400-frame cycles: S3 %d, pending %d",
              r.s3Active(), r.snare().restartPending());
    }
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
            if (f % 30 == 0) r.onCycle(HitHistory(), f, 0.0f, 30.0f);
        } else if ((f - T) % 45 == 0) {
            r.onCycle(HitHistory(), f, 0.0f, 45.0f);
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

// --- S3 on hand-placed cycles ----------------------------------------------------------------------------------------
// No decisions, so no lock: every cycle is scored.

// One cycle of `period` frames from frame f: its cycle call (which scores the cycle that just ended), then its frames,
// with kicks at the given frame offsets.
static void runCycle(RhythmSignals& r, uint32_t& f, int period, const int* kicks, int nk) {
    r.onCycle(HitHistory(), f, 0.0f, static_cast<float>(period));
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
    r.onCycle(HitHistory(), f, 0.0f, 32.0f);
    // (S3's cycle starts 2 bins before the accent: bins 10 and 11.) The first hit (bin 10) stays (its neighbours expect
    // no more); every hit at 11 then has bin 10 beside it expecting more and joins it: bin 10 learns 41 hits in 81
    // cycles, bin 11 none
    const float p10 = RhythmSignalsTest::p(r, 10), p11 = RhythmSignalsTest::p(r, 11);
    CHECK(RhythmSignalsTest::alpha(r, 10) == 41 * 256 && RhythmSignalsTest::alpha(r, 11) == 0,
          "sparse jitter: alpha 10 %u, 11 %u (want 41 x 256, 0)", RhythmSignalsTest::alpha(r, 10), RhythmSignalsTest::alpha(r, 11));
    CHECK(p10 >= 0.5f && p11 < 0.1f, "sparse jitter: p10 %f p11 %f", p10, p11);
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

// --- S5, phase synchrony (plan 4.8): Synchrony's known answers, and RhythmSignals' use of it ---
// A copy without the cap: the plan's must-fail variant of the cap check.
struct SynchronyNoCap : Synchrony {
    void update(float offsetMs) {
        float u = offsetMs / CLAMP_MS;
        if (u > 1.0f) u = 1.0f;
        if (u < -1.0f) u = -1.0f;
        s -= ETA * (s - cosf(3.14159265f * u));
        dMs += ETA * (u * CLAMP_MS - dMs);
        n++;
    }
};
template <class S>
static bool capHolds() {   // events on their positions: s rises to the cap and stays there, never above it
    S sy;
    bool never = true;
    for (int i = 0; i < 200; i++) {
        sy.update(0.0f);
        never = never && sy.s <= Synchrony::CAP;
    }
    return never && sy.s == Synchrony::CAP;
}
// Offsets uniform within +-D/2 (positions D apart): within the clamp the cosine averages 0 and every offset beyond it
// counts -1, so s settles at -(1 - 200 ms / D). The mean of s over events 200-1200.
static float uniformMean(float dMs) {
    Synchrony sy;
    uint32_t x = 12345u;
    double sum = 0.0;
    for (int i = 0; i < 1200; i++) {
        x = x * 1664525u + 1013904223u;   // a fixed LCG: the same draws every run
        sy.update(((float)(x >> 8) / 16777216.0f - 0.5f) * dMs);
        if (i >= 200) sum += sy.s;
    }
    return (float)(sum / 1000.0);
}
// The onset verifier (owner 2026-12-24: SnareScore::pHit carried to each picked onset; reported only). Frames with
// seeded random spectra and features in the real ranges (the harness's snare dump on A1: rolloff in bins, superflux in
// tens), so the scored pHit values spread over (0, 1) instead of saturating; a pulse on the un-biased candidate frames.
struct VerFrames {
    float mag[128];
    SnareFrame f;
    uint32_t seed = 1;
    float rnd() {
        seed = seed * 1664525u + 1013904223u;
        return static_cast<float>(seed >> 8) * (1.0f / 16777216.0f);
    }
    VerFrames() {
        std::memset(&f, 0, sizeof(f));
        f.mag = mag;
    }
    void fill(float pulse) {
        const bool c = pulse > 0.0f;
        const float lift = c ? 2.0f * rnd() : 0.0f;
        for (int i = 0; i < 128; i++)
            mag[i] = 0.02f * (0.5f + rnd()) * (1.0f + (c ? lift * rnd() * (i < 20 ? 2.0f : 1.0f) : 0.0f));
        f.pulse = pulse;
        f.act = c ? 0.2f + 0.6f * rnd() : 0.0f;
        f.superflux = c ? 10.0f + 50.0f * lift : 1.0f;
        f.flux = f.superflux; f.bassflux = f.superflux * rnd(); f.highflux = f.superflux * rnd();
        f.hfc = 0.1f + lift; f.flat = 0.2f + 0.3f * rnd(); f.crest = 2.0f + 3.0f * rnd(); f.cent = 500.0f + 2000.0f * rnd();
        f.roll = 2.0f + 40.0f * rnd(); f.rawflux = f.superflux; f.noiseFlux = 0.1f * f.superflux * rnd();
        f.bandFluxSum = 0.5f * f.superflux;
    }
};
struct VerLog {
    static inline int n = 0;
    static inline uint32_t frame[64];
    static inline int st[64];
    static inline float p[64];
    static void hook(uint32_t f, RhythmSignals::VerifyStatus s, float ph) {
        if (n < 64) { frame[n] = f; st[n] = s; p[n] = ph; }
        n++;
    }
};
// One frame: a pick (onPick before the step, as AudioTracker calls it) and/or an un-biased candidate pulse.
static void verStep(RhythmSignals& r, VerFrames& fr, uint32_t f, bool pick, float pulse) {
    fr.fill(pulse);
    if (pick) r.onPick(f);
    r.onSnareFrame(f, fr.f);
}
static void testVerifierKnownAnswers() {
    RhythmSignals::verifyHook = &VerLog::hook;
    RhythmSignals r;
    VerFrames fr;
    VerLog::n = 0;
    uint32_t f = 5000;
    for (int i = 0; i < 5; i++) verStep(r, fr, f++, false, 0.0f);
    // the normaliser's warm-up: candidates with a pick at the same frame settle as VER_WARMUP, 2 steps later
    int warm = 0;
    while (!r.snare().hasP() && warm < 300) {
        const uint32_t c = f;
        verStep(r, fr, f++, true, 0.3f + 0.1f * static_cast<float>(warm % 5));
        CHECK(r.verifyWaiting() == 1 && VerLog::n == warm, "warm-up pick %d at %u waits for its candidate", warm, c);
        verStep(r, fr, f++, false, 0.0f);
        verStep(r, fr, f++, false, 0.0f);   // decided here (2 steps after the candidate)
        CHECK(r.verifyWaiting() == 0, "warm-up pick %d settled at its decision", warm);
        for (int i = 0; i < 12; i++) verStep(r, fr, f++, false, 0.0f);
        warm++;
    }
    CHECK(warm > 0 && warm < 64 && VerLog::n == warm, "warm-up: %d candidates, %d settled", warm, VerLog::n);
    // the loop's last candidate was the first scored one; every one before it was in the warm-up
    bool allWarm = true;
    for (int i = 0; i + 1 < warm && i < 64; i++) allWarm = allWarm && VerLog::st[i] == RhythmSignals::VER_WARMUP;
    CHECK(allWarm && VerLog::st[warm - 1] == RhythmSignals::VER_SCORED && r.hasVerify(),
          "warm-up picks VER_WARMUP (%d), then the first scored (status %d)", allWarm, VerLog::st[warm - 1]);
    // scored picks: each gets exactly the candidate's pHit (not p), at its own frame
    int base = VerLog::n;
    bool exact = true, differ = false;
    float prev = -1.0f;
    for (int k = 0; k < 8; k++) {
        const uint32_t c = f;
        verStep(r, fr, f++, true, 0.2f + 0.1f * static_cast<float>(k));
        verStep(r, fr, f++, false, 0.0f);
        verStep(r, fr, f++, false, 0.0f);
        const int i = base + k;
        exact = exact && VerLog::n == i + 1 && VerLog::frame[i] == c && VerLog::st[i] == RhythmSignals::VER_SCORED &&
                VerLog::p[i] == r.snare().pHit() && r.verifyP() == r.snare().pHit() && r.verifyFrame() == c &&
                r.snare().lastFrame() == c;
        differ = differ || (prev >= 0.0f && VerLog::p[i] != prev);
        prev = VerLog::p[i];
        for (int j = 0; j < 12; j++) verStep(r, fr, f++, false, 0.0f);
    }
    CHECK(exact, "scored picks: the candidate's own pHit at its frame (n %d)", VerLog::n);
    bool notP = false;
    for (int k = 0; k < 8; k++) notP = notP || VerLog::p[base + k] != 0.0f;
    CHECK(differ && notP && r.snare().pHit() != r.snare().p(),
          "pHit varies and differs from p (the test can tell them apart)");
    // a pick with no candidate (no pulse at its frame) settles UNMATCHED at once, and a later candidate's score
    // doesn't reach it
    base = VerLog::n;
    const uint32_t lone = f;
    verStep(r, fr, f++, true, 0.0f);
    CHECK(VerLog::n == base + 1 && VerLog::frame[base] == lone && VerLog::st[base] == RhythmSignals::VER_UNMATCHED &&
              r.verifyWaiting() == 0, "a pick without a candidate: UNMATCHED at once (n %d)", VerLog::n - base);
    // a pick one frame before a candidate: UNMATCHED, while the candidate (no pick at its frame) settles nothing
    base = VerLog::n;
    const uint32_t early = f;
    verStep(r, fr, f++, true, 0.0f);
    verStep(r, fr, f++, false, 0.5f);
    verStep(r, fr, f++, false, 0.0f);
    verStep(r, fr, f++, false, 0.0f);
    CHECK(VerLog::n == base + 1 && VerLog::frame[base] == early && VerLog::st[base] == RhythmSignals::VER_UNMATCHED,
          "a pick before a candidate: UNMATCHED, the candidate scores no pick (n %d)", VerLog::n - base);
    for (int j = 0; j < 12; j++) verStep(r, fr, f++, false, 0.0f);
    // a pick on the second frame of a pulse run: the candidate is the run's first frame, so it has none
    base = VerLog::n;
    verStep(r, fr, f++, false, 0.5f);
    const uint32_t second = f;
    verStep(r, fr, f++, true, 0.5f);
    verStep(r, fr, f++, false, 0.0f);
    verStep(r, fr, f++, false, 0.0f);
    CHECK(VerLog::n == base + 1 && VerLog::frame[base] == second && VerLog::st[base] == RhythmSignals::VER_UNMATCHED,
          "a pick inside a pulse run: UNMATCHED");
    for (int j = 0; j < 12; j++) verStep(r, fr, f++, false, 0.0f);
    // a pick at the candidate's frame and one in each of the two frames while it is pending: the first is scored at the
    // decision; the other two wait on the pending candidate (it may be theirs until it is decided), then have none
    base = VerLog::n;
    const uint32_t c3 = f;
    verStep(r, fr, f++, true, 0.6f);
    verStep(r, fr, f++, true, 0.0f);
    CHECK(r.verifyWaiting() == 2 && VerLog::n == base, "two picks wait on the pending candidate (waiting %d)",
          r.verifyWaiting());
    verStep(r, fr, f++, true, 0.0f);
    CHECK(VerLog::n == base + 3 && VerLog::frame[base] == c3 && VerLog::st[base] == RhythmSignals::VER_SCORED &&
              VerLog::frame[base + 1] == c3 + 1 && VerLog::st[base + 1] == RhythmSignals::VER_UNMATCHED &&
              VerLog::frame[base + 2] == c3 + 2 && VerLog::st[base + 2] == RhythmSignals::VER_UNMATCHED,
          "only the candidate's own frame is scored (n %d)", VerLog::n - base);
    // the counts: every pick settled once
    const uint32_t settled = r.verifyCount(RhythmSignals::VER_SCORED) + r.verifyCount(RhythmSignals::VER_WARMUP) +
                             r.verifyCount(RhythmSignals::VER_UNMATCHED);
    CHECK(settled == r.verifyPicks() && r.verifyWaiting() == 0 && r.verifyOverflow() == 0 &&
              settled == static_cast<uint32_t>(VerLog::n),
          "every pick settled once: picks %u settled %u hook %d", r.verifyPicks(), settled, VerLog::n);
    // the score off: picks are ignored
    r.setSnare(false);
    const uint32_t picks = r.verifyPicks();
    verStep(r, fr, f++, true, 0.5f);
    CHECK(r.verifyPicks() == picks && r.verifyWaiting() == 0, "snare score off: no pick counted");
    RhythmSignals::verifyHook = nullptr;
}

static void testSynchronyKnownAnswers() {
    CHECK(!Synchrony().has(), "a fresh Synchrony has no value");
    CHECK(capHolds<Synchrony>(), "events on their positions: s at the cap");
    CHECK(!capHolds<SynchronyNoCap>(), "the uncapped variant passes the cap check: the check can't fail");
    Synchrony late;
    for (int i = 0; i < 200; i++) late.update(40.0f);
    CHECK(std::fabs(late.s - cosf(0.4f * 3.14159265f)) < 1e-4f && std::fabs(late.dMs - 40.0f) < 1.0f,
          "all +40 ms: s %g (want %g), dMs %g (want 40)", late.s, cosf(0.4f * 3.14159265f), late.dMs);
    Synchrony beyond;
    for (int i = 0; i < 200; i++) beyond.update(-150.0f);
    CHECK(std::fabs(beyond.s + 1.0f) < 1e-4f && std::fabs(beyond.dMs + 100.0f) < 1e-3f,
          "beyond the clamp counts as the clamp: s %g (want -1), dMs %g (want -100)", beyond.s, beyond.dMs);
    for (float dMs : {469.0f, 300.0f}) {
        const float got = uniformMean(dMs), want = -(1.0f - 200.0f / dMs);
        CHECK(std::fabs(got - want) < 0.05f, "uniform offsets, positions %g ms apart: s %g, want %g", dMs, got, want);
    }
    Synchrony a, b;   // no clock: the update depends only on the state before it, whatever time has passed
    a.update(10.0f);
    b = a;
    a.update(-20.0f);
    b.update(-20.0f);
    CHECK(a.s == b.s && a.dMs == b.dMs && a.n == 2, "the same state and offset give the same update");
}
// Through RhythmSignals: a kick every 30 frames (its bass flux and onset together), a cycle reported on each kick. The
// pattern lock hears each kick as a candidate (hits) and predicts bin 0: every event from then on sits on a predicted hit, so
// synchrony reaches the cap with no offset. With no scratch for its fold it predicts nothing and no event is placed.
static void testSynchronyInRhythmSignals() {
    for (bool predicts : {true, false}) {
        RhythmSignals r;
        HitHistory heard;
        float a[PatternLockSignal::MAX_BINS], b[PatternLockSignal::MAX_BINS];
        for (uint32_t f = 0; f < 2000; f++) {
            const bool k = f % 30 == 0;
            r.onFrame(f, k ? 1.0f : 0.0f, 0.0f, k ? 20.0f : 0.0f);
            heard.onFrame(f);
            if (k) heard.push(f, 1.0f);
            if (k && f > 0) r.onCycle(heard, f, 0.0f, 30.0f, predicts ? a : nullptr, predicts ? b : nullptr);
        }
        if (predicts)
            CHECK(r.hasSync() && r.syncEvents() > 50 && r.sync() >= 0.9f && std::fabs(r.syncPhaseMs()) < 1.0f,
                  "on the predictions: has %d events %u sync %g dph %g", r.hasSync(), (unsigned)r.syncEvents(),
                  r.sync(), r.syncPhaseMs());
        else
            CHECK(!r.hasSync() && r.syncEvents() == 0, "nothing predicted: %u events placed", (unsigned)r.syncEvents());
    }
}

int main() {
    testUptime();
    testQuietGapCantAlias();
    testRemapAtCeilingKeepsP();
    testS3RemapFollowsTheLock();
    testS3KeepsItsCountsThroughLockDrift();
    testOffLockReportsNan();
    testLockTracksTheTempoAtX2();
    testLockHoldsAtX8();
    testNoLockBeforeTheFirstLock();
    testCycleStartedBeforeTheLockHasNone();
    testSeamKickLearnedOnceAcrossBinWidths();
    testLongCycleCounted();
    testAgreeNeedsKickEvents();
    testS3SeesEveryKickOfALongCycle();
    testKickVoteReadsEveryEvent();
    testIoiBoundaries();
    testDrumVoteAndEvidence();
    testEventsAfterAJump();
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
    testS3SparseSlotJitterJoinsOneBin();
    testKickEvidenceLevels();
    testKickEvidenceKnownAnswers();
    testCutShortCycleLearnsHeardBins();
    testOverlapKickLearnedOnce();
    testSynchronyKnownAnswers();
    testSynchronyInRhythmSignals();
    testVerifierKnownAnswers();
    testSilenceClockCountsTime();
    testS3FoldsEightBeats();
    testPendingSwitchWithdrawnAndSupport();
    testRejectedKicksLeftOut();
    testEventVotesBetweenFrames();
    std::printf("sizeof(RhythmSignals) %zu B, of which KickEvidence %zu B, SnareScore %zu B\n", sizeof(RhythmSignals),
                sizeof(KickEvidence), sizeof(SnareScore));
    if (failures) {
        std::printf("%d RhythmSignals check(s) failed\n", failures);
        return 1;
    }
    std::printf("all RhythmSignals checks passed\n");
    return 0;
}
