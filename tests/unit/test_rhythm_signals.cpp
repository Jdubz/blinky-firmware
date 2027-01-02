/**
 * RhythmSignals unit tests (blinky-things/audio/RhythmSignals.h), native C++: the long-run cases the parity test
 * (tests/tracker/test_rhythm_signals_parity.py, 60 s clips) can't reach. Review findings of 2026-12-03:
 *
 *   1. Uptime: the same input from frame 0, from 2^25 (~6 days) and across the uint32 wrap gives the same outputs
 *      (no float precision decay, no counter overflow, frame differences across the wrap).
 *   3. A halving remap of counts at the ceiling keeps the bin's p (no uint16 wrap on the next hit).
 *   6. Built with -Ofast too (the firmware core's flags, -ffinite-math-only): "not measured" is a flag, so the
 *      checks hold where NaN tests would be compiled away.
 *   5. A cycle too long for S3's bins is counted (the stream's s3x).
 *   7. S3's 30 s silence reset while the tracker's cycles wander to another tempo; a shorter silence keeps the counts.
 *   8. The 2027-01-01 audit and S1's removal (plan 5.3x, 5.3bb), each with its must-fail mutant (RS_MUTANT): the silence
 *      clock counts time, S3 folds 8 beats onto one, another tempo starts the memory over.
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
};

static void frame(RhythmSignals& r, uint32_t f, bool kick) { r.onFrame(f, kick ? 1.0f : 0.0f, kick ? 20.0f : 0.0f); }

// Four-on-the-floor kicks every `period` frames from frame `base`, a cycle every `cyclePeriod`.
static void drive(RhythmSignals& r, uint32_t base, int frames, int period, int cyclePeriod) {
    for (int f = 0; f < frames; f++) {
        const uint32_t fr = base + static_cast<uint32_t>(f);
        frame(r, fr, f % period == 0);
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
    drive(r, 0, 3000, 30, 240);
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
    drive(r, 0, 165 * 20, 165, 165);
    const int nb8 = RhythmSignalsTest::nb(r);
    const float n8 = r.repN();
    r.onCycle(HitHistory(), 165 * 20, 0.0f, 20.625f);
    frame(r, 165 * 20, true);
    for (uint32_t f = 1; f <= 21; f++) frame(r, 165 * 20 + f, false);
    r.onCycle(HitHistory(), 165 * 20 + 21, 0.375f, 20.625f);
    CHECK(nb8 == 88 && RhythmSignalsTest::nb(r) == 11 && r.repN() > 4.0f * n8, "8 beats %d bins, a beat %d; repN %f then %f",
          nb8, RhythmSignalsTest::nb(r), n8, r.repN());
}

static void testUptime() {
    const uint32_t bases[3] = {0u, 1u << 25, 0xFFFFFFFFu - 3000u};
    RhythmSignals r[3];
    for (int k = 0; k < 3; k++) drive(r[k], bases[k], 6000, 30, 30);
    for (int k = 1; k < 3; k++) {
        CHECK(r[k].hasRepPred() == r[0].hasRepPred() && same(r[k].repPred(), r[0].repPred()),
              "repPred base %d: %f vs %f", k, r[k].repPred(), r[0].repPred());
        CHECK(same(r[k].repN(), r[0].repN()), "repN base %d: %f vs %f", k, r[k].repN(), r[0].repN());
        CHECK(r[k].kickEvents() == r[0].kickEvents(), "events base %d: %u vs %u", k, r[k].kickEvents(), r[0].kickEvents());
    }
    CHECK(r[0].hasRepPred() && r[0].repPred() > 0.85f, "steady repPred %f", r[0].repPred());
}

static void testRemapAtCeilingKeepsP() {
    RhythmSignals r;
    drive(r, 0, 60 * 400, 30, 60);             // a 2-beat cycle (60 frames), kicks on both beats
    const int nb = RhythmSignalsTest::nb(r);
    CHECK(nb > 0, "S3 active");
    for (int i = 0; i < nb; i++) {                    // push every bin to the ceiling, kick bins all hits
        const bool kickBin = (i == 2 || i == nb / 2 + 2);   // the seam: a kick on the accent is 2 bins in
        RhythmSignalsTest::setCounts(r, i, kickBin ? 51200 : 0, kickBin ? 0 : 51200);
    }
    drive(r, 60 * 400, 300, 30, 30);           // the period halves to 30: remap sums both halves
    CHECK(RhythmSignalsTest::p(r, 2) > 0.9f, "kick bin p after the remap and a hit: %f", RhythmSignalsTest::p(r, 2));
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
    drive(r, 0, 3000, 330, 330);              // 330-frame cycles: more than S3's bins (none is offered)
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

// The longest cycle the tracker offers (264 frames) has 136 bins and is scored; past S3's bins (320 frames) a cycle is skipped
// and counted (the stream's s3x).
static void testBinCapEdge() {
    RhythmSignals a, b;
    drive(a, 0, 264 * 12, 264, 264);
    drive(b, 0, 321 * 12, 321, 321);
    CHECK(a.s3SkippedLong() == 0 && a.hasRepPred() && RhythmSignalsTest::nb(a) == 136,
          "264 frames: skipped %u, has %d, bins %d", a.s3SkippedLong(), a.hasRepPred(), RhythmSignalsTest::nb(a));
    CHECK(b.s3SkippedLong() > 0 && !b.hasRepPred(), "321 frames: skipped %u, has %d", b.s3SkippedLong(), b.hasRepPred());
}

// S3's 30 s silence reset while the tracker's cycles wander (plan 4.7): 30-frame cycles with a kick on each, then 35 s
// (2190 frames) without kicks while the cycles run at 45, then kicks and 30-frame cycles again. The first cycle back sees
// empty counts (repN 0), the next one cycle's worth (1). 20 s of silence only freezes.
static void repNAfterSilence(uint32_t silence, float out[3]) {
    RhythmSignals r;
    drive(r, 0, 3000, 30, 30);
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

static void testS3ResetsAfterSilenceOnAnotherTempo() {
    float a[3], b[3];
    repNAfterSilence(2190, a);
    CHECK(a[1] == 0.0f && a[2] == 1.0f, "35 s of silence: repN back %f, %f (want 0, 1)", a[1], a[2]);
    repNAfterSilence(1250, b);
    CHECK(b[1] > 50.0f && b[2] > 50.0f, "20 s of silence freezes: repN back %f, %f (want the counts kept)", b[1], b[2]);
}

// Another tempo starts the memory over, a multiple or a drift of up to 4% a cycle keeps it: 30-frame cycles with a kick on
// each, then 8 cycles of another length with `kicks` evenly spaced on each.
static float repNAfterStep(float per, int kicks) {
    RhythmSignals r;
    drive(r, 0, 3000, 30, 30);
    double next = 3000.0, kick = 3000.0;
    int n = 0;
    for (uint32_t f = 3000; n < 9; f++) {
        const bool start = (double)f >= next, k = (double)f >= kick;
        frame(r, f, k);
        if (k) kick += per / kicks;
        if (start) { r.onCycle(HitHistory(), f, (float)((double)f - next), per); next += per; n++; }
    }
    return r.repN();
}
static void testAnotherTempoStartsOver() {
    CHECK(repNAfterStep(45.0f, 1) < 10.0f, "x1.5: repN %f (want a new memory)", repNAfterStep(45.0f, 1));
    CHECK(repNAfterStep(31.0f, 1) > 90.0f, "3%% longer: repN %f (want the counts kept)", repNAfterStep(31.0f, 1));
    CHECK(repNAfterStep(60.0f, 2) > 40.0f, "x2: repN %f (want the counts kept, half a bin each)", repNAfterStep(60.0f, 2));
}

// The snare score's normaliser restarts with S3's new-track reset (the review of 2026-12-07): after 35 s of silence the
// snare score has a restart pending; after 20 s (a freeze) it hasn't; RhythmSignals::reset() leaves none.
static bool snareRestartAfterSilence(uint32_t silence) {
    RhythmSignals r;
    drive(r, 0, 3000, 30, 30);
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
    // the silence's cycles eight times the 50-frame ones before it (400 frames, past S3's bins): the clock runs
    {
        RhythmSignals r;
        drive(r, 0, 3000, 50, 50);
        CHECK(r.s3Active() && !r.snare().restartPending(), "S3 active");
        for (uint32_t f = 3000; f < 3000 + 2700; f++) {
            frame(r, f, false);
            if ((f - 3000) % 400 == 0) r.onCycle(HitHistory(), f, 0.0f, 400.0f);
        }
        CHECK(r.snare().restartPending(), "43 s of silence in 400-frame cycles: the restart is pending");
    }
    RhythmSignals r;
    CHECK(!r.snare().restartPending(), "a fresh RhythmSignals has none");
}

// --- S3 on hand-placed cycles ----------------------------------------------------------------------------------------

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
        for (uint32_t f = 0; f < 400; f++) r.onFrame(f, (f % 30 == 0) ? 1.0f : 0.0f, (f % 30 == 0) ? 20.0f : 0.0f, b);
        CHECK(r.kickEvidence().decided() == 0 && r.kickEvents() > 5, "off: decided %u, events %u",
              r.kickEvidence().decided(), r.kickEvents());
        RhythmSignals r2;
        for (uint32_t f = 0; f < 400; f++) r2.onFrame(f, (f % 30 == 0) ? 1.0f : 0.0f, (f % 30 == 0) ? 20.0f : 0.0f, b);
        CHECK(r2.kickEvidence().decided() + r2.kickEvidence().abstained() + 1 >= r2.kickEvents() &&
                  r2.kickEvidence().decided() > 5,
              "on: decided %u abstained %u events %u", r2.kickEvidence().decided(), r2.kickEvidence().abstained(),
              r2.kickEvents());
    }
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

int main() {
    testUptime();
    testRemapAtCeilingKeepsP();
    testSeamKickLearnedOnceAcrossBinWidths();
    testLongCycleCounted();
    testS3SeesEveryKickOfALongCycle();
    testBinCapEdge();
    testS3ResetsAfterSilenceOnAnotherTempo();
    testSnareNormaliserRestartsWithS3sNewTrack();
    testAnotherTempoStartsOver();
    testS3SparseSlotJitterJoinsOneBin();
    testKickEvidenceLevels();
    testKickEvidenceKnownAnswers();
    testCutShortCycleLearnsHeardBins();
    testOverlapKickLearnedOnce();
    testVerifierKnownAnswers();
    testSilenceClockCountsTime();
    testS3FoldsEightBeats();
    std::printf("sizeof(RhythmSignals) %zu B, of which KickEvidence %zu B, SnareScore %zu B\n", sizeof(RhythmSignals),
                sizeof(KickEvidence), sizeof(SnareScore));
    if (failures) {
        std::printf("%d RhythmSignals check(s) failed\n", failures);
        return 1;
    }
    std::printf("all RhythmSignals checks passed\n");
    return 0;
}
