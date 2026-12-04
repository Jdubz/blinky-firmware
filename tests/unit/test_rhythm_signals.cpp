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
 *   8. Agreement needs kick events in the last 2 s, like S1's decisions (undefined on room noise).
 *   7. The high-band picker fires at the scale of its real input (getHighFlux, a per-bin mean: peaks of 0.003-0.02
 *      on the reviews). Until 2026-12-03 HIGH_DELTA was the kick delta (0.02) and it never fired on the chip.
 *
 * Compile and run (CI: pr-validation.yml, "Tracker Harness"):
 *   g++ -std=c++17 -O1 -I blinky-things tests/unit/test_rhythm_signals.cpp -o build/test_rhythm_signals
 */
#include <cmath>
#include <cstdint>
#include <cstdio>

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
};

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
    // a peaked pattern again: Q rises with a 2 s time constant, not at once
    float peak[30] = {0};
    peak[0] = 1.0f;
    r.onPattern(peak, 30);
    for (int f = 0; f < 125; f++) r.onFrame(3001 + f, 0.0f, 0.0f, 0.0f);   // 2 s
    const float target = r.trust();
    CHECK(target > 0.0f && target < high, "Q 2 s into the rise %f (from 0 toward %f)", target, high);
}

// A snare every 30 frames on a quiet high band, at real scale: the median reviewed track's 99th-percentile
// getHighFlux is 0.006 and its median 0.0001 (snare stage A). Music is present (SuperFlux onsets with each snare).
static void testHighBandFiresAtRealScale() {
    RhythmSignals r;
    const float base = 0.0001f, snare = 0.006f;
    const int period = 30, n = 40;
    for (int f = 0; f < period * n; f++) {
        const bool hit = f % period == period - 1;
        r.onFrame(static_cast<uint32_t>(f), 0.0f, hit ? snare : base, hit ? 20.0f : 0.0f);
    }
    CHECK(r.highEvents() == static_cast<uint32_t>(n), "high-band events at real scale: %u of %d snares",
          r.highEvents(), n);
    CHECK(r.kickEvents() == 0, "no kick events without bass flux: %u", r.kickEvents());
    // A steady band (no transient) gives none.
    RhythmSignals q;
    for (int f = 0; f < period * n; f++) q.onFrame(static_cast<uint32_t>(f), 0.0f, snare, f % period == 0 ? 20.0f : 0.0f);
    CHECK(q.highEvents() == 0, "high-band events on a steady band: %u", q.highEvents());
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

int main() {
    testUptime();
    testQuietGapCantAlias();
    testRemapAtCeilingKeepsP();
    testOffLockReportsNan();
    testLongCycleCounted();
    testTrustFallsAtOnceRisesSlowly();
    testHighBandFiresAtRealScale();
    testAgreeNeedsKickEvents();
    if (failures) {
        std::printf("%d RhythmSignals check(s) failed\n", failures);
        return 1;
    }
    std::printf("all RhythmSignals checks passed\n");
    return 0;
}
