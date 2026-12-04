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
 *  10. Firmware-only choices pinned: the 32-event kick ring, the 88-bin cap's edge, lockSupport's 8 s exponential
 *      time constant, the 48-entry supervisor window (and the decision spacing it needs).
 *  11. S1's re-open reads the last two ended cycles, both scored: cycles off the lock can't re-open it.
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
    static uint16_t alpha(const RhythmSignals& r, int i) { return r.alpha_[i]; }
    static uint16_t beta(const RhythmSignals& r, int i) { return r.beta_[i]; }
    static float trustTarget(const RhythmSignals& r) { return r.trustTarget_; }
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

// The kick ring keeps the last 32 events (KICK_RING, "8 s at up to 4 a second"). A 120-frame cycle with a kick every
// 3 frames has 39 events (frame 0 can't pick: no history); when the cycle is scored only the newest 32 (frames
// 24..117) remain, so the bins of frames 3..21 learn misses. Real tracks reach 7 events a second (techno-minimal),
// where S2's 8 s kick vote covers about 4.5 s; S3's cycles stay well inside the ring.
static void testKickRingKeeps32() {
    RhythmSignals r;
    for (int f = 0; f <= 120; f++) {
        if (f % 120 == 0) r.onCycle(static_cast<uint32_t>(f), 0.0f, 120.0f);
        const bool kick = f % 3 == 0;
        r.onFrame(static_cast<uint32_t>(f), kick ? 1.0f : 0.0f, 0.0f, kick ? 20.0f : 0.0f);
    }
    CHECK(r.kickEvents() == 40, "kick events %u (frames 3..120)", r.kickEvents());
    CHECK(RhythmSignalsTest::nb(r) == 60, "bins %d", RhythmSignalsTest::nb(r));
    // frame 24 -> bin 12 (kept); frames 3, 6, 21 -> bins 2, 3, 11 (dropped by the ring); frame 117 -> bin 59 (kept)
    CHECK(RhythmSignalsTest::alpha(r, 12) == 256 && RhythmSignalsTest::alpha(r, 59) == 256, "kept kicks learned hits");
    const int dropped[3] = {2, 3, 11};
    for (int b : dropped)
        CHECK(RhythmSignalsTest::alpha(r, b) == 0 && RhythmSignalsTest::beta(r, b) == 256,
              "bin %d (a kick older than the ring's 32) learned a miss: alpha %u beta %u", b,
              RhythmSignalsTest::alpha(r, b), RhythmSignalsTest::beta(r, b));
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

// S1's window keeps 48 entries (SUP_WIN, "4.8 s of 100 ms decisions"), and S1 locks only once the window spans
// T_switch - 0.15 s (271.9 frames). With a decision every 6 frames (acfPeriodMs 100, the default) 48 entries span
// 282 frames and it locks; every 5 frames (acfPeriodMs <= 88) they span 235 and S1 never locks. acfPeriodMs is a
// persisted setting (50-500 ms): below about 90 ms S1 is silently off. Pinned here; reported, not changed.
static void testSupervisorWindowNeedsDecisionsAtLeast6FramesApart() {
    const int spacings[2] = {6, 5};
    for (int every : spacings) {
        RhythmSignals r;
        const int lag[3] = {30, 30, 30};
        const float str[3] = {0.5f, 0.5f, 0.5f};
        for (uint32_t f = 0; f < 1250; f++) {           // 20 s
            const bool kick = f % 30 == 0;
            r.onFrame(f, kick ? 1.0f : 0.0f, 0.0f, kick ? 20.0f : 0.0f);
            if (f % every == 0) r.onDecision(f, 30.0f, lag, str);
        }
        if (every == 6) CHECK(r.locked(), "decisions every 6 frames: locked %d", r.locked());
        else CHECK(!r.locked(), "decisions every 5 frames: 48 entries span 235 frames < 272, locked %d", r.locked());
    }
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

int main() {
    testUptime();
    testQuietGapCantAlias();
    testRemapAtCeilingKeepsP();
    testOffLockReportsNan();
    testLongCycleCounted();
    testTrustFallsAtOnceRisesSlowly();
    testHighBandFiresAtRealScale();
    testAgreeNeedsKickEvents();
    testKickRingKeeps32();
    testBinCapEdge();
    testLockSupportTimeConstant();
    testSupervisorWindowNeedsDecisionsAtLeast6FramesApart();
    testReopenNeedsScoredEndedCycles();
    if (failures) {
        std::printf("%d RhythmSignals check(s) failed\n", failures);
        return 1;
    }
    std::printf("all RhythmSignals checks passed\n");
    return 0;
}
