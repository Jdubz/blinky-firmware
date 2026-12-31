/**
 * 4d, the picker's pattern bias scaled by the trust Q, shaped by S3's p_b (blinky-things/audio/PatternBias.h;
 * docs/COUPLED_RHYTHM_PLAN_2026_12.md 5.3e), native C++: known answers by construction.
 *
 *   1. Today's rule (OFF, pickOnset's own): 1 at conf 0.3 (the floor is exclusive), 1 + beta conf (1 - v) above it, v
 *      clamped to 0..1.
 *   2. 4d's rule: 1 without Q and at Q = 0; 1 + beta Q (1 - v) below the cap with no floor (Q = 0.2 biases); capped at
 *      1.3 (beta 0.6, Q 1, v 0: 1.3, not 1.6); Q clamped to 0..1.
 *   3. Q read from RhythmSignals' trust, never today's conf: before Q has a value the bias is 1 whatever conf says;
 *      with Q, the bias is the rule at RhythmSignals' trust().
 *   4. p_b through RhythmSignals' S3: 64-frame cycles (32 bins of 2 frames), kicks 0, 16, 32 and 48 frames in (bins 0,
 *      8, 16, 24) for 24 cycles. The bin is lround(phase x 32) and the read the largest of it and its two neighbours:
 *      x = 0 and 8.6 (bin 9, beside 8) read a hit, 4 and 9.6 (bin 10) none, 30.6 (bin 31, beside 0 across the wrap) a
 *      hit; x = 31.7 rounds to 32, bin 0. Read at the cycle's own period within 4% (66 reads, 70 and 128 don't), and not
 *      before S3 holds a cycle.
 *   5. The shaping: Q_PB at a hit bin with v = 0 biases by beta Q (1 - p_b) (lower than Q's beta Q); with v above p_b
 *      it is Q's (never raised); Q mode reads no p_b.
 *
 * Must-fail mutants (PB_MUTANT 1-8, PatternBias.h; CI builds this file once per mutant and requires a failure):
 *   1 Q read as conf (case 3), 2 the 0.3 floor on Q (case 2), 3 no cap (case 2), 4 shaping by min (case 5), 5 p_b off
 *   its period (case 4), 6 no neighbours (case 4: 8.6), 7 the bin by floor (case 4: 9.6, 30.6), 8 Q shaped (case 5).
 *
 *   g++ -std=c++17 -O1 -I blinky-things tests/unit/test_pattern_bias.cpp -o build/test_pattern_bias
 */
#include <cmath>
#include <cstdint>
#include <cstdio>

#ifndef ARDUINO_ARCH_NRF52
#define ARDUINO_ARCH_NRF52 1   // hal/Platform.h: RhythmSignals owns the snare score; the host builds the nRF52840's
#endif
#include "audio/PatternBias.h"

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

static bool near(float a, float b) { return std::fabs(a - b) <= 1e-6f; }

using PB = PatternBias;

static void testToday() {
    CHECK(PB::today(0.3f, 0.3f, 0.0f) == 1.0f, "conf 0.3: no bias (the floor is exclusive)");
    CHECK(near(PB::today(0.3f, 0.5f, 0.2f), 1.12f), "1 + 0.3 x 0.5 x 0.8: %g", PB::today(0.3f, 0.5f, 0.2f));
    CHECK(near(PB::today(0.3f, 0.5f, -1.0f), 1.15f), "v clamped to 0");
    CHECK(PB::today(0.3f, 0.5f, 2.0f) == 1.0f, "v clamped to 1");
}

static void testTrusted() {
    CHECK(PB::trusted(0.3f, false, 0.9f, 0.0f) == 1.0f, "no Q: no bias");
    CHECK(PB::trusted(0.3f, true, 0.0f, 0.0f) == 1.0f, "Q = 0: the flat prior, no bias");
    CHECK(near(PB::trusted(0.3f, true, 0.2f, 0.0f), 1.06f), "Q 0.2 biases (no floor): %g", PB::trusted(0.3f, true, 0.2f, 0.0f));
    CHECK(near(PB::trusted(0.3f, true, 1.0f, 0.0f), 1.3f), "Q 1, v 0: 1.3");
    CHECK(near(PB::trusted(0.3f, true, 0.5f, 0.2f), 1.12f), "1 + 0.3 x 0.5 x 0.8");
    CHECK(near(PB::trusted(0.6f, true, 1.0f, 0.0f), 1.3f), "beta 0.6, Q 1, v 0: capped at 1.3, got %g",
          PB::trusted(0.6f, true, 1.0f, 0.0f));
    CHECK(near(PB::trusted(0.6f, true, 0.4f, 0.5f), 1.12f), "beta 0.6 below the cap: 1 + 0.6 x 0.4 x 0.5");
    CHECK(near(PB::trusted(0.3f, true, 1.5f, 0.0f), 1.3f), "Q clamped to 1");
}

// 64-frame cycles, kicks at 0, 16, 32, 48 frames in, for `cycles` cycles (S1 locked at 64 by decisions).
static void drive(RhythmSignals& r, int cycles) {
    static float a[PatternLockSignal::MAX_BINS], b[PatternLockSignal::MAX_BINS];
    const int lag[3] = {64, 64, 64};
    const float str[3] = {0.5f, 0.5f, 0.5f};
    for (uint32_t f = 0; f < (uint32_t)(cycles * 64 + 1); f++) {
        const bool kick = f % 16 == 0;
        r.onFrame(f, kick ? 1.0f : 0.0f, 0.0f, kick ? 20.0f : 0.0f);
        if (f % 6 == 0) r.onDecision(f, 64.0f, lag, str);
        if (f % 64 == 0) r.onCycle(HitHistory(), f, 0.0f, 64.0f, a, b);
    }
}

static void testTrustRead() {
    static RhythmSignals fresh;
    fresh.reset();
    PB::Inputs in;
    CHECK(!fresh.hasTrust(), "a fresh RhythmSignals has no Q");
    const float b0 = PB::multiplier(PB::Q, 0.3f, fresh, 0.9f, 0.0f, 0.0f, 64.0f, in);
    CHECK(b0 == 1.0f && !in.haveQ, "no Q: no bias whatever conf says (got %g)", b0);
    static RhythmSignals r;
    r.reset();
    drive(r, 24);
    CHECK(r.hasTrust() && r.trust() > 0.05f && std::fabs(r.trust() - 0.4f) > 0.1f, "the drive gives Q a value away from conf 0.4 (%g)", r.trust());
    const float b1 = PB::multiplier(PB::Q, 0.3f, r, 0.4f, 0.0f, 0.5f, 64.0f, in);
    CHECK(in.haveQ && in.q == r.trust(), "Q is RhythmSignals' trust (%g, %g)", in.q, r.trust());
    CHECK(near(b1, PB::trusted(0.3f, true, r.trust(), 0.0f)), "the bias at Q, not conf 0.4: %g", b1);
    CHECK(!in.havePb, "Q mode reads no p_b");
}

static void testS3() {
    static RhythmSignals fresh;
    fresh.reset();
    float p = -1.0f;
    CHECK(!PB::s3HitAt(fresh, 0.0f, 64.0f, p), "no S3 cycle: no p_b");
    static RhythmSignals r;
    r.reset();
    drive(r, 24);
    CHECK(r.s3Active() && r.s3Bins() == 32 && r.s3Cycle() == 64.0f, "S3 at 64 frames, 32 bins (%d, %g)", r.s3Bins(),
          r.s3Cycle());
    const float hit = r.s3P(8), none = r.s3P(10);
    CHECK(hit > 0.9f && none < 0.1f, "S3 learned the hits (bin 8 %g, bin 10 %g)", hit, none);
    auto at = [&](float x, float period, float& out) { return PB::s3HitAt(r, x / 32.0f, period, out); };
    CHECK(at(0.0f, 64.0f, p) && p > 0.9f, "x = 0: bin 0, a hit (%g)", p);
    CHECK(at(8.6f, 64.0f, p) && p == r.s3P(8), "x = 8.6: bin 9, its neighbour 8's hit (%g)", p);
    CHECK(at(4.0f, 64.0f, p) && p < 0.1f, "x = 4: no hit (%g)", p);
    CHECK(at(9.6f, 64.0f, p) && p < 0.1f, "x = 9.6: bin 10, no hit beside it (%g)", p);
    CHECK(at(30.6f, 64.0f, p) && p == r.s3P(0), "x = 30.6: bin 31, beside bin 0 across the wrap (%g)", p);
    CHECK(at(31.7f, 64.0f, p) && p == r.s3P(0), "x = 31.7: rounds to 32, bin 0 (%g)", p);
    CHECK(at(0.0f, 66.0f, p), "66 frames: within 4%%, read");
    CHECK(!at(0.0f, 70.0f, p), "70 frames: another cycle, not read");
    CHECK(!at(0.0f, 128.0f, p), "128 frames (x2): S3's bins index another cycle, not read");
}

static void testShaping() {
    static RhythmSignals r;
    r.reset();
    drive(r, 24);
    const float q = r.trust();
    PB::Inputs in;
    const float pb0 = r.s3P(0);
    const float shaped = PB::multiplier(PB::Q_PB, 0.3f, r, 0.9f, 0.0f, 0.0f, 64.0f, in);
    CHECK(in.havePb && in.pb == pb0, "Q_PB reads p_b at the phase");
    CHECK(near(shaped, 1.0f + 0.3f * q * (1.0f - pb0)), "at a hit, v 0: 1 + beta Q (1 - p_b) = %g, got %g",
          1.0f + 0.3f * q * (1.0f - pb0), shaped);
    const float qOnly = PB::multiplier(PB::Q, 0.3f, r, 0.9f, 0.0f, 0.0f, 64.0f, in);
    CHECK(!in.havePb && near(qOnly, 1.0f + 0.3f * q), "Q mode at the same inputs: 1 + beta Q (%g)", qOnly);
    CHECK(shaped < qOnly, "p_b lowered the bias at a predicted kick");
    const float noHit = PB::multiplier(PB::Q_PB, 0.3f, r, 0.9f, 0.6f, 4.0f / 32.0f, 64.0f, in);
    CHECK(in.havePb && near(noHit, 1.0f + 0.3f * q * 0.4f), "v above p_b: v kept (never raised), got %g", noHit);
}

int main() {
    testToday();
    testTrusted();
    testTrustRead();
    testS3();
    testShaping();
    if (failures) {
        std::printf("%d check(s) FAILED\n", failures);
        return 1;
    }
    std::printf("test_pattern_bias: all checks passed\n");
    return 0;
}
