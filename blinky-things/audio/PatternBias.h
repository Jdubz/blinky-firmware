#pragma once
// 4d: the picker's pattern bias scaled by the trust Q, shaped by S3's p_b (docs/COUPLED_RHYTHM_PLAN_2026_12.md 5.3e).
// A host switch first (mode(), a function-local static as S1Cycle::mode(): nothing on the chips sets it, so they run
// OFF and pick as before); a chip setting only if the host screen passes.
//
// Today (OFF, AudioTracker::pickOnset's own code, unchanged): the picker's delta x (1 + beta conf (1 - v)) above conf
// 0.3, with conf the PLP confidence (ACF strength x signal presence x NN agreement, smoothed), v the bass-flux fold's
// pattern at the current phase (0..1) and beta onsetPatternBias (0.3). conf measures periodicity, not whether the
// pattern holds: D2 (plan 4.2) found the bias active where the pattern is wrong (dnb-liquid 92% of the time, 68% of
// those windows wrong), and Vogl et al. (ISMIR 2017) that beat-informed drum gains vanish when the beat is poor.
//
// 4d, the rule (plan 5.3e has the derivation and sources):
//   Q (1)     bias = 1 + min(beta Q (1 - v), CAP). Q is RhythmSignals' trust, the min of two monotone maps fitted as
//             P(the next cycle's kicks are predicted) (plan 4.11): a probability that the pattern holds, so it is the
//             weight of an epsilon-contaminated prior (Berger 1985), pi = Q pi_pattern + (1 - Q) pi_flat, whose shift
//             of the picker's threshold is, to first order, linear in Q and in the pattern's deficit (1 - v): today's
//             form with Q in place of conf. No 0.3 floor (Q is calibrated: Q = 0 is the flat prior); no Q yet: no
//             bias.
//   Q_PB (2)  Q, with v replaced by max(v, p_b): p_b S3's kick posterior at the current phase (the bin S3 would learn
//             a kick here into, lround(phase x nb), the last half bin wrapping to bin 0, and its two neighbours, the
//             largest: repPred's ic reads a kept hit the same way), read only while S3 holds a cycle of this period
//             (within 4%, RhythmSignals::ratioOne; its bins index another cycle otherwise). One-sided: S3 only lowers
//             the bias where it expects a kick (recall), never raises it. S3's counts come from the un-biased kick
//             events (loop L4, plan 5.4: open).
//   The bound is the override ("a strong onset overrides", plan phase 4's 4d): with the threshold mean + delta x bias,
//   an ODF value at least (1 + CAP) delta above the local mean passes wherever it falls, whatever Q and the pattern
//   say. CAP is today's largest bias at the default (onsetPatternBias 0.3 at conf 1), so no onset today's strongest
//   bias passes is ever refused; with beta above 0.3 (a tuning row) the cap binds.
//
// Must-fail mutants (PB_MUTANT, tests/unit/test_pattern_bias.cpp; 0 in every real build): 1 Q modes read conf, 2
// today's 0.3 floor applied to Q, 3 no cap, 4 p_b shaping by min (raising the bias), 5 p_b read off its period (no 4%
// check), 6 p_b at its bin only (no neighbours), 7 p_b's bin by floor (half a bin late), 8 Q mode shaped by p_b.
//
// C++11 (the nRF52840 core's gnu++11); no NaN (-Ofast): "none" is a flag.

#include <math.h>
#include <stdint.h>

#include "RhythmSignals.h"

#ifndef PB_MUTANT
#define PB_MUTANT 0
#endif

class PatternBias {
public:
    enum Mode : uint8_t { OFF = 0, Q = 1, Q_PB = 2, MODES = 3 };
    static constexpr float CONF_MIN = 0.3f;   // today's gate (OFF): above 30% PLP confidence
    static constexpr float CAP = 0.3f;        // 4d's bound and override: the threshold at most mean + 1.3 delta

    // The host switch (a function-local static: no class grows; the chips run OFF).
    static Mode& mode() {
        static Mode m = OFF;
        return m;
    }

    // What one frame's bias read (the harness's invariants and summary).
    struct Inputs {
        float conf = 0.0f;   // today's PLP confidence
        float v = 0.0f;      // the fold's pattern at the phase, clamped to 0..1
        float q = 0.0f;      // Q (haveQ)
        float pb = 0.0f;     // S3's p_b (havePb)
        bool haveQ = false;
        bool havePb = false;
    };

    static float clamp01(float x) { return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x); }

    // Today's multiplier (OFF), as pickOnset computes it: the reference the screen and the tests compare against.
    static float today(float beta, float conf, float v) {
        if (!(conf > CONF_MIN)) return 1.0f;
        return 1.0f + beta * conf * (1.0f - clamp01(v));
    }

    // 4d's multiplier from its inputs (v the pattern value, already shaped under Q_PB).
    static float trusted(float beta, bool haveQ, float q, float v) {
        if (!haveQ) return 1.0f;
        if (PB_MUTANT == 2 && !(q > CONF_MIN)) return 1.0f;
        float s = beta * clamp01(q) * (1.0f - clamp01(v));
        if (PB_MUTANT != 3 && s > CAP) s = CAP;
        return 1.0f + s;
    }

    // S3's p_b at `phase` (0..1) of a cycle of periodF frames: false while S3 holds no cycle of this period.
    static bool s3HitAt(const RhythmSignals& rs, float phase, float periodF, float& p) {
        const int nb = rs.s3Bins();
        if (!rs.s3Active() || nb <= 0 || !(periodF > 0.0f) || !(rs.s3Cycle() > 0.0f)) return false;
        if (PB_MUTANT != 5 && !RhythmSignals::ratioOne(periodF, rs.s3Cycle())) return false;
        const float x = clamp01(phase) * static_cast<float>(nb);
        int b = PB_MUTANT == 7 ? static_cast<int>(x) : static_cast<int>(lroundf(x));
        if (b >= nb) b -= nb;   // the last half bin is bin 0's
        float best = rs.s3P(b);
        if (PB_MUTANT != 6) {
            const float lo = rs.s3P((b + nb - 1) % nb), hi = rs.s3P((b + 1) % nb);
            if (lo > best) best = lo;
            if (hi > best) best = hi;
        }
        p = best;
        return true;
    }

    // One frame's multiplier under m (Q or Q_PB; OFF is pickOnset's own code). in: what it read.
    static float multiplier(Mode m, float beta, const RhythmSignals& rs, float conf, float v, float phase,
                            float periodF, Inputs& in) {
        in = Inputs();
        in.conf = conf;
        in.v = clamp01(v);
        in.haveQ = rs.hasTrust();
        in.q = in.haveQ ? rs.trust() : 0.0f;
        if (PB_MUTANT == 1) {
            in.haveQ = true;
            in.q = conf;
        }
        float shaped = in.v;
        if (m == Q_PB || (PB_MUTANT == 8 && m == Q)) {
            in.havePb = s3HitAt(rs, phase, periodF, in.pb);
            if (in.havePb) {
                if (PB_MUTANT == 4) shaped = in.pb < shaped ? in.pb : shaped;
                else shaped = in.pb > shaped ? in.pb : shaped;
            }
        }
        return trusted(beta, in.haveQ, in.q, shaped);
    }

#if defined(BLINKY_HOST_HARNESS) || defined(BLINKY_RS_UNIT_TEST)
    // Host only (the harness's invariants and its [PATTERN-BIAS] summary): every frame's bias, any mode (OFF: today's,
    // with in.conf and in.v only), with the signals it was read from.
    static inline void (*hook)(Mode m, float beta, const Inputs& in, float phase, float periodF, float bias,
                               const RhythmSignals& rs) = nullptr;
#endif
};
