#pragma once

// The hi-hat grid (tatum) as period evidence (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.16; reported only).
//
// The tatum is the fastest regular pulse, usually hats on 8ths or 16ths. It stays regular when the kick is syncopated,
// and a beat is a small whole number of tatums. Its evidence is the chip's high band (getHighFlux(), the 2-8 kHz
// half-wave flux per bin), never a hat label. Hats are not a target (R2), and nothing is scored against them.
//
// Published basis:
// - Seppaenen, Eronen & Hiipakka 2006: a 4.1 s causal autocorrelation of band accents, beat/tatum ratios 2, 4, 6, 8.
// - Klapuri, Eronen & Astola 2006: the tatum is the fastest pulse whose multiples explain the others.
// - Gouyon 2005: ratio 3, for swung and triplet hats.
// - Dittmar et al. 2015: grid timing from the band's autocorrelation, not from picked onsets.
//
// What it computes, each from the last WINDOW frames only (causal), absent until the window is full:
//   r(L)    the window's mean-subtracted autocorrelation, normalised unbiased as the tempo refinement's: (C[L]/(n-L)) /
//           (C[0]/n). Samples are SlidingAcf's Q24, so every lag sum is exact in int64. Each lag is summed from scratch
//           when tau is asked for (at a decision), only at the lags the search reads. A running table of the 82 lags
//           would cost 656 B more for less CPU than this needs.
//   mass    a peak's height at about lag c: the larger of the two adjacent pairs holding c (each pair the sum of its two
//           lags when both are positive, else the larger). A period between two lags puts each pair of pulses on one
//           lag or the other in shares set by the fraction, so a single lag reads only part of the peak; the pair
//           reads all of it at any fraction (plan 4.16, the fractional-lag fix of 2026-12-26).
//   tau     the shortest lag in TAU_MIN..TAU_MAX where r has a local maximum whose mass reaches R_FLOOR, with harmonic
//           support: the mass at 2 tau and at 4 tau (rounded) reaches H_FLOOR. It is refined by the parabola through its
//           neighbours, then again at the largest multiple that has its own peak in TAU_MIN..TAU_MAX (integer lags
//           sample a fractional period's peak coarsely, and the error divides by the multiple).
//   ok(P)   P halved until it is at most 80 frames (a held 2-beat cycle or a bar counts as its beat's family, R5), is
//           k tau for k in {2, 3, 4, 6, 8} within 4% (cross-multiplied, as RhythmSignals::within).
//   vote    tau doubled until it is at least 20 frames: in its beat's family by construction.
// The floors were set on synthetic room noise (A9, seeds 0-4, device level), never on the reviews: each is the lowest
// multiple of 0.05 at which tau is absent on every full window of every seed (0.40; at 0.35 tau appears on up to 0.4%
// of windows). The single-lag floors (2026-12-24) were the next multiple above the largest single r (0.35); the pair
// mass reads room noise higher (0.41-0.51, its flux correlated over adjacent frames), so it is the joint test that
// keeps the noise out, not each floor alone.
//
// The one implementation (owner, 2026-12-09): C++, on both chips (plan 4.16, section 9).
// RAM: 1032 B (the Q24 ring). R6 rose to 5 KB for it (owner, 2026-12-24).

#include <math.h>
#include <stdint.h>
#include <string.h>

// Must-fail mutants (tests/unit/test_tatum.cpp, built once per mutant by CI): 0 in every real build, where each
// `TATUM_MUTANT == n` test is a constant false the compiler removes.
#ifndef TATUM_MUTANT
#define TATUM_MUTANT 0
#endif

class Tatum {
public:
    static constexpr int WINDOW = 256;            // frames: 4.096 s, Seppaenen 2006's 512 samples at 125 Hz
    static constexpr int TAU_MIN = TATUM_MUTANT == 1 ? 20 : 4;   // mutant 1: the beat range
    static constexpr int TAU_MAX = TATUM_MUTANT == 1 ? 40 : 20;  // a 16th at 187 BPM to an 8th at 94 BPM
    static constexpr int LAG_MAX = 4 * TAU_MAX + 3;  // 4 tau0 rounds to at most 82 (tau0 <= 20.5), its pair reads 83
    static constexpr float R_FLOOR = TATUM_MUTANT == 4 ? -1.0f : 0.40f;
    static constexpr float H_FLOOR = TATUM_MUTANT == 4 ? -1.0f : 0.40f;
    static constexpr float ZERO_LAG_MIN = 1e-10f;  // C[0] below this: silence or a constant (as the tempo ACF)
    static constexpr float Q_SCALE = 16777216.0f;              // 2^24, SlidingAcf's
    static constexpr float INV_Q2F = 1.0f / 281474976710656.0f;  // 2^-48
    static constexpr float FAMILY_TOL = 0.04f;    // T1's 4%, RhythmSignals::FAMILY_TOL
    static constexpr float REDUCE_MAX = 80.0f;    // the beat-lag range's top (ACF_MAX_LAG)
    static constexpr float VOTE_MIN = 20.0f;      // its bottom (ACF_MIN_LAG)

    // A measurement made elsewhere (H2's, at a decision's snapshot; plan 5.3h): have false, absent.
    struct Measured {
        bool have;
        float tau;
    };

    // One spectral frame's high flux. false: outside [0, 1], a bug upstream (the flux is a mean of positive differences
    // of compressed magnitudes). The sample is not taken, and rejected() counts it; the harness fails on any.
    bool push(float x) {
        if (!(x >= 0.0f && x <= 1.0f)) {
            rejected_++;
            return false;
        }
        ring_[head_] = static_cast<int32_t>(x * Q_SCALE + 0.5f);   // SlidingAcf::quantize
        head_ = static_cast<uint16_t>((head_ + 1) % WINDOW);
        if (count_ < WINDOW) count_++;
        return true;
    }
    uint32_t rejected() const { return rejected_; }
    bool full() const { return count_ == WINDOW; }

    // tau in frames on the window as it stands; false (tau untouched) when absent.
    bool compute(float& tau) const {
        if (!full()) return false;
        R r(*this);
        if (!(r.c0 >= ZERO_LAG_MIN)) return false;
        int lag = 0;
        for (int L = TAU_MIN; L <= TAU_MAX && !lag; L++) {
            if (isPeak(r, L) && mass(r, L) >= R_FLOOR && (TATUM_MUTANT == 5 || supported(r, parabola(r, L)))) lag = L;
        }
#if TATUM_MUTANT == 2
        // mutant 2: the largest qualifying peak instead of the shortest
        for (int L = lag + 1; lag && L <= TAU_MAX; L++)
            if (isPeak(r, L) && r.at(L) > r.at(lag) && supported(r, parabola(r, L))) lag = L;
#endif
        if (!lag) return false;
        const float tau0 = parabola(r, lag);
        // the largest multiple m of tau0 that still has its peak in the search's range
        for (int m = static_cast<int>(static_cast<float>(TAU_MAX) / tau0); m >= 2 && TATUM_MUTANT != 3; m--) {
            const int c = static_cast<int>(floorf(static_cast<float>(m) * tau0 + 0.5f));
            static const int OFF[3] = {0, -1, 1};   // the rounded multiple first, then its neighbours
            for (int j = 0; j < 3; j++) {
                const int L = c + OFF[j];
                if (L >= TAU_MIN && L <= TAU_MAX && isPeak(r, L)) {
                    tau = parabola(r, L) / static_cast<float>(m);
                    return true;
                }
            }
        }
        tau = tau0;
        return true;
    }

    // A beat of about `beat` frames (> 0; the vote) measured again at two and four beats, the lags within half the
    // window: compute()'s own refinement (the error divides by the multiple) carried past TAU_MAX. An 8th of 13.39
    // frames reads up to 2% short from lags of at most 20; over a bar that is a frame or more an epoch, and a fold at
    // that bar smears. Each step looks for the peak within REFINE_REACH lags of the last estimate's multiple and stops
    // where there is none. For Design 1's proposal only (BarCycle.h): tau, ok and the vote don't read it. The window
    // must be full.
    static constexpr int REFINE_REACH = 2;
    float refined(float beat) const {
        if (TATUM_MUTANT == 10 || !full()) return beat;   // mutant 10: the vote as it is
        const R r(*this);
        if (!(r.c0 >= ZERO_LAG_MIN)) return beat;
        for (int m = 2; m <= 4; m *= 2) {
            const int c = static_cast<int>(floorf(static_cast<float>(m) * beat + 0.5f));
            if (c + REFINE_REACH + 1 > WINDOW / 2) break;
            float v[2 * REFINE_REACH + 3];
            const int l0 = c - REFINE_REACH - 1;
            for (int i = 0; i < 2 * REFINE_REACH + 3; i++) v[i] = r.unbiased(l0 + i);
            int k = 1;
            for (int i = 2; i <= 2 * REFINE_REACH + 1; i++)
                if (v[i] > v[k]) k = i;
            if (!(v[k] > 0.0f && v[k] > v[k - 1] && v[k] >= v[k + 1])) break;
            beat = (static_cast<float>(l0 + k) + vertex(v[k - 1], v[k], v[k + 1])) / static_cast<float>(m);
        }
        return beat;
    }

    // P halved until it is at most REDUCE_MAX (exact: halving a float is exact). P > 0.
    static float reduce(float P) {
        while (P > REDUCE_MAX && TATUM_MUTANT != 6) P = P / 2.0f;
        return P;
    }
    static bool within(float x, float y) {
        return TATUM_MUTANT == 7 ? x == y : fabsf(x - y) <= FAMILY_TOL * y;
    }
    // Is the reduced period k tau for some k in {2, 3, 4, 6, 8}? tau > 0, P > 0.
    static bool ok(float P, float tau) {
        const float p = reduce(P);
        static const int K[5] = {2, 3, 4, 6, 8};
        bool any = false;
        for (int j = 0; j < 5; j++) any = any || within(p, static_cast<float>(K[j]) * tau);
        return any;
    }
    static float vote(float tau) {
        float v = tau;
        while (v < VOTE_MIN && TATUM_MUTANT != 8) v = v * 2.0f;
        return v;
    }
    // Is the reduced period in the vote's x1/x2/x4 family? tau > 0, P > 0.
    static bool inVoteFamily(float P, float tau) {
        const float a = reduce(P), b = vote(tau);
        const float hi = a > b ? a : b, lo = a > b ? b : a;
        return within(hi, lo) || within(hi, 2.0f * lo) || within(hi, 4.0f * lo);
    }

    // r(L) of the window, each lag computed once when first read (the search reads 19 lags and at most 6 more for
    // each peak's support). Host tests read it directly.
    struct R {
        explicit R(const Tatum& t) : w(t) {
            for (int i = 0; i < WINDOW; i++) S += w.sample(i);
            sOverN2 = static_cast<double>(S) / (static_cast<double>(WINDOW) * static_cast<double>(WINDOW));
            c0 = centered(0);
        }
        float at(int L) {
            if (L < 0 || L > LAG_MAX) return 0.0f;
            if (!(done[L >> 3] & (1u << (L & 7)))) {
                const float n = static_cast<float>(WINDOW);
                r[L] = (centered(L) / (n - static_cast<float>(L))) / (c0 / n);
                done[L >> 3] |= static_cast<uint8_t>(1u << (L & 7));
            }
            return r[L];
        }
        // r at any lag below the window's length, not kept (refined() reads past LAG_MAX).
        float unbiased(int L) const {
            const float n = static_cast<float>(WINDOW);
            return (centered(L) / (n - static_cast<float>(L))) / (c0 / n);
        }
        // C[L] in source units^2: SlidingAcf::centered's operations on from-scratch sums (exact in int64).
        float centered(int L) const {
            int64_t P = 0, head = 0, tail = 0;
            for (int i = L; i < WINDOW; i++) P += static_cast<int64_t>(w.sample(i)) * w.sample(i - L);
            for (int i = 0; i < L; i++) {
                head += w.sample(i);
                tail += w.sample(WINDOW - 1 - i);
            }
            const int64_t n = WINDOW;
            const int64_t ab = 2 * S - head - tail;
            const int64_t d = n * ab - (n - L) * S;
            const double c = static_cast<double>(P) - sOverN2 * static_cast<double>(d);
            return static_cast<float>(c) * INV_Q2F;
        }
        const Tatum& w;
        int64_t S = 0;
        double sOverN2 = 0.0;   // S / n^2, the window's (once, not per lag)
        float c0 = 0.0f;
        float r[LAG_MAX + 1] = {0};
        uint8_t done[(LAG_MAX + 8) / 8] = {0};
    };

    // Sample i of the window, oldest first (0 .. WINDOW - 1). The window must be full.
    // A mask, not %: head_ + i >= 0, so the same slot, without signed division's fix-up in the lag loops.
    int32_t sample(int i) const { return ring_[(head_ + i) & (WINDOW - 1)]; }
    static_assert((WINDOW & (WINDOW - 1)) == 0, "the window is a power of two (sample's mask)");

    static bool isPeak(R& r, int L) { return r.at(L) > r.at(L - 1) && r.at(L) >= r.at(L + 1); }
    // The two adjacent lags L and L + 1 together: their sum when both are positive, else the larger.
    static float pair(R& r, int L) {
        const float a = r.at(L), b = r.at(L + 1);
        return a > 0.0f && b > 0.0f ? a + b : (a > b ? a : b);
    }
    // The height of the peak at about lag c: the larger of the two pairs holding c (lags c - 1 .. c + 1, as before).
    // A pulse train whose period falls between two lags puts each pair of pulses on one lag or the other, in shares
    // set by the fraction, so one lag reads only part of the peak (16ths at 13.25 frames: 0.39 at lags 26 and 27,
    // 0.68 at 26 for 13.0) and presence swung 0-1 on the sub-frame fraction alone. The pair holds the whole peak at
    // any fraction. Mutant 9: the single largest lag (before 2026-12-26).
    static float mass(R& r, int c) {
        if (TATUM_MUTANT == 9) {
            float best = r.at(c);
            if (r.at(c - 1) > best) best = r.at(c - 1);
            if (r.at(c + 1) > best) best = r.at(c + 1);
            return best;
        }
        const float lo = pair(r, c - 1), hi = pair(r, c);
        return lo > hi ? lo : hi;
    }
    // At each multiple m in {2, 4} of tau0, the peak's height at m tau0 (rounded) reaches H_FLOOR.
    static bool supported(R& r, float tau0) {
        static const int M[2] = {2, 4};
        for (int m : M) {
            const int c = static_cast<int>(floorf(static_cast<float>(m) * tau0 + 0.5f));
            if (c < 2 || mass(r, c) < H_FLOOR) return false;
        }
        return true;
    }
    // The peak lag of the parabola through r(lag - 1), r(lag), r(lag + 1), its offset clamped to +-0.5.
    static float parabola(R& r, int lag) {
        return static_cast<float>(lag) + vertex(r.at(lag - 1), r.at(lag), r.at(lag + 1));
    }
    static float vertex(float a, float b, float c) {
        const float den = a - 2.0f * b + c;
        float delta = 0.0f;
        if (fabsf(den) > 1e-6f) {
            delta = 0.5f * (a - c) / den;
            if (delta < -0.5f) delta = -0.5f;
            if (delta > 0.5f) delta = 0.5f;
        }
        return delta;
    }

private:
    int32_t ring_[WINDOW] = {0};
    uint16_t head_ = 0;    // the slot the next sample goes to (the oldest sample once full)
    uint16_t count_ = 0;
    uint32_t rejected_ = 0;
};
