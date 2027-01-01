#pragma once

// The hi-hat grid (tatum) as period evidence (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.16; reported, and read by the period
// choice when tatumperiod is on).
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
//           (C[0]/n). The lag products are kept as a running table (SlidingAcf's scheme: a new sample adds its products,
//           the one leaving takes its own out), exact in integers, so it never drifts. Samples are 16 bits: 256 products
//           of two fit 40 bits, whatever comes in, so a lag is a uint32 and a byte above it. (12 bits would fit a
//           uint32, but the real high flux is weak: its rounding turned tau on or off at 2% of the decisions.)
//           Until 2026-12-29 the samples were Q24 and each lag was summed from scratch at every decision: about 1 ms
//           in one frame of the nRF52840, 0.16-0.23 ms a frame on average.
//   mass    a peak's height at about lag c: the larger of the two adjacent pairs holding c (each pair the sum of its two
//           lags when both are positive, else the larger). A period between two lags puts each pair of pulses on one
//           lag or the other in shares set by the fraction, so a single lag reads only part of the peak; the pair
//           reads all of it at any fraction (plan 4.16, the fractional-lag fix of 2026-12-26).
//   tau     the shortest lag in TAU_MIN..TAU_MAX where r has a local maximum whose mass reaches R_FLOOR, with harmonic
//           support: the mass at 2 tau and at 4 tau (rounded) reaches H_FLOOR. And the strongest repeat in the beat range
//           must be a whole number of taus (explains(), 2027-01-01). It is refined by the parabola through its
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
// RAM: 944 B (the ring 512, the table 420). R6 rose to 5 KB for it (owner, 2026-12-24).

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
    static constexpr float Q_SCALE = 65535.0f;    // 16 bits
    static_assert(static_cast<uint64_t>(WINDOW) * 65535u * 65535u < (1ull << 40), "a lag's products fit the table");
    static_assert(LAG_MAX < WINDOW, "the table's lags are inside the window");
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
        const uint32_t q = static_cast<uint32_t>(x * Q_SCALE + 0.5f);
        const uint32_t old = TATUM_MUTANT == 10 ? 0u : ring_[head_];   // leaving (0 until the window fills); mutant 10: it stays
        ring_[head_] = static_cast<uint16_t>(q);
        sum_ += q - old;
        move(0, q * q, old * old);
        for (int L = 1; L <= LAG_MAX; L++)
            move(L, q * ring_[(head_ - L) & (WINDOW - 1)], old * ring_[(head_ + L) & (WINDOW - 1)]);
        head_ = static_cast<uint16_t>((head_ + 1) % WINDOW);
        if (count_ < WINDOW) count_++;
        return true;
    }
    uint32_t rejected() const { return rejected_; }
    bool full() const { return count_ == WINDOW; }

    // tau in frames on the window as it stands; false when absent (tau then means nothing).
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
                    return TATUM_MUTANT == 11 || explains(r, tau);
                }
            }
        }
        tau = tau0;
        return TATUM_MUTANT == 11 || explains(r, tau);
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
        explicit R(const Tatum& t) : w(t) { c0 = centered(0); }
        float at(int L) {
            if (L < 0 || L > LAG_MAX) return 0.0f;
            if (!(done[L >> 3] & (1u << (L & 7)))) {
                const float n = static_cast<float>(WINDOW);
                r[L] = (centered(L) / (n - static_cast<float>(L))) / (c0 / n);
                done[L >> 3] |= static_cast<uint8_t>(1u << (L & 7));
            }
            return r[L];
        }
        // C[L] = sum (x_i - mu)(x_{i+L} - mu) in source units^2, for L <= LAG_MAX.
        float centered(int L) { return centered(w.lag(L), L); }
        // From the lag's products P: n^2 C = n^2 P - S (n (A + B) - (n - L) S), S the window's sum, A and B its sums
        // without the last and without the first L samples. Every term is below 2^58: exact in int64.
        float centered(int64_t P, int L) {
            // head + tail, the sums of the first and the last L samples, walked from the last lag read
            for (; endsAt < L; endsAt++) ends += w.sample(endsAt) + w.sample(WINDOW - 1 - endsAt);
            for (; endsAt > L; endsAt--) ends -= w.sample(endsAt - 1) + w.sample(WINDOW - endsAt);
            const int64_t n = WINDOW, S = w.sum_;
            const int64_t d = n * (2 * S - ends) - (n - L) * S;
            return static_cast<float>(n * n * P - S * d) * INV_N2Q2;
        }
        static constexpr float INV_N2Q2 = 1.0f / (static_cast<float>(WINDOW) * WINDOW * Q_SCALE * Q_SCALE);
        const Tatum& w;
        int64_t ends = 0;
        int endsAt = 0;
        float c0 = 0.0f;
        float r[LAG_MAX + 1] = {0};
        uint8_t done[(LAG_MAX + 8) / 8] = {0};
    };

    // Sample i of the window, oldest first (0 .. WINDOW - 1). The window must be full.
    // A mask, not %: head_ + i >= 0, so the same slot, without signed division's fix-up in the lag loops.
    uint32_t sample(int i) const { return ring_[(head_ + i) & (WINDOW - 1)]; }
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
    // The tatum is the pulse whose multiples explain the others (Klapuri 2006): the strongest repeat in the beat range
    // is a whole number of taus, within a frame or 4%. Hats on every third 16th (3-3-2 patterns) pass the support test at 2 and
    // 4 taus while the beat, 4/3 of one, repeats more strongly: that tau is not the grid, and its vote refused the true
    // beat (2027-01-01: 15% of the time on trap, 8% on machine-drum).
    static bool explains(R& r, float tau) {
        int top = 0;
        float best = 0.0f;
        for (int L = static_cast<int>(VOTE_MIN); L <= static_cast<int>(REDUCE_MAX); L++)
            if (isPeak(r, L) && mass(r, L) > best) best = mass(r, L), top = L;
        if (!top) return true;
        const float at = parabola(r, top), k = floorf(at / tau + 0.5f);
        const float off = fabsf(at - k * tau);
        return off <= 1.0f || off <= FAMILY_TOL * at;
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
    // One lag's product comes in and one goes out. Products of two 16-bit samples fit a uint32.
    void move(int L, uint32_t in, uint32_t out) {
        const int64_t v = lag(L) + in - out;
        lag_[L] = static_cast<uint32_t>(v);
        lagTop_[L] = static_cast<uint8_t>(v >> 32);
    }
    int64_t lag(int L) const { return static_cast<int64_t>(static_cast<uint64_t>(lagTop_[L]) << 32 | lag_[L]); }

    uint32_t lag_[LAG_MAX + 1] = {0};   // the window's lag products, sum of q_i q_{i+L}: bits 0 to 31
    uint8_t lagTop_[LAG_MAX + 1] = {0};   // bits 32 to 39 of each
    uint32_t sum_ = 0;                  // and its samples' sum
    uint16_t ring_[WINDOW] = {0};
    uint16_t head_ = 0;    // the slot the next sample goes to (the oldest sample once full)
    uint16_t count_ = 0;
    uint32_t rejected_ = 0;
};
