#pragma once
// Two-cycle pattern memory, form (b): a pattern-sequence table (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.18), reported
// only. Owned by RhythmSignals and driven from S3's scoreCycle with S3's own per-cycle kick hits (un-biased kick
// events, R3), so it follows S3's cycle, lock, remap, reset and silence clock.
//
// The patterns it indexes are formed here, not taken from AudioTracker's slot cache. The slot cache holds 16-bin
// digests of the PLP fold (a recency-weighted average over up to 12 epochs, re-seeded from templates and written back
// into the fold), checked every 4 cycles behind confidence gates: it says which section the fold is in, not what each
// cycle held, so it can't tell an A cycle from a B cycle that alternate. Instead each cycle S3 scores is clustered
// online into at most K = 4 stored patterns, as M1's PS (tests/tracker/ceiling_study.py, BarSequence; Dixon 2004's
// k = 4): a cycle joins the stored pattern whose predicted hits (circular local maxima of p at or above 0.4) it
// matches best (F at +-1 bin, one to one); it founds a new one when that F is below 0.8 and fewer than K are stored.
// Each stored pattern keeps Beta counts per bin as S3 (Jeffreys prior, S3's +-1-bin snap before learning), and a
// K x K table counts which stored pattern followed which. The prediction for the next cycle is the mixture
// sum_j w_j p_j, w the table's row of the last cycle's pattern with a Jeffreys 0.5 per cell over the patterns stored.
//
// Storage (uint16 Q8, as S3): every learned cycle adds one count to each bin of its pattern, a hit or a miss, so a
// pattern's alpha + beta is the same in every bin: only alpha per bin and one n per pattern are kept (beta = n -
// alpha). That halves the patterns' RAM against alpha and beta per bin (704 B, not 1408 B).
//
// S3's rules, applied to the patterns and the table:
//   count ceiling   a pattern's n above 200 halves its counts (p kept); a table row above 200 halves the row.
//   remap           within the family the patterns follow S3's exact remap (a longer cycle tiles the counts / k, a
//                   shorter one sums k slices); the table restarts, since its transitions were between cycles of the
//                   old length, which no longer exist.
//   reset           whenever S3's counts reset (cross-family, the 30 s silence, (re)activation).
//   freeze          a frozen cycle (2-30 s without kicks) is not learned and the chain is kept (BarSequence's rule).
//   off the lock    a cycle S3 doesn't score breaks the chain: the next learned cycle has no predecessor.
//   novelty         S3's partial reset (x0.25) is not applied: a section change founds or switches stored patterns.

#include <math.h>
#include <stdint.h>
#include <string.h>

class PatternSequence {
    friend struct RhythmSignalsTest;

public:
    static constexpr int K = 4;                       // stored patterns (Dixon's k)
    static constexpr int MAX_BINS = 88;               // S3's bin cap (RhythmSignals::MAX_BINS)
    static constexpr uint32_t CEIL_Q8 = 200 * 256;    // S3's count ceiling, for a pattern's n and a table row
    // The choice (plan 4.18): the table only when its summed repPred is above S3's by more than this. Not a preference:
    // with one stored pattern the table's prediction is S3's own, and the two sums differ only by float rounding.
    static constexpr float CHOICE_TIE = 1e-3f;
    // A predicted hit: p >= 0.4 (M1's PEAK_MIN), tested exactly in integers: (a + 0.5) / (n + 1) >= 2/5.
    // A cycle founds a new pattern when its F against every stored one is below 0.8 (M1's PS_SIM_NEW): 5 F < 4.

    void reset() {
        memset(alpha_, 0, sizeof(alpha_));
        memset(n_, 0, sizeof(n_));
        memset(table_, 0, sizeof(table_));
        k_ = 0;
        prev_ = -1;
    }
    void breakChain() { prev_ = -1; }

    int stored() const { return k_; }
    int last() const { return prev_; }
    bool canPredict() const { return prev_ >= 0 && k_ > 0; }

    // p of stored pattern j at bin i.
    float p(int j, int i) const { return (alpha_[j][i] / 256.0f + 0.5f) / (n_[j] / 256.0f + 1.0f); }

    // The table's next-pattern probabilities after pattern `from` (row with 0.5 per cell over the stored patterns).
    void row(int from, float* w) const {
        uint32_t s = 0;
        for (int j = 0; j < k_; j++) s += table_[from][j];
        const float den = s / 256.0f + 0.5f * k_;
        for (int j = 0; j < k_; j++) w[j] = (table_[from][j] / 256.0f + 0.5f) / den;
    }

    // Pattern weights h cycles ahead of the last learned cycle (h = 1: the next cycle): the row of the last pattern
    // stepped through the table h - 1 more times. False when there is no last cycle.
    bool weights(int h, float* w) const {
        if (!canPredict() || h < 1) return false;
        row(prev_, w);
        for (int step = 1; step < h; step++) {
            float nw[K] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int j = 0; j < k_; j++) {
                float r[K] = {0.0f, 0.0f, 0.0f, 0.0f};
                row(j, r);
                for (int l = 0; l < k_; l++) nw[l] += w[j] * r[l];
            }
            for (int j = 0; j < k_; j++) w[j] = nw[j];
        }
        return true;
    }

    // The mixture's p at bin i under weights w.
    float mix(const float* w, int i) const {
        float s = 0.0f;
        for (int j = 0; j < k_; j++) s += w[j] * p(j, i);
        return s;
    }

    // repPred of this cycle's hits under the h = 1 mixture: S3's information content with the same +-1-bin tolerance,
    // missed expected hits counted, against the same base-rate IC0 (r from S3's counts), so it compares with repPred
    // directly. False with no prediction or ic0 <= 0.
    bool score(const bool* hits, int nb, float r, float& out) const {
        float w[K] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (!weights(1, w)) return false;
        float ic = 0.0f, ic0 = 0.0f;
        for (int i = 0; i < nb; i++) {
            const int ip = (i + nb - 1) % nb, in = (i + 1) % nb;
            const bool covered = hits[i] || hits[ip] || hits[in];
            const float pi = mix(w, i);
            if (hits[i]) {
                float q = pi;
                const float a = mix(w, ip), b = mix(w, in);
                if (a > q) q = a;
                if (b > q) q = b;
                ic -= log2f(q);
                ic0 -= log2f(r);
            } else if (!covered) {
                ic -= log2f(1.0f - pi);
                ic0 -= log2f(1.0f - r);
            }
        }
        if (!(ic0 > 0.0f)) return false;
        out = 1.0f - ic / ic0;
        return true;
    }

    // Learn one cycle's hits (nb bins); returns the stored pattern it joined.
    int learn(const bool* hits, int nb) {
        const int j = assign(hits, nb);
        if (j == k_) {   // found a new pattern (counts already 0 since the last reset)
            memset(alpha_[j], 0, sizeof(alpha_[j]));
            n_[j] = 0;
            k_++;
        }
        // S3's snap against this pattern's p: a hit one bin off a bin that expects it (p > 0.5, more than here, not
        // itself hit) moves there.
        bool learnBin[MAX_BINS];
        for (int i = 0; i < nb; i++) learnBin[i] = hits[i];
        for (int i = 0; i < nb; i++) {
            if (!hits[i]) continue;
            int best = i;
            float pb = p(j, i);
            const int nbrs[2] = {(i + nb - 1) % nb, (i + 1) % nb};
            for (int t = 0; t < 2; t++) {
                const int q = nbrs[t];
                const float pq = p(j, q);
                if (!hits[q] && !learnBin[q] && pq > 0.5f && pq > pb) { best = q; pb = pq; }
            }
            if (best != i) { learnBin[i] = false; learnBin[best] = true; }
        }
        for (int i = 0; i < nb; i++) if (learnBin[i]) alpha_[j][i] += 256;
        n_[j] += 256;
        if (n_[j] > CEIL_Q8) {   // the ceiling: alpha + beta is n in every bin, so every bin halves at once
            for (int i = 0; i < nb; i++) alpha_[j][i] /= 2;
            n_[j] /= 2;
        }
        if (prev_ >= 0) {
            table_[prev_][j] += 256;
            uint32_t s = 0;
            for (int l = 0; l < K; l++) s += table_[prev_][l];
            if (s > CEIL_Q8) for (int l = 0; l < K; l++) table_[prev_][l] /= 2;
        }
        prev_ = (int8_t)j;
        return j;
    }

    // S3's exact remap of the stored patterns from nb bins to nb * k (longer, tiles / k) or nb / k (shorter, sums);
    // the table and the chain restart. The caller has checked the new bin count (S3's s3Remap).
    void remap(int nb, int k, bool longer) {
        for (int j = 0; j < k_; j++) {
            if (longer) {
                for (int i = nb * k - 1; i >= 0; i--) alpha_[j][i] = alpha_[j][i % nb] / k;
                n_[j] /= k;
            } else {
                // Each new bin sums the k old bins it folds; then S3's ceiling (while a + b > ceil, halve both), which
                // with one n per pattern is the same number of halvings in every bin, known before the sums.
                const int nn = nb / k;
                uint32_t n = (uint32_t)n_[j] * k;
                int halvings = 0;
                while (n > CEIL_Q8) { n /= 2; halvings++; }
                for (int i = 0; i < nn; i++) {   // reads bins i + t nn (t >= 1: never written here) before writing i
                    uint32_t a = 0;
                    for (int t = 0; t < k; t++) a += alpha_[j][i + t * nn];
                    alpha_[j][i] = (uint16_t)(a >> halvings);
                }
                n_[j] = (uint16_t)n;
            }
        }
        memset(table_, 0, sizeof(table_));
        prev_ = -1;
    }

private:
    // The stored pattern a cycle joins (k_ = found a new one).
    int assign(const bool* hits, int nb) const {
        if (k_ == 0) return 0;
        int best = 0, bestM = -1, bestD = 1;   // F = 2m / d, compared exactly as fractions
        for (int j = 0; j < k_; j++) {
            int m, d;
            binF(hits, j, nb, m, d);
            // F_j > F_best  <=>  2 m d_best > 2 m_best d  (first maximum on ties, as numpy's argmax)
            if (bestM < 0 || (int32_t)m * bestD > (int32_t)bestM * d) { best = j; bestM = m; bestD = d; }
        }
        // F < 0.8 <=> 2m/d < 4/5 <=> 10 m < 4 d; both empty is F = 1
        const bool below = bestD > 0 && 10 * bestM < 4 * bestD;
        return (below && k_ < K) ? k_ : best;
    }

    // Stored pattern j's predicted hit at bin i: a circular local maximum (>= left, > right) with p >= 0.4. Within a
    // pattern every bin has the same n, so p orders as alpha does and the comparisons are exact integers.
    bool predicted(int j, int i, int nb) const {
        const uint16_t a = alpha_[j][i], l = alpha_[j][(i + nb - 1) % nb], r = alpha_[j][(i + 1) % nb];
        // (a + 0.5) / (n + 1) >= 2/5  <=>  5 (a + 128) >= 2 (n + 256), in Q8
        return a >= l && a > r && 5u * ((uint32_t)a + 128u) >= 2u * ((uint32_t)n_[j] + 256u);
    }

    // F between the hits and pattern j's predicted hits at +-1 bin (circular), one to one, each hit trying its own bin,
    // then the one below, then the one above: F = 2m / d with d = hits + predictions (d = 0: both empty, F = 1).
    void binF(const bool* hits, int j, int nb, int& m, int& d) const {
        bool used[MAX_BINS];
        int nh = 0, np = 0;
        m = 0;
        for (int i = 0; i < nb; i++) {
            used[i] = false;
            if (predicted(j, i, nb)) np++;
        }
        for (int i = 0; i < nb; i++) {
            if (!hits[i]) continue;
            nh++;
            const int qs[3] = {i, (i + nb - 1) % nb, (i + 1) % nb};
            for (int t = 0; t < 3; t++) {
                const int q = qs[t];
                if (!used[q] && predicted(j, q, nb)) { used[q] = true; m++; break; }
            }
        }
        d = nh + np;
        if (d == 0) { m = 1; d = 2; }   // both empty: F = 1
    }

    uint16_t alpha_[K][MAX_BINS] = {{0}};   // Q8 hit counts per bin
    uint16_t n_[K] = {0};                   // Q8 cycles learned (alpha + beta in every bin)
    uint16_t table_[K][K] = {{0}};          // Q8: table_[i][j] = cycles of pattern j that followed one of pattern i
    int8_t k_ = 0;                          // patterns stored
    int8_t prev_ = -1;                      // the last learned cycle's pattern (-1: no chain)
};
