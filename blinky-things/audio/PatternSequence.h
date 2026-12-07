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
// matches best (F at +-1 bin, one to one, inside the cycle). Each stored pattern keeps Beta counts per bin as S3
// (Jeffreys prior, S3's +-1-bin snap before learning, inside the cycle), and a K x K table counts which stored pattern
// followed which. The prediction for the next cycle is the mixture sum_j w_j p_j, w the table's row of the last
// cycle's pattern with a Jeffreys 0.5 per cell over the patterns stored.
//
// Founding and replacing patterns (plan 4.18, revised 2026-12-07; DenStream's outlier buffer and fading weights, Cao,
// Ester, Qian & Zhou, SDM 2006): a cycle that matches no stored pattern at F 0.8 is an outlier. It founds a pattern
// only when it matches (F >= 0.8) one of the last OUTLIERS outliers held in a buffer, i.e. once that pattern has been
// seen twice; a lone outlier is held and the cycle joins its nearest stored pattern. With K stored, the new pattern
// replaces the one matched least recently, once that one has gone STALE learned cycles unmatched (DenStream deletes a
// micro-cluster once its faded weight falls below a floor; by recency the victim is the same for a pattern that
// stopped recurring, and the newest is never the victim, where a faded use starved it: a new pattern's use is always
// the lowest). Until then the pattern seen twice stays held. An outlier that joins a pattern doesn't count as a match. Until 2026-12-07 any outlier founded a pattern while fewer than K were stored, so noise filled the K slots in
// the first cycles, and nothing was ever replaced.
//
// Learning reads the kick gate's verdicts (plan 4.25), as S3 and the cycle choice do: the assignment, the buffer and
// the counts take the kept hits, and a hit the gate drops still takes part in the snap and is learned as a miss.
//
// Storage (uint16 Q8, as S3): every learned cycle adds one count to each bin of its pattern, a hit or a miss, so a
// pattern's alpha + beta is the same in every bin: only alpha per bin and one n per pattern are kept (beta = n -
// alpha). Within a pattern p orders as alpha does, so the snap and the reading compare alpha exactly.
//
// S3's rules, applied to the patterns and the table:
//   count ceiling   a pattern's n above 200 halves its counts (p kept); a table row above 200 halves the row.
//   remap           within the family the patterns follow S3's exact remap (a longer cycle tiles the counts / k, a
//                   shorter one sums k slices); the table, the chain and the outlier buffer restart, since they hold
//                   cycles of the old length, which no longer exist.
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
    static constexpr int STALE = 32;                  // a pattern replaced must have gone unmatched this many learned
                                                      // cycles (16 s of beat cycles at 120 BPM: the choice's tau)
    static constexpr int OUTLIERS = K;                // outlier cycles held: K, so any sequence of up to K distinct
                                                      // patterns founds them all
    static constexpr int MAX_BINS = 88;               // S3's bin cap (RhythmSignals::MAX_BINS)
    static constexpr uint32_t CEIL_Q8 = 200 * 256;    // S3's count ceiling, for a pattern's n and a table row
    // The choice (plan 4.18): the table only when its summed repPred is above S3's by more than this. Not a preference:
    // with one stored pattern the table's prediction is S3's own, and the two sums differ only by float rounding.
    static constexpr float CHOICE_TIE = 1e-3f;
    // A predicted hit: p >= 0.4 (M1's PEAK_MIN), tested exactly in integers: (a + 0.5) / (n + 1) >= 2/5.
    // A cycle is an outlier when its F against every stored pattern is below 0.8 (M1's PS_SIM_NEW): 5 F < 4.

    void reset() {
        memset(alpha_, 0, sizeof(alpha_));
        memset(n_, 0, sizeof(n_));
        memset(table_, 0, sizeof(table_));
        memset(age_, 0, sizeof(age_));
        memset(buf_, 0, sizeof(buf_));
        bufN_ = 0;
        k_ = 0;
        prev_ = -1;
    }
    void breakChain() { prev_ = -1; }

    int stored() const { return k_; }
    int outliers() const { return bufN_; }
    uint8_t age(int j) const { return age_[j]; }   // learned cycles since pattern j last matched (saturating)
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

    // repPred of this cycle's hits under the h = 1 mixture: S3's information content with a +-1-bin tolerance inside the
    // cycle (S3's own wraps: its 1x is circular, the table's patterns follow one another), missed expected hits counted,
    // against the same base-rate IC0 (r from S3's counts). False with no prediction or ic0 <= 0.
    bool score(const bool* hits, int nb, float r, float& out) const {
        float w[K] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (!weights(1, w)) return false;
        float ic = 0.0f, ic0 = 0.0f;
        for (int i = 0; i < nb; i++) {
            // the +-1-bin tolerance inside the cycle (2026-12-07): its first and last bins are a cycle apart
            const bool hl = i > 0 && hits[i - 1], hr = i + 1 < nb && hits[i + 1];
            const bool covered = hits[i] || hl || hr;
            const float pi = mix(w, i);
            if (hits[i]) {
                float q = pi;
                if (i > 0) { const float a = mix(w, i - 1); if (a > q) q = a; }
                if (i + 1 < nb) { const float b = mix(w, i + 1); if (b > q) q = b; }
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

    // Learn one cycle's hits (nb bins; keep: the kick gate's verdict per raw hit, nullptr = every hit kept); returns the
    // stored pattern it joined (-1: an outlier with no stored pattern to join, not learned, the chain broken).
    int learn(const bool* hits, int nb, const bool* keep = nullptr) {
        // the kept hits are read through hits and keep (no copy: the audio task's stack, plan 4.18 L6)
        int best = -1, bm = 0, bd = 1;
        if (k_ > 0) best = nearest(hits, keep, nb, bm, bd);
        int j = best;
        bool matched = best >= 0 && 10 * bm >= 4 * bd;
        if (!matched) {   // F < 0.8 against every stored pattern: an outlier
            int o = -1;
            for (int b = 0; b < bufN_ && o < 0; b++) {
                int m, d;
                maskF(hits, keep, [this, b](int i) { return held(b, i); }, nb, m, d);
                if (10 * m >= 4 * d) o = b;
            }
            if (o >= 0 && room()) {
                j = found(nb, o);
                matched = true;
            } else {
                hold(hits, keep, nb);
                if (best < 0) { prev_ = -1; return -1; }
            }
        }
        // S3's snap against this pattern's counts, inside the cycle: a hit one bin off a bin that expects it more (and
        // isn't itself hit) moves there; a dropped hit moves too and is learned as a miss where it lands.
        bool lb[MAX_BINS], kb[MAX_BINS];
        for (int i = 0; i < nb; i++) { lb[i] = hits[i]; kb[i] = kept(hits, keep, i); }
        for (int i = 0; i < nb; i++) {
            if (!hits[i]) continue;
            int to = i;
            const int nbrs[2] = {i - 1, i + 1};
            for (int t = 0; t < 2; t++) {
                const int q = nbrs[t];
                if (q < 0 || q >= nb || hits[q] || lb[q]) continue;
                if (alpha_[j][q] > alpha_[j][to]) to = q;
            }
            if (to != i) { lb[i] = false; lb[to] = true; kb[to] = kept(hits, keep, i); kb[i] = false; }
        }
        for (int i = 0; i < nb; i++) if (lb[i] && kb[i]) alpha_[j][i] += 256;
        n_[j] += 256;
        if (n_[j] > CEIL_Q8) {   // the ceiling: alpha + beta is n in every bin, so every bin halves at once
            for (int i = 0; i < nb; i++) alpha_[j][i] /= 2;
            n_[j] /= 2;
        }
        for (int l = 0; l < k_; l++) if (age_[l] < 255) age_[l]++;
        if (matched) age_[j] = 0;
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
        bufN_ = 0;
    }

private:
    static bool kept(const bool* hits, const bool* keep, int i) { return hits[i] && (!keep || keep[i]); }
    bool held(int b, int i) const { return (buf_[b][i >> 3] >> (i & 7)) & 1u; }

    // The stored pattern a cycle's kept hits match best (F = 2m / d, compared exactly as fractions; first maximum on ties,
    // as numpy's argmax), and its m, d.
    int nearest(const bool* hits, const bool* keep, int nb, int& bm, int& bd) const {
        int best = 0;
        bm = -1;
        bd = 1;
        for (int j = 0; j < k_; j++) {
            int m, d;
            maskF(hits, keep, [this, j, nb](int i) { return predicted(j, i, nb); }, nb, m, d);
            if (bm < 0 || (int32_t)m * bd > (int32_t)bm * d) { best = j; bm = m; bd = d; }
        }
        return best;
    }

    // A pattern can be founded: a slot is free, or the pattern matched least recently has gone STALE learned cycles
    // unmatched.
    bool room() const {
        if (k_ < K) return true;
        uint8_t oldest = 0;
        for (int l = 0; l < K; l++) if (age_[l] > oldest) oldest = age_[l];
        return oldest >= STALE;
    }

    // Found a pattern from held outlier o and this cycle: in a free slot, or replacing the one matched least recently
    // (ties to the lower index; its table row and column cleared, and the chain broken if it was the last cycle's). The
    // held cycle is learned first (no snap: the pattern is empty); the caller learns this one.
    int found(int nb, int o) {
        int j = k_;
        if (k_ < K) {
            k_++;
        } else {
            j = 0;
            for (int l = 1; l < K; l++) if (age_[l] > age_[j]) j = l;
            for (int l = 0; l < K; l++) table_[j][l] = table_[l][j] = 0;
            if (prev_ == j) prev_ = -1;
        }
        memset(alpha_[j], 0, sizeof(alpha_[j]));
        for (int i = 0; i < nb; i++) if (held(o, i)) alpha_[j][i] = 256;
        n_[j] = 256;
        age_[j] = 0;
        for (int b = o; b + 1 < bufN_; b++) memcpy(buf_[b], buf_[b + 1], sizeof(buf_[b]));
        bufN_--;
        return j;
    }

    // Hold an outlier's kept hits (the oldest goes when OUTLIERS are held).
    void hold(const bool* hits, const bool* keep, int nb) {
        if (bufN_ == OUTLIERS) {
            for (int b = 0; b + 1 < OUTLIERS; b++) memcpy(buf_[b], buf_[b + 1], sizeof(buf_[b]));
            bufN_--;
        }
        memset(buf_[bufN_], 0, sizeof(buf_[bufN_]));
        for (int i = 0; i < nb; i++)
            if (kept(hits, keep, i)) buf_[bufN_][i >> 3] = (uint8_t)(buf_[bufN_][i >> 3] | (1u << (i & 7)));
        bufN_++;
    }

    // Stored pattern j's predicted hit at bin i: a circular local maximum (>= left, > right) with p >= 0.4. Within a
    // pattern every bin has the same n, so p orders as alpha does and the comparisons are exact integers.
    bool predicted(int j, int i, int nb) const {
        const uint16_t a = alpha_[j][i], l = alpha_[j][(i + nb - 1) % nb], r = alpha_[j][(i + 1) % nb];
        // (a + 0.5) / (n + 1) >= 2/5  <=>  5 (a + 128) >= 2 (n + 256), in Q8
        return a >= l && a > r && 5u * ((uint32_t)a + 128u) >= 2u * ((uint32_t)n_[j] + 256u);
    }

    // F between the kept hits and a bin set (pred(i)) at +-1 bin inside the cycle (2026-12-07: not circular, its first
    // and last bins are a cycle apart), one to one, each hit trying its own bin, then the one below, then the one above:
    // F = 2m / d with d = hits + predictions (d = 0: both empty, F = 1).
    template <class Pred>
    static void maskF(const bool* hits, const bool* keep, Pred pred, int nb, int& m, int& d) {
        bool used[MAX_BINS];
        int nh = 0, np = 0;
        m = 0;
        for (int i = 0; i < nb; i++) {
            used[i] = false;
            if (pred(i)) np++;
        }
        for (int i = 0; i < nb; i++) {
            if (!kept(hits, keep, i)) continue;
            nh++;
            const int qs[3] = {i, i - 1, i + 1};
            for (int t = 0; t < 3; t++) {
                const int q = qs[t];
                if (q >= 0 && q < nb && !used[q] && pred(q)) { used[q] = true; m++; break; }
            }
        }
        d = nh + np;
        if (d == 0) { m = 1; d = 2; }   // both empty: F = 1
    }

    uint16_t alpha_[K][MAX_BINS] = {{0}};   // Q8 hit counts per bin
    uint16_t n_[K] = {0};                   // Q8 cycles learned (alpha + beta in every bin)
    uint16_t table_[K][K] = {{0}};          // Q8: table_[i][j] = cycles of pattern j that followed one of pattern i
    uint8_t age_[K] = {0};                  // learned cycles since each pattern last matched (saturating at 255)
    uint8_t buf_[OUTLIERS][(MAX_BINS + 7) / 8] = {{0}};   // the held outliers' kept hits, oldest first
    int8_t bufN_ = 0;                       // outliers held
    int8_t k_ = 0;                          // patterns stored
    int8_t prev_ = -1;                      // the last learned cycle's pattern (-1: no chain)
};
