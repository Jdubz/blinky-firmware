#pragma once
// Cycle choice (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.24, item 9), reported only: predict the coming cycle's kicks
// over a bar-length cycle where that has been predicting better. Owned by RhythmSignals and driven from S3's
// scoreCycle with S3's own per-cycle kick hits (un-biased kick events, R3). It moves no period, phase or bias, and
// S3 and the pattern-sequence table keep following S3's held cycle.
//
// Candidates: x4, x2 and x3 of S3's cycle when S3's counts (re)form (activation, a cross-family reset, the 30 s
// silence), allocated in that order from one POOL-bin pool while they fit. Each is a circular bar of m * nb0 of S3's
// bins with Beta counts per bin (Q8 alpha and beta, Jeffreys prior, S3's ceiling). Their lengths stay fixed in time
// through S3's within-family remaps (same bin width); a candidate no longer than S3's current cycle is dormant: not
// learned, not scored, not choosable, its counts kept.
//
// Phase: each candidate's pointer is the bin of its bar where the next S3 cycle starts. Every cycle S3 sees while
// active advances it by the time from that cycle's start to the next one's, in S3's bins, rounded: S3's bins for
// contiguous cycles, more or fewer across a phase correction or an off-lock cycle. The bar is anchored at a held wrap
// and then follows time, so a cycle that starts off the beat writes its hits where they fell in time (plan 4.24, as
// built: the A11 L2 test found wrap-counted slots polluted by the tracker's phase corrections). No downbeat is needed.
//
// Each cycle S3 learns: (1) score, causally: S3's 1x and every awake candidate's prediction of the cycle (from the
// counts before it: circular local maxima, >= left and > right, with p >= 0.4, among bins learned at least once) is
// matched to the cycle's hits, maximum one to one within +-1 bin, not circular; leaky sums M += m, D += hits +
// predictions with lambda = exp(-T / 16 s); F = 2M / D. (2) The choice: a challenger (highest F other than the
// incumbent, ties to the shorter cycle) that leads by more than 0.05 for 4.5 s of cycles becomes the incumbent.
// (3) S3's novelty: counts x0.25 and a new section (1x, sums zeroed). (4) Learn at the pointer with S3's snap inside
// the cycle's segment (never into another cycle's bins). (5) Advance.
//
// Every comparison of probabilities is exact in the Q8 integers (cross-multiplied), so the chip and the reference
// (tests/tracker/cycle_choice_ref.py) read the same bins. No NaN: "not measured" is a flag (the core builds -Ofast).

#include <math.h>
#include <stdint.h>
#include <string.h>

class CycleChoice {
    friend struct RhythmSignalsTest;

public:
    static constexpr int NC = 3;                       // candidates
    static constexpr int POOL = 216;                   // bins: x4 + x2 + x3 of a 24-bin cycle (dnb's two beats)
    static constexpr int MAX_SEG = 88;                 // S3's bin cap (RhythmSignals::MAX_BINS): one cycle's bins
    static constexpr uint32_t CEIL_Q8 = 200 * 256;     // S3's count ceiling
    static constexpr float FPS = 62.5f;
    static constexpr float TAU_S = 16.0f;              // the F sums' time constant (one 8-bar phrase at 120 BPM)
    static constexpr float MARGIN = 0.05f;             // a challenger must lead by more than this (D4's margin)
    static constexpr float DWELL_S = 4.5f;             // ... for this long (S1's T_switch; Davies & Plumbley)
    static constexpr int NONE = -1;                    // predictor index: -1 none, 0 = S3's 1x, 1..NC candidates

    // Multiplier of candidate slot c (allocation order).
    static int mult(int c) { return c == 0 ? 4 : (c == 1 ? 2 : 3); }

    void reset() { *this = CycleChoice(); }

    // S3's counts (re)formed on nb0 bins: the candidates re-form there (counts zero, pointers 0), new section.
    void form(int nb0) {
        reset();
        formed_ = true;
        int used = 0;
        for (int c = 0; c < NC; c++) {
            const int n = mult(c) * nb0;
            if (used + n > POOL) continue;
            cand_[c].on = true;
            cand_[c].off = (uint8_t)used;
            cand_[c].n = (uint8_t)n;
            used += n;
        }
    }
    bool formed() const { return formed_; }

    // A new section: the 1x is the incumbent, every sum is zeroed.
    void newSection() {
        sumM_[0] = sumD_[0] = 0.0f;
        for (int c = 0; c < NC; c++) sumM_[c + 1] = sumD_[c + 1] = 0.0f;
        chosen_ = 0;
        challenger_ = NONE;
        lead_ = 0.0f;
    }

    // S3's novelty event: every candidate's counts x0.25 (S3's rule), and a new section.
    void novelty() {
        for (int c = 0; c < NC; c++) {
            if (!cand_[c].on) continue;
            for (int i = 0; i < cand_[c].n; i++) {
                alpha_[cand_[c].off + i] /= 4;
                beta_[cand_[c].off + i] /= 4;
            }
        }
        newSection();
    }

    // The pointers move by `bins` of S3's bins (any sign: a phase correction can start the next cycle before this one
    // ends). Alone for a cycle not learned (frozen on the lock, or off the lock); cycle() calls it for a learned one.
    void advance(int bins) {
        if (!formed_) return;
        for (int c = 0; c < NC; c++) {
            if (!cand_[c].on) continue;
            const int n = cand_[c].n;
            cand_[c].ptr = (uint8_t)(((cand_[c].ptr + bins) % n + n) % n);
        }
    }

    // A cycle S3 doesn't learn (frozen on the lock, or off it), with S3's cycle now nb bins: the dormancy rule (S3's
    // cycle may have just grown past a candidate, frozen cycles included), then the pointers step.
    void skip(int nb, int toNext) {
        if (!formed_) return;
        dormancy(nb);
        advance(toNext);
    }

    // A cycle S3 learns (nb bins, its hits; S3's counts a1/b1 before this cycle's novelty and learning; periodF = the
    // cycle's length in frames; novel = S3's novelty event fired on this cycle; toNext = the bins from its start to the
    // next cycle's start; keep = which hits are learned as hits, the kick gate's verdict per raw hit (plan 4.25; nullptr:
    // every hit): score, choose, learn, advance. Scoring reads every hit.
    void cycle(const bool* hits, int nb, const uint16_t* a1, const uint16_t* b1, float periodF, bool novel,
               int toNext, const bool* keep = nullptr) {
        if (!formed_ || nb <= 0 || nb > MAX_SEG) return;
        dormancy(nb);
        // (1) score every predictor's prediction of this cycle, from the counts before it
        const float T = periodF / FPS;
        const float lam = expf(-T / TAU_S);
        bool pred[MAX_SEG];
        predict1x(a1, b1, nb, pred);
        accumulate(0, pred, hits, nb, lam);
        for (int c = 0; c < NC; c++) {
            if (!cand_[c].on || !awake(c, nb)) continue;
            predictSegment(c, cand_[c].ptr, nb, pred);
            accumulate(c + 1, pred, hits, nb, lam);
        }
        haveScore_ = true;
        // (2) the choice
        choose(nb, T);
        // (3) S3's novelty
        if (novel) novelty();
        // (4) learn, (5) advance
        for (int c = 0; c < NC; c++)
            if (cand_[c].on && awake(c, nb)) learn(c, hits, nb, keep);
        advance(toNext);
    }

    // --- reads (reported fields, the harness's dump, the driver) ---
    int chosen() const { return chosen_; }   // 0 = 1x, else candidate slot + 1
    // The chosen cycle in S3 cycles of nb bins: 1 for the 1x.
    float chosenMult(int nb) const {
        if (chosen_ == 0 || nb <= 0) return 1.0f;
        return (float)cand_[chosen_ - 1].n / (float)nb;
    }
    // F of predictor k (0 = 1x); false while its D is 0.
    bool f(int k, float& out) const {
        if (!(sumD_[k] > 0.0f)) return false;
        out = 2.0f * sumM_[k] / sumD_[k];
        return true;
    }
    bool hasScore() const { return haveScore_; }
    float sumM(int k) const { return sumM_[k]; }
    float sumD(int k) const { return sumD_[k]; }
    int challenger() const { return challenger_; }
    float lead() const { return lead_; }
    bool on(int c) const { return cand_[c].on; }
    int bins(int c) const { return cand_[c].n; }
    int offset(int c) const { return cand_[c].off; }
    int pointer(int c) const { return cand_[c].ptr; }
    bool awake(int c, int nb) const { return cand_[c].on && cand_[c].n > nb; }
    uint16_t alphaAt(int c, int i) const { return alpha_[cand_[c].off + i]; }
    uint16_t betaAt(int c, int i) const { return beta_[cand_[c].off + i]; }

    // Candidate c's predicted hits over nb bins from bar bin `from` (circularly), into pred[0..nb).
    void predictSegment(int c, int from, int nb, bool* pred) const {
        const int n = cand_[c].n;
        const uint16_t* a = alpha_ + cand_[c].off;
        const uint16_t* b = beta_ + cand_[c].off;
        for (int i = 0; i < nb; i++) {
            const int j = (from + i) % n;
            pred[i] = peak(a, b, n, j);
        }
    }

    // S3's 1x predicted hits on its own counts (nb bins, circular).
    static void predict1x(const uint16_t* a, const uint16_t* b, int nb, bool* pred) {
        for (int i = 0; i < nb; i++) pred[i] = peak(a, b, nb, i);
    }

    // The maximum one-to-one matching of hits and predictions within +-1 bin, not circular: each hit in turn takes the
    // first free prediction at or after its left neighbour (optimal for unit intervals on a line).
    static int matches(const bool* hits, const bool* pred, int nb) {
        int m = 0, j = 0;
        for (int i = 0; i < nb; i++) {
            if (!hits[i]) continue;
            while (j < nb && (!pred[j] || j < i - 1)) j++;
            if (j < nb && j <= i + 1) { m++; j++; }
        }
        return m;
    }

private:
    // Candidates no longer than S3's cycle (nb bins) are dormant: their sums are zeroed, and a dormant incumbent (or
    // challenger) hands back to the 1x at once. Run on every cycle S3 sees, so the reported choice is never a
    // candidate shorter than S3's cycle (the chip's L6 found ccm 0.5 after a remap on a frozen cycle, 2026-12-05).
    void dormancy(int nb) {
        for (int c = 0; c < NC; c++) {
            if (cand_[c].on && !awake(c, nb)) {
                sumM_[c + 1] = sumD_[c + 1] = 0.0f;
                if (chosen_ == c + 1) { chosen_ = 0; challenger_ = NONE; lead_ = 0.0f; }
                if (challenger_ == c + 1) { challenger_ = NONE; lead_ = 0.0f; }
            }
        }
    }

    struct Cand {
        bool on = false;
        uint8_t off = 0;      // first bin in the pool
        uint8_t n = 0;        // bins
        uint8_t ptr = 0;      // the bar bin where the next S3 cycle starts
    };
    static_assert(POOL <= 255, "offsets and lengths are uint8_t");

    // p_i >= p_j exactly: (a_i + 128)(n_j + 256) >= (a_j + 128)(n_i + 256), n = a + b (Q8; p = (a + 0.5)/(n + 1)).
    static int64_t pnum(uint16_t a) { return (int64_t)a + 128; }
    static int64_t pden(uint16_t a, uint16_t b) { return (int64_t)a + b + 256; }
    static bool pGe(uint16_t ai, uint16_t bi, uint16_t aj, uint16_t bj) {
        return pnum(ai) * pden(aj, bj) >= pnum(aj) * pden(ai, bi);
    }
    static bool pGt(uint16_t ai, uint16_t bi, uint16_t aj, uint16_t bj) {
        return pnum(ai) * pden(aj, bj) > pnum(aj) * pden(ai, bi);
    }
    // A predicted hit at bin j of an n-bin circular pattern: learned at least once, >= left, > right, p >= 0.4
    // ((a + 0.5)/(n + 1) >= 2/5 <=> 5 (a + 128) >= 2 (a + b + 256) in Q8).
    static bool peak(const uint16_t* a, const uint16_t* b, int n, int j) {
        if ((uint32_t)a[j] + b[j] == 0) return false;
        const int l = (j + n - 1) % n, r = (j + 1) % n;
        return pGe(a[j], b[j], a[l], b[l]) && pGt(a[j], b[j], a[r], b[r]) && 5 * pnum(a[j]) >= 2 * pden(a[j], b[j]);
    }

    void accumulate(int k, const bool* pred, const bool* hits, int nb, float lam) {
        int h = 0, p = 0;
        for (int i = 0; i < nb; i++) { h += hits[i]; p += pred[i]; }
        const int m = matches(hits, pred, nb);
        sumM_[k] = lam * sumM_[k] + (float)m;
        sumD_[k] = lam * sumD_[k] + (float)(h + p);
    }

    float fOr0(int k) const {
        float v = 0.0f;
        return f(k, v) ? v : 0.0f;
    }
    int length(int k, int nb) const { return k == 0 ? nb : cand_[k - 1].n; }

    void choose(int nb, float T) {
        int best = NONE;
        float bestF = 0.0f;
        for (int k = 0; k <= NC; k++) {
            if (k == chosen_) continue;
            if (k > 0 && !awake(k - 1, nb)) continue;
            const float fk = fOr0(k);
            if (best == NONE || fk > bestF || (fk == bestF && length(k, nb) < length(best, nb))) {
                best = k;
                bestF = fk;
            }
        }
        if (best != NONE && bestF > fOr0(chosen_) + MARGIN) {
            if (best == challenger_) lead_ += T;
            else { challenger_ = best; lead_ = T; }
            if (lead_ >= DWELL_S) { chosen_ = best; challenger_ = NONE; lead_ = 0.0f; }
        } else {
            challenger_ = NONE;
            lead_ = 0.0f;
        }
    }

    // Learn one cycle's hits at the pointer, with S3's snap inside the segment (a hit moves one bin, within the
    // cycle's bins only, to a neighbour that isn't hit, expects a hit, p > 0.5, and expects it more), then the counts
    // and S3's ceiling. A hit the kick gate drops (keep[i] false) still takes part in the snap and is learned as a miss
    // where it lands.
    void learn(int c, const bool* hits, int nb, const bool* keep) {
        const int n = cand_[c].n, ptr = cand_[c].ptr;
        uint16_t* a = alpha_ + cand_[c].off;
        uint16_t* b = beta_ + cand_[c].off;
        bool lb[MAX_SEG], kb[MAX_SEG];
        for (int i = 0; i < nb; i++) { lb[i] = hits[i]; kb[i] = hits[i] && (!keep || keep[i]); }
        for (int i = 0; i < nb; i++) {
            if (!hits[i]) continue;
            int best = i;
            int jb = (ptr + i) % n;
            const int nbrs[2] = {i - 1, i + 1};
            for (int t = 0; t < 2; t++) {
                const int q = nbrs[t];
                if (q < 0 || q >= nb || hits[q] || lb[q]) continue;
                const int jq = (ptr + q) % n;
                // p_q > 0.5 <=> 2 (a + 128) > a + b + 256; and p_q > p_best
                if (2 * pnum(a[jq]) > pden(a[jq], b[jq]) && pGt(a[jq], b[jq], a[jb], b[jb])) { best = q; jb = jq; }
            }
            if (best != i) { lb[i] = false; lb[best] = true; kb[best] = !keep || keep[i]; kb[i] = false; }
        }
        for (int i = 0; i < nb; i++) {
            const int j = (ptr + i) % n;
            if (lb[i] && kb[i]) a[j] += 256; else b[j] += 256;
            if ((uint32_t)a[j] + b[j] > CEIL_Q8) { a[j] /= 2; b[j] /= 2; }
        }
    }

    uint16_t alpha_[POOL] = {0}, beta_[POOL] = {0};
    Cand cand_[NC];
    float sumM_[NC + 1] = {0.0f, 0.0f, 0.0f, 0.0f}, sumD_[NC + 1] = {0.0f, 0.0f, 0.0f, 0.0f};
    float lead_ = 0.0f;
    int8_t chosen_ = 0, challenger_ = NONE;
    bool formed_ = false, haveScore_ = false;
};
