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
// matched to the cycle's kept hits (the kick gate's: plan 4.25, fixed 2026-12-07, a hit the gate drops is not a kick
// the choice should predict), maximum one to one within +-1 bin, not circular; leaky sums M += m, D += kept hits +
// predictions with lambda = exp(-T / 16 s); F = 2M / D. (2) The choice: each predictor other than the incumbent keeps
// its own lead time, growing by the cycle's length while its F leads the incumbent's by more than 0.05 and back to 0
// otherwise; the first to reach 4.5 s becomes the incumbent (several at once: the highest F, ties to the shorter
// cycle), and every lead restarts. (Until 2026-12-07 one timer followed the best challenger and restarted whenever
// the best changed, so two predictors trading the lead delayed a switch for ever.) (3) S3's novelty: counts x0.25 and
// a new section (1x, sums and leads zeroed). (4) Learn at the pointer with S3's snap inside the cycle's segment (never
// into another cycle's bins). (5) Advance.
//
// Every comparison of probabilities is exact in the Q8 integers (cross-multiplied), so the chip and the reference
// (tests/tracker/cycle_choice_ref.py) read the same bins. No NaN: "not measured" is a flag (the core builds -Ofast).

#include <math.h>
#include <stdint.h>
#include <string.h>
#include <new>
#include <type_traits>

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

    // Every member back to its initializer, in place. `*this = CycleChoice()` built a 932 B temporary on the stack:
    // on the nRF52840 that is the 4 KB listener task's, under scoreCycle's 2 KB frame (s3Reset -> form), past its end.
    void reset() { new (this) CycleChoice(); }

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

    // A new section: the 1x is the incumbent, every sum and lead is zeroed.
    void newSection() {
        for (int k = 0; k <= NC; k++) sumM_[k] = sumD_[k] = lead_[k] = 0.0f;
        chosen_ = 0;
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
    // next cycle's start; keep = the kick gate's verdict per raw hit (plan 4.25; nullptr: every hit kept); nh = the
    // bins heard before the next start (RhythmSignals::heardBins; -1: all nb): score, choose, learn, advance. Scoring
    // and learning read the kept hits of the first nh bins; a dropped hit still takes part in the snap. The bins after
    // the next start are neither hit nor miss: no prediction there is scored, nothing there is learned (2026-12-08).
    void cycle(const bool* hits, int nb, const uint16_t* a1, const uint16_t* b1, float periodF, bool novel,
               int toNext, const bool* keep = nullptr, int nh = -1) {
        if (!formed_ || nb <= 0 || nb > MAX_SEG) return;
        if (nh < 0 || nh > nb) nh = nb;
        dormancy(nb);
        // (1) score every predictor's prediction of this cycle's heard bins, from the counts before it, against its
        // kept hits
        const float T = periodF / FPS;
        const float lam = expf(-T / TAU_S);
        bool pred[MAX_SEG], kept[MAX_SEG];
        for (int i = 0; i < nb; i++) kept[i] = hits[i] && (!keep || keep[i]);
        predict1x(a1, b1, nb, pred);
        accumulate(0, pred, kept, nh, lam);
        for (int c = 0; c < NC; c++) {
            if (!cand_[c].on || !awake(c, nb)) continue;
            predictSegment(c, cand_[c].ptr, nb, pred);
            accumulate(c + 1, pred, kept, nh, lam);
        }
        haveScore_ = true;
        // (2) the choice
        choose(nb, T);
        // (3) S3's novelty
        if (novel) novelty();
        // (4) learn, (5) advance
        for (int c = 0; c < NC; c++)
            if (cand_[c].on && awake(c, nb)) learn(c, hits, nh, keep);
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
    float lead(int k) const { return lead_[k]; }   // predictor k's lead time (s; 0 for the incumbent)
    // The predictor with the longest running lead (ties to the lower index; NONE while none leads), and that lead.
    int challenger() const {
        int best = NONE;
        for (int k = 0; k <= NC; k++)
            if (lead_[k] > 0.0f && (best == NONE || lead_[k] > lead_[best])) best = k;
        return best;
    }
    float lead() const { const int k = challenger(); return k == NONE ? 0.0f : lead_[k]; }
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
    // Candidates no longer than S3's cycle (nb bins) are dormant: their sums and leads are zeroed, and a dormant
    // incumbent hands back to the 1x at once (every lead restarts against the new incumbent). Run on every cycle S3
    // sees, so the reported choice is never a candidate shorter than S3's cycle (the chip's L6 found ccm 0.5 after a
    // remap on a frozen cycle, 2026-12-05).
    void dormancy(int nb) {
        for (int c = 0; c < NC; c++) {
            if (cand_[c].on && !awake(c, nb)) {
                sumM_[c + 1] = sumD_[c + 1] = lead_[c + 1] = 0.0f;
                if (chosen_ == c + 1) {
                    chosen_ = 0;
                    for (int k = 0; k <= NC; k++) lead_[k] = 0.0f;
                }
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
    // A predicted hit at bin j of an n-bin circular pattern: learned as a hit (a > 0), >= left, > right, p >= 0.4
    // ((a + 0.5)/(n + 1) >= 2/5 <=> 5 (a + 128) >= 2 (a + b + 256) in Q8). Until 2026-12-08 (a code review) "learned at
    // all" (a + b > 0): a bin seen only as misses whose counts a novelty quarter or a x4 remap took to b <= 1/4 has
    // p = 0.5 / (b + 1) >= 0.4, and was predicted where no hit was ever heard.
    static bool peak(const uint16_t* a, const uint16_t* b, int n, int j) {
        if (a[j] == 0) return false;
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

    // One lead time per predictor (fixed 2026-12-07): it grows by T while the predictor's F leads the incumbent's by
    // more than the margin, and restarts at 0 otherwise. The first to hold its lead for DWELL_S becomes the incumbent
    // (several on the same cycle: the highest F, ties to the shorter cycle); then every lead restarts.
    void choose(int nb, float T) {
        const float fc = fOr0(chosen_);
        int sw = NONE;
        float swF = 0.0f;
        for (int k = 0; k <= NC; k++) {
            if (k == chosen_ || (k > 0 && !awake(k - 1, nb))) { lead_[k] = 0.0f; continue; }
            const float fk = fOr0(k);
            if (fk > fc + MARGIN) lead_[k] += T;
            else lead_[k] = 0.0f;
            if (lead_[k] >= DWELL_S && (sw == NONE || fk > swF || (fk == swF && length(k, nb) < length(sw, nb)))) {
                sw = k;
                swF = fk;
            }
        }
        if (sw != NONE) {
            chosen_ = (int8_t)sw;
            for (int k = 0; k <= NC; k++) lead_[k] = 0.0f;
        }
    }

    // Learn one cycle's hits at the pointer over its nb heard bins, with S3's snap inside them (a hit moves one bin,
    // within those bins only, to a neighbour that isn't hit and expects a hit more than its own bin), then the counts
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
                // p_q > p_best (no floor on p_q: plan 10 item 7)
                if (pGt(a[jq], b[jq], a[jb], b[jb])) { best = q; jb = jq; }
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
    float lead_[NC + 1] = {0.0f, 0.0f, 0.0f, 0.0f};   // each predictor's lead time (s)
    int8_t chosen_ = 0;
    bool formed_ = false, haveScore_ = false;
};

static_assert(std::is_trivially_destructible<CycleChoice>::value, "CycleChoice::reset() constructs over itself");
