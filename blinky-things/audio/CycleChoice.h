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
// active advances it by the bins from that cycle's start to the next one's on the bar clock (BarClock below): S3's
// bins for contiguous cycles, more or fewer across a phase correction or an off-lock cycle. The bar is anchored at a
// held wrap and then follows time, so a cycle that starts off the beat writes its hits where they fell in time (plan
// 4.24, as built: the A11 L2 test found wrap-counted slots polluted by the tracker's phase corrections). No downbeat
// is needed. Since 2026-12-08 each kick is placed at its own bar bin on that clock, over the segment from one start's
// bin to the next (not relative to its cycle's own jittered start, in S3's window).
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

// The candidates' bar clock (plan 4.24, revised 2026-12-08; tests/tracker/cycle_choice_ref.BarClock), owned by
// RhythmSignals. Exact in integers: times are Q8 frames (1/256ths), elapsed from the anchor, the start of the cycle
// where S3's bins were last set (formation, a remap, any change of S3's cycle).
//
// The fit: the starts after the anchor lie on a line in their cycle index u, e(u) = alpha + (C + delta) u, C = S3's
// stored cycle (Q8). Least squares with a free intercept and a prior on the slope (delta = 0 with weight W0 cycles^2:
// the stored cycle, worth about 12 starts; a Kalman filter on phase and period with no process noise, Cemgil et al.
// 2000, solved in closed form), over sums of u, u^2, r and u r with r = e - u C. A new start takes the nearest u on
// the current line and joins the fit only if it lies within GATE half-bins of it (a phase correction or an off-lock
// cycle's odd start doesn't tilt the line), 1 <= u <= MAX_U (the first MAX_U cycles; then the fit holds, the sums stay
// in range) and |r| <= RMAX. delta and alpha are kept in Q16 (frames / 65536), each rounded half up; delta is clamped
// to +-1/8 of C. Before, the stored cycle alone turned time into bins, so a steady 0.2% gap between it and the start
// spacing put the 47th start a bin behind.
//
// Positions: x(e) = (256 e - alpha) nb / (256 C + delta), rounded half up, in S3's bins. A cycle's segment runs from its
// start's bin to the next start's; its lower edge in time (the smallest e whose x reaches its first bin) is kept, so
// consecutive segments tile time and every kick belongs to exactly one, at its own bin (clamped into the segment).
// Before, each hit was binned relative to its own cycle's start and collected in S3's window: a start jittered past
// half a bin lost one kick and doubled the next (F 0.875 on +-1.3 frames).
//
// No state outside RhythmSignals reads it; nb and C are S3's (constant between anchors) and are passed in.
struct BarClock {
    static constexpr int64_t W0 = 128;          // the prior's weight on S3's stored cycle (cycles^2)
    static constexpr int64_t GATE = 3;          // half-bins: a start over 1.5 bins off the fitted line is not fitted
    static constexpr int32_t MAX_U = 1024;      // the starts of the first MAX_U cycles after the anchor are fitted
    static constexpr int64_t RMAX = 1 << 20;    // Q8: a start this far off the stored grid is not fitted (int32 sums)

    // One cycle's segment: its bins [lo, hi) and its time [elo, ehi) (Q8), from the anchor; the fit it was cut with.
    struct Seg {
        int32_t lo = 0, hi = 0, elo = 0, ehi = 0;
        int64_t aq = 0, per = 1;
        int nb = 0;
    };

    void reset() { *this = BarClock(); }
    bool valid() const { return n_ > 0; }

    // floor(a / b) and the roundings, b > 0
    static int64_t floorDiv(int64_t a, int64_t b) {
        const int64_t q = a / b;
        return (a % b != 0 && a < 0) ? q - 1 : q;
    }
    static int64_t rdiv(int64_t num, int64_t den) { return floorDiv(2 * num + den, 2 * den); }   // half up
    static int64_t cdiv(int64_t num, int64_t den) { return -floorDiv(-num, den); }                // up

    // Q8 frames from the anchor to (frame, b8): b8 = lroundf(back x 256), the frames since the start.
    int64_t elapsed(uint32_t frame, int32_t b8) const {
        return (int64_t)(int32_t)(frame - aF_) * 256 + aB8_ - b8;
    }

    // The fit: alpha and the period, Q16.
    void fit(int32_t cq, int64_t& aq, int64_t& per) const {
        const int64_t n = n_;
        const int64_t d = n * ((int64_t)suu_ + W0) - (int64_t)su_ * su_;
        int64_t dq = rdiv(256 * (n * sur() - (int64_t)su_ * sr_), d);
        const int64_t lim = (int64_t)cq * 32;
        if (dq > lim) dq = lim;
        if (dq < -lim) dq = -lim;
        aq = rdiv(256 * (int64_t)sr_ - dq * su_, n);
        per = (int64_t)cq * 256 + dq;
    }
    static int64_t pos(int64_t e, int nb, int64_t aq, int64_t per) { return rdiv((256 * e - aq) * nb, per); }
    // The smallest e (Q8) whose position reaches bin p.
    static int64_t edgeOf(int64_t p, int nb, int64_t aq, int64_t per) {
        return cdiv((2 * p - 1) * per + 2 * (int64_t)nb * aq, 512 * (int64_t)nb);
    }

    // Re-anchor at the start (frame, b8). fresh (the candidates re-formed): the segment's edge starts half a bin before
    // it; else it carries over (moved to the new anchor), so no kick is lost or counted twice.
    void anchor(uint32_t frame, int32_t b8, int32_t cq, int nb, bool fresh) {
        const bool carry = valid() && !fresh;
        if (carry) edge_ = (int32_t)(edge_ - elapsed(frame, b8));
        aF_ = frame;
        aB8_ = (int16_t)b8;
        n_ = 1;
        su_ = suu_ = sr_ = 0;
        setSur(0);
        pos_ = 0;
        if (!carry) {
            int64_t aq, per;
            fit(cq, aq, per);
            edge_ = (int32_t)edgeOf(0, nb, aq, per);
        }
    }

    // The next start (frame, b8): it joins the fit if it qualifies, then its bin. Returns the pointer step (bins, any
    // sign) and this cycle's segment.
    int step(uint32_t frame, int32_t b8, int32_t cq, int nb, Seg& s) {
        const int64_t e = elapsed(frame, b8);
        include(e, cq, nb);
        fit(cq, s.aq, s.per);
        s.nb = nb;
        const int32_t p1 = (int32_t)pos(e, nb, s.aq, s.per);
        int64_t ehi = edgeOf(p1, nb, s.aq, s.per);
        if (ehi < edge_) ehi = edge_;
        s.lo = pos_;
        s.hi = p1;
        s.elo = edge_;
        s.ehi = (int32_t)ehi;
        const int st = (int)(p1 - pos_);
        pos_ = p1;
        edge_ = (int32_t)ehi;
        return st;
    }

    // An event at frame f in the segment: its bin there (0 .. hi - lo - 1), or -1 outside its edges.
    int place(uint32_t f, const Seg& s) const {
        const int64_t e = elapsed(f, 0);
        if (e < s.elo || e >= s.ehi || s.hi <= s.lo) return -1;
        int64_t x = pos(e, s.nb, s.aq, s.per);
        if (x < s.lo) x = s.lo;
        if (x > s.hi - 1) x = s.hi - 1;
        return (int)(x - s.lo);
    }

    // reads (the driver's state line)
    uint32_t anchorFrame() const { return aF_; }
    int32_t anchorB8() const { return aB8_; }
    int32_t position() const { return pos_; }
    int32_t edge() const { return edge_; }
    int fitted() const { return n_; }

private:
    void include(int64_t e, int32_t cq, int nb) {
        int64_t aq, per;
        fit(cq, aq, per);
        const int64_t u = rdiv(256 * e - aq, per);
        const int64_t res = 256 * e - aq - u * per;
        if (u < 1 || u > MAX_U || 2 * (res < 0 ? -res : res) * nb > GATE * per) return;
        const int64_t r = e - u * cq;
        if (r > RMAX || r < -RMAX) return;
        n_++;
        su_ += (int32_t)u;
        suu_ += (int32_t)(u * u);
        sr_ += (int32_t)r;
        setSur(sur() + u * r);
    }

    // sum u r as two 32-bit halves (no 8-byte member, so RhythmSignals keeps 4-byte alignment: R6, 2026-12-08)
    int64_t sur() const { return (int64_t)(((uint64_t)(uint32_t)surHi_ << 32) | surLo_); }
    void setSur(int64_t v) {
        surLo_ = (uint32_t)((uint64_t)v & 0xffffffffu);
        surHi_ = (int32_t)(uint32_t)((uint64_t)v >> 32);
    }

    // u <= 1024 and |r| <= 2^20 over at most 1025 starts: su < 2^20, suu < 2^29, sr < 2^31 (int32); sur < 2^40.
    uint32_t surLo_ = 0;
    int32_t surHi_ = 0;
    uint32_t aF_ = 0;
    int32_t pos_ = 0, edge_ = 0;
    int32_t su_ = 0, suu_ = 0, sr_ = 0;
    int16_t aB8_ = 0;
    uint16_t n_ = 0;   // the starts fitted, the anchor's included; 0: never anchored
};

class CycleChoice {
    friend struct RhythmSignalsTest;

public:
    static constexpr int NC = 3;                       // candidates
    static constexpr int POOL = 216;                   // bins: x4 + x2 + x3 of a 24-bin cycle (dnb's two beats)
    static constexpr int MAX_SEG = 88;                 // S3's bin cap (RhythmSignals::MAX_BINS): one cycle's bins
    static constexpr int SEG_MAX = 132;                // a segment over 1.5 S3 cycles is not learned or scored

    // One flag per bin of a segment, packed (R6 and the nRF52840's 4 KB loop stack, 2026-12-08: a SEG_MAX bool array
    // is 132 B, this is 20 B). Per-call temporaries on the stack, never state.
    struct Bits {
        static constexpr int WORDS = (SEG_MAX + 31) / 32;
        uint32_t w[WORDS];
        Bits() { clear(); }
        void clear() { for (int i = 0; i < WORDS; i++) w[i] = 0u; }
        bool operator[](int i) const { return (w[i >> 5] >> (i & 31)) & 1u; }
        void set(int i, bool v) {
            if (v) w[i >> 5] |= 1u << (i & 31);
            else w[i >> 5] &= ~(1u << (i & 31));
        }
    };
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
    // next cycle's start; keep = the kick gate's verdict per raw hit (plan 4.25; nullptr: every hit kept): score,
    // choose, learn, advance. Scoring and learning read the kept hits; a dropped hit still takes part in the snap.
    // seg (L bins from the pointer, segKeep its verdicts): the candidates' segment on the bar clock, each kick at its
    // own bin (RhythmSignals; nullptr: S3's hits, the rule before 2026-12-08). The 1x is scored on S3's hits.
    void cycle(const bool* hits, int nb, const uint16_t* a1, const uint16_t* b1, float periodF, bool novel,
               int toNext, const bool* keep = nullptr, const bool* seg = nullptr, int L = 0,
               const bool* segKeep = nullptr) {
        if (!formed_ || nb <= 0 || nb > MAX_SEG) return;
        if (!seg) {
            seg = hits;
            L = nb;
            segKeep = keep;
        }
        Bits sb, sk;
        if (L >= 1 && L <= SEG_MAX)
            for (int i = 0; i < L; i++) {
                sb.set(i, seg[i]);
                sk.set(i, !segKeep || segKeep[i]);
            }
        cycleBits(hits, nb, a1, b1, periodF, novel, toNext, keep, sb, L, sk);
    }
    // The same with the segment packed (RhythmSignals' call): segKeep's bit is the kick gate's verdict on the
    // segment's hit there (set wherever every hit is kept).
    void cycleBits(const bool* hits, int nb, const uint16_t* a1, const uint16_t* b1, float periodF, bool novel,
                   int toNext, const bool* keep, const Bits& seg, int L, const Bits& segKeep) {
        if (!formed_ || nb <= 0 || nb > MAX_SEG) return;
        dormancy(nb);
        // (1) score every predictor's prediction of this cycle, from the counts before it, against its kept hits
        const float T = periodF / FPS;
        {
            const float lam = expf(-T / TAU_S);
            Bits pred, kept;
            for (int i = 0; i < nb; i++) {
                kept.set(i, hits[i] && (!keep || keep[i]));
                pred.set(i, peak(a1, b1, nb, i));
            }
            accumulate(0, pred, kept, nb, lam);
            if (L >= 1 && L <= SEG_MAX)
                for (int i = 0; i < L; i++) kept.set(i, seg[i] && segKeep[i]);
            for (int c = 0; c < NC; c++) {
                if (!cand_[c].on || !awake(c, nb) || !fits(c, L)) continue;
                for (int i = 0; i < L; i++) pred.set(i, peakAt(c, cand_[c].ptr + i));
                accumulate(c + 1, pred, kept, L, lam);
            }
        }
        haveScore_ = true;
        // (2) the choice
        choose(nb, T);
        // (3) S3's novelty
        if (novel) novelty();
        // (4) learn, (5) advance
        for (int c = 0; c < NC; c++)
            if (cand_[c].on && awake(c, nb) && fits(c, L)) learn(c, seg, L, segKeep);
        advance(toNext);
    }
    // A segment candidate c learns and is scored on: 1 to SEG_MAX bins, no longer than its bar.
    bool fits(int c, int L) const { return L >= 1 && L <= SEG_MAX && L <= cand_[c].n; }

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
        for (int i = 0; i < nb; i++) pred[i] = peakAt(c, from + i);
    }
    // Candidate c predicts a hit at bar bin j (circularly).
    bool peakAt(int c, int j) const {
        const int n = cand_[c].n;
        return peak(alpha_ + cand_[c].off, beta_ + cand_[c].off, n, ((j % n) + n) % n);
    }

    // S3's 1x predicted hits on its own counts (nb bins, circular).
    static void predict1x(const uint16_t* a, const uint16_t* b, int nb, bool* pred) {
        for (int i = 0; i < nb; i++) pred[i] = peak(a, b, nb, i);
    }

    // The maximum one-to-one matching of hits and predictions within +-1 bin, not circular: each hit in turn takes the
    // first free prediction at or after its left neighbour (optimal for unit intervals on a line).
    template <class H, class P>
    static int matches(const H& hits, const P& pred, int nb) {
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
    // A predicted hit at bin j of an n-bin circular pattern: learned at least once, >= left, > right, p >= 0.4
    // ((a + 0.5)/(n + 1) >= 2/5 <=> 5 (a + 128) >= 2 (a + b + 256) in Q8).
    static bool peak(const uint16_t* a, const uint16_t* b, int n, int j) {
        if ((uint32_t)a[j] + b[j] == 0) return false;
        const int l = (j + n - 1) % n, r = (j + 1) % n;
        return pGe(a[j], b[j], a[l], b[l]) && pGt(a[j], b[j], a[r], b[r]) && 5 * pnum(a[j]) >= 2 * pden(a[j], b[j]);
    }

    void accumulate(int k, const Bits& pred, const Bits& hits, int nb, float lam) {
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

    // Learn one cycle's hits at the pointer, with S3's snap inside the segment (a hit moves one bin, within the
    // cycle's bins only, to a neighbour that isn't hit and expects a hit more than its own bin), then the counts
    // and S3's ceiling. A hit the kick gate drops (keep[i] false) still takes part in the snap and is learned as a miss
    // where it lands.
    void learn(int c, const Bits& hits, int nb, const Bits& keep) {
        const int n = cand_[c].n, ptr = cand_[c].ptr;
        uint16_t* a = alpha_ + cand_[c].off;
        uint16_t* b = beta_ + cand_[c].off;
        Bits lb = hits, kb;
        for (int i = 0; i < nb; i++) kb.set(i, hits[i] && keep[i]);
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
            if (best != i) {
                lb.set(i, false);
                lb.set(best, true);
                kb.set(best, keep[i]);
                kb.set(i, false);
            }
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
