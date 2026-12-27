#pragma once
// Part C's Design 1: a bar-cycle filter for K_soft's cycle (docs/COUPLED_RHYTHM_PLAN_2026_12.md, 5.3-D1, Part C's "Design 1";
// owner-approved 2026-12-26). Reported only, behind the runtime setting `barcycle` (off: the chips' default) and the
// harness's --bar-cycle=off|on. It sets no phase and no tempo: the tracker keeps its period in force, its phase, the
// BPM, K_snare's cycle and K_gate's switch-rate cue. It chooses only the cycle K_soft folds on (K_soft itself and
// K_gate's K_soft half), which today is the tracker's period times barMultiple().
//
// Why (plan section 9, "What limits K_snare now" and "Recall and a bar-long memory, together"): the largest remaining
// pattern-lock gain is the period family the bar-long fold folds on. 75% of the tracker's period switches are
// cross-family (3:2, 5:4, 8:5), and the same fold told the beat's family scored 0.384 against 0.345 label-free. Five
// label-free period choosers failed because they chose the tracker's period; this one chooses only the fold's cycle,
// from the fold's own prequential record.
//
// HYPOTHESES. At each tempo decision AudioTracker collapses pass 2's scored candidates into at most N bar-length
// hypotheses, one per period family (collapse()):
//   - a candidate's beat is its period over its multiplier (a syncopation-derived bar's beat is its derived beat);
//   - octave levels are one family: beats are compared at one canonical level, the power of two in [BEAT_LO, BEAT_HI)
//     frames (94-188 BPM), within TOL (RhythmSignals' 4%, cross-multiplied), so a beat and its bars can't flap;
//   - the family's beat is its best-scoring member's; its score is that member's pass-2 score;
//   - the families are kept by score, the tracker's own family (the candidate in force) always among them;
//   - two hypotheses whose bars coincide (within TOL: e.g. three beats of 26.8 and four of 40.2, 161 frames) are one
//     hypothesis (merge()): their folds are the same predictor (the fold is circular), so no score can part them, and
//     two copies would split the weight and leave the switch between them to the prior alone (the gate's ABA section
//     B held the old label 10 s after the tracker had moved). Hedge on two identical experts is Hedge on one with the
//     summed weight; the tracker's slot is the one kept, else the heavier.
// THE TATUM'S PROPOSAL (owner, 2026-12-26; plan 5.3-D1's amendment). The tracker's candidates hold a returning rhythm only
// once the ACF's 12.7 s have turned over; the tatum (4.1 s) finds its family sooner. So at a decision with a tatum its own
// family enters too (propose()), with the duple bar, unless a kept family already is that beat with a duple bar: the
// duple/triple test isn't asked, since it reads the same old ACF (it called the return triple, whose bar is the old
// family's, and the two merged). Its beat is measured again at two and four beats (Tatum::refined). It enters at alpha pi
// like any new family, and the scores decide. When the candidates come to list the same beat and metre, or stop listing
// it, the hypothesis keeps its slot and its weight.
// Each hypothesis's bar is its beat times barMultiple (barMult(): the power of two that brings it into 1.5-3 s,
// PatternLockSignal::barMultiple's rule), or three beats times barMultiple when Davies & Plumbley's duple/triple test
// says triple (2006: triple when r(3b) + r(6b) beats r(2b) + r(4b), the ACF at the beat's multiples), read by
// AudioTracker at the decision's snapshot (acfMetre) with two changes, each found by the synthetic gate:
//   - each r(kb) is the normalised unbiased ACF summed over the WIN integer lags around kb (floor(kb) - 1 to
//     floor(kb) + 2): at a fractional multiple the frame grid splits the hit pairs between two lags, so one lag (or an
//     interpolation) reads a narrow-peaked source low at one multiple and high at another (four-on-the-floor read as
//     triple on every report);
//   - the three ACF sources are pooled and triple needs the difference above Z_TRIPLE standard errors (the large-lag
//     bound, each lag 1/sqrt(N): Bartlett 1946), so a beat-periodic signal, whose four sums tie, keeps the duple bar
//     rather than a coin toss (triple()).
// Nothing assumes 4/4: a 3/4 whose bar shows in the ACF takes the 3-beat bar.
//
// PHASE. Each hypothesis carries its cycle (its bar's start, startQ4, and the bar) and a whole-16th offset from the
// tracker's phase (off: the hypothesis's 16ths, beat / 4, from the tracker's cycle start at the last report, modulo the
// bar). The tracker's own family's cycle is re-expressed at each cycle report as the tracker's cycle start plus whole
// 16ths (snapTracker), so it follows every phase correction the tracker makes; another family's bar is not commensurate
// with the tracker's grid, so its cycle runs on from where it entered and its offset is reported to the nearest 16th.
// There is one phase: Design 1 never sets it. The fold is circular, so its forecast for a time doesn't depend on
// where its epochs are anchored: the anchor only says which cycles are scored.
//
// SCORING, prequential (Dawid 1984; Gneiting & Raftery 2007). At the end of each of its own cycles (LATE frames after,
// once the snare score has decided every candidate in it) a hypothesis is scored (PatternLockSignal::barStep):
//   - the forecast: K_soft's rule on the epochs before the cycle only (the fold of the pHit-weighted candidates at the
//     bar: up to 12 epochs within 792 frames, the Winsorized recency-weighted mean per bin, its CV blend toward the
//     fold's mean; the min-max and peak rule after it only shape the lock's input), f_j in [0, 1];
//   - the target: the same cycle's candidates read as one more epoch at the same bins, y_j = the hit score's p (the
//     un-biased shadow picker's candidates, never the biased picker's onsets);
//   - the score: Brier's, a bounded proper score, as its excess over the no-hit forecast (f - y)^2 - y^2 = f^2 - 2 f y
//     per bin, in [-1, 1], times the bar's frames per bin. The no-hit term is the same for every hypothesis at a frame,
//     so hypotheses scored over different cycles compare (each frame is scored once by each, in time).
//   The scored cycle never enters its own fold; the prediction never feeds the target (nothing here reaches the
//   picker or the snare score). The fold is spread over frames: a pass for the fold's mean (the CV blend's), then a
//   pass for the score, at most READS (bin, epoch) reads a frame, one hypothesis at a time. Cost (host bench, x86
//   cycles, the per-frame minimum over 7 runs): READS = 64 takes at most 8000 a frame, every cycle of every
//   hypothesis scored, 46 frames after its end on average; 256 takes 27000 a frame, 48 falls behind (scores skipped).
//
// WEIGHTS. Hedge's log-weights (Freund & Schapire 1997): lw -= ETA x loss, ETA = 2, the squared loss's mixability
// constant on [0, 1] (Vovk 2001). At each cycle report, fixed share with a related-strategies prior (Herbster & Warmuth
// 1998; Koolen & de Rooij 2013): w <- (1 - alpha) w + alpha pi, alpha = the tracker's cycle / 16 s (one switch per 16 s
// of the tracker's cycles), pi the prior over the hypotheses present: RHO on the tracker's own family, (1 - RHO) /
// (N - 1) on each other, each times H2's soft factor (TatumPeriod::factor at the decision's snapshot: 1 with no tatum,
// else a Gaussian in the family's beat's distance in octaves from the tatum vote's binary family; held at 4 bits,
// 1/16 to 1, so it is a prior factor and never a veto), normalised. A move within a family is free (octaves are collapsed). A cross-
// family switch costs alpha. A new family enters at alpha pi (the share fixed share gives a strategy it switches to),
// all of them at pi at the first decision. So weak evidence keeps the tracker's family. Its bar is
// today's K_soft bar when the tracker's period is a power of two of its beat and the test reads it duple; three beats of
// 36 (108 frames, today's bar) are read as four (144) or, triple, as three. The switching prior accumulates evidence on the fold's cycle; it is not a hold on the tracker's
// period (Klapuri, Eronen & Astola 2006's continuity prior on the tracker's own period is the opposite, and not used).
//
// OUTPUT. The hypothesis of largest weight (ties: the tracker's family, then the lowest slot) is the cycle K_soft folds
// on at each cycle report: its bar (barF()), read over the tracker's cycle in force (tiled when the tracker's cycle is
// longer). When that bar is within TOL of today's (the tracker's period times barMultiple), today's exact value is
// used, so the tracker's own family folds exactly as today.
//
// State (R6, the owner's +64 B for this design): 4 x 12 B of hypotheses, 8 B of the spread fold's sums, 8 B shared
// (64 B, asserted).
// C++11 (the nRF52840 core's gnu++11); no NaN (-Ofast): "none" is a flag or a negative index; logs of positives only.
//
// Must-fail mutants (BC_MUTANT, tests/unit/test_bar_cycle.cpp and tests/tracker/bar_gate.cpp; 0 in every real build):
//   1 the scored cycle inside its own fold (a leak), 2 hard events (every candidate weighs 1, fold and target),
//   3 no octave collapse (each period level its own family), 4 alpha = 0 (no share, a new family enters at 0),
//   5 a flat prior (every hypothesis present weighs the same), 6 the target from the biased picker's onsets,
//   7 the tatum never proposes (the design before the amendment), 8 a proposal the candidates come to list starts again,
//   9 two bars an octave apart merged as one, 10 a proposal refined across the canonical edge keeps its beats, 11 a twin enters again
// at every decision, 12 a metre flip keeps the weight, 13 a stale H2 factor.

#include <math.h>
#include <stdint.h>
#include <string.h>

#ifndef BC_MUTANT
#define BC_MUTANT 0
#endif

class BarCycle {
    friend struct BarCycleTest;
    friend class PatternLockSignal;

public:
    static constexpr int N = 4;              // hypotheses kept
    static constexpr int MAX_FAM = 12;       // families gathered at a decision before the cut to N (AudioTracker's stack)
    static constexpr float TOL = 0.04f;      // RhythmSignals::FAMILY_TOL (asserted there)
    static constexpr float BEAT_LO = 20.0f;  // the canonical beat level, frames: [20, 40), 188-94 BPM
    static constexpr float BEAT_HI = 40.0f;
    static constexpr float BAR_MIN_F = 93.75f;   // 1.5 s at 62.5 frames a second
    static constexpr float RHO = 0.5f;           // the tracker's own family's prior
    static constexpr float ETA = 2.0f;           // the squared loss's mixability constant on [0, 1]
    static constexpr float SHARE_FRAMES = 1000.0f;   // 16 s at 62.5 frames a second: alpha = cycle / 16 s
    static constexpr float ALPHA_MAX = 0.5f;
    static constexpr float LW_FLOOR = -60.0f;   // a weight of e^-60: never chosen, finite (no -inf under -Ofast)
    static constexpr int LATE = 5;              // PatternLockSignal::LATE: stage D's delay + its same-hit margin
    static constexpr int READS = 64;            // (bin, epoch) fold reads a frame (the spread; see the cost note above)
    static constexpr uint8_t NONE = 0xFF;
    static constexpr int Q4 = 16;               // the cycles' clock: 1/16 frame, mod 2^16 (4096 frames)
    static constexpr int WIN = 4;               // the ACF lags summed around each multiple of the beat (acfMetre)
    static constexpr float Z_TRIPLE = 2.0f;     // standard errors the triple sums must lead by

    // One of pass 2's scored candidates (AudioTracker::acfScoreCandidates): its fractional period, multiplier and
    // pass-2 score (< 0: not scored).
    struct Cand {
        float periodF;
        float score;
        uint8_t mult;
    };
    // A family at one decision (collapse()): its canonical beat and best score, then (AudioTracker) the duple/triple
    // verdict and the bar's beats, and H2's factor in (0, 1].
    struct Family {
        float beat;
        float score;
        float h2;
        uint8_t mult;   // the bar's beats: barMult(beat) (duple) or 3 barMult(3 beat) (triple)
        bool triple;
        bool tatum;     // proposed by the tatum (propose()), not one of the tracker's candidates
    };

    // --- the families (static: AudioTracker's decision) ---
    static bool within(float x, float y) { return fabsf(x - y) <= TOL * y; }
    // The beat at the canonical level: the power of two that brings it into [BEAT_LO, BEAT_HI) (0 for none).
    static float canonical(float beat) {
        if (!(beat > 0.5f)) return 0.0f;
        if (BC_MUTANT == 3) return beat;   // mutant 3: no octave collapse
        while (beat < BEAT_LO) beat *= 2.0f;
        while (beat >= BEAT_HI) beat *= 0.5f;
        return beat;
    }
    // Two canonical beats of one family: equal within TOL, or one level apart across the canonical range's edge.
    static bool famEq(float a, float b) {
        if (!(a > 0.0f && b > 0.0f)) return false;
        if (BC_MUTANT == 3) return within(a > b ? a : b, a > b ? b : a);
        const float hi = a > b ? a : b, lo = a > b ? b : a;
        return within(hi, lo) || within(hi, 2.0f * lo);
    }
    // Two bars that coincide. Not famEq: bars of 94.5 and 184 frames are nearly an octave apart, two different folds.
    static bool sameBar(float a, float b) {
        if (BC_MUTANT == 9) return famEq(a, b);   // mutant 9: an octave merges
        return a > b ? within(a, b) : within(b, a);
    }
    // The power of two that brings a period into 1.5-3 s (1 when longer): K_SOFT's own rule too
    // (PatternLockSignal::barMultiple).
    static int barMult(float periodF) {
        int q = 1;
        while (q < 64 && periodF * (float)q < BAR_MIN_F) q *= 2;
        return q;
    }
    // Davies & Plumbley 2006's duple/triple test: d = (W3 + W6) - (W2 + W4), each W the normalised ACF summed over WIN
    // lags around that multiple of the beat, pooled over the sources read (var: their d's variance under no metric
    // periodicity, 4 WIN / N per source); triple when d leads by Z_TRIPLE standard errors. No source read: duple.
    static bool triple(float d, float var) { return var > 0.0f && d > Z_TRIPLE * sqrtf(var); }
    static float metreVar(int count) { return count > 0 ? (float)(4 * WIN) / (float)count : 0.0f; }
    // The bar's beats for a family: duple, its beat's barMult; triple, 3 times barMult(3 beat).
    static uint8_t barBeats(float beat, bool tri) {
        return (uint8_t)(tri ? 3 * barMult(3.0f * beat) : barMult(beat));
    }

    // Collapses n candidates into at most N families, best score first, the decided candidate's family (index
    // `decided` into cands; -1: none) always kept; its index into out goes to trk (-1: none). Candidates with a score
    // below 0 are skipped. Returns the families written.
    static int collapse(const Cand* cands, int n, int decided, Family* out, int& trk) {
        Family all[MAX_FAM];
        int nf = 0;
        trk = -1;
        // candidates in score order (selection: n <= ACF_MAX_CANDIDATES)
        bool used[64] = {false};
        const int nn = n < 64 ? n : 64;
        for (;;) {
            int bi = -1;
            for (int c = 0; c < nn; c++)
                if (!used[c] && cands[c].score >= 0.0f && (bi < 0 || cands[c].score > cands[bi].score)) bi = c;
            if (bi < 0) break;
            used[bi] = true;
            const Cand& c = cands[bi];
            const float b = canonical(c.periodF / (float)(c.mult ? c.mult : 1));
            if (!(b > 0.0f)) continue;
            int f = -1;
            for (int k = 0; k < nf && f < 0; k++)
                if (famEq(all[k].beat, b)) f = k;
            if (f < 0) {
                if (nf == MAX_FAM && bi != decided) continue;
                f = nf < MAX_FAM ? nf++ : MAX_FAM - 1;   // full: the tracker's family takes the last (worst) place
                Family& g = all[f];
                g.beat = b;
                g.score = c.score;
                g.h2 = 1.0f;
                g.mult = 0;
                g.triple = false;
                g.tatum = false;
            }
            if (bi == decided) trk = f;
        }
        // keep the N best (they are in score order); the tracker's family replaces the N-th when it is below
        int m = nf < N ? nf : N;
        for (int k = 0; k < m; k++) out[k] = all[k];
        if (trk >= m) {
            out[m - 1] = all[trk];
            trk = m - 1;
        }
        return m;
    }

    // The tatum's own family ("THE TATUM'S PROPOSAL") at its vote (frames; <= 0: no tatum), given the decision's nf
    // families with their bars set. False: nothing to propose.
    static bool propose(const Family* f, int nf, float vote, Family& out) {
        const float b = canonical(vote);
        if (BC_MUTANT == 7 || !(b > 0.0f)) return false;   // mutant 7: no proposal
        for (int i = 0; i < nf; i++)
            if (!f[i].triple && famEq(f[i].beat, b)) return false;
        out.beat = b;
        out.score = 0.0f;
        out.h2 = 1.0f;
        out.mult = barBeats(b, false);
        out.triple = false;
        out.tatum = true;
        return true;
    }
    // The proposal's beat measured again (Tatum::refined). It can cross the canonical range's edge (20.02 to 19.82 is
    // 39.64), so the bar's beats are set again with it.
    static void rebeat(Family& p, float beat) {
        const float b = canonical(beat);
        if (!(b > 0.0f)) return;
        p.beat = b;
        if (BC_MUTANT != 10) p.mult = (uint8_t)barBeats(b, p.triple);   // mutant 10: the beats of the vote's level kept
    }

    // --- the hypotheses ---
    void reset() { *this = BarCycle(); }
    bool on() const { return (flags_ & F_ON) != 0; }
    void setOn(bool v) {
        if (v == on()) return;
        reset();
        if (v) flags_ = (uint8_t)(flags_ | F_ON);
    }
    int count() const { return n_; }
    int chosen() const { return arg_ == NONE ? -1 : arg_; }
    int trackerFamily() const { return trk_ == NONE ? -1 : trk_; }
    int scoring() const { return cur_ == NONE ? -1 : cur_; }
    float beat(int h) const { return h_[h].beat; }
    int beats(int h) const { return h_[h].mult & BEATS; }
    bool tatum(int h) const { return (h_[h].mult & TATUM) != 0; }   // entered as the tatum's proposal
    float barF(int h) const { return h_[h].beat * (float)beats(h); }
    int offset16(int h) const { return h_[h].off; }
    float logWeight(int h) const { return h_[h].lw; }
    float h2(int h) const { return (float)(((h2_[h >> 1] >> ((h & 1) * 4)) & 15) + 1) / 16.0f; }
    // The weights normalised (sum 1 over the hypotheses present).
    void weights(float* w) const {
        float mx = 0.0f, W = 0.0f;
        for (int h = 0; h < n_; h++)
            if (h == 0 || h_[h].lw > mx) mx = h_[h].lw;
        for (int h = 0; h < n_; h++) W += (w[h] = expf(h_[h].lw - mx));
        for (int h = 0; h < n_; h++) w[h] /= W;
    }

    // A tempo decision's families (collapse(), with their bars and H2 factors) and the tracker's own (trk; -1: none),
    // at `frame`. tracker: the tracker's current cycle (frames) for alpha at a new family's entry.
    void onDecision(uint32_t frame, const Family* f, int nf, int trk, float trackerCycleF) {
        if (!on() || nf <= 0) return;
        const bool first = n_ == 0;
        bool matched[N] = {false, false, false, false};
        uint8_t newTrk = NONE;
        const int nn = nf < N + 1 ? nf : N + 1;   // at most N candidates' families and the tatum's
        // who goes first: the tracker's family, the tatum's proposal, the rest in score order
        int order[N + 1], m = 0;
        for (int pass = 0; pass < 3; pass++)
            for (int i = 0; i < nn; i++) {
                const int rank = i == trk ? 0 : (f[i].tatum ? 1 : 2);
                if (rank == pass) order[m++] = i;
            }
        // the families already held keep their slots and weights: a candidate's family its own slot, a proposal its own.
        // Then across the two, when the metre agrees too: the candidates listing what the tatum proposed (or no longer
        // listing it) is the same hypothesis, so its weight carries over (mutant 8: it starts again). The same beat with
        // another metre is another hypothesis
        bool placed[N + 1] = {false, false, false, false, false};
        for (int k = 0; k < m; k++) {
            const Family& y = f[order[k]];
            int slot = -1;
            for (int h = 0; h < n_ && slot < 0; h++)
                if (!matched[h] && tatum(h) == y.tatum && sameMetre(h, y) && famEq(h_[h].beat, y.beat)) slot = h;
            for (int h = 0; h < n_ && slot < 0 && BC_MUTANT != 8; h++)
                if (!matched[h] && h != cur_ && famEq(h_[h].beat, y.beat) && sameMetre(h, y)) slot = h;
            if (slot < 0) continue;
            placed[k] = matched[slot] = true;
            if (slot != cur_) {   // the hypothesis being scored keeps its bar until its score is in
                h_[slot].beat = y.beat;
                h_[slot].mult = (uint8_t)(y.mult | (y.tatum ? TATUM : 0));
            }
            if (BC_MUTANT != 13 || slot != cur_) setH2(slot, y.h2);   // the prior's, not the scored bar's
            if (order[k] == trk) newTrk = (uint8_t)slot;
        }
        // then the new ones enter, unless their bar is one already held ("HYPOTHESES", merge()): a twin has no fold of
        // its own, and one that entered again at every decision (about every 6 frames) would pour alpha pi each time
        // into the hypothesis it merges with, evidence or none. The tracker's family takes that hypothesis over
        for (int k = 0; k < m; k++) {
            if (placed[k]) continue;
            const Family& f1 = f[order[k]];
            const bool isTrk = order[k] == trk;
            const int twin = first || BC_MUTANT == 11 ? -1 : heldBar(f1.beat * (float)f1.mult);   // the first: merge()
            if (twin >= 0) {
                matched[twin] = true;
                if (!isTrk) continue;
                newTrk = (uint8_t)twin;
                if (twin != cur_) {
                    h_[twin].beat = f1.beat;
                    h_[twin].mult = (uint8_t)(f1.mult | (f1.tatum ? TATUM : 0));
                }
                setH2(twin, f1.h2);
                continue;
            }
            const int slot = n_ < N ? n_++ : weakest(matched, newTrk != NONE ? newTrk : trk_, isTrk || f1.tatum);
            if (slot < 0) continue;
            matched[slot] = true;
            Hyp& y = h_[slot];
            y.beat = f1.beat;
            y.mult = (uint8_t)(f1.mult | (f1.tatum ? TATUM : 0));
            y.startQ4 = (uint16_t)(frame * Q4);
            y.off = 0;
            setH2(slot, f1.h2);
            const float pi = priorBase(isTrk) * (BC_MUTANT == 5 ? 1.0f : h2(slot));
            // the first decision: every family at its prior; later, at the share fixed share switches to it with
            const float a = first ? 1.0f : alpha(trackerCycleF);
            y.lw = a > 0.0f ? logf(a * pi) : LW_FLOOR;
            if (y.lw < LW_FLOOR) y.lw = LW_FLOOR;
            if (isTrk) newTrk = (uint8_t)slot;
        }
        trk_ = newTrk;
        merge();
        if (first) choose();
    }

    // H2's factor at this decision for every hypothesis held (factor(beat), in (0, 1]), before onDecision() sets the
    // listed families': one no longer listed would otherwise keep the factor of a tatum since gone.
    template <class F>
    void refreshH2(F factor) {
        if (BC_MUTANT == 13) return;   // mutant 13: the last listing's factor
        for (int h = 0; h < n_; h++) setH2(h, factor(h_[h].beat));
    }

    // A cycle report of the tracker (its cycle began `back` frames before `frame`, `periodF` frames long): the tracker's
    // family follows its phase, every offset is re-read, then fixed share and the choice.
    void onCycle(uint32_t frame, float back, float periodF) {
        if (!on() || n_ == 0) return;
        // the tracker's cycle start in Q4 (mod 2^16)
        const uint16_t sT = (uint16_t)(frame * Q4 - (uint32_t)lroundf(back * (float)Q4));
        if (trk_ != NONE && trk_ != cur_) {
            Hyp& y = h_[trk_];
            const float s16 = y.beat * 0.25f * (float)Q4;   // its 16th, Q4
            if (s16 > 0.5f) {
                const float d = (float)(int16_t)(uint16_t)(y.startQ4 - sT);
                const float k = floorf(d / s16 + 0.5f);
                y.startQ4 = (uint16_t)(sT + (uint16_t)(int16_t)lroundf(k * s16));
            }
        }
        for (int h = 0; h < n_; h++) {
            Hyp& y = h_[h];
            const float s16 = y.beat * 0.25f * (float)Q4;
            const int bar16 = 4 * beats(h);
            if (!(s16 > 0.5f) || bar16 <= 0) continue;
            const float d = (float)(int16_t)(uint16_t)(y.startQ4 - sT);
            int k = (int)floorf(d / s16 + 0.5f) % bar16;
            if (k < 0) k += bar16;
            y.off = (uint8_t)k;
        }
        share(alpha(periodF));
        choose();
    }

    // The hypothesis whose cycle has ended (LATE frames after its end, so every candidate in it is decided), round
    // robin from the last one scored; -1: none. A cycle far behind (a stalled clock) restarts at the present.
    int due(uint32_t frame) {
        const uint16_t now = (uint16_t)(frame * Q4);
        for (int k = 0; k < n_; k++) {
            const int h = (rr() + k) % n_;
            Hyp& y = h_[h];
            const float L = barF(h);
            if (!(L >= 2.0f)) continue;
            const float age = (float)(uint16_t)(now - y.startQ4) / (float)Q4;
            if (age > 4.0f * L + 64.0f) {
                y.startQ4 = now;
                continue;
            }
            if (age >= L + (float)LATE) return h;
        }
        return -1;
    }

    // The signal's clock jumped (PatternLockSignal::onFrame, a gap past its rings): every cycle starts at the present,
    // the weights stay.
    void restartCycles(uint32_t frame) {
        for (int h = 0; h < n_; h++) h_[h].startQ4 = (uint16_t)(frame * Q4);
        cur_ = NONE;
        flags_ = (uint8_t)(flags_ & ~F_PASS_B);
    }

    static float alpha(float cycleF) {
        if (BC_MUTANT == 4) return 0.0f;   // mutant 4: no share
        const float a = cycleF / SHARE_FRAMES;
        return a < 0.0f ? 0.0f : (a > ALPHA_MAX ? ALPHA_MAX : a);
    }

private:
    enum : uint8_t { BEATS = 0x7F, TATUM = 0x80 };   // Hyp::mult (a bar is at most 8 beats: canonical beats are >= 20)
    enum : uint8_t { F_ON = 1, F_PASS_B = 2, RR_SHIFT = 2, RR_MASK = 3 << 2 };
    int rr() const { return (flags_ & RR_MASK) >> RR_SHIFT; }
    struct Hyp {
        float beat = 0.0f;       // canonical, frames
        float lw = 0.0f;         // log-weight (normalised at each cycle report)
        uint16_t startQ4 = 0;    // the start of its cycle not yet scored, Q4 frames mod 2^16
        uint8_t mult = 0;        // the bar's beats (BEATS), and TATUM: entered as the tatum's proposal
        uint8_t off = 0;         // whole 16ths from the tracker's cycle start at the last report, modulo the bar
    };

    // Is a family's metre the held hypothesis's? The same beat duple and triple are two folds (mutant 12: one).
    bool sameMetre(int h, const Family& y) const { return BC_MUTANT == 12 || (beats(h) % 3 == 0) == y.triple; }
    // The hypothesis held with this bar (sameBar), -1: none.
    int heldBar(float bar) const {
        for (int h = 0; h < n_; h++)
            if (sameBar(barF(h), bar)) return h;
        return -1;
    }

    // The slot a new family takes when all are full: the lightest one not in this decision, never the tracker's (trk), the
    // chosen or the scored. must (the tracker's family, the tatum's proposal): then the lightest in this decision, so
    // one of the four always gives way. -1: none.
    int weakest(const bool* matched, uint8_t trk, bool must) const {
        int slot = -1;
        for (int pass = 0; pass < (must ? 2 : 1) && slot < 0; pass++)
            for (int h = 0; h < n_; h++) {
                if ((pass == 0 && matched[h]) || h == trk || h == arg_ || h == cur_) continue;
                if (slot < 0 || h_[h].lw < h_[slot].lw) slot = h;
            }
        return slot;
    }

    // Hypotheses with the same bar merge ("HYPOTHESES"): log-weights summed (log-sum-exp), the tracker's slot kept,
    // else the heavier; the slot being scored waits for its score (its bar is the scored one until then).
    void merge() {
        for (int h = 0; h < n_; h++) {
            for (int g = h + 1; g < n_; g++) {
                if (h == cur_ || g == cur_ || !sameBar(barF(h), barF(g))) continue;
                const bool keepH = h == trk_ || (g != trk_ && h_[h].lw >= h_[g].lw);
                const int k = keepH ? h : g, d = keepH ? g : h;
                const float hi = h_[k].lw > h_[d].lw ? h_[k].lw : h_[d].lw;
                h_[k].lw = hi + logf(expf(h_[k].lw - hi) + expf(h_[d].lw - hi));
                if (arg_ == d) arg_ = (uint8_t)k;
                drop(d);
                h = -1;   // the slots moved: start again
                break;
            }
        }
    }
    // The last slot moves into slot d (its H2 factor, and the tracker's, the chosen and the scored indices with it).
    void drop(int d) {
        const int last = n_ - 1;
        if (d != last) {
            h_[d] = h_[last];
            setH2(d, h2(last));
            if (trk_ == last) trk_ = (uint8_t)d;
            if (arg_ == last) arg_ = (uint8_t)d;
            if (cur_ == last) cur_ = (uint8_t)d;
        }
        h_[last] = Hyp();
        n_ = (uint8_t)last;
        if (rr() >= n_) flags_ = (uint8_t)(flags_ & ~RR_MASK);
    }

    void setH2(int h, float w) {
        int q = (int)(w * 16.0f + 0.5f) - 1;   // (0, 1] in 16ths: 1/16 .. 1
        q = q < 0 ? 0 : (q > 15 ? 15 : q);
        const int sh = (h & 1) * 4;
        h2_[h >> 1] = (uint8_t)((h2_[h >> 1] & ~(15 << sh)) | (q << sh));
    }
    // A hypothesis's prior before H2's factor: RHO for the tracker's family, (1 - RHO) / (N - 1) for another (mutant 5:
    // flat, every one 1).
    static float priorBase(bool tracker) {
        if (BC_MUTANT == 5) return 1.0f;
        return tracker ? RHO : (1.0f - RHO) / (float)(N - 1);
    }
    // The prior over the hypotheses present: RHO on the tracker's family, the rest (1 - RHO) / (N - 1) each, times H2's
    // factor, normalised. No tracker family (none at the last decision): every one (1 - RHO) / (N - 1).
    void prior(float* pi) const {
        float W = 0.0f;
        for (int h = 0; h < n_; h++) {
            W += (pi[h] = priorBase(h == trk_) * (BC_MUTANT == 5 ? 1.0f : h2(h)));
        }
        for (int h = 0; h < n_; h++) pi[h] /= W;
    }
    // Fixed share: w <- (1 - a) w / W + a pi, back to logs (normalised: their sum is 1).
    void share(float a) {
        float w[N], pi[N];
        weights(w);
        prior(pi);
        for (int h = 0; h < n_; h++) {
            const float x = (1.0f - a) * w[h] + a * pi[h];
            h_[h].lw = x > 0.0f ? logf(x) : LW_FLOOR;
            if (h_[h].lw < LW_FLOOR) h_[h].lw = LW_FLOOR;
        }
    }
    // The choice: the largest weight; ties go to the tracker's family, then the lowest slot.
    void choose() {
        int best = -1;
        for (int h = 0; h < n_; h++) {
            if (best < 0 || h_[h].lw > h_[best].lw || (h_[h].lw == h_[best].lw && h == trk_)) best = h;
        }
        arg_ = best < 0 ? NONE : (uint8_t)best;
    }
    // A hypothesis's score is in: its log-weight falls by ETA x loss, its next cycle begins.
    void scored(int h, float loss, bool counted) {
        Hyp& y = h_[h];
        if (counted) {
            y.lw -= ETA * loss;
            if (y.lw < LW_FLOOR) y.lw = LW_FLOOR;
        }
        y.startQ4 = (uint16_t)(y.startQ4 + (uint16_t)lroundf(barF(h) * (float)Q4));
        cur_ = NONE;
        const int next = (h + 1) % (n_ ? n_ : 1);
        flags_ = (uint8_t)((flags_ & ~RR_MASK) | (next << RR_SHIFT));
        flags_ = (uint8_t)(flags_ & ~F_PASS_B);
    }

    Hyp h_[N];
    float acc_[2] = {0.0f, 0.0f};   // the spread fold's sums: pass A the bins' means, pass B the score
    uint8_t n_ = 0, arg_ = NONE, trk_ = NONE, cur_ = NONE;
    uint8_t bin_ = 0, flags_ = 0;   // the spread fold's next bin; F_ON, F_PASS_B and the round robin's next slot
    uint8_t h2_[N / 2] = {0xFF, 0xFF};   // H2's factor per hypothesis, 4 bits each ((q + 1) / 16)
};
static_assert(BarCycle::N <= 4, "the round robin's slot is 2 bits of flags_");
static_assert(sizeof(BarCycle) <= 64, "Design 1's state: the owner's +64 B of R6");
