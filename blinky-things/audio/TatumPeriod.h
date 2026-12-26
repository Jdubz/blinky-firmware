#pragma once
// H2: the hi-hat grid (tatum) as period evidence (docs/COUPLED_RHYTHM_PLAN_2026_12.md 5.3h; the tatum is plan 4.16's,
// Tatum.h). A chip setting (AudioTracker::tatumPeriod, serial `tatumperiod`, runtime only, OFF by default: the chips
// decide as before until it is set), so part C can run it on the chips.
//
// Published basis (plan 4.16 "What the published methods say"):
// - Klapuri, Eronen & Astola, IEEE TASLP 14(1), 2006: the tatum is the fastest pulse whose multiples explain the
//   others; the tactus is a small whole number of tatums, favouring 2 and 4 (their g(x)); the tactus-tatum relation is
//   what fixes the beat's metrical level (flat g: tactus 73 -> 68, their Table IV). The measure is a separate relation
//   to the tactus (their f), not to the tatum.
// - Seppaenen, Eronen & Hiipakka, ISMIR 2006: the beat/tatum ratios 2, 4, 6, 8 favoured over the odd ones.
// - Gouyon 2005: swung and triplet hats move the tatum to a third of the beat (this filter's known limit, below).
// - Peeters, EURASIP 2007: a ratio constraint helps on some material and hurts on other, so the coupling abstains
//   wherever the tatum isn't measured and is judged per track.
//
// At each ACF decision, when the tatum is present at the decision's snapshot (Tatum::compute on the high band's last
// 4.1 s), the period in force is chosen only from the candidates the tatum supports:
//   BEAT (1)    the candidate's beat, its period over its multiplier (pass 2's beat hypothesis, the one the tempo
//               prior scores), is in the tatum vote's x1/x2/x4 family (Tatum::inVoteFamily): the beat is a binary
//               multiple of the grid. The multiplier (x1..x4, x3 included) stays free: the tatum says nothing about
//               the bar, so no metre is assumed (owner: never assume 4/4). A 3:2, 5:4 or 8:5 beat (6, 5 or 6.4
//               sixteenths) fails it.
//   PERIOD (2)  the whole period in the vote's family, after halving it into the beat range (plan 4.16's what-if H2,
//               a secondary row): binary at every level, so a three-beat bar fails too (it assumes a duple metre).
// Among the candidates kept, today's rule picks: pass 2's running best (the highest score, the first of equal ones),
// kept here beside the tracker's own, as S1Cycle keeps its lock's. Each candidate is tested at its fractional period.
// No tatum (ABSENT: the window not full, no supported peak, silence), or no kept candidate scored (ABSTAIN): every
// candidate, today's choice. Hats never become a target (R2): the high band only marks candidates; pass 2 still folds
// the bass sources, the accent fold the bass flux, and nothing is scored against hats.
//
// With 4c (S1Cycle) on as well: H2 is evidence, not the decision's own history, so S1 reads H2's decision (the best
// kept here, or today's on abstain), and 4c chooses only among the candidates H2 keeps while H2 is acting (no loop:
// tau never reads a decision).
//
// The known limit (plan 4.16, H2's risk): a triplet tatum (swung or shuffled hats, 12/8) doubles to 4/3 of the beat, so
// the true beat fails; the filter then abstains unless a 4/3-beat candidate was listed. No reviewed track swings more
// than 25 ms (plan 4.22).
//
// Must-fail mutants (TP_MUTANT, tests/unit/test_tatum_period.cpp; 0 in every real build): 1 BEAT reading the whole
// period (PERIOD's test: assumes the metre), 2 no abstain (none kept: no candidate, the last period kept), 3 H1 standing
// in for the vote's family (Tatum::ok: whole multiples of the grid, so 6 sixteenths pass), 4 tau kept from an earlier
// decision when absent at this one, 5 the beat at the integer period over the multiplier; for the soft factor, 6 no
// tatum weighing 0 instead of 1, 7 the factor as the hard test (1 in the family, 0 outside).
//
// The soft factor (factor(); for part C's Design 1, the bar-cycle filter, which reads it as one prior factor among
// others and is never bound by it): the same evidence as a weight in (0, 1] per candidate beat. 1 with no tatum. Else a
// Gaussian in the beat's distance d, in octaves, from the nearest power-of-two multiple of the tatum's vote:
// exp(-d^2 / (2 SIGMA^2)). Klapuri, Eronen & Astola 2006 model the tactus-tatum relation as a Gaussian mixture about
// whole ratios, favouring 2 and 4. Their weights and widths are a hand-set figure, so none are copied: the components
// here are the binary ones H2 tests, and SIGMA is T1's 4% (log2 1.04 octaves), so the hard test's edge is one SIGMA
// (weight 0.61). A 3:2, 5:4 or 8:5 beat is 0.32-0.42 octaves from the family and weighs below 1e-6; the weight never
// reaches 0 (at most 0.5 octaves away, so exp(-39), a normal float).
//
// C++11 (the nRF52840 core's gnu++11); no NaN (-Ofast): "none" is a negative score.

#include <stdint.h>

#include "S1Cycle.h"
#include "Tatum.h"

#ifndef TP_MUTANT
#define TP_MUTANT 0
#endif

class TatumPeriod {
public:
    enum Mode : uint8_t { OFF = 0, BEAT = 1, PERIOD = 2, MODES = 3 };
    // What a decision put in force: OFF, ABSENT and ABSTAIN today's choice (the running best); KEPT the best kept here
    // (equal to today's or not); NONE no candidate (mutant 2 only).
    enum Action : uint8_t { A_OFF = 0, A_ABSENT = 1, A_ABSTAIN = 2, A_KEPT = 3, A_NONE = 4 };
    using Best = S1Cycle::Best;

    // A decision's snapshot: the mode and the tatum as measured there (have false: absent). The kept best starts empty.
    void begin(Mode m, bool have, float tau) {
        mode_ = m < MODES ? m : OFF;
        if (TP_MUTANT == 4 && !have && haveTau_) have = true, tau = tau_;   // mutant 4: a stale tau
        haveTau_ = mode_ != OFF && have && tau > 0.0f;
        tau_ = haveTau_ ? tau : 0.0f;
        best_ = Best();
        action_ = mode_ == OFF ? A_OFF : A_ABSENT;
    }

    // Does the filter act at this decision (a mode on and the tatum present)?
    bool acting() const { return haveTau_; }

    // Does a candidate at periodF (its fractional period) with this multiplier pass the mode's test? false when not
    // acting.
    bool passes(float periodF, int period, int multiplier) const {
        if (!haveTau_ || !(periodF > 0.0f) || multiplier < 1) return false;
        if (TP_MUTANT == 3) return Tatum::ok(periodF, tau_);
        if (mode_ == PERIOD || TP_MUTANT == 1) return Tatum::inVoteFamily(periodF, tau_);
        const float beat = (TP_MUTANT == 5 ? static_cast<float>(period) : periodF) / static_cast<float>(multiplier);
        return Tatum::inVoteFamily(beat, tau_);
    }

    // A scored candidate that would become the kept best (the caller then offers it whole).
    bool wants(float periodF, int period, int multiplier, float score) const {
        return score > best_.score && passes(periodF, period, multiplier);
    }
    void offer(const Best& b) {
        if (wants(b.periodF, b.period, b.multiplier, b.score)) best_ = b;
    }

    // Once every candidate is scored: which best is in force. inForce() is the kept best for A_KEPT, else nullptr
    // (today's choice, or none for A_NONE).
    Action decide() {
        if (mode_ == OFF) action_ = A_OFF;
        else if (!haveTau_) action_ = A_ABSENT;
        else if (best_.score >= 0.0f) action_ = A_KEPT;
        else action_ = TP_MUTANT == 2 ? A_NONE : A_ABSTAIN;
        return action_;
    }
    const Best* inForce() const { return action_ == A_KEPT ? &best_ : nullptr; }

    Action action() const { return action_; }
    Mode currentMode() const { return mode_; }
    // The soft factor (above): a pure function of a tatum measurement and a beat in frames (> 0), so it needs no state.
    static constexpr float SIGMA_OCT = 0.056583528f;   // log2(1.04)
    static float factor(const Tatum::Measured& m, float beatF) {
        if (!m.have) return TP_MUTANT == 6 ? 0.0f : 1.0f;
        if (TP_MUTANT == 7) return Tatum::inVoteFamily(beatF, m.tau) ? 1.0f : 0.0f;
        const float x = log2f(beatF / Tatum::vote(m.tau));
        const float d = x - floorf(x + 0.5f);
        return expf(-(d * d) / (2.0f * SIGMA_OCT * SIGMA_OCT));
    }
    bool hasTau() const { return haveTau_; }
    float tau() const { return tau_; }
    const Best& kept() const { return best_; }

private:
    Best best_;
    float tau_ = 0.0f;
    bool haveTau_ = false;
    Mode mode_ = OFF;
    Action action_ = A_OFF;
};
