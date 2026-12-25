#pragma once
// 4c: S1's lock as the cycle (docs/COUPLED_RHYTHM_PLAN_2026_12.md 5.3c; Davies & Plumbley, IEEE TASLP 15(3), 2007: the
// context-dependent state holds the period once observations agree with it). A host switch first (mode(), a
// function-local static as PatternLockSignal::memBias(): nothing on the chips sets it, so they run OFF and decide as
// before); a chip setting only if the host screen passes.
//
// At each ACF decision, while RhythmSignals' S1 has a lock (lockOf(): locked() with its lockPeriod(); before the first
// lock lockPeriod() follows every decision, which is not a lock), the period in force is chosen only from the
// candidates in the lock's family:
//   FAMILY (1)  the lock's x1/x2/x4 family (RhythmSignals::sameFamily, 4% inclusive, cross-multiplied);
//   OWN (2)     the lock's own multiple (RhythmSignals::ratioOne), and when none is scored, its family (a secondary row:
//               holding the multiple lost -0.040 under K_gate, plan 9 "Holding the period under K_gate").
// None in the family, or no lock: every candidate (abstain), today's choice. Among those kept, today's rule picks:
// pass 2's running best (the highest score, the first of equal ones, in the candidates' order), kept here beside the
// tracker's own (AudioTracker::acfScoreCandidates offers each scored candidate that would improve a kept best). The
// lock is read once per decision, at the snapshot that lists its candidates (the newest S1 state before the decision,
// as the two-pass what-if read the newest decision strictly before the snapshot). A candidate is tested at its
// fractional period (the period it would put in force, and the value S1's window holds).
//
// S1 reads the unfiltered decision (s1Input()): pass 2's best before the filter, or no other family could ever reach
// S1's 60% and S1 could never switch (a self-locking loop). Everything else that reads the decision follows the period
// in force: the phase (and its snap on a period jump over 10%), the fold, the cycles, S3, the pattern lock signal, the
// BPM. RhythmSignals::onDecision's g is S1's input, so S2's agreement and the tatum mark (reported only, defined on the
// general estimate g) read the unfiltered decision too.
//
// Must-fail mutants (S1C_MUTANT, tests/unit/test_s1_cycle.cpp; 0 in every real build): 1 S1 fed the filtered decision,
// 2 no abstain (none in the family: no candidate, the last period kept), 3 FAMILY reading the own multiple first (as
// OWN), 4 the lock read from lockPeriod() alone (S1's estimate before it has locked).
//
// C++11 (the nRF52840 core's gnu++11); no NaN (-Ofast): "none" is a negative score or a 0 lock.

#include <stdint.h>

#include "RhythmSignals.h"

#ifndef S1C_MUTANT
#define S1C_MUTANT 0
#endif

class S1Cycle {
public:
    enum Mode : uint8_t { OFF = 0, FAMILY = 1, OWN = 2, MODES = 3 };
    // What a decision put in force: OFF and NO_LOCK and ABSTAIN today's choice (the unfiltered best), IN_FAMILY and
    // IN_OWN a kept best, NONE no candidate (mutant 2 only).
    enum Choice : uint8_t { C_OFF = 0, C_NO_LOCK = 1, C_ABSTAIN = 2, C_FAMILY = 3, C_OWN = 4, C_NONE = 5 };

    // One scored candidate as pass 2 keeps its running best (AudioTracker's acfBest* fields).
    struct Best {
        float score = -1.0f;   // < 0: none
        float strength = 0.0f;
        float periodF = 0.0f;
        float accentBin = 0.0f;
        int16_t period = 0;
        uint8_t source = 0;
        uint8_t multiplier = 1;
        bool derived = false;
    };

    // The host switch (a function-local static: the class's size is unchanged; the chips run OFF).
    static Mode& mode() {
        static Mode m = OFF;
        return m;
    }

    // S1's lock: its period while locked, else 0.
    static float lockOf(const RhythmSignals& rs) {
        if (S1C_MUTANT == 4) return rs.lockPeriod();
        return rs.locked() ? rs.lockPeriod() : 0.0f;
    }

    // What S1 reads at a decision: the unfiltered best's period (0: no candidate), never the one in force.
    static float s1Input(float unfilteredPeriodF, float inForcePeriodF) {
        return S1C_MUTANT == 1 ? inForcePeriodF : unfilteredPeriodF;
    }

    // A decision's snapshot: the mode and the lock in force for it (0: none). The kept bests start empty.
    void begin(Mode m, float lock) {
        mode_ = m;
        lock_ = (m != OFF && lock > 0.0f) ? lock : 0.0f;
        fam_ = Best();
        own_ = Best();
        choice_ = m == OFF ? C_OFF : C_NO_LOCK;
    }

    // A scored candidate at periodF with this score would become a kept best (the caller then offers it whole).
    bool wants(float periodF, float score) const {
        if (!(lock_ > 0.0f)) return false;
        if (score > fam_.score && RhythmSignals::sameFamily(periodF, lock_)) return true;
        return ownFirst() && score > own_.score && RhythmSignals::ratioOne(periodF, lock_);
    }

    void offer(const Best& b) {
        if (!(lock_ > 0.0f)) return;
        if (b.score > fam_.score && RhythmSignals::sameFamily(b.periodF, lock_)) fam_ = b;
        if (ownFirst() && b.score > own_.score && RhythmSignals::ratioOne(b.periodF, lock_)) own_ = b;
    }

    // The decision, once every candidate is scored: which best is in force. inForce() is the kept best for C_FAMILY
    // and C_OWN, nullptr otherwise (today's choice, or none for C_NONE).
    Choice decide() {
        if (mode_ == OFF) choice_ = C_OFF;
        else if (!(lock_ > 0.0f)) choice_ = C_NO_LOCK;
        else if (ownFirst() && own_.score >= 0.0f) choice_ = C_OWN;
        else if (fam_.score >= 0.0f) choice_ = C_FAMILY;
        else choice_ = S1C_MUTANT == 2 ? C_NONE : C_ABSTAIN;
        return choice_;
    }
    const Best* inForce() const {
        return choice_ == C_OWN ? &own_ : (choice_ == C_FAMILY ? &fam_ : nullptr);
    }

    Choice choice() const { return choice_; }
    float lock() const { return lock_; }
    Mode currentMode() const { return mode_; }

private:
    bool ownFirst() const { return mode_ == OWN || (S1C_MUTANT == 3 && mode_ == FAMILY); }

    Best fam_, own_;
    float lock_ = 0.0f;
    Mode mode_ = OFF;
    Choice choice_ = C_OFF;
};
