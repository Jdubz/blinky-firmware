#pragma once

// Sidechain pumping as kick evidence (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.19; reported only).
//
// In much EDM the bass and pads duck under each kick (sidechain compression), and a bass note doesn't duck itself.
// Each un-biased kick event's `duck` is the pad band's dip after it, in dB against the band's own level before it, so
// it is scale-free. A label-free, causal rule says whether pumping is in force and which events it would reject.
// Nothing on the chip reads it (R1).
//
// No detector is published: Broevig-Hanssen 2020 describes kick-keyed pumping qualitatively, with no time constants
// (research 2.4; literature 1.4). The measure is M3's (plan 4.15, frozen), which separated kicks from bass-only events
// on the pad band on 11 of 14 reviews. The rule is the 4.19 L5 study's, set on the synthetic A1, A12 and A12p only.
//
// Per spectral frame: the pad band's level L = 20 log10 of its mean pre-compressor magnitude (FFT bins 7-19, about
// 410-1220 Hz: the frame dump's bands 3-5, each band mean weighted by its bin count), kept in a ring of RING frames.
//
// Per kick event at frame e (its onset is e less the kick events' known lag, 21.7 ms; frame f ends at f/62.5 s), from
// M3's definition in seconds turned into whole frames (none of its bounds falls on a frame: no ties):
//   pre      the median of L over e-7..e-2 (the frames that end at most 100 ms before the onset, and not after it)
//   window   e+2 .. e+17 (frame centres from 30 to 300 ms after the onset), cut at e2-1 when the next event e2 is at
//            most e+18 (its onset comes first)
//   S        L over the window through a 3-frame running median, cut at the window's ends (a frame's transient, hat or
//            analysis null doesn't count)
//   late     the median of S from e+12 (e2-6 when cut): the window's last 96 ms, the return level
//   trough   the minimum of S before that
//   duck     max(0, min(pre, late) - trough): the level falls below where it was before the event and where it comes
//            back to. A decay that continues has no return, and a swell starts above pre: no dip. A window without
//            room for a trough and a return (the next event within about 130 ms) is unscored.
//   decided  on frame e+20, or e2+1 when cut: the frame holding the window's last centre has ended
// The rule, over the decided events in decision order:
//   in force  at least half of the last WINDOW (32) decided, scored events dipped more than THETA_DB (1 dB, strict)
//   rejected  an event decided not to dip while pumping was in force, from the events decided before it; an unscored
//             event is never rejected and doesn't count
//
// Why this dip and not the plan's first wording (pre less the minimum 30-300 ms after, through a minimum filter): on
// the synthetic A12, with no sidechain, that separated kicks from bass notes at AUROC 0.7-0.8. It read the bass line's
// own decay after a kick, the next kick's duck inside a bass note's 300 ms, and the frame analysis's beating (a 55 Hz
// note in 62.5 Hz bins of 16 ms frames swings its band level 20 dB at 7.5 Hz) as dips. The return condition, the window
// ending at the next event and the running median remove those. Their constants (3 frames, 96 ms) were set on A12p and
// A12 only (A12 0.55-0.57, A12p 1.0, over sub-frame anchor offsets), never on the reviews.
// Why half of 32 for the rule: on A12 a third of the events dip more than 1 dB from the bass line's own dynamics and the
// beating, on A12p (a 6 dB kick-keyed duck) half. A third over 16 events (the first choice) dropped 38% of A12's events;
// half over 32 drops 14% and keeps A12p's separation. The gate separates the two only partly: a limit of the rule.
//
// The one implementation (owner, 2026-12-09): C++, on both chips. No NaN: "not measured" is a has...() flag (the
// firmware core builds with -Ofast).

#include <math.h>
#include <stdint.h>

#include "EventBands.h"

// Must-fail mutants (tests/unit/test_pumping.cpp, built once per mutant by CI): 0 in every real build, where each
// `PUMP_MUTANT == n` test is a constant false the compiler removes.
#ifndef PUMP_MUTANT
#define PUMP_MUTANT 0
#endif

class Pumping {
public:
    static constexpr int NB = EventBands::NB;                 // the frame dump's bands (KickEvidence::bandMeans)
    static constexpr int PAD_LO = 3, PAD_HI = 6;  // bands [3, 6): FFT bins 7-19
    static constexpr int RING = 32;               // e-7 .. e+20: 28 frames held at a decision
    static constexpr int PRE_LO = 7, PRE_HI = 2;  // pre: e-7 .. e-2
    static constexpr int WIN_LO = PUMP_MUTANT == 2 ? 0 : 2;   // mutant 2: the window starts at the event
    static constexpr int WIN_HI = 17;             // e+17 uncut
    static constexpr int CUT_MAX = 18;            // a next event at most e+18 cuts the window at e2-1
    static constexpr int LATE_LO = 12;            // late from e+12, or e2-6 when cut
    static constexpr int LATE_CUT = 6;
    static constexpr int DECIDE = 20;             // decided on e+20, or e2+1 when cut
    static constexpr int PENDING = 4;             // events in flight: at most 2 (a cut event is decided the next frame)
    static constexpr int WINDOW = PUMP_MUTANT == 7 ? 16 : 32;
    static constexpr float THETA_DB = 1.0f;
    static constexpr float LEVEL_FLOOR = 1e-12f;  // true digital silence: log of 0; a real level is far above it
#ifdef BLINKY_HOST_HARNESS
    // Host only: the band read (the harness's --pump-band=low: bands [0, 2), FFT bins 1-4, M3's second band).
    static inline int hostLo = PAD_LO, hostHi = PAD_HI;
#endif

    // The pad band's level (dB) from the frame's 11 band means (each band's mean weighted by its bin count).
    static float level(const float bands[NB]) {
        float s = 0.0f;
        int n = 0;
#ifdef BLINKY_HOST_HARNESS
        const int lo = hostLo, hi = hostHi;
#else
        const int lo = PAD_LO, hi = PAD_HI;
#endif
        for (int b = lo; b < hi; b++) {
            const int w = EventBands::EDGES[b + 1] - EventBands::EDGES[b];   // its bins
            s += bands[b] * static_cast<float>(w);
            n += w;
        }
        const float m = s / static_cast<float>(n);
#if PUMP_MUTANT == 1
        return m * 1000.0f;   // mutant 1: the raw level, not relative (dB)
#else
        return 20.0f * log10f(m > LEVEL_FLOOR ? m : LEVEL_FLOOR);
#endif
    }
    // An event's frames, from its frame e and the next event's (cut: e2 at most e + CUT_MAX). The window is
    // [lo, hi] and late is [lateLo, hi]; early is [lo, lateLo - 1]. Exposed for the unit test, which derives them from
    // the definition in seconds.
    struct Frames { int64_t preLo, preHi, lo, hi, lateLo, decide; };
    static Frames frames(int64_t e, bool cut, int64_t e2) {
        Frames f;
        f.preLo = e - PRE_LO;
#if PUMP_MUTANT == 9
        f.preHi = e + WIN_HI;   // mutant 9: the baseline runs past the event, over the window
#else
        f.preHi = e - PRE_HI;
#endif
        f.lo = e + WIN_LO;
        f.hi = cut ? e2 - 1 : e + WIN_HI;
        f.lateLo = cut ? e2 - LATE_CUT : e + LATE_LO;
        if (f.lateLo < f.lo) f.lateLo = f.lo;
        f.decide = cut ? e2 + 1 : e + DECIDE;
        return f;
    }
    static bool dipped(float duck) {
#if PUMP_MUTANT == 6
        return duck >= THETA_DB;   // mutant 6: not strict
#else
        return duck > THETA_DB;
#endif
    }

    void reset() { *this = Pumping(); }

    // One spectral frame: its band means and whether an un-biased kick event fired on it. Returns true when an event
    // was decided on this call (last...() hold the latest; several can't be: see PENDING).
    bool push(uint32_t frame, const float bands[NB], bool event) {
        if (haveFrame_ && frame != lastFrame_ + 1) {   // a jump: what is held no longer joins up
            dropped_ += npend_;
            npend_ = 0;
            held_ = 0;
        }
        if (!held_) first_ = frame;
        lastFrame_ = frame;
        haveFrame_ = true;
        lv_[frame % RING] = level(bands);
        if (held_ < RING) held_++;
        if (event) {
            if (npend_ && !pend_[npend_ - 1].cut && frame - pend_[npend_ - 1].e <= static_cast<uint32_t>(CUT_MAX))
                pend_[npend_ - 1].cut = true, pend_[npend_ - 1].e2 = frame;
            if (npend_ == PENDING) {   // unreachable (at most 2 in flight); counted, and the harness checks 0
                dropped_++;
            } else {
                pend_[npend_].e = frame;
                pend_[npend_].cut = false;
                pend_[npend_].e2 = 0;
                npend_++;
            }
        }
        bool any = false;
        // In queue order, which is decision order: a cut event is decided on e2+1, before the event that cut it.
        while (npend_) {
            const Pending p = pend_[0];
            const Frames f = frames(p.e, p.cut, p.e2);
            if (static_cast<int64_t>(frame) < f.decide) break;
            for (int i = 1; i < npend_; i++) pend_[i - 1] = pend_[i];
            npend_--;
            decide(p.e, f);
            any = true;
        }
        return any;
    }

    // --- outputs (reported) ---
    bool hasLast() const { return haveLast_; }        // an event decided
    uint32_t lastFrame() const { return lastE_; }     // its frame
    bool lastScored() const { return lastScored_; }
    float lastDuck() const { return lastDuck_; }      // dB, when scored
    bool lastRejected() const { return lastRejected_; }
    bool lastInForce() const { return lastInForce_; } // the rule's state the event was judged by
    bool hasDuck() const { return haveDuck_; }        // an event scored: duck() is the latest scored one's
    float duck() const { return duck_; }
    bool hasInForce() const { return nScored_ >= WINDOW; }   // WINDOW scored events decided
    bool inForce() const { return inForceOf(mask_, nScored_); }
    uint32_t decided() const { return decided_; }
    uint32_t unscored() const { return unscored_; }
    uint32_t rejected() const { return rejected_; }
    uint32_t dropped() const { return dropped_; }     // events lost to a jump in frames, or the unreachable overflow

private:
    struct Pending { uint32_t e, e2; bool cut; };

    static bool inForceOf(uint32_t mask, uint32_t n) {
        if (n < static_cast<uint32_t>(WINDOW)) return false;
        static_assert(WINDOW >= 1 && WINDOW <= 32, "the rule's history is one 32-bit mask");
        int c = 0;
        for (int i = 0; i < WINDOW; i++) c += (mask >> i) & 1u;   // the last WINDOW decisions, newest in bit 0
        return 2 * c >= WINDOW;
    }
    float at(int64_t f) const { return lv_[static_cast<uint32_t>(f) % RING]; }
    static float median(float* x, int n) {   // sorts x (n <= 16); the mean of the middle two when n is even
        for (int i = 1; i < n; i++) {
            const float v = x[i];
            int j = i - 1;
            while (j >= 0 && x[j] > v) x[j + 1] = x[j], j--;
            x[j + 1] = v;
        }
        return n & 1 ? x[n / 2] : 0.5f * (x[n / 2 - 1] + x[n / 2]);
    }
    // The dip (dB) of an event with these frames. false: unscored.
    bool dip(const Frames& f, float& out) const {
        float pre[PRE_LO + WIN_HI + 1];   // e-7 .. e-2 (e+17 for mutant 9)
        int np = 0;
        for (int64_t k = f.preLo; k <= f.preHi; k++)
            if (k >= static_cast<int64_t>(first_)) pre[np++] = at(k);
        const int n = static_cast<int>(f.hi - f.lo + 1);
        if (!np || n < 1) return false;
        const int nEarly = static_cast<int>(f.lateLo - f.lo), nLate = static_cast<int>(f.hi - f.lateLo + 1);
        if (nEarly < 1 || nLate < 1) return false;
        float s[WIN_HI - WIN_LO + 1];
        for (int i = 0; i < n; i++) {   // the running median, cut at the window's ends
            float w[3];
            int m = 0;
            for (int j = i - 1; j <= i + 1; j++)
                if (j >= 0 && j < n) w[m++] = at(f.lo + j);
            s[i] = median(w, m);
        }
        float trough = s[0];
        for (int i = 1; i < nEarly; i++) if (s[i] < trough) trough = s[i];
        float late[WIN_HI - WIN_LO + 1];
        for (int i = 0; i < nLate; i++) late[i] = s[nEarly + i];
        const float base = median(pre, np);
#if PUMP_MUTANT == 8
        const float ref = base;   // mutant 8: no return condition
        (void)late;
#else
        const float lt = median(late, nLate);
        const float ref = base < lt ? base : lt;
#endif
        const float d = ref - trough;
        out = d > 0.0f ? d : 0.0f;
        return true;
    }
    void decide(uint32_t e, const Frames& f) {
        float d = 0.0f;
        const bool scored = dip(f, d);
        const bool force = inForceOf(mask_, nScored_);   // from the events decided before this one
        bool rej = false;
        if (!scored) {
            unscored_++;
#if PUMP_MUTANT == 4
            rej = true;   // mutant 4: unscored events dropped
#endif
        } else {
            const bool dip_ = dipped(d);
#if PUMP_MUTANT == 5
            mask_ = (mask_ << 1) | (dip_ ? 1u : 0u);   // mutant 5: the event counts in its own history
            if (nScored_ < 0xFFFFFFFFu) nScored_++;
            rej = !dip_ && inForceOf(mask_, nScored_);
#elif PUMP_MUTANT == 3
            rej = !dip_;   // mutant 3: no gate
#else
            rej = !dip_ && force;
#endif
#if PUMP_MUTANT != 5
            mask_ = (mask_ << 1) | (dip_ ? 1u : 0u);
            if (nScored_ < 0xFFFFFFFFu) nScored_++;
#endif
            duck_ = d;
            haveDuck_ = true;
        }
        if (rej) rejected_++;
        decided_++;
        lastE_ = e;
        lastScored_ = scored;
        lastDuck_ = d;
        lastRejected_ = rej;
        lastInForce_ = force;
        haveLast_ = true;
    }

    float lv_[RING] = {};
    uint32_t first_ = 0, lastFrame_ = 0;
    uint8_t held_ = 0;
    bool haveFrame_ = false;
    Pending pend_[PENDING] = {};
    uint8_t npend_ = 0;
    uint32_t mask_ = 0, nScored_ = 0;   // the scored events' dipped bits, the newest in bit 0
    uint32_t lastE_ = 0;
    float lastDuck_ = 0.0f, duck_ = 0.0f;
    bool haveLast_ = false, lastScored_ = false, lastRejected_ = false, lastInForce_ = false, haveDuck_ = false;
    uint32_t decided_ = 0, unscored_ = 0, rejected_ = 0, dropped_ = 0;
};
