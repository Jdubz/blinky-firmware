#pragma once
// 4f: the phase correction weighted by S5 (docs/COUPLED_RHYTHM_PLAN_2026_12.md 5.3f; loop L7, plan 5.4). A host switch
// first (mode(), a function-local static as S1Cycle::mode(): nothing on the chips sets it, so they run OFF and correct
// the phase as before); a chip setting only if the host screen passes.
//
// Today (OFF): every tempo decision (about every 100 ms) pulls the phase toward the accent fold's target with gain
// plpPhaseGain (0.3), or snaps it on a period jump; the kick events never move it. The fold integrates the bass flux
// over its 792-frame buffer, so after the kicks move it lags and then overshoots (A7, plan 4.17: 1.94 frames).
//
// 4f, at each un-biased kick event (RhythmSignals' kick events, the ones S5 reads: R3, nothing the pattern bias
// shapes):
//   the live offset  d = the event's signed time from the nearest kick the fold predicts (the pattern lock's reference
//                    bins, PatternLockSignal::foldPredicted, at j P / n of the cycle in force and one cycle either
//                    side), placed by the phase as it stands now (liveOffset): S5's offset, but from the live phase,
//                    not the cycle's start (S5's foldOffset keeps the start reported at the last cycle call, so on a bar
//                    cycle a correction mid-cycle would be seen again by every later event of that cycle and counted
//                    again: an integrator, the overshoot L7 forbids).
//   the accuracy     w = max(0, s), s the live synchrony (Synchrony, S5's Large & Jones update on the live offsets),
//                    read before this event updates it (B-Keeper's gate, Robertson & Plumbley 2007, 2013: a kick moves
//                    the phase by how accurate the synchronisation already is, so a fill or a stray event in a locked
//                    groove moves it little, and scattered events, s <= 0, not at all).
//   the coupling     the phase moves the predictions toward the event by
//                      c = GAIN w (CLAMP / pi) sin(pi u),   u = clamp(d / CLAMP, -1, 1)
//                    Large & Kolen's (1994) phase coupling on S5's own circle: the derivative of S5's synchrony
//                    cos(pi u), so each event moves the phase up S5's gradient. It is linear near 0 (slope GAIN w), and
//                    0 at and beyond the clamp (S5's +-100 ms: an event that far is not this kick; B-Keeper's window).
//                    0 < c / d <= GAIN w <= 0.95 for every |d| < CLAMP ((1/pi) sin(pi u) < u), and |c| <= GAIN CAP
//                    CLAMP / pi = 30.2 ms: the bounded gain.
//   the fold         ON: each decision's pull toward the fold's target is plpPhaseGain (1 - w): the weight moves from
//                    the fold to the events as the events confirm the phase, and back as they stop (the fold's floor
//                    1 - CAP = 5%: the long-term estimate always pulls; the snap on a period jump is unchanged).
//                    EVENTS (a secondary row): the event coupling with the fold's pull unchanged (today's 0.3).
// Stability (L7): the event loop is the linear phase-correction model, d' = (1 - alpha) d (Vorberg & Schulze 2002, J.
// Math. Psychol. 46): it settles monotonically for alpha in (0, 1], oscillates for (1, 2) and diverges beyond. Here
// alpha = c / d <= GAIN w <= CAP = 0.95 at every offset inside the window, so the event loop alone can't overshoot;
// with the fold, each step is a convex combination of the two references, so any overshoot is a reference's own (the
// fold's lag), which the weighting shrinks. GAIN = 1, the top of the monotone range: a kick moves the phase by its
// offset times the accuracy (B-Keeper's accuracy-weighted correction; a Kalman gain is likewise the measurement's share
// of the precision, with s as the event's precision: 1 - s ~ pi^2 sigma^2 / (2 CLAMP^2)). The one constant set on
// synthetic audio, as plan 4.17's sigma^2 (never on the reviews), from the two the coupling literature names: Large &
// Kolen's half-strength coupling, GAIN 0.5, fails A7 (the fold's lagging pull, about 5 decisions a beat at 0.3 (1 - w),
// holds the phase 1.1-1.4 frames late at the 5th kick on every seed); GAIN 1 passes it. The test is the A7 step on the
// real tracker (tests/tracker/l7_step.cpp), a hard gate before any screen.
//
// State: the live synchrony, 12 B, AudioTracker's (not RhythmSignals': R6 is unchanged). No NaN (-Ofast): "none" is
// Synchrony::has().
//
// Must-fail mutants (PS5_MUTANT, tests/unit/test_phase_s5.cpp and l7_step.cpp; 0 in every real build): 1 the linear
// coupling GAIN w d (no window, no bound), 2 the weight read after this event's own update, 3 a gain above the
// monotone bound (GAIN 2: alpha up to 1.9, L7's oscillation), 4 the stale reference (S5's offset from the cycle's start: the harness's
// recomputed live offset refuses it), 5 the fold's weight without its floor (1 - w / CAP), 6 the sign reversed (the
// phase moved away from the event).
//
// C++11 (the nRF52840 core's gnu++11).

#include <math.h>
#include <stdint.h>

#include "Synchrony.h"

#ifndef PS5_MUTANT
#define PS5_MUTANT 0
#endif

class PhaseS5 {
public:
    enum Mode : uint8_t { OFF = 0, ON = 1, EVENTS = 2, MODES = 3 };
    static constexpr float GAIN = PS5_MUTANT == 3 ? 2.0f : 1.0f;   // the coupling's slope at full accuracy (w = 1)
    static constexpr float CLAMP_MS = Synchrony::CLAMP_MS;          // S5's clamp: the window (100 ms)
    static constexpr float CAP = Synchrony::CAP;                    // S5's cap: w <= 0.95
    static constexpr float FRAME_MS = 16.0f;                        // 1000 / 62.5 (RhythmSignals::FPS)
    static constexpr float PI_F = 3.14159265f;

    // The host switch (a function-local static: the chips run OFF).
    static Mode& mode() {
        static Mode m = OFF;
        return m;
    }

    // The accuracy w from the live synchrony: 0 before any event and for s <= 0.
    static float weight(const Synchrony& s) { return (s.has() && s.s > 0.0f) ? s.s : 0.0f; }

    // The coupling (ms, + moves the predictions later: the event was late) for an event d ms from its predicted kick.
    static float eventCorrectionMs(float w, float offsetMs) {
        if (PS5_MUTANT == 1) return GAIN * w * offsetMs;
        float u = offsetMs / CLAMP_MS;
        if (u >= 1.0f || u <= -1.0f) return 0.0f;   // at or beyond the clamp: not this kick (sin(pi u) is 0 there)
        const float c = GAIN * w * (CLAMP_MS / PI_F) * sinf(PI_F * u);
        return PS5_MUTANT == 6 ? -c : c;
    }

    // The fold's gain at a decision (no period jump): today's g0 under OFF and EVENTS, g0 (1 - w) under ON.
    static float foldGain(Mode m, float g0, float w) {
        if (m != ON) return g0;
        if (PS5_MUTANT == 5) return g0 * (1.0f - w / CAP);
        return g0 * (1.0f - w);
    }

    // The live offset (frames, + late) of an event at posFrames into the cycle in force (the phase x the period) from
    // the nearest predicted kick: the fold's bins j at j P / n, and their copies one cycle either side. A tie goes to
    // the earlier position (as PatternLockSignal::foldOffset). false: no fold or no period.
    template <class Fold>
    static bool liveOffset(const Fold& f, float posFrames, float periodF, float& offsetFrames) {
        const int n = f.foldLen();
        if (n <= 0 || !(periodF > 0.0f)) return false;
        bool found = false;
        float best = 0.0f;
        for (int j = 0; j < n; j++) {
            if (!f.foldPredicted(j)) continue;
            const float at = static_cast<float>(j) * periodF / static_cast<float>(n);
            for (int k = -1; k <= 1; k++) {
                const float d = posFrames - (at + static_cast<float>(k) * periodF);
                const float ad = fabsf(d), ab = fabsf(best);
                if (!found || ad < ab || (ad == ab && d > best)) best = d, found = true;
            }
        }
        if (found) offsetFrames = best;
        return found;
    }

#ifdef BLINKY_HOST_HARNESS
    // Host only (the harness's --phase-s5-dump and its invariants): each kick event the coupling read, before its
    // correction (kind 'E': the phase, the period, the live offset in frames, w, the correction in ms, s after the
    // update) and after it (kind 'A': the phase), and each decision's fold gain (kind 'D': the gain used, w, today's g0,
    // 1 on a period jump). Installed or not, it changes nothing the tracker outputs.
    typedef void (*Hook)(char kind, uint32_t frame, const float* v, int nv);
    static Hook& hook() {
        static Hook h = nullptr;
        return h;
    }
#endif
};
