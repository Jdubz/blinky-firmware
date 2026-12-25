#pragma once
// S5, phase synchrony (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.8; reported only). Large & Jones 1999's synchrony
// (their attentional oscillator's phase-coupling term) in time units, as B-Keeper's accuracy measure uses it: each
// un-biased kick event's signed offset from the nearest kick position the tracker's fold predicts, clamped to
// +-100 ms, moves
//   s   <- s - ETA (s - cos(pi u)),  capped at CAP   (u = offset / 100 ms in [-1, 1]: 1 on the position, -1 at or
//                                                     beyond the clamp)
//   dMs <- dMs + ETA (u x 100 ms - dMs)              (the running signed offset: the phase bias, D3's and 4f's input)
// ETA 0.2 is Large & Palmer 2002's focus rate. It changes only on events: a missed prediction is S3's to count, so
// the two don't count it twice, and it keeps no clock, so after any gap the next update depends only on the state
// before it. The offset beyond the clamp counts as the clamp in both averages (a consistently late event moves dMs by
// the clamp, not by nothing; the reference skipped them until 2026-12-08). RhythmSignals feeds it
// (PatternLockSignal::foldOffset gives the offset). No NaN (-Ofast): "not measured" is has(). 12 B.

#include <math.h>
#include <stdint.h>

struct Synchrony {
    static constexpr float ETA = 0.2f;
    static constexpr float CAP = 0.95f;
    static constexpr float CLAMP_MS = 100.0f;

    float s = 0.0f;       // synchrony, -1 .. CAP
    float dMs = 0.0f;     // the running signed offset, ms (+ late)
    uint32_t n = 0;       // updates so far

    void update(float offsetMs) {
        float u = offsetMs / CLAMP_MS;
        if (u > 1.0f) u = 1.0f;
        if (u < -1.0f) u = -1.0f;
        s -= ETA * (s - cosf(3.14159265f * u));
        if (s > CAP) s = CAP;
        dMs += ETA * (u * CLAMP_MS - dMs);
        n++;
    }
    bool has() const { return n > 0; }
};
