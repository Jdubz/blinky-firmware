#pragma once

#include <math.h>
#include <stdlib.h>

#include "NestedPeriod.h"   // MAX_PRIMES, addPrimes

// The tempo prior of a pass-2 candidate (AudioTracker::acfScoreCandidates; tests/tracker/acf_reference.h runs the same
// arithmetic). Pure, so tests/unit/test_acf_peak_lag.cpp tests it.
//
// The prior is a log-Gaussian on the BEAT lag around 120 BPM (Ellis 2007), `width` octaves (tempoPriorWidth). It
// breaks ties between ACF peaks at 1.5x / 2x the true beat lag toward common tempi: multiplied up to bar length they
// produced 6-8-beat cycles.
//
// Which beat? A candidate is a cycle of `period` frames generated as `multiplier` times one pass-1 beat peak, and the
// dedupe keeps the first parent it meets (the strongest peak first). Until 2026-12-22 its prior read that parent's
// lag, period / multiplier: a true 4-beat bar generated as x2 of the 2-beat peak was weighed as a 64 BPM beat (x0.52),
// and lost to the beat or to a 5-beat cycle (x4 of a 1.25-beat peak) whose parent sat near 120 BPM. The sqrt(m)
// penalty hid it; the nested-period test (NestedPeriod.h) exposed it (plan 9, unit case 10).
//
// The metrical levels are one structure, and the published joint estimators score a measure period with the most
// probable tactus that explains it: Klapuri, Eronen & Astola 2006 decode tatum, tactus and measure jointly, each with
// its own lognormal prior, through a relation between the levels at integer ratios (removing that relation drops their
// tactus accuracy 73 -> 68). Here: the candidate's prior is the best beat prior among its interpretations: every pass-1
// beat peak b it is a whole number m of times (|period - m b| <= max(radius, (m + 1) / 2) frames: the own-peak
// search radius, or b's half-frame quantization times m), and its own parent's. Deviation: any whole ratio instead of
// Klapuri's soft relation g(), and no measure prior (never assume a bar length). The 6-8-beat cycles the prior was
// there to stop now meet the nested-period test, which refuses a cycle its half or third explains.
//
// The same interpretation says which candidates are multiplied: one that is x2..x4 of any pass-1 beat peak is a
// cycle of several beats whatever generated it, and the nested-period test must ask whether it is more than its half
// (or third). A pass-1 peak at two beats (59 frames over a 29.3-frame beat) carries multiplier 1; read with the beat's
// prior and no test, it took the sharp pulse trains of unit cases 1, 3 and 9 (2026-12-22, the first build of this).
// primes: the distinct primes of every ratio (the candidate's own multiplier included), the divisors it is tested at.
namespace TempoPrior {


inline float atBeatLag(float beatLag, float width, float framesPerMin) {
    if (width <= 0.0f) return 1.0f;   // the prior off (tempoPriorWidth 0)
    const float oct = log2f(beatLag / (framesPerMin / 120.0f)) / width;
    return expf(-0.5f * oct * oct);
}

struct Interpretation {
    float prior;                            // the best beat prior over the interpretations
    int numPrimes;                          // the divisors the nested-period test asks about (0: none)
    int primes[NestedPeriod::MAX_PRIMES];
};

// beatLags: pass 1's beat peaks (0 = an empty slot).
inline Interpretation interpret(int period, int multiplier, const int* beatLags, int numPeaks, int radius, float width,
                                float framesPerMin) {
    Interpretation r{atBeatLag(static_cast<float>(period) / static_cast<float>(multiplier), width, framesPerMin), 0, {}};
    r.numPrimes = NestedPeriod::addPrimes(multiplier, r.primes, 0, NestedPeriod::MAX_PRIMES);
    for (int k = 0; k < numPeaks; k++) {
        const int b = beatLags[k];
        if (b <= 0) continue;
        const int m = (period + b / 2) / b;
        const int tol = radius > (m + 1) / 2 ? radius : (m + 1) / 2;
        if (m < 1 || abs(period - m * b) > tol) continue;
        const float p = atBeatLag(static_cast<float>(period) / static_cast<float>(m), width, framesPerMin);
        if (p > r.prior) r.prior = p;
        r.numPrimes = NestedPeriod::addPrimes(m, r.primes, r.numPrimes, NestedPeriod::MAX_PRIMES);
    }
    return r;
}

}  // namespace TempoPrior
