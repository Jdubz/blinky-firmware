#pragma once

// OnsetPeakLevel.h - the flux picker's delta, relative to the ODF's own recent peaks (COUPLED_RHYTHM_PLAN 7a).
//
//   delta[t] = max(DELTA_MIN, weight * v[t-1]),   v[t] = max(odf[t], DECAY * v[t-1])
//
// Glover, Lazzarini & Timoney (EURASIP JASP 2011:68, eq. 1-2): a causal onset threshold with a term N = w * v, v the
// largest ODF peak so far, "updated at regular intervals to account for changes in dynamic level". The update is the
// decaying peak with a floor of adaptive whitening (Stowell & Plumbley, ICMC 2007; aubio's awhitening.c), here on the
// ODF instead of on each band. The rest of the threshold stays Boeck et al. 2012's (the 100 ms mean).
//
// Why: a fixed delta (8 until this) reads each front end's kick contrast. On the same music the nRF52840's kicks reach
// about half the S3's ODF above the same floor, so they sat at the delta and were lost (plan 9, "The picker's margin
// at the kicks").
//
// DELTA_MIN is the lowest delta that steady noise crosses less than once in 10 minutes. SuperFlux is a log difference,
// so its excursions on steady noise hardly depend on the level. White and pink at -90 and -60 dBFS, 40 minutes each
// (host harness), the worst case's onsets per minute at a fixed delta of 3.5 / 4 / 4.5 / 5: 1.3 / 0.23 / 0.075 / 0. An
// adaptive baseline without such a floor settled on the noise and fired 3-6/s (AUDIO_ARCHITECTURE.md, "Don't retry").
//
// WEIGHT_DEFAULT keeps the old delta's rate of onsets that are neither kick nor snare (2.8/s over both chips and the
// 18 reviews, plan 7a's chip captures); leaving out any one track moves it only between 0.209 and 0.221.
//
// The kick picker on the bass flux (RhythmSignals::onFrame) uses the same rule with its own floor, weight and frame rate:
// its fixed delta, fitted on audio at -50 dB, fired 2.5 times as often on audio 30 dB louder, mostly on bass notes.
//
// Plain C++, no dependencies: tests/unit/test_onset_peak_level.cpp. Its must-fail mutants are OPL_MUTANT 1-7; 0 in
// every real build.
#ifndef OPL_MUTANT
#define OPL_MUTANT 0
#endif

#include <math.h>

class OnsetPeakLevel {
public:
    static constexpr float WEIGHT_DEFAULT = 0.215f;
    static constexpr float DELTA_MIN = 4.5f;       // SuperFlux units
    // Per 8 ms ODF step, e^(-0.008 / 4): a 4 s time constant. A bar at 80-180 BPM keeps 47-72% of the level, and one
    // loud bang at 2.5 times the music's peaks is forgotten in 3.7 s.
    static constexpr float DECAY = 0.998002f;

    // The delta for the next ODF step: what came before it, never the step itself.
    float delta(float weight, float floor = DELTA_MIN) const {
        const float d = weight * level_;
        if (OPL_MUTANT == 1) return d;                  // mutant 1: no floor
        if (OPL_MUTANT == 2) return floor + d;          // mutant 2: the floor added, not a minimum
        return d > floor ? d : floor;
    }

    // One ODF step, after the picker judged it. odf >= 0 and finite (SharedSpectralAnalysis asserts it).
    // decay: one step's, for an ODF at another rate.
    void step(float odf, float decay = DECAY) {
        if (OPL_MUTANT != 3) level_ *= decay;           // mutant 3: never forgets
        if (OPL_MUTANT == 4) { level_ = odf; return; }  // mutant 4: the last step, not the peak
        if (OPL_MUTANT == 5) { level_ += (1.0f - DECAY) * odf; return; }   // mutant 5: the mean, not the peak
        if (odf > level_) level_ = odf;
        if (OPL_MUTANT == 6 && level_ > 20.0f) level_ = 20.0f;             // mutant 6: an absolute scale
    }

    // Steps that never came (audio was lost): the level ages over them too.
    void skip(unsigned long steps, float decay = DECAY) {
        if (OPL_MUTANT != 7) level_ *= powf(decay, static_cast<float>(steps));   // mutant 7: a gap keeps the level
    }

    float level() const { return level_; }

private:
    float level_ = 0.0f;   // 0: the floor alone until the first peak
};
