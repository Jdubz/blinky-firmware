#pragma once
// The online peak picker (Boeck, Krebs & Schedl, "Evaluating the online capabilities of onset detection methods", ISMIR
// 2012): the one implementation, run on SuperFlux by AudioTracker (the onset candidates) and on the bass and high-band
// flux by RhythmSignals (the kick and high-band events). A step's value x is an event when
//   max:  x >= the preMax values before it
//   mean: x >= mean(the preAvg values before it, and x) + delta   (preAvg 0: delta alone)
//   gap:  at least minGap since the last event, on the caller's clock
// and x > 0. No look-ahead: the event is the step that peaks. N: the values kept, at least preMax and preAvg. At the start
// the windows hold only the values there are: counting the missing ones as 0 made a steady sound an event at power-on.
//
// C++11; no NaN (-Ofast). Must-fail mutants (PP_MUTANT; tests/unit/test_peak_picker.cpp; 0 in every real build): 1 x left out
// of its mean, 2 the window one value long, 3 the gap one short, 4 a refused step restarts the gap, 5 the maximum ignored,
// 6 the missing values at the start counted as 0.

#include <stdint.h>

#ifndef PP_MUTANT
#define PP_MUTANT 0
#endif

template <int N>
class PeakPicker {
public:
    // t: this step's time on the gap's clock (steps or frames).
    bool step(float x, float delta, int preMax, int preAvg, uint32_t minGap, uint32_t t) {
        bool isMax = true;
        for (int k = 0; k < preMax && isMax; k++) isMax = x >= before(k);
        peak_ = isMax;
        mean_ = 0.0f;
        if (preAvg > 0) {
            float sum = PP_MUTANT == 1 ? 0.0f : x;
            const int want = PP_MUTANT == 2 && preAvg < N ? preAvg + 1 : preAvg;
            const int n = want < filled_ ? want : filled_;
            for (int k = 0; k < n; k++) sum += before(k);
            mean_ = sum / (float)((PP_MUTANT == 6 ? preAvg : n) + 1);
        }
        hist_[head_] = x;
        head_ = head_ + 1 == N ? 0 : head_ + 1;
        if (filled_ < N) filled_++;
        const bool gapOk = !any_ || t - last_ + (PP_MUTANT == 3 ? 1u : 0u) >= minGap;
        const bool event = (isMax || PP_MUTANT == 5) && x > 0.0f && x >= mean_ + delta && gapOk;
        if (event || (PP_MUTANT == 4 && isMax)) {
            last_ = t;
            any_ = true;
        }
        return event;
    }
    float mean() const { return mean_; }   // the last step's moving mean
    bool peak() const { return peak_; }    // whether the last step passed the maximum rule, gap or not

private:
    // the k-th value before this step's (k = 0: the last step's)
    float before(int k) const {
        const int i = head_ - 1 - k;
        return hist_[i < 0 ? i + N : i];
    }
    float hist_[N] = {0};
    float mean_ = 0.0f;
    uint32_t last_ = 0;
    int16_t head_ = 0;   // the next write
    int16_t filled_ = 0;   // the values there are
    bool any_ = false, peak_ = false;
};
