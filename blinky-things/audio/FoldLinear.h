#pragma once

// An epoch fold at a fractional period reads its source between samples (plan 4g): bin j of the epoch that starts at
// `start` is x at start + j, interpolated linearly. Tempo pass 2, the accent fold and PLP's level fold
// (AudioTracker.cpp) add it, weighted, into their fold. Pure (no Arduino): tests/unit/test_fold_linear.cpp.

#include <stdint.h>

// Must-fail mutants (tests/unit/test_fold_linear.cpp, built once per mutant by CI): 0 in every real build, where each
// `FOLD_MUTANT == n` test is a constant false the compiler removes.
#ifndef FOLD_MUTANT
#define FOLD_MUTANT 0
#endif

namespace FoldLinear {

// x at a fractional index, linearly interpolated. Callers keep idx in [0, count - 1]: the newest epoch starts at an
// integer index, older ones lower.
inline float sample(const float* x, float idx) {
    const int i = static_cast<int>(idx);
    const float f = idx - static_cast<float>(i);
    return f > 0.0f ? x[i] + f * (x[i + 1] - x[i]) : x[i];
}

// fold[j] += sample(x, start + j) * weight for j in [0, n), start >= 0, bit for bit, with the index arithmetic done
// once per run of j instead of per sample (the integer part, the fraction and the float/int conversions were about
// two thirds of the per-sample cost on the M4).
//
// Why it is exact. start + j is a float sum, rounded to nearest even on the grid of the binade the sum lands in. For
// a sum in [2^(e-1), 2^e), e >= 1, the grid is g = 2^(e-24) <= 1/2, and j is a multiple of g with j / g even, so
// round(start + j) = j + round_g(start): the same fraction for every j whose sum stays in that binade, and the integer
// part i0 + (j - j0). (The ties agree too: j / g even, so the even neighbour of the sum is j plus the even neighbour
// of start.) The run from j0 holds while j + r < 2^e with r = idx0 - j0, i.e. for 2^e - i0 values of j, 2^e the next
// power of two above i0 = floor(idx0); for i0 = 0 (a sum below 1, only j0 = 0 since start >= 0) one value. The next
// run starts by computing start + j as sample() does. The interpolation and the accumulation are sample()'s and the
// callers' expressions unchanged, so a compiler contracts them (FMA) as it did: fold[j] = fma(v, weight, fold[j]),
// v = fma(f, x[i + 1] - x[i], x[i]) on the M4 (-Ofast, -ffp-contract=fast), separate multiply and add on the host.
inline void addRuns(float* fold, const float* x, float start, int n, float weight) {
    int j = 0;
    while (j < n) {
        const float idx = start + static_cast<float>(j);   // sample()'s index for this j, as it computes it
        const int i0 = static_cast<int>(idx);
        const float f = idx - static_cast<float>(i0);
        // the next power of two above i0 (1 for i0 = 0): the run's binade ends there
        uint32_t top = 1;
        while (top <= static_cast<uint32_t>(i0)) top <<= 1;
        int len = static_cast<int>(top) - i0;
        if (FOLD_MUTANT == 1) len = n - j;           // mutant 1: one run for the whole epoch (ignores the binades)
        if (FOLD_MUTANT == 2 && len > 1) len++;      // mutant 2: each run one sample into the next binade
        if (len > n - j) len = n - j;
        const float* xp = x + i0;
        float* fp = fold + j;
        if (f > 0.0f) {
            for (int k = 0; k < len; k++) fp[k] += (xp[k] + f * (xp[k + 1] - xp[k])) * weight;
        } else {
            for (int k = 0; k < len; k++) fp[k] += xp[k] * weight;
        }
        j += len;
    }
}

// One epoch read bin by bin: at(j) is sample(x, start + j) bit for bit, for j rising from 0. Like addRuns, the integer
// part and the fraction are worked out once per run of j (one binade of the index) and kept; see there for why that is
// exact. For a caller that needs every epoch's value at one bin before the next bin (PLP's Winsorized fold).
class Epoch {
public:
    Epoch() = default;
    Epoch(const float* x, float start) : x_(x), start_(start) {}
    float at(int j) {
        if (j >= end_) seek(j);
        return f_ > 0.0f ? run_[j] + f_ * (run_[j + 1] - run_[j]) : run_[j];
    }

private:
    void seek(int j) {
        const float idx = start_ + static_cast<float>(j);
        const int i0 = static_cast<int>(idx);
        f_ = idx - static_cast<float>(i0);
        uint32_t top = 1;
        while (top <= static_cast<uint32_t>(i0)) top <<= 1;
        end_ = j + static_cast<int>(top) - i0;
        if (FOLD_MUTANT == 3) end_ = 1 << 30;   // mutant 3: one run for the whole epoch
        if (FOLD_MUTANT == 4) end_++;           // mutant 4: each run one sample into the next binade
        run_ = x_ + (i0 - j);
    }
    const float* x_ = nullptr;
    const float* run_ = nullptr;   // x_ moved so that run_[j] is bin j's sample
    float start_ = 0.0f, f_ = 0.0f;
    int end_ = 0;                  // the first bin past this run
};

}  // namespace FoldLinear
