#pragma once
// T2, phase stability (docs/COUPLED_RHYTHM_PLAN_2026_12.md section 6: "phase-lock of human kicks at the tracker phase in
// the window (max over m = 1, 2, 4), minus a random-time null"), in C++ for 4f's screen (tests/tracker/phase_study.cpp;
// plan 5.3f). The definition is phase 1's (the deleted confidence_study.py, 2026-12-05 to 12-25: its windows, its
// lock, its null), read off the harness's rows:
//
//   - the rows on the label clock: tl = the row's time - the known lag;
//   - windows [w, w + 4 s) at 1 s hops from the warm-up (10 s) while w + 4 s <= the last row's tl, each holding at
//     least 10 rows (windowStarts);
//   - in a window with at least 4 human kicks: each kick's phase is the first row's at or after it (searchsorted left,
//     the last row if none); lock = max over m in {1, 2, 4} of |mean of exp(2 pi i m phase)| over the kicks;
//   - the null: the same lock over as many rows drawn uniformly (with replacement) from the window's rows, the mean of
//     20 draws, from one SplitMix64 per track (seed 1) drawn in window order (numpy's default_rng(1) in phase 1: the
//     same null, other draws);
//   - T2 per window = lock - null (NaN under 4 kicks); a track's T2 the mean over its finite windows.
// Blind to a constant offset (every kick moved alike moves every phase alike); its ceiling with about 8 kicks a window
// is about 0.6 (the null's own lock on 8 draws).
//
// Must-fail mutants (PHM_MUTANT, tests/tracker/test_phase_metrics.cpp): 1 m = 1 only (no max over m), 2 no null, 3 the
// kick's row by nearest-below (the last row before it), 4 windows without the 10-row floor.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "blinky_scoring/pattern_lock.h"

#ifndef PHM_MUTANT
#define PHM_MUTANT 0
#endif

namespace phm {

constexpr double WARMUP_S = 10.0, WIN_S = 4.0, HOP_S = 1.0;
constexpr int MIN_KICKS = 4, MIN_ROWS = 10, NULL_DRAWS = 20;
constexpr std::uint64_t SEED = 1;

inline double lock(const std::vector<double>& ph) {
    double best = 0.0;
    for (int m : {1, 2, 4}) {
        if (PHM_MUTANT == 1 && m != 1) continue;
        std::complex<double> s(0.0, 0.0);
        for (double p : ph) s += std::polar(1.0, 2.0 * M_PI * m * p);
        best = std::max(best, std::abs(s) / static_cast<double>(ph.size()));
    }
    return best;
}

// The first index i with tl[i] >= x (tl sorted), n if none.
inline size_t lowerIndex(const std::vector<double>& tl, double x) {
    return static_cast<size_t>(std::lower_bound(tl.begin(), tl.end(), x) - tl.begin());
}

inline std::vector<double> windowStarts(const std::vector<double>& tl) {
    std::vector<double> out;
    if (tl.empty()) return out;
    const double end = tl.back();
    for (int k = 0;; k++) {
        const double w0 = WARMUP_S + HOP_S * k;
        if (w0 + WIN_S > end) break;
        const size_t n = lowerIndex(tl, w0 + WIN_S) - lowerIndex(tl, w0);
        if (PHM_MUTANT == 4 || static_cast<int>(n) >= MIN_ROWS) out.push_back(w0);
    }
    return out;
}

struct T2 {
    double mean = NAN;            // over the finite windows
    int windows = 0, scored = 0;  // windows, and those with >= 4 kicks
    std::vector<double> perWindow;
};

// tl: the rows' times on the label clock (sorted); phase: their phase (0..1); kicks: the human kicks (label clock).
inline T2 t2(const std::vector<double>& tl, const std::vector<double>& phase, std::vector<double> kicks) {
    T2 out;
    if (tl.size() != phase.size()) throw std::runtime_error("t2: rows and phases differ in length");
    std::sort(kicks.begin(), kicks.end());
    blinky_scoring::SplitMix64 rng(SEED);
    double sum = 0.0;
    for (double w0 : windowStarts(tl)) {
        out.windows++;
        const double w1 = w0 + WIN_S;
        std::vector<double> kp;
        for (auto it = std::lower_bound(kicks.begin(), kicks.end(), w0); it != kicks.end() && *it < w1; ++it) {
            size_t i = lowerIndex(tl, *it);
            if (PHM_MUTANT == 3 && i > 0) i--;
            if (i >= tl.size()) i = tl.size() - 1;
            kp.push_back(phase[i]);
        }
        if (static_cast<int>(kp.size()) < MIN_KICKS) {
            out.perWindow.push_back(NAN);
            continue;
        }
        const long long lo = static_cast<long long>(lowerIndex(tl, w0)), hi = static_cast<long long>(lowerIndex(tl, w1));
        double nul = 0.0;
        for (int d = 0; d < NULL_DRAWS; d++) {
            std::vector<double> drawn;
            for (size_t k = 0; k < kp.size(); k++) drawn.push_back(phase[static_cast<size_t>(rng.integers(lo, hi))]);
            nul += lock(drawn);
        }
        nul /= NULL_DRAWS;
        const double v = lock(kp) - (PHM_MUTANT == 2 ? 0.0 : nul);
        out.perWindow.push_back(v);
        sum += v;
        out.scored++;
    }
    if (out.scored > 0) out.mean = sum / out.scored;
    return out;
}

}  // namespace phm
