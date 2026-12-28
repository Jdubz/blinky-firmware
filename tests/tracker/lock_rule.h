#pragma once
// What the lock's rule is judged by (docs/COUPLED_RHYTHM_PLAN_2026_12.md 5.3k): is the lock on while the pattern's
// predictions are right, and off while they are wrong? Every STEP_S, the predictions of the next AHEAD_S against the
// labelled kicks and snares (TOL_S; a prediction on a minor hit is left out). Precision corrected for chance, (precision
// - c) / (1 - c) with c the share of those AHEAD_S within TOL_S of a label: right at RIGHT or more, wrong at WRONG or
// less. Between them, with fewer than MIN_PRED predictions or with no label, a moment isn't judged.

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace lockrule {

constexpr double STEP_S = 0.25, AHEAD_S = 4.0, TOL_S = 0.05, RIGHT = 0.5, WRONG = 0.0;
constexpr int MIN_PRED = 3, GRID = 1000;   // GRID: the points c is read at

struct Judged {
    double U = 0;           // (right and on - wrong and on) / judged
    double right = 0;       // the share of the judged time that is right
    double onRight = NAN, onWrong = NAN;   // the share of it that is on (NAN: none of it)
    double wrongAndOn = 0;  // the share of the judged time that is wrong and on
    double alwaysOn = 0;    // U of a lock that is always on
};

inline bool nearAny(const std::vector<double>& v, double t) {
    const auto it = std::lower_bound(v.begin(), v.end(), t - TOL_S);
    return it != v.end() && *it <= t + TOL_S;
}

// predictions, labels and minor hits in seconds on one clock, sorted; from, end: the span judged; on(t): the lock at t.
template <class On>
inline Judged judge(const std::vector<double>& pred, const std::vector<double>& labels, const std::vector<double>& minor,
                    double from, double end, On on) {
    double nR = 0, nW = 0, onR = 0, onW = 0;
    for (int s = 0; from + s * STEP_S + AHEAD_S <= end; s++) {
        const double lo = from + s * STEP_S, hi = lo + AHEAD_S;
        const auto l = std::lower_bound(labels.begin(), labels.end(), lo);
        if (l == labels.end() || *l >= hi) continue;
        int n = 0, ok = 0;
        for (auto p = std::lower_bound(pred.begin(), pred.end(), lo); p != pred.end() && *p < hi; ++p) {
            const bool hit = nearAny(labels, *p);
            if (!hit && nearAny(minor, *p)) continue;
            n++;
            ok += hit;
        }
        if (n < MIN_PRED) continue;
        double c = 0;
        for (int g = 0; g < GRID; g++) c += nearAny(labels, lo + (g + 0.5) * AHEAD_S / GRID);
        c /= GRID;
        if (c >= 1) continue;
        const double skill = (static_cast<double>(ok) / n - c) / (1 - c);
        if (skill >= RIGHT) nR++, onR += on(lo);
        else if (skill <= WRONG) nW++, onW += on(lo);
    }
    if (nR + nW == 0) throw std::runtime_error("lock rule: no judged time");
    Judged u;
    u.U = (onR - onW) / (nR + nW);
    u.right = nR / (nR + nW);
    if (nR) u.onRight = onR / nR;
    if (nW) u.onWrong = onW / nW;
    u.wrongAndOn = onW / (nR + nW);
    u.alwaysOn = (nR - nW) / (nR + nW);
    return u;
}

}  // namespace lockrule
