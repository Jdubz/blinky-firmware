#pragma once
// The statistics of a paired study over tracks (docs/COUPLED_RHYTHM_PLAN_2026_12.md section 6, "How a verdict is
// read", and 5.3's decision rule): the mean of per-track deltas, its paired bootstrap 95% interval, a paired
// sign-flip permutation p, and Benjamini-Hochberg's q over a family of secondary rows. Used by tests/tracker/
// bias_study.cpp, phase_study.cpp and chip_pl.cpp; tested by tests/tracker/test_pl_cycles.cpp (known answers by hand, must-fail mutants).
//
//   - pairedBootstrapCI: the percentile interval of the mean of (a_i - b_i), each resample drawing n track indices
//     with replacement and taking both arms of each drawn track (the pairing), from a seeded SplitMix64 (the scorer's,
//     blinky_scoring::SplitMix64: an unbiased integer draw); the quantiles as numpy's default (linear between order
//     statistics).
//   - signFlipP: two-sided, P(|mean of the deltas with random signs| >= |the observed mean|): the randomisation test
//     of "no effect on any track". Exact (all 2^n sign assignments) up to SIGN_FLIP_EXACT_MAX_N tracks, else
//     SIGN_FLIP_DRAWS seeded draws; the method is returned beside p. A delta of 0 counts under both signs.
//   - holm: Holm (1979), step-down: the i-th smallest of m finite p's times (m - i + 1), capped at 1, made monotone by
//     a running maximum; a row with no p keeps none.
//   - bh: Benjamini & Hochberg (1995), step-up: the i-th smallest of m finite p's (from 1) times m / i, capped at 1,
//     made monotone by a running minimum from the largest down; a row with no p keeps none (NaN) and isn't counted in m.
//
//   - Summary / summarize: one paired row (a - b over tracks): n, the mean, the bootstrap interval, the sign-flip p and
//     its method, and the tracks won and lost (beside them, by more than MOVE); summaryLine and summaryJson print it
//     (the studies' and chip_pl's rows read the same).
//
// Must-fail mutants (PLS_MUTANT): 3 BH without the sort (the rows taken in the given order), 4 the bootstrap unpaired
// (each arm resampled on its own), 7 the sign-flip p one-sided, 13 Holm without its running maximum.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "blinky_scoring/json.h"
#include "blinky_scoring/pattern_lock.h"   // SplitMix64

#ifndef PLS_MUTANT
#define PLS_MUTANT 0
#endif

namespace pls {

constexpr int N_BOOT = 10000;
constexpr std::uint64_t SEED = 0;
constexpr int SIGN_FLIP_EXACT_MAX_N = 22;   // 2^22 assignments enumerated; more tracks: seeded draws
constexpr int SIGN_FLIP_DRAWS = 100000;
constexpr double EPS = 1e-9;                // ties of the permutation statistic (sums in another order)

inline double mean(const std::vector<double>& x) {
    if (x.empty()) throw std::runtime_error("the mean of no values");
    double s = 0.0;
    for (double v : x) s += v;
    return s / static_cast<double>(x.size());
}

// numpy.quantile's default (linear): position q (n - 1) in the sorted values.
inline double quantile(std::vector<double> x, double q) {
    if (x.empty()) throw std::runtime_error("a quantile of no values");
    if (!(q >= 0.0 && q <= 1.0)) throw std::runtime_error("a quantile outside [0, 1]");
    std::sort(x.begin(), x.end());
    const double pos = q * static_cast<double>(x.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min(lo + 1, x.size() - 1);
    return x[lo] + (pos - static_cast<double>(lo)) * (x[hi] - x[lo]);
}

// The paired bootstrap percentile interval of mean(a - b) (level 0.95: the 2.5% and 97.5% quantiles).
inline std::pair<double, double> pairedBootstrapCI(const std::vector<double>& a, const std::vector<double>& b,
                                                   int nBoot = N_BOOT, std::uint64_t seed = SEED,
                                                   double level = 0.95) {
    if (a.size() != b.size()) throw std::runtime_error("a paired bootstrap of unequal arms");
    if (a.empty()) throw std::runtime_error("a bootstrap of no tracks");
    if (nBoot < 1) throw std::runtime_error("a bootstrap of no resamples");
    for (size_t i = 0; i < a.size(); i++)
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) throw std::runtime_error("a bootstrap of a non-finite value");
    const long long n = static_cast<long long>(a.size());
    blinky_scoring::SplitMix64 rng(seed);
    std::vector<double> means(static_cast<size_t>(nBoot));
    for (int r = 0; r < nBoot; r++) {
        double s = 0.0;
        for (long long k = 0; k < n; k++) {
            const size_t i = static_cast<size_t>(rng.integers(0, n));
            const size_t j = PLS_MUTANT == 4 ? static_cast<size_t>(rng.integers(0, n)) : i;
            s += a[i] - b[j];
        }
        means[static_cast<size_t>(r)] = s / static_cast<double>(n);
    }
    const double tail = (1.0 - level) / 2.0;
    return {quantile(means, tail), quantile(means, 1.0 - tail)};
}

struct SignFlip {
    double p;
    std::string method;   // "exact (2^n)" or "sampled:<draws>"
};

inline SignFlip signFlipP(const std::vector<double>& d, int exactMaxN = SIGN_FLIP_EXACT_MAX_N,
                          int draws = SIGN_FLIP_DRAWS, std::uint64_t seed = SEED) {
    if (d.empty()) throw std::runtime_error("a sign-flip test of no tracks");
    for (double v : d)
        if (!std::isfinite(v)) throw std::runtime_error("a sign-flip test of a non-finite delta");
    const size_t n = d.size();
    const double obs = mean(d);
    auto reaches = [&](double s) {
        const double m = s / static_cast<double>(n);
        return PLS_MUTANT == 7 ? m >= obs - EPS : std::fabs(m) >= std::fabs(obs) - EPS;
    };
    if (static_cast<int>(n) <= exactMaxN) {
        const std::uint64_t total = std::uint64_t(1) << n;
        std::uint64_t hit = 0;
        for (std::uint64_t mask = 0; mask < total; mask++) {
            double s = 0.0;
            for (size_t i = 0; i < n; i++) s += ((mask >> i) & 1) ? -d[i] : d[i];
            hit += reaches(s) ? 1 : 0;
        }
        return {static_cast<double>(hit) / static_cast<double>(total), "exact (2^" + std::to_string(n) + ")"};
    }
    if (draws < 1) throw std::runtime_error("a sampled sign-flip test of no draws");
    blinky_scoring::SplitMix64 rng(seed);
    long long hit = 0;
    for (int r = 0; r < draws; r++) {
        double s = 0.0;
        for (size_t i = 0; i < n; i++) s += (rng.next() >> 63) ? -d[i] : d[i];
        hit += reaches(s) ? 1 : 0;
    }
    return {static_cast<double>(hit) / static_cast<double>(draws), "sampled:" + std::to_string(draws)};
}

// Benjamini-Hochberg q per row (NaN in, NaN out).
inline std::vector<double> bh(const std::vector<double>& p) {
    std::vector<size_t> idx;
    for (size_t i = 0; i < p.size(); i++) {
        if (std::isnan(p[i])) continue;
        if (p[i] < 0.0 || p[i] > 1.0) throw std::runtime_error("a p value outside [0, 1]");
        idx.push_back(i);
    }
    if (PLS_MUTANT != 3)
        std::stable_sort(idx.begin(), idx.end(), [&](size_t x, size_t y) { return p[x] < p[y]; });
    const double m = static_cast<double>(idx.size());
    std::vector<double> q(p.size(), std::numeric_limits<double>::quiet_NaN());
    double run = 1.0;
    for (size_t r = idx.size(); r-- > 0;) {
        run = std::min(run, std::min(1.0, m * p[idx[r]] / static_cast<double>(r + 1)));
        q[idx[r]] = run;
    }
    return q;
}

// Holm's step-down adjusted p per row (NaN in, NaN out, not counted): the i-th smallest of m finite p's (from 0) times
// m - i, capped at 1, made monotone by a running maximum from the smallest up (bias_study's
// primary rows).
inline std::vector<double> holm(const std::vector<double>& p) {
    std::vector<size_t> idx;
    for (size_t i = 0; i < p.size(); i++) {
        if (std::isnan(p[i])) continue;
        if (p[i] < 0.0 || p[i] > 1.0) throw std::runtime_error("a p value outside [0, 1]");
        idx.push_back(i);
    }
    std::stable_sort(idx.begin(), idx.end(), [&](size_t x, size_t y) { return p[x] < p[y]; });
    std::vector<double> q(p.size(), std::numeric_limits<double>::quiet_NaN());
    double run = 0.0;
    for (size_t r = 0; r < idx.size(); r++) {
        const double adj = std::min(1.0, static_cast<double>(idx.size() - r) * p[idx[r]]);
        run = PLS_MUTANT == 13 ? adj : std::max(run, adj);
        q[idx[r]] = run;
    }
    return q;
}

// Wins and losses: deltas above EPS and below -EPS.
inline std::pair<int, int> winsLosses(const std::vector<double>& d, double margin = 0.0) {
    int w = 0, l = 0;
    for (double v : d) {
        w += v > margin + EPS ? 1 : 0;
        l += v < -margin - EPS ? 1 : 0;
    }
    return {w, l};
}

// ---- one paired row, as the studies print it ----

constexpr double MOVE = 0.02;   // plan 6: tracks that rose and fell by more than 0.02, beside the counts

inline blinky_scoring::json::Value num(double x, int digits = 6) {
    if (!std::isfinite(x)) return blinky_scoring::json::Value();
    return blinky_scoring::json::Value::number(blinky_scoring::json::py_round(x, digits));
}

inline std::string f3(double x) {
    if (!std::isfinite(x)) return "    -  ";
    char b[32];
    std::snprintf(b, sizeof b, "%+.3f", x);
    return b;
}

inline std::string u3(double x) {
    if (!std::isfinite(x)) return "  -  ";
    char b[32];
    std::snprintf(b, sizeof b, "%.3f", x);
    return b;
}

struct Summary {
    int n = 0;
    double mean = NAN, lo = NAN, hi = NAN, p = NAN, q = NAN;
    std::string method;
    int won = 0, lost = 0, won2 = 0, lost2 = 0;
};

// a - b per track (paired, the same tracks in the same order): no tracks, no numbers.
inline Summary summarize(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) throw std::runtime_error("a paired row of unequal arms");
    Summary s;
    s.n = static_cast<int>(a.size());
    if (a.empty()) return s;
    std::vector<double> d;
    for (size_t i = 0; i < a.size(); i++) d.push_back(a[i] - b[i]);
    s.mean = mean(d);
    const auto ci = pairedBootstrapCI(a, b);
    s.lo = ci.first;
    s.hi = ci.second;
    const auto sf = signFlipP(d);
    s.p = sf.p;
    s.method = sf.method;
    std::tie(s.won, s.lost) = winsLosses(d);
    std::tie(s.won2, s.lost2) = winsLosses(d, MOVE);
    return s;
}

inline blinky_scoring::json::Value summaryJson(const Summary& s) {
    using blinky_scoring::json::Value;
    Value o = Value::object();
    o.set("n", Value::integer(s.n));
    o.set("mean", num(s.mean));
    o.set("ci95", Value::array({num(s.lo), num(s.hi)}));
    o.set("p_sign_flip_two_sided", num(s.p, 6));
    o.set("p_method", Value(s.method));
    if (std::isfinite(s.q)) o.set("bh_q", num(s.q, 6));
    o.set("won", Value::integer(s.won));
    o.set("lost", Value::integer(s.lost));
    o.set("won_by_more_than_0_02", Value::integer(s.won2));
    o.set("lost_by_more_than_0_02", Value::integer(s.lost2));
    return o;
}

inline std::string summaryLine(const Summary& s) {
    char b[400];
    std::snprintf(b, sizeof b, "n %d, mean %s, 95%% CI [%s, %s], won %d lost %d (by > 0.02: won %d lost %d), p %.4f (%s)",
                  s.n, f3(s.mean).c_str(), f3(s.lo).c_str(), f3(s.hi).c_str(), s.won, s.lost, s.won2, s.lost2, s.p,
                  s.method.c_str());
    return b;
}

}  // namespace pls
