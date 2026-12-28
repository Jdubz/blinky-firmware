#pragma once
// The corpus gate's rhythm metrics on a harness run (host only; C++ only: CLAUDE.md, "C++ Only for Audio Logic and
// Studies"). The drum metrics and onset F1 are the corpus's scorer (corpus/cpp/blinky_scoring); repetition
// consistency is consistency.h.
//
//   lock      Phase consistency at ground-truth onsets (strength >= STRONG) after warm-up: max over m in {1,2,4} of
//             |mean(exp(2*pi*i*m*phase))|. 1 = every strong onset lands at the same place in the rhythm cycle (or on a
//             fixed 2-/4-subdivision of it); ~0 = phase unrelated to the music. Onsets, not beats, are the ground
//             truth (CLAUDE.md: onset task): strong onsets in this corpus sit on the rhythm grid, so a locked phase
//             concentrates them.
//   excess    lock minus the median lock of the same phase trace sampled at NULL_DRAWS sets of uniformly random times
//             (same count). A phase trace that sits in some range more than others scores high against ANY onset
//             set; `excess` removes that bias. ~0 = no real alignment. Compare builds on this, not raw `lock`.
//   worst20s  Minimum `lock` over 20 s windows (10 s apart, >= 8 onsets): catches drift a whole-track mean hides.
//   tempo     Share of post-warm-up time where the tracked rhythm period is a musically valid multiple (1/2, 1, 2 or 4
//             beats, +-4%) of the track's tempo from `.pattern_gt.json`. Judges the visualizer's period choice only,
//             never an onset target.
//   recall    Share of strong onsets with a fired onset within +-TOL_S.
//   bpm       Median BPM after warm-up (look for loop-rate dependence).
//
// The null's random times come from a seeded SplitMix64 (gate_io.h), not numpy's generator (the Python original's):
// `excess` moves by the null's sampling noise, its method doesn't. Built without -ffast-math (it returns NaN).

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gate_io.h"

namespace tracker_metrics {

constexpr double WARMUP_S = 10.0;
constexpr double STRONG = 0.8;
constexpr double TOL_S = 0.05;
constexpr int NULL_DRAWS = 40;
constexpr double PI = 3.14159265358979323846;
constexpr double NaN = std::numeric_limits<double>::quiet_NaN();

// A harness run's columns (tests/tracker/tracker_harness.cpp's CSV): t in seconds, tMs as written.
struct Run {
    std::vector<double> tMs, t, phase, onset, bpm, periodF;
    std::vector<std::pair<double, double>> hits;   // every onset: (when it was heard, s; strength), in time order
};

inline Run fromCsv(const gate::Csv& c) {
    Run r;
    r.tMs = c["t_ms"];
    for (double ms : r.tMs) r.t.push_back(ms / 1000.0);
    r.phase = c["phase"];
    r.onset = c["onset"];
    r.bpm = c["bpm"];
    r.periodF = c["period_f"];
    // The `onsets` column: a row's onsets as age_ms:strength joined by '|'. The age is how long before the row the
    // onset was heard (one the vote held goes out late), as the firmware's TRANSIENT line subtracts it.
    if (c.onsets.size() != c.rows) throw std::runtime_error("no onsets column");
    for (size_t i = 0; i < c.rows; i++) {
        const char* p = c.onsets[i].c_str();
        while (*p && *p != '-') {
            double ageMs = 0, strength = 0;
            int used = 0;
            if (std::sscanf(p, "%lf:%lf%n", &ageMs, &strength, &used) != 2)
                throw std::runtime_error("a malformed onsets cell: " + c.onsets[i]);
            r.hits.emplace_back((r.tMs[i] - ageMs) / 1000.0, strength);
            p += used;
            if (*p == '|') p++;
        }
    }
    std::stable_sort(r.hits.begin(), r.hits.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    return r;
}

inline double median(std::vector<double> v) {  // np.median (NaN on no values)
    if (v.empty()) return NaN;
    const size_t n = v.size(), h = n / 2;
    std::nth_element(v.begin(), v.begin() + h, v.end());
    if (n % 2) return v[h];
    const double hi = v[h];
    return 0.5 * (*std::max_element(v.begin(), v.begin() + h) + hi);
}

inline double lockScore(const std::vector<double>& phases) {
    if (phases.size() < 8) return NaN;
    double best = 0;
    for (int m : {1, 2, 4}) {
        std::complex<double> s = 0;
        for (double p : phases) s += std::polar(1.0, 2.0 * PI * m * p);
        best = std::max(best, std::abs(s) / static_cast<double>(phases.size()));
    }
    return best;
}

// The row of each time: np.searchsorted (left), clipped to the last row.
inline size_t rowAt(const std::vector<double>& t, double x) {
    const size_t i = static_cast<size_t>(std::lower_bound(t.begin(), t.end(), x) - t.begin());
    return std::min(i, t.size() - 1);
}

struct Rhythm {
    double lock = NaN, excess = NaN, worst20s = NaN, recall = NaN, bpm = NaN;
};

// `onsets`: the strong ground-truth onset times (strength >= STRONG), sorted.
inline Rhythm evaluate(const Run& r, const std::vector<double>& onsets, uint64_t seed = 0) {
    Rhythm out;
    const double end = r.t.back();
    std::vector<double> strong;
    for (double o : onsets)
        if (o >= WARMUP_S && o <= end) strong.push_back(o);
    std::vector<double> ph;
    for (double o : strong) ph.push_back(r.phase[rowAt(r.t, o)]);
    out.lock = lockScore(ph);
    std::vector<double> windows;
    for (int k = 0;; k++) {  // np.arange(WARMUP_S, end - 20, 10)
        const double w0 = WARMUP_S + 10.0 * k;
        if (!(w0 < end - 20.0)) break;
        std::vector<double> sel;
        for (size_t i = 0; i < strong.size(); i++)
            if (strong[i] >= w0 && strong[i] < w0 + 20.0) sel.push_back(ph[i]);
        if (sel.size() >= 8) windows.push_back(lockScore(sel));
    }
    if (!windows.empty()) out.worst20s = *std::min_element(windows.begin(), windows.end());
    gate::Noise rng(seed);
    std::vector<double> nulls;
    for (int d = 0; d < NULL_DRAWS; d++) {
        std::vector<double> u(strong.size());
        for (double& x : u)  // uniform on [WARMUP_S, end): 53 random bits
            x = WARMUP_S + (end - WARMUP_S) * (static_cast<double>(rng.next() >> 11) * 0x1.0p-53);
        std::sort(u.begin(), u.end());
        std::vector<double> p;
        for (double x : u) p.push_back(r.phase[rowAt(r.t, x)]);
        nulls.push_back(lockScore(p));
    }
    out.excess = out.lock - median(nulls);
    std::vector<double> fired;
    for (const auto& h : r.hits) fired.push_back(h.first);
    size_t hits = 0;
    for (double o : strong) {
        const size_t j = static_cast<size_t>(std::lower_bound(fired.begin(), fired.end(), o) - fired.begin());
        double near = std::numeric_limits<double>::infinity();
        if (j > 0) near = std::min(near, std::fabs(fired[j - 1] - o));
        if (j < fired.size()) near = std::min(near, std::fabs(fired[j] - o));
        if (near <= TOL_S) hits++;
    }
    if (!strong.empty()) out.recall = static_cast<double>(hits) / strong.size();
    std::vector<double> b;
    for (size_t i = 0; i < r.t.size(); i++)
        if (r.t[i] >= WARMUP_S) b.push_back(r.bpm[i]);
    out.bpm = median(b);
    return out;
}

// NaN without a ground-truth BPM (NaN or 0) or rows after warm-up.
inline double tempoScore(const Run& r, double gtBpm) {
    if (std::isnan(gtBpm) || gtBpm == 0) return NaN;  // Python: `if not gt_bpm`
    const double beat = 62.5 * 60.0 / gtBpm;
    size_t n = 0, ok = 0;
    for (size_t i = 0; i < r.t.size(); i++) {
        if (r.t[i] < WARMUP_S) continue;
        n++;
        for (double m : {0.5, 1.0, 2.0, 4.0})
            if (std::fabs(r.periodF[i] / (beat * m) - 1.0) <= 0.04) {
                ok++;
                break;
            }
    }
    return n ? static_cast<double>(ok) / n : NaN;
}

// The onsets heard after warm-up, (t_s, value), at the time each was heard.
inline std::vector<std::pair<double, double>> onsetEdges(const Run& r, double from = WARMUP_S) {
    std::vector<std::pair<double, double>> out;
    for (const auto& h : r.hits)
        if (h.first >= from) out.push_back(h);
    return out;
}

}  // namespace tracker_metrics
