#pragma once
// The training rows of the hit nudge model (docs/HIT_NUDGE_DESIGN_2026_12.md): for every cycle the pattern lock
// reports, one row for each 16th place in it, holding what was heard at that place in the bars before, the lock's own
// prediction, and whether a labelled drum came. Offline only. The places, what was
// heard at them and the lock's estimate there are the chip's own code (blinky-things/audio/HitNudgeRule.h).
//
// Everything is on RhythmSignals' frame clock (62.5 a second). A row is made at its cycle's report frame, so it reads
// only candidates decided by then (dframe <= the report frame): what the chip knew at that moment, nothing later.
//
//   answer   1 when the corrected labels, the mix's and the drum stem's all have a drum nearest this place, 0 when none
//            does, -1 (left out of training) when they disagree. Each drum answers for one place: the nearest.
//   label    the corrected labels alone, so the places left out can be scored too: they are the harder ones.
//
// Malformed input throws. Must-fail mutants (NR_MUTANT, tests/tracker/test_nudge_rows.cpp; 0 in every real build): 1 a
// candidate used before it was decided, 2 the label lag's sign, 3 a disagreement counted as no drum, 4 bars of 8
// places, 5 an unknown bar read as silence, 6 the lock's prediction shifted one place, 7 the estimate's last bins not wrapped
// to the first place, 8 the corrected labels ignored in the answer, 9 a changed period not restarting the steady count.

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "pl_cycles.h"

#ifndef NR_MUTANT
#define NR_MUTANT 0
#endif
#if NR_MUTANT == 4 || NR_MUTANT == 5 || NR_MUTANT == 7
#define HN_MUTANT NR_MUTANT   // in the chip's own code
#endif
#include "../../blinky-things/audio/HitNudgeRule.h"

namespace nudge {

using hitnudge::BACK;
using hitnudge::Candidate;
using hitnudge::Heard;
using hitnudge::SIGNALS;

struct Decided {
    Candidate c;
    long long at = 0;   // the frame it was decided at
};
// What the lock makes of a cycle (the harness's --nudge-dump): the signals are carried through as they are.
struct Lock {
    long long frame = 0;
    double bar = 0.0, evidence = 0.0;             // bar: frames, the estimate's circle
    int hits = 0, checked = 0;                    // of the last 16 predictions
    std::string signals[SIGNALS];                 // empty: not measured yet
    std::vector<float> estimate;                 // bin j at j / size of the bar from the cycle's start; empty: none
};
struct Row {
    long long cycle = 0, report = 0;
    int place = 0, places = 0;
    double at = 0.0, width = 0.0, period = 0.0;   // frames
    bool lock = false, changed = false;           // locked; the period moved more than 4% from the cycle before
    int steady = 0;                               // cycles since the period last moved
    double estimate = -1.0;
    int predicted = 0, foldPredicted = 0;         // a predicted bin of the signal, and of the chip's fold, at this place
    Heard back[BACK];
    int answer = -1, label = 0;
};

inline double placeWidth(double period) {
    const double w = hitnudge::placeWidth(period);
    if (!(w > 0.0)) throw std::runtime_error("a cycle of " + std::to_string(period) + " frames is under a place");
    return w;
}

// Which of the n places from start the frame f is nearest to; -1 outside the cycle's places.
inline int placeOf(double f, double start, double width, int n) {
    const long long j = static_cast<long long>(std::floor((f - start) / width + 0.5));
    return j >= 0 && j < n ? static_cast<int>(j) : -1;
}

// locks: one a cycle, in step. corrected, mix, stem: drum times (seconds, the labels' clock) of the label sources. lagS: the firmware's known lag.
// endFrame: the labels' end; a place past it has no answer and makes no row.
inline std::vector<Row> rows(const std::vector<plc::Record>& cycles, const std::vector<Lock>& locks,
                             const std::vector<Decided>& cands, const std::vector<double>& corrected,
                             const std::vector<double>& mix, const std::vector<double>& stem, double lagS,
                             double endFrame) {
    for (size_t i = 0; i < cands.size(); i++) {
        if (cands[i].at < static_cast<long long>(cands[i].c.frame)) throw std::runtime_error("a candidate decided before it was heard");
        if (i && (cands[i].c.frame < cands[i - 1].c.frame || cands[i].at < cands[i - 1].at)) throw std::runtime_error("candidates out of order");
    }
    if (locks.size() != cycles.size()) throw std::runtime_error("the record and the lock's dump differ in length");
    auto toFrame = [&](double s) { return (s + (NR_MUTANT == 2 ? -lagS : lagS)) * plc::FRAMES_PER_S; };
    std::vector<Row> out;
    int steady = 0, known = 0;   // known: the candidates decided by the report
    for (size_t c = 0; c < cycles.size(); c++) {
        const plc::Record& r = cycles[c];
        const double start = r.startFrames(), period = r.periodFrames(), w = placeWidth(period);
        const int n = static_cast<int>(std::lround(period / w));
        while (known < static_cast<int>(cands.size()) && (cands[known].at <= r.frame || NR_MUTANT == 1)) known++;
        const Lock& lock = locks[c];
        if (lock.frame != r.frame) throw std::runtime_error("the lock's dump is for frame " + std::to_string(lock.frame) + ", not " + std::to_string(r.frame));
        const bool changed = c > 0 && std::fabs(period / cycles[c - 1].periodFrames() - 1.0) > 0.04;
        steady = changed && NR_MUTANT != 9 ? 0 : steady + (c > 0);
        std::vector<int> inCorrected(n, 0), inMix(n, 0), inStem(n, 0), pred(n, 0), fold(n, 0);
        auto mark = [&](const std::vector<double>& drums, std::vector<int>& at) {
            for (double s : drums) {
                const int j = placeOf(toFrame(s), start, w, n);
                if (j >= 0) at[j] = 1;
            }
        };
        mark(corrected, inCorrected);
        mark(mix, inMix);
        mark(stem, inStem);
        // A bin's place wraps: the last half place of a cycle is the next cycle's first beat, as the fold's bins wrap.
        auto bins = [&](const std::vector<long long>& b, int len, std::vector<int>& at) {
            for (long long j : b)
                at[(std::lround(static_cast<double>(j) / len * n) + (NR_MUTANT == 6 ? 1 : 0)) % n] = 1;
        };
        bins(r.bins, r.len, pred);
        if (r.foldLen > 0) bins(r.foldBins, r.foldLen, fold);
        for (int j = 0; j < n; j++) {
            Row row;
            row.cycle = r.cycle;
            row.report = r.frame;
            row.place = j;
            row.places = n;
            row.at = start + j * w;
            row.width = w;
            row.period = period;
            row.lock = r.lock;
            row.changed = changed;
            row.steady = steady;
            row.estimate = hitnudge::estimateAt(lock.estimate.data(), static_cast<int>(lock.estimate.size()), lock.bar, j * w, w);
            row.predicted = pred[j];
            row.foldPredicted = fold[j];
            if (row.at > endFrame) continue;
            for (int k = 1; k <= BACK; k++)
                row.back[k - 1] = hitnudge::heardAt(row.at - k * hitnudge::barFrames(w), w, known, [&](int i) -> const Candidate& { return cands[i].c; });
            const bool agree = inMix[j] == inStem[j] && (inMix[j] == inCorrected[j] || NR_MUTANT == 8);
            row.answer = agree ? inMix[j] : (NR_MUTANT == 3 ? 0 : -1);
            row.label = inCorrected[j];
            out.push_back(row);
        }
    }
    return out;
}

}  // namespace nudge
