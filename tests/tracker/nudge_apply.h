#pragma once
// The hit nudge model's say, applied to the pattern lock's predictions (docs/HIT_NUDGE_DESIGN_2026_12.md sections 2b and
// 6). Offline only: nudge_sim.cpp replays recordings with it. Known answers and must-fail mutants (NA_MUTANT 1-5):
// test_nudge_apply.cpp.
//
// The rule itself is the chip's (blinky-things/audio/HitNudgeRule.h, Say); here are its constants' fit, and the predictions'
// times.
//
// The two rates and the cut are measured on the validation songs: the cut gives the largest F of the predictions against
// the corrected labels, over all their places pooled, with the model's word final. It is fitted there and nowhere else:
// refitted at each half it slides towards the empty places' prior and undoes the limit (measured: the surer the lock, the
// more was added). Held, a surer lock can only mean fewer changes to its answers. It must lie between the two priors, or "not sure" would change an
// answer: refused.
//
// A kept prediction keeps the lock's own time. An added one is placed where the place's hits were heard in the bars
// before, each weighed by its hit score; at the place itself when none was.

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#ifndef NA_MUTANT
#define NA_MUTANT 0
#endif
#if NA_MUTANT == 1
#define HN_MUTANT 23   // the lock's evidence ignored, in the chip's own code
#endif
#include "../../blinky-things/audio/HitNudgeRule.h"

namespace nudge {

struct Say : hitnudge::Say {   // half: infinite, always the model's word
    double at(bool predicted, double chance, double evidence) const {
        if (!(chance >= 0.0 && chance <= 1.0) || !(evidence >= 0.0) || !(half > 0.0)) throw std::runtime_error("no chance, no evidence, or no half");
        return hitnudge::Say::at(predicted, chance, evidence);
    }
    bool predicts(bool predicted, double chance, double evidence) const { return at(predicted, chance, evidence) >= cut; }
};

struct Seen {
    bool predicted = false, drum = false;
    double chance = 0, evidence = 0;
};

inline Say fit(const std::vector<Seen>& places) {
    double n[2] = {0, 0}, drums[2] = {0, 0};
    for (const Seen& s : places) n[s.predicted]++, drums[s.predicted] += s.drum;
    if (!n[0] || !n[1]) throw std::runtime_error("no predicted or no empty place to measure the lock on");
    Say out;
    out.half = INFINITY, out.yes = hitnudge::logit(drums[1] / n[1]), out.no = hitnudge::logit(drums[0] / n[0]);
    std::vector<std::pair<double, bool>> v;
    v.reserve(places.size());
    for (const Seen& s : places) v.emplace_back(out.at(s.predicted, s.chance, s.evidence), s.drum);
    std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    double said = 0, right = 0, best = -1;
    for (size_t i = 0; i < v.size();) {
        const double x = v[i].first;
        for (; i < v.size() && v[i].first == x; i++) said++, right += v[i].second;
        const double f = NA_MUTANT == 2 ? right / said : 2 * right / (said + drums[0] + drums[1]);   // mutant 2: the share right, not F
        if (f > best) best = f, out.cut = x;
    }
    if (!(out.no < out.cut && out.cut <= out.yes)) throw std::runtime_error("the cut isn't between the lock's two priors: \"not sure\" would change its answer");
    return out;
}

using hitnudge::Heard;   // offsets in the times' own unit
inline double timeOf(double at, const std::vector<Heard>& back) {
    return NA_MUTANT == 3 ? at : at + hitnudge::offsetOf(back.data(), static_cast<int>(back.size()));   // mutant 3: always the place itself
}

struct Place {
    double at = 0, chance = 0, evidence = 0;
    std::vector<double> own;     // the lock's predictions here, their times
    std::vector<Heard> back;
};
// A cycle's predictions with the model's say, ascending.
inline std::vector<double> predictions(const Say& s, const std::vector<Place>& places) {
    std::vector<double> out;
    for (const Place& p : places) {
        if (!s.predicts(!p.own.empty(), p.chance, p.evidence)) {
            if (NA_MUTANT == 4) out.insert(out.end(), p.own.begin(), p.own.end());   // mutant 4: nothing is ever dropped
        } else if (p.own.empty()) {
            if (NA_MUTANT != 5) out.push_back(timeOf(p.at, p.back));   // mutant 5: nothing is ever added
        } else {
            out.insert(out.end(), p.own.begin(), p.own.end());
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

}  // namespace nudge
