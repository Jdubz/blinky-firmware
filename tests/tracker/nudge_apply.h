#pragma once
// The hit nudge model's say, applied to the pattern lock's predictions (docs/HIT_NUDGE_DESIGN_2026_12.md sections 2b and
// 6). Offline only: nudge_sim.cpp replays recordings with it. Known answers and must-fail mutants (NA_MUTANT 1-5):
// test_nudge_apply.cpp.
//
// One place of a cycle. The lock has predicted a hit there or not, and is right about each at a known rate: that rate,
// as a logit, is the prior. The model's own chance of a drum moves it part of the way, and the place is predicted when
// the result reaches the cut: a weighted average of the two opinions' logits (logarithmic pooling: Genest and Zidek 1986,
// Statistical Science 1(1), 114-135), the model's weight HALF / (HALF + evidence). The evidence is the lock's own (nats,
// 0 or more): with none the model's word stands, at HALF it moves the answer half way, and the surer the lock, the surer
// the model must be to change it. A model that isn't sure says the prior itself, and the lock's answer stands. The lock's
// evidence never sees any of this.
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

namespace nudge {

inline double logit(double p) {
    if (!(p >= 0.0 && p <= 1.0)) throw std::runtime_error("a chance outside 0 to 1");
    p = std::min(1.0 - 1e-6, std::max(1e-6, p));
    return std::log(p / (1.0 - p));
}

struct Say {
    double yes = 0, no = 0, cut = 0;   // logits: the priors of a predicted and of an empty place, the cut
    double half = 0;                   // the evidence that halves the model's weight; infinite: always its word
    double weight(double evidence) const {
        if (!(evidence >= 0.0) || !(half > 0.0)) throw std::runtime_error("no evidence, or no half");
        return NA_MUTANT == 1 ? 1.0 : 1.0 / (1.0 + evidence / half);   // mutant 1: the lock's evidence ignored
    }
    double at(bool predicted, double chance, double evidence) const {
        const double prior = predicted ? yes : no;
        return prior + weight(evidence) * (logit(chance) - prior);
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
    out.half = INFINITY, out.yes = logit(drums[1] / n[1]), out.no = logit(drums[0] / n[0]);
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

struct Heard { double p = -1, offset = 0; };   // the place a number of bars before: nudge_rows.h's Back
inline double timeOf(double at, const std::vector<Heard>& back) {
    double w = 0, x = 0;
    for (const Heard& h : back)
        if (h.p > 0) w += h.p, x += h.p * h.offset;
    return NA_MUTANT == 3 || w <= 0 ? at : at + x / w;   // mutant 3: always the place itself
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
