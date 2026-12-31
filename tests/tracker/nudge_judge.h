#pragma once
// Whether the hit nudge model predicts well enough to go further (docs/HIT_NUDGE_DESIGN_2026_12.md section 6, step 0),
// from its scores on songs it never trained on. Known answers and must-fail mutants (NJ_MUTANT 1-7):
// test_nudge_judge.cpp.
//
// The rule (written 2026-12-30, before any model was trained). On the held-out songs, all three:
//   1. It tells coming drums from empty places: the mean over songs of the AUC on the answered places is at least 0.90
//      (the simulated "good" opinion's was 0.92, and a "modest" 0.76 gained nothing).
//   2. It adds to the lock: where its predictions are right as often as the lock's own, it predicts at least 0.05 more of
//      the drums (the simulated good one: 0.60 -> 0.70), and the 95% interval, artists resampled, is above 0. The
//      threshold is set on the validation songs. Every place counts here, on the corrected labels: the places left out
//      of training are the hard ones, and the chip meets them too.
//   3. That isn't bought with wrong predictions: at that threshold the mean share of right ones on the held-out songs is
//      no more than 0.01 below the lock's.
// The network is chosen over the weighted sum only if its AUC is higher with the interval above 0. A miss stops the work
// there: nothing goes on the chip, and nothing is tuned on these songs to pass. Reported beside: the lock's own estimate
// as a score, each style, the learning curve, and both sides' shares, in all cycles and in the locked ones alone.
//
// Since 2026-12-31 (the owner) places with only a repeating hi-hat aren't judged (counted() below, nudge_judge.cpp).
//
// A song counts for 1 with at least 20 places of each kind, and for 2 and 3 with at least 20 labelled drums and one
// prediction by each side for its share of right ones. A model's several training runs are averaged song by song.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "blinky_scoring/pattern_lock.h"   // SplitMix64
#include "study_stats.h"

#ifndef NJ_MUTANT
#define NJ_MUTANT 0
#endif

namespace judge {

constexpr int MIN_EACH = 20;
constexpr double AUC_MIN = 0.90, AHEAD_MIN = 0.05, RIGHT_MARGIN = 0.01;

struct Place {
    int answer = -1;       // 1, 0, or -1: the label sources disagree
    int label = 0;         // the corrected labels
    int predicted = 0;     // the lock's
    double estimate = -1;  // the lock's own estimate
    double score = 0;      // the model's
    bool locked = false;   // the lock's state; reported beside, no part of the rule
    double evidence = 0;   // the lock's, for nudge_apply.h
    double at = 0, width = 0;   // frames
    bool hat = false;      // only a repeating hi-hat is labelled here (nudge_hats.h)
};
using Song = std::vector<Place>;

// The places the score counts since 2026-12-31: all but the repeating hi-hats'.
inline Song counted(const Song& s) {
    Song out;
    std::copy_if(s.begin(), s.end(), std::back_inserter(out), [](const Place& p) { return !p.hat || NJ_MUTANT == 7; });   // mutant 7: they count
    return out;
}

// P(a drum's place scores above an empty one's), ties half: by ranks. -1 with too few of either.
template <class Score>
double auc(const Song& s, Score score) {
    std::vector<std::pair<double, int>> v;
    long long yes = 0, no = 0;
    for (const Place& p : s) {
        if (p.answer < 0) {
            if (NJ_MUTANT == 1) v.emplace_back(score(p), 0), no++;   // mutant 1: a disagreement scored as empty
            continue;
        }
        v.emplace_back(score(p), p.answer);
        (p.answer ? yes : no)++;
    }
    if (yes < MIN_EACH || no < MIN_EACH) return -1;
    std::sort(v.begin(), v.end());
    double ranks = 0;
    for (size_t i = 0; i < v.size();) {
        size_t j = i;
        while (j < v.size() && v[j].first == v[i].first) j++;
        const double r = NJ_MUTANT == 2 ? static_cast<double>(j) : (static_cast<double>(i + j) + 1) / 2;   // mutant 2: ties won
        for (; i < j; i++) ranks += v[i].second * r;
    }
    const double y = static_cast<double>(yes);
    return (ranks - y * (y + 1) / 2) / (y * static_cast<double>(no));
}

struct Count {
    long long predicted = 0, right = 0, drums = 0;
    double share() const { return static_cast<double>(right) / static_cast<double>(predicted); }
    double ahead() const { return static_cast<double>(right) / static_cast<double>(drums); }
};
template <class Says>
Count count(const Song& s, Says says) {
    Count c;
    for (const Place& p : s) {
        const bool y = says(p);
        c.predicted += y;
        c.right += y && p.label;
        c.drums += p.label;
    }
    return c;
}

// The lowest threshold at which the model's predictions on these songs, pooled, are right at least as often as the lock's.
inline double threshold(const std::vector<Song>& songs) {
    Count lock;
    std::vector<std::pair<double, int>> v;
    for (const Song& s : songs) {
        const Count c = count(s, [](const Place& p) { return p.predicted != 0; });
        lock.predicted += c.predicted, lock.right += c.right;
        for (const Place& p : s) v.emplace_back(p.score, p.label);
    }
    if (!lock.predicted) throw std::runtime_error("the lock predicted nothing on the validation songs");
    std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    long long n = 0, right = 0;
    double best = std::nan("");
    for (size_t i = 0; i < v.size();) {
        const double t = v[i].first;
        for (; i < v.size() && v[i].first == t; i++) n++, right += v[i].second;
        const double share = static_cast<double>(right) / static_cast<double>(n);
        if (NJ_MUTANT == 3 ? share >= 0.5 : share >= lock.share()) best = t;   // mutant 3: right half the time will do
    }
    if (std::isnan(best)) throw std::runtime_error("no threshold is right as often as the lock");
    return best;
}

// The mean over songs and its 95% interval, whole artists resampled: an artist's songs aren't independent.
struct Interval {
    double mean = 0, lo = 0, hi = 0;
    size_t songs = 0, artists = 0;
};
inline Interval byArtist(const std::vector<std::pair<std::string, double>>& x) {
    if (x.empty()) throw std::runtime_error("no song counts");
    std::map<std::string, std::pair<double, double>> sums;
    double total = 0;
    for (size_t i = 0; i < x.size(); i++) {
        auto& s = sums[NJ_MUTANT == 4 ? std::to_string(i) : x[i].first];   // mutant 4: every song its own artist
        s.first += x[i].second, s.second += 1, total += x[i].second;
    }
    std::vector<std::pair<double, double>> g;
    for (const auto& s : sums) g.push_back(s.second);
    blinky_scoring::SplitMix64 rng(pls::SEED);
    std::vector<double> means(pls::N_BOOT);
    for (double& m : means) {
        double a = 0, n = 0;
        for (size_t i = 0; i < g.size(); i++) {
            const auto& d = g[static_cast<size_t>(rng.integers(0, static_cast<long long>(g.size())))];
            a += d.first, n += d.second;
        }
        m = a / n;
    }
    return {total / static_cast<double>(x.size()), pls::quantile(means, 0.025), pls::quantile(means, 0.975), x.size(), g.size()};
}

struct Verdict {
    bool predicts = false, adds = false, clean = false;
    bool go() const { return predicts && adds && (clean || NJ_MUTANT == 5); }   // mutant 5: the wrong ones ignored
};
inline Verdict verdict(double aucMean, const Interval& ahead, double rightChange) {
    Verdict v;
    v.predicts = aucMean >= AUC_MIN;
    v.adds = ahead.mean >= AHEAD_MIN && (ahead.lo > 0 || NJ_MUTANT == 6);   // mutant 6: the interval ignored
    v.clean = rightChange >= -RIGHT_MARGIN;
    return v;
}

}  // namespace judge
