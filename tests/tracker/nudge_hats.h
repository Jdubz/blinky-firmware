#pragma once
// Repeating hi-hats, which the hit nudge's scores count neither right nor wrong (the owner, 2026-12-31: "stop penalising
// hi-hats"; docs/HIT_NUDGE_DESIGN_2026_12.md). Used by nudge_judge.cpp, nudge_sim.cpp and nudge_chip.cpp. Known answers
// and must-fail mutants (NH_MUTANT 1-3, 0 in every real build): test_nudge_hats.cpp.
//
// A labelled hi-hat repeats when at least 3 of the 4 nearest bars (two before, two after) have a hi-hat within 50 ms of
// the same place. The bar is 4 beats of the labels' own grid (blinky_scoring/track_grid.h), never the lock's. One within
// 50 ms of a labelled kick or snare is that drum's place, scored as before. The owner reviewed the kicks and snares, not
// the hi-hats (the labeller's, ADTOF), so a hi-hat may excuse a prediction but never earns one.
//   1 every hi-hat repeats, 2 one on a drum kept, 3 two bars of the four are enough.
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "blinky_scoring/labels.h"
#include "blinky_scoring/pattern_lock_score.h"

#ifndef NH_MUTANT
#define NH_MUTANT 0
#endif

namespace hats {

constexpr double TOL_S = 0.05;
constexpr int BARS = 2, NEEDED = NH_MUTANT == 3 ? 2 : 3;   // bars looked at either side; how many must have it

inline bool near(const std::vector<double>& sorted, double x) {
    const auto i = std::lower_bound(sorted.begin(), sorted.end(), x - TOL_S);
    return i != sorted.end() && *i <= x + TOL_S;
}
// hihats: every labelled one; drums: every labelled kick and snare. Seconds, any order. Returns them ascending.
inline std::vector<double> repeating(std::vector<double> hihats, std::vector<double> drums, double beatS) {
    if (!(beatS > 0) || !std::isfinite(beatS)) throw std::runtime_error("repeating hi-hats: no beat");
    std::sort(hihats.begin(), hihats.end()), std::sort(drums.begin(), drums.end());
    std::vector<double> out;
    for (double h : hihats) {
        if (near(drums, h) && NH_MUTANT != 2) continue;
        int found = 0;
        for (int k = 1; k <= BARS; k++) found += near(hihats, h - 4 * k * beatS) + near(hihats, h + 4 * k * beatS);
        if (found >= NEEDED || NH_MUTANT == 1) out.push_back(h);
    }
    return out;
}

// A reviewed track's truth with its repeating hi-hats among the hits that don't count (the scorer's `minor`): a prediction
// is first matched to the kicks and snares, and only one left over can be excused.
inline blinky_scoring::Truth excused(blinky_scoring::Truth t, const std::string& corpus, const std::string& track) {
    namespace bs = blinky_scoring;
    const std::filesystem::path dir(corpus);
    const auto labels = bs::load_drum_labels(dir / bs::HUMAN_DIR / (track + ".drums.json"), dir / (track + ".onsets_consensus.json"));
    std::vector<double> drums = labels.kicks;
    const auto minor = labels.minor();
    drums.insert(drums.end(), labels.snares.begin(), labels.snares.end()), drums.insert(drums.end(), minor.begin(), minor.end());
    const auto r = repeating(labels.hats, drums, t.grid.beat_s);
    t.minor.insert(t.minor.end(), r.begin(), r.end());
    std::sort(t.minor.begin(), t.minor.end());
    return t;
}

}  // namespace hats
