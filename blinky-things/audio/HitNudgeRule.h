#pragma once
// The hit nudge's places, what was heard at them, the lock's estimate there, and the rule that joins the network's opinion
// to the lock's (HitNudge.h says what it is for). No firmware headers: the training rows (tests/tracker/nudge_rows.h)
// and the simulation (nudge_apply.h) use this file as it is, so what was trained and tested is what runs. HN_MUTANT:
// HitNudge.h's list.

#include <math.h>
#include <stdint.h>

#ifndef HN_MUTANT
#define HN_MUTANT 0
#endif

namespace hitnudge {

constexpr int BACK = 8;                // bars of history
constexpr int NEAR = 4;                // places either side
constexpr double PLACE_MAX_F = 12.0;   // frames; a place is in (PLACE_MAX_F / 2, PLACE_MAX_F]
constexpr int SIGNALS = 6;             // lock support, agree, agree in the lock's family, repeat prediction, two no longer measured (plan 5.3t)
constexpr int INPUTS = 9 + 2 * SIGNALS + 1 + 3 * BACK + (2 * NEAR + 1) * 2 * (1 + BACK);

// 0 for a period under a place: no places.
inline double placeWidth(double period) {
    double w = period;
    while (w > PLACE_MAX_F) w /= 2.0;
    return w > PLACE_MAX_F / 2.0 ? w : 0.0;
}
inline double barFrames(double width) { return (HN_MUTANT == 4 ? 8.0 : 16.0) * width; }

struct Candidate {
    uint32_t frame = 0;
    float p = 0.0f, low = 0.0f, strength = 0.0f;   // the hit score's p, LOW_SHARE, FLUX's z
};
struct Heard {
    float p = -1.0f, offset = 0.0f, low = 0.0f, strength = 0.0f;
};
// What was heard at the place centred on `at` (frames, on the candidates' clock): get(i) is candidate i of n, in frame order.
template <class Get>
Heard heardAt(double at, double width, int n, Get get) {
    Heard h;
    const double from = at - width / 2.0, to = at + width / 2.0;
    if (from < 0.0 && HN_MUTANT != 5) return h;
    h.p = 0.0f;
    int lo = 0, hi = n;   // the first at or after `from`
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (static_cast<double>(get(mid).frame) < from) lo = mid + 1;
        else hi = mid;
    }
    for (; lo < n; lo++) {
        const Candidate c = get(lo);
        if (static_cast<double>(c.frame) >= to) break;
        if (c.p > h.p) {
            h.p = c.p;
            h.offset = static_cast<float>(static_cast<double>(c.frame) - at);
            h.low = c.low;
            h.strength = c.strength;
        }
    }
    return h;
}

// The lock's own estimate (nb bins, bin j at j / nb of the bar from the cycle's start) at `off` frames into the cycle: the
// highest bin within half a place, on the bar's circle. -1 with no estimate.
inline float estimateAt(const float* e, int nb, double bar, double off, double width) {
    float best = -1.0f;
    if (nb <= 0) return best;
    const double step = bar / nb;
    const int reach = static_cast<int>(width / 2.0 / step) + 2, mid = static_cast<int>(off / step);
    for (int k = mid - reach; k <= mid + reach; k++) {
        const int j = ((k % nb) + nb) % nb;
        double d = fabs(static_cast<double>(j) / nb * bar - off);
        if (HN_MUTANT != 7 && bar - d < d) d = bar - d;
        if (d <= width / 2.0 && e[j] > best) best = e[j];
    }
    return best;
}

inline double logit(double p) {
    if (p < 1e-6) p = 1e-6;   // a certain model: the logit's own range, not a bad value
    if (p > 1.0 - 1e-6) p = 1.0 - 1e-6;
    return log(p / (1.0 - p));
}

// The rule for one place. The lock has predicted a hit there or not, and is right about each at a known rate: that rate,
// as a logit, is the prior. The network's own chance moves it part of the way, and the place is predicted when the result
// reaches the cut: a weighted average of the two opinions' logits (logarithmic pooling: Genest and Zidek 1986, Statistical
// Science 1(1), 114-135), the network's weight half / (half + evidence). The evidence is the lock's own (nats, 0 to 4.6):
// with none the network's word stands, and the surer the lock, the surer the network must be to change its answer. A network that isn't
// sure says the prior itself, and the lock's answer stands. The constants are fitted on the validation songs (nudge_apply.h).
struct Say {
    double yes = 0, no = 0, cut = 0;   // logits: the priors of a predicted and of an empty place, the cut
    double half = 0;                   // the evidence that halves the network's weight
    double at(bool predicted, double chance, double evidence) const {
        const double prior = predicted ? yes : no;
        const double weight = HN_MUTANT == 23 ? 1.0 : 1.0 / (1.0 + evidence / half);
        return prior + weight * (logit(chance) - prior);
    }
    bool predicts(bool predicted, double chance, double evidence) const { return at(predicted, chance, evidence) >= cut; }
};

// Where an added prediction goes: the place, moved to where its hits were heard in the bars before, each weighed by its
// hit score; the place itself when none was. Frames from the place.
inline double offsetOf(const Heard* back, int n) {
    double w = 0.0, x = 0.0;
    for (int k = 0; k < n; k++)
        if (back[k].p > 0.0f) w += back[k].p, x += static_cast<double>(back[k].p) * back[k].offset;
    return w > 0.0 ? x / w : 0.0;
}

}  // namespace hitnudge
