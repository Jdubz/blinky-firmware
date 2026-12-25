// Repetition consistency (consistency.h, #340) on synthetic audio whose repeats are known by construction.
//
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror tests/tracker/test_consistency.cpp -o build/test_consistency
//   build/test_consistency

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "consistency.h"
#include "gate_io.h"

namespace {

using consistency::SR;
constexpr double LOOP_S = 2.0;
const std::vector<double> HITS = {0.0, 0.5, 0.75, 1.0, 1.5};  // one bar's hits, seconds into the loop
constexpr int N_LOOPS = 12;
constexpr double PI = 3.14159265358979323846;

int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) failures++;
}
bool approx(double x, double want, double abs = -1) {
    return std::fabs(x - want) <= (abs >= 0 ? abs : 1e-6 * std::fabs(want));  // pytest.approx's default: rel 1e-6
}

// Standard normal draws (Box-Muller on SplitMix64).
struct Normal {
    gate::Noise u;
    explicit Normal(uint64_t seed) : u(seed) {}
    double next() {
        const double a = (static_cast<double>(u.next() >> 11) + 0.5) * 0x1.0p-53;
        const double b = static_cast<double>(u.next() >> 11) * 0x1.0p-53;
        return std::sqrt(-2.0 * std::log(a)) * std::cos(2.0 * PI * b);
    }
};

// A 2 s bar of decaying tone bursts over a pad, repeated N_LOOPS times, plus faint noise.
std::vector<double> looped(uint64_t seed = 0) {
    const size_t n = static_cast<size_t>(LOOP_S * SR);
    std::vector<double> bar(n);
    for (size_t i = 0; i < n; i++) {
        const double t = static_cast<double>(i) / SR;
        bar[i] = 0.05 * std::sin(2 * PI * 220 * t) * (1 + 0.5 * std::sin(2 * PI * t / LOOP_S));
        for (size_t k = 0; k < HITS.size(); k++) {
            const double d = t - HITS[k];
            if (d >= 0) bar[i] += std::exp(-d / 0.06) * std::sin(2 * PI * (k % 2 == 0 ? 60.0 : 1800.0) * d);
        }
    }
    Normal rng(seed);
    std::vector<double> x;
    for (int l = 0; l < N_LOOPS; l++)
        for (double v : bar) x.push_back(v + 1e-3 * rng.next());
    return x;
}

using Det = std::vector<std::pair<double, double>>;

Det detections(int loops, const std::function<double(int, size_t)>& strength = [](int, size_t) { return 1.0; },
               const std::function<double(int, size_t)>& jitter = [](int, size_t) { return 0.0; }) {
    Det d;
    for (int n = 0; n < loops; n++)
        for (size_t k = 0; k < HITS.size(); k++) d.emplace_back(n * LOOP_S + HITS[k] + jitter(n, k), strength(n, k));
    return d;
}

consistency::Score score(const consistency::Repetition& rep, const Det& d) {
    return consistency::score(d, rep, 2.0, N_LOOPS * LOOP_S);
}

}  // namespace

int main() {
    const consistency::Repetition rep = consistency::findRepetition(looped());
    // The loop repeats at every multiple of LOOP_S, and the lag may be any of them (2, 4 and 6 s stand within noise of
    // each other here): the alternations below flip once per repeat, so they cost at whichever was chosen.
    const int m = std::max(1, static_cast<int>(std::lround(rep.lagS / LOOP_S)));
    auto flip = [m](int n) { return (n / m) % 2 != 0; };

    check(approx(rep.lagS / LOOP_S, std::round(rep.lagS / LOOP_S), 0.01), "the repeat lag is the loop length");
    check(score(rep, detections(N_LOOPS)).coverage > 0.8, "looped audio is almost all repeated region");
    {
        Normal rng(1);
        std::vector<double> noise(24 * SR);
        for (double& v : noise) v = 0.1 * rng.next();
        const consistency::Repetition r = consistency::findRepetition(noise);
        Det d;
        for (double t = 2.0; t < 24.0; t += 0.5) d.emplace_back(t, 1.0);
        check(consistency::score(d, r, 2.0, 24.0).coverage < 0.1, "audio that never repeats has no repeated region");
    }
    {
        const auto s = score(rep, detections(N_LOOPS));
        check(approx(s.rep, 1.0) && approx(s.repS, 1.0), "the same hits every bar score one");
    }
    {
        // Hit 2 fires in every other repeat only: in every pair of repeats it shows once.
        const Det all = detections(N_LOOPS);
        Det flaky;
        for (size_t i = 0; i < all.size(); i++)
            if (!(i % HITS.size() == 2 && flip(static_cast<int>(i / HITS.size())))) flaky.push_back(all[i]);
        const auto f = score(rep, all), g = score(rep, flaky);
        check(g.rep < f.rep - 0.1 && g.repS < f.repS - 0.1, "a hit that fires only in alternate bars costs");
    }
    {
        const auto s = score(rep, detections(N_LOOPS, [&](int n, size_t) { return flip(n) ? 0.5 : 1.0; }));
        check(approx(s.rep, 1.0) && approx(s.repS, 0.5, 0.01), "same hits at alternating strengths cost only strength");
    }
    {
        const auto s = score(rep, detections(
                                      N_LOOPS, [](int, size_t) { return 1.0; },
                                      [&](int n, size_t) { return flip(n) ? 0.016 : 0.0; }));
        check(approx(s.rep, 1.0), "a one-frame shift still counts as the same hit");
    }
    {
        // A 1.2 s loop: the similarity is still rising at the 1.5 s floor (towards 2.4 s), so only an interior peak
        // (2.4 s) is a repeat, never the floor itself.
        Normal rng(2);
        const size_t n = static_cast<size_t>(1.2 * SR);
        std::vector<double> bar(n), x;
        for (size_t i = 0; i < n; i++) bar[i] = rng.next() * std::exp(-static_cast<double>(i) / SR / 0.3);
        for (int l = 0; l < 20; l++)
            for (double v : bar) x.push_back(v + 1e-3 * rng.next());
        const consistency::Repetition r = consistency::findRepetition(x);
        check(approx(r.lagS / 1.2, std::round(r.lagS / 1.2), 0.01) && std::round(r.lagS / 1.2) >= 2,
              "a peak at the end of the lag range is not the lag");
    }
    {
        const auto s = score(rep, {});
        check(std::isnan(s.rep) && std::isnan(s.repS), "no detections is not a score");
    }
    {
        // a = [0, 0.050], b = [0.030, 0.080] at 32 ms: both pairs exist; closest first took (1, 0) alone.
        using P = std::vector<std::pair<size_t, size_t>>;
        check(consistency::match({0.0, 0.05}, {0.03, 0.08}, 0.032) == P{{0, 0}, {1, 1}} &&
                  consistency::match({1.0}, {0.5, 1.02, 1.5}, 0.032) == P{{0, 1}} &&
                  consistency::match({0.0, 0.01}, {0.0, 0.02}, 0.032) == P{{0, 0}, {1, 1}} &&
                  consistency::match({0.0}, {0.0, 0.01}, 0.032) == P{{0, 0}},
              "match is a maximum one-to-one matching");
    }
    {
        // Three silent loops inside the looped audio: where a patch and the patch one lag later are both digital
        // silence they correlate at 0, not 1, so the silence is not a repeated region (per-band centering made it
        // -mean, a pattern that "repeats" perfectly).
        std::vector<double> x = looped();
        for (size_t i = static_cast<size_t>(4 * LOOP_S * SR); i < static_cast<size_t>(7 * LOOP_S * SR); i++) x[i] = 0;
        const consistency::Repetition r = consistency::findRepetition(x);
        size_t both = 0, masked = 0;
        for (size_t i = 0; i < r.mask.size(); i++) {
            const double t = static_cast<double>(i) * r.frameS;
            if (t >= 4 * LOOP_S + 0.3 && t + r.lagS <= 7 * LOOP_S - 0.3) both++, masked += r.mask[i];
        }
        check(both > 100 && masked == 0, "digital silence is not a repeat");
    }
    std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
