/**
 * Tatum unit tests (blinky-things/audio/Tatum.h; docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.16), native C++. These are the
 * plan's L1. Expected values are derived from each train's construction (the 16th of a 128 BPM beat is
 * 62.5 * 60 / 128 / 4 = 7.324 frames), never read from the code.
 *
 * The trains: pulses at the high flux's scale (peaks 0.03 over a floor of |N(0, 1e-4)|), each split between the two
 * frames around its fractional time by linear interpolation.
 *
 * Must-fail mutants (TATUM_MUTANT, CI builds each): 1 the beat-range search, 2 the largest peak instead of the
 * shortest, 3 no refinement at a multiple, 4 no floor, 5 no harmonic support, 6 no reduction, 7 no tolerance, 8 an
 * undoubled vote, 9 a peak's height read at its single largest lag (the fractional-lag defect), 10 the leaving
 * sample left in the running table, 11 a tau that doesn't explain the beat kept.
 *
 *   g++ -std=c++17 -Wall -Wextra -Werror -O1 -Iblinky-things tests/unit/test_tatum.cpp -o build/test_tatum
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "audio/Tatum.h"

static int failures = 0;
#define CHECK(cond, ...)                                              \
    do {                                                              \
        if (!(cond)) {                                                \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);          \
            std::printf(__VA_ARGS__);                                 \
            std::printf("\n");                                        \
            failures++;                                               \
        }                                                             \
    } while (0)

static constexpr double FPS = 62.5;
static constexpr double B128 = FPS * 60 / 128;   // 29.297 frames
static constexpr double B174 = FPS * 60 / 174;   // 21.552 frames
static constexpr double ACC = 0.01;              // L1's tolerance on tau (the refinement's error is at most 0.8%)

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
    double uniform() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return static_cast<double>(s >> 11) * (1.0 / 9007199254740992.0);
    }
    double normal() {   // Box-Muller
        const double u = uniform() + 1e-300, v = uniform();
        return std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v);
    }
};

// Pulses every `period` frames from frame 3; every 4th pulse x accent; each dropped with probability `drop`; every
// odd pulse late by (swing - 0.5) * 2 periods; over a floor |N(0, noise)|.
static std::vector<float> train(double period, int n = 1200, double amp = 0.03, double accent = 0.0, double drop = 0.0,
                                double swing = 0.5, uint64_t seed = 0, double noise = 1e-4) {
    Rng rng(seed);
    std::vector<double> x(n);
    for (int i = 0; i < n; i++) x[i] = std::fabs(rng.normal() * noise);
    int k = 0;
    for (double t = 3.0; t < n - 2; t += period, k++) {
        const double a = amp * ((accent > 0.0 && k % 4 == 0) ? accent : 1.0);
        const double tt = t + (k % 2 == 1 ? (swing - 0.5) * 2 * period : 0.0);
        if (drop > 0.0 && rng.uniform() < drop) continue;
        const int i = static_cast<int>(std::floor(tt));
        const double f = tt - i;
        x[i] += a * (1 - f);
        x[i + 1] += a * f;
    }
    return std::vector<float>(x.begin(), x.end());
}

// Pulses every `period` frames from frame 3, each on the one frame nearest its time (no split), at amplitude 0.03 over
// a floor |N(0, noise)|: what an onset between two frames does to a frame-rate flux when the band's attack is sharp.
static std::vector<float> nearest(double period, double noise, uint64_t seed, int n = 1200) {
    Rng rng(seed);
    std::vector<float> x(n);
    for (int i = 0; i < n; i++) x[i] = static_cast<float>(std::fabs(rng.normal() * noise));
    for (double t = 3.0 + 0.37 * static_cast<double>(seed); t < n - 2; t += period)
        x[static_cast<int>(std::floor(t + 0.5))] += 0.03f;
    return x;
}

// A flam on each beat: two hits `gap` frames apart, the second at 0.8.
static std::vector<float> flam(double period = B128, int gap = 5, int n = 1200) {
    std::vector<float> a = train(period, n, 0.03, 0, 0, 0.5, 0), b = train(period, n, 0.024, 0, 0, 0.5, 1, 0.0);
    for (int i = 0; i < n; i++) a[i] += b[(i - gap + n) % n];
    return a;
}

// tau per frame (0: absent).
static std::vector<float> series(const std::vector<float>& x) {
    Tatum t;
    std::vector<float> out;
    for (float v : x) {
        t.push(v);
        float tau = 0.0f;
        out.push_back(t.compute(tau) ? tau : 0.0f);
    }
    return out;
}

// tau present on every settled frame (300 on) and within tol of `want`.
static void expectTau(const char* what, const std::vector<float>& x, double want, double tol = ACC) {
    const std::vector<float> v = series(x);
    int absent = 0;
    double worst = 0.0, lo = 1e9, hi = 0.0;
    for (size_t i = 300; i < v.size(); i++) {
        if (!(v[i] > 0.0f)) { absent++; continue; }
        worst = std::fmax(worst, std::fabs(v[i] / want - 1.0));
        lo = std::fmin(lo, v[i]);
        hi = std::fmax(hi, v[i]);
    }
    CHECK(absent == 0 && worst <= tol, "%s: tau %.3f..%.3f, want %.3f (absent on %d frames, worst %.2f%%)", what, lo, hi,
          want, absent, worst * 100);
}
static bool anyPresent(const std::vector<float>& x) {
    for (float v : series(x))
        if (v > 0.0f) return true;
    return false;
}

static void testCentered() {
    // C[L] equals the mean-subtracted lag sum computed directly in double, at every lag the search can read
    Rng rng(4);
    Tatum t;
    std::vector<double> w;
    for (int i = 0; i < 400; i++) {
        const float v = static_cast<float>(rng.uniform() * 0.05);
        t.push(v);
        w.push_back(static_cast<double>(static_cast<int32_t>(v * Tatum::Q_SCALE + 0.5f)) / Tatum::Q_SCALE);
    }
    const std::vector<double> win(w.end() - Tatum::WINDOW, w.end());
    double mu = 0.0;
    for (double v : win) mu += v;
    mu /= Tatum::WINDOW;
    Tatum::R r(t);
    double worst = 0.0;
    for (int L = 0; L <= Tatum::LAG_MAX; L++) {
        double c = 0.0;
        for (int i = 0; i + L < Tatum::WINDOW; i++) c += (win[i] - mu) * (win[i + L] - mu);
        worst = std::fmax(worst, std::fabs(r.centered(L) - c) / std::fmax(std::fabs(c), 1e-9));
    }
    CHECK(worst < 1e-5, "centered vs the direct sum: worst relative error %.2e", worst);
    // read in any order, each lag is the same (the end sums are walked from the last lag read)
    Tatum::R back(t);
    for (int L = Tatum::LAG_MAX; L >= 0; L--) {
        const float table = r.centered(L);
        CHECK(back.centered(L) == table, "lag %d read downwards: %.9g, upwards %.9g", L, back.centered(L), table);
    }
    // full scale for longer than the window: the products reach the table's top and come back
    Tatum full;
    for (int i = 0; i < 600; i++) full.push(1.0f);
    CHECK(Tatum::R(full).c0 == 0.0f, "a full-scale constant has no energy left (%.3g)", Tatum::R(full).c0);
    for (int i = 0; i < 600; i++) full.push(i % 8 ? 0.0f : 1.0f);
    float tau = 0.0f;
    CHECK(full.compute(tau) && std::fabs(tau - 8.0f) < 0.08f, "pulses every 8 frames after it: tau %.3f", tau);
}

static void testInput() {
    Tatum t;
    CHECK(!t.push(1.5f) && !t.push(-0.01f) && t.rejected() == 2, "out of range refused and counted");
    CHECK(t.push(0.0f) && t.push(1.0f) && t.rejected() == 2, "the range's ends taken");
#ifndef __FINITE_MATH_ONLY__
    // -Ofast (the firmware's -ffinite-math-only) removes NaN tests, so this one runs only without it
    Tatum n;
    CHECK(!n.push(NAN) && n.rejected() == 1, "NaN refused");
#endif
}

static void testWindowAndCausality() {
    const std::vector<float> x = train(B128 / 4);
    const std::vector<float> v = series(x);
    bool before = false, after = true;
    for (int i = 0; i < Tatum::WINDOW - 1; i++) before = before || v[i] > 0.0f;
    for (size_t i = Tatum::WINDOW - 1; i < v.size(); i++) after = after && v[i] > 0.0f;
    CHECK(!before && after, "absent until the window is full, present from then");
    std::vector<float> y = x;
    Rng rng(9);
    const int f = 600;
    for (size_t i = f + 1; i < y.size(); i++) y[i] = static_cast<float>(rng.uniform() * 0.05);
    CHECK(series(y)[f] == v[f], "causal: later frames leave tau(f) unchanged");
}

static void testKnownAnswers() {
    expectTau("16ths at 128", train(B128 / 4), B128 / 4);
    expectTau("8ths at 128", train(B128 / 2), B128 / 2);
    expectTau("16ths with accented beats", train(B128 / 4, 1200, 0.03, 3.0), B128 / 4);
    // 20% dropped at random: the result depends on which pulses go, so five seeds. Drops lower r at 2 tau and 4 tau to
    // just above the support floor (the reference measured 0.44 against 0.40), so a realisation can read absent for
    // stretches. Absent, not wrong, is the design (plan 4.16 item 11): each seed's tau is within 2% on every frame it
    // is present, its median within 1%, and it is present on at least half the settled frames.
    for (uint64_t seed = 0; seed < 5; seed++) {
        const std::vector<float> v = series(train(B128 / 4, 1200, 0.03, 0, 0.2, 0.5, seed));
        std::vector<float> ok(v.begin() + 300, v.end());
        int absent = 0;
        double worst = 0.0;
        for (float t : ok) {
            if (!(t > 0.0f)) { absent++; continue; }
            worst = std::fmax(worst, std::fabs(t / (B128 / 4) - 1.0));
        }
        std::vector<float> sorted = ok;
        std::sort(sorted.begin(), sorted.end());
        std::vector<float> present;
        for (float t : sorted)
            if (t > 0.0f) present.push_back(t);
        const double pmed = present.empty() ? 0.0 : present[present.size() / 2];
        CHECK(std::fabs(pmed / (B128 / 4) - 1.0) <= ACC && worst <= 2 * ACC && absent * 2 <= static_cast<int>(ok.size()),
              "16ths with 20%% dropped, seed %d: median %.3f (want %.3f), worst %.2f%%, absent on %d frames",
              static_cast<int>(seed), pmed, B128 / 4, worst * 100, absent);
    }
    expectTau("16ths at 174 (the 16th, not the dotted 8th)", train(B174 / 4), B174 / 4);
    expectTau("8th triplets at 128", train(B128 / 3), B128 / 3);
    // 60% swing: the 16th intervals become 1.2 and 0.8 sixteenths, so the 16th's lag holds no peak; the 8th's does
    expectTau("swung 16ths read the 8th", train(B128 / 4, 1200, 0.03, 0, 0, 0.6), B128 / 2);
    // the 5-frame lag between a flam's hits peaks, but nothing repeats every 5 frames: no harmonic support, no tatum
    CHECK(!anyPresent(flam()), "a flam on each beat is no tatum");
    Rng rng(1);
    std::vector<float> white(1500), constant(1500, 0.01f), silence(1500, 0.0f);
    for (float& v : white) v = static_cast<float>(std::fabs(0.001 + 0.0003 * rng.normal()));
    CHECK(!anyPresent(white), "absent on white noise");
    CHECK(!anyPresent(constant), "absent on a constant");
    CHECK(!anyPresent(silence), "absent on silence");
}

static void testSupported() {
    // a window whose r is set by hand: R's cache filled directly
    Tatum t;
    for (int i = 0; i < Tatum::WINDOW; i++) t.push(0.0f);
    Tatum::R r(t);
    auto set = [&](int L, float v) {
        r.r[L] = v;
        r.done[L >> 3] |= static_cast<uint8_t>(1u << (L & 7));
    };
    for (int L = 0; L <= Tatum::LAG_MAX; L++) set(L, 0.0f);
    set(0, 1.0f);
    set(7, 0.5f); set(15, 0.5f); set(29, 0.5f);   // 2 x 7.3 = 14.6 -> 15 (14..16); 4 x 7.3 = 29.2 -> 29 (28..30)
    CHECK(Tatum::supported(r, 7.3f), "supported at 15 and 29");
    set(29, 0.39f);
    CHECK(!Tatum::supported(r, 7.3f), "under the floor at 4 tau");
    set(29, 0.5f); set(16, 0.5f); set(15, 0.0f);
    CHECK(Tatum::supported(r, 7.3f), "within one lag of the rounded multiple");
    set(16, 0.0f);
    CHECK(!Tatum::supported(r, 7.3f), "no support at 2 tau");
}

// The fractional-lag defect (plan 4.16, 2026-12-26): a period between two lags splits its peak across them, so read at
// one lag tau's presence swung 0.01-1.00 on the sub-frame fraction alone (16ths at 13.0-13.75 frames, noise 0.01: 0.01
// at 13.25, 13.5 and 13.75). Read as the pair's mass it is the same at every fraction: present on at least 90% of the
// settled frames of each of four seeds at each fraction, within 3% wherever present. (Not L1's 1%: at 13.5 the rounded
// pulses alternate 13- and 14-frame gaps, so the peak is flat over two lags and the parabola errs by up to 2.5%; no
// multiple of it is in the search range to refine at.)
static void testFractional() {
    for (double period : {13.0, 13.25, 13.5, 13.75}) {
        int n = 0, present = 0;
        double worst = 0.0;
        for (uint64_t seed = 0; seed < 4; seed++) {
            const std::vector<float> v = series(nearest(period, 0.01, seed));
            for (size_t i = 300; i < v.size(); i++) {
                n++;
                if (!(v[i] > 0.0f)) continue;
                present++;
                worst = std::fmax(worst, std::fabs(v[i] / period - 1.0));
            }
        }
        CHECK(present >= 0.9 * n && worst <= 3 * ACC, "a %.2f-frame grid between lags: present on %d of %d, worst %.2f%%",
              period, present, n, worst * 100);
    }
    // by hand: a peak split over two lags is the pair's whole height; a negative neighbour doesn't lower a lone peak
    Tatum t;
    for (int i = 0; i < Tatum::WINDOW; i++) t.push(0.0f);
    Tatum::R r(t);
    auto set = [&](int L, float v) {
        r.r[L] = v;
        r.done[L >> 3] |= static_cast<uint8_t>(1u << (L & 7));
    };
    for (int L = 0; L <= Tatum::LAG_MAX; L++) set(L, 0.0f);
    set(26, 0.22f); set(27, 0.20f);
    CHECK(std::fabs(Tatum::mass(r, 27) - 0.42f) < 1e-6f && std::fabs(Tatum::mass(r, 26) - 0.42f) < 1e-6f,
          "a split peak's mass is the pair's sum (%.3f, %.3f)", Tatum::mass(r, 26), Tatum::mass(r, 27));
    set(40, 0.5f); set(41, -0.2f); set(39, -0.1f);
    CHECK(std::fabs(Tatum::mass(r, 40) - 0.5f) < 1e-6f, "a lone peak's mass is its own height (%.3f)", Tatum::mass(r, 40));
    set(7, 0.5f); set(14, 0.21f); set(15, 0.21f); set(29, 0.5f);   // 2 x 7.3 = 14.6 -> 15, split over 14 and 15
    CHECK(Tatum::supported(r, 7.3f), "support split over two lags at 2 tau");
    set(14, 0.0f);
    CHECK(!Tatum::supported(r, 7.3f), "half of it is under the floor");
    // the largest multiple reaches past 4 TAU_MAX: tau0 20.5 rounds 4 tau0 to 82, whose pair reads 83
    static_assert(Tatum::LAG_MAX >= 83, "the pair at 4 tau0 = 82 is inside R");
}

static void testOkVoteFamily() {
    const float tau = static_cast<float>(B128 / 4);
    struct { float mult; bool ok; } cases[] = {{4, true}, {6, true}, {5, false}, {4.2f, false}, {4.1f, true},
                                               {16, true}, {2, true}, {3, true}, {8, true}, {10, false}};
    for (auto& c : cases)
        CHECK(Tatum::ok(c.mult * tau, tau) == c.ok, "tatumOk(%.1f tau) want %d", c.mult, c.ok);
    CHECK(Tatum::reduce(160.0f) == 80.0f && Tatum::reduce(176.0f) == 44.0f && Tatum::reduce(81.0f) == 40.5f &&
              Tatum::reduce(29.0f) == 29.0f && Tatum::reduce(264.0f) == 66.0f, "the reduction");
    struct { float tau, want; } votes[] = {{7.3125f, 29.25f}, {5.4f, 21.6f}, {14.625f, 29.25f}, {4.2f, 33.6f},
                                           {20.0f, 20.0f}};
    for (auto& v : votes)
        CHECK(std::fabs(Tatum::vote(v.tau) - v.want) <= 1e-5f * v.want, "vote(%.4f) = %.4f, want %.4f", v.tau,
              Tatum::vote(v.tau), v.want);
    struct { float beats; bool ok; } fam[] = {{1, true}, {2, true}, {4, true}, {0.5f, true}, {8, true},
                                              {1.5f, false}, {2.5f, false}, {3, false}};
    for (auto& f : fam)
        CHECK(Tatum::inVoteFamily(f.beats * static_cast<float>(B128), tau) == f.ok, "vote family at %.1f beats",
              f.beats);
    // the exact 4% edges, cross-multiplied: v = 25 (6.25 doubled twice); 26 is exactly 4% above, in; 26.01 is out
    CHECK(Tatum::inVoteFamily(26.0f, 6.25f) && !Tatum::inVoteFamily(26.01f, 6.25f), "vote family's 4%% edge");
    CHECK(Tatum::ok(26.0f, 6.25f) && !Tatum::ok(26.01f, 6.25f), "tatumOk's 4%% edge");
    // a triplet tatum: the beat is 3 tatums (ok), but the vote lands at 4/3 of the beat (the documented limit of H2)
    const float t3 = static_cast<float>(B128 / 3);
    CHECK(Tatum::ok(static_cast<float>(B128), t3) && !Tatum::inVoteFamily(static_cast<float>(B128), t3),
          "triplet tatum: ok keeps the beat, the vote's family drops it");
}

// Hats on every third 16th (19.3 frames), restarting each bar, and quieter ones on the beat (25.7, four 16ths). The thirds
// pass the support test, but the strongest repeat isn't a whole number of them: they aren't the grid. Until 2027-01-01 that
// tau held throughout, and its vote refused the true beat.
static void testBeatExplained() {
    std::vector<float> x(1200, 1e-4f);
    const double s = 25.7 / 4;
    for (int k = 0; 3 + k * s < 1197; k++) {
        const double t = 3 + k * s;
        const int q = k % 16, i = static_cast<int>(t);
        const double a = (q % 3 == 0 ? 0.015 : 0.0) + (q % 4 == 0 ? 0.01 : 0.0);
        x[i] += static_cast<float>(a * (1 - (t - i)));
        x[i + 1] += static_cast<float>(a * (t - i));
    }
    int thirds = 0;
    for (float t : series(x)) thirds += std::fabs(t / (3 * s) - 1.0) < 0.05;
    CHECK(thirds < 120, "the thirds taken for the grid on %d of 945 frames", thirds);
}

int main() {
    testBeatExplained();
    testInput();
    testCentered();
    testWindowAndCausality();
    testKnownAnswers();
    testSupported();
    testFractional();
    testOkVoteFamily();
    std::printf("sizeof(Tatum) %zu B\n", sizeof(Tatum));
    if (failures) {
        std::printf("%d Tatum check(s) failed\n", failures);
        return 1;
    }
    std::printf("all Tatum checks passed\n");
    return 0;
}
