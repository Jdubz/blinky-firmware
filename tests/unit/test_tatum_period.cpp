/**
 * H2, the hi-hat grid as period evidence (blinky-things/audio/TatumPeriod.h; docs/COUPLED_RHYTHM_PLAN_2026_12.md 5.3h),
 * native C++: known answers by construction on the choice AudioTracker::acfDecide makes.
 *
 *   1. The tatum measured by Tatum on 16th hats at 128 BPM (tau 7.32): a cross-family best (1.5 beats, 6 sixteenths, the
 *      highest score) is rejected, and so are 5:4 (1.25 beats) and 8:5 (1.6 beats); the best candidate the tatum
 *      supports is in force (the bar, x4, over the beat). Today's rule within the kept ones: the highest score, the
 *      first of equals. Off: nothing kept, today's choice.
 *   2. No tatum (the window not full; white noise at the floor's level; silence): ABSENT, today's choice, whatever
 *      the candidates.
 *   3. The tatum present and no candidate it supports (1.5 and 2.5 beats only): ABSTAIN, today's choice.
 *   4. Never assume 4/4: on 8th hats (tau 14.65), BEAT keeps a three-beat bar (x3 of the beat: its beat is in the
 *      family) over a two-beat one; PERIOD (the what-if's whole-period test) drops it, the documented difference.
 *   5. The beat is the candidate's fractional period over its multiplier: 21.55 x1 at 174 BPM (tau 5.39) passes, though
 *      its integer period 23 over 1 would be 7% off.
 *   6. The 4% edges (Tatum::within, float): a beat 4% above the vote passes, 4.04% fails; twice and four times the
 *      vote pass, and a three-beat bar passes as x3 of the beat but not as a beat.
 *   7. A decision with the tatum absent after one with it: absent (no stale tau).
 *   8. The known limit (plan 4.16, H2's risk): a triplet tatum (8th triplets at 128, tau 9.77) rejects the true beat;
 *      with only beat-family candidates H2 abstains (today's choice).
 *  10. A long cycle (acfLongCandidates: its multiplier is the prior's pick): 8 beats at 140 BPM labelled x3 passes as a
 *      long cycle and not as x3 of a measured beat; 6 beats pass; 7 beats don't, under any multiplier (mutant 6).
 * Must-fail mutants (TP_MUTANT 1-6, TatumPeriod.h; CI builds this file once per mutant and requires a failure):
 *   1 BEAT reading the whole period (case 4), 2 no abstain (case 3), 3 H1 standing in for the vote's family (case 1:
 *   6 sixteenths pass), 4 a stale tau (case 7), 5 the beat at the integer period (case 5), 6 no tatum weighing 0
 *   (case 9), 7 the factor as the hard test (case 9: 0 outside the family, 1 at its edge).
 *
 *   g++ -std=c++17 -O1 -I blinky-things tests/unit/test_tatum_period.cpp -o build/test_tatum_period
 */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#ifndef ARDUINO_ARCH_NRF52
#define ARDUINO_ARCH_NRF52 1   // hal/Platform.h: the host builds the nRF52840's
#endif
#include "audio/TatumPeriod.h"

static int failures = 0;
#define CHECK(cond, ...)                                    \
    do {                                                    \
        if (!(cond)) {                                      \
            failures++;                                     \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                       \
            std::printf("\n");                              \
        }                                                   \
    } while (0)

static constexpr double FPS = 62.5;
static constexpr double B128 = FPS * 60 / 128;   // 29.297 frames
static constexpr double B174 = FPS * 60 / 174;   // 21.552 frames

static TatumPeriod::Best cand(float periodF, float score, int multiplier = 1, int period = 0) {
    TatumPeriod::Best b;
    b.score = score;
    b.strength = 0.5f;
    b.periodF = periodF;
    b.accentBin = 3.0f;
    b.period = static_cast<int16_t>(period ? period : static_cast<int>(periodF + 0.5f));
    b.source = 1;
    b.multiplier = static_cast<uint8_t>(multiplier);
    return b;
}

// Offers each candidate as AudioTracker's pass 2 does (only those wants() takes), in order, then decides.
static TatumPeriod::Action run(TatumPeriod& t, const std::vector<TatumPeriod::Best>& bs) {
    for (const auto& b : bs)
        if (t.wants(b.periodF, b.period, b.multiplier, b.score)) t.offer(b);
    return t.decide();
}

// Pulses every `period` frames at the high flux's scale over a floor |N(0, noise)| (test_tatum.cpp's train).
static std::vector<float> train(double period, int n = 600, double amp = 0.03, double noise = 1e-4, uint64_t seed = 0) {
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 1;
    auto uniform = [&]() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return static_cast<double>(s >> 11) * (1.0 / 9007199254740992.0);
    };
    std::vector<double> x(n);
    for (int i = 0; i < n; i++) {
        const double u = uniform() + 1e-300, v = uniform();
        x[i] = std::fabs(std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v) * noise);
    }
    if (amp > 0.0)
        for (double t = 3.0; t < n - 2; t += period) {
            const int i = static_cast<int>(std::floor(t));
            const double f = t - i;
            x[i] += amp * (1 - f);
            x[i + 1] += amp * f;
        }
    return std::vector<float>(x.begin(), x.end());
}

// The tatum on the window after the whole series (have false: absent).
static bool measure(const std::vector<float>& x, float& tau) {
    Tatum t;
    for (float v : x) t.push(v);
    return t.compute(tau);
}

static void testCrossFamily() {
    float tau = 0.0f;
    const bool have = measure(train(B128 / 4), tau);
    CHECK(have && std::fabs(tau / (B128 / 4) - 1.0) < 0.01, "16ths at 128: tau %.3f (have %d), want %.3f", tau, have,
          B128 / 4);
    const float b = static_cast<float>(B128);
    const std::vector<TatumPeriod::Best> cs = {
        cand(1.5f * b, 0.9f),          // 3:2, 6 sixteenths: the best score, another family
        cand(1.25f * b, 0.85f),        // 5:4
        cand(1.6f * b, 0.8f),          // 8:5
        cand(b, 0.5f),                 // the beat
        cand(4.0f * b, 0.6f, 4),       // the bar
        cand(4.0f * b, 0.6f, 4, 118),  // an equal score after it: the first stays
    };
    for (int m = TatumPeriod::BEAT; m <= TatumPeriod::PERIOD; m++) {
        TatumPeriod t;
        t.begin(static_cast<TatumPeriod::Mode>(m), have, tau);
        CHECK(t.acting(), "mode %d: acting with tau", m);
        CHECK(!t.passes(1.5f * b, 44, 1) && !t.passes(1.25f * b, 37, 1) && !t.passes(1.6f * b, 47, 1),
              "mode %d: 3:2, 5:4 and 8:5 rejected", m);
        CHECK(t.passes(b, 29, 1) && t.passes(2.0f * b, 59, 2) && t.passes(4.0f * b, 117, 4) &&
                  t.passes(2.0f * b, 59, 1), "mode %d: the beat, two beats and the bar kept", m);
        const TatumPeriod::Action a = run(t, cs);
        const TatumPeriod::Best* in = t.inForce();
        CHECK(a == TatumPeriod::A_KEPT && in && in->periodF == 4.0f * b && in->multiplier == 4 && in->period == 117,
              "mode %d: the bar in force (action %d, %.2f x%d, period %d)", m, a, in ? in->periodF : 0.0f,
              in ? in->multiplier : 0, in ? in->period : 0);
    }
    TatumPeriod off;
    off.begin(TatumPeriod::OFF, have, tau);
    CHECK(!off.acting() && !off.hasTau() && !off.passes(b, 29, 1), "off: not acting, no tau, nothing passes");
    CHECK(run(off, cs) == TatumPeriod::A_OFF && !off.inForce(), "off: today's choice");
}

static void testLongCycle() {
    const double b140 = FPS * 60 / 140;   // 26.786 frames
    float tau = 0.0f;
    const bool have = measure(train(b140 / 4), tau);
    CHECK(have, "16ths at 140: a tatum");
    TatumPeriod t;
    t.begin(TatumPeriod::BEAT, have, tau);
    const float p8 = static_cast<float>(8 * b140), p6 = static_cast<float>(6 * b140), p7 = static_cast<float>(7 * b140);
    CHECK(!t.passes(p8, 214, 3), "8 beats as x3 of a measured 2.67-beat beat: refused");
    CHECK(t.passes(p8, 214, 3, true), "a long cycle of 8 beats passes whatever multiplier the prior picked");
    CHECK(t.passes(p6, 161, 3, true), "a long cycle of 6 beats passes: no metre assumed");
    CHECK(!t.passes(p7, 188, 3, true), "a long cycle of 7 beats: no multiplier has its beat on the grid");
}

static void testAbsent() {
    const float b = static_cast<float>(B128);
    const std::vector<TatumPeriod::Best> cs = {cand(1.5f * b, 0.9f), cand(b, 0.5f)};
    struct Case {
        const char* what;
        std::vector<float> x;
    };
    const std::vector<float> full = train(B128 / 4);
    const Case cases[] = {
        {"the window not full", std::vector<float>(full.begin(), full.begin() + 200)},
        {"white noise", train(B128 / 4, 600, 0.0, 0.01, 3)},
        {"silence", std::vector<float>(600, 0.0f)},
    };
    for (const Case& c : cases) {
        float tau = 0.0f;
        const bool have = measure(c.x, tau);
        CHECK(!have, "%s: tau absent (read %.3f)", c.what, tau);
        TatumPeriod t;
        t.begin(TatumPeriod::BEAT, have, tau);
        CHECK(!t.acting() && run(t, cs) == TatumPeriod::A_ABSENT && !t.inForce(), "%s: absent, today's choice", c.what);
    }
}

static void testAbstain() {
    const float b = static_cast<float>(B128);
    TatumPeriod t;
    t.begin(TatumPeriod::BEAT, true, static_cast<float>(B128 / 4));
    const TatumPeriod::Action a = run(t, {cand(1.5f * b, 0.9f), cand(2.5f * b, 0.7f)});
    CHECK(a == TatumPeriod::A_ABSTAIN && !t.inForce(), "nothing supported: abstain (action %d)", a);
}

static void testNotFourFour() {
    const float b = static_cast<float>(B128);
    const std::vector<TatumPeriod::Best> cs = {cand(3.0f * b, 0.9f, 3), cand(2.0f * b, 0.6f, 2)};
    TatumPeriod beat, period;
    beat.begin(TatumPeriod::BEAT, true, static_cast<float>(B128 / 2));
    period.begin(TatumPeriod::PERIOD, true, static_cast<float>(B128 / 2));
    run(beat, cs);
    run(period, cs);
    CHECK(beat.inForce() && beat.inForce()->periodF == 3.0f * b, "BEAT keeps the three-beat bar (%.2f)",
          beat.inForce() ? beat.inForce()->periodF : 0.0f);
    CHECK(period.inForce() && period.inForce()->periodF == 2.0f * b, "PERIOD drops it for two beats (%.2f)",
          period.inForce() ? period.inForce()->periodF : 0.0f);
}

static void testFractionalBeat() {
    TatumPeriod t;
    t.begin(TatumPeriod::BEAT, true, static_cast<float>(B174 / 4));
    CHECK(t.passes(static_cast<float>(B174), 23, 1), "21.55 x1 (integer 23) passes at its fractional period");
}

static void testEdges() {
    TatumPeriod t;
    t.begin(TatumPeriod::BEAT, true, 6.25f);   // the vote 25
    CHECK(t.passes(26.0f, 26, 1), "4%% above the vote passes");
    CHECK(!t.passes(26.01f, 26, 1), "4.04%% above fails");
    CHECK(t.passes(25.0f, 25, 1) && t.passes(50.0f, 50, 1) && t.passes(100.0f, 100, 1) && t.passes(100.0f, 100, 4),
          "the vote, twice it, four times it, and a bar of four beats");
    CHECK(t.passes(75.0f, 75, 3) && !t.passes(75.0f, 75, 1), "x3 of the beat passes as x3, not as a beat of 75");
}

static void testNoStaleTau() {
    TatumPeriod t;
    t.begin(TatumPeriod::BEAT, true, 7.3f);
    run(t, {cand(29.3f, 0.5f)});
    t.begin(TatumPeriod::BEAT, false, 0.0f);
    CHECK(!t.acting() && !t.hasTau() && run(t, {cand(43.9f, 0.9f)}) == TatumPeriod::A_ABSENT,
          "absent after a decision with tau");
}

static void testTripletLimit() {
    float tau = 0.0f;
    const bool have = measure(train(B128 / 3), tau);
    CHECK(have && std::fabs(tau / (B128 / 3) - 1.0) < 0.01, "8th triplets: tau %.3f", tau);
    const float b = static_cast<float>(B128);
    TatumPeriod t;
    t.begin(TatumPeriod::BEAT, have, tau);
    CHECK(!t.passes(b, 29, 1), "the true beat fails on a triplet tatum (the known limit)");
    CHECK(run(t, {cand(b, 0.5f), cand(4.0f * b, 0.4f, 4)}) == TatumPeriod::A_ABSTAIN, "so it abstains: today's choice");
}

int main() {
    testCrossFamily();
    testLongCycle();
    testAbsent();
    testAbstain();
    testNotFourFour();
    testFractionalBeat();
    testEdges();
    testNoStaleTau();
    testTripletLimit();
    std::printf("sizeof(TatumPeriod) %zu B\n", sizeof(TatumPeriod));
    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("all TatumPeriod checks passed\n");
    return 0;
}
