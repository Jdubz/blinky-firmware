// blinky-things/audio/HitNudge.h against known answers, with a small network whose output is known. Each must-fail mutant
// (HN_MUTANT 1, 4, 5, 7, 20-28) has to fail here. nudge_parity.cpp holds the real network to the trainer's.
// Build and run: .github/workflows/pr-validation.yml, "Hit nudge on the chip".
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "../../blinky-things/audio/HitNudge.h"

using namespace hitnudge;

static int failures = 0;
#define CHECK(c, ...) do { if (!(c)) { failures++; std::printf("FAIL %d: ", __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)
static bool near(double a, double b, double tol = 1e-5) { return std::fabs(a - b) <= tol; }

// The first hidden unit takes one input, the second its negative; the output is (first - 2 x second) + 0.5.
struct Tiny {
    static constexpr int IN = INPUTS, HIDDEN = 2;
    static float M[INPUTS], S[INPUTS], B1[2], B2[2], W3[2], B3[1], P1[2], P2[2];
    static int16_t W1[2 * INPUTS], W2[4];
    static Say rule;
    static const float* mean() { return M; }
    static const float* spread() { return S; }
    static const int16_t* w1() { return W1; }
    static const float* w1Scale() { return P1; }
    static const float* b1() { return B1; }
    static const int16_t* w2() { return W2; }
    static const float* w2Scale() { return P2; }
    static const float* b2() { return B2; }
    static const float* w3() { return W3; }
    static const float* b3() { return B3; }
    static Say say() { return rule; }
    static void read(int input) {
        for (int16_t& w : W1) w = 0;
        W1[input] = 32000, W1[INPUTS + input] = -500;   // 1 and -1, at the rows' scales
    }
};
float Tiny::M[INPUTS], Tiny::S[INPUTS], Tiny::B1[2], Tiny::B2[2], Tiny::W3[2] = {1, -2}, Tiny::B3[1] = {0.5f};
float Tiny::P1[2] = {1 / 32000.0f, 1 / 500.0f}, Tiny::P2[2] = {0.25f, 0.01f};
int16_t Tiny::W1[2 * INPUTS], Tiny::W2[4] = {4, 0, 0, 100};
Say Tiny::rule;
namespace hitnudge {
struct HitNudgeTest { static const float* x(const HitNudgeT<Tiny>& n) { return n.x_; } };
}

// Loaded at each cycle: the tests change the network between them.
struct Nudge : HitNudgeT<Tiny> {
    int16_t room[WEIGHTS];
    template <class P>
    void begin(const Cycle& c, int len, P predicted) {
        load(room);
        PatternLockSignal::Record r = {};
        r.cycle = c.cycle, r.frame = c.frame, r.len = static_cast<int16_t>(len);
        r.backQ = static_cast<int32_t>(std::lround((c.frame - c.start) * 65536)), r.pQ = static_cast<int32_t>(std::lround(c.period * 65536));
        for (int b = 0; b < len; b++) if (predicted(b)) r.mask[b >> 3] = static_cast<uint8_t>(r.mask[b >> 3] | (1u << (b & 7)));
        HitNudgeT<Tiny>::begin(c, r);
    }
};

// The inputs' places in the network's list.
constexpr int PREDICTED = 9 + 2 * SIGNALS, OFF1 = PREDICTED + 1, NEAR0 = OFF1 + 3 * BACK;
static int nearIn(int by, int k) { return NEAR0 + (by + NEAR) * 2 * (1 + BACK) + 2 * k; }   // k 0: the estimate; its flag, then its value

static std::vector<std::vector<float>> play(Nudge& n, const Cycle& c, int len, const std::vector<int>& bins) {
    n.begin(c, len, [&](int b) { for (int x : bins) if (x == b) return true; return false; });
    std::vector<std::vector<float>> seen;
    while (n.active()) {
        n.step();
        const float* x = HitNudgeTest::x(n);
        seen.emplace_back(x, x + INPUTS);
        n.took(static_cast<uint32_t>(100 + seen.size()));
    }
    return seen;
}
static Cycle cycle(uint32_t number, uint32_t frame, double start, double period) {
    Cycle c;
    c.cycle = number, c.frame = frame, c.start = start, c.period = period;
    return c;
}
static const uint16_t before = BlinkyAssert::failCount;

int main() {
    for (float& s : Tiny::S) s = 1;
    CHECK(placeWidth(32) == 8 && placeWidth(128) == 8 && placeWidth(12) == 12 && placeWidth(5) == 0, "place widths");

    // A cycle of 32 frames at 1024: 4 places of 8 frames, a bar 128. Heard: place 1 a bar back, one frame late (and a
    // weaker one beside it); place 2 two bars back; place 3 a bar back, but decided after the report.
    auto heard = [](Nudge& n) {
        n.onCandidate(784, 0.4f, 0.2f, 0.0f);
        n.onCandidate(905, 0.9f, 0.7f, 1.5f);
        n.onCandidate(906, 0.3f, 0.1f, 0.0f);
    };
    std::vector<float> est(32, 0.1f);
    est[31] = 0.9f, est[8] = 0.6f;
    Cycle c = cycle(7, 1026, 1024, 32);
    c.locked = true, c.evidence = 2.5f, c.hits = 11, c.checked = 16;
    c.have[1] = true, c.signal[1] = 0.25f, c.signal[2] = 9.0f;   // the third isn't known: its value may not be read
    c.estimate = est.data(), c.nb = 32, c.bar = 128;
    Tiny::read(nearIn(0, 1) + 1);   // the bar before's hit score
    Tiny::rule.yes = 1, Tiny::rule.no = -1, Tiny::rule.cut = 0, Tiny::rule.half = 16;
    Nudge n;
    heard(n);
    Nudge::Report r;
    CHECK(!n.report(r), "no report before the first cycle");
    n.begin(c, 32, [](int b) { return b == 0 || b == 24 || b == 31; });
    n.onCandidate(920, 0.8f, 0.5f, 0.0f);
    std::vector<std::vector<float>> x;
    // The next hit announced, frames from 1026: the lock's own bin 24 until place 1 is added, a frame late (bin 9).
    std::vector<float> next;
    const auto announced = [](const Nudge& of, uint32_t at) { float f = -1; return of.nextHit(at, f) ? f : -1.0f; };
    next.push_back(announced(n, 1026));
    while (n.active()) {
        n.step();
        next.push_back(announced(n, 1026));
        x.emplace_back(HitNudgeTest::x(n), HitNudgeTest::x(n) + INPUTS);
        n.took(static_cast<uint32_t>(100 + x.size()));
    }
    CHECK(x.size() == 4, "4 places, one a step (%zu)", x.size());
    if (x.size() != 4) return 1;
    CHECK((next == std::vector<float>{22, 22, 7, 7, 7}), "announced: %g %g %g", next[0], next[1], next[2]);
    CHECK(announced(n, 1034) == 6 && announced(n, 1041) == 7 && announced(n, 1056) == 0 && announced(n, 1057) == 8, "place 2 added, the lock's kept, and all of it a period later");
    const float head[9] = {1, 0, 0, 2.5f, 11, 16, 8, 32, 4};
    for (int i = 0; i < 9; i++) CHECK(x[2][i] == head[i], "cycle input %d is %g", i, x[2][i]);
    CHECK(x[0][9] == 0 && x[0][11] == 1 && x[0][12] == 0.25f && x[0][13] == 0 && x[0][14] == 0, "signals, known and not");
    CHECK(x[0][PREDICTED] == 1 && x[1][PREDICTED] == 0 && x[2][PREDICTED] == 0 && x[3][PREDICTED] == 1, "the lock's own answers, bin 31 on the first place");
    CHECK(x[1][OFF1] == 1 && x[1][OFF1 + 1] == 0.7f && x[1][OFF1 + 2] == 1.5f, "the strongest one bar back");
    CHECK(x[1][nearIn(0, 1)] == 1 && x[1][nearIn(0, 1) + 1] == 0.9f, "its hit score");
    CHECK(x[2][nearIn(0, 1)] == 1 && x[2][nearIn(0, 1) + 1] == 0 && x[2][nearIn(0, 2) + 1] == 0.4f, "silence one bar back, a hit two back");
    CHECK(x[3][nearIn(0, 1) + 1] == 0, "a hit decided after the report isn't read");
    CHECK(x[0][nearIn(0, 8)] == 0 && x[0][nearIn(0, 7)] == 1, "8 bars back began before the first frame: not known");
    CHECK(x[0][nearIn(1, 1) + 1] == 0.9f && x[2][nearIn(-1, 1) + 1] == 0.9f && x[2][nearIn(1, 1) + 1] == 0, "the places either side");
    CHECK(x[0][nearIn(-1, 1)] == 0 && x[0][nearIn(-1, 0)] == 0 && x[3][nearIn(1, 1)] == 0, "outside the cycle: not known");
    CHECK(x[0][nearIn(0, 0) + 1] == 0.9f && x[1][nearIn(0, 0) + 1] == 0.1f, "the estimate, across the wrap");

    // The network: z = p1, so relu(z) - 2 relu(-z) + 0.5. Then the say.
    const auto sig = [](double z) { return 1 / (1 + std::exp(-z)); };
    CHECK(n.report(r) && r.cycle == 7 && r.places == 4 && r.done == 4 && r.stepUs == 104, "the report");
    CHECK(near(r.chance[1] / 65535.0, sig(1.4), 2e-5) && near(r.chance[0] / 65535.0, sig(0.5), 2e-5), "chances %g %g", r.chance[1] / 65535.0, r.chance[0] / 65535.0);
    CHECK(r.own == 9 && r.startQ == -2 * 65536 && r.widthQ == 8 * 65536 && r.evidence == 20480, "the cycle's frame");
    // evidence 2.5 of 16: weight 0.865. Place 1: -1 + 0.865 x 2.4 = 1.08, added; places 0 and 3 stay; place 2: 0.30, added.
    CHECK(r.say == 15, "the say %u", static_cast<unsigned>(r.say));
    CHECK(r.offset[1] == 16 && r.offset[0] == 0 && r.offset[2] == 0, "where it would go (%d %d %d)", r.offset[1], r.offset[0], r.offset[2]);
    struct Out { std::string s; void put(char ch) { s += ch; } } out;
    Nudge::write(r, out);
    CHECK(out.s == "[7,1026,-131072,524288,20480,4,4,9,15,\"9f59cd5b9f599f59\",\"00100000\",104]", "%s", out.s.c_str());

    // Below the mean: the hidden layers' ReLU. mean 1 of p1 = 0: z = -1, so 0.5 - 2 = -1.5.
    Tiny::M[nearIn(0, 1) + 1] = 1;
    Nudge low;
    heard(low);
    play(low, c, 32, {});
    CHECK(low.report(r) && near(r.chance[0] / 65535.0, sig(-1.5), 2e-5), "a negative input (%g, %g)", r.chance[0] / 65535.0, sig(-1.5));
    // Places 2 (two bins) and 3 dropped, place 1 (z = -0.1: 0.3) added.
    Nudge drop;
    heard(drop);
    play(drop, c, 32, {16, 17, 24});
    CHECK(drop.report(r) && r.own == 12 && r.say == 2 && announced(drop, 1026) == 7 && announced(drop, 1034) == 31, "dropped: say %u, next %g", static_cast<unsigned>(r.say), announced(drop, 1034));
    drop.begin(cycle(8, 1058, 1056, 32), 32, [](int) { return false; });
    CHECK(announced(drop, 1058) == -1, "a new cycle starts with the lock's own: none");
    Tiny::M[nearIn(0, 1) + 1] = 0;
    // A cycle without a pattern (one bin, unset) can be added to.
    Nudge fresh;
    heard(fresh);
    play(fresh, c, 1, {});
    CHECK(announced(fresh, 1026) == 7, "added to a cycle without a pattern: %g", announced(fresh, 1026));
    // The surer lock: half 1 and evidence 2.5 give the network 0.286: place 1 is -1 + 0.286 x 2.4 = -0.31, not added.
    Tiny::rule.half = 1;
    Nudge sure;
    heard(sure);
    play(sure, c, 32, {0});
    CHECK(sure.report(r) && r.own == 1 && r.say == 1, "a sure lock keeps its answer (%u)", static_cast<unsigned>(r.say));

    // A changed period restarts the steady count; the same music an octave up reads the same places.
    Nudge s;
    heard(s);
    play(s, cycle(1, 1024, 1024, 32), 1, {});
    auto two = play(s, cycle(2, 1056, 1056, 32.5), 1, {});
    CHECK(two[0][1] == 0 && two[0][2] == 1, "steady");
    two = play(s, cycle(3, 1088, 1024, 64), 1, {});
    CHECK(two.size() == 8 && two[0][1] == 1 && two[0][2] == 0 && two[1][nearIn(0, 1) + 1] == 0.9f, "a changed period, and the octave");
    CHECK(two[7][nearIn(-4, 0)] == 0 && two[4][nearIn(-3, 1) + 1] == 0.9f, "no estimate; 4 places before");

    // A cycle of two bars reads places after its own report: a hit decided meanwhile isn't read, whenever its place is.
    Nudge lateHit;
    heard(lateHit);
    lateHit.begin(cycle(1, 1024, 1024, 256), 1, [](int) { return false; });
    lateHit.onCandidate(1024 + 32, 0.8f, 0.5f, 0.0f);   // a bar before place 20
    for (int j = 0; j < 20; j++) lateHit.step(), lateHit.took(1);
    lateHit.step();
    CHECK(HitNudgeTest::x(lateHit)[nearIn(0, 1)] == 1 && HitNudgeTest::x(lateHit)[nearIn(0, 1) + 1] == 0, "a hit decided after the report, read %g",
          HitNudgeTest::x(lateHit)[nearIn(0, 1) + 1]);

    // The next cycle came first: what was done is reported, and the new one starts clean.
    s.begin(cycle(4, 1200, 1200, 128), 1, [](int) { return false; });
    s.step(), s.took(5), s.step(), s.took(9);
    s.begin(cycle(5, 1210, 1210, 128), 1, [](int) { return false; });
    CHECK(s.report(r) && r.cycle == 4 && r.places == 16 && r.done == 2 && r.stepUs == 9, "cut short (%u, %d)", static_cast<unsigned>(r.cycle), r.done);

    // A full store: 400 candidates 4 frames apart, the last 320 kept, read in order across the wrap.
    Nudge full;
    for (uint32_t f = 0; f < 400; f++) full.onCandidate(4 * f, 0.5f + 0.001f * static_cast<float>(f), 0, 0);
    const auto old = play(full, cycle(1, 1600, 1600, 128), 1, {});
    CHECK(near(old[0][nearIn(0, 1) + 1], 0.5 + 0.001 * 368) && near(old[0][nearIn(0, 8) + 1], 0.5 + 0.001 * 144), "a full store: %g, %g", old[0][nearIn(0, 1) + 1], old[0][nearIn(0, 8) + 1]);
    CHECK(BlinkyAssert::failCount == before, "an assert failed");

    // A cycle no place fits is refused, loudly.
    full.begin(cycle(2, 1700, 1700, 4), 1, [](int) { return false; });
    CHECK(!full.active() && BlinkyAssert::failCount == before + 1, "refused");
    // Without its weights a cycle ends unreported, loudly.
    HitNudgeT<Tiny> bare;
    PatternLockSignal::Record none = {};
    none.cycle = 1, none.frame = 1024, none.pQ = 32 << 16, none.len = 1;
    bare.begin(cycle(1, 1024, 1024, 32), none);
    bare.step(), bare.took(1);
    CHECK(!bare.active() && !bare.report(r) && BlinkyAssert::failCount == before + 2, "no weights");
    if (failures) return std::printf("%d failed\n", failures), 1;
    std::printf("hit_nudge: all checks passed\n");
    return 0;
}
