/**
 * Pumping unit tests (blinky-things/audio/Pumping.h; docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.19), native C++. These are
 * the plan's L1, replacing the Python reference's (tests/tracker/test_ducking_study.py's dip cases and
 * test_pumping_study.py's rule cases, retired 2026-12-25 once the C++ matched them on the scenarios and the 18 reviews).
 * Expected values come from each case's construction, and the event's frames from M3's definition in seconds (the
 * frame ending at f/62.5 s, the onset 21.7 ms before the event's frame), never from the code.
 *
 * Must-fail mutants (PUMP_MUTANT, CI builds each): 1 the raw level, not relative; 2 the window from the event, not
 * 30 ms after; 3 no gate; 4 unscored events rejected; 5 the event in its own history; 6 a dip of exactly 1 dB counts;
 * 7 a 16-event window; 8 no return condition; 9 the baseline running past the event.
 *
 *   g++ -std=c++17 -Wall -Wextra -Werror -O1 -Iblinky-things tests/unit/test_pumping.cpp -o build/test_pumping
 */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "audio/Pumping.h"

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
static constexpr double FR = 1.0 / FPS;
static constexpr double LAG = 0.0217;            // harness_lag.KICK_EVENT_S
static constexpr double PRE_S = 0.100, A0 = 0.030, A1 = 0.300, LATE_S = 0.096;

static double onsetOf(int64_t e) { return static_cast<double>(e) / FPS - LAG; }

// --- the level -----------------------------------------------------------------------------------------------------------

static void testLevel() {
    float b[Pumping::NB];
    for (int i = 0; i < Pumping::NB; i++) b[i] = 0.5f;   // bands outside the pad band never count
    b[3] = 0.01f, b[4] = 0.02f, b[5] = 0.04f;
    const double want = 20.0 * std::log10((3 * 0.01 + 4 * 0.02 + 6 * 0.04) / 13.0);
    CHECK(std::fabs(Pumping::level(b) - want) < 1e-4, "level %.6f, want %.6f", Pumping::level(b), want);
    for (int i = 0; i < Pumping::NB; i++) b[i] = 0.0f;
    CHECK(std::fabs(Pumping::level(b) - (-240.0)) < 1e-3, "silence reads the floor's -240 dB, got %.3f",
          Pumping::level(b));
}

// --- the frames, from M3's definition in seconds ---------------------------------------------------------------------------

static void testFramesFromSeconds() {
    int bad = 0;
    for (int64_t e = 20; e < 400; e++) {
        for (int64_t e2 = e + 1; e2 <= e + 26; e2++) {
            const double on = onsetOf(e), nx = onsetOf(e2);
            const double end = std::fmin(on + A1, nx);
            const bool cut = nx < on + A1;
            int64_t preLo = -1, preHi = -1, lo = -1, hi = -1, lateLo = -1;
            for (int64_t f = e - 40; f < e + 60; f++) {
                const double ft = static_cast<double>(f) / FPS, c = ft - FR / 2;
                if (ft <= on && ft > on - PRE_S) { if (preLo < 0) preLo = f; preHi = f; }
                if (c >= on + A0 && c < end) {
                    if (lo < 0) lo = f;
                    hi = f;
                    if (c >= end - LATE_S && lateLo < 0) lateLo = f;
                }
            }
            const int64_t decide = static_cast<int64_t>(std::ceil((end + LAG + FR / 2) * FPS - 1e-9));
            const Pumping::Frames got = Pumping::frames(e, cut, e2);
            CHECK(cut == (e2 - e <= Pumping::CUT_MAX), "e %lld e2 %lld: cut %d", (long long)e, (long long)e2, cut);
            const bool emptyRef = lo < 0, emptyGot = got.hi < got.lo;
            bool ok = got.preLo == preLo && got.preHi == preHi && got.decide == decide && emptyRef == emptyGot;
            if (ok && !emptyRef) {
                // early is [lo, lateLo - 1]: empty in the reference when its first late frame is the window's first
                const int64_t refLate = lateLo < 0 ? hi + 1 : lateLo;
                ok = got.lo == lo && got.hi == hi && got.lateLo == refLate;
            }
            if (!ok && bad++ < 5)
                std::printf("  e %lld e2 %lld: got pre %lld..%lld win %lld..%lld late %lld dec %lld; want pre "
                            "%lld..%lld win %lld..%lld late %lld dec %lld\n",
                            (long long)e, (long long)e2, (long long)got.preLo, (long long)got.preHi, (long long)got.lo,
                            (long long)got.hi, (long long)got.lateLo, (long long)got.decide, (long long)preLo,
                            (long long)preHi, (long long)lo, (long long)hi, (long long)lateLo, (long long)decide);
        }
    }
    CHECK(bad == 0, "%d event/next-event pairs whose frames differ from the definition in seconds", bad);
}

// --- synthetic band levels ---------------------------------------------------------------------------------------------------

struct Decision { uint32_t at, e; bool scored; float duck; bool rejected, inForce; };

// Runs frames 1..n at the level levelAt(f) (dB, every band) with kick events on `events`; every decision, in order.
static std::vector<Decision> run(Pumping& p, int64_t n, const std::function<double(int64_t)>& levelAt,
                                 const std::vector<int64_t>& events) {
    std::vector<Decision> out;
    size_t k = 0;
    for (int64_t f = 1; f <= n; f++) {
        float b[Pumping::NB];
        const float m = static_cast<float>(std::pow(10.0, levelAt(f) / 20.0));
        for (int i = 0; i < Pumping::NB; i++) b[i] = m;
        const bool ev = k < events.size() && events[k] == f;
        if (ev) k++;
        if (p.push(static_cast<uint32_t>(f), b, ev))
            out.push_back({static_cast<uint32_t>(f), p.lastFrame(), p.lastScored(), p.lastDuck(), p.lastRejected(),
                           p.lastInForce()});
    }
    return out;
}

// The level of frame f: `base`, less `depth` where its centre is in [a, b) s after any of the events' onsets.
static std::function<double(int64_t)> dipAfter(const std::vector<int64_t>& ev, double base, double depth, double a,
                                               double b) {
    return [=](int64_t f) {
        const double c = static_cast<double>(f) / FPS - FR / 2;
        for (int64_t e : ev) {
            const double r = c - onsetOf(e);
            if (r >= a && r < b) return base - depth;
        }
        return base;
    };
}

static std::vector<int64_t> every(int64_t first, int64_t step, int n) {
    std::vector<int64_t> v;
    for (int i = 0; i < n; i++) v.push_back(first + step * i);
    return v;
}

static void testDipKnownAnswers() {
    const std::vector<int64_t> ev = every(100, 40, 8);
    {   // a 6 dB duck 50-200 ms after each onset: duck 6 dB, at -40 dB and 20 dB lower alike
        for (double base : {-40.0, -60.0}) {
            Pumping p;
            const auto d = run(p, 500, dipAfter(ev, base, 6.0, 0.050, 0.200), ev);
            CHECK(d.size() == ev.size(), "%zu decisions for %zu events", d.size(), ev.size());
            for (const auto& x : d)
                CHECK(x.scored && std::fabs(x.duck - 6.0f) < 0.1f, "base %.0f dB: event %u duck %.3f (scored %d)",
                      base, x.e, x.duck, x.scored);
        }
    }
    {   // no duck: 0
        Pumping p;
        for (const auto& x : run(p, 500, [](int64_t) { return -40.0; }, ev))
            CHECK(x.scored && x.duck == 0.0f, "flat: event %u duck %.3f", x.e, x.duck);
    }
    {   // a dip that starts before the event (150 ms before the onset): the baseline is down too, no dip
        Pumping p;
        for (const auto& x : run(p, 500, dipAfter(ev, -40.0, 6.0, -0.150, 0.200), ev))
            CHECK(x.scored && x.duck < 0.01f, "dip before the event: event %u duck %.3f", x.e, x.duck);
    }
    {   // a dip only on the attack's frames (e-1..e+1): before the window, no dip
        Pumping p;
        auto lv = [&](int64_t f) {
            for (int64_t e : ev) if (f >= e - 1 && f <= e + 1) return -46.0;
            return -40.0;
        };
        for (const auto& x : run(p, 500, lv, ev))
            CHECK(x.scored && x.duck < 0.01f, "attack-frame dip: event %u duck %.3f", x.e, x.duck);
    }
    {   // a duck that starts at the onset and has returned before the window's last 96 ms: 6 dB
        Pumping p;
        for (const auto& x : run(p, 500, dipAfter(ev, -40.0, 6.0, 0.0, 0.180), ev))
            CHECK(x.scored && std::fabs(x.duck - 6.0f) < 0.1f, "duck from the onset: event %u duck %.3f", x.e, x.duck);
    }
    {   // an earlier kick's duck releasing through the window: -6 dB from 120 ms before the onset to 20 ms after, then
        // back linearly to the base at 170 ms: the baseline holds the ducked level, the trough is above it: no dip
        Pumping p;
        auto lv = [&](int64_t f) {
            const double c = static_cast<double>(f) / FPS - FR / 2;
            for (int64_t e : ev) {
                const double u = c - onsetOf(e);
                if (u >= -0.120 && u < 0.020) return -46.0;
                if (u >= 0.020 && u < 0.170) return -46.0 + 6.0 * (u - 0.020) / 0.150;
            }
            return -40.0;
        };
        for (const auto& x : run(p, 500, lv, ev))
            CHECK(x.scored && x.duck < 0.01f, "release of an earlier duck: event %u duck %.3f", x.e, x.duck);
    }
    {   // a decay that continues (no return): no dip
        Pumping p;
        for (const auto& x : run(p, 500, [](int64_t f) { return -20.0 - 0.1 * static_cast<double>(f); }, ev))
            CHECK(x.scored && x.duck < 0.01f, "continuing decay: event %u duck %.3f", x.e, x.duck);
    }
    {   // a swell (rising through the window): no dip
        Pumping p;
        for (const auto& x : run(p, 500, [](int64_t f) { return -80.0 + 0.1 * static_cast<double>(f); }, ev))
            CHECK(x.scored && x.duck < 0.01f, "swell: event %u duck %.3f", x.e, x.duck);
    }
}

static void testCutAndUnscored() {
    {   // the next event 12 frames later cuts the window at e2-1; decided on e2+1; the second at e2+20
        const std::vector<int64_t> ev = {100, 112};
        Pumping p;
        const auto d = run(p, 200, dipAfter({100}, -40.0, 6.0, 0.050, 0.110), ev);
        CHECK(d.size() == 2, "%zu decisions", d.size());
        if (d.size() == 2) {
            CHECK(d[0].e == 100 && d[0].at == 113 && d[0].scored && std::fabs(d[0].duck - 6.0f) < 0.1f,
                  "cut event: e %u at %u scored %d duck %.3f", d[0].e, d[0].at, d[0].scored, d[0].duck);
            CHECK(d[1].e == 112 && d[1].at == 132, "second: e %u at %u", d[1].e, d[1].at);
        }
    }
    {   // a B event 150 ms (9 frames) before a kick whose short duck (80 ms) starts at the kick: B's window ends at the
        // kick, so the kick's duck isn't B's dip; alone, B would read it
        Pumping p;
        const auto d = run(p, 200, dipAfter({109}, -40.0, 6.0, 0.0, 0.080), {100, 109});
        CHECK(d.size() == 2 && d[0].e == 100 && d[0].duck < 0.01f, "B before a kick: duck %.3f",
              d.empty() ? -1.0f : d[0].duck);
        Pumping q;
        const auto alone = run(q, 200, dipAfter({109}, -40.0, 6.0, 0.0, 0.080), {100});
        CHECK(alone.size() == 1 && alone[0].duck > 5.0f, "B alone reads the kick's duck: %.3f",
              alone.empty() ? -1.0f : alone[0].duck);
    }
    {   // the next event within ~130 ms (5 frames): no room for a trough and a return, unscored
        Pumping p;
        const auto d = run(p, 200, dipAfter({100}, -40.0, 6.0, 0.030, 0.060), {100, 105});
        CHECK(d.size() == 2 && !d[0].scored && d[1].scored, "close pair: %zu decisions, first scored %d", d.size(),
              d.empty() ? -1 : d[0].scored);
        CHECK(p.unscored() == 1 && p.decided() == 2 && !p.hasDuck() == false, "counts: unscored %u decided %u",
              p.unscored(), p.decided());
    }
    {   // an uncut event is decided on e+20
        Pumping p;
        const auto d = run(p, 200, [](int64_t) { return -40.0; }, {100});
        CHECK(d.size() == 1 && d[0].at == 120, "uncut decision at %u", d.empty() ? 0u : d[0].at);
    }
}

// --- the rule ------------------------------------------------------------------------------------------------------------------

// Events 40 frames apart; dips[i]: event i ducks 6 dB ('d'), or not ('n'), or is unscored ('u': a companion event 5
// frames after it, not itself listed, leaves it no room; the companion is scored, a non-dip). Returns the decisions of
// the listed events.
static std::vector<Decision> ruleRun(Pumping& p, const char* dips) {
    std::vector<int64_t> ev, ducked, listed;
    int64_t f = 100;
    for (const char* c = dips; *c; c++, f += 40) {
        ev.push_back(f);
        listed.push_back(f);
        if (*c == 'd') ducked.push_back(f);
        if (*c == 'u') ev.push_back(f + 5);
    }
    const auto all = run(p, f + 40, dipAfter(ducked, -40.0, 6.0, 0.050, 0.200), ev);
    std::vector<Decision> out;
    for (const auto& x : all)
        for (int64_t e : listed) if (x.e == e) out.push_back(x);
    return out;
}

static std::string rep(char c, int n) { return std::string(static_cast<size_t>(n), c); }

static void testRule() {
    CHECK(!Pumping::dipped(1.0f) && Pumping::dipped(1.001f), "strict 1 dB");
    {   // nothing in force before 32 scored events: a non-dip is kept, whatever came before
        Pumping p;
        const auto d = ruleRun(p, (rep('d', 31) + "n").c_str());
        CHECK(d.size() == 32 && !d.back().rejected && !d.back().inForce, "31 dips then a non-dip: rejected %d",
              d.empty() ? -1 : d.back().rejected);
        CHECK(!d.empty() && !d[0].rejected, "the first non-dip of a run is never rejected");
    }
    {   // 32 dips: in force; the next non-dip is rejected, and a dip after it isn't
        Pumping p;
        const auto d = ruleRun(p, (rep('d', 32) + "nd").c_str());
        CHECK(d.size() == 34 && d[32].rejected && d[32].inForce && !d[33].rejected, "32 dips, n, d: %d %d",
              d.size() > 32 ? d[32].rejected : -1, d.size() > 33 ? d[33].rejected : -1);
        CHECK(p.rejected() == 1 && p.inForce(), "rejected %u, in force %d", p.rejected(), p.inForce());
    }
    {   // exactly half of the last 32 dipped: in force (the next non-dip rejected); 15 of 32: not
        Pumping p;
        std::string half;
        for (int i = 0; i < 16; i++) half += "dn";
        auto d = ruleRun(p, (half + "n").c_str());
        CHECK(d.size() == 33 && d[32].rejected, "16 of 32 then a non-dip: rejected %d", d.size() > 32 ? d[32].rejected : -1);
        Pumping q;
        std::string less = "n" + half.substr(1);   // 15 dips in 32
        d = ruleRun(q, (less + "n").c_str());
        CHECK(d.size() == 33 && !d[32].rejected, "15 of 32 then a non-dip: rejected %d", d.size() > 32 ? d[32].rejected : -1);
    }
    {   // unscored events are never rejected and don't count toward the window
        Pumping p;
        const auto d = ruleRun(p, (rep('d', 32) + "u" + "n").c_str());
        CHECK(d.size() == 34 && !d[32].scored && !d[32].rejected && d[33].rejected, "unscored kept: %d, next rejected %d",
              d.size() > 32 ? d[32].rejected : -1, d.size() > 33 ? d[33].rejected : -1);
        // 30 dips, an unscored event and its scored companion (a non-dip, 5 frames on): 31 scored, not in force
        Pumping q;
        const auto e = ruleRun(q, (rep('d', 30) + "u" + "n").c_str());
        CHECK(e.size() == 32 && !e[31].rejected && q.unscored() == 1, "30 dips and an unscored: rejected %d, unscored %u",
              e.size() > 31 ? e[31].rejected : -1, q.unscored());
    }
    {   // 16 dips are not enough (32 needed): the next non-dip is kept
        Pumping p;
        const auto d = ruleRun(p, (rep('d', 16) + "n").c_str());
        CHECK(d.size() == 17 && !d[16].rejected, "16 dips then a non-dip: rejected %d", d.size() > 16 ? d[16].rejected : -1);
    }
    {   // the rule reads only earlier decisions: the event's own bit never joins its own judgement
        Pumping p;
        std::string mix;
        for (int i = 0; i < 16; i++) mix += "nd";   // the last 32: 16 dips, the newest a dip
        const auto d = ruleRun(p, (mix + "n").c_str());
        CHECK(d.size() == 33 && d[32].rejected, "16 of 32 newest-first then a non-dip: rejected %d",
              d.size() > 32 ? d[32].rejected : -1);
    }
}

static void testJumpAndReset() {
    Pumping p;
    float b[Pumping::NB];
    for (int i = 0; i < Pumping::NB; i++) b[i] = 0.01f;
    for (uint32_t f = 1; f <= 100; f++) p.push(f, b, f == 90);
    p.push(500, b, false);   // a jump: the pending event is dropped, counted
    CHECK(p.dropped() == 1 && p.decided() == 0, "jump: dropped %u decided %u", p.dropped(), p.decided());
    for (uint32_t f = 501; f <= 530; f++) p.push(f, b, f == 503);   // pre reaches before the jump: only held frames
    CHECK(p.decided() == 1 && p.lastScored(), "after the jump: decided %u scored %d", p.decided(), p.lastScored());
    p.reset();
    CHECK(!p.hasLast() && !p.hasDuck() && p.decided() == 0 && p.dropped() == 0, "reset");
}

int main() {
    testLevel();
    testFramesFromSeconds();
    testDipKnownAnswers();
    testCutAndUnscored();
    testRule();
    testJumpAndReset();
    std::printf("sizeof(Pumping) %zu B\n", sizeof(Pumping));
    if (failures) {
        std::printf("%d Pumping check(s) failed\n", failures);
        return 1;
    }
    std::printf("all Pumping checks passed\n");
    return 0;
}
