// Known-answer tests for the onset verifier on the chips (tests/tracker/chip_verifier.h), each answer worked out from
// the case's construction (synthetic streams and runs: no capture in the repo):
//
//   1. The vp events: the first line's value is no event, a change is, a repeat isn't; a null after a value refused.
//   2. A pick's vp (lines every 16 ms, printed 4 ms after their frame): a pick sent 2 ms after a line has that line's
//      frame; its event 3 frames on is its vp (delay 3); an unscored pick 7 frames before the next pick's event
//      expires (no vp) and the next pick gets it; a pick whose pHit repeats the last one's has none; an event with no
//      pick waiting is an orphan; a pick before the first line has no frame.
//   3. Drum F at a cut-off (kicks at 1-4 s, a 200 ms lag): picks with a vp below the cut-off dropped, a pick without
//      one kept: 0.889 today, 0.857 at 0.1, 0.667 at 0.3.
//   4. A run read from its bundle entry: drum F today reproduced, a box drumF off by more than one true positive
//      refused, a searched lag refused, lagPriorMs against lagMs refused; the truth per pick at the box's lag.
//   5. AUROC by hand (0.75 with no ties, a tie a half, NaN with one class); the by-track bootstrap: one perfectly
//      separated two-pick track and one 100-pick track of ties give an upper bound of 1.0 (a quarter of the resamples
//      draw the small track twice), and a pick-level resample can't.
//   6. The repeats on the track clock (runs at lags 200 and 250 ms): three picks paired, two of three kept alike at 0.1,
//      all at 0.3; on the run clock (50 ms apart) none would pair.
//   7. A chip's study over two tracks of two runs: the means per track, the gain, the repeats' gain arrays.
//
// Must-fail mutants (CPV_MUTANT 1-8, chip_verifier.h): tests/tracker/test_chip_pl.sh builds this file once per mutant
// and requires a failure.
//
//   g++ -std=c++17 -O2 -I<corpus>/cpp -Iblinky-things -Itests/tracker tests/tracker/test_chip_verifier.cpp -o build/t
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "chip_verifier.h"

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

namespace bs = blinky_scoring;
using bs::json::Value;

static bool throwsWith(const std::function<void()>& f, const std::string& part) {
    try {
        f();
    } catch (const std::exception& e) {
        return std::string(e.what()).find(part) != std::string::npos;
    }
    return false;
}

static bool near(double a, double b, double tol = 1e-9) { return std::fabs(a - b) <= tol; }

// A stream of n lines, line k at 0.016 k + 0.004 s with sf 100 + k; vp at each line from `vp` (NAN: null).
static std::vector<cpv::Line> stream(const std::vector<double>& vp) {
    std::vector<cpv::Line> out;
    for (size_t k = 0; k < vp.size(); k++)
        out.push_back({0.016 * static_cast<double>(k) + 0.004, 100 + static_cast<long long>(k), !std::isnan(vp[k]),
                       std::isnan(vp[k]) ? 0.0 : vp[k]});
    return out;
}

static void testEvents() {
    const auto l = stream({0.5, 0.5, 0.7, 0.7, 0.2});
    const auto e = cpv::vpEvents(l, "t");
    CHECK(e.size() == 2 && e[0] == 2 && e[1] == 4, "events at lines 2 and 4 (got %zu)", e.size());
    CHECK(cpv::vpEvents(stream({NAN, NAN, 0.3}), "t") == std::vector<size_t>{2}, "the first value after nulls is one");
    CHECK(throwsWith([] { cpv::vpEvents(stream({0.5, NAN}), "t"); }, "vp null after a value"), "a null after a value");
}

static void testAssign() {
    std::vector<double> vp(200, 0.5);   // the last track's value, carried in
    auto set = [&](size_t from, double v) {
        for (size_t k = from; k < vp.size(); k++) vp[k] = v;
    };
    set(13, 0.8);    // pick A (line 10): delay 3
    set(37, 0.3);    // pick C (line 34): delay 3; pick B (line 30) scored nothing
    // pick D (line 60): its pHit repeats 0.3, no change
    set(100, 0.9);   // an event with no pick waiting
    const auto lines = stream(vp);
    const auto ev = cpv::vpEvents(lines, "t");
    CHECK(ev.size() == 3, "3 events (got %zu)", ev.size());
    std::vector<cpv::Pick> p(5);
    p[0].t = 0.001;   // before the first line
    const int at[4] = {10, 30, 34, 60};
    for (int i = 0; i < 4; i++) p[static_cast<size_t>(i + 1)].t = 0.016 * at[i] + 0.006;
    const long long orphans = cpv::assignVp(p, lines, ev);
    CHECK(orphans == 1, "one orphan (got %lld)", orphans);
    CHECK(p[0].state == cpv::VP_NO_LINE && p[0].frame == -1, "before the first line: no frame");
    CHECK(p[1].frame == 110 && p[1].state == cpv::VP_SET && near(p[1].vp, 0.8) && p[1].delay == 3,
          "A: frame %lld, vp %.3f, delay %lld", p[1].frame, p[1].vp, p[1].delay);
    CHECK(p[2].state == cpv::VP_NONE, "B unscored: expired, no vp (state %d)", p[2].state);
    CHECK(p[3].state == cpv::VP_SET && near(p[3].vp, 0.3) && p[3].delay == 3, "C gets its own event");
    CHECK(p[4].state == cpv::VP_NONE, "D: the same pHit again, no visible vp");
}

static bs::DrumLabels kicks14() {
    bs::DrumLabels l;
    l.kicks = {1.0, 2.0, 3.0, 4.0};
    return l;
}

static std::vector<cpv::Pick> fivePicks() {
    // (t, vp or none): 1.2 0.9 | 2.2 none | 2.7 0.05 (false) | 3.2 0.2 | 4.2 0.05 (true, dropped at both cut-offs)
    const double t[5] = {1.2, 2.2, 2.7, 3.2, 4.2}, v[5] = {0.9, NAN, 0.05, 0.2, 0.05};
    std::vector<cpv::Pick> p(5);
    for (int i = 0; i < 5; i++) {
        p[static_cast<size_t>(i)].t = t[i];
        p[static_cast<size_t>(i)].strength = 1.0;
        p[static_cast<size_t>(i)].state = std::isnan(v[i]) ? cpv::VP_NONE : cpv::VP_SET;
        p[static_cast<size_t>(i)].vp = std::isnan(v[i]) ? 0.0 : v[i];
    }
    return p;
}

static void testDrumF() {
    const auto l = kicks14();
    const auto p = fivePicks();
    const double today = cpv::drumFAt(p, -1.0, l, 10.0, 200.0);
    CHECK(near(today, 2 * 0.8 / 1.8), "today 0.889 (got %.4f)", today);
    const double c1 = cpv::drumFAt(p, 0.1, l, 10.0, 200.0), c3 = cpv::drumFAt(p, 0.3, l, 10.0, 200.0);
    CHECK(near(c1, 2 * 0.75 / 1.75), "cut 0.1: 0.857 (got %.4f)", c1);
    CHECK(near(c3, 2 * 0.5 / 1.5), "cut 0.3: 0.667 (got %.4f)", c3);
}

static std::string entryJson(const std::string& lagSource, double prior, double lag, double drumF, int det) {
    std::string tr, mt, sf, vp;
    const double t[5] = {1.2, 2.2, 2.7, 3.2, 4.2};
    for (int i = 0; i < 5; i++) tr += std::string(i ? "," : "") + "{\"t\":" + std::to_string(t[i]) + ",\"strength\":1}";
    for (int k = 0; k < 400; k++) {
        mt += std::string(k ? "," : "") + std::to_string(0.016 * k + 0.004);
        sf += std::string(k ? "," : "") + std::to_string(100 + k);
        vp += std::string(k ? "," : "") + "0.5";
    }
    char s[200];
    std::snprintf(s, sizeof s,
                  "\"score\":{\"drums\":{\"lagSource\":\"%s\",\"lagPriorMs\":%.4f,\"lagMs\":%.1f,\"drumF\":%.4f,"
                  "\"detections\":%d}}",
                  lagSource.c_str(), prior, lag, drumF, det);
    return "{\"capture\":{\"transients\":[" + tr + "],\"music\":{\"t\":[" + mt + "],\"fields\":{\"sf\":[" + sf +
           "],\"vp\":[" + vp + "]}}}," + s + "}";
}

static void testRun() {
    cpl::Unit u;
    u.file = "x.json";
    u.track = "synthetic";
    u.run = 1;
    u.durationS = 10.0;
    const auto l = kicks14();
    const cpv::Run ok = cpv::scoreRun(u, "nrf52840", bs::json::parse(entryJson("measured", 200.0, 200.0, 0.8889, 5)), l);
    CHECK(!ok.error && near(ok.fToday, 2 * 0.8 / 1.8) && ok.picks.size() == 5, "drum F reproduced (%s)",
          ok.error ? ok.error->c_str() : "");
    CHECK(ok.picks[2].truth == bs::PICK_FALSE && ok.picks[0].truth == bs::PICK_DRUM && ok.picks[4].truth == bs::PICK_DRUM,
          "the truth at the box's lag");
    CHECK(ok.count(cpv::VP_NONE) == 5, "no vp changes: no vp");
    const cpv::Run off = cpv::scoreRun(u, "nrf52840", bs::json::parse(entryJson("measured", 200.0, 200.0, 0.5, 5)), l);
    CHECK(off.error && off.error->find("doesn't reproduce") != std::string::npos, "a box drumF far off refused");
    const cpv::Run cnt = cpv::scoreRun(u, "nrf52840", bs::json::parse(entryJson("measured", 200.0, 200.0, 0.8889, 6)), l);
    CHECK(cnt.error, "another detection count refused");
    const cpv::Run se = cpv::scoreRun(u, "nrf52840", bs::json::parse(entryJson("searched", 200.0, 200.0, 0.8889, 5)), l);
    CHECK(se.error && se.error->find("no measured lag") != std::string::npos, "a searched lag refused");
    CHECK(throwsWith([&] { cpv::scoreRun(u, "c", bs::json::parse(entryJson("measured", 200.0, 201.0, 0.8889, 5)), l); },
                     "disagree"),
          "lagPriorMs against lagMs");
}

static void testAuroc() {
    CHECK(near(cpv::auroc({0.1, 0.4, 0.35, 0.8}, {0, 0, 1, 1}), 0.75), "0.75 by hand");
    CHECK(near(cpv::auroc({1, 1}, {0, 1}), 0.5), "a tie a half (got %.3f)", cpv::auroc({1, 1}, {0, 1}));
    CHECK(std::isnan(cpv::auroc({1, 2}, {1, 1})), "one class: NaN");
    std::vector<cpv::Scored> tracks(2);
    tracks[0].vp = {0.9, 0.1};
    tracks[0].strength = {0.5, 0.5};
    tracks[0].truth = {1, 0};
    for (int i = 0; i < 100; i++) {
        tracks[1].vp.push_back(0.5);
        tracks[1].strength.push_back(0.5);
        tracks[1].truth.push_back(i % 2);
    }
    const cpv::AurocCI c = cpv::pooledAuroc(tracks, 2000);
    CHECK(near(c.vpHi, 1.0) && near(c.vpLo, 0.5), "by track: [%.3f, %.3f], not [0.5, 1.0]", c.vpLo, c.vpHi);
    CHECK(near(c.strength, 0.5) && c.vp > 0.5, "pooled: vp %.3f, strength %.3f", c.vp, c.strength);
}

static cpv::Run repRun(int run, double lagS, const std::vector<double>& t, const std::vector<double>& vp) {
    cpv::Run r;
    r.track = "synthetic";
    r.chip = "c";
    r.run = run;
    r.lagS = lagS;
    r.seek = 10.0;
    for (size_t i = 0; i < t.size(); i++) {
        cpv::Pick p;
        p.t = t[i];
        p.state = cpv::VP_SET;
        p.vp = vp[i];
        r.picks.push_back(p);
    }
    return r;
}

static void testRepeat() {
    const cpv::Run a = repRun(1, 0.2, {1.2, 2.2, 3.2}, {0.9, 0.05, 0.5});
    const cpv::Run b = repRun(2, 0.25, {1.25, 2.25, 3.25, 5.0}, {0.8, 0.2, 0.4, 0.1});
    const cpv::Repeat r = cpv::repeatPairs(a, b);
    CHECK(r.paired == 3 && r.bothVp == 3, "three paired (got %lld)", r.paired);
    CHECK(r.agree[0] == 2 && r.agree[1] == 3, "alike at 0.1: 2, at 0.3: 3 (got %lld, %lld)", r.agree[0], r.agree[1]);
}

static void testStudy() {
    std::vector<cpv::Run> runs;
    const char* tracks[2] = {"a", "b"};
    for (int k = 0; k < 2; k++)
        for (int run = 1; run <= 2; run++) {
            cpv::Run r = repRun(run, 0.2, {1.2, 2.2, 3.2, 4.2}, {0.9, 0.05, 0.6, 0.02});
            r.track = tracks[k];
            r.events = 4;   // one per pick, no orphan
            r.picks[0].truth = r.picks[2].truth = bs::PICK_DRUM;   // the high vp's true, the low ones false
            r.fToday = 0.5 + 0.1 * k;
            r.fCut[0] = r.fToday + 0.1 * run;
            r.fCut[1] = r.fToday + 0.05;
            runs.push_back(r);
        }
    const cpv::ChipStudy s = cpv::study(runs, "c");
    CHECK(s.tracks.size() == 2 && near(s.fToday[0], 0.5) && near(s.fToday[1], 0.6), "per-track means");
    CHECK(near(s.gain[0].mean, 0.15) && near(s.gain[1].mean, 0.05), "gains %.3f %.3f", s.gain[0].mean, s.gain[1].mean);
    CHECK(s.repTracks.size() == 2 && near(s.gain1[0][0], 0.1) && near(s.gain2[0][0], 0.2), "the repeats' gains");
    CHECK(s.repBoth == 8 && s.repAgree[0] == 8 && near(s.pooled.vp, 1.0) && s.withinVp == 2, "repeats and AUROC");
    CHECK(s.set == 16 && s.picks == 16 && s.readable(), "every pick has a vp");
}

int main() {
    testEvents();
    testAssign();
    testDrumF();
    testRun();
    testAuroc();
    testRepeat();
    testStudy();
    if (failures) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("chip_verifier: all passed (CPV_MUTANT %d)\n", CPV_MUTANT);
    return 0;
}
