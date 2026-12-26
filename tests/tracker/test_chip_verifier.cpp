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
//   8. The flip study on one track's two runs (lags 200 and 250 ms), by hand: which pairs flip, the hit lost and the
//      false pick kept, the unpartnered pick before a pair, the Dice counts, drum F with the flips decided by truth and
//      by the pair's mean vp, the strength cut-off matched to vp's drop rate.
//   9. Its statistics by hand: a vp at the cut-off kept; the noise model's predicted flip rate; P(flip) after a flip;
//      the autocorrelation centred per track (-0.75, strung together 0.425).
//  10. Its bootstrap by track: a 2-pair track of flips and a 100-pair track of none give a lower bound of 0 (a quarter
//      of the resamples draw the small track twice), which a pair-level draw can't.
//
// Must-fail mutants (CPV_MUTANT 1-16, chip_verifier.h): tests/tracker/test_chip_pl.sh builds this file once per mutant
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

// ---- the flip study ----

static double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// A run of picks (t, vp or NAN for none, strength, truth) at the given lag, seek 10 s, kicks at 1-4 s (track
// segment), duration 10 s; its fCut[0] from drumFAt.
static cpv::Run flipRun(int run, double lagS, const std::vector<std::vector<double>>& picks) {
    cpv::Run r;
    r.track = "synthetic";
    r.chip = "c";
    r.run = run;
    r.lagS = lagS;
    r.lagMs = 1000.0 * lagS;
    r.seek = 10.0;
    r.durationS = 10.0;
    r.labels = std::make_shared<const bs::DrumLabels>(kicks14());
    for (const auto& x : picks) {
        cpv::Pick p;
        p.t = x[0];
        p.state = std::isnan(x[1]) ? cpv::VP_NONE : cpv::VP_SET;
        p.vp = std::isnan(x[1]) ? 0.0 : x[1];
        p.strength = x[2];
        p.truth = static_cast<int>(x[3]);
        r.picks.push_back(p);
    }
    r.fCut[0] = cpv::drumFAt(r.picks, cpv::CUTS[0], *r.labels, r.durationS, r.lagMs);
    return r;
}

// 8. One track's repeat, worked by hand. Run 1 (lag 200 ms) and run 2 (lag 250 ms) pair at 1.2/1.25 (both kept),
//    2.2/2.25 (0.05 against 0.3: a flip, run 1 drops a hit), 2.7/2.75 (0.5 against 0.02: a flip, run 1 keeps a false
//    pick), 3.2/3.25 (both dropped), 4.2/4.25 (no vp: kept, not a pair the flips read); run 1's 6.0 and run 2's 0.6 are
//    unpartnered (track clock 15.8 and 10.35: the 0.6 is in the 2 s before the pairs at 11.0 and 12.0).
static void testFlipSeq() {
    const double D = bs::PICK_DRUM, F = bs::PICK_FALSE;
    const cpv::Run a = flipRun(1, 0.2, {{1.2, 0.5, 1.0, D}, {2.2, 0.05, 0.3, D}, {2.7, 0.5, 0.9, F}, {3.2, 0.08, 0.2, D},
                                        {4.2, NAN, 1.0, D}, {6.0, 0.9, 2.0, F}});
    const cpv::Run b = flipRun(2, 0.25, {{0.6, 0.9, 2.0, F}, {1.25, 0.6, 1.0, D}, {2.25, 0.3, 0.8, D}, {2.75, 0.02, 0.1, F},
                                         {3.25, 0.06, 0.2, D}, {4.25, NAN, 1.0, D}});
    CHECK(near(a.fCut[0], 0.5) && near(b.fCut[0], 0.75), "cut F by hand: %.4f %.4f", a.fCut[0], b.fCut[0]);
    cpv::FlipSeq s;
    try {
        s = cpv::flipSeq(a, b);
    } catch (const std::exception& e) {
        CHECK(false, "flipSeq threw: %s", e.what());
        return;
    }
    CHECK(s.paired == 5 && s.pairs.size() == 4, "5 paired, 4 with a vp in both (%lld, %zu)", s.paired, s.pairs.size());
    if (s.pairs.size() != 4) return;
    int flips = 0;
    for (const auto& r : s.pairs) flips += r.flip();
    CHECK(flips == 2 && s.pairs[1].flip() && s.pairs[2].flip(), "pairs 2 and 3 flip (%d)", flips);
    CHECK(s.hitsLost == 1 && s.falseKept == 1, "a hit lost, a false pick kept (%lld, %lld)", s.hitsLost, s.falseKept);
    CHECK(s.pairs[0].unpBefore && s.pairs[1].unpBefore && !s.pairs[2].unpBefore && !s.pairs[3].unpBefore,
          "the unpartnered 10.35 is before the pairs at 11.0 and 12.0 only");
    CHECK(near(s.pairs[0].dt, 0.0, 1e-12) && near(s.pairs[0].tc, 11.0, 1e-12), "on the track clock");
    // kept: run 1 keeps 1.2 2.7 4.2 6.0, run 2 0.6 1.25 2.25 4.25, both kept in pairs 1 and 5
    CHECK(s.n1 == 6 && s.n2 == 6 && s.k1 == 4 && s.k2 == 4 && s.pairedKept == 2, "kept %lld %lld, pairs %lld", s.k1, s.k2,
          s.pairedKept);
    CHECK(s.t1 == 4 && s.t2 == 4 && s.pairedTrue == 4 && s.kt1 == 2 && s.kt2 == 3 && s.pairedKeptTrue == 2,
          "true %lld %lld %lld, kept true %lld %lld %lld", s.t1, s.t2, s.pairedTrue, s.kt1, s.kt2, s.pairedKeptTrue);
    // by truth: run 1 keeps 2.2 (a hit) and drops 2.7 (false): 3 of 4 hits on 4 picks = 0.75; run 2 unchanged 0.75
    CHECK(near(s.fCut, 0.625) && near(s.fOracle, 0.75), "oracle %.4f against %.4f", s.fOracle, s.fCut);
    // by the pair's mean vp (0.175, 0.26: both kept): run 1 5 picks 3 hits 6/9, run 2 5 picks 3 hits 6/9
    CHECK(near(s.fMean, 6.0 / 9.0), "mean rule %.4f", s.fMean);
    // the strength cut-off: vp drops 4 of the 8 paired picks; their strengths' median 0.55 drops the same 4
    CHECK(near(s.strengthCut, 0.55) && s.pairs[1].sFlip && s.pairs[2].sFlip && !s.pairs[3].sFlip,
          "strength cut %.3f", s.strengthCut);
    // the report's Dice: picks 2*5/(6+6), true 2*4/(4+4), kept 2*2/(4+4), kept true 2*2/(2+3); its strength flips 2
    const cpv::FlipReport r = cpv::flipReport("t", {{&s}}, 200);
    CHECK(near(r.dicePicks(), 10.0 / 12.0) && near(r.diceTrue(), 1.0) && near(r.diceKept(), 0.5) &&
              near(r.diceKeptTrue(), 0.8),
          "Dice %.3f %.3f %.3f %.3f", r.dicePicks(), r.diceTrue(), r.diceKept(), r.diceKeptTrue());
    CHECK(r.sFlips == 2 && r.unpN[1] == 2 && r.unpF[1] == 1 && r.clsN[cpv::PC_HIT] == 3 && r.clsF[cpv::PC_HIT] == 1 &&
              r.clsN[cpv::PC_FALSE] == 1 && r.clsF[cpv::PC_FALSE] == 1 && r.clsN[cpv::PC_MIXED] == 0 && r.nearFlips == 0,
          "the report's counts");
    CHECK(near(r.costOracle.mean, 0.125) && near(r.costMean.mean, 6.0 / 9.0 - 0.625), "costs %.4f %.4f",
          r.costOracle.mean, r.costMean.mean);
}

static cpv::PairRec logitPair(double l1, double l2) {
    cpv::PairRec r;
    r.vp1 = sigmoid(l1);
    r.vp2 = sigmoid(l2);
    return r;
}

// 9. The statistics by hand.
static void testFlipStats() {
    // a vp exactly at the cut-off is kept: no flip against 0.5
    cpv::PairRec at;
    at.vp1 = 0.1;
    at.vp2 = 0.5;
    CHECK(!at.flip(), "0.1 is kept at cut-off 0.1");
    // the noise model: pairs (m = c, D = +-2), (m = c + 2, D = +-2); D's median 0, MAD 2: sd 2.9652;
    // P = 1, 1, 2 (1 - Phi(4 / 2.9652)) twice
    const double c = std::log(0.1 / 0.9);
    cpv::FlipSeq s;
    s.pairs = {logitPair(c + 1, c - 1), logitPair(c - 1, c + 1), logitPair(c + 3, c + 1), logitPair(c + 1, c + 3)};
    const cpv::FlipStats f = cpv::flipStats({&s});
    const double tail = 2.0 * (1.0 - 0.5 * std::erfc(-(4.0 / 2.9652) / std::sqrt(2.0)));
    CHECK(f.pairs == 4 && f.flips == 2 && near(f.agree, 0.5), "2 of 4 flip");
    CHECK(near(f.sdRobust, 2.9652, 1e-9) && near(f.predRobust, (2.0 + 2.0 * tail) / 4.0, 1e-9),
          "predicted %.4f (sd %.4f)", f.predRobust, f.sdRobust);
    CHECK(near(f.sdPlain, std::sqrt(16.0 / 3.0), 1e-9), "plain sd %.4f", f.sdPlain);
    CHECK(near(f.afterFlip, 0.5) && near(f.afterStable, 0.0), "after a flip %.2f, after a stable pair %.2f", f.afterFlip,
          f.afterStable);
    // the autocorrelation per track: D (1.5, 0.5, 1.5, 0.5) and (-0.5, -1.5, -0.5, -1.5), each centred: lag 1 -0.75
    cpv::FlipSeq x, y;
    for (double d : {1.5, 0.5, 1.5, 0.5}) x.pairs.push_back(logitPair(2.0 + d, 2.0));
    for (double d : {-0.5, -1.5, -0.5, -1.5}) y.pairs.push_back(logitPair(2.0 + d, 2.0));
    const cpv::FlipStats g = cpv::flipStats({&x, &y});
    CHECK(near(g.acf1, -0.75, 1e-6), "lag 1 %.4f (strung together 0.425)", g.acf1);
    CHECK(near(g.acfFar, 0.0), "no lag 16 in 4 pairs");
}

// 10. The bootstrap by track: one track of 2 flipping pairs and one of 100 stable; a quarter of the resamples draw the
//     small track twice (agreement 0), so the lower bound is 0; a pair-level draw can't reach it.
static void testFlipBoot() {
    cpv::FlipSeq small, big;
    small.track = "small";
    big.track = "big";
    small.fCut = small.fOracle = small.fMean = big.fCut = big.fOracle = big.fMean = 0.5;   // no runs: no drum F
    small.pairs = {logitPair(1, -5), logitPair(-5, 1)};
    for (int i = 0; i < 100; i++) big.pairs.push_back(logitPair(2 + 0.01 * i, 2));
    const cpv::FlipReport r = cpv::flipReport("t", {{&small}, {&big}}, 2000);
    CHECK(near(r.all.agree, 100.0 / 102.0), "pooled %.4f", r.all.agree);
    CHECK(near(r.agreeLo, 0.0) && near(r.agreeHi, 1.0), "by track [%.3f, %.3f]", r.agreeLo, r.agreeHi);
    CHECK(r.trackAgree.size() == 2 && near(r.trackAgree[0], 0.0) && near(r.trackAgree[1], 1.0), "per track");
    CHECK(r.clsN[cpv::PC_FALSE] == 102 && r.clsF[cpv::PC_FALSE] == 2, "classes: all false by default");
}

int main() {
    testEvents();
    testAssign();
    testDrumF();
    testRun();
    testAuroc();
    testRepeat();
    testStudy();
    testFlipSeq();
    testFlipStats();
    testFlipBoot();
    if (failures) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("chip_verifier: all passed (CPV_MUTANT %d)\n", CPV_MUTANT);
    return 0;
}
