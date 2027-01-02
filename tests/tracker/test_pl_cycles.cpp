// Known-answer tests for the pattern lock studies' cycle placement (tests/tracker/pl_cycles.h) and its statistics
// (tests/tracker/study_stats.h), each answer worked out by hand from the case's construction:
//
//   1. A record's fields and masks: byte i's bit k is bin 8 i + k; malformed records, masks and sequences are
//      refused.
//   2. Placement: a record with report frame 1000, back 10 frames (655360 Q16), period 32 frames (2097152 Q16), 32 bins
//      and bins 0 and 31 set starts at 990 / 62.5 - 0.0217 = 15.8183 s and predicts 15.8183 and
//      15.8183 + 31/32 x 0.512 = 16.3143 s: a cycle spanning its report (16.0 s on the harness clock, 15.9783 on the
//      labels'); the lag moves every time by exactly -0.0217 s; a half-frame back; an empty mask abstains.
//   3. The run's length.
//   4. Statistics: numpy's linear quantile; the paired bootstrap of a constant delta is that delta exactly, of {0, 1}
//      the interval [0, 1]; the sign-flip p by enumeration (d = 1, 2, 3: 2 of 8; four equal deltas: 2 of 16; 1, -1:
//      all 4), the sampled path against the exact one; BH and Holm by hand (sorted, capped, NaN rows left out).
//
// Must-fail mutants (PLS_MUTANT, pl_cycles.h and study_stats.h): tests/tracker/test_pl_cycles.sh builds this file
// once per mutant and requires a failure.
//
//   g++ -std=c++17 -O2 -I<corpus>/cpp -Itests/tracker tests/tracker/test_pl_cycles.cpp -o build/test_pl_cycles
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "pl_cycles.h"
#include "study_stats.h"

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

static bool near(double x, double y, double tol = 1e-12) { return std::fabs(x - y) <= tol; }

static bool throws(const std::function<void()>& f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

static void testMasks() {
    using plc::maskBins;
    CHECK(maskBins("02", 8) == std::vector<long long>({1}), "byte 0 bit 1 is bin 1");
    CHECK(maskBins("0001", 16) == std::vector<long long>({8}), "byte 1 bit 0 is bin 8");
    CHECK(maskBins("8001", 9) == std::vector<long long>({7, 8}), "bins 7 and 8");
    CHECK(maskBins("FF", 8).size() == 8, "uppercase hex");
    CHECK(maskBins("", 0).empty(), "no bins");
    CHECK(maskBins("00", 1).empty(), "one bin, none set");
    CHECK(throws([] { maskBins("ff", 3); }), "a bin past the mask's length");
    CHECK(throws([] { maskBins("00", 9); }), "too few bytes");
    CHECK(throws([] { maskBins("0000", 8); }), "too many bytes");
    CHECK(throws([] { maskBins("0g", 8); }), "a non-hex digit");
    CHECK(throws([] { maskBins("012", 8); }), "odd length");
}

static const char* REC = "[7,6,1000,655360,2097152,1,32,\"01000080\"]";

static void testRecord() {
    const plc::Record r = plc::parseRecord(REC, "t");
    CHECK(r.cycle == 7 && r.variant == 6 && r.frame == 1000 && r.backQ == 655360 && r.pQ == 2097152, "fields");
    CHECK(r.lock && r.len == 32, "lock and length");
    CHECK(r.bins == std::vector<long long>({0, 31}), "signal bins 0 and 31");
    CHECK(near(r.startFrames(), 990.0) && near(r.periodFrames(), 32.0), "start %.9g period %.9g", r.startFrames(),
          r.periodFrames());

    const char* bad[] = {
        "[7,6,1000,655360,2097152,1,32]",                             // 7 fields
        "[7,6,1000,655360,2097152,1,32,\"01000080\",4,\"05\",0]",     // the record before 2026-12-31 (a second pattern)
        "[7,6,1000,655360,0,1,32,\"01000080\"]",                      // period 0
        "[7,6,1000,655360,2097152,2,32,\"01000080\"]",                // lock 2
        "[7,6,1000,655360,2097152,1,0,\"\"]",                         // no bins
        "[7,6,1000,655360,2097152,1,32,1]",                           // a mask not a string
        "[7,6,1000.5,655360,2097152,1,32,\"01000080\"]",              // a fractional frame
        "[0,6,1000,655360,2097152,1,32,\"01000080\"]",                // cycle 0
        "[7,6,1000,655360,2097152,1,32,\"0100008\"]",                 // odd mask
        "[7,6,1000,655360,2097152,1,4,\"ff\"]",                       // a bin past its length
        "[7,6,1000,655360,2097152,1,265,\"01000080\"]",               // past MAX_BINS
        "7,6,1000",                                                   // not an array
    };
    for (const char* b : bad) CHECK(throws([b] { plc::parseRecord(b, "bad"); }), "accepted %s", b);
}

static std::string rec(int cycle, int variant, int frame) {
    return "[" + std::to_string(cycle) + "," + std::to_string(variant) + "," + std::to_string(frame) +
           ",0,2097152,0,32,\"00000000\"]";
}

static void testSequence() {
    const auto ok = plc::parseRecords({rec(1, 5, 32), rec(2, 5, 64), rec(3, 5, 64)}, 5, "s");
    CHECK(ok.size() == 3 && ok[2].frame == 64, "three records");
    CHECK(throws([] { plc::parseRecords({}, 5, "s"); }), "no records");
    CHECK(throws([] { plc::parseRecords({rec(1, 5, 32), rec(3, 5, 64)}, 5, "s"); }), "a record lost");
    CHECK(throws([] { plc::parseRecords({rec(1, 5, 32), rec(1, 5, 64)}, 5, "s"); }), "a record repeated");
    CHECK(throws([] { plc::parseRecords({rec(2, 5, 32)}, 5, "s"); }), "not from cycle 1");
    CHECK(throws([] { plc::parseRecords({rec(1, 6, 32)}, 5, "s"); }), "another variant");
    CHECK(throws([] { plc::parseRecords({rec(1, 5, 64), rec(2, 5, 32)}, 5, "s"); }), "a frame going back");

}

static void testPlacement() {
    const plc::Record r = plc::parseRecord(REC, "t");
    const auto c = plc::placeCycle(r, plc::KICK_EVENT_S);
    CHECK(near(c.start, 15.8183), "start %.12g, not 990 / 62.5 - 0.0217 = 15.8183", c.start);
    CHECK(near(c.period, 0.512), "period %.12g, not 32 / 62.5 = 0.512", c.period);
    CHECK(c.nb == 32 && c.times.size() == 2, "two predicted times of 32 bins");
    if (c.times.size() == 2) {
        CHECK(near(c.times[0], 15.8183), "bin 0 at %.12g", c.times[0]);
        CHECK(near(c.times[1], 16.3143), "bin 31 at %.12g, not 15.8183 + 31/32 x 0.512 = 16.3143", c.times[1]);
        // the cycle spans its report: the report frame is 1000 / 62.5 - 0.0217 = 15.9783 on the labels' clock
        const double report = 1000.0 / 62.5 - plc::KICK_EVENT_S;
        CHECK(c.times[0] < report && c.times[1] > report, "bins on both sides of the report (%.6g)", report);
    }
    // the lag: label time = harness time - KICK_EVENT_S, every time moved by exactly that
    const auto h = plc::placeCycle(r, 0.0);
    CHECK(near(h.start, 15.84) && near(h.start - c.start, 0.0217), "harness clock start %.12g", h.start);
    if (h.times.size() == 2) CHECK(near(h.times[1] - c.times[1], 0.0217), "the lag on a bin");
    // a fractional back: half a frame
    const auto f = plc::placeCycle(plc::parseRecord("[1,5,100,32768,2097152,0,32,\"00000000\"]", "t"), 0.0);
    CHECK(near(f.start, 99.5 / 62.5) && f.times.empty(), "half a frame back, no bins: abstains");
    const auto all = plc::placeCycles({r, r}, plc::KICK_EVENT_S);
    CHECK(all.size() == 2 && near(all[1].start, 15.8183), "one cycle per record");
}

// The records of cycles on a 62.5 Hz clock from 0, each reported on or after its start.
static std::vector<plc::Record> recordsOf(const std::vector<blinky_scoring::Cycle>& c) {
    std::vector<plc::Record> out;
    for (size_t i = 0; i < c.size(); i++) {
        plc::Record r{};
        r.cycle = static_cast<long long>(i) + 1;
        r.frame = std::llround(std::ceil(c[i].start * 62.5 - 1e-6));
        r.backQ = std::llround((static_cast<double>(r.frame) - c[i].start * 62.5) * 65536.0);
        r.pQ = std::llround(c[i].period * 62.5 * 65536.0);
        out.push_back(r);
    }
    return out;
}

// A pattern goes on until the next cycle starts: 0.5 s periods with hits at 0.1 and 0.3, the next cycle 1.25 s on.
static void testCarryOn() {
    const std::vector<blinky_scoring::Cycle> c = {{10.0, 0.5, {10.1, 10.3}, 32}, {11.25, 0.5, {11.3}, 32}, {11.75, 0.5, {}, 32}, {13.0, 0.5, {13.2}, 32}};
    auto x = c;
    auto recs = recordsOf(c);
    plc::carryOn(x, recs);
    const std::vector<double> want = {10.1, 10.3, 10.6, 10.8, 11.1};
    bool ok = x[0].times.size() == want.size();
    for (size_t i = 0; ok && i < want.size(); i++) ok = near(x[0].times[i], want[i]);
    CHECK(ok, "the repeats before 11.25: %zu times, want 5", x[0].times.size());
    CHECK(x[1].times.size() == 1 && x[2].times.empty() && x[3].times.size() == 1, "a cycle of one period, one without hits, the last");
    auto lost = c;
    for (size_t i = 1; i < recs.size(); i++) recs[i].cycle++;
    plc::carryOn(lost, recs);
    CHECK(lost[0].times == c[0].times, "a record lost after it: one period");
    CHECK(throws([&] { auto y = c; plc::carryOn(y, {recs[0]}); }), "too few records");
}

// A pattern that goes on for four periods scores as the same pattern reported anew each period, its chance level too.
static void testByPeriod() {
    std::vector<blinky_scoring::Cycle> each, held;
    for (int i = 0; i < 60; i++) {
        const double s = 10.0 + 0.5 * i;
        each.push_back({s, 0.5, {s + 0.125, s + 0.25}, 32});
        if (i % 4 == 0 || i == 59) held.push_back(each.back());
    }
    plc::carryOn(held, recordsOf(held));
    std::vector<double> anchors, starts;
    for (int i = 0; i < 60; i++) anchors.push_back(10.125 + 0.5 * i);
    for (double w = 10.0; w + 4.0 <= 40.0; w += 1.0) starts.push_back(w);
    const auto pl = [&](const std::vector<blinky_scoring::Cycle>& c) {
        return blinky_scoring::pattern_lock(c, anchors, {}, starts, 40.0, 1, {}, nullptr, std::nullopt, blinky_scoring::TAU_CAP_S,
                                            nullptr, nullptr, 0.125).micro[0];
    };
    const auto a = pl(each), b = pl(plc::byPeriod(held));
    CHECK(near(a.PL, b.PL) && near(a.F0, b.F0) && a.F0 > 0.1, "PL %.9g and chance %.9g, want %.9g and %.9g", b.PL, b.F0, a.PL, a.F0);
    const auto same = plc::byPeriod(each);
    bool ok = same.size() == each.size();
    for (size_t i = 0; ok && i < each.size(); i++) ok = same[i].start == each[i].start && same[i].times == each[i].times;
    CHECK(ok, "cycles of one period are left alone");
}

static void testRunSeconds() {
    CHECK(near(plc::runSeconds(3457358), 108.032), "6752 whole frames of 256 samples: 108.032 s, not %.9g",
          plc::runSeconds(3457358));
    CHECK(throws([] { plc::runSeconds(3); }) && throws([] { plc::runSeconds(0); }), "an odd or empty PCM");
}

static void testStats() {
    CHECK(near(pls::quantile({4, 1, 3, 2}, 0.5), 2.5) && near(pls::quantile({1, 2, 3, 4}, 0.25), 1.75),
          "numpy's linear quantile");

    // a constant delta: every resample's mean is that delta, so the paired interval is [0.1, 0.1]
    const std::vector<double> a = {0.3, 0.5, 0.1, 0.9, 0.7};
    std::vector<double> b;
    for (double v : a) b.push_back(v - 0.1);
    const auto ci = pls::pairedBootstrapCI(a, b);
    CHECK(near(ci.first, 0.1, 1e-12) && near(ci.second, 0.1, 1e-12), "a constant delta's interval [%.9g, %.9g]",
          ci.first, ci.second);
    // deltas {0, 1}: resample means 0, 1/2, 1 with probabilities 1/4, 1/2, 1/4, so the 2.5% and 97.5% quantiles are 0, 1
    const auto c2 = pls::pairedBootstrapCI({0.0, 1.0}, {0.0, 0.0});
    CHECK(c2.first == 0.0 && c2.second == 1.0, "deltas {0, 1}: [%.9g, %.9g]", c2.first, c2.second);
    const auto c3 = pls::pairedBootstrapCI({0.0, 1.0}, {0.0, 0.0});
    CHECK(c3 == c2, "seeded: the same interval twice");
    CHECK(throws([] { pls::pairedBootstrapCI({1.0}, {1.0, 2.0}); }), "unequal arms");
    CHECK(throws([] { pls::pairedBootstrapCI({NAN}, {1.0}); }), "a NaN");
    CHECK(throws([] { pls::pairedBootstrapCI({}, {}); }), "no tracks");

    // the sign flip, two-sided, by enumeration
    const auto p1 = pls::signFlipP({1, 2, 3});
    CHECK(near(p1.p, 2.0 / 8.0) && p1.method == "exact (2^3)", "d = 1, 2, 3: %.9g (%s), not 2/8", p1.p,
          p1.method.c_str());
    CHECK(near(pls::signFlipP({-1, -2, -3}).p, 2.0 / 8.0), "the same for a loss");
    CHECK(near(pls::signFlipP({0.5, 0.5, 0.5, 0.5}).p, 2.0 / 16.0), "four equal deltas: 2/16");
    CHECK(near(pls::signFlipP({1, -1}).p, 1.0), "a zero mean: every assignment reaches it");
    std::vector<double> d23;
    for (int i = 0; i < 23; i++) d23.push_back(std::sin(i) + 0.15);
    const auto ps = pls::signFlipP(d23);
    const auto pe = pls::signFlipP(d23, 23);
    CHECK(ps.method == "sampled:100000" && pe.method == "exact (2^23)", "methods %s, %s", ps.method.c_str(),
          pe.method.c_str());
    CHECK(std::fabs(ps.p - pe.p) < 0.01 && pe.p > 0.01 && pe.p < 0.99, "sampled %.5f against exact %.5f", ps.p, pe.p);

    // BH by hand: p = .01 .04 .03 .005 sorted .005 .01 .03 .04 -> 4p/i = .02 .02 .04 .04 -> running minimum the same
    const auto q = pls::bh({0.01, 0.04, 0.03, 0.005});
    CHECK(q.size() == 4 && near(q[0], 0.02) && near(q[1], 0.04) && near(q[2], 0.04) && near(q[3], 0.02),
          "q = %.6g %.6g %.6g %.6g, not .02 .04 .04 .02", q[0], q[1], q[2], q[3]);
    // a NaN row isn't counted: m = 2, .01 -> .02, .04 -> .04
    const auto qn = pls::bh({0.04, NAN, 0.01});
    CHECK(near(qn[0], 0.04) && std::isnan(qn[1]) && near(qn[2], 0.02), "NaN left out: %.6g %.6g %.6g", qn[0], qn[1],
          qn[2]);
    // the cap and the running minimum: .8 -> min(1, 1.6) = 1, .9 -> .9; then .8's q is min(.9, 1) = .9
    const auto qc = pls::bh({0.9, 0.8});
    CHECK(near(qc[0], 0.9) && near(qc[1], 0.9), "capped and monotone: %.6g %.6g", qc[0], qc[1]);
    CHECK(throws([] { pls::bh({1.5}); }), "a p over 1");
    // Holm by hand: p = .01 .04 .03 sorted .01 .03 .04 -> 3p, 2p, 1p = .03 .06 .04 -> running maximum .03 .06 .06
    const auto h = pls::holm({0.01, 0.04, 0.03});
    CHECK(h.size() == 3 && near(h[0], 0.03) && near(h[1], 0.06) && near(h[2], 0.06),
          "Holm %.6g %.6g %.6g, not .03 .06 .06", h[0], h[1], h[2]);
    // a NaN row isn't counted (m = 2): .02 -> .04, .6 -> .6
    const auto hn = pls::holm({0.6, NAN, 0.02});
    CHECK(near(hn[0], 0.6) && std::isnan(hn[1]) && near(hn[2], 0.04), "Holm NaN left out: %.6g %.6g %.6g", hn[0],
          hn[1], hn[2]);
    // the cap: .7 -> min(1, 1.4) = 1, then .8 -> max(1, .8) = 1
    const auto hc = pls::holm({0.8, 0.7});
    CHECK(near(hc[0], 1.0) && near(hc[1], 1.0), "Holm capped and monotone: %.6g %.6g", hc[0], hc[1]);
    CHECK(throws([] { pls::holm({-0.1}); }), "Holm: a p below 0");

    const auto wl = pls::winsLosses({0.1, -0.05, 0.0, 0.03});
    const auto wl2 = pls::winsLosses({0.1, -0.05, 0.0, 0.03, -0.01}, 0.02);
    CHECK(wl.first == 2 && wl.second == 1 && wl2.first == 2 && wl2.second == 1, "wins and losses");
}

int main() {
    testMasks();
    testRecord();
    testSequence();
    testPlacement();
    testCarryOn();
    testByPeriod();
    testRunSeconds();
    testStats();
    if (failures) {
        std::printf("%d check(s) FAILED\n", failures);
        return 1;
    }
    std::printf("pl_cycles and study_stats: all checks passed\n");
    return 0;
}
