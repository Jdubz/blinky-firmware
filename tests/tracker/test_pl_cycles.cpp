// Known-answer tests for the pattern lock study's cycle placement (tests/tracker/pl_cycles.h) and its statistics
// (tests/tracker/study_stats.h), each answer worked out by hand from the case's construction:
//
//   1. A record's fields and masks: byte i's bit k is bin 8 i + k; malformed records, masks, sequences and memory
//      dumps are refused.
//   2. Placement: a record with report frame 1000, back 10 frames (655360 Q16), period 32 frames (2097152 Q16), 32 bins
//      and bins 0 and 31 set starts at 990 / 62.5 - 0.0217 = 15.8183 s and predicts 15.8183 and
//      15.8183 + 31/32 x 0.512 = 16.3143 s: a cycle spanning its report (16.0 s on the harness clock, 15.9783 on the
//      labels'); the lag moves every time by exactly -0.0217 s; a half-frame back; an empty mask abstains.
//   2b. The chip's fold placed on the record's cycle (its own bins over its own length); a record without one abstains.
//   2c. Family flips and period jumps per minute (plan 5.3c) on a hand-made period sequence, both 4% edges inclusive.
//   3. The 15 s after a break, the run's length, the memory majority; the gate dump (plan 5.3b) and which choice a
//      row's share of K_soft reads.
//   4. Statistics: numpy's linear quantile; the paired bootstrap of a constant delta is that delta exactly, of {0, 1}
//      the interval [0, 1]; the sign-flip p by enumeration (d = 1, 2, 3: 2 of 8; four equal deltas: 2 of 16; 1, -1:
//      all 4), the sampled path against the exact one; BH and Holm by hand (sorted, capped, NaN rows left out).
//
// Must-fail mutants (PLS_MUTANT 1-13, pl_cycles.h and study_stats.h): tests/tracker/test_pl_cycles.sh builds this file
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

static const char* REC = "[7,6,1000,655360,2097152,1,32,\"01000080\",4,\"05\",0]";

static void testRecord() {
    const plc::Record r = plc::parseRecord(REC, "t");
    CHECK(r.cycle == 7 && r.variant == 6 && r.frame == 1000 && r.backQ == 655360 && r.pQ == 2097152, "fields");
    CHECK(r.lock && !r.foldLock && r.len == 32 && r.foldLen == 4, "locks and lengths");
    CHECK(r.bins == std::vector<long long>({0, 31}), "signal bins 0 and 31");
    CHECK(r.foldBins == std::vector<long long>({0, 2}), "fold bins 0 and 2");
    CHECK(near(r.startFrames(), 990.0) && near(r.periodFrames(), 32.0), "start %.9g period %.9g", r.startFrames(),
          r.periodFrames());

    const char* bad[] = {
        "[7,6,1000,655360,2097152,1,32,\"01000080\",4,\"05\"]",        // 10 fields
        "[7,6,1000,655360,0,1,32,\"01000080\",4,\"05\",0]",            // period 0
        "[7,6,1000,655360,2097152,2,32,\"01000080\",4,\"05\",0]",      // lock 2
        "[7,6,1000,655360,2097152,1,0,\"\",4,\"05\",0]",               // no bins
        "[7,6,1000,655360,2097152,1,32,1,4,\"05\",0]",                 // a mask not a string
        "[7,6,1000.5,655360,2097152,1,32,\"01000080\",4,\"05\",0]",    // a fractional frame
        "[0,6,1000,655360,2097152,1,32,\"01000080\",4,\"05\",0]",      // cycle 0
        "[7,6,1000,655360,2097152,1,32,\"0100008\",4,\"05\",0]",       // odd mask
        "[7,6,1000,655360,2097152,1,32,\"01000080\",4,\"ff\",0]",      // a fold bin past its length
        "[7,6,1000,655360,2097152,1,265,\"01000080\",4,\"05\",0]",     // past MAX_BINS
        "7,6,1000",                                                    // not an array
    };
    for (const char* b : bad) CHECK(throws([b] { plc::parseRecord(b, "bad"); }), "accepted %s", b);
}

static std::string rec(int cycle, int variant, int frame) {
    return "[" + std::to_string(cycle) + "," + std::to_string(variant) + "," + std::to_string(frame) +
           ",0,2097152,0,32,\"00000000\",0,\"\",0]";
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

    // the memory dump pairs with the records line for line; each memory's own reading follows its present bit
    const auto mem = plc::parseMemDump(
        {"32,3,128,128,0,-1,32,16|3,9|4|", "64,3,128,127,0,-1,31.5,16||0|", "64,7,10,20,225,4,32,16|1|2|3,31"}, ok, "m");
    CHECK(mem.size() == 3 && mem[1].memories == 3 && mem[1].w[0] == 128 && mem[2].templ == 4, "memory lines");
    CHECK(mem[0].peaks[0] == std::vector<long long>({3, 9}) && mem[0].peaks[1] == std::vector<long long>({4}) &&
              mem[0].peaks[2].empty() && mem[2].peaks[2] == std::vector<long long>({3, 31}),
          "each memory's reading");
    CHECK(mem[1].s3PeriodF == 31.5 && mem[1].s3Nb == 16, "S3's view: %g frames, %d bins", mem[1].s3PeriodF,
          mem[1].s3Nb);
    CHECK(plc::carried(mem[1], 0) && !plc::carried(mem[1], 1) && plc::carried(mem[2], 2) && !plc::carried(mem[2], 1),
          "more than half the weight: 128 of 255 against 127 yes, 127 no; 225 of 255 yes");
    CHECK(!plc::carried(mem[0], 0) && !plc::carried(mem[0], 1), "two equal halves (each rounded to 128): neither");
    // alone, a memory's reading is the record's bins (here none); with no view S3's fields are 0,0
    const auto alone = plc::parseMemDump({"32,1,255,0,0,-1,0,0|||", "64,0,0,0,0,-1,0,0|||", "64,2,0,255,0,-1,33,20|||"},
                                         ok, "m");
    CHECK(alone.size() == 3 && alone[0].s3Nb == 0, "alone and absent");
    const std::string E = "64,0,0,0,0,-1,0,0|||";
    const char* bad[] = {
        "32,0,0,0,0,-1",                      // the old six fields
        "32,0,0,0,0,-1,0,0||",                // a group missing
        "32,1,0,9,0,-1,0,0|||",               // a weight for an absent memory
        "32,1,255,0,0,3,0,0|||",              // a template without T
        "32,1,255,0,0,-1,0,0|||5",            // a reading for an absent memory
        "32,1,255,0,0,-1,0,0|5||",            // alone, a reading unlike the record's (no bins)
        "32,3,128,127,0,-1,32,16|40|1|",      // a bin past the cycle's 32
        "32,3,128,127,0,-1,32,16|9,3|1|",     // not ascending
        "32,3,128,127,0,-1,32,16|a|1|",       // not a bin
        "32,2,0,255,0,-1,0,0||1|",            // S3 present without a view
        "32,0,0,0,0,-1,32,0|||",              // a view of no bins
        "32,0,0,0,0,-1,0,0|||,",              // a stray comma
    };
    for (const char* b : bad)
        CHECK(throws([&] { plc::parseMemDump({b, E, E}, ok, "m"); }), "accepted %s", b);
    CHECK(throws([&] { plc::parseMemDump({E, E}, ok, "m"); }), "fewer lines than records");
    CHECK(throws([&] { plc::parseMemDump({"33,0,0,0,0,-1,0,0|||", E, E}, ok, "m"); }), "a frame that isn't the record's");

    // the gate dump pairs with the records line for line; K_gate's and K_q's choices each from its own column
    const auto g = plc::parseGateDump({"32,0,0,0,0,0,0,0,0,0", "64,12.5,1,1,0.75,0,1,0.9,1,0.75",
                                       "64,3,0,1,0.25,1,1,0.25,0,0"},
                                      ok, "g");
    CHECK(g.size() == 3 && g[1].rate == 12.5 && g[1].hasQ && g[1].q == 0.75 && g[2].hasRep && g[2].rep == 0.25 &&
              !g[2].hasPeak,
          "gate lines");
    CHECK(plc::readSoft(g[1], plc::Soft::GATE) && !plc::readSoft(g[1], plc::Soft::Q) &&
              !plc::readSoft(g[2], plc::Soft::GATE) && plc::readSoft(g[2], plc::Soft::Q),
          "K_gate's choice from gate_soft, K_q's from q_soft");
    CHECK(throws([&] { plc::readSoft(g[0], plc::Soft::NONE); }), "a share for a row without a gate");
    const std::string G = "64,0,0,0,0,0,0,0,0,0";
    const char* badG[] = {
        "32,0,0,0,0,0,0,0,0",        // nine fields
        "32,0,2,0,0,0,0,0,0,0",      // a flag of 2
        "32,-1,0,0,0,0,0,0,0,0",     // a negative rate
        "32,0,0,1,1.5,0,0,0,0,0",    // Q past 1
        "32,0,0,0,0,0,1,-0.1,0,0",   // a map below 0
        "32,0,0,0,0,0,0,0,0,0,",     // a stray comma
        "32,0,0,0,0,0,0,0,0,nan",    // not a number
    };
    for (const char* b : badG) CHECK(throws([&] { plc::parseGateDump({b, G, G}, ok, "g"); }), "accepted %s", b);
    CHECK(throws([&] { plc::parseGateDump({G, G}, ok, "g"); }), "fewer gate lines than records");
    CHECK(throws([&] { plc::parseGateDump({"33,0,0,0,0,0,0,0,0,0", G, G}, ok, "g"); }), "a gate frame not the record's");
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
    const auto f = plc::placeCycle(plc::parseRecord("[1,5,100,32768,2097152,0,32,\"00000000\",0,\"\",0]", "t"), 0.0);
    CHECK(near(f.start, 99.5 / 62.5) && f.times.empty(), "half a frame back, no bins: abstains");
    const auto all = plc::placeCycles({r, r}, plc::KICK_EVENT_S);
    CHECK(all.size() == 2 && near(all[1].start, 15.8183), "one cycle per record");
}

// The chip's fold on the record's cycle (plan 4.27's reference): REC's fold has 4 bins, bins 0 and 2 set, so it predicts
// the start and the start + 2/4 x 0.512 = 16.0743 s; a record with no fold abstains.
static void testFoldPlacement() {
    const plc::Record r = plc::parseRecord(REC, "t");
    const auto c = plc::placeFoldCycle(r, plc::KICK_EVENT_S);
    CHECK(near(c.start, 15.8183) && near(c.period, 0.512) && c.nb == 4, "the fold on the signal's cycle, 4 bins (%lld)",
          c.nb);
    CHECK(c.times.size() == 2 && near(c.times[0], 15.8183) && near(c.times[1], 16.0743),
          "the fold's bins 0 and 2 of 4: 15.8183 and 16.0743 (%zu times)", c.times.size());
    const auto none = plc::placeFoldCycle(plc::parseRecord("[1,5,100,0,2097152,0,32,\"01000000\",0,\"\",0]", "t"), 0.0);
    CHECK(none.times.empty() && none.nb == 0, "no fold: abstains (the signal's bin 0 not read)");
    CHECK(plc::placeFoldCycles({r, r}, plc::KICK_EVENT_S).size() == 2, "one fold cycle per record");
}

// Family flips and period jumps (plan 5.3c): periods 25, 25, 26, 50, 26, 26, 27.5, 39, 104, 26 frames, a record every
// 100 frames from frame 1000 (back 0, lag 0: record i starts at 16 + 1.6 i s). The pairs: 25 -> 26 exactly 4% (one family,
// no jump: both tests inclusive), 26 -> 50 and 50 -> 26 (x2 within 4% of 52: no flip, a jump), 26 -> 27.5 (5.8%: a flip
// and a jump, under 10%), 27.5 -> 39 and 39 -> 104 (flips and jumps), 104 -> 26 (x4: a jump). 3 flips, 6 jumps over
// [17.6, 32) s, 0.24 minutes; from 20.9 s the pair ending at 20.8 s (26 -> 50) is out.
static void testStability() {
    const double P[10] = {25, 25, 26, 50, 26, 26, 27.5, 39, 104, 26};
    std::vector<plc::Record> recs;
    for (int i = 0; i < 10; i++) {
        plc::Record r;
        r.cycle = i + 1;
        r.frame = 1000 + 100 * i;
        r.backQ = 0;
        r.pQ = static_cast<long long>(P[i] * plc::Q16);
        r.len = 1;
        recs.push_back(r);
    }
    const auto s = plc::stability(recs, 0.0, 17.6, 32.0);
    CHECK(s.pairs == 9 && s.flips == 3 && s.jumps == 6, "9 pairs, 3 flips, 6 jumps: %lld, %lld, %lld", s.pairs, s.flips,
          s.jumps);
    CHECK(near(s.minutes, 0.24) && near(s.flipsPerMin(), 12.5) && near(s.jumpsPerMin(), 25.0),
          "per minute of 0.24: 12.5 and 25 (%.12g, %.12g)", s.flipsPerMin(), s.jumpsPerMin());
    const auto w = plc::stability(recs, 0.0, 20.9, 32.0);
    CHECK(w.pairs == 6 && w.flips == 3 && w.jumps == 5, "from 20.9 s: 6 pairs, 3 flips, 5 jumps: %lld, %lld, %lld",
          w.pairs, w.flips, w.jumps);
    CHECK(plc::sameFamily(25, 104) && !plc::sameFamily(25, 104.01) && plc::sameFamily(52, 25) && !plc::sameFamily(75, 25),
          "x4 at exactly 4%% in, past it out; x2 in, x3 out");
    CHECK(throws([&] { plc::stability(recs, 0.0, 20.0, 20.0); }), "an empty span");
}

static void testWindows() {
    std::vector<double> starts;
    for (double s = 10.0; s <= 30.0; s += 1.0) starts.push_back(s);
    const auto m = plc::afterMask(starts, 12.0);
    int n = 0, first = -1, last = -1;
    for (size_t i = 0; i < m.size(); i++)
        if (m[i]) {
            n++;
            if (first < 0) first = static_cast<int>(i);
            last = static_cast<int>(i);
        }
    // windows [s, s + 4] inside [12, 27]: s = 12 .. 23
    CHECK(n == 12 && starts[first] == 12.0 && starts[last] == 23.0, "%d windows from %g to %g", n,
          first < 0 ? -1.0 : starts[first], last < 0 ? -1.0 : starts[last]);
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
    testFoldPlacement();
    testStability();
    testWindows();
    testStats();
    if (failures) {
        std::printf("%d check(s) FAILED\n", failures);
        return 1;
    }
    std::printf("pl_cycles and study_stats: all checks passed\n");
    return 0;
}
