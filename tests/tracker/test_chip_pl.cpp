// Known-answer tests for the chip bundle scorer (tests/tracker/chip_pl.h), each answer worked out from the case's
// construction (the retired chip_pattern_lock.py's tests, ported to C++ on synthetic inputs: no capture in the repo):
//
//   1. The bundle's unit: a good unit read with its config and settings; another schema, a meta or a name of another
//      config, other settings, a predictor's variant and an asset of another run refused; a failed playback flagged.
//      Rows: "config:NAME", anything else refused.
//   2. The clocks: the lag measured, else searched (said so), else none; t - lag + seek with the drift spread linearly
//      (by hand at 0, half, all and past the run's duration).
//   3. The frame clock from a stream printed 2-10 ms after each frame, with a 40 ppm crystal: each frame's time within
//      [0, 4] ms late, the slope within 15 ppm, the envelope within 4 ms; a 300-frame jump refused (strays), too few
//      lines refused.
//   4. The records: a record sent again read once, a repeat that differs refused; the lost spans and in-span test by
//      hand; each cycle placed as the host places it (start within 4 ms of its host time, period within 20 us, bin j
//      at j / n of it).
//   5. A run on a synthetic review (a 2 s bar, kicks at 0, 0.75, 1.0 s, snares at 0.5, 1.5 s; 16ths of 125 ms): the
//      signal on the anchors scores PL above 0.5 on both readings, half a 16th off them about 0; the span
//      from seek + 10 s to seek + duration - lag; 3 of 44 records lost (past 5%) fails, one lost is scored; a record of
//      another predictor fails the run; 2 records lost after the warm-up skip their
//      span (its anchors don't-care): PL within 0.01 of the full run's.
//   6. The comparison: three tracks of two runs, A - B = 0.1 on each track's mean: mean 0.1, CI [0.1, 0.1], 3 won,
//      exact p 2/8, n 3; a track scored for one row only is listed unpaired; another chip's runs left out.
//   7. Reading a bundle (gzip -dc through a pipe, no shell): a .json.gz written by `gzip -c` read back byte for byte
//      (its name with a space, a quote and a leading '-'), a truncated stream, a file that isn't gzip and a missing
//      file refused with gzip's exit; a program that isn't there refused, a signal reported.
//
//   8. PL_f on the bar null; the box's drum scores and latency check; comparisons by metric, with a drum or a track left out.
//
// Must-fail mutants (CPL_MUTANT, chip_pl.h): tests/tracker/test_chip_pl.sh builds this file once per mutant and
// requires a failure.
//
//   g++ -std=c++17 -O2 -I<corpus>/cpp -Iblinky-things -Itests/tracker tests/tracker/test_chip_pl.cpp -o build/test_chip_pl
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "chip_pl.h"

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

constexpr double FR = cpl::FRAME_S;
constexpr double Q16 = 65536.0;
constexpr int P = PatternLockSignal::PREDICTOR;

// ---- a chip stream, as PatternLockSignal and the console print it ----

// A chip's frame clock against the host's: frame f ends at host time c + f FRAME_S (1 + drift).
struct Chip {
    double c = 0.137, k = FR * (1.0 + 40e-6);
    explicit Chip(double drift = 40e-6, double c0 = 0.137) : c(c0), k(FR * (1.0 + drift)) {}
    double frameAt(double h) const { return (h - c) / k; }
    double host(double f) const { return c + f * k; }
};

// PatternLockSignal::writeRecord's mask: ceil(n / 8) bytes, bin j at byte j / 8, bit j % 8.
static std::string hexmask(const std::vector<long long>& bins, int n) {
    std::vector<unsigned> raw(static_cast<size_t>((n + 7) / 8), 0);
    for (long long j : bins) raw[static_cast<size_t>(j >> 3)] |= 1u << (j & 7);
    std::string s;
    char b[3];
    for (unsigned x : raw) {
        std::snprintf(b, sizeof b, "%02x", x);
        s += b;
    }
    return s;
}

struct CycleSpec {
    double hs, hp;   // host start and period (s)
    std::vector<long long> bins;
    int n;
    int lock;
    int variant;
};

struct Stream {
    std::vector<double> t;
    std::vector<long long> sf;
    std::vector<Value> plr;   // null where the line has none
};

// Lines at their own host times (each frame printed 2-10 ms after it ends, every 6-12 ms), sf on each, and each
// cycle's record on the first line whose frame is at or past its report.
static Stream recStream(const Chip& chip, const std::vector<CycleSpec>& cycles, double dur, std::uint64_t seed = 0) {
    bs::SplitMix64 rng(seed);
    struct Rep {
        long long frame;
        Value v;
    };
    std::vector<Rep> reps;
    for (size_t k = 0; k < cycles.size(); k++) {
        const auto& c = cycles[k];
        const double start = chip.frameAt(c.hs);
        const long long frame = static_cast<long long>(std::ceil(start));
        const double back = static_cast<double>(frame) - start;
        reps.push_back({frame, Value::array({Value::integer(static_cast<long long>(k) + 1), Value::integer(c.variant),
                                             Value::integer(frame), Value::integer(std::llround(back * Q16)),
                                             Value::integer(std::llround(c.hp / chip.k * Q16)), Value::integer(c.lock),
                                             Value::integer(c.n), Value(hexmask(c.bins, c.n))})});
    }
    Stream s;
    double h = chip.c + 0.02;
    long long last = 0;
    size_t nxt = 0;
    while (h < dur) {
        const long long f = std::max(last, static_cast<long long>(std::floor(chip.frameAt(h - rng.uniform(0.002, 0.010)))));
        last = f;
        s.t.push_back(std::round(h * 1e4) / 1e4);
        s.sf.push_back(f);
        if (nxt < reps.size() && f >= reps[nxt].frame) s.plr.push_back(reps[nxt++].v);
        else s.plr.push_back(Value());
        h += rng.uniform(0.006, 0.012);
    }
    return s;
}

static Value capture(const Stream& s, double lagMs, double driftMs = 0.0) {
    Value t = Value::array(), sf = Value::array(), plr = Value::array();
    for (size_t i = 0; i < s.t.size(); i++) {
        t.push_back(Value::number(s.t[i]));
        sf.push_back(Value::integer(s.sf[i]));
        plr.push_back(s.plr[i]);
    }
    Value fields = Value::object();
    fields.set("sf", sf);
    fields.set("plr", plr);
    Value music = Value::object();
    music.set("t", t);
    music.set("fields", fields);
    Value as = Value::object();
    as.set("lag_ms", Value::number(lagMs));
    Value clock = Value::object();
    clock.set("drift_ms", Value::number(driftMs));
    Value cap = Value::object();
    cap.set("audio_start", as);
    cap.set("clock", clock);
    cap.set("music", music);
    return cap;
}

static const char* STEM = "synthetic-bar";

static Value bundle(const Value& cap, int run, double seek, double dur) {
    Value u = Value::object();
    u.set("track", Value(STEM));
    Value st = Value::object();
    st.set("tatumperiod", Value(true));
    u.set("config", Value("full"));
    u.set("settings", st);
    u.set("run", Value::integer(run));
    Value b = Value::object();
    b.set("schema", Value(cpl::SCHEMA));
    b.set("job", Value("j"));
    b.set("sha", Value("s"));
    b.set("version", Value("b0"));
    b.set("unit", u);
    b.set("config", Value("full"));
    b.set("settings", st);
    b.set("seek_s", Value::number(seek));
    b.set("duration_ms", Value::number(dur * 1000));
    b.set("track_s", Value::number(120.0));
    Value entry = Value::object();
    entry.set("capture", cap);
    entry.set("score", Value());
    Value chips = Value::object();
    chips.set("esp32s3", entry);
    b.set("chips", chips);
    return b;
}

static std::string fileFor(int run) { return std::string("001-") + STEM + "-full-r" + std::to_string(run) + ".json.gz"; }

// ---- the synthetic review ----

constexpr double BAR = 2.0;
static bs::Truth synthTruth() {
    std::vector<double> kicks, snares;
    for (double b0 = 0.0; b0 < 120.0; b0 += BAR) {
        for (double x : {0.0, 0.75, 1.0}) kicks.push_back(b0 + x);
        for (double x : {0.5, 1.5}) snares.push_back(b0 + x);
    }
    bs::Truth t;
    t.stem = STEM;
    t.kicks = kicks;
    t.snares = snares;
    t.anchors = bs::pattern_anchors(kicks, snares);
    t.bnd = bs::lock_boundaries(bs::label_breaks(kicks), {});
    t.grid = bs::TrackGrid{120.0, 0.5, 0.0, 1.0, 0.0, 60};
    t.q = t.grid.beat_s / 4;
    return t;
}

constexpr double SEEK = 5.0, DUR = 90.0, LAG_MS = 250.0;   // seek - lag on the 1/64 bar grid (31.25 ms)

// A run whose chip's records predict the anchors, `late` bins later, through cycles of one bar (64 bins of 31.25 ms) from host 0.25 s (track 5 s, a bar line); `drop` records lost from the drop_at-th on; `odd` a record
// of another predictor (-1: none).
static Value runRecord(int run, int drop = 0, int dropAt = 10, int odd = -1, int late = 0) {
    const bs::Truth t = synthTruth();
    const std::vector<double>& at = t.anchors.t;
    const double lag = LAG_MS / 1000.0;
    const int nb = 64;
    std::vector<CycleSpec> cyc;
    for (int k = 0; k < static_cast<int>(DUR / BAR) - 1; k++) {
        const double hs = 0.25 + k * BAR, ts = hs - lag + SEEK;
        std::vector<long long> sb;
        for (double x : at)
            if (x >= ts && x < ts + BAR) {
                sb.push_back((std::llround((x - ts) / BAR * nb) + late) % nb);
            }
        std::sort(sb.begin(), sb.end());
        // recStream rounds a start and a period to Q16 apart, so a period can end a unit before the next start and repeat its
        // first hit: a tenth of a millisecond more leaves no gap (equal periods: testRecords)
        cyc.push_back({hs, BAR + 1e-4, sb, nb, 1, k == odd ? 4 : P});
    }
    Stream s = recStream(Chip(), cyc, DUR, static_cast<std::uint64_t>(run));
    if (drop) {
        std::vector<size_t> idx;
        for (size_t i = 0; i < s.plr.size(); i++)
            if (!s.plr[i].is_null()) idx.push_back(i);
        for (int d = 0; d < drop; d++) s.plr[idx[static_cast<size_t>(dropAt + d)]] = Value();
    }
    return bundle(capture(s, LAG_MS), run, SEEK, DUR);
}

static cpl::ChipScore scoreRun(const Value& b, const std::string& file, const bs::Truth& t) {
    const cpl::Unit u = cpl::parseUnit(b, file);
    return cpl::scoreChip(u, "esp32s3", b.at("chips").at("esp32s3"), t);
}

// ---- 1: the unit ----
static void testUnit() {
    const Stream s = recStream(Chip(), {}, 2.0);
    const Value cap = capture(s, 230.0);
    const Value good = bundle(cap, 2, 5.0, 90.0);
    const cpl::Unit u = cpl::parseUnit(good, fileFor(2));
    CHECK(u.track == STEM && u.row.name() == "config:full" && u.settings == "{\"tatumperiod\": true}" && u.run == 2 &&
              u.seek == 5.0 && u.durationS == 90.0 && u.trackS == 120.0 && !u.failed,
          "a good unit: %s %s %s run %d", u.track.c_str(), u.row.name().c_str(), u.settings.c_str(), u.run);
    auto edit = [&](const std::function<void(Value&)>& f) {
        Value x = good;
        f(x);
        return x;
    };
    auto refused = [&](const std::function<void(Value&)>& f, const std::string& file, const std::string& part) {
        return throwsWith([&] { cpl::parseUnit(edit(f), file); }, part);
    };
    const auto same = [](Value&) {};
    CHECK(refused([](Value& b) { b.set("schema", Value("other")); }, fileFor(2), "schema"), "another schema");
    CHECK(refused([](Value& b) { b.set("config", Value("other")); }, fileFor(2), "isn't the unit's"), "another meta config");
    CHECK(refused([](Value& b) { b.set("settings", Value::object()); }, fileFor(2), "isn't the unit's"), "other settings");
    CHECK(refused(same, std::string("001-") + STEM + "-today-r2.json.gz", "the unit's"), "an asset of another config");
    CHECK(refused(same, fileFor(1), "the unit's"), "an asset named for another run");
    CHECK(refused([](Value& b) { Value w = b.at("unit"); w.set("variant", Value::integer(5)); b.set("unit", w); }, fileFor(2),
                  "not a config"), "a predictor's variant");
    CHECK(refused([](Value& b) { b.set("seek_s", Value("5")); }, fileFor(2), "seek_s"), "a seek as text");
    const cpl::Unit f = cpl::parseUnit(edit([](Value& b) { b.set("failed", Value("playback failed")); }), fileFor(2));
    CHECK(f.failed && f.failedWhy == "playback failed", "a failed playback flagged");
    CHECK(cpl::parseRow("config:full-noD1").name() == "config:full-noD1" && !(cpl::parseRow("config:a") == cpl::parseRow("config:b")) &&
              throwsWith([] { cpl::parseRow("config:"); }, "no config name") && throwsWith([] { cpl::parseRow("K_gate"); }, "isn't config:NAME"),
          "rows read");
}

// ---- 2: the clocks ----
static void testClocks() {
    Value cap = capture(recStream(Chip(), {}, 2.0), 230.0, 4.0);
    auto lag = cpl::runLag(cap, nullptr, "x");
    CHECK(lag && lag->s == 0.23 && lag->source == "measured", "the measured lag");
    Value noStart = Value::object();
    noStart.set("music", cap.at("music"));
    Value drums = Value::object();
    drums.set("lagMs", Value::number(212.0));
    Value score = Value::object();
    score.set("drums", drums);
    auto searched = cpl::runLag(noStart, &score, "x");
    CHECK(searched && searched->s == 0.212 && searched->source.find("searched") == 0, "the searched lag");
    CHECK(!cpl::runLag(noStart, nullptr, "x"), "no lag");
    CHECK(cpl::driftS(cap, "x") == 0.004, "the drift");
    // t - lag + seek, the drift spread linearly over the run (clipped to [0, 1] of it)
    const std::vector<double> got = cpl::toTrack({0.0, 50.0, 100.0, 150.0}, 0.01, 5.0, 0.2, 100.0);
    const double want[4] = {0.0 - 0.2 + 5.0, 50.005 - 0.2 + 5.0, 100.01 - 0.2 + 5.0, 150.01 - 0.2 + 5.0};
    bool ok = true;
    for (int i = 0; i < 4; i++) ok = ok && std::fabs(got[static_cast<size_t>(i)] - want[i]) < 1e-12;
    CHECK(ok, "the track clock: %.6f %.6f %.6f %.6f", got[0], got[1], got[2], got[3]);
}

// ---- 3: the frame clock ----
static void testFrameClock() {
    const Chip chip;
    const Stream s = recStream(chip, {}, 120.0);
    std::vector<Value> sf;
    for (long long f : s.sf) sf.push_back(Value::integer(f));
    const cpl::FrameClock c = cpl::frameClock(s.t, &sf, "x");
    bool ok = true;
    double worst = 0;
    for (double f : {1000.0, 4000.0, 7000.0}) {
        const double late = c.at(f) - chip.host(f);
        worst = std::max(worst, std::fabs(late - 0.002));
        ok = ok && late >= 0.0 && late <= 0.004;
    }
    CHECK(ok && std::fabs(c.c1 - 40e-6) < 15e-6 && c.res < 0.004, "the frame clock: slope %.1f ppm, res %.2f ms, late %g",
          1e6 * c.c1, 1000 * c.res, worst);
    std::vector<Value> jump = sf;
    for (size_t i = jump.size() / 2 + 1; i < jump.size(); i++)
        jump[i] = Value::integer(static_cast<long long>(jump[i].as_number()) + 300);
    CHECK(throwsWith([&] { cpl::frameClock(s.t, &jump, "x"); }, "strays"), "a 300-frame jump refused");
    const std::vector<double> few(s.t.begin(), s.t.begin() + 10);
    const std::vector<Value> fewSf(sf.begin(), sf.begin() + 10);
    CHECK(throwsWith([&] { cpl::frameClock(few, &fewSf, "x"); }, "too few"), "too few lines refused");
}

// ---- 4: the records ----
static std::vector<CycleSpec> steady(int n, double start = 2.0, double period = 0.5) {
    std::vector<CycleSpec> out;
    for (int k = 0; k < n; k++) out.push_back({start + k * period, period, {0, 16, 40}, 64, k >= 3, P});
    return out;
}

static void testRecords() {
    // sent again on the next line: read once
    Stream s = recStream(Chip(), steady(5), 6.0);
    size_t i = 0;
    while (s.plr[i].is_null()) i++;
    s.plr[i + 1] = s.plr[i];
    const auto recs = cpl::records(&s.plr, "x");
    CHECK(recs.size() == 5 && recs[0].r.cycle == 1 && recs[4].r.cycle == 5, "a record sent again: %zu records",
          recs.size());
    // a repeat with other fields: refused
    Value other = s.plr[i];
    std::vector<Value> a = other.as_array();
    a[5] = Value::integer(1 - static_cast<int>(a[5].as_number()));
    s.plr[i + 1] = Value::array(a);
    CHECK(throwsWith([&] { cpl::records(&s.plr, "x"); }, "sent again with other fields"), "a differing repeat");

    // the lost spans, by hand: cycles 1, 2, then 5, 6 (each 10 frames), clock 1 s + 0.016 s a frame
    auto rec = [](long long cycle, long long frame) {
        cpl::ChipRecord c{};
        c.r.cycle = cycle;
        c.r.frame = frame;
        c.r.pQ = 10 * 65536;
        c.r.len = 1;
        return c;
    };
    const std::vector<cpl::ChipRecord> rs = {rec(1, 0), rec(2, 10), rec(5, 40), rec(6, 50)};
    cpl::FrameClock fc;
    fc.c0 = 1.0;
    const auto spans = cpl::lostSpans(rs, fc);
    CHECK(spans.size() == 1 && std::fabs(spans[0].first - (1.0 + 20 * FR)) < 1e-12 &&
              std::fabs(spans[0].second - (1.0 + 40 * FR)) < 1e-12,
          "the lost span: %zu", spans.size());
    CHECK(!cpl::inSpans(1.0 + 19 * FR, spans) && cpl::inSpans(1.0 + 20 * FR, spans) &&
              cpl::inSpans(1.0 + 39.9 * FR, spans) && !cpl::inSpans(1.0 + 40 * FR, spans),
          "in the span: [lo, hi)");
    CHECK(cpl::lostSpans({rs[0], rs[1]}, fc).empty(), "no gap, no span");

    // each cycle placed as the host places it: 30 cycles of 0.5 s from 2 s, 64 bins
    const Chip chip(0.0);
    const auto cyc = steady(30);
    const Stream st = recStream(chip, cyc, 20.0);
    const auto rr = cpl::records(&st.plr, "x");
    std::vector<Value> sf;
    for (long long f : st.sf) sf.push_back(Value::integer(f));
    const auto clk = cpl::frameClock(st.t, &sf, "x");
    const auto out = cpl::recordCycles(rr, clk);
    bool ok = rr.size() == 30 && out.size() == 30;
    for (size_t k = 0; ok && k < cyc.size(); k++) {
        const auto& g = out[k];
        ok = std::fabs(g.start - cyc[k].hs) <= 0.004 && std::fabs(g.period - cyc[k].hp) < 2e-5 && g.nb == 64 &&
             g.times.size() == 3;
        for (size_t j = 0; ok && j < 3; j++)
            ok = std::fabs(g.times[j] - g.start - static_cast<double>(cyc[k].bins[j]) / 64.0 * g.period) < 1e-9;
    }
    CHECK(ok, "the cycles as the host places them (first start %.4f against %.4f)", out[0].start, cyc[0].hs);

    // cycles that last two of their periods: read twice over, the last once
    std::vector<CycleSpec> slow = steady(12);
    for (size_t k = 0; k < slow.size(); k++) slow[k].hs = 2.0 + 1.0 * static_cast<double>(k);
    const Stream ss = recStream(chip, slow, 20.0);
    const auto sr = cpl::records(&ss.plr, "x");
    std::vector<Value> f2;
    for (long long f : ss.sf) f2.push_back(Value::integer(f));
    const auto c2 = cpl::frameClock(ss.t, &f2, "x");
    auto got = cpl::recordCycles(sr, c2);
    cpl::carryOn(got, sr);
    CHECK(got.size() == 12 && got[3].times.size() == 6 && got.back().times.size() == 3, "%zu predictions, want 6", got[3].times.size());

    // cycles that last exactly their period on the chip's clock, a hit on each start: in seconds (the clock off and
    // drifting) some of the repeats round to just before the next start, and none is a prediction
    std::vector<cpl::ChipRecord> exact;
    for (long long k = 0; k < 400; k++)
        exact.push_back({plc::parseRecord("[" + std::to_string(k + 1) + "," + std::to_string(P) + "," + std::to_string(160 + 32 * k) + ",0,2097152,1,32,\"01000000\"]", "x"), static_cast<size_t>(k)});
    cpl::FrameClock drift;
    drift.c0 = 0.137, drift.c1 = 40e-6;
    auto even = cpl::recordCycles(exact, drift);
    int early = 0, extra = 0;
    for (size_t k = 0; k + 1 < even.size(); k++) early += even[k].times[0] + even[k].period < even[k + 1].start;
    cpl::carryOn(even, exact);
    for (const auto& c : even) extra += static_cast<int>(c.times.size()) - 1;
    CHECK(early > 0 && extra == 0, "equal periods: %d repeats round early, %d counted", early, extra);
}

// ---- 5: a run on the synthetic review ----
static void testRun() {
    const bs::Truth t = synthTruth();
    const cpl::ChipScore full = scoreRun(runRecord(1), fileFor(1), t);
    CHECK(!full.error && full.sig.PL[0] > 0.5 && full.sig.PL[1] > 0.5 && full.lag.source == "measured",
          "on the anchors: PL %.3f %.3f (%s)", full.sig.PL[0], full.sig.PL[1], full.error ? full.error->c_str() : "");
    const cpl::ChipScore off = scoreRun(runRecord(1, 0, 10, -1, 2), fileFor(1), t);   // half a 16th (62.5 ms) late
    CHECK(!off.error && std::fabs(off.sig.PL[0]) < 0.1, "half a 16th off the anchors: PL %.3f", off.sig.PL[0]);
    CHECK(full.tFrom == SEEK + 10.0 && full.end == SEEK + DUR - LAG_MS / 1000.0 && full.records == 44 && full.lost == 0,
          "the span %.3f-%.3f, %lld records", full.tFrom, full.end, full.records);
    // 3 of 44 lost: past 5%
    const cpl::ChipScore lost = scoreRun(runRecord(1, 3, 20), fileFor(1), t);
    CHECK(lost.error && lost.error->find("lost") != std::string::npos, "3 of 44 records lost: %s",
          lost.error ? lost.error->c_str() : "scored");
    const cpl::ChipScore one = scoreRun(runRecord(1, 1, 20), fileFor(1), t);
    CHECK(!one.error && one.lost == 1, "one record lost: %s, lost %lld", one.error ? one.error->c_str() : "scored",
          one.lost);
    // one record of another predictor (4, before the fill-ins): the run fails
    const cpl::ChipScore wrong = scoreRun(runRecord(1, 0, 10, 0), fileFor(1), t);
    CHECK(wrong.error && wrong.error->find("cycle 1 from predictor 4, not 5") != std::string::npos, "another predictor: %s",
          wrong.error ? wrong.error->c_str() : "scored");
    // 2 lost after the warm-up (cycles 21-22, about 37-41 s): their span skipped, the anchors there don't-care
    const cpl::ChipScore gap = scoreRun(runRecord(1, 2, 20), fileFor(1), t);
    CHECK(!gap.error && gap.lost == 2 && std::fabs(gap.lostS - 4.0) < 0.05 && gap.anchorsSkipped >= 8 &&
              std::fabs(gap.sig.PL[0] - full.sig.PL[0]) < 0.01 && std::fabs(gap.sig.PL[1] - full.sig.PL[1]) < 0.01,
          "a lost span: %s, lost %lld (%.2f s), %lld anchors skipped, PL %.4f against %.4f", gap.error ? gap.error->c_str() : "",
          gap.lost, gap.lostS, gap.anchorsSkipped, gap.sig.PL[0], full.sig.PL[0]);
}

// ---- 6: the comparison ----
static void testCompare() {
    const cpl::Row A{"full"}, B{"today"};
    std::vector<cpl::Scored> runs;
    const double a[3][2] = {{0.5, 0.7}, {0.2, 0.4}, {0.9, 0.9}}, b[3][2] = {{0.4, 0.6}, {0.1, 0.3}, {0.8, 0.8}};
    const char* tr[3] = {"t1", "t2", "t3"};
    for (int i = 0; i < 3; i++)
        for (int r = 0; r < 2; r++) {
            runs.push_back({"nrf52840", tr[i], A, r + 1, a[i][r], a[i][r]});
            runs.push_back({"nrf52840", tr[i], B, r + 1, b[i][r], b[i][r]});
            runs.push_back({"esp32s3", tr[i], A, r + 1, 0.0, 0.0});   // another chip: left out
        }
    runs.push_back({"nrf52840", "t4", A, 1, 0.3, 0.3});   // A only: unpaired
    const cpl::Comparison c = cpl::compare(runs, "nrf52840", A, B);
    CHECK(c.f.n == 3 && std::fabs(c.f.mean - 0.1) < 1e-12 && std::fabs(c.f.lo - 0.1) < 1e-12 &&
              std::fabs(c.f.hi - 0.1) < 1e-12 && c.f.won == 3 && c.f.lost == 0 && std::fabs(c.f.p - 0.25) < 1e-12 &&
              c.runsA[0] == 2 && c.runsB[2] == 2,
          "A - B: n %d, mean %g [%g, %g], won %d, p %g", c.f.n, c.f.mean, c.f.lo, c.f.hi, c.f.won, c.f.p);
    CHECK(c.onlyA.size() == 1 && c.onlyA[0] == "t4" && c.onlyB.empty(), "the unpaired track");
    runs.push_back({"nrf52840", "t1", B, 3, NAN, NAN});
    CHECK(throwsWith([&] { cpl::compare(runs, "nrf52840", A, B); }, "isn't finite"), "a PL that isn't finite");
}

static void writeFile(const std::string& path, const std::string& bytes) {
    std::ofstream f(path, std::ios::binary);
    f << bytes;
    if (!f) throw std::runtime_error("can't write " + path);
}

static void testGunzip() {
    const char* tmp = std::getenv("TMPDIR");
    std::string dir = std::string(tmp && *tmp ? tmp : "/tmp") + "/test_chip_pl.XXXXXX";
    if (!mkdtemp(&dir[0])) {
        CHECK(false, "a scratch directory");
        return;
    }
    std::string text = "{\"schema\": \"chip-pattern-lock/1\", \"x\": [";
    for (int i = 0; i < 40000; i++) text += std::to_string(i * 7919 % 1000) + (i + 1 < 40000 ? "," : "]}");
    text += std::string("\0\xff\n", 3);   // any byte, past the pipe's buffer (~200 KB)
    const std::string plain = dir + "/-a b'c.json";
    writeFile(plain, text);
    const cpl::Captured z = cpl::capture({"gzip", "-c", "--", plain});
    CHECK(z.exitCode == 0 && z.signal == 0 && z.out.size() > 20 && z.err.empty(), "gzip -c wrote the stream");
    const std::string gz = plain + ".gz";
    writeFile(gz, z.out);
    std::string back;
    try {
        back = cpl::gunzip(gz);
    } catch (const std::exception& e) {
        std::printf("  %s\n", e.what());
    }
    CHECK(back == text, "a .json.gz read back byte for byte (%zu of %zu bytes)", back.size(), text.size());

    const std::string cut = dir + "/cut.json.gz", junk = dir + "/junk.json.gz";
    writeFile(cut, z.out.substr(0, z.out.size() / 2));
    writeFile(junk, text);
    CHECK(throwsWith([&] { cpl::gunzip(cut); }, "gzip -dc exited"), "a truncated stream refused");
    CHECK(throwsWith([&] { cpl::gunzip(junk); }, "gzip -dc exited"), "a file that isn't gzip refused");
    CHECK(throwsWith([&] { cpl::gunzip(dir + "/none.json.gz"); }, "gzip -dc exited"), "a missing file refused");
    CHECK(throwsWith([] { cpl::capture({"no-such-program-chip-pl"}); }, "can't start no-such-program-chip-pl"),
          "a program that isn't there refused");
    const cpl::Captured k = cpl::capture({"sh", "-c", "kill -KILL $$"});
    CHECK(k.signal == 9 && k.exitCode == -1, "a signal reported (signal %d, exit %d)", k.signal, k.exitCode);

    for (const std::string& f : {plain, gz, cut, junk}) std::remove(f.c_str());
    rmdir(dir.c_str());
}

// ---- 8: config rows ----
static void testConfigs() {
    const Value b = runRecord(2);
    Value dr = Value::object();
    for (const auto& [k, v] : std::vector<std::pair<const char*, double>>{
             {"drumF", 0.8}, {"onDrum", 0.7}, {"kickR50", 0.9}, {"lagMs", 250.0}, {"lagCheckMs", 281.0}, {"lagCheckWidthMs", 5.0}})
        dr.set(k, Value::number(v));
    dr.set("snareR50", Value());
    dr.set("lagCheckAmbiguous", Value(false));
    auto withDrums = [&](const Value& d) {
        Value x = b, chips = b.at("chips"), e = chips.at("esp32s3"), s = Value::object();
        s.set("drums", d);
        e.set("score", s);
        chips.set("esp32s3", e);
        x.set("chips", chips);
        return x;
    };
    const std::string file = fileFor(2);
    const bs::Truth t = synthTruth();
    const cpl::ChipScore c = scoreRun(withDrums(dr), file, t);
    CHECK(!c.error, "the config's run: %s", c.error ? c.error->c_str() : "");
    // the anchors forecast exactly: F 1 on both nulls. The bar null (the same bar's pattern a beat or more away) isn't
    // the 16ths'; both leave a perfect lock well above 0.5
    CHECK(c.bar > 0.5 && std::fabs(c.bar - c.sig.PL[0]) > 1e-6, "PL_f on the bar null %.4f, on the 16ths' %.4f", c.bar, c.sig.PL[0]);
    CHECK(c.drums.f == 0.8 && std::isnan(c.drums.snareR50) && std::fabs(c.drums.checkMs - 31.0) < 1e-9, "the drums: %g, latency %g",
          c.drums.f, c.drums.checkMs);
    dr.set("lagCheckAmbiguous", Value(true));
    CHECK(std::isnan(scoreRun(withDrums(dr), file, t).drums.checkMs), "an ambiguous check counted");
    // compared by metric, a missing recall left out, a track left out
    std::vector<cpl::Scored> runs;
    const cpl::Row A = cpl::parseRow("config:full"), B = cpl::parseRow("config:today");
    for (int k = 0; k < 3; k++)
        for (const auto& row : {A, B}) {
            cpl::Scored s;
            s.chip = "c";
            s.track = std::string(1, static_cast<char>('x' + k));
            s.row = row;
            s.run = 1;
            s.plf = s.bar = s.drums.onDrum = 0.0;
            s.drums.f = 0.5 + (row == A ? 0.1 * (k + 1) : 0.0);
            if (k) s.drums.kickR50 = 0.5;
            runs.push_back(s);
        }
    const auto& M = cpl::metrics();
    CHECK(std::fabs(cpl::compare(runs, "c", A, B, M[2]).f.mean - 0.2) < 1e-12, "drum F compared");
    CHECK(std::fabs(cpl::compare(runs, "c", A, B, M[2], "z").f.mean - 0.15) < 1e-12, "a track left out");
    CHECK(cpl::compare(runs, "c", A, B, M[4]).tracks.size() == 2, "a track without the drum left out");
}

int main() {
    testUnit();
    testClocks();
    testFrameClock();
    testRecords();
    testRun();
    testCompare();
    testGunzip();
    testConfigs();
    if (failures) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("chip_pl: all passed (CPL_MUTANT %d)\n", CPL_MUTANT);
    return 0;
}
