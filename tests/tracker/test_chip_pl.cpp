// Known-answer tests for the chip bundle scorer (tests/tracker/chip_pl.h), each answer worked out from the case's
// construction (the retired chip_pattern_lock.py's tests, ported to C++ on synthetic inputs: no capture in the repo):
//
//   1. The bundle's unit: a good unit read; another schema, a variant_name that isn't the variant's, K_mem without its
//      bias, a bias on another variant, the meta's bias against the unit's and an asset name of another unit refused;
//      a failed playback flagged. Rows: "K_gate", "K_mem:b7"; K_mem without a bias, a bias on K_gate, b17 refused.
//   2. The clocks: the lag measured, else searched (said so), else none; t - lag + seek with the drift spread linearly
//      (by hand at 0, half, all and past the run's duration).
//   3. The frame clock from a stream printed 2-10 ms after each frame, with a 40 ppm crystal: each frame's time within
//      [0, 4] ms late, the slope within 15 ppm, the envelope within 4 ms; a 300-frame jump refused (strays), too few
//      lines refused.
//   4. The records: a record sent again read once, a repeat that differs refused; the lost spans and in-span test by
//      hand; each cycle placed as the host places it (start within 4 ms of its host time, period within 20 us, bin j
//      at j / n of it, the fold on the same start).
//   5. A run on a synthetic review (a 2 s bar, kicks at 0, 0.75, 1.0 s, snares at 0.5, 1.5 s; 16ths of 125 ms): the
//      signal on the anchors scores PL above 0.5 on both readings, the fold half a 16th off them about 0; the span
//      from seek + 10 s to seek + duration - lag; 3 of 44 records lost (past 5%) fails, one lost is scored; records on
//      another variant fail, but the first REC_SWITCH may be the old one; 2 records lost after the warm-up skip their
//      span (its anchors don't-care): PL within 0.01 of the full run's.
//   6. The comparison: three tracks of two runs, A - B = 0.1 on each track's mean: mean 0.1, CI [0.1, 0.1], 3 won,
//      exact p 2/8, n 3; a track scored for one row only is listed unpaired; another chip's runs left out.
//   7. Reading a bundle (gzip -dc through a pipe, no shell): a .json.gz written by `gzip -c` read back byte for byte
//      (its name with a space, a quote and a leading '-'), a truncated stream, a file that isn't gzip and a missing
//      file refused with gzip's exit; a program that isn't there refused, a signal reported.
//
//   8. Config rows: the unit read with its settings' variant, a meta or a name of another config refused; PL_f on the bar
//      null; the box's drum scores and latency check; comparisons by metric, with a drum or a track left out.
//
// Must-fail mutants (CPL_MUTANT 1-14, chip_pl.h): tests/tracker/test_chip_pl.sh builds this file once per mutant and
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
    std::vector<long long> fold;
    int fn;
    int lock, foldLock;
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
                                             Value::integer(c.n), Value(hexmask(c.bins, c.n)), Value::integer(c.fn),
                                             Value(hexmask(c.fold, c.fn)), Value::integer(c.foldLock)})});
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

static Value bundle(const Value& cap, int variant, int run, double seek, double dur, int bias = -1) {
    Value u = Value::object();
    u.set("track", Value(STEM));
    u.set("variant", Value::integer(variant));
    if (bias >= 0) u.set("mem_bias", Value::integer(bias));
    u.set("run", Value::integer(run));
    Value b = Value::object();
    b.set("schema", Value(cpl::SCHEMA));
    b.set("job", Value("j"));
    b.set("sha", Value("s"));
    b.set("version", Value("b0"));
    b.set("unit", u);
    b.set("variant_name", Value(cpl::variantName(variant)));
    if (bias >= 0) b.set("mem_bias", Value::integer(bias));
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

static std::string fileFor(int variant, int run, int bias = -1) {
    return std::string("001-") + STEM + "-v" + std::to_string(variant) + (bias >= 0 ? "b" + std::to_string(bias) : "") +
           "-r" + std::to_string(run) + ".json.gz";
}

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

// A run whose chip's records predict the anchors (signal) and the anchors half a 16th later (fold) through cycles of
// one bar (64 bins of 31.25 ms) from host 0.25 s (track 5 s, a bar line); `drop` records lost from the drop_at-th on; `variant(k)` each
// record's variant.
static Value runRecord(int unitVariant, int run, const std::function<int(int)>& variant, int drop = 0, int dropAt = 10,
                       const std::vector<double>* anchors = nullptr) {
    const bs::Truth t = synthTruth();
    const std::vector<double>& at = anchors ? *anchors : t.anchors.t;
    const double lag = LAG_MS / 1000.0;
    const int nb = 64;
    std::vector<CycleSpec> cyc;
    for (int k = 0; k < static_cast<int>(DUR / BAR) - 1; k++) {
        const double hs = 0.25 + k * BAR, ts = hs - lag + SEEK;
        std::vector<long long> sb, fb;
        for (double x : at)
            if (x >= ts && x < ts + BAR) {
                sb.push_back(std::llround((x - ts) / BAR * nb) % nb);
                fb.push_back((std::llround((x - ts) / BAR * nb) + 2) % nb);   // half a 16th (2 bins, 62.5 ms) late
            }
        std::sort(sb.begin(), sb.end());
        std::sort(fb.begin(), fb.end());
        cyc.push_back({hs, BAR, sb, nb, fb, nb, 1, 0, variant(k)});
    }
    Stream s = recStream(Chip(), cyc, DUR, static_cast<std::uint64_t>(run));
    if (drop) {
        std::vector<size_t> idx;
        for (size_t i = 0; i < s.plr.size(); i++)
            if (!s.plr[i].is_null()) idx.push_back(i);
        for (int d = 0; d < drop; d++) s.plr[idx[static_cast<size_t>(dropAt + d)]] = Value();
    }
    return bundle(capture(s, LAG_MS), unitVariant, run, SEEK, DUR);
}

static cpl::ChipScore scoreRun(const Value& b, const std::string& file, const bs::Truth& t) {
    const cpl::Unit u = cpl::parseUnit(b, file);
    return cpl::scoreChip(u, "esp32s3", b.at("chips").at("esp32s3"), t);
}

// ---- 1: the unit ----
static void testUnit() {
    const Stream s = recStream(Chip(), {}, 2.0);
    const Value cap = capture(s, 230.0);
    const Value good = bundle(cap, 5, 2, 5.0, 90.0);
    const cpl::Unit u = cpl::parseUnit(good, fileFor(5, 2));
    CHECK(u.track == STEM && u.row.variant == 5 && u.row.bias == -1 && u.run == 2 && u.seek == 5.0 &&
              u.durationS == 90.0 && u.trackS == 120.0 && !u.failed && u.row.name() == "K_gate",
          "a good unit: %s %s run %d", u.track.c_str(), u.row.name().c_str(), u.run);
    const Value mem = bundle(cap, 6, 1, 5.0, 90.0, 7);
    const cpl::Unit m = cpl::parseUnit(mem, fileFor(6, 1, 7));
    CHECK(m.row.variant == 6 && m.row.bias == 7 && m.row.name() == "K_mem:b7", "K_mem's row: %s", m.row.name().c_str());

    auto edit = [&](const Value& b, const std::function<void(Value&)>& f) {
        Value x = b;
        f(x);
        return x;
    };
    auto refused = [&](const Value& b, const std::string& file, const std::string& part) {
        return throwsWith([&] { cpl::parseUnit(b, file); }, part);
    };
    CHECK(refused(edit(good, [](Value& b) { b.set("schema", Value("other")); }), fileFor(5, 2), "schema"),
          "another schema");
    CHECK(refused(edit(good, [](Value& b) { b.set("variant_name", Value("K_snare")); }), fileFor(5, 2), "variant_name"),
          "the variant's name against the variant");
    Value noBias = edit(mem, [](Value& b) {
        Value u2 = b.at("unit");
        Value nu = Value::object();
        for (const char* k : {"track", "variant", "run"}) nu.set(k, u2.at(k));
        b.set("unit", nu);
    });
    CHECK(refused(noBias, fileFor(6, 1), "without its mem_bias"), "K_mem without its bias");
    Value biasOnGate = edit(good, [](Value& b) {
        Value u2 = b.at("unit");
        u2.set("mem_bias", Value::integer(7));
        b.set("unit", u2);
    });
    CHECK(refused(biasOnGate, fileFor(5, 2, 7), "only K_mem"), "a bias on K_gate");
    CHECK(refused(edit(mem, [](Value& b) { b.set("mem_bias", Value::integer(0)); }), fileFor(6, 1, 7), "meta's mem_bias"),
          "the meta's bias against the unit's");
    CHECK(refused(good, fileFor(5, 1), "the unit's"), "an asset named for another run");
    CHECK(refused(mem, fileFor(6, 1, 0), "the unit's"), "an asset named for another bias");
    CHECK(refused(edit(good, [](Value& b) { b.set("seek_s", Value("5")); }), fileFor(5, 2), "seek_s"), "a seek as text");
    const cpl::Unit f = cpl::parseUnit(edit(good, [](Value& b) { b.set("failed", Value("playback failed")); }),
                                       fileFor(5, 2));
    CHECK(f.failed && f.failedWhy == "playback failed", "a failed playback flagged");

    CHECK(cpl::parseRow("K_gate") == (cpl::Row{5, -1}) && cpl::parseRow("K_mem:b0") == (cpl::Row{6, 0}) &&
              cpl::parseRow("K_mem:b16") == (cpl::Row{6, 16}) && cpl::parseRow("K_q") == (cpl::Row{7, -1}),
          "rows read");
    CHECK(throwsWith([] { cpl::parseRow("K_mem"); }, "needs its bias") &&
              throwsWith([] { cpl::parseRow("K_gate:b7"); }, "only K_mem") &&
              throwsWith([] { cpl::parseRow("K_mem:b17"); }, "b0..b16") &&
              throwsWith([] { cpl::parseRow("K_mem:7"); }, "b0..b16") && throwsWith([] { cpl::parseRow("Kx"); }, "no variant"),
          "bad rows refused");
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
    for (int k = 0; k < n; k++) out.push_back({start + k * period, period, {0, 16, 40}, 64, {8}, 32, k >= 3, 0, 0});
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

    // each cycle placed as the host places it: 30 cycles of 0.5 s from 2 s, 64 bins, a fold of 32
    const Chip chip(0.0);
    const auto cyc = steady(30);
    const Stream st = recStream(chip, cyc, 20.0);
    const auto rr = cpl::records(&st.plr, "x");
    std::vector<Value> sf;
    for (long long f : st.sf) sf.push_back(Value::integer(f));
    const auto clk = cpl::frameClock(st.t, &sf, "x");
    const auto out = cpl::recordCycles(rr, clk);
    bool ok = rr.size() == 30 && out.sig.size() == 30;
    for (size_t k = 0; ok && k < cyc.size(); k++) {
        const auto& g = out.sig[k];
        const auto& f = out.fold[k];
        ok = std::fabs(g.start - cyc[k].hs) <= 0.004 && std::fabs(g.period - cyc[k].hp) < 2e-5 && g.nb == 64 &&
             g.times.size() == 3 && f.start == g.start && f.nb == 32 && f.times.size() == 1;
        for (size_t j = 0; ok && j < 3; j++)
            ok = std::fabs(g.times[j] - g.start - static_cast<double>(cyc[k].bins[j]) / 64.0 * g.period) < 1e-9;
        ok = ok && std::fabs(f.times[0] - f.start - 8.0 / 32.0 * f.period) < 1e-9;
    }
    CHECK(ok, "the cycles as the host places them (first start %.4f against %.4f)", out.sig[0].start, cyc[0].hs);
}

// ---- 5: a run on the synthetic review ----
static void testRun() {
    const bs::Truth t = synthTruth();
    const auto v0 = [](int) { return 0; };
    const cpl::ChipScore full = scoreRun(runRecord(0, 1, v0), fileFor(0, 1), t);
    CHECK(!full.error && full.sig.PL[0] > 0.5 && full.sig.PL[1] > 0.5 && std::fabs(full.fold.PL[0]) < 0.1 &&
              full.lag.source == "measured",
          "the signal on the anchors: PL %.3f %.3f, the fold off them %.3f (%s)", full.sig.PL[0], full.sig.PL[1],
          full.fold.PL[0], full.error ? full.error->c_str() : "");
    CHECK(full.tFrom == SEEK + 10.0 && full.end == SEEK + DUR - LAG_MS / 1000.0 && full.records == 44 && full.lost == 0,
          "the span %.3f-%.3f, %lld records", full.tFrom, full.end, full.records);
    // 3 of 44 lost: past 5%
    const cpl::ChipScore lost = scoreRun(runRecord(0, 1, v0, 3, 20), fileFor(0, 1), t);
    CHECK(lost.error && lost.error->find("lost") != std::string::npos, "3 of 44 records lost: %s",
          lost.error ? lost.error->c_str() : "scored");
    const cpl::ChipScore one = scoreRun(runRecord(0, 1, v0, 1, 20), fileFor(0, 1), t);
    CHECK(!one.error && one.lost == 1, "one record lost: %s, lost %lld", one.error ? one.error->c_str() : "scored",
          one.lost);
    // records on another variant: the run fails, past the switch's first REC_SWITCH records
    const cpl::ChipScore wrong = scoreRun(runRecord(3, 1, v0), fileFor(3, 1), t);
    CHECK(wrong.error && wrong.error->find("another variant") != std::string::npos, "another variant: %s",
          wrong.error ? wrong.error->c_str() : "scored");
    const cpl::ChipScore sw = scoreRun(runRecord(3, 1, [](int k) { return k < cpl::REC_SWITCH ? 0 : 3; }), fileFor(3, 1), t);
    CHECK(!sw.error, "the switch's first records on the old variant: %s", sw.error ? sw.error->c_str() : "scored");
    const cpl::ChipScore late = scoreRun(runRecord(3, 1, [](int k) { return k <= cpl::REC_SWITCH ? 0 : 3; }), fileFor(3, 1), t);
    CHECK(late.error && late.error->find("another variant") != std::string::npos, "one record past the switch's");
    // 2 lost after the warm-up (cycles 21-22, about 37-41 s): their span skipped, the anchors there don't-care
    const cpl::ChipScore gap = scoreRun(runRecord(0, 1, v0, 2, 20), fileFor(0, 1), t);
    CHECK(!gap.error && gap.lost == 2 && std::fabs(gap.lostS - 4.0) < 0.05 && gap.anchorsSkipped >= 8 &&
              std::fabs(gap.sig.PL[0] - full.sig.PL[0]) < 0.01 && std::fabs(gap.sig.PL[1] - full.sig.PL[1]) < 0.01,
          "a lost span: %s, lost %lld (%.2f s), %lld anchors skipped, PL %.4f against %.4f", gap.error ? gap.error->c_str() : "",
          gap.lost, gap.lostS, gap.anchorsSkipped, gap.sig.PL[0], full.sig.PL[0]);
}

// ---- 6: the comparison ----
static void testCompare() {
    const cpl::Row A{6, 7}, B{5, -1};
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
    CHECK(cpl::parseRow("config:full-noD1").name() == "config:full-noD1" && !(cpl::parseRow("config:a") == cpl::parseRow("config:b")) &&
              !(cpl::parseRow("config:a") == cpl::parseRow("K")) && throwsWith([] { cpl::parseRow("config:"); }, "no config name"),
          "config rows read");
    // the synthetic run as config "full": K_soft by its settings, not the default
    const int V = PatternLockSignal::K_SOFT;
    Value b = runRecord(V, 2, [&](int) { return V; });
    Value st = Value::object();
    st.set("plvariant", Value::integer(V));
    st.set("barcycle", Value(true));
    Value u = Value::object();
    u.set("track", Value(STEM));
    u.set("config", Value("full"));
    u.set("settings", st);
    u.set("run", Value::integer(2));
    b.set("unit", u);
    b.set("config", Value("full"));
    b.set("settings", st);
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
    const std::string file = std::string("001-") + STEM + "-full-r2.json.gz";
    const bs::Truth t = synthTruth();
    const cpl::Unit cu = cpl::parseUnit(b, file);
    CHECK(cu.row.name() == "config:full" && cu.row.variant == V, "the config's unit: %s, variant %d", cu.row.name().c_str(), cu.row.variant);
    const cpl::ChipScore c = scoreRun(withDrums(dr), file, t);
    CHECK(!c.error, "the config's run: %s", c.error ? c.error->c_str() : "");
    // the anchors forecast exactly: F 1 on both nulls. The bar null (the same bar's pattern a beat or more away) isn't
    // the 16ths'; both leave a perfect lock well above 0.5
    CHECK(c.bar > 0.5 && std::fabs(c.bar - c.sig.PL[0]) > 1e-6, "PL_f on the bar null %.4f, on the 16ths' %.4f", c.bar, c.sig.PL[0]);
    CHECK(c.drums.f == 0.8 && std::isnan(c.drums.snareR50) && std::fabs(c.drums.checkMs - 31.0) < 1e-9, "the drums: %g, latency %g",
          c.drums.f, c.drums.checkMs);
    dr.set("lagCheckAmbiguous", Value(true));
    CHECK(std::isnan(scoreRun(withDrums(dr), file, t).drums.checkMs), "an ambiguous check counted");
    // refused: another meta config, other settings, another name, a config beside a variant
    auto refused = [&](const std::function<void(Value&)>& f, const std::string& name, const std::string& part) {
        Value x = b;
        f(x);
        return throwsWith([&] { cpl::parseUnit(x, name); }, part);
    };
    CHECK(refused([](Value& x) { x.set("config", Value("other")); }, file, "isn't the unit's"), "another meta config");
    CHECK(refused([](Value& x) { x.set("settings", Value::object()); }, file, "isn't the unit's"), "other settings");
    CHECK(refused([](Value&) {}, std::string("001-") + STEM + "-today-r2.json.gz", "the unit's"), "an asset of another config");
    CHECK(refused([&](Value& x) { Value w = u; w.set("variant", Value::integer(5)); x.set("unit", w); }, file, "a config and a variant"),
          "a config beside a variant");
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
