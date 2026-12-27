// Known-answer tests for the shadow record's replay (tests/tracker/pl_shadow.h), each answer from the case's
// construction:
//
//   1. The text: a hand-built PatternLockSignal::Shadow written by the firmware's formatShadow read back field for field
//      (an absent memory length 0 with no bins, an event without a candidate vp -1, each event's frame the report's less
//      its back); a shadow of the wrong field count, a prediction of length 0, a bin past its length, a window not
//      ending LATE frames before the report, an event outside its window or out of order, a kind or vp out of range,
//      and dropped events below 32 refused.
//   2. The firmware end to end: the pattern lock run under K_gate with its shadow on, and K_snare, K_soft, K_mem and K_q
//      run alone, on one input (stage D's events and the scored candidates on other frames, a flapping period and a
//      trust crossing 0.5, so the gates choose apart): at every report the record and the shadow, as the stream prints
//      them, pair (checkPair), and each expert rebuilt from K_gate's record and shadow is that variant's own record
//      (its bins, length, start and period), K_gate's its own; every report's window tiles the last one's.
//   3. A chip's run (a synthetic capture, a bar of 64 bins, the records on the anchors and their K_soft half a 16th
//      off, as chip_pl's tests): the replayed K_gate scores the records' own PL exactly, K_soft the records' fold
//      exactly (the same bins), S3 abstains; a first record without its shadow is left out, still exact; one without
//      it past the first REC_SWITCH, a shadow whose K_gate isn't its record's, a shadow on a line without a record,
//      windows that don't tile and a run with no shadow at all each fail the run.
//
// Must-fail mutants (SHD_MUTANT 1-5, pl_shadow.h): tests/tracker/test_chip_pl.sh builds this file once per mutant and
// requires a failure.
//
//   g++ -std=c++17 -O2 -I<corpus>/cpp -Iblinky-things -Itests/tracker tests/tracker/test_pl_shadow_replay.cpp
//     -o build/test_pl_shadow_replay
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "pl_shadow.h"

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
typedef PatternLockSignal PL;
typedef PL::Shadow SH;

static bool throwsWith(const std::function<void()>& f, const std::string& part) {
    try {
        f();
    } catch (const std::exception& e) {
        return std::string(e.what()).find(part) != std::string::npos;
    }
    return false;
}

static std::string text(const SH& s) {
    char buf[PL::SHADOW_CHARS];
    const int n = PL::formatShadow(s, buf);
    return std::string(buf, n > 0 ? static_cast<size_t>(n) : 0);
}
static std::string text(const PL::Record& r) {
    char buf[PL::RECORD_CHARS];
    const int n = PL::formatRecord(r, buf);
    return std::string(buf, n > 0 ? static_cast<size_t>(n) : 0);
}

// ---- 1: the text ----
static SH handShadow() {
    SH s;
    std::memset(&s, 0, sizeof s);
    s.cycle = 12;
    s.frame = 4000;
    s.backQ = 65536 * 3 + 1;
    s.pQ = 65536 * 10;
    s.memBias = 7;
    s.gate = SH::GATE_SOFT;
    s.len[SH::SNARE] = 10;
    s.mask[SH::SNARE][0] = 0x21;   // bins 0, 5
    s.mask[SH::SNARE][1] = 0x02;   // bin 9
    s.len[SH::SOFT] = 10;
    s.mask[SH::SOFT][0] = 0x04;    // bin 2
    s.len[SH::MEM] = 16;
    s.mask[SH::MEM][1] = 0x80;     // bin 15
    s.len[SH::F] = 16;
    s.len[SH::S3] = 0;
    s.len[SH::C] = 0;
    s.from = 3900;
    s.to = 3995;
    s.events = 2;
    s.evBack[0] = 30;
    s.evKind[0] = SH::EV_KICK;     // no candidate at its frame
    s.evBack[1] = 6;
    s.evKind[1] = SH::EV_KICK | SH::EV_SNARE | SH::EV_VP;
    s.evP[1] = 242;
    return s;
}
static void testText() {
    const shd::Shadow s = shd::parseShadow(text(handShadow()), "hand");
    CHECK(s.cycle == 12 && s.frame == 4000 && s.backQ == 65536 * 3 + 1 && s.pQ == 65536 * 10 && s.memBias == 7 &&
              s.gate == 1 && s.from == 3900 && s.to == 3995 && s.dropped == 0,
          "the hand-built shadow's cycle: %lld %lld %lld %lld %d %d (%lld, %lld]", s.cycle, s.frame, s.backQ, s.pQ,
          s.memBias, s.gate, s.from, s.to);
    CHECK(s.len[shd::SNARE] == 10 && s.bins[shd::SNARE] == std::vector<long long>({0, 5, 9}) && s.len[shd::SOFT] == 10 &&
              s.bins[shd::SOFT] == std::vector<long long>({2}) && s.len[shd::MEM] == 16 &&
              s.bins[shd::MEM] == std::vector<long long>({15}) && s.len[shd::F] == 16 && s.bins[shd::F].empty() &&
              s.len[shd::S3] == 0 && s.bins[shd::S3].empty() && s.len[shd::C] == 0,
          "the hand-built shadow's masks");
    CHECK(s.events.size() == 2 && s.events[0].frame == 3970 && s.events[0].kind == 1 && s.events[0].vp == -1 &&
              s.events[1].frame == 3994 && s.events[1].kind == 3 && s.events[1].vp == 242,
          "the hand-built shadow's events: %zu", s.events.size());
    // K_gate reads K_soft (bit 0), K_q K_snare (bit 1 clear)
    CHECK(shd::sentExpert(s, shd::GATE) == shd::SOFT && shd::sentExpert(s, shd::Q) == shd::SNARE, "the gates' experts");
    const std::string good = text(handShadow());
    auto refused = [&](const std::string& t, const std::string& part) {
        return throwsWith([&] { shd::parseShadow(t, "bad"); }, part);
    };
    auto edit = [&](const std::function<void(SH&)>& f) {
        SH x = handShadow();
        f(x);
        return text(x);
    };
    CHECK(refused("[" + good.substr(good.find(',') + 1), "fields"), "a field short");
    CHECK(refused(edit([](SH& x) { x.len[SH::SOFT] = 0; }), "length"), "a prediction of length 0");
    CHECK(refused(edit([](SH& x) { x.mask[SH::SNARE][1] = 0x04; }), "bin 10"), "a bin past its length");
    CHECK(refused(edit([](SH& x) { x.to = 3996; }), "window"), "a window not ending LATE before the report");
    CHECK(refused(edit([](SH& x) { x.from = 3995 - PL::EV_REACH - 1; }), "window"), "a window past EV_REACH");
    CHECK(refused(edit([](SH& x) { x.evBack[1] = 3; }), "outside"), "an event after the window");
    CHECK(refused(edit([](SH& x) { x.evBack[0] = 101; }), "outside"), "an event before the window");
    CHECK(refused(edit([](SH& x) { x.evBack[1] = 30; }), "order"), "two events at one frame");
    CHECK(refused(edit([](SH& x) { x.evKind[0] = SH::EV_VP; }), "range"), "an event of neither kind");
    CHECK(refused(edit([](SH& x) { x.dropped = 3; }), "dropped"), "dropped events below 32");
    CHECK(refused(edit([](SH& x) { x.gate = 4; }), "malformed"), "a gate out of range");
}

// ---- 2: the firmware end to end ----
// Kick events 3 frames into every 32 from 40 (candidates p 0.8), candidates at 13 (p 0.3), stage D's events at 19
// (candidates p 0.95), pushed 2 frames late; reports at the cumulative periods from 64 (32 for 12, then 16 alternating
// 32 and 48, then 31.5 for 24), the trust 0.3 for reports 6-11 and 30-35, else 0.8.
struct Run {
    std::vector<std::string> rec, sh;   // each report's texts
};
static Run runSignal(uint8_t variant, bool shadow) {
    PL pl;
    pl.setVariant(variant);
    static float a[PL::MAX_BINS], b[PL::MAX_BINS];
    static SH store[2];
    std::memset(store, 0, sizeof store);
    std::vector<float> periods;
    for (int i = 0; i < 12; i++) periods.push_back(32.0f);
    for (int i = 0; i < 16; i++) periods.push_back(i % 2 ? 48.0f : 32.0f);
    for (int i = 0; i < 24; i++) periods.push_back(31.5f);
    uint16_t alpha[16], beta[16];
    for (int i = 0; i < 16; i++) {
        alpha[i] = static_cast<uint16_t>(i % 4 == 0 ? 6 * 256 : 128);
        beta[i] = static_cast<uint16_t>(i % 4 == 0 ? 256 : 4 * 256);
    }
    float fold[16] = {1.0f, 0.1f, 0.2f, 0.1f, 0.9f, 0.1f, 0.2f, 0.1f, 1.0f, 0.1f, 0.2f, 0.1f, 0.9f, 0.1f, 0.2f, 0.1f};
    Run out;
    double at = 64.0;
    size_t k = 0;
    for (uint32_t f = 0; k < periods.size(); f++) {
        pl.onFrame(f);
        if (f >= 40 && (f - 40) % 32 == 3) pl.onKick(f);
        if (f >= 42) {
            const uint32_t g = f - 2, r = (g - 40) % 32;
            if (g >= 40 && r == 3) pl.onCandidate(g, 0.8f);
            if (g >= 40 && r == 13) pl.onCandidate(g, 0.3f);
            if (g >= 40 && r == 19) {
                pl.onCandidate(g, 0.95f);
                pl.onSnare(g);
            }
        }
        if (f == static_cast<uint32_t>(std::lround(at))) {
            const PL::MemoryView mv = {alpha, beta, 16, periods[k]};
            const PL::TrustView tv = {true, (k >= 6 && k < 12) || (k >= 30 && k < 36) ? 0.3f : 0.8f, false, 0.0f, false,
                                      0.0f};
            pl.onCycle(f, static_cast<float>(static_cast<double>(f) - at), periods[k], a, b, fold, 16, &mv, &tv, nullptr,
                       shadow ? &store[0] : nullptr);
            PL::Record r = {};
            const bool ok = pl.record(r, shadow ? &store[0] : nullptr, shadow ? &store[1] : nullptr);
            CHECK(ok, "no record after report %zu", k);
            out.rec.push_back(text(r));
            if (shadow) out.sh.push_back(text(store[1]));
            at += periods[k++];
        }
    }
    return out;
}
static void testFirmware() {
    const Run g = runSignal(PL::K_GATE, true);
    const int vars[] = {PL::K_SNARE, PL::K_SOFT, PL::K_MEM, PL::K_GATE, PL::K_Q};
    std::map<int, Run> own;
    for (int v : vars) own[v] = runSignal(static_cast<uint8_t>(v), false);
    int wrong = 0, gateQApart = 0, snareSoftApart = 0, untiled = 0;
    std::vector<shd::Shadow> shs;
    for (size_t k = 0; k < g.rec.size(); k++) {
        const plc::Record r = plc::parseRecord(g.rec[k], "K_gate " + std::to_string(k));
        shs.push_back(shd::parseShadow(g.sh[k], "K_gate " + std::to_string(k)));
        const shd::Shadow& s = shs.back();
        try {
            shd::checkPair(r, s, "K_gate " + std::to_string(k));
        } catch (const std::exception& e) {
            if (wrong++ < 3) std::printf("  report %zu: %s\n", k, e.what());
        }
        gateQApart += shd::sentExpert(s, shd::GATE) != shd::sentExpert(s, shd::Q) ? 1 : 0;
        snareSoftApart += s.bins[shd::SNARE] != s.bins[shd::SOFT] ? 1 : 0;
        for (int v : vars) {
            const plc::Record o = plc::parseRecord(own[v].rec[k], std::to_string(v));
            const plc::Record x = shd::expertRecord(r, s, shd::expertOf(v));
            if (x.len != o.len || x.bins != o.bins || x.startFrames() != o.startFrames() ||
                x.periodFrames() != o.periodFrames() || x.cycle != o.cycle) {
                if (wrong++ < 3)
                    std::printf("  report %zu: %s from the shadow isn't its own run's record\n", k,
                                shd::expertName(shd::expertOf(v)));
            }
        }
    }
    std::vector<const shd::Shadow*> ptr;
    for (const auto& s : shs) ptr.push_back(&s);
    untiled = static_cast<int>(shd::untiled(ptr));
    CHECK(wrong == 0 && untiled == 0 && g.rec.size() == 52, "the firmware's shadow: %d wrong, %d untiled of %zu reports",
          wrong, untiled, g.rec.size());
    CHECK(gateQApart >= 3 && snareSoftApart >= 10, "the input: the gates apart on %d reports, K_snare and K_soft on %d",
          gateQApart, snareSoftApart);
    // a window that doesn't tile is counted
    std::vector<shd::Shadow> cut = shs;
    cut[20].from += 1;
    std::vector<const shd::Shadow*> cp;
    for (const auto& s : cut) cp.push_back(&s);
    CHECK(shd::untiled(cp) == 1, "a window moved: %lld untiled", shd::untiled(cp));
}

// ---- 3: a chip's run ----
constexpr double FR = cpl::FRAME_S, Q16 = 65536.0;
struct Chip {
    double c = 0.137, k = FR * (1.0 + 40e-6);
    double frameAt(double h) const { return (h - c) / k; }
};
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
static const char* STEM = "synthetic-bar";
constexpr double BAR = 2.0, SEEK = 5.0, DUR = 90.0, LAG_MS = 250.0;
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
// Edits to a run's shadows: which record's shadow is left out (-1 none), whose K_gate bins move, whose window moves.
struct Edits {
    int omit = -1, wrongGate = -1, untile = -1;
    bool none = false;      // no pls column
    bool orphan = false;    // a pls on a line without a record
};
// K_gate records predicting the anchors (fold: half a 16th late), cycles of one bar from host 0.25 s, each with its
// shadow on the same line: K_snare the record's bins (gate 0: K_gate reads it), K_soft and F the fold's, K_mem the
// record's, S3 and C absent; the event windows tile.
static Value runBundle(const Edits& ed) {
    const bs::Truth t = synthTruth();
    const double lag = LAG_MS / 1000.0;
    const int nb = 64;
    const Chip chip;
    bs::SplitMix64 rng(1);
    struct Rep {
        long long frame;
        Value plr, pls;
    };
    std::vector<Rep> reps;
    long long lastTo = -1;
    for (int k = 0; k < static_cast<int>(DUR / BAR) - 1; k++) {
        const double hs = 0.25 + k * BAR, ts = hs - lag + SEEK;
        std::vector<long long> sb, fb;
        for (double x : t.anchors.t)
            if (x >= ts && x < ts + BAR) {
                sb.push_back(std::llround((x - ts) / BAR * nb) % nb);
                fb.push_back((std::llround((x - ts) / BAR * nb) + 2) % nb);
            }
        std::sort(sb.begin(), sb.end());
        std::sort(fb.begin(), fb.end());
        const double start = chip.frameAt(hs);
        const long long frame = static_cast<long long>(std::ceil(start));
        const long long backQ = std::llround((static_cast<double>(frame) - start) * Q16);
        const long long pQ = std::llround(BAR / chip.k * Q16);
        const std::string sm = hexmask(sb, nb), fm = hexmask(fb, nb);
        Value plr = Value::array({Value::integer(k + 1), Value::integer(PL::K_GATE), Value::integer(frame),
                                  Value::integer(backQ), Value::integer(pQ), Value::integer(1), Value::integer(nb),
                                  Value(sm), Value::integer(nb), Value(fm), Value::integer(0)});
        const long long to = frame - PL::LATE;
        long long from = lastTo < 0 ? (to - PL::EV_REACH) & 0xFFFFFFFFLL : lastTo;   // the firmware's uint32_t
        if (k == ed.untile) from -= 1;
        lastTo = to;
        const std::string gm = k == ed.wrongGate ? fm : sm;
        Value pls = Value::array({Value::integer(k + 1), Value::integer(frame), Value::integer(backQ), Value::integer(pQ),
                                  Value::integer(7), Value::integer(0), Value::integer(nb), Value(gm), Value::integer(nb),
                                  Value(fm), Value::integer(nb), Value(sm), Value::integer(nb), Value(fm),
                                  Value::integer(0), Value(""), Value::integer(0), Value(""), Value::integer(from),
                                  Value::integer(to), Value::integer(0),
                                  Value::array({Value::integer(PL::LATE + 1), Value::integer(1), Value::integer(200)})});
        reps.push_back({frame, plr, k == ed.omit ? Value() : pls});
    }
    Value tt = Value::array(), sf = Value::array(), plr = Value::array(), pls = Value::array();
    double h = chip.c + 0.02;
    long long last = 0;
    size_t nxt = 0;
    bool orphaned = false;
    while (h < DUR) {
        const long long f = std::max(last, static_cast<long long>(std::floor(chip.frameAt(h - rng.uniform(0.002, 0.010)))));
        last = f;
        tt.push_back(Value::number(std::round(h * 1e4) / 1e4));
        sf.push_back(Value::integer(f));
        if (nxt < reps.size() && f >= reps[nxt].frame) {
            plr.push_back(reps[nxt].plr);
            pls.push_back(reps[nxt].pls);
            nxt++;
        } else {
            plr.push_back(Value());
            pls.push_back(ed.orphan && !orphaned && nxt > 30 ? reps[nxt - 1].pls : Value());
            orphaned = orphaned || (ed.orphan && nxt > 30);
        }
        h += rng.uniform(0.006, 0.012);
    }
    Value fields = Value::object();
    fields.set("sf", sf);
    fields.set("plr", plr);
    if (!ed.none) fields.set("pls", pls);
    Value music = Value::object();
    music.set("t", tt);
    music.set("fields", fields);
    Value as = Value::object();
    as.set("lag_ms", Value::number(LAG_MS));
    Value cap = Value::object();
    cap.set("audio_start", as);
    cap.set("music", music);
    Value u = Value::object();
    u.set("track", Value(STEM));
    u.set("variant", Value::integer(PL::K_GATE));
    u.set("run", Value::integer(1));
    Value b = Value::object();
    b.set("schema", Value(cpl::SCHEMA));
    b.set("job", Value("j"));
    b.set("sha", Value("s"));
    b.set("version", Value("b0"));
    b.set("unit", u);
    b.set("variant_name", Value(cpl::variantName(PL::K_GATE)));
    b.set("seek_s", Value::number(SEEK));
    b.set("duration_ms", Value::number(DUR * 1000));
    b.set("track_s", Value::number(120.0));
    Value entry = Value::object();
    entry.set("capture", cap);
    entry.set("score", Value());
    Value chips = Value::object();
    chips.set("esp32s3", entry);
    b.set("chips", chips);
    return b;
}
static shd::ShadowScore scoreShadow(const Edits& ed, const bs::Truth& t) {
    const Value b = runBundle(ed);
    const std::string file = std::string("001-") + STEM + "-v5-r1.json.gz";
    const cpl::Unit u = cpl::parseUnit(b, file);
    return shd::scoreShadowChip(u, "esp32s3", b.at("chips").at("esp32s3"), t);
}
static std::string dump(const bs::RunScore& r) { return bs::json::dump(r.as_dict(false)); }
static void testChip() {
    const bs::Truth t = synthTruth();
    const shd::ShadowScore s = scoreShadow({}, t);
    CHECK(!s.error && s.own == shd::GATE && s.ownExact && s.shadowed == 44 && s.unshadowed == 0 && s.events == 44 &&
              s.memBias == 7,
          "the run: %s, own %d exact %d, %lld shadowed, %lld events", s.error ? s.error->c_str() : "scored", s.own,
          static_cast<int>(s.ownExact), s.shadowed, s.events);
    if (!s.error) {
        CHECK(dump(s.ex[shd::GATE].rs) == dump(s.plr.sig) && s.plr.sig.PL[0] > 0.5, "K_gate replayed: PL %.4f, the "
              "records' %.4f", s.ex[shd::GATE].rs.PL[0], s.plr.sig.PL[0]);
        CHECK(dump(s.ex[shd::SOFT].rs) == dump(s.plr.fold) && dump(s.ex[shd::F].rs) == dump(s.plr.fold),
              "K_soft and F (the fold's bins): PL %.4f %.4f, the fold's %.4f", s.ex[shd::SOFT].rs.PL[0],
              s.ex[shd::F].rs.PL[0], s.plr.fold.PL[0]);
        CHECK(dump(s.ex[shd::MEM].rs) == dump(s.plr.sig) && dump(s.ex[shd::SNARE].rs) == dump(s.plr.sig) &&
                  dump(s.ex[shd::Q].rs) == dump(s.plr.sig),
              "K_mem, K_snare and K_q (the records' bins)");
        CHECK(s.ex[shd::S3].present == 0 && s.ex[shd::C].present == 0 && s.ex[shd::F].present == 44 &&
                  s.ex[shd::S3].rs.F[0] == 0.0,
              "S3 and C absent: present %lld %lld, F %lld; S3's F %.3f", s.ex[shd::S3].present, s.ex[shd::C].present,
              s.ex[shd::F].present, s.ex[shd::S3].rs.F[0]);
    }
    Edits lead;
    lead.omit = 0;
    const shd::ShadowScore l = scoreShadow(lead, t);
    CHECK(!l.error && l.ownExact && l.unshadowed == 1 && l.shadowed == 43, "the first record without its shadow: %s",
          l.error ? l.error->c_str() : "scored");
    Edits mid;
    mid.omit = 20;
    const shd::ShadowScore m = scoreShadow(mid, t);
    CHECK(m.error && m.error->find("without its shadow") != std::string::npos, "a record without its shadow mid-run: %s",
          m.error ? m.error->c_str() : "scored");
    Edits wg;
    wg.wrongGate = 25;
    CHECK(throwsWith([&] { scoreShadow(wg, t); }, "isn't the record's own"), "a shadow whose K_gate isn't its record's");
    Edits un;
    un.untile = 15;
    const shd::ShadowScore x = scoreShadow(un, t);
    CHECK(x.error && x.error->find("tile") != std::string::npos, "windows that don't tile: %s",
          x.error ? x.error->c_str() : "scored");
    Edits none;
    none.none = true;
    CHECK(throwsWith([&] { scoreShadow(none, t); }, "plshadow off"), "no shadow at all");
    Edits orphan;
    orphan.orphan = true;
    CHECK(throwsWith([&] { scoreShadow(orphan, t); }, "without its cycle record"), "a shadow on a line with no record");
}

// A test that throws where it shouldn't (a mutant's refusal of a good input) fails as a check.
static void guarded(const char* name, void (*test)()) {
    try {
        test();
    } catch (const std::exception& e) {
        CHECK(false, "%s threw: %s", name, e.what());
    }
}

int main() {
    guarded("the text", testText);
    guarded("the firmware end to end", testFirmware);
    guarded("a chip's run", testChip);
    if (failures) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("shadow replay: all passed (SHD_MUTANT %d)\n", SHD_MUTANT);
    return 0;
}
