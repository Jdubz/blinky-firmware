// 4f's host screen (docs/COUPLED_RHYTHM_PLAN_2026_12.md 5.3f, the decision rule set before any number): the phase
// correction weighted by S5 (blinky-things/audio/PhaseS5.h, the harness's --phase-s5), against today's phase, on every
// complete review of corpus/edm. Scored by the corpus's C++ pattern lock scorer (blinky-corpus cpp/blinky_scoring
// pattern_lock_score.h: load_truth, pattern_lock, pair_micro; plan 4.26) and T2 (tests/tracker/phase_metrics.h). A
// study, not a CI gate (CLAUDE.md, "C++ Only for Audio Logic and Studies").
//
// Rows (each the harness at 60 fps, loop jitter 0.25, seed 1, the audio at -50 dB, with --pl-record):
//   K_gate                 the chips' rule, today's phase (--pl-variant=K_gate --phase-s5=off)
//   K_gate +4f             4f on (--phase-s5=on)
//   K_q, K_q +4f           the best host rows (plan 5.3b: --pl-variant=K_q --pl-q-gate=q)
//   K_mem b=0, +4f         (plan 5.3: --pl-variant=K_mem --pl-mem-bias=0)
//   K_gate +4f events      the event coupling with today's fold pull (--phase-s5=events): secondary
// 4f moves the phase, so the cycles; the variant moves only the signal's bins (plan 4.27's L4). So every row's cycle
// calls (frame, start, period, the fold's bins) and its phase column must be those of the first row on its phase
// (today's: K_gate; on: K_gate +4f; events: itself), or the study fails. T2 and T3 read only the phase and the fold,
// so they are one number per phase.
//
// Per track and row: each record a cycle on the labels' clock (tests/tracker/pl_cycles.h, at the kick events' known lag
// 0.0217 s), from the warm-up (10 s) to the run's end:
//   T2     phase stability (phase_metrics.h): the human kicks' phase lock at the rows' phase, less a random-row null,
//          per 4 s window, the mean over windows;
//   T3     next-cycle kick prediction: the fold's predicted bins at each cycle (placeFoldCycles: the tracker's pattern
//          then) against the human kicks, +-50 ms one to one, the micro F over the scorer's 4 s windows (plan 6:
//          pattern_lock at h = 1 on the kicks, no null);
//   PL_f   the signal's pattern lock (score_cycles' composition: the anchors, the label breaks, the don't-care set,
//          the exact rot-16ths chance level), reading f; and the fold's (placeFoldCycles) for K_gate and K_gate +4f;
//   the harness's [PHASE-S5] line: the events read, those corrected, the mean w, |offset|, |correction| and fold gain.
//
// The decision rule (plan 5.3f; study_stats.h: per track a - b, the mean, the paired bootstrap 95% CI with 10 000
// seeded resamples, the exact sign-flip p, won and lost):
//   PRIMARY (Holm over the five)
//     T2      K_gate +4f - K_gate
//     T3      K_gate +4f - K_gate
//     PL_f    K_gate +4f - K_gate, K_q +4f - K_q, K_mem b=0 +4f - K_mem b=0 (each on the windows both score)
//     A PL row passes at mean >= +0.03 (K_soft's bar, plan 9), CI low > 0 and Holm p <= 0.05; T2 or T3 passes at
//     mean > 0, CI low > 0 and Holm p <= 0.05; either is LOST at CI high < 0.
//     4f goes to the chips (its setting built, a box job on both chips decides) when a PL row passes and neither T2
//     nor T3 is lost. Otherwise each miss is judged on its mechanism per track (plan 6, "judge near-misses on
//     evidence") before any call; nothing is retired.
//   SECONDARY (Benjamini-Hochberg over the six, none decides): events - K_gate on T2, T3 and PL_f; K_gate +4f - events
//     on PL_f (the fold's weighting); the fold's PL_f, +4f - K_gate and events - K_gate.
// A track whose number is NaN in either arm is left out of that pair only.
//
//   g++ -std=c++17 -O2 -pthread -I<corpus>/cpp -Iblinky-things -Itests/tracker tests/tracker/phase_study.cpp
//     -o build/phase_study
//   build/phase_study --harness build/tracker_harness [--corpus corpus/edm] [--tracks a b ...] [--jobs N]
//     [--ffmpeg PATH] [--json out.json]
// Built without -ffast-math (NaN marks "not scored"). Exit 1 on a harness failure, a malformed record, a row off its
// phase's cycles, or a primary number that isn't finite on any track.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#include "audio/PatternLockSignal.h"
#include "blinky_scoring/pattern_lock_score.h"
#include "gate_io.h"
#include "phase_metrics.h"
#include "pl_cycles.h"
#include "study_stats.h"
#include "tracker_metrics.h"

namespace {

namespace fs = std::filesystem;
namespace bs = blinky_scoring;
using bs::json::Value;
using pls::num;
using pls::Summary;
using pls::summarize;
using pls::summaryJson;
using pls::summaryLine;

constexpr double DEVICE_LEVEL_DB = -50.0;
constexpr const char* JITTER = "0.25";
constexpr const char* LOOP_SEED = "1";
constexpr const char* FPS = "60";
constexpr double ALPHA = 0.05;
constexpr double PL_BAR = 0.03;

struct RowDef {
    const char* name;
    int variant;
    std::vector<std::string> args;
    int phase;   // 0 today's, 1 4f on, 2 4f events
};
const std::vector<RowDef> ROWS = {
    {"K_gate", PatternLockSignal::K_GATE, {"--pl-variant=K_gate", "--phase-s5=off"}, 0},
    {"K_gate +4f", PatternLockSignal::K_GATE, {"--pl-variant=K_gate", "--phase-s5=on"}, 1},
    {"K_q", PatternLockSignal::K_Q, {"--pl-variant=K_q", "--pl-q-gate=q", "--phase-s5=off"}, 0},
    {"K_q +4f", PatternLockSignal::K_Q, {"--pl-variant=K_q", "--pl-q-gate=q", "--phase-s5=on"}, 1},
    {"K_mem b=0", PatternLockSignal::K_MEM, {"--pl-variant=K_mem", "--pl-mem-bias=0", "--phase-s5=off"}, 0},
    {"K_mem b=0 +4f", PatternLockSignal::K_MEM, {"--pl-variant=K_mem", "--pl-mem-bias=0", "--phase-s5=on"}, 1},
    {"K_gate +4f events", PatternLockSignal::K_GATE, {"--pl-variant=K_gate", "--phase-s5=events"}, 2},
};
constexpr size_t GATE = 0, GATE_4F = 1, Q = 2, Q_4F = 3, MEM = 4, MEM_4F = 5, EVENTS = 6;
const char* const PHASE_NAMES[3] = {"today", "4f on", "4f events"};

struct Mech {   // the harness's [PHASE-S5] line
    double events = NAN, corrected = NAN, meanW = NAN, meanOff = NAN, meanCorr = NAN, decisions = NAN, meanGain = NAN;
};

struct Cell {
    std::vector<plc::Record> recs;
    std::vector<double> phase;   // the rows' phase column (the same-phase check)
    double t2 = NAN, t3 = NAN;
    int t2Windows = 0;
    bs::PatternLock pl, foldPl;
    bool hasFold = false;
    Mech mech;
};

struct Track {
    std::string stem, pcm;
    double endA = 0;
    std::optional<bs::Truth> truth;
    std::vector<Cell> rows;
};

struct Args {
    std::string harness, ffmpeg, corpus = "corpus/edm", json;
    std::vector<std::string> tracks;
    unsigned jobs = std::max(1u, std::thread::hardware_concurrency());
};

std::vector<std::string> completeReviews(const std::string& corpus) {
    const fs::path dir = fs::path(corpus) / bs::HUMAN_DIR;
    if (!fs::is_directory(dir)) throw std::runtime_error("no human reviews at " + dir.string());
    const std::string suffix = ".drums.json";
    std::vector<std::string> out;
    for (const auto& e : fs::directory_iterator(dir)) {
        const std::string n = e.path().filename().string();
        if (n.size() <= suffix.size() || n.compare(n.size() - suffix.size(), std::string::npos, suffix) != 0) continue;
        const Value v = bs::json::parse_file(e.path());
        const Value* c = v.is_object() ? v.find("complete") : nullptr;
        if (c && c->is_bool() && c->as_bool()) out.push_back(n.substr(0, n.size() - suffix.size()));
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<std::string> parallelFor(size_t n, unsigned jobs, const std::function<void(size_t)>& fn) {
    std::vector<std::string> errors;
    std::mutex mu;
    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < std::min<size_t>(jobs, n); t++)
        pool.emplace_back([&] {
            for (size_t i; (i = next++) < n;) {
                try {
                    fn(i);
                } catch (const std::exception& e) {
                    std::lock_guard<std::mutex> g(mu);
                    errors.push_back(e.what());
                }
            }
        });
    for (auto& t : pool) t.join();
    std::sort(errors.begin(), errors.end());
    return errors;
}

Mech parseMech(const std::string& err, const std::string& what) {
    const size_t at = err.find("[PHASE-S5] ");
    if (at == std::string::npos) throw std::runtime_error(what + ": no [PHASE-S5] line");
    const std::string line = err.substr(at, err.find('\n', at) - at);
    auto field = [&](const char* k) {
        const std::string key = std::string(" ") + k + "=";
        const size_t p = line.find(key);
        if (p == std::string::npos) throw std::runtime_error(what + ": [PHASE-S5] has no " + k);
        return std::strtod(line.c_str() + p + key.size(), nullptr);
    };
    Mech m;
    m.events = field("events");
    m.corrected = field("corrected");
    m.meanW = field("mean_w");
    m.meanOff = field("mean_abs_off_ms");
    m.meanCorr = field("mean_abs_corr_ms");
    m.decisions = field("decisions");
    m.meanGain = field("mean_gain");
    return m;
}

void runCell(const Track& t, size_t ri, Cell& c, const Args& a, const std::string& dir) {
    const RowDef& def = ROWS[ri];
    const std::string base = dir + "/row" + std::to_string(ri), csv = base + ".csv", rec = base + ".plr";
    std::vector<std::string> argv = {a.harness, t.pcm, csv, FPS, JITTER, LOOP_SEED};
    argv.insert(argv.end(), def.args.begin(), def.args.end());
    argv.push_back("--pl-record=" + rec);
    const gate::Run h = gate::run(argv, base + ".harness");
    if (h.exitCode != 0)
        throw std::runtime_error(t.stem + " " + def.name + ": harness exit " + std::to_string(h.exitCode) + ": " +
                                 h.err.substr(0, 2000));
    c.mech = parseMech(h.err, t.stem + " " + def.name);
    c.recs = plc::readRecords(rec, def.variant);
    const tracker_metrics::Run r = tracker_metrics::fromCsv(gate::readCsv(csv));
    if (r.t.empty()) throw std::runtime_error(t.stem + " " + def.name + ": no rows");
    fs::remove(csv);
    fs::remove(rec);
    c.phase = r.phase;

    const bs::Truth& tr = *t.truth;
    std::vector<double> tl;
    for (double x : r.t) tl.push_back(x - plc::KICK_EVENT_S);
    const phm::T2 t2 = phm::t2(tl, r.phase, tr.kicks);
    c.t2 = t2.mean;
    c.t2Windows = t2.scored;

    const double tFrom = bs::PL_WARMUP_S, end = t.endA - plc::KICK_EVENT_S;
    std::vector<double> starts, bt;
    for (double w : bs::span_window_starts(end))
        if (w >= tFrom) starts.push_back(w);
    for (const auto& b : tr.bnd)
        if (b.t >= tFrom) bt.push_back(b.t);
    std::sort(bt.begin(), bt.end());
    const std::vector<double>* dc = tr.minor.empty() ? nullptr : &tr.minor;
    const auto cyc = plc::placeCycles(c.recs, plc::KICK_EVENT_S);
    const auto fold = plc::placeFoldCycles(c.recs, plc::KICK_EVENT_S);
    // T3: the fold's predictions against the human kicks (no null, no boundaries, no don't-care)
    const bs::PatternLock t3 = bs::pattern_lock(fold, tr.kicks, {}, starts, end, 1, {});
    c.t3 = bs::micro_f(t3.real, nullptr, 'f');
    c.pl = bs::pattern_lock(cyc, tr.anchors.t, bt, starts, end, 1, {}, nullptr, std::nullopt, bs::TAU_CAP_S, dc,
                            nullptr, tr.q);
    if (ri == GATE || ri == GATE_4F || ri == EVENTS) {
        c.foldPl = bs::pattern_lock(fold, tr.anchors.t, bt, starts, end, 1, {}, nullptr, std::nullopt, bs::TAU_CAP_S,
                                    dc, nullptr, tr.q);
        c.hasFold = true;
    }
}

void runTrack(Track& t, const Args& a, const std::string& tmp) {
    const std::string dir = tmp + "/" + t.stem;
    fs::create_directories(dir);
    t.pcm = dir + "/in.pcm";
    gate::decodeTrack(a.ffmpeg, a.corpus + "/" + t.stem + ".mp3", t.pcm, DEVICE_LEVEL_DB);
    t.endA = plc::runSeconds(static_cast<long long>(fs::file_size(t.pcm)));
    t.truth = bs::load_truth(a.corpus, t.stem, t.endA);
    if (t.truth->anchors.t.empty()) throw std::runtime_error(t.stem + ": a complete review with no anchors");
    t.rows.assign(ROWS.size(), Cell());
    for (size_t ri = 0; ri < ROWS.size(); ri++) runCell(t, ri, t.rows[ri], a, dir);
    // every row on its phase's first row's cycles and phase
    for (size_t ri = 0; ri < ROWS.size(); ri++) {
        size_t first = 0;
        while (ROWS[first].phase != ROWS[ri].phase) first++;
        if (first == ri) continue;
        const auto& g = t.rows[first].recs;
        const auto& x = t.rows[ri].recs;
        const std::string what = t.stem + " " + ROWS[ri].name;
        if (x.size() != g.size()) throw std::runtime_error(what + ": cycle records differ in count from " + ROWS[first].name);
        for (size_t i = 0; i < g.size(); i++)
            if (x[i].frame != g[i].frame || x[i].backQ != g[i].backQ || x[i].pQ != g[i].pQ ||
                x[i].foldLen != g[i].foldLen || x[i].foldBins != g[i].foldBins || x[i].foldLock != g[i].foldLock)
                throw std::runtime_error(what + ": cycle " + std::to_string(i + 1) + " isn't " + ROWS[first].name +
                                         "'s (the variant moved the phase)");
        if (t.rows[ri].phase != t.rows[first].phase)
            throw std::runtime_error(what + ": the phase column isn't " + std::string(ROWS[first].name) + "'s");
    }
    for (auto& c : t.rows) {
        c.phase.clear();
        c.phase.shrink_to_fit();
    }
    fs::remove(t.pcm);
}

Summary pairScalar(const std::vector<Track>& ts, size_t a, size_t b, double Cell::*m) {
    std::vector<double> x, y;
    for (const Track& t : ts) {
        const double u = t.rows[a].*m, v = t.rows[b].*m;
        if (std::isfinite(u) && std::isfinite(v)) {
            x.push_back(u);
            y.push_back(v);
        }
    }
    return summarize(x, y);
}

Summary pairPl(const std::vector<Track>& ts, size_t a, size_t b, bool fold) {
    std::vector<double> x, y;
    for (const Track& t : ts) {
        const bs::PairMicro m = fold ? bs::pair_micro(t.rows[a].foldPl, t.rows[b].foldPl)
                                     : bs::pair_micro(t.rows[a].pl, t.rows[b].pl);
        if (std::isfinite(m.a_f) && std::isfinite(m.b_f)) {
            x.push_back(m.a_f);
            y.push_back(m.b_f);
        }
    }
    return summarize(x, y);
}

int usage(const char* argv0) {
    std::fprintf(stderr,
                 "usage: %s --harness PATH [--corpus DIR] [--tracks STEM ...] [--jobs N] [--ffmpeg PATH] [--json PATH]\n",
                 argv0);
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; i++) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(k + " needs a value");
            return argv[++i];
        };
        try {
            if (k == "--harness") a.harness = val();
            else if (k == "--corpus") a.corpus = val();
            else if (k == "--ffmpeg") a.ffmpeg = val();
            else if (k == "--json") a.json = val();
            else if (k == "--jobs") a.jobs = static_cast<unsigned>(std::max(1, std::atoi(val().c_str())));
            else if (k == "--tracks") {
                while (i + 1 < argc && argv[i + 1][0] != '-') a.tracks.push_back(argv[++i]);
            } else return usage(argv[0]);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 2;
        }
    }
    if (a.harness.empty()) return usage(argv[0]);
    try {
        a.ffmpeg = gate::findFfmpeg(a.ffmpeg);
        const std::vector<std::string> stems = a.tracks.empty() ? completeReviews(a.corpus) : a.tracks;
        if (stems.empty()) throw std::runtime_error("no complete reviews");
        const std::string tmp = fs::temp_directory_path().string() + "/phase_study_" + std::to_string(getpid());
        fs::create_directories(tmp);
        std::vector<Track> ts(stems.size());
        for (size_t i = 0; i < stems.size(); i++) ts[i].stem = stems[i];
        const std::vector<std::string> errors = parallelFor(ts.size(), a.jobs, [&](size_t i) { runTrack(ts[i], a, tmp); });
        fs::remove_all(tmp);
        if (!errors.empty()) {
            for (const auto& e : errors) std::fprintf(stderr, "[STUDY FAIL] %s\n", e.c_str());
            return 1;
        }
        for (const Track& t : ts)
            for (size_t ri : {GATE, GATE_4F}) {
                const Cell& c = t.rows[ri];
                if (!std::isfinite(c.t2) || !std::isfinite(c.t3))
                    throw std::runtime_error(t.stem + " " + ROWS[ri].name + ": T2 or T3 isn't finite");
            }

        std::printf("4f host screen (plan 5.3f): %zu complete reviews, 60 fps, -50 dB, at the kick events' lag\n\n",
                    ts.size());
        std::printf("%-28s %-18s %7s %7s %7s %7s | %6s %6s %6s %7s %7s %6s\n", "track", "row", "T2", "T3", "PL_f",
                    "foldPL", "events", "corr", "w", "|off|ms", "|c|ms", "gain");
        Value tracksJ = Value::object();
        for (const Track& t : ts) {
            Value tj = Value::object();
            for (size_t ri = 0; ri < ROWS.size(); ri++) {
                const Cell& c = t.rows[ri];
                const double pl = c.pl.micro[0].PL, fpl = c.hasFold ? c.foldPl.micro[0].PL : NAN;
                std::printf("%-28s %-18s %7.4f %7.4f %7.4f %7.4f | %6.0f %6.0f %6.3f %7.2f %7.2f %6.4f\n",
                            ri == 0 ? t.stem.c_str() : "", ROWS[ri].name, c.t2, c.t3, pl, fpl, c.mech.events,
                            c.mech.corrected, c.mech.meanW, c.mech.meanOff, c.mech.meanCorr, c.mech.meanGain);
                Value cj = Value::object();
                cj.set("T2", num(c.t2));
                cj.set("T2_windows", Value::integer(c.t2Windows));
                cj.set("T3", num(c.t3));
                cj.set("PL_f", num(pl));
                cj.set("PL_u", num(c.pl.micro[1].PL));
                cj.set("F_f", num(c.pl.micro[0].F));
                cj.set("F0_f", num(c.pl.micro[0].F0));
                if (c.hasFold) cj.set("fold_PL_f", num(fpl));
                cj.set("events", num(c.mech.events));
                cj.set("corrected", num(c.mech.corrected));
                cj.set("mean_w", num(c.mech.meanW));
                cj.set("mean_abs_off_ms", num(c.mech.meanOff));
                cj.set("mean_abs_corr_ms", num(c.mech.meanCorr));
                cj.set("mean_fold_gain", num(c.mech.meanGain));
                tj.set(ROWS[ri].name, cj);
            }
            tracksJ.set(t.stem, tj);
        }

        struct Test {
            std::string name;
            Summary s;
            bool pl;
        };
        std::vector<Test> prim = {
            {"T2: K_gate +4f - K_gate", pairScalar(ts, GATE_4F, GATE, &Cell::t2), false},
            {"T3: K_gate +4f - K_gate", pairScalar(ts, GATE_4F, GATE, &Cell::t3), false},
            {"PL_f: K_gate +4f - K_gate", pairPl(ts, GATE_4F, GATE, false), true},
            {"PL_f: K_q +4f - K_q", pairPl(ts, Q_4F, Q, false), true},
            {"PL_f: K_mem b=0 +4f - K_mem b=0", pairPl(ts, MEM_4F, MEM, false), true},
        };
        std::vector<double> ps;
        for (const Test& x : prim) ps.push_back(x.s.p);
        const std::vector<double> hq = pls::holm(ps);
        std::printf("\nPRIMARY (Holm over the five; a PL row passes at mean >= %+.2f, CI low > 0, Holm p <= %.2f; T2/T3 at "
                    "mean > 0, CI low > 0, Holm p <= %.2f; lost at CI high < 0)\n", PL_BAR, ALPHA, ALPHA);
        Value primJ = Value::object();
        bool plPass = false, phaseLost = false;
        for (size_t k = 0; k < prim.size(); k++) {
            const Summary& s = prim[k].s;
            const bool pass = (prim[k].pl ? s.mean >= PL_BAR : s.mean > 0) && s.lo > 0 && hq[k] <= ALPHA;
            const bool lost = s.hi < 0;
            if (prim[k].pl) plPass = plPass || pass;
            else phaseLost = phaseLost || lost;
            std::printf("  %-34s %s, Holm p %s: %s\n", prim[k].name.c_str(), summaryLine(s).c_str(), pls::f3(hq[k]).c_str(),
                        pass ? "PASSES" : (lost ? "LOST" : "not met"));
            Value r = summaryJson(s);
            r.set("holm_p", num(hq[k]));
            r.set("passes", Value(pass));
            r.set("lost", Value(lost));
            primJ.set(prim[k].name, r);
        }

        std::vector<Test> sec = {
            {"T2: events - K_gate", pairScalar(ts, EVENTS, GATE, &Cell::t2), false},
            {"T3: events - K_gate", pairScalar(ts, EVENTS, GATE, &Cell::t3), false},
            {"PL_f: events - K_gate", pairPl(ts, EVENTS, GATE, false), true},
            {"PL_f: K_gate +4f - events", pairPl(ts, GATE_4F, EVENTS, false), true},
            {"fold PL_f: K_gate +4f - K_gate", pairPl(ts, GATE_4F, GATE, true), true},
            {"fold PL_f: events - K_gate", pairPl(ts, EVENTS, GATE, true), true},
        };
        std::vector<double> sp;
        for (const Test& x : sec) sp.push_back(x.s.p);
        const std::vector<double> sq = pls::bh(sp);
        std::printf("\nSECONDARY (Benjamini-Hochberg over the six, none decides)\n");
        Value secJ = Value::object();
        for (size_t k = 0; k < sec.size(); k++) {
            sec[k].s.q = sq[k];
            std::printf("  %-34s %s, BH q %s\n", sec[k].name.c_str(), summaryLine(sec[k].s).c_str(), pls::f3(sq[k]).c_str());
            secJ.set(sec[k].name, summaryJson(sec[k].s));
        }

        std::printf("\nMECHANISM (means over tracks)\n");
        for (size_t ri = 0; ri < ROWS.size(); ri += 1) {
            if (ri == Q || ri == Q_4F || ri == MEM || ri == MEM_4F) continue;   // the same phase as K_gate's rows
            double ev = 0, co = 0, w = 0, off = 0, corr = 0, g = 0;
            for (const Track& t : ts) {
                const Mech& m = t.rows[ri].mech;
                ev += m.events;
                co += m.corrected;
                w += m.meanW;
                off += m.meanOff;
                corr += m.meanCorr;
                g += m.meanGain;
            }
            const double n = static_cast<double>(ts.size());
            std::printf("  %-18s (%s) kick events %.0f, corrected %.0f, mean w %.3f, |offset| %.2f ms, |correction| %.2f "
                        "ms, fold gain %.4f\n", ROWS[ri].name, PHASE_NAMES[ROWS[ri].phase], ev / n, co / n, w / n,
                        off / n, corr / n, g / n);
        }
        const char* verdict = plPass && !phaseLost ? "a PL row passes with no phase loss: build 4f's chip setting, a box job on both chips decides"
                              : plPass            ? "a PL row passes but T2 or T3 is lost: judged on the mechanism per track"
                                                  : "no PL row passes: judged on the mechanism per track (plan 6), nothing retired";
        std::printf("\nVERDICT: %s\n", verdict);

        if (!a.json.empty()) {
            Value out = Value::object();
            out.set("primary", primJ);
            out.set("secondary", secJ);
            out.set("tracks", tracksJ);
            out.set("verdict", Value(verdict));
            std::FILE* f = std::fopen(a.json.c_str(), "w");
            if (!f) throw std::runtime_error("cannot write " + a.json);
            const std::string s = bs::json::dump(out);
            std::fwrite(s.data(), 1, s.size(), f);
            std::fclose(f);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[STUDY FAIL] %s\n", e.what());
        return 1;
    }
}
