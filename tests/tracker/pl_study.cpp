// Plan 5.3's host screen (docs/COUPLED_RHYTHM_PLAN_2026_12.md, "§5.3 as designed", its decision rule set before any
// number): the pattern lock signal's memory combination, K_mem, against the chips' rule, K_gate, on every complete
// review of corpus/edm, scored by the corpus's C++ pattern lock score (blinky-corpus cpp/blinky_scoring/
// pattern_lock_score.h: load_truth, score_cycles; plan 4.26). A study, not a CI gate (CLAUDE.md, "C++ Only for Audio
// Logic and Studies").
//
// Per track: the audio decoded once at -50 dB (the device's level, run_tracker_eval's), the harness (60 fps, loop
// jitter 0.25, seed 1: the corpus gate's) run once per row with --pl-record (and --pl-mem-dump for K_mem):
//   K_gate          the reference, the chips' rule (--pl-variant=K_gate)
//   K_mem b=7       the primary: F + S3, IDyOM's bias (--pl-variant=K_mem --pl-mem-bias=7)
//   K_mem b=0, b=2, b=16, and b=7 +T (--pl-mem-templates=1): the secondary rows
// Each record becomes a cycle on the labels' clock (tests/tracker/pl_cycles.h: start (frame - back) / 62.5 s less the
// kick events' known lag 0.0217 s, bin j at j / len of the period; K_snare's precedent, plan 4.27), scored from the
// warm-up (10 s) to the run's end on the labels' clock (its spectral frames / 62.5 s less the lag), at h = 1 against the
// exact rot-16ths chance level: chip_pattern_lock.score_run's span with no seek. Every row's cycle calls must be
// K_gate's (frame, start, period and the fold's bins: the variant changes only its own outputs, plan 4.27's L4).
//
// Reported per track and row: PL (reading f, u beside it), F, F0, the lock share, the re-lock time after each
// boundary and PL in the 15 s after it, and for K_mem the share of cycles each memory carried more than half the weight.
// The decision rule, exactly as plan 5.3 states it (tests/tracker/study_stats.h):
//   PRIMARY    K_mem b=7 - K_gate, PL_f per track on the windows both score (pair_micro): the mean, a paired bootstrap
//              95% CI (10 000 resamples, seeded), the tracks won and lost. The bar (K_soft's): mean >= +0.03 and the
//              CI's lower end > 0. A mean inside the noise is not a shelve by itself.
//   SECONDARY  Benjamini-Hochberg over b=0, b=2, b=16, +T (per track, against K_gate) and the relock row (K_mem b=7 -
//              K_gate, PL_f in the 15 s after each label break, the unit the break, as plan 4b's): each a paired
//              two-sided sign-flip p, exact up to 22 units, else 100 000 seeded draws (the method is printed); the
//              memory shares are reported beside. None decides.
// Fails (exit 1, no verdict) on a harness crash or violation, an empty or malformed record, a track whose truth fails
// to load, a row whose cycles aren't K_gate's, or a primary PL that isn't finite.
//
//   g++ -std=c++17 -O2 -pthread -I<corpus>/cpp -Iblinky-things -Itests/tracker tests/tracker/pl_study.cpp
//     -o build/pl_study
//   build/pl_study --harness build/tracker_harness [--corpus corpus/edm] [--tracks a b ...] [--jobs N]
//     [--ffmpeg PATH] [--json out.json]
//
// (track, row) runs go --jobs at a time (default: the CPU count); output in track order.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <fstream>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "audio/PatternLockSignal.h"
#include "blinky_scoring/pattern_lock_score.h"
#include "gate_io.h"
#include "pl_cycles.h"
#include "study_stats.h"

namespace {

namespace fs = std::filesystem;
namespace bs = blinky_scoring;
using bs::json::Value;

constexpr double DEVICE_LEVEL_DB = -50.0;   // run_tracker_eval.DEVICE_LEVEL_DB
constexpr const char* JITTER = "0.25";      // run_tracker_eval's --jitter default
constexpr const char* LOOP_SEED = "1";      // and --seed
constexpr double BAR_MEAN = 0.03;           // plan 5.3 (K_soft's bar, plan 9, 2026-12-14)
constexpr double MOVE = 0.02;               // plan 6: tracks that rose and fell by more than 0.02, beside the counts
constexpr double ALPHA = 0.05;

struct RowDef {
    const char* name;
    int variant;
    std::vector<std::string> args;
    bool mem;
};

const std::vector<RowDef>& rows() {
    static const std::vector<RowDef> r = {
        {"K_gate", PatternLockSignal::K_GATE, {"--pl-variant=K_gate"}, false},
        {"K_mem b=7", PatternLockSignal::K_MEM, {"--pl-variant=K_mem", "--pl-mem-bias=7"}, true},
        {"K_mem b=0", PatternLockSignal::K_MEM, {"--pl-variant=K_mem", "--pl-mem-bias=0"}, true},
        {"K_mem b=2", PatternLockSignal::K_MEM, {"--pl-variant=K_mem", "--pl-mem-bias=2"}, true},
        {"K_mem b=16", PatternLockSignal::K_MEM, {"--pl-variant=K_mem", "--pl-mem-bias=16"}, true},
        {"K_mem b=7 +T", PatternLockSignal::K_MEM, {"--pl-variant=K_mem", "--pl-mem-bias=7", "--pl-mem-templates=1"},
         true},
    };
    return r;
}
constexpr size_t GATE = 0, PRIMARY = 1;
const char* const MEM_NAMES[3] = {"F", "S3", "T"};

struct Args {
    std::string harness, ffmpeg, corpus = "corpus/edm", json;
    std::vector<std::string> tracks;
    double fps = 60.0, levelDb = DEVICE_LEVEL_DB;
    unsigned jobs = std::max(1u, std::thread::hardware_concurrency());
};

struct Track {
    std::string stem, pcm;
    double endA = 0;   // the run's length, frame clock (s)
    std::optional<bs::Truth> truth;
    double decodeS = 0;
};

struct Row {
    std::vector<plc::Record> recs;
    std::vector<plc::MemLine> mem;
    bs::RunScore rs;
    bs::PatternLock pl;
    std::vector<double> starts, bt;
    double end = 0;
    long long memCycles = 0, memNone = 0, memCarried[3] = {0, 0, 0};
    double harnessS = 0, scoreS = 0;
};

double seconds(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// Runs fn(i) for i in [0, n) on `jobs` threads; every failure is kept (item, message), none stops the others.
std::vector<std::string> parallelFor(size_t n, unsigned jobs, const std::function<void(size_t)>& fn,
                                     const std::function<std::string(size_t)>& name) {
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
                    errors.push_back(name(i) + ": " + e.what());
                }
            }
        });
    for (auto& t : pool) t.join();
    std::sort(errors.begin(), errors.end());
    return errors;
}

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

void prepareTrack(Track& t, const Args& a, const std::string& ffmpeg, const std::string& tmp) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::string mp3 = a.corpus + "/" + t.stem + ".mp3";
    if (!fs::exists(mp3)) throw std::runtime_error("no audio " + mp3);
    fs::create_directories(tmp + "/" + t.stem);
    t.pcm = tmp + "/" + t.stem + "/in.pcm";
    gate::decodeTrack(ffmpeg, mp3, t.pcm, a.levelDb);
    t.endA = plc::runSeconds(static_cast<long long>(fs::file_size(t.pcm)));
    t.truth = bs::load_truth(a.corpus, t.stem, t.endA);   // throws unless a complete review
    if (t.truth->anchors.t.empty()) throw std::runtime_error("a complete review with no anchors");
    t.decodeS = seconds(t0);
}

void runRow(const Track& t, size_t ri, Row& out, const Args& a, const std::string& tmp) {
    const RowDef& def = rows()[ri];
    const std::string base = tmp + "/" + t.stem + "/row" + std::to_string(ri);
    const std::string rec = base + ".plr", mem = base + ".mem", csv = base + ".csv";
    char fps[32];
    std::snprintf(fps, sizeof fps, "%g", a.fps);
    std::vector<std::string> argv = {a.harness, t.pcm, csv, fps, JITTER, LOOP_SEED};
    argv.insert(argv.end(), def.args.begin(), def.args.end());
    argv.push_back("--pl-record=" + rec);
    if (def.mem) argv.push_back("--pl-mem-dump=" + mem);
    auto t0 = std::chrono::steady_clock::now();
    const gate::Run h = gate::run(argv, base + ".harness");
    out.harnessS = seconds(t0);
    if (h.exitCode != 0)
        throw std::runtime_error(std::string(def.name) + ": harness exit " + std::to_string(h.exitCode) + ": " +
                                 h.err.substr(0, 2000));
    t0 = std::chrono::steady_clock::now();
    out.recs = plc::readRecords(rec, def.variant);
    const long long frames = std::llround(t.endA * plc::FRAMES_PER_S);
    if (out.recs.back().frame > frames)
        throw std::runtime_error(std::string(def.name) + ": a report at frame " + std::to_string(out.recs.back().frame) +
                                 " after the run's " + std::to_string(frames) + " frames");
    if (def.mem) out.mem = plc::readMemDump(mem, out.recs);

    // score_cycles' composition, as chip_pattern_lock.score_run (no seek): from the warm-up to the run's end
    const bs::Truth& tr = *t.truth;
    const auto cyc = plc::placeCycles(out.recs, plc::KICK_EVENT_S);
    const double tFrom = bs::PL_WARMUP_S;
    out.end = t.endA - plc::KICK_EVENT_S;
    out.rs = bs::score_cycles(cyc, tr, tFrom, out.end);
    if (out.rs.error) throw std::runtime_error(std::string(def.name) + ": " + *out.rs.error);
    // the same call kept whole, for the pairings (pair_micro) and the windows after each boundary
    for (double w : bs::span_window_starts(out.end))
        if (w >= tFrom) out.starts.push_back(w);
    for (const auto& b : tr.bnd)
        if (b.t >= tFrom) out.bt.push_back(b.t);
    std::sort(out.bt.begin(), out.bt.end());
    const std::vector<double>* dc = tr.minor.empty() ? nullptr : &tr.minor;
    out.pl = bs::pattern_lock(cyc, tr.anchors.t, out.bt, out.starts, out.end, 1, {}, nullptr, std::nullopt,
                              bs::TAU_CAP_S, dc, nullptr, tr.q);
    for (int r = 0; r < 2; r++) {
        const double x = out.pl.micro[r].PL, y = out.rs.PL[r];
        if (!(x == y || (std::isnan(x) && std::isnan(y))))
            throw std::runtime_error(std::string(def.name) + ": the kept score's PL " + std::to_string(x) +
                                     " isn't score_cycles' " + std::to_string(y));
    }
    if (def.mem)
        for (size_t i = 0; i < out.recs.size(); i++) {
            if (cyc[i].start < tFrom || cyc[i].start >= out.end) continue;
            out.memCycles++;
            out.memNone += out.mem[i].memories == 0 ? 1 : 0;
            for (int k = 0; k < 3; k++) out.memCarried[k] += plc::carried(out.mem[i], k) ? 1 : 0;
        }
    out.scoreS = seconds(t0);
    // the harness's rows are not read: only the records
    fs::remove(csv);
}

// Every row's cycle calls are K_gate's: the variant changes only the signal's bins and lock (plan 4.27, L4).
void checkSameCycles(const std::vector<Row>& r) {
    const auto& g = r[GATE].recs;
    for (size_t ri = 1; ri < r.size(); ri++) {
        const auto& x = r[ri].recs;
        if (x.size() != g.size())
            throw std::runtime_error(std::string(rows()[ri].name) + ": " + std::to_string(x.size()) +
                                     " cycle records against K_gate's " + std::to_string(g.size()));
        for (size_t i = 0; i < g.size(); i++)
            if (x[i].frame != g[i].frame || x[i].backQ != g[i].backQ || x[i].pQ != g[i].pQ ||
                x[i].foldLen != g[i].foldLen || x[i].foldBins != g[i].foldBins || x[i].foldLock != g[i].foldLock)
                throw std::runtime_error(std::string(rows()[ri].name) + ": cycle " + std::to_string(i + 1) +
                                         " isn't K_gate's (the variant moved a cycle call or the fold)");
    }
}

Value num(double x, int digits = 6) {
    if (!std::isfinite(x)) return Value();
    return Value::number(bs::json::py_round(x, digits));
}

std::string f3(double x) {
    if (!std::isfinite(x)) return "    -  ";
    char b[32];
    std::snprintf(b, sizeof b, "%+.3f", x);
    return b;
}

std::string u3(double x) {
    if (!std::isfinite(x)) return "  -  ";
    char b[32];
    std::snprintf(b, sizeof b, "%.3f", x);
    return b;
}

double share(long long a, long long b) { return b > 0 ? static_cast<double>(a) / static_cast<double>(b) : NAN; }

struct Summary {
    int n = 0;
    double mean = NAN, lo = NAN, hi = NAN, p = NAN, q = NAN;
    std::string method;
    int won = 0, lost = 0, won2 = 0, lost2 = 0;
};

Summary summarize(const std::vector<double>& a, const std::vector<double>& b) {
    Summary s;
    s.n = static_cast<int>(a.size());
    if (a.empty()) return s;
    std::vector<double> d;
    for (size_t i = 0; i < a.size(); i++) d.push_back(a[i] - b[i]);
    s.mean = pls::mean(d);
    const auto ci = pls::pairedBootstrapCI(a, b);
    s.lo = ci.first;
    s.hi = ci.second;
    const auto sf = pls::signFlipP(d);
    s.p = sf.p;
    s.method = sf.method;
    std::tie(s.won, s.lost) = pls::winsLosses(d);
    std::tie(s.won2, s.lost2) = pls::winsLosses(d, MOVE);
    return s;
}

Value summaryJson(const Summary& s) {
    Value o = Value::object();
    o.set("n", Value::integer(s.n));
    o.set("mean", num(s.mean));
    o.set("ci95", Value::array({num(s.lo), num(s.hi)}));
    o.set("p_sign_flip_two_sided", num(s.p, 6));
    o.set("p_method", Value(s.method));
    if (std::isfinite(s.q)) o.set("bh_q", num(s.q, 6));
    o.set("won", Value::integer(s.won));
    o.set("lost", Value::integer(s.lost));
    o.set("won_by_more_than_0_02", Value::integer(s.won2));
    o.set("lost_by_more_than_0_02", Value::integer(s.lost2));
    return o;
}

std::string summaryLine(const Summary& s) {
    char b[400];
    std::snprintf(b, sizeof b, "n %d, mean %s, 95%% CI [%s, %s], won %d lost %d (by > 0.02: won %d lost %d), p %.4f (%s)",
                  s.n, f3(s.mean).c_str(), f3(s.lo).c_str(), f3(s.hi).c_str(), s.won, s.lost, s.won2, s.lost2, s.p,
                  s.method.c_str());
    return b;
}

int usage(const char* argv0) {
    std::fprintf(stderr,
                 "usage: %s --harness PATH [--corpus DIR] [--tracks STEM ...] [--jobs N] [--ffmpeg PATH] "
                 "[--json PATH] [--fps F] [--level-db DB]\n",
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
            else if (k == "--ffmpeg") a.ffmpeg = val();
            else if (k == "--corpus") a.corpus = val();
            else if (k == "--json") a.json = val();
            else if (k == "--fps") a.fps = std::stod(val());
            else if (k == "--level-db") a.levelDb = std::stod(val());
            else if (k == "--jobs") a.jobs = static_cast<unsigned>(std::max(1, std::stoi(val())));
            else if (k == "--tracks") {
                while (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) a.tracks.push_back(argv[++i]);
            } else return usage(argv[0]);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
            return usage(argv[0]);
        }
    }
    if (a.harness.empty()) return usage(argv[0]);
    const auto tStart = std::chrono::steady_clock::now();

    std::string ffmpeg;
    std::vector<std::string> stems;
    try {
        ffmpeg = gate::findFfmpeg(a.ffmpeg);
        stems = a.tracks.empty() ? completeReviews(a.corpus) : a.tracks;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
    if (stems.empty()) {
        std::fprintf(stderr, "ERROR: no complete review in %s\n", a.corpus.c_str());
        return 1;
    }
    const char* tmpEnv = std::getenv("TMPDIR");
    std::string tmpl = std::string(tmpEnv && *tmpEnv ? tmpEnv : "/tmp") + "/pl_study.XXXXXX";
    if (!mkdtemp(tmpl.data())) {
        std::perror("mkdtemp");
        return 1;
    }
    const std::string tmp = tmpl;
    const size_t nR = rows().size();

    std::vector<Track> tracks(stems.size());
    for (size_t i = 0; i < stems.size(); i++) tracks[i].stem = stems[i];
    std::vector<std::string> errors = parallelFor(
        tracks.size(), a.jobs, [&](size_t i) { prepareTrack(tracks[i], a, ffmpeg, tmp); },
        [&](size_t i) { return tracks[i].stem; });
    std::vector<std::vector<Row>> res(tracks.size(), std::vector<Row>(nR));
    if (errors.empty()) {
        errors = parallelFor(
            tracks.size() * nR, a.jobs, [&](size_t k) { runRow(tracks[k / nR], k % nR, res[k / nR][k % nR], a, tmp); },
            [&](size_t k) { return tracks[k / nR].stem; });
    }
    if (errors.empty())
        for (size_t i = 0; i < tracks.size(); i++) {
            try {
                checkSameCycles(res[i]);
            } catch (const std::exception& e) {
                errors.push_back(tracks[i].stem + ": " + e.what());
            }
        }
    fs::remove_all(tmp);
    if (!errors.empty()) {
        for (const auto& e : errors) std::fprintf(stderr, "ERROR %s\n", e.c_str());
        std::fprintf(stderr, "[STUDY FAIL] %zu error(s): no verdict\n", errors.size());
        return 1;
    }

    // ---- per track: deltas against K_gate on the windows both score, and the 15 s after each boundary ----
    struct Break {
        size_t track;
        double t;
        int windows;
        std::vector<double> pl15f, pl15u;   // per row (K_gate's own at GATE)
        std::vector<std::optional<bs::RelockRow>> relock;
        std::vector<std::string> sources;
    };
    std::vector<std::vector<bs::PairMicro>> pm(tracks.size(), std::vector<bs::PairMicro>(nR));
    std::vector<Break> breaks;
    for (size_t i = 0; i < tracks.size(); i++) {
        const auto& g = res[i][GATE];
        for (size_t ri = 0; ri < nR; ri++) {
            pm[i][ri] = bs::pair_micro(res[i][ri].pl, g.pl);
            if (ri != PRIMARY) continue;
            if (!std::isfinite(pm[i][ri].a_f) || !std::isfinite(pm[i][ri].b_f)) {
                std::fprintf(stderr, "ERROR %s: the primary PL isn't finite (K_mem %g, K_gate %g)\n",
                             tracks[i].stem.c_str(), pm[i][ri].a_f, pm[i][ri].b_f);
                return 1;
            }
        }
        std::vector<std::pair<double, std::vector<std::string>>> src;
        for (const auto& b : tracks[i].truth->bnd)
            if (b.t >= bs::PL_WARMUP_S) src.push_back({b.t, b.sources});
        std::sort(src.begin(), src.end());
        if (src.size() != g.bt.size()) {
            std::fprintf(stderr, "ERROR %s: %zu boundaries against the score's %zu\n", tracks[i].stem.c_str(),
                         src.size(), g.bt.size());
            return 1;
        }
        for (size_t k = 0; k < g.bt.size(); k++) {
            Break br;
            br.track = i;
            br.t = g.bt[k];
            br.sources = src[k].second;
            const auto mask = plc::afterMask(g.starts, br.t);
            br.windows = 0;
            for (size_t w = 0; w < mask.size(); w++) br.windows += mask[w] && g.pl.real.scored[w] ? 1 : 0;
            for (size_t ri = 0; ri < nR; ri++) {
                const auto m = bs::pair_micro(res[i][ri].pl, g.pl, &mask);
                br.pl15f.push_back(m.a_f);
                br.pl15u.push_back(m.a_u);
                const auto& rl = res[i][ri].rs.relock;
                br.relock.push_back(k < rl.size() ? rl[k] : std::nullopt);
            }
            breaks.push_back(br);
        }
    }

    // ---- the decision rule ----
    std::vector<Summary> rowF(nR), rowU(nR);
    for (size_t ri = 1; ri < nR; ri++) {
        std::vector<double> af, bf, au, bu;
        for (size_t i = 0; i < tracks.size(); i++) {
            const auto& m = pm[i][ri];
            if (!std::isfinite(m.a_f) || !std::isfinite(m.b_f)) {
                std::fprintf(stderr, "ERROR %s: %s's PL_f isn't finite\n", tracks[i].stem.c_str(), rows()[ri].name);
                return 1;
            }
            af.push_back(m.a_f);
            bf.push_back(m.b_f);
            if (std::isfinite(m.a_u) && std::isfinite(m.b_u)) {
                au.push_back(m.a_u);
                bu.push_back(m.b_u);
            }
        }
        rowF[ri] = summarize(af, bf);
        rowU[ri] = summarize(au, bu);
    }
    std::vector<double> ra, rb;
    int breaksUnscored = 0;
    for (const auto& br : breaks) {
        if (std::isfinite(br.pl15f[PRIMARY]) && std::isfinite(br.pl15f[GATE])) {
            ra.push_back(br.pl15f[PRIMARY]);
            rb.push_back(br.pl15f[GATE]);
        } else {
            breaksUnscored++;
        }
    }
    Summary relock = summarize(ra, rb);
    // BH over the secondary rows: b=0, b=2, b=16, +T, relock
    std::vector<double> ps;
    for (size_t ri = 2; ri < nR; ri++) ps.push_back(rowF[ri].p);
    ps.push_back(relock.n ? relock.p : NAN);
    const auto qs = pls::bh(ps);
    for (size_t ri = 2; ri < nR; ri++) rowF[ri].q = qs[ri - 2];
    relock.q = qs.back();

    // ---- print ----
    std::printf("PLAN 5.3 HOST SCREEN: K_mem against K_gate (the chips' rule), %zu complete reviews, %g fps, %g dB, "
                "the lock signal at the kick events' known lag %.4f s, scored from %.0f s to the run's end at h = 1 on "
                "the exact rot-16ths chance level\n\n",
                tracks.size(), a.fps, a.levelDb, plc::KICK_EVENT_S, bs::PL_WARMUP_S);
    std::printf("PER TRACK: PL_f (PL_u), and each row minus K_gate (PL_f, the windows both score)\n");
    std::printf("%-30s %15s %15s", "track", "K_gate", "K_mem b=7");
    for (size_t ri = 1; ri < nR; ri++) std::printf(" %13s", (std::string("d ") + (rows()[ri].name + 6)).c_str());
    std::printf("\n");
    for (size_t i = 0; i < tracks.size(); i++) {
        const auto& g = res[i][GATE].rs;
        const auto& p = res[i][PRIMARY].rs;
        std::printf("%-30s %7s (%s) %7s (%s)", tracks[i].stem.c_str(), f3(g.PL[0]).c_str(), u3(g.PL[1]).c_str(),
                    f3(p.PL[0]).c_str(), u3(p.PL[1]).c_str());
        for (size_t ri = 1; ri < nR; ri++) std::printf(" %13s", f3(pm[i][ri].a_f - pm[i][ri].b_f).c_str());
        std::printf("\n");
    }
    std::printf("\nPER TRACK: F_f and F0_f (K_gate / K_mem b=7), lock share (K_gate / K_mem b=7), cycles, boundaries, "
                "and the share of K_mem b=7's cycles each memory carried more than half the weight (none: no memory)\n");
    std::printf("%-30s %13s %13s %13s %6s %4s %6s %6s %6s %6s\n", "track", "F_f", "F0_f", "lock share", "cycles", "bnd",
                ">F", ">S3", ">T", "none");
    for (size_t i = 0; i < tracks.size(); i++) {
        const auto& g = res[i][GATE];
        const auto& p = res[i][PRIMARY];
        std::printf("%-30s %6s/%6s %6s/%6s %6s/%6s %6lld %4zu %6s %6s %6s %6s\n", tracks[i].stem.c_str(),
                    u3(g.rs.F[0]).c_str(), u3(p.rs.F[0]).c_str(), u3(g.rs.F0[0]).c_str(), u3(p.rs.F0[0]).c_str(),
                    u3(share(g.rs.lock_share.first, g.rs.lock_share.second)).c_str(),
                    u3(share(p.rs.lock_share.first, p.rs.lock_share.second)).c_str(), p.rs.cycles, g.bt.size(),
                    u3(share(p.memCarried[0], p.memCycles)).c_str(), u3(share(p.memCarried[1], p.memCycles)).c_str(),
                    u3(share(p.memCarried[2], p.memCycles)).c_str(), u3(share(p.memNone, p.memCycles)).c_str());
    }
    std::printf("\nPER BOUNDARY: PL_f in the 15 s after it (K_gate, K_mem b=7, their difference) and the re-lock time "
                "tau (s; * capped, not locked)\n");
    for (const auto& br : breaks) {
        auto tau = [&](size_t ri) {
            const auto& r = br.relock[ri];
            if (!r) return std::string("   -  ");
            char b[32];
            std::snprintf(b, sizeof b, "%5.1f%s", r->tau, r->locked ? " " : "*");
            return std::string(b);
        };
        std::string src;
        for (const auto& s : br.sources) src += (src.empty() ? "" : "+") + s;
        std::printf("  %-30s t %7.2f (%s) windows %2d  PL15 %s %s d %s  tau %s %s\n", tracks[br.track].stem.c_str(),
                    br.t, src.c_str(), br.windows, f3(br.pl15f[GATE]).c_str(), f3(br.pl15f[PRIMARY]).c_str(),
                    f3(br.pl15f[PRIMARY] - br.pl15f[GATE]).c_str(), tau(GATE).c_str(), tau(PRIMARY).c_str());
    }
    if (breaks.empty()) std::printf("  (no boundary after the warm-up)\n");

    const Summary& pr = rowF[PRIMARY];
    std::printf("\nPRIMARY  K_mem b=7 - K_gate, PL_f: %s\n", summaryLine(pr).c_str());
    std::printf("         (PL_u beside it: %s)\n", summaryLine(rowU[PRIMARY]).c_str());
    const bool clears = pr.mean >= BAR_MEAN && pr.lo > 0;
    std::printf("BAR      mean >= +%.2f and the CI's lower end > 0: ", BAR_MEAN);
    if (clears) {
        std::printf("CLEARS (mean %s, lower %s): K_mem goes to both chips, which decide\n", f3(pr.mean).c_str(),
                    f3(pr.lo).c_str());
    } else {
        std::printf("NOT MET (mean %s, lower %s)", f3(pr.mean).c_str(), f3(pr.lo).c_str());
        if (pr.lo <= 0 && pr.hi >= 0)
            std::printf(": the CI spans 0, inside the noise; not a shelve by itself: judge the mechanism per track "
                        "(which memory carried the weight, where the lock was lost) before any call");
        std::printf("\n");
    }
    std::printf("SECONDARY (Benjamini-Hochberg over the %zu rows; reported, none decides)\n", ps.size());
    for (size_t ri = 2; ri < nR; ri++)
        std::printf("  %-28s %s, BH q %.4f%s\n", (std::string(rows()[ri].name) + " - K_gate").c_str(),
                    summaryLine(rowF[ri]).c_str(), rowF[ri].q, rowF[ri].q <= ALPHA ? " (q <= 0.05)" : "");
    if (relock.n)
        std::printf("  %-28s %s, BH q %.4f%s (unit: the boundary; %d without a scored window left out)\n",
                    "relock PL15 b=7 - K_gate", summaryLine(relock).c_str(), relock.q,
                    relock.q <= ALPHA ? " (q <= 0.05)" : "", breaksUnscored);
    else
        std::printf("  %-28s no boundary scored (%d without a scored window)\n", "relock PL15 b=7 - K_gate",
                    breaksUnscored);
    std::printf("  memory shares (mean over tracks of the share of cycles from the warm-up each memory carried more than "
                "half the weight):\n");
    std::vector<std::array<double, 4>> memMean(nR, {NAN, NAN, NAN, NAN});
    for (size_t ri = 1; ri < nR; ri++) {
        std::array<double, 4> s{0, 0, 0, 0};
        int n = 0;
        for (size_t i = 0; i < tracks.size(); i++) {
            const auto& r = res[i][ri];
            if (r.memCycles == 0) continue;
            for (int k = 0; k < 3; k++) s[k] += share(r.memCarried[k], r.memCycles);
            s[3] += share(r.memNone, r.memCycles);
            n++;
        }
        for (auto& v : s) v = n ? v / n : NAN;
        memMean[ri] = s;
        std::printf("    %-14s F %s  S3 %s  T %s  none %s\n", rows()[ri].name, u3(s[0]).c_str(), u3(s[1]).c_str(),
                    u3(s[2]).c_str(), u3(s[3]).c_str());
    }

    double harnessS = 0, scoreS = 0;
    std::printf("\nTIMING (s): per track, decode + the %zu rows' harness runs + scoring (summed over threads)\n", nR);
    for (size_t i = 0; i < tracks.size(); i++) {
        double h = 0, s = 0;
        for (const auto& r : res[i]) {
            h += r.harnessS;
            s += r.scoreS;
        }
        harnessS += h;
        scoreS += s;
        std::printf("  %-30s %5.1f s audio: decode %.1f, harness %.1f, scoring %.1f\n", tracks[i].stem.c_str(),
                    tracks[i].endA, tracks[i].decodeS, h, s);
    }
    std::printf("  total: harness %.1f, scoring %.1f; wall %.1f with %u jobs\n", harnessS, scoreS, seconds(tStart),
                a.jobs);

    if (!a.json.empty()) {
        Value o = Value::object();
        Value cfg = Value::object();
        cfg.set("corpus", Value(a.corpus));
        cfg.set("harness", Value(a.harness));
        cfg.set("fps", Value::number(a.fps));
        cfg.set("jitter", Value(JITTER));
        cfg.set("loop_seed", Value(LOOP_SEED));
        cfg.set("level_db", Value::number(a.levelDb));
        cfg.set("lag_s", Value::number(plc::KICK_EVENT_S));
        cfg.set("t_from_s", Value::number(bs::PL_WARMUP_S));
        cfg.set("after_break_s", Value::number(plc::AFTER_BREAK_S));
        cfg.set("bootstrap", Value("paired percentile, 10000 resamples, SplitMix64 seed 0"));
        cfg.set("bar", Value("mean >= +0.03 and the CI's lower end > 0"));
        Value rl = Value::array();
        for (const auto& r : rows()) {
            Value d = Value::object();
            d.set("name", Value(r.name));
            Value args = Value::array();
            for (const auto& x : r.args) args.push_back(Value(x));
            d.set("args", args);
            rl.push_back(d);
        }
        cfg.set("rows", rl);
        o.set("config", cfg);
        Value tj = Value::array();
        for (size_t i = 0; i < tracks.size(); i++) {
            Value t = Value::object();
            t.set("track", Value(tracks[i].stem));
            t.set("run_s", Value::number(tracks[i].endA));
            t.set("anchors", Value::integer(static_cast<long long>(tracks[i].truth->anchors.t.size())));
            t.set("dontcare_source", Value(tracks[i].truth->minor_src));
            Value rr = Value::object();
            for (size_t ri = 0; ri < nR; ri++) {
                const auto& r = res[i][ri];
                Value x = r.rs.as_dict(false);
                x.set("records", Value::integer(static_cast<long long>(r.recs.size())));
                if (ri != GATE) {
                    Value d = Value::object();
                    d.set("f", num(pm[i][ri].a_f - pm[i][ri].b_f));
                    d.set("u", num(pm[i][ri].a_u - pm[i][ri].b_u));
                    x.set("minus_K_gate", d);
                }
                if (rows()[ri].mem) {
                    Value m = Value::object();
                    m.set("cycles", Value::integer(r.memCycles));
                    for (int k = 0; k < 3; k++) m.set(MEM_NAMES[k], num(share(r.memCarried[k], r.memCycles)));
                    m.set("none", num(share(r.memNone, r.memCycles)));
                    x.set("carried_over_half", m);
                }
                x.set("harness_s", num(r.harnessS, 2));
                x.set("score_s", num(r.scoreS, 2));
                rr.set(rows()[ri].name, x);
            }
            t.set("rows", rr);
            Value bj = Value::array();
            for (const auto& br : breaks) {
                if (br.track != i) continue;
                Value b = Value::object();
                b.set("t", Value::number(br.t));
                Value s = Value::array();
                for (const auto& x : br.sources) s.push_back(Value(x));
                b.set("sources", s);
                b.set("windows", Value::integer(br.windows));
                Value per = Value::object();
                for (size_t ri = 0; ri < nR; ri++) {
                    Value x = Value::object();
                    x.set("PL15_f", num(br.pl15f[ri]));
                    x.set("PL15_u", num(br.pl15u[ri]));
                    if (br.relock[ri]) {
                        x.set("tau", Value::number(br.relock[ri]->tau));
                        x.set("locked", Value(br.relock[ri]->locked));
                    }
                    per.set(rows()[ri].name, x);
                }
                b.set("rows", per);
                bj.push_back(b);
            }
            t.set("boundaries", bj);
            tj.push_back(t);
        }
        o.set("tracks", tj);
        Value v = Value::object();
        Value prim = summaryJson(pr);
        prim.set("clears_bar", Value(clears));
        prim.set("u", summaryJson(rowU[PRIMARY]));
        v.set("primary", prim);
        Value sec = Value::object();
        for (size_t ri = 2; ri < nR; ri++) {
            Value s = summaryJson(rowF[ri]);
            s.set("u", summaryJson(rowU[ri]));
            sec.set(rows()[ri].name, s);
        }
        Value rlj = summaryJson(relock);
        rlj.set("boundaries_unscored", Value::integer(breaksUnscored));
        sec.set("relock PL15 K_mem b=7", rlj);
        Value mj = Value::object();
        for (size_t ri = 1; ri < nR; ri++) {
            Value m = Value::object();
            for (int k = 0; k < 3; k++) m.set(MEM_NAMES[k], num(memMean[ri][k]));
            m.set("none", num(memMean[ri][3]));
            mj.set(rows()[ri].name, m);
        }
        sec.set("memory_shares_mean", mj);
        v.set("secondary", sec);
        o.set("verdict", v);
        std::ofstream f(a.json);
        f << bs::json::dump(o) << "\n";
        if (!f) {
            std::fprintf(stderr, "ERROR: can't write %s\n", a.json.c_str());
            return 1;
        }
        std::printf("\nJSON: %s\n", a.json.c_str());
    }
    return 0;
}
