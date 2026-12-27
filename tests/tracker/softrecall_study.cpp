// Part C's Design 2 host screen (docs/COUPLED_RHYTHM_PLAN_2026_12.md 5.3-D2, the decision rule set before any number):
// recall at the bar through soft evidence, the setting softrecall (--soft-recall=on) with each track's hit score
// refitted without it (hit_refit's held-out folds, --hit-refit=FOLDS/<stem>.txt), against the same variant off. A
// study, not a CI gate (CLAUDE.md, "C++ Only for Audio Logic and Studies").
//
// Rows (per track; the 18 complete reviews, 60 fps, loop jitter 0.25, seed 1, --pl-record):
//   K_gate        today, the chips' rule (--pl-variant=K_gate)
//   K_gate +D2    --soft-recall=on --hit-refit=FOLDS/<stem>.txt
//   K_soft        --pl-variant=K_soft
//   K_soft +D2
// Audio: clean (the mp3 at the device's level, -50 dB) or, with --pcm-dir, the chip's recording replayed
// (<stem>-<platform>.wav and its JSON; pcm_replay.h's clocks: the cycles moved to the track clock by the shift).
// Scoring (plan 4.26, the corpus's C++ pattern lock score): each record a cycle on the labels' clock (pl_cycles.h), from
// the warm-up (10 s) to the run's end, at h = 1, PL_f against the bar null (bar_cycles at the review's grid, the exact
// level; primary) and against the exact rot-16ths null (beside it). Each pair compared on the windows both score
// (pair_micro).
// The decision rule (plan 5.3-D2, as stated there; study_stats.h):
//   PRIMARY    K_gate +D2 - K_gate and K_soft +D2 - K_soft, PL_f (bar null) per track: the mean, the paired bootstrap
//              95% CI (10 000 seeded resamples), won and lost, the exact sign-flip p, Holm over the two. A row passes at
//              mean > 0, CI low > 0 and Holm p <= 0.05; one that passes goes to the chips.
//   SECONDARY  (Benjamini-Hochberg, none decides) the same two on the rot-16ths null; K_soft +D2 - K_gate.
//   IDENTITY   D2 changes no pick: each +D2 row's harness rows have their onset columns (pulse, onset) byte-identical to
//              its row without, so drum F is unchanged exactly with verifiervote 0; and every record's cycle call
//              (frame, start, period) is the row without's. A difference fails the study (exit 1).
// Reported per track: PL_f (both nulls) per row, the candidates decided and dropped by K_soft's store
// ([SOFT-RECALL] line), the fold's floor.
//
//   g++ -std=c++17 -O2 -pthread -DARDUINO_ARCH_NRF52 -I<corpus>/cpp -Iblinky-things -Itests/tracker
//     tests/tracker/softrecall_study.cpp -o build/softrecall_study
//   build/softrecall_study --harness build/tracker_harness --folds DIR [--corpus corpus/edm] [--tracks a b ...]
//     [--jobs N] [--ffmpeg PATH] [--pcm-dir DIR --chip PLATFORM] [--json out.json]

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "audio/PatternLockSignal.h"
#include "blinky_scoring/pattern_lock_score.h"
#include "gate_io.h"
#include "pcm_replay.h"
#include "pl_cycles.h"
#include "study_stats.h"

namespace {

namespace fs = std::filesystem;
namespace bs = blinky_scoring;
using bs::json::Value;

constexpr double DEVICE_LEVEL_DB = -50.0;
constexpr const char* FPS = "60";
constexpr const char* JITTER = "0.25";
constexpr const char* LOOP_SEED = "1";
constexpr double ALPHA = 0.05;

struct RowDef {
    const char* name;
    const char* variant;
    int variantId;
    bool d2;
    int base;   // the row without D2 (its own index when d2 is false)
};
const RowDef ROWS[] = {
    {"K_gate", "K_gate", PatternLockSignal::K_GATE, false, 0},
    {"K_gate +D2", "K_gate", PatternLockSignal::K_GATE, true, 0},
    {"K_soft", "K_soft", PatternLockSignal::K_SOFT, false, 2},
    {"K_soft +D2", "K_soft", PatternLockSignal::K_SOFT, true, 2},
};
constexpr size_t NR = sizeof(ROWS) / sizeof(ROWS[0]);

struct Args {
    std::string harness, corpus = "corpus/edm", folds, ffmpeg, pcmDir, chip, json;
    std::vector<std::string> tracks;
    unsigned jobs = std::max(1u, std::thread::hardware_concurrency());
};

struct Track {
    std::string stem, pcm;
    double endA = 0, shift = 0, trackS = 0, seek = 0;
    pcmr::Delay delay;
    long long lost = 0;
    std::optional<bs::Truth> truth;
    double floor = 1.0;
};

struct Row {
    std::vector<plc::Record> recs;
    std::string onsets;   // the rows' onset columns
    bs::PatternLock bar, rot;
    long long decided = -1, dropped = -1;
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

// The rows' 4th and 5th columns (c.pulse, c.onset: the emitted onsets), every line.
std::string onsetColumns(const std::string& csv) {
    std::string out;
    int col = 0;
    for (char ch : csv) {
        if (ch == '\n') {
            out.push_back('\n');
            col = 0;
        } else if (ch == ',') {
            if (col == 3) out.push_back(',');
            col++;
        } else if (col == 3 || col == 4) {
            out.push_back(ch);
        }
    }
    return out;
}

double foldFloor(const std::string& path) {
    const std::vector<std::string> lines = plc::readLines(path);
    for (const auto& l : lines)
        if (l.rfind("floor ", 0) == 0) return std::stod(l.substr(6));
    throw std::runtime_error(path + ": no floor");
}

void prepare(Track& t, const Args& a, const std::string& tmp) {
    const std::string dir = tmp + "/" + t.stem;
    fs::create_directories(dir);
    const std::string mp3 = a.corpus + "/" + t.stem + ".mp3";
    if (a.pcmDir.empty()) {
        t.pcm = dir + "/in.pcm";
        gate::decodeTrack(a.ffmpeg, mp3, t.pcm, DEVICE_LEVEL_DB);
        t.endA = plc::runSeconds(static_cast<long long>(fs::file_size(t.pcm)));
        t.trackS = t.endA;
    } else {
        const pcmr::Recording r = pcmr::prepareRecording(a.ffmpeg, mp3, a.pcmDir + "/" + t.stem + "-" + a.chip, dir);
        t.pcm = r.pcm;
        t.endA = plc::runSeconds(static_cast<long long>(fs::file_size(t.pcm)));
        t.trackS = r.trackS;
        t.seek = r.seekS;   // the shift once the chip's delays are resolved (resolveRig)
        t.delay = r.delay;
        t.lost = r.lost;
    }
    t.truth = bs::load_truth(a.corpus, t.stem, t.trackS);
    t.floor = foldFloor(a.folds + "/" + t.stem + ".txt");
}

void runRow(const Track& t, size_t ri, Row& out, const Args& a, const std::string& tmp) {
    const RowDef& d = ROWS[ri];
    const std::string base = tmp + "/" + t.stem + "/row" + std::to_string(ri);
    std::vector<std::string> argv = {a.harness, t.pcm, base + ".csv", FPS, JITTER, LOOP_SEED,
                                     std::string("--pl-variant=") + d.variant, "--pl-record=" + base + ".plr"};
    if (d.d2) {
        argv.push_back("--soft-recall=on");
        argv.push_back("--hit-refit=" + a.folds + "/" + t.stem + ".txt");
    }
    const gate::Run h = gate::run(argv, base + ".harness");
    if (h.exitCode != 0)
        throw std::runtime_error(t.stem + " " + d.name + ": harness exit " + std::to_string(h.exitCode) + ": " +
                                 h.err.substr(0, 2000));
    if (d.d2) {
        const size_t k = h.err.find("[SOFT-RECALL] mode=on");
        if (k == std::string::npos) throw std::runtime_error(t.stem + " " + d.name + ": no [SOFT-RECALL] line");
        const std::string line = h.err.substr(k, h.err.find('\n', k) - k);
        auto field = [&](const char* key) {
            const size_t p = line.find(key);
            if (p == std::string::npos) throw std::runtime_error(t.stem + ": no " + std::string(key) + " in " + line);
            return std::stoll(line.substr(p + std::strlen(key)));
        };
        out.decided = field("decided=");
        out.dropped = field("cand_dropped=");
    }
    out.onsets = onsetColumns(gate::slurp(base + ".csv"));
    fs::remove(base + ".csv");
    out.recs = plc::readRecords(base + ".plr", d.variantId);
    if (out.recs.empty()) throw std::runtime_error(t.stem + " " + d.name + ": no records");
    // the cycles on the track clock (a recording's moved by its shift), scored from the warm-up to the run's end
    std::vector<bs::Cycle> cyc = plc::placeCycles(out.recs, plc::KICK_EVENT_S);
    for (auto& c : cyc) {
        c.start += t.shift;
        for (double& x : c.times) x += t.shift;
    }
    const bs::Truth& tr = *t.truth;
    const double from = t.shift + bs::PL_WARMUP_S, end = std::min(t.shift + t.endA - plc::KICK_EVENT_S, t.trackS);
    std::vector<double> starts, bt;
    for (double w : bs::span_window_starts(end))
        if (w >= from) starts.push_back(w);
    for (const auto& b : tr.bnd)
        if (b.t >= from && b.t < end) bt.push_back(b.t);
    std::sort(bt.begin(), bt.end());
    const std::vector<double>* dc = tr.minor.empty() ? nullptr : &tr.minor;
    const std::vector<bs::Cycle> barNull = bs::bar_cycles(cyc, 1, tr.grid.origin_s, tr.grid.beat_s);
    out.bar = bs::pattern_lock(cyc, tr.anchors.t, bt, starts, end, 1, {}, nullptr, std::nullopt, bs::TAU_CAP_S, dc,
                               &barNull, tr.q);
    out.rot = bs::pattern_lock(cyc, tr.anchors.t, bt, starts, end, 1, {}, nullptr, std::nullopt, bs::TAU_CAP_S, dc,
                               nullptr, tr.q);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Args a;
        for (int i = 1; i < argc; i++) {
            const std::string k = argv[i];
            auto val = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error(k + " needs a value");
                return argv[++i];
            };
            if (k == "--harness") a.harness = val();
            else if (k == "--corpus") a.corpus = val();
            else if (k == "--folds") a.folds = val();
            else if (k == "--ffmpeg") a.ffmpeg = val();
            else if (k == "--pcm-dir") a.pcmDir = val();
            else if (k == "--chip") a.chip = val();
            else if (k == "--json") a.json = val();
            else if (k == "--jobs") a.jobs = static_cast<unsigned>(std::stoul(val()));
            else if (k == "--tracks") {
                while (i + 1 < argc && argv[i + 1][0] != '-') a.tracks.push_back(argv[++i]);
            } else {
                std::fprintf(stderr, "unknown option %s\n", k.c_str());
                return 2;
            }
        }
        if (a.harness.empty() || a.folds.empty()) throw std::runtime_error("--harness and --folds are required");
        if (!a.pcmDir.empty() && a.chip.empty()) throw std::runtime_error("--pcm-dir needs --chip");
        a.ffmpeg = gate::findFfmpeg(a.ffmpeg);
        const std::vector<std::string> stems = a.tracks.empty() ? completeReviews(a.corpus) : a.tracks;
        char tmpl[] = "/tmp/softrecall_study_XXXXXX";
        if (!mkdtemp(tmpl)) throw std::runtime_error("mkdtemp failed");
        const std::string tmp = tmpl;
        std::vector<Track> tracks(stems.size());
        for (size_t i = 0; i < stems.size(); i++) tracks[i].stem = stems[i];
        auto t0 = std::chrono::steady_clock::now();
        auto err = parallelFor(tracks.size(), a.jobs, [&](size_t i) { prepare(tracks[i], a, tmp); });
        if (err.empty() && !a.pcmDir.empty()) {   // one chip's delays resolved together (pcm_replay.h's resolveRig)
            std::vector<std::string> n;
            std::vector<pcmr::Delay> d;
            for (const auto& t : tracks) n.push_back(t.stem), d.push_back(t.delay);
            try {
                std::fprintf(stderr, "[softrecall_study] the rig's delay: %.2f s (median of the clear ones)\n",
                             pcmr::resolveRig(n, d));
            } catch (const std::exception& e) {
                err.push_back(e.what());
            }
            for (size_t i = 0; err.empty() && i < tracks.size(); i++) {
                tracks[i].delay = d[i];
                tracks[i].shift = pcmr::shiftOf(tracks[i].seek, d[i]);
            }
        }
        std::vector<std::vector<Row>> res(tracks.size(), std::vector<Row>(NR));
        if (err.empty())
            err = parallelFor(tracks.size() * NR, a.jobs,
                              [&](size_t k) { runRow(tracks[k / NR], k % NR, res[k / NR][k % NR], a, tmp); });
        fs::remove_all(tmp);
        if (!err.empty()) {
            for (const auto& e : err) std::fprintf(stderr, "ERROR %s\n", e.c_str());
            return 1;
        }
        // identity: the picks and the cycle calls
        int bad = 0;
        for (size_t t = 0; t < tracks.size(); t++)
            for (size_t r = 0; r < NR; r++) {
                if (!ROWS[r].d2) continue;
                const Row& x = res[t][r];
                const Row& b = res[t][static_cast<size_t>(ROWS[r].base)];
                if (x.onsets != b.onsets) {
                    std::fprintf(stderr, "IDENTITY %s %s: the onset columns differ from %s's\n", tracks[t].stem.c_str(),
                                 ROWS[r].name, ROWS[ROWS[r].base].name);
                    bad++;
                }
                bool same = x.recs.size() == b.recs.size();
                for (size_t i = 0; same && i < x.recs.size(); i++)
                    same = x.recs[i].frame == b.recs[i].frame && x.recs[i].backQ == b.recs[i].backQ &&
                           x.recs[i].pQ == b.recs[i].pQ;
                if (!same) {
                    std::fprintf(stderr, "IDENTITY %s %s: the cycle calls differ from %s's\n", tracks[t].stem.c_str(),
                                 ROWS[r].name, ROWS[ROWS[r].base].name);
                    bad++;
                }
            }
        if (bad) return 1;
        const double runS = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        // pairs: (a, b) on the windows both score
        struct Pair {
            const char* name;
            size_t a, b;
            bool bar;
        };
        const Pair prim[] = {{"K_gate +D2 - K_gate (bar null)", 1, 0, true}, {"K_soft +D2 - K_soft (bar null)", 3, 2, true}};
        const Pair sec[] = {{"K_gate +D2 - K_gate (rot-16ths)", 1, 0, false},
                            {"K_soft +D2 - K_soft (rot-16ths)", 3, 2, false},
                            {"K_soft +D2 - K_gate (bar null)", 3, 0, true}};
        auto arms = [&](const Pair& p, std::vector<double>& A, std::vector<double>& B) {
            for (size_t t = 0; t < tracks.size(); t++) {
                const auto& x = p.bar ? res[t][p.a].bar : res[t][p.a].rot;
                const auto& y = p.bar ? res[t][p.b].bar : res[t][p.b].rot;
                const bs::PairMicro m = bs::pair_micro(x, y);
                if (!std::isfinite(m.a_f) || !std::isfinite(m.b_f))
                    throw std::runtime_error(tracks[t].stem + ": a PL_f that isn't finite in " + p.name);
                A.push_back(m.a_f);
                B.push_back(m.b_f);
            }
        };
        std::vector<pls::Summary> ps, ss;
        for (const auto& p : prim) {
            std::vector<double> A, B;
            arms(p, A, B);
            ps.push_back(pls::summarize(A, B));
        }
        for (const auto& p : sec) {
            std::vector<double> A, B;
            arms(p, A, B);
            ss.push_back(pls::summarize(A, B));
        }
        std::vector<double> pp, sp;
        for (const auto& s : ps) pp.push_back(s.p);
        for (const auto& s : ss) sp.push_back(s.p);
        const std::vector<double> hq = pls::holm(pp), bq = pls::bh(sp);
        for (size_t i = 0; i < ss.size(); i++) ss[i].q = bq[i];

        const std::string src = a.pcmDir.empty() ? "clean audio at -50 dB" : "the " + a.chip + " recordings";
        std::printf("softrecall_study (plan 5.3-D2): %zu complete reviews, %s, 60 fps; %.0f s\n\n", tracks.size(), src.c_str(),
                    runS);
        std::printf("per track: floor, decided (K_soft +D2), dropped; PL_f bar null: K_gate, +D2, K_soft, +D2; rot-16ths: the same\n");
        for (size_t t = 0; t < tracks.size(); t++) {
            std::printf("  %-28s %.2f %5lld %4lld ", tracks[t].stem.c_str(), tracks[t].floor, res[t][3].decided,
                        res[t][3].dropped);
            for (size_t r = 0; r < NR; r++) std::printf(" %s", pls::f3(res[t][r].bar.micro[0].PL).c_str());
            std::printf("  |");
            for (size_t r = 0; r < NR; r++) std::printf(" %s", pls::f3(res[t][r].rot.micro[0].PL).c_str());
            if (!a.pcmDir.empty())
                std::printf("  shift %.2f (delay %.2f, peak %.2f, next %.2f%s) lost %lld", tracks[t].shift, tracks[t].delay.d,
                            tracks[t].delay.peak, tracks[t].delay.second, tracks[t].delay.byRig ? ", by the rig" : "",
                            tracks[t].lost);
            std::printf("\n");
        }
        std::printf("\nPRIMARY (PL_f, bar null; Holm over the two; passes at mean > 0, CI low > 0, Holm p <= %.2f)\n", ALPHA);
        for (size_t i = 0; i < ps.size(); i++) {
            const bool pass = ps[i].mean > 0 && ps[i].lo > 0 && hq[i] <= ALPHA;
            std::printf("  %-34s %s, Holm p %.4f: %s\n", prim[i].name, pls::summaryLine(ps[i]).c_str(), hq[i],
                        pass ? "PASSES" : "not met");
        }
        std::printf("SECONDARY (BH, none decides)\n");
        for (size_t i = 0; i < ss.size(); i++)
            std::printf("  %-34s %s, BH q %.4f\n", sec[i].name, pls::summaryLine(ss[i]).c_str(), ss[i].q);
        std::printf("IDENTITY: every +D2 row's onset columns and cycle calls are its base row's (%zu tracks x 2)\n",
                    tracks.size());

        if (!a.json.empty()) {
            Value o = Value::object();
            o.set("source", Value(src));
            Value pr = Value::array(), se = Value::array();
            for (size_t i = 0; i < ps.size(); i++) {
                Value v = pls::summaryJson(ps[i]);
                v.set("name", Value(prim[i].name));
                v.set("holm_p", pls::num(hq[i], 6));
                pr.push_back(v);
            }
            for (size_t i = 0; i < ss.size(); i++) {
                Value v = pls::summaryJson(ss[i]);
                v.set("name", Value(sec[i].name));
                se.push_back(v);
            }
            o.set("primary", pr);
            o.set("secondary", se);
            Value per = Value::array();
            for (size_t t = 0; t < tracks.size(); t++) {
                Value v = Value::object();
                v.set("stem", Value(tracks[t].stem));
                v.set("floor", Value::number(tracks[t].floor));
                v.set("decided", Value::integer(res[t][3].decided));
                v.set("dropped", Value::integer(res[t][3].dropped));
                Value bar = Value::array(), rot = Value::array();
                for (size_t r = 0; r < NR; r++) {
                    bar.push_back(pls::num(res[t][r].bar.micro[0].PL, 4));
                    rot.push_back(pls::num(res[t][r].rot.micro[0].PL, 4));
                }
                v.set("PL_f_bar", bar);
                v.set("PL_f_rot", rot);
                if (!a.pcmDir.empty()) v.set("shift_s", pls::num(tracks[t].shift, 3));
                per.push_back(v);
            }
            o.set("tracks", per);
            std::FILE* f = std::fopen(a.json.c_str(), "w");
            if (!f) throw std::runtime_error("can't write " + a.json);
            std::fputs((bs::json::dump(o) + "\n").c_str(), f);
            std::fclose(f);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR %s\n", e.what());
        return 1;
    }
}
