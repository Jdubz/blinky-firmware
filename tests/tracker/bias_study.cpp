// 4d's host screen (docs/COUPLED_RHYTHM_PLAN_2026_12.md 5.3e, the decision rule set before any number): the picker's
// pattern bias scaled by the trust Q (blinky-things/audio/PatternBias.h, the harness's --bias-q), against today's rule,
// on every complete review of corpus/edm, scored by the corpus's C++ drum scorer (blinky-corpus cpp/blinky_scoring
// drum_scoring.h: score_drums, the corpus gate's metrics). A study, not a CI gate (CLAUDE.md, "C++ Only for Audio
// Logic and Studies").
//
// Rows (each the harness at 60 fps, loop jitter 0.25, seed 1, the audio at -50 dB, --pl-variant=K_gate):
//   today      the chips' rule (--bias-q=off: delta x (1 + 0.3 conf (1 - v)) above conf 0.3)
//   4d q       the primary: 1 + min(0.3 Q (1 - v), 0.3) (--bias-q=q)
//   4d qpb     v shaped by S3's p_b, max(v, p_b) (--bias-q=qpb)
//   4d q b0.6  beta 0.6 under the same cap (--bias-q=q --onset-pattern-bias=0.6): the tuning row
//   off        no bias (--onset-pattern-bias=0): D2's reference
//   today b0.6 today's rule at beta 0.6 (added after the first screen: a diagnostic, reported, never tested)
// Per track and row, from the warm-up (10 s) to the run's end, every row at today's row's lag (score_drums' estimate
// on today's detections, passed to the others, so rows differ only in their detections): kickR50, snareR50, onDrum
// (the share of detections on a kick or snare: the precision 4d targets), drumF, loneHat; and the harness's
// [PATTERN-BIAS] line (the mean bias used and today's at the same inputs, the shares of frames biased, Q's share and
// mean, p_b's share).
//
// The decision rule (plan 5.3e), each 4d row against today, paired over the reviews (study_stats.h: the mean, the
// paired bootstrap 95% CI with 10 000 seeded resamples, the exact sign-flip p, won and lost):
//   PRECISION   onDrum: mean > 0 and the CI's lower end > 0, with the sign-flip p Holm-adjusted over the three 4d rows
//               <= 0.05;
//   NO RECALL LOSS  kickR50 and snareR50: each CI's lower end >= -0.01 (non-inferiority, margin one point).
//   A row passing both goes to the chips (a chip setting built, then a box job). A row missing them is judged on its
//   mechanism per track before any call; none is retired.
//   SECONDARY (Benjamini-Hochberg over the family, none decides): drumF and loneHat of each 4d row - today; drumF of each
//   row - off (today - off is D2 on today's build).
//   PL      the bias feeds no estimator (R3: the picks are output only), so every row's pattern lock record must be
//           byte-identical to today's, under K_gate (every row) and under K_q and K_mem b=0 (today and each 4d row,
//           extra runs): PL_f's difference is then exactly 0. A difference fails the study (exit 1).
// A track whose snareR50 (or loneHat) is NaN in either arm is left out of that metric's pairs only.
//
//   g++ -std=c++17 -O2 -pthread -I<corpus>/cpp -Itests/tracker tests/tracker/bias_study.cpp -o build/bias_study
//   build/bias_study --harness build/tracker_harness [--corpus corpus/edm] [--tracks a b ...] [--jobs N]
//     [--ffmpeg PATH] [--json out.json]
// Built without -ffast-math (NaN marks "not scored").

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "blinky_scoring/drum_scoring.h"
#include "blinky_scoring/labels.h"
#include "gate_io.h"
#include "study_stats.h"
#include "tracker_metrics.h"

namespace {

namespace fs = std::filesystem;
namespace bs = blinky_scoring;
namespace trk = tracker_metrics;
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
constexpr double RECALL_MARGIN = -0.01;
const char* const SUFFIX = ".onsets_consensus.json";

struct RowDef {
    const char* name;
    std::vector<std::string> args;
};
const std::vector<RowDef> ROWS = {
    {"today", {"--bias-q=off"}},
    {"4d q", {"--bias-q=q"}},
    {"4d qpb", {"--bias-q=qpb"}},
    {"4d q b0.6", {"--bias-q=q", "--onset-pattern-bias=0.6"}},
    {"off", {"--bias-q=off", "--onset-pattern-bias=0"}},
    // added after the first screen (2026-12-26), a diagnostic of the tuning row's mechanism, reported and not tested:
    // today's rule at beta 0.6, so 4d q b0.6 - today b0.6 is Q's gating at equal strength
    {"today b0.6", {"--bias-q=off", "--onset-pattern-bias=0.6"}},
};
constexpr size_t TODAY = 0, OFF = 4, TODAY_B06 = 5;
const std::vector<size_t> FOUR_D = {1, 2, 3};
// The PL check's other variants: today and each 4d row, records against today's under the same variant.
const std::vector<std::pair<const char*, std::vector<std::string>>> PL_VARIANTS = {
    {"K_q", {"--pl-variant=K_q"}},
    {"K_mem b=0", {"--pl-variant=K_mem", "--pl-mem-bias=0"}},
};

const char* const METRICS[5] = {"onDrum", "kickR50", "snareR50", "drumF", "loneHat"};
enum { ON_DRUM = 0, KICK = 1, SNARE = 2, DRUM_F = 3, LONE_HAT = 4 };

struct Bias {   // the harness's [PATTERN-BIAS] line
    double frames = NAN, mean = NAN, meanToday = NAN, active = NAN, activeToday = NAN, qShare = NAN, meanQ = NAN,
           pbShare = NAN;
};

struct Cell {
    double m[5] = {NAN, NAN, NAN, NAN, NAN};
    double lagMs = NAN, detPerS = NAN;
    Bias bias;
    std::string record;   // the --pl-record bytes
};

struct Track {
    std::string stem, pcm;
    std::vector<Cell> rows;
    std::vector<std::vector<std::string>> plRecords;   // [variant][row in {today, 4d...}]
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

Bias parseBias(const std::string& err, const std::string& what) {
    const size_t at = err.find("[PATTERN-BIAS] ");
    if (at == std::string::npos) throw std::runtime_error(what + ": no [PATTERN-BIAS] line");
    const std::string line = err.substr(at, err.find('\n', at) - at);
    auto field = [&](const char* k) {
        const std::string key = std::string(" ") + k + "=";
        const size_t p = line.find(key);
        if (p == std::string::npos) throw std::runtime_error(what + ": [PATTERN-BIAS] has no " + k);
        return std::strtod(line.c_str() + p + key.size(), nullptr);
    };
    Bias b;
    b.frames = field("frames");
    b.mean = field("mean");
    b.meanToday = field("mean_today");
    b.active = field("active");
    b.activeToday = field("active_today");
    b.qShare = field("q_share");
    b.meanQ = field("mean_q");
    b.pbShare = field("pb_share");
    return b;
}

// One harness run: its detections (onset edges from the warm-up), its record and stderr.
struct RunOut {
    trk::Run run;
    std::string record, err;
};
RunOut runHarness(const Args& a, const Track& t, const std::vector<std::string>& extra, const std::string& base) {
    const std::string csv = base + ".csv", rec = base + ".plr";
    std::vector<std::string> argv = {a.harness, t.pcm, csv, FPS, JITTER, LOOP_SEED};
    argv.insert(argv.end(), extra.begin(), extra.end());
    argv.push_back("--pl-record=" + rec);
    const gate::Run h = gate::run(argv, base + ".harness");
    if (h.exitCode != 0)
        throw std::runtime_error(t.stem + " " + base + ": harness exit " + std::to_string(h.exitCode) + ": " +
                                 h.err.substr(0, 2000));
    RunOut o;
    o.run = trk::fromCsv(gate::readCsv(csv));
    if (o.run.t.empty()) throw std::runtime_error(t.stem + " " + base + ": no rows");
    o.record = gate::slurp(rec);
    if (o.record.empty()) throw std::runtime_error(t.stem + " " + base + ": an empty pattern lock record");
    o.err = h.err;
    fs::remove(csv);
    fs::remove(rec);
    return o;
}

void scoreCell(const trk::Run& r, const bs::DrumLabels& labels, std::optional<double> lag, Cell& c) {
    const double end = r.t.back();
    const bs::DrumScore d = bs::score_drums(trk::onsetEdges(r), labels.window(trk::WARMUP_S, end), end - trk::WARMUP_S,
                                            lag);
    c.m[ON_DRUM] = d.on_drum;
    c.m[KICK] = d.kick_r50;
    c.m[SNARE] = d.snare_r50;
    c.m[DRUM_F] = d.drum_f;
    c.m[LONE_HAT] = d.lone_hat;
    c.lagMs = d.lag_ms ? *d.lag_ms : NAN;
    c.detPerS = d.det_per_s;
}

void runTrack(Track& t, const Args& a, const std::string& tmp) {
    const std::string dir = tmp + "/" + t.stem;
    fs::create_directories(dir);
    t.pcm = dir + "/in.pcm";
    gate::decodeTrack(a.ffmpeg, a.corpus + "/" + t.stem + ".mp3", t.pcm, DEVICE_LEVEL_DB);
    const fs::path corpus = a.corpus;
    const bs::DrumLabels labels =
        bs::load_drum_labels(bs::drum_label_path(corpus, t.stem), corpus / (t.stem + SUFFIX));
    t.rows.assign(ROWS.size(), Cell());
    for (size_t ri = 0; ri < ROWS.size(); ri++) {
        std::vector<std::string> args = {"--pl-variant=K_gate"};
        args.insert(args.end(), ROWS[ri].args.begin(), ROWS[ri].args.end());
        RunOut o = runHarness(a, t, args, dir + "/row" + std::to_string(ri));
        Cell& c = t.rows[ri];
        // every row at today's lag (today's row runs first)
        scoreCell(o.run, labels, ri == TODAY ? std::nullopt : std::optional<double>(t.rows[TODAY].lagMs), c);
        if (ri == TODAY && !std::isfinite(c.lagMs)) throw std::runtime_error(t.stem + ": today's lag isn't finite");
        c.bias = parseBias(o.err, t.stem + " " + ROWS[ri].name);
        c.record = std::move(o.record);
    }
    for (size_t vi = 0; vi < PL_VARIANTS.size(); vi++) {
        std::vector<std::string> recs;
        for (size_t ri : std::vector<size_t>{TODAY, 1, 2, 3}) {
            std::vector<std::string> args = PL_VARIANTS[vi].second;
            args.insert(args.end(), ROWS[ri].args.begin(), ROWS[ri].args.end());
            recs.push_back(runHarness(a, t, args, dir + "/v" + std::to_string(vi) + "r" + std::to_string(ri)).record);
        }
        t.plRecords.push_back(std::move(recs));
    }
    fs::remove(t.pcm);
}

// a - b on one metric over the tracks where both are finite.
Summary pairOn(const std::vector<Track>& ts, size_t a, size_t b, int metric) {
    std::vector<double> x, y;
    for (const Track& t : ts) {
        const double u = t.rows[a].m[metric], v = t.rows[b].m[metric];
        if (std::isfinite(u) && std::isfinite(v)) {
            x.push_back(u);
            y.push_back(v);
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
        const std::string tmp = fs::temp_directory_path().string() + "/bias_study_" + std::to_string(getpid());
        fs::create_directories(tmp);
        std::vector<Track> ts(stems.size());
        for (size_t i = 0; i < stems.size(); i++) ts[i].stem = stems[i];
        const std::vector<std::string> errors = parallelFor(ts.size(), a.jobs, [&](size_t i) { runTrack(ts[i], a, tmp); });
        fs::remove_all(tmp);
        if (!errors.empty()) {
            for (const auto& e : errors) std::fprintf(stderr, "[STUDY FAIL] %s\n", e.c_str());
            return 1;
        }

        // PL: every record byte-identical to today's (R3)
        int plDiff = 0, plChecked = 0;
        for (const Track& t : ts) {
            for (size_t ri = 1; ri < ROWS.size(); ri++) {
                plChecked++;
                if (t.rows[ri].record != t.rows[TODAY].record) {
                    plDiff++;
                    std::fprintf(stderr, "[PL DIFF] %s %s under K_gate\n", t.stem.c_str(), ROWS[ri].name);
                }
            }
            for (size_t vi = 0; vi < t.plRecords.size(); vi++)
                for (size_t k = 1; k < t.plRecords[vi].size(); k++) {
                    plChecked++;
                    if (t.plRecords[vi][k] != t.plRecords[vi][0]) {
                        plDiff++;
                        std::fprintf(stderr, "[PL DIFF] %s %s under %s\n", t.stem.c_str(), ROWS[FOUR_D[k - 1]].name,
                                     PL_VARIANTS[vi].first);
                    }
                }
        }

        std::printf("4d host screen (plan 5.3e): %zu complete reviews, 60 fps, -50 dB, every row at today's lag\n\n",
                    ts.size());
        std::printf("%-28s %-10s %7s %7s %7s %7s %7s %6s | %7s %7s %6s %6s %6s %6s %6s\n", "track", "row", "onDrum",
                    "kickR50", "snrR50", "drumF", "loneHat", "det/s", "bias", "today", "act", "act_t", "Qshr", "Qmean",
                    "pbshr");
        for (const Track& t : ts)
            for (size_t ri = 0; ri < ROWS.size(); ri++) {
                const Cell& c = t.rows[ri];
                std::printf("%-28s %-10s %7.4f %7.4f %7.4f %7.4f %7.4f %6.2f | %7.4f %7.4f %6.3f %6.3f %6.3f %6.3f %6.3f\n",
                            ri == 0 ? t.stem.c_str() : "", ROWS[ri].name, c.m[0], c.m[1], c.m[2], c.m[3], c.m[4],
                            c.detPerS, c.bias.mean, c.bias.meanToday, c.bias.active, c.bias.activeToday, c.bias.qShare,
                            c.bias.meanQ, c.bias.pbShare);
            }

        Value out = Value::object();
        Value rowsJ = Value::object();
        std::printf("\nPRIMARY (each 4d row - today; precision: onDrum mean > 0, CI low > 0, Holm p <= 0.05 over the "
                    "three rows; no recall loss: kickR50 and snareR50 CI low >= %.2f)\n", RECALL_MARGIN);
        std::vector<double> ps;
        std::vector<std::vector<Summary>> sums;
        for (size_t ri : FOUR_D) {
            std::vector<Summary> s;
            for (int m = 0; m < 5; m++) s.push_back(pairOn(ts, ri, TODAY, m));
            ps.push_back(s[ON_DRUM].p);
            sums.push_back(s);
        }
        const std::vector<double> hq = pls::holm(ps);
        bool anyPass = false;
        for (size_t k = 0; k < FOUR_D.size(); k++) {
            const std::vector<Summary>& s = sums[k];
            const bool prec = s[ON_DRUM].mean > 0 && s[ON_DRUM].lo > 0 && hq[k] <= ALPHA;
            const bool rec = s[KICK].lo >= RECALL_MARGIN && s[SNARE].lo >= RECALL_MARGIN;
            anyPass = anyPass || (prec && rec);
            std::printf("  %s - today: %s\n", ROWS[FOUR_D[k]].name,
                        prec && rec ? "PASSES" : (prec ? "precision met, recall lost" : (rec ? "precision not met, no recall loss" : "neither met")));
            Value r = Value::object();
            for (int m = 0; m < 5; m++) {
                std::printf("    %-8s %s%s\n", METRICS[m], summaryLine(s[m]).c_str(),
                            m == ON_DRUM ? (", Holm p " + pls::f3(hq[k])).c_str() : "");
                r.set(METRICS[m], summaryJson(s[m]));
            }
            r.set("holm_p_onDrum", num(hq[k]));
            r.set("precision_met", Value(prec));
            r.set("no_recall_loss", Value(rec));
            rowsJ.set(std::string(ROWS[FOUR_D[k]].name) + " - today", r);
        }

        std::printf("\nSECONDARY (Benjamini-Hochberg over the family, none decides)\n");
        struct Sec {
            std::string name;
            Summary s;
        };
        std::vector<Sec> sec;
        for (size_t ri : FOUR_D) {
            sec.push_back({std::string(ROWS[ri].name) + " - today, drumF", pairOn(ts, ri, TODAY, DRUM_F)});
            sec.push_back({std::string(ROWS[ri].name) + " - today, loneHat", pairOn(ts, ri, TODAY, LONE_HAT)});
        }
        for (size_t ri = 0; ri < OFF; ri++)
            sec.push_back({std::string(ROWS[ri].name) + " - off, drumF", pairOn(ts, ri, OFF, DRUM_F)});
        std::vector<double> sp;
        for (const Sec& x : sec) sp.push_back(x.s.p);
        const std::vector<double> sq = pls::bh(sp);
        Value secJ = Value::object();
        for (size_t i = 0; i < sec.size(); i++) {
            sec[i].s.q = sq[i];
            std::printf("  %-32s %s, BH q %s\n", sec[i].name.c_str(), summaryLine(sec[i].s).c_str(),
                        pls::f3(sq[i]).c_str());
            secJ.set(sec[i].name, summaryJson(sec[i].s));
        }

        // POST-HOC (added after the first screen's numbers; reported, not tested): the tuning row at equal strength
        std::printf("\nPOST-HOC (added after the first screen, 2026-12-26; reported, none tested)\n");
        Value postJ = Value::object();
        for (const auto& pr : std::vector<std::pair<size_t, size_t>>{{3, TODAY_B06}, {TODAY_B06, TODAY}}) {
            std::printf("  %s - %s\n", ROWS[pr.first].name, ROWS[pr.second].name);
            Value r = Value::object();
            for (int m = 0; m < 5; m++) {
                const Summary x = pairOn(ts, pr.first, pr.second, m);
                std::printf("    %-8s %s\n", METRICS[m], summaryLine(x).c_str());
                r.set(METRICS[m], summaryJson(x));
            }
            postJ.set(std::string(ROWS[pr.first].name) + " - " + ROWS[pr.second].name, r);
        }

        // the mechanism, means over tracks
        std::printf("\nMECHANISM (means over tracks): bias used / today's at the same inputs, shares biased, Q, p_b\n");
        for (size_t ri = 0; ri < ROWS.size(); ri++) {
            double b = 0, bt = 0, ac = 0, at = 0, qs = 0, qm = 0, pb = 0;
            for (const Track& t : ts) {
                const Bias& x = t.rows[ri].bias;
                b += x.mean;
                bt += x.meanToday;
                ac += x.active;
                at += x.activeToday;
                qs += x.qShare;
                qm += x.meanQ;
                pb += x.pbShare;
            }
            const double n = static_cast<double>(ts.size());
            std::printf("  %-10s bias %.4f (today's %.4f), biased %.3f (today's %.3f), Q share %.3f mean %.3f, p_b share %.3f\n",
                        ROWS[ri].name, b / n, bt / n, ac / n, at / n, qs / n, qm / n, pb / n);
        }
        std::printf("\nPL: %d of %d records byte-identical to today's (K_gate every row; K_q and K_mem b=0 each 4d row): "
                    "PL_f's difference is %s\n", plChecked - plDiff, plChecked, plDiff ? "NOT 0 (R3 broken)" : "exactly 0");
        std::printf("\nVERDICT: %s\n", anyPass ? "a row passes: build its chip setting, a box job decides"
                                               : "no row passes the rule");

        if (!a.json.empty()) {
            out.set("primary", rowsJ);
            out.set("secondary", secJ);
            out.set("post_hoc", postJ);
            out.set("pl_identical", Value::integer(plChecked - plDiff));
            out.set("pl_checked", Value::integer(plChecked));
            Value tr = Value::object();
            for (const Track& t : ts) {
                Value o = Value::object();
                for (size_t ri = 0; ri < ROWS.size(); ri++) {
                    Value c = Value::object();
                    for (int m = 0; m < 5; m++) c.set(METRICS[m], num(t.rows[ri].m[m]));
                    c.set("lagMs", num(t.rows[ri].lagMs));
                    c.set("bias", num(t.rows[ri].bias.mean));
                    c.set("biasToday", num(t.rows[ri].bias.meanToday));
                    c.set("meanQ", num(t.rows[ri].bias.meanQ));
                    c.set("pbShare", num(t.rows[ri].bias.pbShare));
                    o.set(ROWS[ri].name, c);
                }
                tr.set(t.stem, o);
            }
            out.set("tracks", tr);
            std::FILE* f = std::fopen(a.json.c_str(), "w");
            if (!f) throw std::runtime_error("cannot write " + a.json);
            const std::string s = bs::json::dump(out);
            std::fwrite(s.data(), 1, s.size(), f);
            std::fclose(f);
        }
        return plDiff ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[STUDY FAIL] %s\n", e.what());
        return 1;
    }
}
