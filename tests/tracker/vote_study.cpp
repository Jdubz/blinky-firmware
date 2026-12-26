// 4e's host screen (docs/COUPLED_RHYTHM_PLAN_2026_12.md 5.3g, the decision rule set before any number): the onset
// verifier as a vote (blinky-things/audio/VerifierVote.h, the harness's --verifier-vote; the owner's decision of
// 2026-12-26: a pick whose SnareScore::pHit is below 0.1 is dropped, the pattern bias kept beside it), against today,
// on every complete review of corpus/edm, scored by the corpus's C++ drum scorer (blinky-corpus cpp/blinky_scoring
// drum_scoring.h: score_drums, the corpus gate's metrics). A study, not a CI gate (CLAUDE.md, "C++ Only for Audio
// Logic and Studies").
//
// Rows (each the harness at 60 fps, loop jitter 0.25, seed 1, the audio at -50 dB, --pl-variant=K_gate):
//   today   the chips' rule (--verifier-vote=off: every pick emitted at its frame)
//   wait    the owner's rule, exact: a scored pick held until its pHit is known (2 frames, 32 ms), dropped below 0.1
//   early   wait, except a pick whose early hit logit plus the running 5% quantile of the delayed part clears the cut,
//           emitted at once
// Per track and row, from the warm-up (10 s) to the run's end, every row at today's row's lag (score_drums' estimate
// on today's detections, passed to the others as the box passes its measured lag, so a row that emits later loses
// score instead of having its delay searched away): onDrum, kickR50, snareR50, drumF, loneHat; and the harness's
// [VERIFIER-VOTE] line (the picks by what the vote did; the share of the kept picks emitted late and the latency that
// adds over the kept picks).
//
// The decision rule (plan 5.3g), each vote row against today, paired over the reviews (study_stats.h: the mean, the
// paired bootstrap 95% CI with 10 000 seeded resamples, the exact sign-flip p, won and lost):
//   PRIMARY     drumF: mean > 0 and the CI's lower end > 0, with the sign-flip p Holm-adjusted over the two vote rows
//               <= 0.05. A row passing goes to the chips (a box job on both chips decides, the same rule per chip),
//               its latency reported beside it: the trade is the owner's call.
//   LATENCY     reported, decides nothing: per row, the mean share of kept picks emitted late and the mean added
//               latency over the kept picks (ms); and the box rule's own reading (blinky-server's detection_latency):
//               each row scored at today's lag as the measured one, its music check (score_drums' check_ms) less that
//               lag, minus today's same offset, per track; the median over the tracks the box would count (kickR50 >=
//               0.5, a check, not ambiguous, its interval <= 40 ms wide). The box's strict rule passes within 10 ms,
//               warns to 30 and blocks beyond.
//   SECONDARY   (Benjamini-Hochberg over the family, none decides): onDrum, kickR50, snareR50 and loneHat of each vote
//               row - today; drumF of each vote row at its own lag (the delay searched away) - today: the vote's choice
//               of picks apart from its timing; early - wait on drumF.
//   IDENTITY    the vote feeds no estimator (R3: the picks are output only), so every row's pattern lock record must be
//               byte-identical to today's, under K_gate (every row) and under K_q and K_mem b=0 (today and each vote
//               row, extra runs), and every row's rows must be today's apart from the two onset columns (pulse, onset):
//               the phase, the period and every estimator column, so T2 and T3 are one number per track and PL_f's
//               difference is exactly 0. A difference fails the study (exit 1).
// A track whose snareR50 (or loneHat) is NaN in either arm is left out of that metric's pairs only.
//
//   g++ -std=c++17 -O2 -pthread -I<corpus>/cpp -Itests/tracker tests/tracker/vote_study.cpp -o build/vote_study
//   build/vote_study --self-test   (CI: the identity check's column rule and the median against known answers)
//   build/vote_study --harness build/tracker_harness [--corpus corpus/edm] [--tracks a b ...] [--jobs N]
//     [--ffmpeg PATH] [--json out.json]
// Built without -ffast-math (NaN marks "not scored").

#include <unistd.h>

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
// blinky-server testing/detection_latency.py: the runs its rule counts, and its strict rule's levels
constexpr double BOX_MIN_KICK_R50 = 0.5, BOX_MAX_CHECK_WIDTH_MS = 40.0, BOX_GOOD_MS = 10.0, BOX_BLOCK_MS = 30.0;
const char* const SUFFIX = ".onsets_consensus.json";

struct RowDef {
    const char* name;
    std::vector<std::string> args;
};
const std::vector<RowDef> ROWS = {
    {"today", {"--verifier-vote=off"}},
    {"wait", {"--verifier-vote=wait"}},
    {"early", {"--verifier-vote=early"}},
};
constexpr size_t TODAY = 0, WAIT = 1, EARLY = 2;
const std::vector<size_t> VOTE = {WAIT, EARLY};
const std::vector<std::pair<const char*, std::vector<std::string>>> PL_VARIANTS = {
    {"K_q", {"--pl-variant=K_q"}},
    {"K_mem b=0", {"--pl-variant=K_mem", "--pl-mem-bias=0"}},
};

const char* const METRICS[5] = {"onDrum", "kickR50", "snareR50", "drumF", "loneHat"};
enum { ON_DRUM = 0, KICK = 1, SNARE = 2, DRUM_F = 3, LONE_HAT = 4 };

struct Vote {   // the harness's [VERIFIER-VOTE] line
    double picks = NAN, unmatched = NAN, warmup = NAN, early = NAN, held = NAN, keptLate = NAN, dropped = NAN,
           kept = NAN, delayedShare = NAN, addedMs = NAN, q = NAN;
};

struct Cell {
    double m[5] = {NAN, NAN, NAN, NAN, NAN};
    double lagMs = NAN, detPerS = NAN;
    double ownLagMs = NAN, drumFOwnLag = NAN;   // the row's own lag estimate and drumF there
    double checkOffMs = NAN;                    // the music's check at today's lag, less that lag
    bool boxCounts = false;                     // a run the box's latency rule would count
    Vote vote;
    std::string record, rows;   // the --pl-record bytes; the rows without the onset columns
};

struct Track {
    std::string stem, pcm;
    std::vector<Cell> rows;
    std::vector<std::vector<std::string>> plRecords;   // [variant][today, wait, early]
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

Vote parseVote(const std::string& err, const std::string& what) {
    const size_t at = err.find("[VERIFIER-VOTE] ");
    if (at == std::string::npos) throw std::runtime_error(what + ": no [VERIFIER-VOTE] line");
    const std::string line = err.substr(at, err.find('\n', at) - at);
    auto field = [&](const char* k) {
        const std::string key = std::string(" ") + k + "=";
        const size_t p = line.find(key);
        if (p == std::string::npos) throw std::runtime_error(what + ": [VERIFIER-VOTE] has no " + k);
        return std::strtod(line.c_str() + p + key.size(), nullptr);
    };
    Vote v;
    v.picks = field("picks");
    v.unmatched = field("unmatched");
    v.warmup = field("warmup");
    v.early = field("early");
    v.held = field("held");
    v.keptLate = field("kept_late");
    v.dropped = field("dropped");
    v.kept = field("kept");
    v.delayedShare = field("delayed_share");
    v.addedMs = field("added_ms");
    v.q = field("q");
    return v;
}

// The rows' CSV with its 4th and 5th columns (c.pulse, c.onset: the emitted onsets) blanked: what the vote may change.
std::string withoutOnsets(const std::string& csv) {
    std::string out;
    out.reserve(csv.size());
    size_t i = 0;
    while (i < csv.size()) {
        const size_t eol = csv.find('\n', i);
        const std::string line = csv.substr(i, eol == std::string::npos ? std::string::npos : eol - i);
        int col = 0;
        for (char ch : line) {
            if (ch == ',') {
                col++;
                out.push_back(ch);
            } else if (col != 3 && col != 4) {
                out.push_back(ch);
            }
        }
        out.push_back('\n');
        if (eol == std::string::npos) break;
        i = eol + 1;
    }
    return out;
}

struct RunOut {
    trk::Run run;
    std::string record, rows, err;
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
    o.rows = withoutOnsets(gate::slurp(csv));
    o.record = gate::slurp(rec);
    if (o.record.empty()) throw std::runtime_error(t.stem + " " + base + ": an empty pattern lock record");
    o.err = h.err;
    fs::remove(csv);
    fs::remove(rec);
    return o;
}

bs::DrumScore score(const trk::Run& r, const bs::DrumLabels& labels, std::optional<double> lag) {
    const double end = r.t.back();
    return bs::score_drums(trk::onsetEdges(r), labels.window(trk::WARMUP_S, end), end - trk::WARMUP_S, lag);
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
        // the row's own lag (today's is the one every row is scored at: today's row runs first)
        const bs::DrumScore own = score(o.run, labels, std::nullopt);
        c.ownLagMs = own.lag_ms ? *own.lag_ms : NAN;
        c.drumFOwnLag = own.drum_f;
        if (ri == TODAY && !std::isfinite(c.ownLagMs)) throw std::runtime_error(t.stem + ": today's lag isn't finite");
        const double lag = t.rows[TODAY].ownLagMs;
        const bs::DrumScore d = score(o.run, labels, lag);
        c.m[ON_DRUM] = d.on_drum;
        c.m[KICK] = d.kick_r50;
        c.m[SNARE] = d.snare_r50;
        c.m[DRUM_F] = d.drum_f;
        c.m[LONE_HAT] = d.lone_hat;
        c.lagMs = lag;
        c.detPerS = d.det_per_s;
        if (d.lag && d.lag->check_ms) {
            c.checkOffMs = *d.lag->check_ms - lag;
            const bool pinned = !(d.lag->check_ambiguous && *d.lag->check_ambiguous) && d.lag->check_width_ms &&
                                *d.lag->check_width_ms <= BOX_MAX_CHECK_WIDTH_MS;
            c.boxCounts = d.kick_r50 >= BOX_MIN_KICK_R50 && pinned;
        }
        if (ri != TODAY) c.vote = parseVote(o.err, t.stem + " " + ROWS[ri].name);
        c.record = std::move(o.record);
        c.rows = std::move(o.rows);
    }
    for (size_t vi = 0; vi < PL_VARIANTS.size(); vi++) {
        std::vector<std::string> recs;
        for (size_t ri = 0; ri < ROWS.size(); ri++) {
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

double median(std::vector<double> x) {
    if (x.empty()) return NAN;
    return pls::quantile(std::move(x), 0.5);
}

// --self-test (CI): the study's own rules against known answers by hand: the onset columns blanked and nothing else
// (the identity check), and the median.
int selfTest() {
    int bad = 0;
    auto expect = [&](bool ok, const char* what) {
        if (!ok) {
            std::printf("FAIL %s\n", what);
            bad++;
        }
    };
    const std::string csv = "10.000,0.5,0.25,0.9,0.7,3,120\n26.000,0.6,0.25,0.0,0.0,3,120\n";
    expect(withoutOnsets(csv) == "10.000,0.5,0.25,,,3,120\n26.000,0.6,0.25,,,3,120\n", "the onset columns blanked");
    expect(withoutOnsets("1,2,3,4,5,6") == "1,2,3,,,6\n", "a last line without its newline");
    expect(withoutOnsets("1,2,3,4,5,6\n") != withoutOnsets("1,2,3,4,5,7\n"), "another column still differs");
    expect(withoutOnsets("1,2,3,4,5,6\n") == withoutOnsets("1,2,3,9,8,6\n"), "the onset columns don't");
    expect(median({3.0, 1.0, 2.0}) == 2.0 && median({4.0, 1.0, 2.0, 3.0}) == 2.5, "the median");
    expect(std::isnan(median({})), "no median of nothing");
    std::printf("%s\n", bad ? "vote_study self-test FAILED" : "vote_study self-test passed");
    return bad ? 1 : 0;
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
    if (argc == 2 && std::strcmp(argv[1], "--self-test") == 0) return selfTest();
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
        const std::string tmp = fs::temp_directory_path().string() + "/vote_study_" + std::to_string(getpid());
        fs::create_directories(tmp);
        std::vector<Track> ts(stems.size());
        for (size_t i = 0; i < stems.size(); i++) ts[i].stem = stems[i];
        const std::vector<std::string> errors = parallelFor(ts.size(), a.jobs, [&](size_t i) { runTrack(ts[i], a, tmp); });
        fs::remove_all(tmp);
        if (!errors.empty()) {
            for (const auto& e : errors) std::fprintf(stderr, "[STUDY FAIL] %s\n", e.c_str());
            return 1;
        }

        // IDENTITY: the records and the estimator columns (R3)
        int idDiff = 0, idChecked = 0;
        for (const Track& t : ts) {
            for (size_t ri = 1; ri < ROWS.size(); ri++) {
                idChecked += 2;
                if (t.rows[ri].record != t.rows[TODAY].record) {
                    idDiff++;
                    std::fprintf(stderr, "[PL DIFF] %s %s under K_gate\n", t.stem.c_str(), ROWS[ri].name);
                }
                if (t.rows[ri].rows != t.rows[TODAY].rows) {
                    idDiff++;
                    std::fprintf(stderr, "[ROWS DIFF] %s %s: a column besides the onsets moved\n", t.stem.c_str(),
                                 ROWS[ri].name);
                }
            }
            for (size_t vi = 0; vi < t.plRecords.size(); vi++)
                for (size_t k = 1; k < t.plRecords[vi].size(); k++) {
                    idChecked++;
                    if (t.plRecords[vi][k] != t.plRecords[vi][0]) {
                        idDiff++;
                        std::fprintf(stderr, "[PL DIFF] %s %s under %s\n", t.stem.c_str(), ROWS[k].name,
                                     PL_VARIANTS[vi].first);
                    }
                }
        }

        std::printf("4e host screen (plan 5.3g): %zu complete reviews, 60 fps, -50 dB, every row at today's lag\n\n",
                    ts.size());
        std::printf("%-28s %-6s %7s %7s %7s %7s %7s %6s | %7s %7s | %5s %5s %5s %5s %5s %6s %6s %7s\n", "track", "row",
                    "onDrum", "kickR50", "snrR50", "drumF", "loneHat", "det/s", "dF_own", "chk_ms", "picks", "early",
                    "held", "kLate", "drop", "dshare", "add_ms", "q");
        for (const Track& t : ts)
            for (size_t ri = 0; ri < ROWS.size(); ri++) {
                const Cell& c = t.rows[ri];
                std::printf("%-28s %-6s %7.4f %7.4f %7.4f %7.4f %7.4f %6.2f | %7.4f %7.1f%s| %5.0f %5.0f %5.0f %5.0f %5.0f "
                            "%6.3f %6.2f %7.3f\n",
                            ri == 0 ? t.stem.c_str() : "", ROWS[ri].name, c.m[0], c.m[1], c.m[2], c.m[3], c.m[4],
                            c.detPerS, c.drumFOwnLag, c.checkOffMs, c.boxCounts ? "*" : " ", c.vote.picks,
                            c.vote.early, c.vote.held, c.vote.keptLate, c.vote.dropped, c.vote.delayedShare,
                            c.vote.addedMs, c.vote.q);
            }
        std::printf("(chk_ms: the music's check at today's lag less that lag; * a run the box's latency rule counts)\n");

        Value out = Value::object();
        std::printf("\nPRIMARY (each vote row - today on drumF: mean > 0, CI low > 0, Holm p <= 0.05 over the two)\n");
        std::vector<Summary> prim;
        std::vector<double> ps;
        for (size_t ri : VOTE) {
            prim.push_back(pairOn(ts, ri, TODAY, DRUM_F));
            ps.push_back(prim.back().p);
        }
        const std::vector<double> hp = pls::holm(ps);
        bool anyPass = false;
        Value primJ = Value::object();
        for (size_t k = 0; k < VOTE.size(); k++) {
            const Summary& s = prim[k];
            const bool pass = s.mean > 0 && s.lo > 0 && hp[k] <= ALPHA;
            anyPass = anyPass || pass;
            std::printf("  %-5s - today: drumF %s, Holm p %s: %s\n", ROWS[VOTE[k]].name, summaryLine(s).c_str(),
                        pls::f3(hp[k]).c_str(), pass ? "PASSES" : "not met");
            Value r = summaryJson(s);
            r.set("holm_p", num(hp[k]));
            r.set("passes", Value(pass));
            primJ.set(std::string(ROWS[VOTE[k]].name) + " - today", r);
        }

        std::printf("\nLATENCY (reported; the owner's call): the kept picks emitted late, and the box rule's reading\n");
        Value latJ = Value::object();
        for (size_t ri : VOTE) {
            double share = 0, added = 0;
            std::vector<double> off;
            int counted = 0;
            for (const Track& t : ts) {
                share += t.rows[ri].vote.delayedShare;
                added += t.rows[ri].vote.addedMs;
                if (t.rows[ri].boxCounts && t.rows[TODAY].boxCounts) {
                    off.push_back(t.rows[ri].checkOffMs - t.rows[TODAY].checkOffMs);
                    counted++;
                }
            }
            const double n = static_cast<double>(ts.size());
            const double med = median(off);
            const char* level = !std::isfinite(med) ? "no runs counted"
                                : std::fabs(med) <= BOX_GOOD_MS ? "passes (within 10 ms)"
                                : std::fabs(med) <= BOX_BLOCK_MS ? "warns (10-30 ms)"
                                                                 : "blocks (beyond 30 ms)";
            std::printf("  %-5s kept picks late %.3f (mean over tracks), added latency %.2f ms over the kept picks; "
                        "the box's check moves %+.1f ms (median of %d tracks counted in both): the strict rule %s\n",
                        ROWS[ri].name, share / n, added / n, med, counted, level);
            Value r = Value::object();
            r.set("delayed_share", num(share / n));
            r.set("added_ms", num(added / n));
            r.set("box_check_shift_ms", num(med));
            r.set("box_tracks", Value::integer(counted));
            latJ.set(ROWS[ri].name, r);
        }

        std::printf("\nSECONDARY (Benjamini-Hochberg over the family, none decides)\n");
        struct Sec {
            std::string name;
            Summary s;
        };
        std::vector<Sec> sec;
        for (size_t ri : VOTE) {
            for (int m : {ON_DRUM, KICK, SNARE, LONE_HAT})
                sec.push_back({std::string(ROWS[ri].name) + " - today, " + METRICS[m], pairOn(ts, ri, TODAY, m)});
            std::vector<double> own, today;
            for (const Track& t : ts) {
                own.push_back(t.rows[ri].drumFOwnLag);
                today.push_back(t.rows[TODAY].m[DRUM_F]);
            }
            sec.push_back({std::string(ROWS[ri].name) + " at its own lag - today, drumF", summarize(own, today)});
        }
        sec.push_back({"early - wait, drumF", pairOn(ts, EARLY, WAIT, DRUM_F)});
        std::vector<double> sp;
        for (const Sec& x : sec) sp.push_back(x.s.p);
        const std::vector<double> sq = pls::bh(sp);
        Value secJ = Value::object();
        for (size_t i = 0; i < sec.size(); i++) {
            sec[i].s.q = sq[i];
            std::printf("  %-36s %s, BH q %s\n", sec[i].name.c_str(), summaryLine(sec[i].s).c_str(),
                        pls::f3(sq[i]).c_str());
            secJ.set(sec[i].name, summaryJson(sec[i].s));
        }

        std::printf("\nMECHANISM (sums over tracks)\n");
        for (size_t ri : VOTE) {
            double v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (const Track& t : ts) {
                const Vote& x = t.rows[ri].vote;
                const double f[8] = {x.picks, x.unmatched, x.warmup, x.early, x.held, x.keptLate, x.dropped, x.kept};
                for (int k = 0; k < 8; k++) v[k] += f[k];
            }
            std::printf("  %-5s picks %.0f: unmatched %.0f, warm-up %.0f, early %.0f, held %.0f (kept late %.0f, dropped "
                        "%.0f); kept %.0f (%.3f of the picks)\n",
                        ROWS[ri].name, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[7] / v[0]);
        }
        std::printf("\nIDENTITY: %d of %d byte-identical to today's (records under K_gate, K_q and K_mem b=0; the rows "
                    "apart from the onset columns): %s\n",
                    idChecked - idDiff, idChecked,
                    idDiff ? "NOT identical (R3 broken)" : "T2, T3 and PL_f's differences are exactly 0");
        std::printf("\nVERDICT: %s\n", anyPass ? "a row passes: its chip setting goes to a box job on both chips"
                                               : "no row passes the rule");

        if (!a.json.empty()) {
            out.set("primary", primJ);
            out.set("latency", latJ);
            out.set("secondary", secJ);
            out.set("identical", Value::integer(idChecked - idDiff));
            out.set("checked", Value::integer(idChecked));
            Value tr = Value::object();
            for (const Track& t : ts) {
                Value o = Value::object();
                for (size_t ri = 0; ri < ROWS.size(); ri++) {
                    const Cell& c = t.rows[ri];
                    Value j = Value::object();
                    for (int m = 0; m < 5; m++) j.set(METRICS[m], num(c.m[m]));
                    j.set("lagMs", num(c.lagMs));
                    j.set("drumFOwnLag", num(c.drumFOwnLag));
                    j.set("checkOffMs", num(c.checkOffMs));
                    j.set("boxCounts", Value(c.boxCounts));
                    j.set("delayedShare", num(c.vote.delayedShare));
                    j.set("addedMs", num(c.vote.addedMs));
                    o.set(ROWS[ri].name, j);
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
        return idDiff ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[STUDY FAIL] %s\n", e.what());
        return 1;
    }
}
