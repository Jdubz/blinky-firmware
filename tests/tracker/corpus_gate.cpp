// The corpus gate: firmware rhythm tracking and drum-hit detection on edm/ through the host tracker harness (a CI
// gate, C++: CLAUDE.md, "C++ Only for Audio Logic and Studies").
//
// Runs the harness binary it is given on each track at several simulated main-loop rates (--fps, with --jitter and
// --seed) at the device's level (--level-db, default DEVICE_LEVEL_DB), and reports, per run, scored after WARMUP_S:
//
// Drum metrics, the PRIMARY score (CLAUDE.md: the target is kicks and snares), the corpus's scorer
// (corpus/cpp/blinky_scoring score_drums) against the track's drum labels (drum_label_path: the owner's complete
// review, else ADTOF), one-to-one, with a constant per-run lag removed first:
//
//   kR50 kR30 kick recall at +-50 / +-30 ms
//   sR50      snare recall at +-50 ms (reported, not gated)
//   onDrum    share of detections within +-50 ms of a kick or snare
//   drumF     F1 against kicks + snares at +-50 ms (a kick and a snare within 30 ms are one hit)
//   loneHat   share of lone hats (no kick/snare within 50 ms) that fired a detection
//   det/s     detections per second
//
// All-onset scores, scored exactly as on a device (the scorer's estimate_audio_latency and match_events_f1, as
// blinky-server's validation): reference = onsets_consensus with strength >= MIN_ONSET_STRENGTH, deduped at
// ONSET_DEDUP_SEC; latency estimated and removed (NaN outside the plausible range); greedy matching at
// +-ONSET_TOLERANCE_SEC (f1, prec) and +-50 ms (F1@50). A secondary number: all onsets include the hats.
//
// Rhythm (tracker_metrics.h, where they are defined): lock, excess, worst20s, tempo (against pattern_gt.json's
// groundTruthBpm; NaN without one), recall (strong onsets), bpm. Repetition consistency (consistency.h): rep, repS,
// cov(erage), n, against the repeat lag of the track's clean audio (printed per track next to its 4-beat bar).
//
// Every detection is a delivered onset's first row (a delivered onset can span consecutive loop rows).
//
// The gate: each --min-* floor applies to the new build's mean over every run (excess, tempo, recall, f1, kick_r50,
// on_drum, drum_f); any non-finite per-run value of a floored key fails outright, so a broken run can't hide inside
// the mean (the one legitimate NaN: tempo on a track without a ground-truth BPM). A run that can't be scored fails
// whatever the floors: the harness exits non-zero or dies (a sanitizer abort, a firmware assert), writes no rows, or
// writes a non-finite time, phase, onset, bpm or period; so does a track that fails to decode or load, or no track.
// Fails print "[GATE FAIL] ..." and exit 1.
//
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread -Icorpus/cpp tests/tracker/corpus_gate.cpp -o build/corpus_gate
//   build/corpus_gate --harness build/tracker_harness [--compare build/tracker_old] [--tracks STEM ...]
//       [--fps 35 60 90] [--jitter 0.25] [--seed 1] [--level-db -50] [--ffmpeg PATH] [--jobs N] [--corpus corpus/edm]
//       [--harness-args V ...] [--harness-opt=--name=value ...] [--min-excess F] [--min-tempo F] [--min-recall F]
//       [--min-f1 F] [--min-kick-recall F] [--min-on-drum F] [--min-drum-f F]
//
// --harness-args (positional values after the seed) and --harness-opt (repeatable --name=value options) go to the new
// build only. Tracks run --jobs at a time (default: the CPU count), one thread each; the output is in corpus order
// (or --tracks order) and the same with any --jobs. corpus_gate_fake.sh is its must-fail check. Built without
// -ffast-math (NaN marks "not scored").

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "blinky_scoring/scoring.h"
#include "consistency.h"
#include "gate_io.h"
#include "tracker_metrics.h"

namespace {

namespace fs = std::filesystem;
namespace bs = blinky_scoring;
namespace trk = tracker_metrics;

// Playback level, dB re the decoded (mastered) file. The corpus peaks near full scale, but the device's mic does not:
// porkpie_hat with music peaks at ~0.0028-0.004 FS, about -50 dB. Testing at file level hid that the first SuperFlux
// lambda produced no onsets at all on the device (#280), so the default is the device's level; the PCM is
// re-quantized to int16 after scaling, as the mic's samples are.
constexpr double DEVICE_LEVEL_DB = -50.0;
constexpr double NaN = std::numeric_limits<double>::quiet_NaN();
const char* const SUFFIX = ".onsets_consensus.json";

struct Floor {
    const char* key;
    const char* flag;
    std::optional<double> value;
};

struct Args {
    std::string harness, compare, ffmpeg, corpus = "corpus/edm";
    std::vector<std::string> tracks, harnessArgs, harnessOpt;
    std::vector<double> fps = {35.0, 60.0, 90.0};
    double jitter = 0.25, levelDb = DEVICE_LEVEL_DB;
    long seed = 1;
    unsigned jobs = std::max(1u, std::thread::hardware_concurrency());
    // The gate's keys, in the order its failures print.
    std::vector<Floor> floors = {{"excess", "--min-excess", {}},     {"tempo", "--min-tempo", {}},
                                 {"recall", "--min-recall", {}},     {"f1", "--min-f1", {}},
                                 {"kick_r50", "--min-kick-recall", {}}, {"on_drum", "--min-on-drum", {}},
                                 {"drum_f", "--min-drum-f", {}}};
};

struct Build {
    std::string name, exe;
};

// One build at one loop rate.
struct RunScore {
    std::string label;  // stem@NNfps
    bool hasGtBpm = false;
    int repN = 0;
    std::map<std::string, double> v;
};

struct TrackResult {
    std::vector<std::string> lines;
    std::map<std::string, std::vector<RunScore>> runs;  // by build
    std::string error;                                  // the track failed to run or score
};

// Python's f"{x:W.Pf}": NaN prints "nan" (never glibc's "-nan"), right-aligned in W.
std::string fmt(double x, int width, int prec) {
    char b[64];
    if (std::isnan(x)) std::snprintf(b, sizeof b, "%*s", width, "nan");
    else if (std::isinf(x)) std::snprintf(b, sizeof b, "%*s", width, x > 0 ? "inf" : "-inf");
    else std::snprintf(b, sizeof b, "%*.*f", width, prec, x);
    return b;
}

// Python's str(float): the shortest repr that reads back, with ".0" on an integral value (the harness argument as
// the Python gate passed it).
std::string pyFloat(double x) {
    char b[64];
    for (int p = 1; p <= 17; p++) {
        std::snprintf(b, sizeof b, "%.*g", p, x);
        if (std::strtod(b, nullptr) == x) break;
    }
    std::string s = b;
    if (s.find_first_of(".en") == std::string::npos) s += ".0";
    return s;
}

std::string tail(const std::string& s, size_t n) { return s.size() > n ? s.substr(s.size() - n) : s; }

// The harness's CSV as a run, or a throw naming why it can't be scored.
trk::Run readRun(const std::string& csv) {
    const gate::Csv c = gate::readCsv(csv);
    if (c.rows == 0) throw std::runtime_error(csv + ": no rows");
    for (const char* k : {"t_ms", "phase", "onset", "bpm", "period_f"}) {
        if (!c.has(k)) throw std::runtime_error(csv + ": no column " + k);
        const auto& col = c[k];
        const size_t bad = static_cast<size_t>(std::count_if(col.begin(), col.end(), [](double x) {
            return !std::isfinite(x);
        }));
        if (bad) {
            size_t first = 0;
            while (std::isfinite(col[first])) first++;
            throw std::runtime_error(csv + ": non-finite " + k + " in " + std::to_string(bad) +
                                     " row(s), first at data row " + std::to_string(first + 1));
        }
    }
    return trk::fromCsv(c);
}

// Onset F1 / precision after warm-up with the device scoring (the scorer's latency estimate and greedy matching).
void onsetF1(const trk::Run& r, const std::vector<bs::GtHit>& gt, std::map<std::string, double>& v) {
    std::vector<bs::OnsetDetection> det;
    for (size_t i = 0; i < r.t.size(); i++) {
        const bool on = r.onset[i] > 0, prev = i > 0 && r.onset[i - 1] > 0;
        if (on && !prev && r.t[i] >= trk::WARMUP_S) det.push_back({r.tMs[i], r.onset[i]});
    }
    const double end = r.t.back();
    std::vector<bs::GtHit> hits;
    for (const auto& h : gt)
        if (trk::WARMUP_S <= h.time && h.time <= end) hits.push_back(h);
    const std::optional<double> lat = bs::estimate_audio_latency(det, hits, end * 1000);
    v["lat"] = lat ? *lat : NaN;
    if (!lat || !(bs::PLAUSIBLE_LATENCY_MIN <= *lat && *lat <= bs::PLAUSIBLE_LATENCY_MAX)) {
        v["f1"] = v["prec"] = v["f1_50"] = NaN;
        return;
    }
    const std::vector<double> ref = bs::dedup_strong_onsets(hits);
    std::vector<double> est;
    for (const auto& d : det) est.push_back((d.timestamp_ms - *lat) / 1000);
    const bs::EventF1 r100 = bs::match_events_f1(est, ref, bs::ONSET_TOLERANCE_SEC);
    const bs::EventF1 r50 = bs::match_events_f1(est, ref, 0.05);
    v["f1"] = r100.f1;
    v["prec"] = r100.precision;
    v["f1_50"] = r50.f1;
}

void drumMetrics(const trk::Run& r, const bs::DrumLabels& labels, std::map<std::string, double>& v) {
    const double end = r.t.back();
    const std::vector<bs::Detection> det = trk::onsetEdges(r);
    const bs::DrumScore d = bs::score_drums(det, labels.window(trk::WARMUP_S, end), end - trk::WARMUP_S);
    v["kick_r50"] = d.kick_r50;
    v["kick_r30"] = d.kick_r30;
    v["snare_r50"] = d.snare_r50;
    v["on_drum"] = d.on_drum;
    v["drum_f"] = d.drum_f;
    v["lone_hat"] = d.lone_hat;
    v["det_per_s"] = d.det_per_s;
    v["drum_lag"] = d.lag_ms ? *d.lag_ms : NaN;
}

TrackResult evalTrack(const std::string& stem, const Args& a, const std::string& ffmpeg,
                      const std::vector<Build>& builds, const std::string& tmpRoot) {
    TrackResult out;
    const std::string dir = tmpRoot + "/" + stem;
    try {
        fs::create_directories(dir);
        const fs::path corpus = a.corpus;
        const fs::path consensus = corpus / (stem + SUFFIX);
        const std::vector<bs::GtHit> gt = bs::load_consensus_onsets(consensus);
        std::vector<double> strong;
        for (const auto& h : gt)
            if (h.strength >= trk::STRONG) strong.push_back(h.time);
        std::sort(strong.begin(), strong.end());
        double gtBpm = NaN;
        const fs::path pgt = corpus / (stem + ".pattern_gt.json");
        if (fs::exists(pgt)) {
            const bs::json::Value p = bs::json::parse_file(pgt);
            const bs::json::Value* b = p.find("groundTruthBpm");
            if (b && b->truthy()) gtBpm = b->as_number();
        }
        const bool hasGtBpm = std::isfinite(gtBpm);
        const bs::DrumLabels drums = bs::load_drum_labels(bs::drum_label_path(corpus, stem), consensus);
        const std::string pcm = dir + "/" + stem + ".pcm";
        const consistency::Repetition rep = consistency::findRepetition(
            gate::decodeTrackClean(ffmpeg, (corpus / (stem + ".mp3")).string(), pcm, a.levelDb));
        char line[256];
        std::snprintf(line, sizeof line, "# %s: repeat lag %.3f s", stem.c_str(), rep.lagS);
        std::string head = line;
        if (hasGtBpm) {
            std::snprintf(line, sizeof line, ", a 4-beat bar is %.3f s", 240.0 / gtBpm);
            head += line;
        }
        out.lines.push_back(head);
        for (double fps : a.fps) {
            std::string row;
            {
                char b[64];
                std::snprintf(b, sizeof b, "%-32s %5.0f ", stem.c_str(), fps);
                row = b;
            }
            for (size_t bi = 0; bi < builds.size(); bi++) {
                const Build& build = builds[bi];
                const std::string csv = dir + "/" + stem + "_" + build.name + ".csv";
                std::vector<std::string> argv = {build.exe, pcm, csv, pyFloat(fps), pyFloat(a.jitter),
                                                 std::to_string(a.seed)};
                if (build.name == "new") {
                    argv.insert(argv.end(), a.harnessArgs.begin(), a.harnessArgs.end());
                    argv.insert(argv.end(), a.harnessOpt.begin(), a.harnessOpt.end());
                }
                const gate::Run h = gate::run(argv, dir + "/harness_" + build.name);
                char label[96];
                std::snprintf(label, sizeof label, "%s@%.0ffps", stem.c_str(), fps);
                if (h.exitCode != 0)
                    throw std::runtime_error(std::string(label) + " (" + build.name + "): harness exit " +
                                             std::to_string(h.exitCode) + ": " + tail(h.err + h.out, 2000));
                trk::Run r;
                try {
                    r = readRun(csv);
                } catch (const std::exception& e) {
                    throw std::runtime_error(std::string(label) + " (" + build.name + "): " + e.what());
                }
                RunScore s;
                s.label = label;
                s.hasGtBpm = hasGtBpm;
                const trk::Rhythm rh = trk::evaluate(r, strong);
                s.v["lock"] = rh.lock;
                s.v["excess"] = rh.excess;
                s.v["worst20s"] = rh.worst20s;
                s.v["recall"] = rh.recall;
                s.v["bpm"] = rh.bpm;
                onsetF1(r, gt, s.v);
                drumMetrics(r, drums, s.v);
                const consistency::Score c = consistency::score(trk::onsetEdges(r), rep, trk::WARMUP_S, r.t.back());
                s.v["rep"] = c.rep;
                s.v["rep_s"] = c.repS;
                s.v["rep_cov"] = c.coverage;
                s.v["rep_lag"] = c.lagS;
                s.repN = c.n;
                s.v["tempo"] = trk::tempoScore(r, gtBpm);
                const auto& v = s.v;
                char n[16];
                std::snprintf(n, sizeof n, "%5d", s.repN);
                row += (bi ? "  " : "") + fmt(v.at("kick_r50"), 8, 2) + " " + fmt(v.at("on_drum"), 9, 2) + " " +
                       fmt(v.at("drum_f"), 8, 3) + " " + fmt(v.at("snare_r50"), 7, 2) + " " + fmt(v.at("rep_s"), 8, 2) +
                       " " + fmt(v.at("rep_cov"), 7, 2) + " " + n + " " + fmt(v.at("excess"), 8, 2) + " " +
                       fmt(v.at("tempo"), 8, 2) + " " + fmt(v.at("worst20s"), 9, 2) + " " + fmt(v.at("recall"), 7, 2) +
                       " " + fmt(v.at("f1"), 7, 3) + " " + fmt(v.at("prec"), 8, 3) + " " + fmt(v.at("bpm"), 8, 1);
                out.runs[build.name].push_back(std::move(s));
            }
            out.lines.push_back(row);
        }
    } catch (const std::exception& e) {
        out.error = e.what();
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
    return out;
}

// np.nanmean: the mean of the values that aren't NaN; NaN when there are none.
double nanmean(const std::vector<RunScore>& rs, const std::string& k) {
    double s = 0;
    size_t n = 0;
    for (const auto& r : rs) {
        const double x = r.v.at(k);
        if (!std::isnan(x)) s += x, n++;
    }
    return n ? s / static_cast<double>(n) : NaN;
}

int usage(const char* argv0) {
    std::fprintf(stderr,
                 "usage: %s --harness PATH [--compare PATH] [--tracks STEM ...] [--fps F ...] [--jitter F] [--seed N] "
                 "[--ffmpeg PATH] [--jobs N] [--level-db DB] [--corpus DIR] [--harness-args V ...] "
                 "[--harness-opt=--name=value ...] [--min-excess F] [--min-tempo F] [--min-recall F] [--min-f1 F] "
                 "[--min-kick-recall F] [--min-on-drum F] [--min-drum-f F]\n",
                 argv0);
    return 2;
}

double number(const std::string& flag, const std::string& s) {
    size_t used = 0;
    double v = NaN;
    try {
        v = std::stod(s, &used);
    } catch (const std::exception&) {
        used = 0;
    }
    if (used == 0 || used != s.size()) throw std::runtime_error(flag + ": not a number: '" + s + "'");
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    Args a;
    try {
        for (int i = 1; i < argc; i++) {
            std::string k = argv[i];
            std::optional<std::string> inl;  // --key=value
            if (k.rfind("--", 0) == 0 && k.find('=') != std::string::npos) {
                inl = k.substr(k.find('=') + 1);
                k = k.substr(0, k.find('='));
            }
            auto val = [&]() -> std::string {
                if (inl) return *inl;
                if (i + 1 >= argc) throw std::runtime_error(k + " needs a value");
                return argv[++i];
            };
            // nargs="*": the values up to the next --option (or the one after '=').
            auto list = [&]() {
                std::vector<std::string> v;
                if (inl) v.push_back(*inl);
                else
                    while (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) v.push_back(argv[++i]);
                return v;
            };
            Floor* floor = nullptr;
            for (auto& f : a.floors)
                if (k == f.flag) floor = &f;
            if (floor) floor->value = number(k, val());
            else if (k == "--harness") a.harness = val();
            else if (k == "--compare") a.compare = val();
            else if (k == "--ffmpeg") a.ffmpeg = val();
            else if (k == "--corpus") a.corpus = val();
            else if (k == "--jitter") a.jitter = number(k, val());
            else if (k == "--level-db") a.levelDb = number(k, val());
            else if (k == "--seed") {
                const double s = number(k, val());
                if (s != std::floor(s)) throw std::runtime_error("--seed: not an integer");
                a.seed = static_cast<long>(s);
            } else if (k == "--jobs") {
                const double j = number(k, val());
                a.jobs = j < 1 ? 1u : static_cast<unsigned>(j);
            } else if (k == "--tracks") a.tracks = list();
            else if (k == "--fps") {
                a.fps.clear();
                for (const auto& s : list()) a.fps.push_back(number(k, s));
            } else if (k == "--harness-args") a.harnessArgs = list();
            else if (k == "--harness-opt") a.harnessOpt.push_back(val());
            else throw std::runtime_error("unknown argument " + k);
        }
        if (a.harness.empty()) throw std::runtime_error("--harness is required");
        if (a.fps.empty()) throw std::runtime_error("--fps: no loop rate");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return usage(argv[0]);
    }

    std::string ffmpeg;
    try {
        ffmpeg = gate::findFfmpeg(a.ffmpeg);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 2;
    }
    std::vector<std::string> stems = a.tracks;
    if (stems.empty() && fs::is_directory(a.corpus)) {
        const size_t ns = std::strlen(SUFFIX);
        for (const auto& e : fs::directory_iterator(a.corpus)) {
            const std::string n = e.path().filename().string();
            if (n.size() > ns && n.compare(n.size() - ns, std::string::npos, SUFFIX) == 0)
                stems.push_back(n.substr(0, n.size() - ns));
        }
        std::sort(stems.begin(), stems.end());
    }
    std::vector<Build> builds = {{"new", a.harness}};
    if (!a.compare.empty()) builds.push_back({"old", a.compare});

    std::string hdr;
    {
        char b[160];
        std::snprintf(b, sizeof b, "%-32s %5s ", "track", "fps");
        hdr = b;
        for (size_t bi = 0; bi < builds.size(); bi++) {
            const std::string p = builds[bi].name + ":";
            std::snprintf(b, sizeof b, "%8s %9s %8s %7s %8s %7s %5s %8s %8s %9s %7s %7s %8s %8s",
                          (p + "kR50").c_str(), (p + "onDrum").c_str(), (p + "drumF").c_str(), (p + "sR50").c_str(),
                          (p + "repS").c_str(), (p + "cov").c_str(), (p + "n").c_str(), (p + "exc").c_str(),
                          (p + "tmp").c_str(), (p + "worst").c_str(), (p + "rec").c_str(), (p + "f1").c_str(),
                          (p + "prec").c_str(), (p + "bpm").c_str());
            hdr += (bi ? "  " : "") + std::string(b);
        }
    }
    std::printf("%s\n", hdr.c_str());
    std::fflush(stdout);

    const char* tmpEnv = std::getenv("TMPDIR");
    std::string tmpl = std::string(tmpEnv && *tmpEnv ? tmpEnv : "/tmp") + "/corpus_gate.XXXXXX";
    if (!mkdtemp(tmpl.data())) {
        std::perror("mkdtemp");
        return 2;
    }
    // Tracks run --jobs at a time; each track's lines print in corpus order as soon as it and those before it are done.
    std::vector<TrackResult> results(stems.size());
    std::vector<char> done(stems.size(), 0);
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < std::min<size_t>(a.jobs, stems.size()); t++)
        pool.emplace_back([&] {
            for (size_t i; (i = next++) < stems.size();) {
                TrackResult r = evalTrack(stems[i], a, ffmpeg, builds, tmpl);
                {
                    std::lock_guard<std::mutex> lk(mu);
                    results[i] = std::move(r);
                    done[i] = 1;
                }
                cv.notify_all();
            }
        });
    std::map<std::string, std::vector<RunScore>> summary;
    for (const auto& b : builds) summary[b.name];
    std::vector<std::string> errors;
    for (size_t i = 0; i < stems.size(); i++) {
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return done[i] != 0; });
        }
        const TrackResult& r = results[i];
        for (const auto& l : r.lines) std::printf("%s\n", l.c_str());
        if (!r.error.empty()) {
            std::printf("%-32s ERROR %s\n", stems[i].c_str(), r.error.c_str());
            errors.push_back(stems[i] + ": " + r.error);
        } else {
            for (const auto& [b, rs] : r.runs) summary[b].insert(summary[b].end(), rs.begin(), rs.end());
        }
        std::fflush(stdout);
    }
    for (auto& t : pool) t.join();
    fs::remove_all(tmpl);

    std::printf("\n");
    for (const auto& b : builds) {
        const auto& rs = summary[b.name];
        auto m = [&](const char* k, int prec) { return fmt(nanmean(rs, k), 0, prec); };
        const char* n = b.name.c_str();
        std::printf("%s: DRUMS mean kickR@50 %s  kickR@30 %s  onDrum %s  drumF %s  snareR@50 %s (provisional, #284)  "
                    "loneHat %s  det/s %s  lag %s ms\n",
                    n, m("kick_r50", 3).c_str(), m("kick_r30", 3).c_str(), m("on_drum", 3).c_str(),
                    m("drum_f", 3).c_str(), m("snare_r50", 3).c_str(), m("lone_hat", 3).c_str(),
                    m("det_per_s", 2).c_str(), m("drum_lag", 0).c_str());
        const size_t scored = static_cast<size_t>(
            std::count_if(rs.begin(), rs.end(), [](const RunScore& r) { return std::isfinite(r.v.at("rep")); }));
        std::printf("%s: REPEAT mean rep %s  repS %s  coverage %s  scored runs %zu/%zu  (#340: does repeated audio get "
                    "repeated light)\n",
                    n, m("rep", 3).c_str(), m("rep_s", 3).c_str(), m("rep_cov", 3).c_str(), scored, rs.size());
        std::printf("%s: mean lock %s  mean excess %s  mean tempo %s  mean worst20s %s  mean recall %s  mean F1 %s  "
                    "mean prec %s  mean F1@50 %s\n",
                    n, m("lock", 3).c_str(), m("excess", 3).c_str(), m("tempo", 3).c_str(), m("worst20s", 3).c_str(),
                    m("recall", 3).c_str(), m("f1", 3).c_str(), m("prec", 3).c_str(), m("f1_50", 3).c_str());
    }

    // The gate: floors on the new build's corpus means; a non-finite per-run value of a floored key fails outright.
    std::vector<std::string> failed;
    if (stems.empty()) failed.push_back("no tracks in " + a.corpus);
    if (!errors.empty()) failed.push_back(std::to_string(errors.size()) + " track(s) failed to run or score");
    for (const auto& f : a.floors) {
        if (!f.value) continue;
        std::vector<const RunScore*> runs;
        for (const auto& r : summary["new"])
            if (std::string(f.key) != "tempo" || r.hasGtBpm) runs.push_back(&r);
        std::string bad;
        size_t nbad = 0;
        for (const auto* r : runs)
            if (!std::isfinite(r->v.at(f.key))) bad += (nbad++ ? ", " : "") + r->label;
        if (nbad) {
            failed.push_back("non-finite " + std::string(f.key) + " in " + std::to_string(nbad) + " run(s): " + bad);
            continue;
        }
        double s = 0;
        for (const auto* r : runs) s += r->v.at(f.key);
        const double mean = runs.empty() ? NaN : s / static_cast<double>(runs.size());
        if (!std::isfinite(mean) || mean < *f.value)
            failed.push_back("mean " + std::string(f.key) + " " + fmt(mean, 0, 3) + " < floor " + fmt(*f.value, 0, 3));
    }
    for (const auto& e : errors) std::printf("[GATE FAIL] %s\n", e.c_str());
    for (const auto& msg : failed) std::printf("[GATE FAIL] %s\n", msg.c_str());
    return failed.empty() ? 0 : 1;
}
