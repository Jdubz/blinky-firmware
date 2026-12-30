// Does the trained hit nudge model improve the pattern lock? The model's say (nudge_apply.h) on the lock's predictions,
// replayed on the ESP32-S3's microphone recordings of the 18 reviewed tracks (docs/HIT_NUDGE_DESIGN_2026_12.md section 6).
//
//   nudge_sim rows  HARNESS NUDGE_DATA CORPUS REC OUT TRACK TRIM FIRMWARE   one replay: OUT/<track>@<trim>.{csv,plr,at}
//   nudge_sim judge SONGS ROWS SCORES CORPUS OUT TESTSCORES                 the verdict
//
// REC holds <track>-esp32s3.{wav,json}, the box's recordings (never published). TRIM: samples dropped from a recording's
// start; one replay is noisy per track (up to 0.05), so 0, 53 and 131 are averaged. SONGS, ROWS and SCORES are
// nudge_judge's: the validation songs set every constant. TESTSCORES: the same training runs' scores on OUT's rows
// (nudge_set.py score).
//
// The rule (written 2026-12-30, before the model scored any of the 18). The training run missed nudge_judge's first
// condition (AUC 0.898 of 0.900); the owner asked for this measurement of what that condition stood for. The network on
// all songs, its three training runs averaged, against the lock alone, paired over the tracks. All three:
//   1. Pattern lock (PL_f, bar null): the mean gain at least 0.03, its 95% interval above 0. (The simulated "good" model
//      gave 0.055.)
//   2. Tracks that lock well aren't hurt: over the 9 with the best lock today, the mean change is above -0.01.
//   3. It takes the model: the gain over the same rule fed only the lock's own estimate has its interval above 0.
// A miss ends this model. A pass earns a report-only build on the chip, nothing more: these tracks also fitted pHit, and
// the predictions are corrected after the fact. Reported, not judged: the weighted sum, the network without the cap, each
// track, and the shares of drums predicted and of predictions right.
//
// Build: g++ -std=c++17 -O2 -pthread -DBLINKY_HOST_HARNESS -DARDUINO_ARCH_NRF52 -DBLINKY_PLATFORM_NRF52840 -Iblinky-simulator/include -Iblinky-things -Icorpus/cpp -Itests/tracker tests/tracker/nudge_sim.cpp -o build/nudge_sim
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <optional>

#include "blinky_scoring/labels.h"
#include "blinky_scoring/pattern_lock.h"
#include "blinky_scoring/pattern_lock_score.h"
#include "gate_io.h"
#include "nudge_apply.h"
#include "nudge_files.h"
#include "pcm_replay.h"
#include "pl_cycles.h"
#include "study_run.h"
#include "study_stats.h"

namespace {
namespace fs = std::filesystem;
namespace bs = blinky_scoring;
using judge::number;
using judge::split;

const char* const CHIP = "esp32s3";
constexpr int PREDICTOR = 4;        // PatternLockSignal::PREDICTOR
constexpr double TOL_S = 0.05;
constexpr double GAIN_MIN = 0.03, HARM_MAX = 0.01;
constexpr size_t WELL_LOCKED = 9;

double nearest(const std::vector<double>& sorted, double x) {
    const auto i = std::lower_bound(sorted.begin(), sorted.end(), x);
    double d = 1e9;
    if (i != sorted.end()) d = *i - x;
    if (i != sorted.begin()) d = std::min(d, x - *(i - 1));
    return d;
}
void writeDrums(const std::string& path, const std::vector<double>& t, double shift, const std::vector<double>& more = {}) {
    std::vector<double> x = t;
    x.insert(x.end(), more.begin(), more.end());
    std::sort(x.begin(), x.end());
    std::ofstream f(path);
    f << "{\"onsets\": [";
    bool first = true;
    for (double s : x) {
        if (s - shift < 0) continue;   // before the recording
        f << (first ? "" : ", ") << "{\"time\": " << s - shift << ", \"type\": \"kick\"}";
        first = false;
    }
    f << "]}\n";
    if (!f) throw std::runtime_error("cannot write " + path);
}

int makeRows(char** a) {
    const std::string harness = a[2], data = a[3], corpus = a[4], rec = a[5], out = a[6], track = a[7], sha = a[9];
    const int trim = static_cast<int>(number(a[8], "TRIM"));
    const std::string name = track + "@" + std::to_string(trim), tmp = out + "/tmp-" + name;
    fs::create_directories(tmp);
    auto prepare = [&](const std::string& t) {
        fs::create_directories(tmp + "/" + t);
        return pcmr::prepareRecording(gate::findFfmpeg(""), corpus + "/" + t + ".mp3", rec + "/" + t + "-" + CHIP, tmp + "/" + t);
    };
    const pcmr::Recording r = prepare(track);
    std::vector<std::string> names{track};
    std::vector<pcmr::Delay> delays{r.delay};
    for (const char* t : {"trance-party", "techno-machine-drum", "techno-minimal-01"})   // clear delays: the rig's
        if (t != track) names.push_back(t), delays.push_back(prepare(t).delay);
    pcmr::resolveRig(names, delays);
    const double shift = pcmr::shiftOf(r.seekS, delays[0]) + static_cast<double>(trim) / pcmr::RATE;
    const std::string pcm = gate::slurp(r.pcm).substr(2 * static_cast<size_t>(trim)), base = tmp + "/r", kept = out + "/" + name;
    std::ofstream(tmp + "/in.pcm", std::ios::binary) << pcm;
    const auto truth = bs::load_truth(corpus, track, r.trackS);
    // the reviews: a minor hit is neither a drum nor an empty place, so two of the sources disagree on it
    writeDrums(tmp + "/yes.json", truth.anchors.t, shift);
    writeDrums(tmp + "/all.json", truth.anchors.t, shift, truth.minor);
    auto must = [&](const std::vector<std::string>& cmd) {
        const auto h = gate::run(cmd, tmp + "/log");
        if (h.exitCode) throw std::runtime_error(name + ": " + cmd[0] + ": " + h.err);
    };
    must({harness, tmp + "/in.pcm", base + ".csv", "60", "--pl-record=" + kept + ".plr", "--nudge-dump=" + base + ".lock", "--snare-dump=" + base + ".cand"});
    must({data, "--record=" + kept + ".plr", "--variant=" + std::to_string(PREDICTOR), "--lock=" + base + ".lock", "--candidates=" + base + ".cand",
          "--labels=" + tmp + "/yes.json", "--mix=" + tmp + "/all.json", "--stem=" + tmp + "/yes.json", "--seconds=" + std::to_string(pcm.size() / 2 / pcmr::RATE),
          "--song=" + name, "--firmware=" + sha, "--config=esp32s3,recordings", "--out=" + kept + ".csv"});
    std::ofstream(kept + ".at") << std::to_string(shift) << ' ' << std::to_string(r.trackS) << '\n';
    fs::remove_all(tmp);
    return 0;
}

// The chance of a drum at the lock's own estimate, by the validation songs' rate in 20 steps; none (-1) on its own.
struct ByEstimate {
    double n[21] = {0}, y[21] = {0};
    static int step(double e) { return e < 0 ? 20 : std::min(19, static_cast<int>(e * 20)); }
    void add(double e, bool drum) { n[step(e)]++, y[step(e)] += drum; }
    double at(double e) const { return (y[step(e)] + 1) / (n[step(e)] + 2); }
};

struct Cell { double pl = 0, right = 0, ahead = 0, lockRight = 0, lockAhead = 0; };   // the last two: in locked cycles alone
struct Track {
    double shift = 0, trackS = 0;
    std::vector<plc::Record> recs;
    std::vector<bs::Cycle> cycles;                      // the lock's, on the track's clock
    std::vector<std::vector<nudge::Place>> places;      // per cycle
    std::vector<std::vector<double>> loose;             // its predictions at places without a row (the recording's end)
    std::vector<std::vector<size_t>> row;               // each place's row
    std::vector<double> estimate;
    bs::Truth truth;
};

Track readTrack(const std::string& base, const std::string& corpus, const std::string& track) {
    Track t;
    std::istringstream at(gate::slurp(base + ".at"));
    if (!(at >> t.shift >> t.trackS)) throw std::runtime_error(base + ".at: not a shift and a length");
    t.truth = bs::load_truth(corpus, track, t.trackS);
    t.recs = plc::readRecords(base + ".plr", PREDICTOR);
    t.cycles = plc::placeCycles(t.recs, plc::KICK_EVENT_S);
    for (auto& c : t.cycles) {
        c.start += t.shift;
        for (double& x : c.times) x += t.shift;
    }
    t.places.resize(t.recs.size()), t.row.resize(t.recs.size()), t.loose.resize(t.recs.size());
    std::ifstream f(base + ".csv");
    std::string line;
    std::getline(f, line), std::getline(f, line);
    const auto head = split(line);
    auto col = [&](const std::string& n) {
        const auto it = std::find(head.begin(), head.end(), n);
        if (it == head.end()) throw std::runtime_error(base + ".csv: no column " + n);
        return static_cast<size_t>(it - head.begin());
    };
    const size_t cycle = col("cycle"), place = col("place"), places = col("places"), when = col("at"), est = col("estimate"), p1 = col("p1"), off1 = col("off1"), p2 = col("p2");
    std::vector<int> n(t.recs.size(), 0);
    for (size_t i = 0; std::getline(f, line); i++) {
        const auto v = split(line);
        const size_t c = static_cast<size_t>(number(v.at(cycle), base)) - 1;
        if (c >= t.recs.size() || static_cast<size_t>(number(v.at(place), base)) != t.places[c].size()) throw std::runtime_error(base + ": a place out of order");
        nudge::Place p;
        p.at = number(v[when], base) / plc::FRAMES_PER_S - plc::KICK_EVENT_S + t.shift;
        for (size_t k = 0; k < 8; k++) p.back.push_back({number(v[p1 + k * (p2 - p1)], base), number(v[off1 + k * (p2 - p1)], base) / plc::FRAMES_PER_S});
        n[c] = static_cast<int>(number(v[places], base));
        t.places[c].push_back(p), t.row[c].push_back(i), t.estimate.push_back(number(v[est], base));
    }
    for (size_t c = 0; c < t.recs.size(); c++) {
        const auto& r = t.recs[c];
        for (size_t b = 0; b < r.bins.size(); b++) {
            const size_t j = n[c] ? static_cast<size_t>(std::lround(static_cast<double>(r.bins[b]) / r.len * n[c]) % n[c]) : 0;   // nudge_rows.h's place of a bin
            (j < t.places[c].size() ? t.places[c][j].own : t.loose[c]).push_back(t.cycles[c].times[b]);
        }
    }
    return t;
}

// The nudge simulation's scoring (section 2): pattern lock with the bar null, and what the predictions are worth.
Cell scoreCycles(const Track& t, const std::vector<bs::Cycle>& cyc) {
    std::vector<double> A = t.truth.anchors.t, M = t.truth.minor, starts, bounds;
    std::sort(A.begin(), A.end()), std::sort(M.begin(), M.end());
    const double from = t.shift + bs::PL_WARMUP_S, end = std::min(cyc.back().start, t.trackS);
    for (double w : bs::span_window_starts(end)) if (w >= from) starts.push_back(w);
    for (const auto& b : t.truth.bnd) if (b.t >= from && b.t < end) bounds.push_back(b.t);
    std::sort(bounds.begin(), bounds.end());
    const auto null = bs::bar_cycles(cyc, 1, t.truth.grid.origin_s, t.truth.grid.beat_s);
    Cell c;
    c.pl = bs::pattern_lock(cyc, t.truth.anchors.t, bounds, starts, end, 1, {}, nullptr, std::nullopt, bs::TAU_CAP_S,
                            t.truth.minor.empty() ? nullptr : &t.truth.minor, &null, t.truth.q).micro[0].PL;
    for (int locked = 0; locked < 2; locked++) {
        std::vector<double> P;
        for (size_t i = 0; i < cyc.size(); i++)
            if (!locked || t.recs[i].lock)
                for (double x : cyc[i].times) if (i + 1 == cyc.size() || x < cyc[i + 1].start) P.push_back(x);
        std::sort(P.begin(), P.end());
        double said = 0, right = 0, drums = 0, ahead = 0;
        for (double x : P)
            if (x >= from && x <= end) {
                const bool drum = nearest(A, x) <= TOL_S;
                if (drum || nearest(M, x) > TOL_S) said++, right += drum;
            }
        for (double x : A) if (x >= from && x <= end) drums++, ahead += nearest(P, x) <= TOL_S;
        (locked ? c.lockRight : c.right) = said ? right / said : 0;
        (locked ? c.lockAhead : c.ahead) = drums ? ahead / drums : 0;
    }
    return c;
}
Cell withSay(const Track& t, const nudge::Say& say, const std::vector<double>& chance) {
    auto cyc = t.cycles;
    for (size_t c = 0; c < cyc.size(); c++) {
        auto places = t.places[c];
        for (size_t j = 0; j < places.size(); j++) places[j].chance = chance.at(t.row[c][j]);
        cyc[c].times = nudge::predictions(say, places);
        cyc[c].times.insert(cyc[c].times.end(), t.loose[c].begin(), t.loose[c].end());
        std::sort(cyc[c].times.begin(), cyc[c].times.end());
    }
    return scoreCycles(t, cyc);
}

std::string line(const char* name, const pls::Summary& s) {
    char b[200];
    std::snprintf(b, sizeof b, "  %-44s %+.3f [%+.3f, %+.3f]  up %d, down %d", name, s.mean, s.lo, s.hi, s.won, s.lost);
    return b;
}

int verdict(char** a) {
    const auto songs = judge::readSongs(a[2]);
    const std::string rowsDir = a[3], scoresDir = a[4], corpus = a[5], out = a[6], testDir = a[7];
    std::string made, madeTest;
    std::map<std::string, judge::Rows> val, all, test;
    for (const auto& [song, info] : songs)
        if (info.part != "train") {
            all[song] = judge::readRows(rowsDir + "/" + song + ".csv", song, made);
            if (info.part == "val") val[song] = all[song];
        }
    std::map<std::string, std::vector<std::string>> replays;   // track: its replays' names
    for (const auto& e : fs::directory_iterator(out))
        if (e.path().extension() == ".csv") {
            const std::string name = e.path().stem().string();
            test[name] = judge::readRows(e.path().string(), name, madeTest);
            replays[name.substr(0, name.find('@'))].push_back(name);
        }
    if (made.substr(0, made.find(' ')) != madeTest.substr(0, madeTest.find(' '))) throw std::runtime_error("trained on " + made + ", tested on " + madeTest);
    if (replays.size() != 18) throw std::runtime_error(std::to_string(replays.size()) + " tracks, not 18");
    for (const auto& [t, r] : replays) if (r.size() != 3) throw std::runtime_error(t + ": " + std::to_string(r.size()) + " replays, not 3");

    std::map<std::string, Track> tracks;
    for (const auto& [t, names] : replays) for (const auto& n : names) tracks.emplace(n, readTrack(out + "/" + n, corpus, t));
    std::map<std::string, std::map<std::string, Cell>> arms;   // arm: track: the mean
    auto add = [&](const std::string& arm, const std::string& track, const Cell& c, double w) {
        Cell& m = arms[arm][track];
        m.pl += w * c.pl, m.right += w * c.right, m.ahead += w * c.ahead, m.lockRight += w * c.lockRight, m.lockAhead += w * c.lockAhead;
    };
    for (const auto& [t, names] : replays) for (const auto& n : names) add("lock", t, scoreCycles(tracks.at(n), tracks.at(n).cycles), 1.0 / 3);

    ByEstimate by;
    for (const auto& [song, r] : val) for (const auto& p : r.places) by.add(p.estimate, p.label);
    std::vector<nudge::Seen> seen;
    for (const auto& [song, r] : val) for (const auto& p : r.places) seen.push_back({p.predicted != 0, p.label != 0, by.at(p.estimate)});
    const nudge::Say own = nudge::fit(seen);
    std::printf("the lock on the validation songs: a predicted place is a drum %.3f of the time, an empty one %.3f\n", 1 / (1 + std::exp(-own.yes)), 1 / (1 + std::exp(-own.no)));
    for (const auto& [t, names] : replays)
        for (const auto& n : names) {
            std::vector<double> chance;
            for (double e : tracks.at(n).estimate) chance.push_back(by.at(e));
            add("estimate", t, withSay(tracks.at(n), own, chance), 1.0 / 3);
        }

    int most = 0;
    std::vector<judge::Run> runs;
    for (const auto& e : fs::directory_iterator(scoresDir))
        if (e.path().extension() == ".csv") {
            // the file's name is the run's: <model>-<songs>-<seed>
            const auto v = split(e.path().stem().string(), '-');
            most = std::max(most, static_cast<int>(number(v.at(1), e.path().string())));
        }
    for (const char* model : {"net", "sum"})
        for (int seed = 0; seed < 3; seed++) {
            const std::string file = "/" + std::string(model) + "-" + std::to_string(most) + "-" + std::to_string(seed) + ".csv";
            const judge::Run r = judge::readRun(scoresDir + file, all), q = judge::readRun(testDir + file, test);
            seen.clear();
            for (const auto& [song, rows] : val)
                for (size_t i = 0; i < rows.places.size(); i++) seen.push_back({rows.places[i].predicted != 0, rows.places[i].label != 0, r.score.at(song)[i]});
            for (double cap : {nudge::CAP, 1e9}) {
                const nudge::Say say = nudge::fit(seen, cap);
                const std::string arm = std::string(model) + (cap > 100 ? ", no cap" : "");
                std::printf("%s, run %d: the cut is a chance of %.3f\n", arm.c_str(), seed, 1 / (1 + std::exp(-say.cut)));
                for (const auto& [t, names] : replays) for (const auto& n : names) add(arm, t, withSay(tracks.at(n), say, q.score.at(n)), 1.0 / 9);
            }
        }

    std::vector<std::string> order;
    for (const auto& [t, c] : arms["lock"]) order.push_back(t);
    std::sort(order.begin(), order.end(), [&](const auto& x, const auto& y) { return arms["lock"][x].pl > arms["lock"][y].pl; });
    auto of = [&](const std::string& arm, size_t n, double Cell::*m) {
        std::vector<double> v;
        for (size_t i = 0; i < n; i++) v.push_back(arms[arm][order[i]].*m);
        return v;
    };
    std::printf("\n%-28s %6s %6s %6s %6s %6s\n", "pattern lock, best first", "lock", "est.", "net", "no cap", "sum");
    for (const auto& t : order)
        std::printf("%-28s %6.3f %6.3f %6.3f %6.3f %6.3f\n", t.c_str(), arms["lock"][t].pl, arms["estimate"][t].pl, arms["net"][t].pl, arms["net, no cap"][t].pl, arms["sum"][t].pl);
    std::printf("\n%-14s %8s %8s %8s %14s %14s\n", "mean over 18", "PL", "right", "ahead", "locked: right", "ahead");
    for (const auto& [arm, c] : arms)
        std::printf("%-14s %8.3f %8.3f %8.3f %14.3f %14.3f\n", arm.c_str(), pls::mean(of(arm, 18, &Cell::pl)), pls::mean(of(arm, 18, &Cell::right)), pls::mean(of(arm, 18, &Cell::ahead)),
                    pls::mean(of(arm, 18, &Cell::lockRight)), pls::mean(of(arm, 18, &Cell::lockAhead)));
    std::printf("\npattern lock, change [95%% interval over tracks]\n");
    const auto L = of("lock", 18, &Cell::pl), E = of("estimate", 18, &Cell::pl), N = of("net", 18, &Cell::pl);
    const auto gain = pls::summarize(N, L), over = pls::summarize(N, E), well = pls::summarize(of("net", WELL_LOCKED, &Cell::pl), of("lock", WELL_LOCKED, &Cell::pl));
    std::printf("%s\n%s\n%s\n", line("1. the network less the lock", gain).c_str(), line("2. the same, the 9 that lock best", well).c_str(), line("3. the network less the estimate's rule", over).c_str());
    std::printf("%s\n%s\n%s\n", line("the estimate's rule less the lock", pls::summarize(E, L)).c_str(), line("the sum less the lock", pls::summarize(of("sum", 18, &Cell::pl), L)).c_str(),
                line("the network without the cap less the lock", pls::summarize(of("net, no cap", 18, &Cell::pl), L)).c_str());
    const bool one = gain.mean >= GAIN_MIN && gain.lo > 0, two = well.mean > -HARM_MAX, three = over.lo > 0;
    std::printf("1 %s, 2 %s, 3 %s: %s\n", one ? "passes" : "FAILS", two ? "passes" : "FAILS", three ? "passes" : "FAILS", one && two && three ? "PASS" : "FAIL");
    return one && two && three ? 0 : 3;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string what = argc > 1 ? argv[1] : "";
        if (what == "rows" && argc == 10) return makeRows(argv);
        if (what == "judge" && argc == 8) return verdict(argv);
        throw std::runtime_error("rows HARNESS NUDGE_DATA CORPUS REC OUT TRACK TRIM FIRMWARE | judge SONGS ROWS SCORES CORPUS OUT TESTSCORES");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nudge_sim: %s\n", e.what());
        return 1;
    }
}
