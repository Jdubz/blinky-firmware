// The lock's rule (plan 5.3k): today's (3 hits in a row on, 8 misses in a row off, an unmatched event a miss) against
// the evidence rules (LOCK_STRICT, LOCK_SCORED: the predictions judged alone, against the chance level). Two parts:
//   the lock   the firmware's PatternLockSignal replayed on the inputs a harness run logged (LOCKLOG), once per rule, so
//              the predictions are the same: U on the tracker's cycles and the time locked on false cycles
//   the system the whole tracker per rule (--pl-lock-rule), the vote's memory reading its lock: drum F, kickR50, rep
// The rule, its numbers and what each means are the plan's, written before any number.
//
//   lock_rule_study --harness H --log-harness HL --corpus corpus/edm --tmp DIR [--pcm-dir D --chip nrf52840|esp32s3]
// HL: the harness built with -DLOCKLOG from a tree with the lock's inputs logged (one line per call; docs plan 5.3k).
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "audio/PatternLockSignal.h"
#include "blinky_scoring/drum_scoring.h"
#include "blinky_scoring/labels.h"
#include "blinky_scoring/pattern_lock_score.h"
#include "consistency.h"
#include "gate_io.h"
#include "pcm_replay.h"
#include "pl_cycles.h"
#include "study_stats.h"
#include "tracker_metrics.h"

namespace fs = std::filesystem;
namespace bs = blinky_scoring;

constexpr double FPS = 62.5, LEVEL_DB = -50.0, WARM_S = 10.0, STEP_S = 0.25, AHEAD_S = 4.0, TOL_S = 0.05;
constexpr double RIGHT = 0.5, WRONG = 0.0, DOWN = 0.05;
constexpr int MIN_PRED = 3, MAX_DOWN = 3, RULES = 3, PHASES = 4;
constexpr double FALSE_CYCLES[] = {1.777, 3.46}, FALSE_MAX = 0.05;
const char* const NAME[RULES] = {"today", "strict", "scored"};
const char* const METRIC[] = {"drumF", "kickR50", "rep", "repS"};

struct Ev {
    char k;
    uint32_t f;
    double a = 0, b = 0;
};
struct Track {
    std::string stem, pcm;
    double shift = 0, trackS = 0, seek = 0, endA = 0;
    pcmr::Delay delay;
    consistency::Repetition rep;
    std::optional<bs::Truth> truth;
    std::vector<double> labels, minor;   // kicks and snares; the minor hits
    double U[RULES] = {0}, onRight[RULES] = {0}, onWrong[RULES] = {0}, falseOn[RULES] = {0}, lockOn[RULES] = {0};
    double right = 0, wrong = 0;   // shares of the judged time
    std::array<double, 4> sys[RULES];
    std::string err;
};

static bool nearAny(const std::vector<double>& v, double t) {
    const auto it = std::lower_bound(v.begin(), v.end(), t - TOL_S);
    return it != v.end() && *it <= t + TOL_S;
}
static std::vector<Ev> readLog(const std::string& path) {
    std::vector<Ev> e;
    std::ifstream in(path);
    for (std::string s; std::getline(in, s);) {
        if (s.empty() || !std::strchr("FKRSCY", s[0])) continue;
        Ev x;
        char k;
        std::istringstream q(s);
        q >> k >> x.f >> x.a >> x.b;
        x.k = k;
        e.push_back(x);
    }
    if (e.empty()) throw std::runtime_error("an empty lock log");
    return e;
}

struct Replay {
    uint32_t first = 0;
    std::vector<uint8_t> on;     // per frame from `first`
    std::vector<double> pred;    // predicted hits, frames from `first`, each cycle's cut at the next one's start
};
// P > 0: fixed cycles of P frames from `phase` frames in place of the tracker's.
static Replay replay(const std::vector<Ev>& log, int rule, double P = 0, double phase = 0) {
    auto pl = std::make_unique<PatternLockSignal>();
    pl->setLockRule(static_cast<uint8_t>(rule));
    static thread_local float a[PatternLockSignal::MAX_BINS], b[PatternLockSignal::MAX_BINS];
    Replay r;
    r.first = log.front().f;
    uint32_t f = r.first;
    bool open = false;
    double next = phase;
    const auto cycle = [&](uint32_t at, double back, double period) {
        pl->onCycle(at, static_cast<float>(back), static_cast<float>(period), a, b);
        const double s = static_cast<double>(at - r.first) - pl->cycleBack();
        while (!r.pred.empty() && r.pred.back() >= s) r.pred.pop_back();
        for (int j = 0; j < pl->len(); j++)
            if (pl->predicted(j)) r.pred.push_back(s + j * static_cast<double>(pl->cyclePeriod()) / pl->len());
    };
    const auto endFrame = [&] {
        if (!open) return;
        if (P > 0) {
            const double x = f - r.first;
            if (x >= next + 1) {
                while (x >= next + P + 1) next += P;
                cycle(f, x - next, P);
                next += P;
            }
        }
        r.on.resize(f - r.first + 1, r.on.empty() ? 0 : r.on.back());
        r.on.back() = pl->locked();
    };
    for (const auto& e : log) switch (e.k) {
        case 'F': endFrame(); f = e.f; open = true; pl->onFrame(f); break;
        case 'Y': if (P <= 0) cycle(e.f, e.a, e.b); break;
        case 'K': pl->onKick(e.f); break;
        case 'R': pl->reject(e.f); break;
        case 'S': pl->onSnare(e.f); break;
        default: pl->onCandidate(e.f, static_cast<float>(e.a));
    }
    endFrame();
    return r;
}
static double onShare(const Replay& r) {
    double n = 0, s = 0;
    for (size_t i = static_cast<size_t>(WARM_S * FPS); i < r.on.size(); i++) n++, s += r.on[i];
    return n > 0 ? s / n : 0;
}

static void theLock(Track& t, const std::vector<Ev>& log) {
    Replay r[RULES];
    for (int k = 0; k < RULES; k++) {
        r[k] = replay(log, k);
        t.lockOn[k] = onShare(r[k]);
        if (r[k].pred != r[0].pred) throw std::runtime_error("the rules' predictions differ");
    }
    std::vector<double> p;
    for (double x : r[0].pred) p.push_back(x / FPS + t.shift - plc::KICK_EVENT_S);
    double nR = 0, nW = 0, onR[RULES] = {0}, onW[RULES] = {0};
    const double end = std::min(static_cast<double>(r[0].on.size()) / FPS + t.shift, t.trackS);
    for (double at = WARM_S; at + t.shift + AHEAD_S <= end; at += STEP_S) {
        const double lo = at + t.shift, hi = lo + AHEAD_S;
        if (std::none_of(t.labels.begin(), t.labels.end(), [&](double x) { return x >= lo && x < hi; })) continue;
        int n = 0, ok = 0;
        for (double x : p) {
            if (x < lo || x >= hi) continue;
            const bool hit = nearAny(t.labels, x);
            if (!hit && nearAny(t.minor, x)) continue;
            n++;
            ok += hit;
        }
        if (n < MIN_PRED) continue;
        double c = 0;
        const int G = 1000;
        for (int g = 0; g < G; g++) c += nearAny(t.labels, lo + (g + 0.5) * AHEAD_S / G);
        c /= G;
        if (c >= 1) continue;
        const double skill = (static_cast<double>(ok) / n - c) / (1 - c);
        const size_t i = static_cast<size_t>(at * FPS);
        if (skill >= RIGHT) { nR++; for (int k = 0; k < RULES; k++) onR[k] += r[k].on[i]; }
        else if (skill <= WRONG) { nW++; for (int k = 0; k < RULES; k++) onW[k] += r[k].on[i]; }
    }
    if (nR + nW == 0) throw std::runtime_error("no judged time");
    t.right = nR / (nR + nW);
    t.wrong = 1 - t.right;
    for (int k = 0; k < RULES; k++) {
        t.U[k] = (onR[k] - onW[k]) / (nR + nW);
        t.onRight[k] = nR ? onR[k] / nR : NAN;
        t.onWrong[k] = nW ? onW[k] / nW : NAN;
        const double beat = t.truth->grid.beat_s * FPS;
        for (double m : FALSE_CYCLES)
            for (int q = 0; q < PHASES; q++) t.falseOn[k] += onShare(replay(log, k, m * beat, q * m * beat / PHASES)) / (2 * PHASES);
    }
}

static void theSystem(Track& t, const std::string& harness, const fs::path& corpus, const std::string& dir) {
    const bs::DrumLabels labels = bs::load_drum_labels(bs::drum_label_path(corpus, t.stem), corpus / (t.stem + ".onsets_consensus.json"));
    std::optional<double> lag;
    for (int k = 0; k < RULES; k++) {
        const std::string csv = dir + "/r" + std::to_string(k) + ".csv";
        const gate::Run h = gate::run({harness, t.pcm, csv, "62.5", "0", "1", "--pl-lock-rule=" + std::to_string(k)}, dir + "/h");
        if (h.exitCode != 0) throw std::runtime_error("harness: " + h.err.substr(0, 500));
        const tracker_metrics::Run run = tracker_metrics::fromCsv(gate::readCsv(csv));
        fs::remove(csv);
        auto hits = tracker_metrics::onsetEdges(run);
        for (auto& x : hits) x.first += t.shift;
        const double from = t.shift + tracker_metrics::WARMUP_S, end = std::min(t.shift + run.t.back(), t.trackS);
        std::vector<bs::Detection> in;
        for (const auto& x : hits)
            if (x.first <= end) in.push_back(x);
        const bs::DrumLabels w = labels.window(from, end);
        if (!lag) lag = bs::score_drums(in, w, end - from).lag_ms;   // today's own lag for every rule
        if (!lag || !std::isfinite(*lag)) throw std::runtime_error("today's lag isn't measured");
        const bs::DrumScore s = bs::score_drums(in, w, end - from, lag);
        const consistency::Score cs = consistency::score(hits, t.rep, from, end);
        t.sys[k] = {s.drum_f, s.kick_r50, cs.rep, cs.repS};
    }
}

int main(int argc, char** argv) {
    std::map<std::string, std::string> o = {{"--ffmpeg", "ffmpeg"}, {"--tmp", ""}};
    for (int i = 1; i + 1 < argc; i += 2) o[argv[i]] = argv[i + 1];
    for (const char* need : {"--harness", "--log-harness", "--corpus", "--tmp"})
        if (o[need].empty()) { std::fprintf(stderr, "missing %s\n", need); return 2; }
    const fs::path corpus = o["--corpus"];
    std::vector<Track> T;
    for (const auto& f : fs::directory_iterator(corpus / "drums_human")) {
        const std::string n = f.path().filename().string(), x = ".drums.json";
        if (n.size() <= x.size() || n.substr(n.size() - x.size()) != x) continue;
        const auto v = bs::json::parse_file(f.path());
        const auto* c = v.find("complete");
        if (!c || !c->truthy()) continue;
        Track t;
        t.stem = n.substr(0, n.size() - x.size());
        T.push_back(std::move(t));
    }
    std::sort(T.begin(), T.end(), [](const Track& a, const Track& b) { return a.stem < b.stem; });
    const auto each = [&](const std::function<void(Track&)>& fn) {
        std::atomic<size_t> nx{0};
        std::vector<std::thread> th;
        for (unsigned j = 0; j < std::max(1u, std::thread::hardware_concurrency() / 3); j++)
            th.emplace_back([&] {
                for (size_t i; (i = nx++) < T.size();) try { fn(T[i]); } catch (const std::exception& e) { T[i].err = e.what(); }
            });
        for (auto& t : th) t.join();
        for (const auto& t : T)
            if (!t.err.empty()) throw std::runtime_error(t.stem + ": " + t.err);
    };
    const auto dirOf = [&](const Track& t) { return o["--tmp"] + "/" + t.stem; };
    try {
        each([&](Track& t) {
            fs::create_directories(dirOf(t));
            const std::string mp3 = (corpus / (t.stem + ".mp3")).string();
            if (o["--pcm-dir"].empty()) {
                t.pcm = dirOf(t) + "/in.pcm";
                gate::decodeTrack(o["--ffmpeg"], mp3, t.pcm, LEVEL_DB);
                t.trackS = plc::runSeconds(static_cast<long long>(fs::file_size(t.pcm)));
            } else {
                const auto r = pcmr::prepareRecording(o["--ffmpeg"], mp3, o["--pcm-dir"] + "/" + t.stem + "-" + o["--chip"], dirOf(t));
                t.pcm = r.pcm, t.trackS = r.trackS, t.seek = r.seekS, t.delay = r.delay;
            }
            t.rep = consistency::findRepetition(gate::decodeTrackClean(o["--ffmpeg"], mp3, dirOf(t) + "/rep.pcm", 0.0));
            t.truth = bs::load_truth(corpus, t.stem, t.trackS);
            const auto l = bs::load_drum_labels(bs::drum_label_path(corpus, t.stem), corpus / (t.stem + ".onsets_consensus.json"));
            t.labels = l.kicks;
            t.labels.insert(t.labels.end(), l.snares.begin(), l.snares.end());
            std::sort(t.labels.begin(), t.labels.end());
            t.minor = l.minor();
            std::sort(t.minor.begin(), t.minor.end());
        });
        if (!o["--pcm-dir"].empty()) {
            std::vector<std::string> n;
            std::vector<pcmr::Delay> d;
            for (const auto& t : T) n.push_back(t.stem), d.push_back(t.delay);
            pcmr::resolveRig(n, d);
            for (size_t i = 0; i < T.size(); i++) T[i].shift = pcmr::shiftOf(T[i].seek, d[i]);
        }
        each([&](Track& t) {
            const std::string log = dirOf(t) + "/log";
            const std::string cmd = "LOCKLOG='" + log + "' '" + o["--log-harness"] + "' '" + t.pcm + "' '" + dirOf(t) +
                                    "/l.csv' 62.5 0 1 >/dev/null 2>'" + dirOf(t) + "/l.err'";
            if (std::system(cmd.c_str()) != 0) throw std::runtime_error("the logging harness failed");
            theLock(t, readLog(log));
            fs::remove(log);
            theSystem(t, o["--harness"], corpus, dirOf(t));
            fs::remove(t.pcm);
        });
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    std::printf("== %s, %zu complete reviews\n%-26s right/wrong %%| U today strict scored | on when right | on when wrong | false cycles | locked\n",
                o["--chip"].empty() ? "clean" : o["--chip"].c_str(), T.size(), "track");
    const auto tri = [](const double* x) { std::printf(" | %5.2f %5.2f %5.2f", x[0], x[1], x[2]); };
    for (const auto& t : T) {
        std::printf("%-26s %4.0f %4.0f     ", t.stem.c_str(), 100 * t.right, 100 * t.wrong);
        tri(t.U), tri(t.onRight), tri(t.onWrong), tri(t.falseOn), tri(t.lockOn);
        std::printf("\n");
    }
    const bool rec = !o["--pcm-dir"].empty();
    const auto col = [&](const std::function<double(const Track&)>& f) {
        std::vector<double> v;
        for (const auto& t : T) v.push_back(f(t));
        return v;
    };
    for (int k = 0; k < RULES; k++) {
        const double fc = pls::mean(col([&](const Track& t) { return t.falseOn[k]; }));
        std::printf("%-7s U %.3f, locked %.3f, false cycles %.3f", NAME[k], pls::mean(col([&](const Track& t) { return t.U[k]; })),
                    pls::mean(col([&](const Track& t) { return t.lockOn[k]; })), fc);
        std::printf("\n");
        if (!k) continue;
        const auto u = col([&](const Track& t) { return t.U[k]; }), u0 = col([&](const Track& t) { return t.U[0]; });
        const auto ci = pls::pairedBootstrapCI(u, u0);
        int down = 0;
        for (size_t i = 0; i < u.size(); i++) down += u[i] - u0[i] < -DOWN;
        const double d = pls::mean(u) - pls::mean(u0);
        std::printf("   U - today %+.3f [%+.3f, %+.3f], %d down: %s; false cycles: %s", d, ci.first, ci.second, down,
                    (rec ? ci.first > 0 : d > 0) && down <= MAX_DOWN ? "met" : "NOT MET", fc <= FALSE_MAX ? "met" : "NOT MET");
        const double low[] = {-0.01, -0.01, -0.02};
        for (int m = 0; m < 4; m++) {
            // a track without the metric under any rule (no kicks in the span, no repetition) is left out: n shows it
            std::vector<double> x, y;
            for (const auto& t : T) {
                const double p = t.sys[k][static_cast<size_t>(m)], q = t.sys[0][static_cast<size_t>(m)];
                if (std::isfinite(p) != std::isfinite(q)) throw std::runtime_error(t.stem + ": " + METRIC[m] + " under one rule only");
                if (std::isfinite(p)) x.push_back(p), y.push_back(q);
                else if (m == 0) throw std::runtime_error(t.stem + ": no drum F");
            }
            const auto c = pls::pairedBootstrapCI(x, y);
            std::printf("; %s (n %zu) %+.4f [%+.4f, %+.4f]%s", METRIC[m], x.size(), pls::mean(x) - pls::mean(y), c.first, c.second,
                        m == 3 || !rec ? "" : c.first > low[m] ? " met" : " NOT MET");
        }
        std::printf("\n");
    }
    return 0;
}
