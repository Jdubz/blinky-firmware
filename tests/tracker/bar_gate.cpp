// Part C's Design 1, the bar-cycle filter for K_soft's cycle (blinky-things/audio/BarCycle.h): its synthetic gates on
// the real tracker (the harness binary it is given), with answers known by construction. A hard gate: no screen of
// Design 1 on real tracks until every scenario passes (docs/COUPLED_RHYTHM_PLAN_2026_12.md, 5.3-D1, Part C's "Design 1": the
// thresholds were set there before the first run).
//
// The audio is tests/tracker/synth.py's kind, synthesized here in C++ (CLAUDE.md, "C++ Only"): its kick (a 120 -> 50 Hz
// sweep with a noise click), its closed hat (twice-differenced noise) and its plan snare (snare_bp: 1-5 kHz band noise
// plus the shell's 180 and 330 Hz modes), the mix at -10 dBFS RMS, then the device's -50 dB. The noise is SplitMix64's
// (gate_io.h), so the audio matches synth.py's in kind, not sample for sample. Seeds 0-3.
//
// The measure, per run: at every cycle report from the section's judged window (the harness's --bar-dump C lines), is
// the chosen hypothesis in the true beat's family (canonical beats within 4%, BarCycle::famEq) with the true metre (a
// 3-beat bar for 3/4: beats a multiple of 3; else not)? The share of reports that are, in each judged window (each
// must pass; the run's share over all of them is printed too). Also
// reported: the same share for today's cycle (the tracker's period: its family; triple only when the period is three
// beats), for information and for four-on-the-floor's non-inferiority.
//
// Scenarios and gates (each seed must pass):
//   bb120 bb140 bb160 bb180  breakbeat (kicks on 16ths 0, 6, 10; snares 4, 12; hats on the 8ths), 60 s: >= 0.90 from 15 s
//   a1      four-on-the-floor at 128 BPM (kicks every beat, hats off the beat), 60 s: 1.000 from 15 s, and >= today's
//   a6      half-time at 140 BPM (a kick on 1, a snare on 3, hats on the 8ths), 60 s: >= 0.90 from 15 s
//   waltz   3/4 at 120 BPM (12-step bars: a kick on 1, snares on 2 and 3, hats on the 8ths), 60 s: >= 0.90 from 15 s,
//           the 3-beat bar
//   a5      A5: breakbeat at 174 BPM with a fill every 8th bar (its 1.5-beat ACF peak), 60 s: >= 0.90 from 15 s
//   drop30 drop50  breakbeat at 140 BPM, 30% / 50% of kicks dropped at random: >= 0.90 / >= 0.75 from 15 s
//   level   breakbeat at 140 BPM, the level stepping 0, +10, -10, 0, +10, -10 dB every 10 s: >= 0.90 from 15 s
//   break   A3's kind: breakbeat at 140 BPM, 30 s, a 15 s break (no drums), 25 s more: >= 0.90 from 15 s to the break
//           and from 4 s after the return
//   aba     breakbeat at 140 BPM (15 bars), four-on-the-floor at 93.33 BPM (10 bars: the 3:2 family), breakbeat again
//           (15 bars): >= 0.90 in each section from 8 s after its start
//
//   swing   breakbeat at 140 BPM with shuffled 8th hats (on the triplet: the tatum's vote is 4/3 of the beat), 60 s: not
//           below the --against build (the filter without the tatum's proposal, mutant 7) from 15 s; no share of its own
//
//   g++ -std=c++17 -O2 -Itests/tracker tests/tracker/bar_gate.cpp -o build/bar_gate
//   build/bar_gate --harness build/tracker_harness [--only a1,aba] [--seeds 0,1,2,3] [--expect pass|fail] [--keep DIR]
//     [--jobs N] [--against HARNESS]   (--against: every judged window also at least that build's share)
// Exit 0 when the verdict (every scenario and seed passes) is the expected one (default pass), 1 otherwise or on any
// harness failure (the harness's own invariants included).

#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>
#include <mutex>
#include <thread>
#include <vector>

#include "gate_io.h"

namespace {

constexpr int SR = 16000;
constexpr double FPS = 62.5;
constexpr double MIX_RMS_DBFS = -10.0, DEVICE_LEVEL_DB = -50.0;
constexpr double TOL = 0.04;   // BarCycle::TOL

// --- the sounds (synth.py's) ---
std::vector<double> kick(gate::Noise& rng) {
    const int n = static_cast<int>(0.30 * SR);
    std::vector<double> x(n);
    double ph = 0.0;
    for (int i = 0; i < n; i++) {
        const double t = static_cast<double>(i) / SR;
        ph += 2.0 * M_PI * (50.0 + 70.0 * std::exp(-t / 0.03)) / SR;
        x[i] = std::sin(ph) * std::exp(-t / 0.08) + rng.uniform() * std::sqrt(3.0) * std::exp(-t / 0.002) * 0.3;
    }
    return x;
}
std::vector<double> hat(gate::Noise& rng) {
    const int n = static_cast<int>(0.08 * SR);
    std::vector<double> w(n), d1(n), x(n);
    for (int i = 0; i < n; i++) w[i] = rng.uniform() * std::sqrt(3.0);
    for (int i = 0; i < n; i++) d1[i] = w[i] - (i ? w[i - 1] : 0.0);
    for (int i = 0; i < n; i++) {
        const double t = static_cast<double>(i) / SR;
        x[i] = 0.25 * (d1[i] - (i ? d1[i - 1] : 0.0)) * std::exp(-t / 0.015);
    }
    return x;
}
// synth.py's band_noise: white noise band-passed lo..hi Hz by a DFT mask, unit RMS (a direct DFT: one sound per seed)
std::vector<double> bandNoise(gate::Noise& rng, int n, double lo, double hi) {
    std::vector<double> w(n);
    for (int i = 0; i < n; i++) w[i] = rng.uniform() * std::sqrt(3.0);
    std::vector<double> y(n, 0.0);
    for (int k = 0; k <= n / 2; k++) {
        const double f = static_cast<double>(k) * SR / n;
        if (f < lo || f > hi) continue;
        std::complex<double> c = 0.0;
        for (int i = 0; i < n; i++) c += w[i] * std::polar(1.0, -2.0 * M_PI * k * i / n);
        const double sc = (k == 0 || 2 * k == n) ? 1.0 : 2.0;
        for (int i = 0; i < n; i++) y[i] += sc * std::real(c * std::polar(1.0, 2.0 * M_PI * k * i / n)) / n;
    }
    double ss = 0.0;
    for (double v : y) ss += v * v;
    const double r = std::sqrt(ss / n);
    for (double& v : y) v /= r;
    return y;
}
std::vector<double> snareBp(gate::Noise& rng) {
    const int n = static_cast<int>(0.25 * SR);
    const std::vector<double> nz = bandNoise(rng, n, 1000.0, 5000.0);
    std::vector<double> x(n);
    for (int i = 0; i < n; i++) {
        const double t = static_cast<double>(i) / SR;
        const double body = std::sin(2 * M_PI * 180 * t) * std::exp(-t / 0.04) +
                            0.6 * std::sin(2 * M_PI * 330 * t) * std::exp(-t / 0.03);
        x[i] = 0.35 * nz[i] * std::exp(-t / 0.06) + 0.5 * body;
    }
    return x;
}

// --- the patterns ---
struct Pattern {
    int steps;   // 16ths a bar
    std::vector<int> K, S, H;
};
const Pattern BREAKBEAT = {16, {0, 6, 10}, {4, 12}, {0, 2, 4, 6, 8, 10, 12, 14}};
const Pattern FOUR_FLOOR = {16, {0, 4, 8, 12}, {}, {2, 6, 10, 14}};
const Pattern HALF_TIME = {16, {0}, {8}, {0, 2, 4, 6, 8, 10, 12, 14}};
const Pattern FILL = {16, {0}, {4, 6, 8, 10, 11, 12, 13, 14, 15}, {}};
const Pattern WALTZ = {12, {0}, {4, 8}, {0, 2, 4, 6, 8, 10}};
const Pattern NONE = {16, {}, {}, {}};

struct Window {
    double from, to;   // s
    double beatF;      // the true beat, frames
    bool triple;
};
struct Scenario {
    std::string name;
    double minShare;
    bool fourFloor = false;   // 1.000 and non-inferior to today's
    std::vector<double> pcm;
    std::vector<Window> windows;
};

struct Builder {
    std::vector<double> x;
    double t = 0.0, dur;
    gate::Noise drops;
    std::vector<double> K, S, H;
    Builder(double seconds, uint64_t seed)
        : x(static_cast<size_t>(seconds * SR) + SR, 0.0), dur(seconds), drops(0xD1D20Bull * 7919ull + seed) {
        gate::Noise rng(0xBA2C1Cull * 1000003ull + seed);
        K = kick(rng);
        H = hat(rng);
        gate::Noise rs(0x5A2Eull * 1000033ull + seed);
        S = snareBp(rs);
    }
    void hit(const std::vector<double>& s, double at) {
        if (at >= dur) return;
        const long i0 = std::lround(at * SR);
        for (size_t k = 0; k < s.size() && i0 + static_cast<long>(k) < static_cast<long>(x.size()); k++)
            x[static_cast<size_t>(i0) + k] += s[k];
    }
    // n bars of p at bpm from t; returns the section's start
    double bars(const Pattern& p, double bpm, int n, double drop = 0.0, int fillEvery = 0) {
        const double start = t, step = 60.0 / bpm / 4.0;
        for (int b = 0; b < n; b++) {
            const Pattern& q = fillEvery && b % fillEvery == fillEvery - 1 ? FILL : p;
            const double t0 = t + b * q.steps * step;
            for (int s : q.K) {
                if (drop > 0.0 && (drops.uniform() + 1.0) * 0.5 < drop) continue;
                hit(K, t0 + s * step);
            }
            for (int s : q.S) hit(S, t0 + s * step);
            for (int s : q.H) hit(H, t0 + s * step);
        }
        t += n * p.steps * step;
        return start;
    }
    void rest(double seconds) { t += seconds; }
    // the mix at -10 dBFS RMS, then the device level (dB per sample time: levelAt)
    std::vector<double> render(double (*levelAt)(double) = nullptr) {
        x.resize(static_cast<size_t>(dur * SR));
        double ss = 0.0;
        for (double v : x) ss += v * v;
        const double g = std::pow(10.0, MIX_RMS_DBFS / 20.0) / std::sqrt(ss / x.size()) *
                         std::pow(10.0, DEVICE_LEVEL_DB / 20.0);
        for (size_t i = 0; i < x.size(); i++)
            x[i] *= g * (levelAt ? std::pow(10.0, levelAt(static_cast<double>(i) / SR) / 20.0) : 1.0);
        return x;
    }
};

double beatF(double bpm) { return 60.0 / bpm * FPS; }
double levelSteps(double t) {
    static const double L[6] = {0.0, 10.0, -10.0, 0.0, 10.0, -10.0};
    const int k = static_cast<int>(t / 10.0);
    return L[k < 0 ? 0 : (k > 5 ? 5 : k)];
}

Scenario build(const std::string& name, uint64_t seed) {
    Scenario sc;
    sc.name = name;
    sc.minShare = 0.90;
    if (name.rfind("bb", 0) == 0) {
        const double bpm = std::stod(name.substr(2));
        Builder b(60.0, seed);
        b.bars(BREAKBEAT, bpm, static_cast<int>(std::ceil(60.0 / (4 * 60.0 / bpm))));
        sc.pcm = b.render();
        sc.windows = {{15.0, 60.0, beatF(bpm), false}};
    } else if (name == "a1") {
        Builder b(60.0, seed);
        b.bars(FOUR_FLOOR, 128, 32);
        sc.pcm = b.render();
        sc.windows = {{15.0, 60.0, beatF(128), false}};
        sc.minShare = 1.0;
        sc.fourFloor = true;
    } else if (name == "a6") {
        Builder b(60.0, seed);
        b.bars(HALF_TIME, 140, 35);
        sc.pcm = b.render();
        sc.windows = {{15.0, 60.0, beatF(140), false}};
    } else if (name == "waltz") {
        Builder b(60.0, seed);
        b.bars(WALTZ, 120, 40);
        sc.pcm = b.render();
        sc.windows = {{15.0, 60.0, beatF(120), true}};
    } else if (name == "a5") {
        Builder b(60.0, seed);
        b.bars(BREAKBEAT, 174, 44, 0.0, 8);
        sc.pcm = b.render();
        sc.windows = {{15.0, 60.0, beatF(174), false}};
    } else if (name == "drop30" || name == "drop50") {
        Builder b(60.0, seed);
        b.bars(BREAKBEAT, 140, 35, name == "drop30" ? 0.30 : 0.50);
        sc.pcm = b.render();
        sc.windows = {{15.0, 60.0, beatF(140), false}};
        if (name == "drop50") sc.minShare = 0.75;
    } else if (name == "level") {
        Builder b(60.0, seed);
        b.bars(BREAKBEAT, 140, 35);
        sc.pcm = b.render(levelSteps);
        sc.windows = {{15.0, 60.0, beatF(140), false}};
    } else if (name == "break") {
        Builder b(70.0, seed);
        b.bars(BREAKBEAT, 140, 18);   // 30.9 s
        const double brk = b.t;
        b.rest(15.0);
        const double back = b.t;
        b.bars(BREAKBEAT, 140, 15);
        sc.pcm = b.render();
        sc.windows = {{15.0, brk, beatF(140), false}, {back + 4.0, 70.0, beatF(140), false}};
    } else if (name == "swing") {
        Builder b(60.0, seed);
        const double beat = 60.0 / 140.0;
        for (double t = 0.0; t < 60.0; t += beat) {
            b.hit(b.H, t);
            b.hit(b.H, t + beat * 2.0 / 3.0);
        }
        Pattern p = BREAKBEAT;
        p.H.clear();
        b.bars(p, 140, 35);
        sc.pcm = b.render();
        sc.windows = {{15.0, 60.0, beatF(140), false}};
        sc.minShare = 0.0;
    } else if (name == "aba") {
        Builder b(77.2, seed);
        b.bars(BREAKBEAT, 140, 15);
        const double s2 = b.bars(FOUR_FLOOR, 140.0 * 2.0 / 3.0, 10);
        const double s3 = b.bars(BREAKBEAT, 140, 15);
        sc.pcm = b.render();
        sc.windows = {{8.0, s2, beatF(140), false},
                      {s2 + 8.0, s3, beatF(140.0 * 2.0 / 3.0), false},
                      {s3 + 8.0, 77.2, beatF(140), false}};
    } else {
        throw std::runtime_error("unknown scenario " + name);
    }
    return sc;
}

// BarCycle's families (canonical levels within 4%)
double canonical(double b) {
    if (!(b > 0.5)) return 0.0;
    while (b < 20.0) b *= 2.0;
    while (b >= 40.0) b *= 0.5;
    return b;
}
bool within(double x, double y) { return std::fabs(x - y) <= TOL * y; }
bool famEq(double a, double b) {
    const double hi = std::max(a, b), lo = std::min(a, b);
    return lo > 0.0 && (within(hi, lo) || within(hi, 2.0 * lo));
}

struct Share {
    int n = 0, d1 = 0, today = 0;
    std::vector<int> wn, wd1, wtoday;   // per judged window (the plan's gate is per section)
};

// The C lines: frame,n,chosen,tracker,softbar,period|beat:beats:off16:w:h2;...
Share judge(const std::string& dump, const Scenario& sc) {
    Share s;
    s.wn.assign(sc.windows.size(), 0);
    s.wd1.assign(sc.windows.size(), 0);
    s.wtoday.assign(sc.windows.size(), 0);
    std::istringstream in(gate::slurp(dump));
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("C,", 0) != 0) continue;
        const size_t bar = line.find('|');
        if (bar == std::string::npos) throw std::runtime_error("a malformed C line: " + line);
        const auto f = gate::splitComma(line.substr(0, bar));
        if (f.size() != 7) throw std::runtime_error("a malformed C line: " + line);
        const double t = std::stod(f[1]) / FPS;
        const Window* w = nullptr;
        size_t wi = 0;
        for (size_t k = 0; k < sc.windows.size(); k++)
            if (t >= sc.windows[k].from && t < sc.windows[k].to) {
                w = &sc.windows[k];
                wi = k;
            }
        if (!w) continue;
        const int chosen = std::stoi(f[3]);
        const double period = std::stod(f[6]);
        std::vector<std::pair<double, int>> hyps;
        std::stringstream hs(line.substr(bar + 1));
        std::string h;
        while (std::getline(hs, h, ';')) {
            std::stringstream ps(h);
            std::string beat, beats;
            std::getline(ps, beat, ':');
            std::getline(ps, beats, ':');
            hyps.emplace_back(std::stod(beat), std::stoi(beats));
        }
        const double truth = canonical(w->beatF);
        s.n++;
        s.wn[wi]++;
        if (chosen >= 0 && chosen < static_cast<int>(hyps.size()) && famEq(hyps[chosen].first, truth) &&
            (hyps[chosen].second % 3 == 0) == w->triple) {
            s.d1++;
            s.wd1[wi]++;
        }
        // today's: the tracker's period's family; triple when the period is three beats times a power of two
        const double r = period / w->beatF;
        const double r3 = r / 3.0;
        const bool tri = r3 > 0.9 && std::fabs(std::log2(r3) - std::round(std::log2(r3))) < 0.06;
        if (famEq(canonical(period), truth) && tri == w->triple) {
            s.today++;
            s.wtoday[wi]++;
        }
    }
    return s;
}

struct Result {
    std::string name;
    int seed;
    Share s, other;   // other: the --against build's
    bool pass = false;
    std::string error;
};

Result runOne(const std::string& harness, const std::string& name, int seed, const std::string& dir,
              const std::vector<std::string>& extra, const std::string& against) {
    Result r;
    r.name = name;
    r.seed = seed;
    try {
        const Scenario sc = build(name, static_cast<uint64_t>(seed));
        const std::string base = dir + "/" + name + "_" + std::to_string(seed);
        gate::writePcm(base + ".pcm", sc.pcm);
        std::vector<std::string> argv = {harness, base + ".pcm", base + ".csv", "60", "0.25", "1", "--bar-cycle=on",
                                         "--bar-dump=" + base + ".bar"};
        argv.insert(argv.end(), extra.begin(), extra.end());
        const gate::Run h = gate::run(argv, base + ".harness");
        if (h.exitCode != 0)
            throw std::runtime_error("harness exit " + std::to_string(h.exitCode) + ": " + h.err.substr(0, 2000));
        r.s = judge(base + ".bar", sc);
        if (r.s.n < 20) throw std::runtime_error("fewer than 20 cycle reports judged");
        const double d1 = static_cast<double>(r.s.d1) / r.s.n, today = static_cast<double>(r.s.today) / r.s.n;
        r.pass = !sc.fourFloor || d1 >= today - 1e-12;
        for (size_t k = 0; k < r.s.wn.size(); k++) {   // every judged window (section) at the gate
            if (r.s.wn[k] < 5) throw std::runtime_error("fewer than 5 cycle reports in a judged window");
            r.pass = r.pass && static_cast<double>(r.s.wd1[k]) / r.s.wn[k] >= sc.minShare - 1e-12;
        }
        if (!against.empty()) {   // not below the other build in any judged window
            argv[0] = against;
            argv[2] = base + ".against.csv";
            argv[7] = "--bar-dump=" + base + ".against.bar";
            const gate::Run o = gate::run(argv, base + ".against");
            if (o.exitCode != 0)
                throw std::runtime_error("--against exit " + std::to_string(o.exitCode) + ": " + o.err.substr(0, 2000));
            r.other = judge(base + ".against.bar", sc);
            for (size_t k = 0; k < r.s.wn.size(); k++) {
                if (r.other.wn[k] < 5) throw std::runtime_error("--against: fewer than 5 cycle reports in a window");
                r.pass = r.pass && static_cast<double>(r.s.wd1[k]) / r.s.wn[k] >=
                                       static_cast<double>(r.other.wd1[k]) / r.other.wn[k] - 1e-12;
            }
        }
    } catch (const std::exception& e) {
        r.error = e.what();
    }
    return r;
}

int usage(const char* a0) {
    std::fprintf(stderr,
                 "usage: %s --harness PATH [--only a,b] [--seeds 0,1,2,3] [--expect pass|fail] [--keep DIR] [--jobs N] [--against PATH] "
                 "[--harness-arg ARG]...\n",
                 a0);
    return 2;
}

std::vector<std::string> split(const std::string& v) {
    std::vector<std::string> out;
    std::stringstream ss(v);
    std::string x;
    while (std::getline(ss, x, ',')) out.push_back(x);
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    std::string harness, expect = "pass", keep, against;
    std::vector<std::string> only = {"bb120", "bb140", "bb160", "bb180", "a1",    "a6",  "waltz",
                                     "a5",    "drop30", "drop50", "level", "break", "aba"};
    std::vector<int> seeds = {0, 1, 2, 3};
    std::vector<std::string> extra;
    int jobs = 4;
    for (int i = 1; i < argc; i++) {
        const std::string k = argv[i];
        if (i + 1 >= argc) return usage(argv[0]);
        const std::string v = argv[++i];
        if (k == "--harness") harness = v;
        else if (k == "--expect") expect = v;
        else if (k == "--keep") keep = v;
        else if (k == "--against") against = v;
        else if (k == "--only") only = split(v);
        else if (k == "--jobs") jobs = std::max(1, std::stoi(v));
        else if (k == "--harness-arg") extra.push_back(v);
        else if (k == "--seeds") {
            seeds.clear();
            for (const auto& s : split(v)) seeds.push_back(std::stoi(s));
        } else return usage(argv[0]);
    }
    if (harness.empty() || (expect != "pass" && expect != "fail") || seeds.empty() || only.empty()) return usage(argv[0]);
    const char* tmpEnv = std::getenv("TMPDIR");
    std::string tmpl = std::string(tmpEnv && *tmpEnv ? tmpEnv : "/tmp") + "/bar_gate.XXXXXX";
    if (keep.empty() && !mkdtemp(tmpl.data())) {
        std::perror("mkdtemp");
        return 1;
    }
    if (!keep.empty()) std::filesystem::create_directories(keep);
    const std::string dir = keep.empty() ? tmpl : keep;
    std::vector<std::pair<std::string, int>> todo;
    for (const auto& n : only)
        for (int s : seeds) todo.emplace_back(n, s);
    std::vector<Result> res(todo.size());
    size_t next = 0;
    std::vector<std::thread> pool;
    std::mutex mu;
    for (int j = 0; j < jobs; j++)
        pool.emplace_back([&]() {
            for (;;) {
                size_t i;
                {
                    std::lock_guard<std::mutex> g(mu);
                    if (next >= todo.size()) return;
                    i = next++;
                }
                res[i] = runOne(harness, todo[i].first, todo[i].second, dir, extra, against);
            }
        });
    for (auto& t : pool) t.join();
    bool all = true, error = false;
    for (const auto& r : res) {
        if (!r.error.empty()) {
            std::fprintf(stderr, "ERROR %s seed %d: %s\n", r.name.c_str(), r.seed, r.error.c_str());
            error = true;
            continue;
        }
        all = all && r.pass;
        std::string per;
        if (r.s.wn.size() > 1)
            for (size_t k = 0; k < r.s.wn.size(); k++) {
                char b[96];
                std::snprintf(b, sizeof b, "%s w%zu D1 %.3f today %.3f", k ? ";" : " [", k + 1,
                              static_cast<double>(r.s.wd1[k]) / r.s.wn[k], static_cast<double>(r.s.wtoday[k]) / r.s.wn[k]);
                per += b;
            }
        if (!per.empty()) per += "]";
        if (r.other.n) {
            char b[48];
            std::snprintf(b, sizeof b, ", against %.3f", static_cast<double>(r.other.d1) / r.other.n);
            per += b;
        }
        std::printf("BAR %-7s seed %d: D1 %.3f (%d/%d), today %.3f%s: %s\n", r.name.c_str(), r.seed,
                    static_cast<double>(r.s.d1) / r.s.n, r.s.d1, r.s.n, static_cast<double>(r.s.today) / r.s.n,
                    per.c_str(), r.pass ? "PASS" : "FAIL");
    }
    if (keep.empty()) std::filesystem::remove_all(dir);
    if (error) return 1;
    std::printf("bar gate: %s (expected %s)\n", all ? "every scenario passes" : "a scenario fails", expect.c_str());
    return (expect == "pass") == all ? 0 : 1;
}
