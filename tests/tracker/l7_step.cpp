// 4f's stability test, loop L7 (docs/COUPLED_RHYTHM_PLAN_2026_12.md 5.3f and phase 4's 4f row; 5.4's L7): a step
// displacement of the kicks on A7 must settle without oscillation within 4 cycles, with the loop closed, on the real
// tracker (the harness binary it is given). A hard gate: no screen of a mode that fails it.
//
// A7 (plan 3.2), synthesized here in C++ as tests/tracker/synth.py's scenario builds it (no Python: CLAUDE.md, "C++
// Only"): four-on-the-floor at 128 BPM (kicks on steps 0, 4, 8, 12, closed hats on 2, 6, 10, 14), 12 bars, then 16 bars
// with every kick 40 ms late (2.5 frames), then 4 bars as before: 60 s, the mix at -10 dBFS RMS, then the device's
// -50 dB. The sounds are synth.py's (a 120 -> 50 Hz kick with a noise click, a twice-differenced noise hat); the noise
// is SplitMix64's (gate_io.h), not numpy's, so the audio matches synth.py's in kind, not sample for sample. Seeds 0-3.
//
// The residual is the phase's error at each kick, known by construction: the kicks' times are the synthesis's, so the
// tracker's phase at each one as it stood before the kick (its --phase-trace F lines, the phase at the end of every
// frame, carried to the kick's sample time at the period then), as frames from the cycle's start (+ the phase past the start: the kick came later
// than the phase put it), less that error's mean before the step (the tracker's fixed lag behind the audio: the
// detection delay, the frame's own placement). That is the loop's state against the truth, as L2 measures A7 against
// the kicks themselves (plan 4.3); A7's kicks are every beat, on the accent, so the cycle's start is the predicted
// kick whatever cycle the tracker holds (a beat or a bar). After each transition (the step at 22.5 s, its end at
// 52.5 s), with s = +1 at the step and -1 at its end (the direction the kicks moved):
//   SETTLED     from the 5th kick after the transition (4 kicks: 4 beats, so within 4 cycles at any cycle level the
//               tracker holds) to the next, every |residual| <= 1 frame;
//   NO OVERSHOOT  no residual of the opposite sign beyond 1 frame from the transition to the next (s r >= -1);
//   STEADY      before the step, from 10 s, every |residual| <= 1 frame.
// (Plan 4.17's stability rule, with its 1-frame tolerance.) Each seed and each transition must pass. The run also
// reports plan 4.17's event residual (each kick event's offset from the nearest bin the fold predicts, as the phase
// placed it: the --phase-s5-dump 'E' lines) by the same rule, for information: that one also moves when the fold's
// pattern changes under a phase that holds (its peak bin 0 <-> 1 at a cycle report), and with the frame grid's
// placement of each event (the spread 1/12 frame^2), neither of which is the loop's. The verdict is the phase's.
//   g++ -std=c++17 -O2 -Itests/tracker tests/tracker/l7_step.cpp -o build/l7_step
//   build/l7_step --harness build/tracker_harness [--mode on|events|off] [--seeds 0,1,2,3] [--expect pass|fail]
//     [--keep DIR]   (DIR keeps each seed's PCM, rows and --phase-s5-dump)
// Exit 0 when every seed's verdict is the expected one (default pass), 1 otherwise or on any harness failure.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "gate_io.h"

namespace {

constexpr int SR = 16000;
constexpr double BPM = 128.0;
constexpr double SHIFT_S = 0.040;
constexpr double MIX_RMS_DBFS = -10.0, DEVICE_LEVEL_DB = -50.0;
constexpr double FRAMES_PER_S = 62.5;
constexpr double TOL_FRAMES = 1.0;
constexpr int SETTLE_EVENT = 5;   // from the 5th event after a transition
constexpr double STEADY_FROM_S = 10.0;

// synth.py's kick: 0.30 s, f = 50 + 70 exp(-t / 0.03), the body decaying at 0.08 s, a noise click at 0.002 s x 0.3.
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

// synth.py's hat: 0.08 s of twice-differenced noise (high-passed), x 0.25, decaying at 0.015 s.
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

struct A7 {
    std::vector<double> pcm;     // at the device level (-1..1)
    std::vector<double> kicks;   // each kick's time, s (the truth)
    double step = 0.0, end = 0.0, duration = 0.0, beat = 0.0;
};

A7 synthA7(uint64_t seed) {
    gate::Noise rng(0x4F37A7ull * 1000003ull + seed);
    const std::vector<double> K = kick(rng), H = hat(rng);
    const double beat = 60.0 / BPM, bar = 4.0 * beat, step16 = beat / 4.0;
    A7 a;
    a.step = 12 * bar;
    a.end = a.step + 16 * bar;
    a.duration = a.end + 4 * bar;   // 60 s
    a.beat = beat;
    std::vector<double> x(static_cast<size_t>(a.duration * SR) + SR, 0.0);
    auto hit = [&](const std::vector<double>& s, double t) {
        if (t >= a.duration) return;
        const long i0 = std::lround(t * SR);
        for (size_t k = 0; k < s.size() && i0 + static_cast<long>(k) < static_cast<long>(x.size()); k++)
            x[static_cast<size_t>(i0) + k] += s[k];
    };
    for (int b = 0; b < 32; b++) {
        const double t0 = b * bar;
        const double shift = (b >= 12 && b < 28) ? SHIFT_S : 0.0;
        for (int st : {0, 4, 8, 12}) {
            hit(K, t0 + st * step16 + shift);
            a.kicks.push_back(t0 + st * step16 + shift);
        }
        for (int st : {2, 6, 10, 14}) hit(H, t0 + st * step16);
    }
    x.resize(static_cast<size_t>(a.duration * SR));
    double ss = 0.0;
    for (double v : x) ss += v * v;
    const double g = std::pow(10.0, MIX_RMS_DBFS / 20.0) / std::sqrt(ss / x.size()) *
                     std::pow(10.0, DEVICE_LEVEL_DB / 20.0);
    for (double& v : x) v *= g;
    a.pcm = std::move(x);
    return a;
}

struct Event {
    double t;     // s
    double r;     // the residual, frames (+ late)
};

// Plan 4.17's event residual (information): the 'E' lines' offset, at the event's frame.
std::vector<Event> readEvents(const std::string& path) {
    std::vector<Event> out;
    std::istringstream in(gate::slurp(path));
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("E,", 0) != 0) continue;
        const auto f = gate::splitComma(line);
        if (f.size() != 9) throw std::runtime_error("a malformed E line in " + path + ": " + line);
        out.push_back({std::stod(f[1]) / FRAMES_PER_S, std::stod(f[4])});
    }
    return out;
}

// The verdict's residual: the phase at each true kick as the tracker predicted it before the kick could reach it (the F
// line of the last frame that ends before the kick's sample, carried forward to the kick's time at that frame's
// period; the kick's own event, and its correction, come frames later), as frames past the nearest kick-spaced
// position from the cycle's start, less its mean over the steady window.
std::vector<Event> phaseAtKicks(const std::string& tracePath, const A7& a) {
    struct F {
        double phase = -1.0, period = 0.0;
    };
    std::vector<F> fr;
    std::istringstream in(gate::slurp(tracePath));
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("F,", 0) != 0) continue;
        const auto f = gate::splitComma(line);
        if (f.size() != 5) throw std::runtime_error("a malformed F line in " + tracePath + ": " + line);
        const size_t k = static_cast<size_t>(std::stoul(f[1]));
        if (fr.size() <= k) fr.resize(k + 1);
        fr[k] = {std::stod(f[2]), std::stod(f[3])};
    }
    const double beatF = a.beat * FRAMES_PER_S;
    std::vector<Event> out;
    for (double t : a.kicks) {
        const double x = t * FRAMES_PER_S;             // the kick's sample time, frames
        const size_t k = static_cast<size_t>(std::floor(x));   // the last frame that ends before the kick's sample
        if (k >= fr.size() || fr[k].phase < 0.0 || fr[k].period <= 1.0) continue;
        double e = fr[k].phase * fr[k].period + (x - static_cast<double>(k));   // frames past the cycle's start
        e -= beatF * std::floor(e / beatF + 0.5);      // the nearest kick-spaced position (any cycle level)
        out.push_back({t, e});
    }
    double sum = 0.0;
    int n = 0;
    for (const auto& e : out)
        if (e.t >= STEADY_FROM_S && e.t < a.step) sum += e.r, n++;
    if (n < 16) throw std::runtime_error("fewer than 16 kicks in the steady window");
    for (auto& e : out) {
        e.r -= sum / n;
        e.r -= beatF * std::floor(e.r / beatF + 0.5);
    }
    if (std::getenv("L7_LIST"))
        for (const auto& e : out) std::printf("kick %.3f %.3f\n", e.t, e.r);
    return out;
}

struct Transition {
    double worstSettled = 0.0;   // max |r| from the 5th kick
    double overshoot = 0.0;      // max of -s r (0 when none)
    int events = 0;
    bool pass = false;
};

Transition judge(const std::vector<Event>& ev, double from, double to, double s) {
    Transition tr;
    int k = 0;
    for (const auto& e : ev) {
        if (e.t < from || e.t >= to) continue;
        k++;
        if (k >= SETTLE_EVENT || s == 0.0) tr.worstSettled = std::max(tr.worstSettled, std::fabs(e.r));
        tr.overshoot = std::max(tr.overshoot, -s * e.r);
    }
    tr.events = k;
    tr.pass = k >= (s == 0.0 ? 16 : SETTLE_EVENT + 8) && tr.worstSettled <= TOL_FRAMES && tr.overshoot <= TOL_FRAMES;
    return tr;
}

struct Verdict {
    Transition steady, up, down;
    bool pass = false;
};

Verdict verdict(const std::vector<Event>& ev, const A7& a) {
    Verdict v;
    v.steady = judge(ev, STEADY_FROM_S, a.step, 0.0);
    v.up = judge(ev, a.step, a.end, +1.0);
    v.down = judge(ev, a.end, a.duration + 1.0, -1.0);
    v.pass = v.steady.pass && v.up.pass && v.down.pass;
    return v;
}

void print(const char* what, const std::string& mode, int seed, const Verdict& v) {
    std::printf("L7 mode=%s seed=%d %s: steady worst %.2f (%d) | step: from the 5th worst %.2f, overshoot %.2f (%d) | "
                "end: worst %.2f, overshoot %.2f (%d) frames: %s\n",
                mode.c_str(), seed, what, v.steady.worstSettled, v.steady.events, v.up.worstSettled, v.up.overshoot,
                v.up.events, v.down.worstSettled, v.down.overshoot, v.down.events, v.pass ? "PASS" : "FAIL");
}

int usage(const char* a0) {
    std::fprintf(stderr, "usage: %s --harness PATH [--mode on|events|off] [--seeds 0,1,2,3] [--expect pass|fail] [--keep DIR]\n", a0);
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    std::string harness, mode = "on", expect = "pass", keep;
    std::vector<int> seeds = {0, 1, 2, 3};
    for (int i = 1; i < argc; i++) {
        const std::string k = argv[i];
        if (i + 1 >= argc) return usage(argv[0]);
        const std::string v = argv[++i];
        if (k == "--harness") harness = v;
        else if (k == "--mode") mode = v;
        else if (k == "--expect") expect = v;
        else if (k == "--keep") keep = v;
        else if (k == "--seeds") {
            seeds.clear();
            std::stringstream ss(v);
            std::string x;
            while (std::getline(ss, x, ',')) seeds.push_back(std::stoi(x));
        } else return usage(argv[0]);
    }
    if (harness.empty() || (mode != "on" && mode != "events" && mode != "off") ||
        (expect != "pass" && expect != "fail") || seeds.empty())
        return usage(argv[0]);
    const char* tmpEnv = std::getenv("TMPDIR");
    std::string tmpl = std::string(tmpEnv && *tmpEnv ? tmpEnv : "/tmp") + "/l7_step.XXXXXX";
    if (keep.empty() && !mkdtemp(tmpl.data())) {
        std::perror("mkdtemp");
        return 1;
    }
    if (!keep.empty()) std::filesystem::create_directories(keep);
    const std::string tmp = keep.empty() ? tmpl : keep;
    bool allPass = true, error = false;
    for (int seed : seeds) {
        try {
            const A7 a = synthA7(static_cast<uint64_t>(seed));
            const std::string base = tmp + "/a7_" + std::to_string(seed);
            gate::writePcm(base + ".pcm", a.pcm);
            const gate::Run h = gate::run({harness, base + ".pcm", base + ".csv", "60", "0.25", "1", "--phase-s5=" + mode,
                                           "--phase-s5-dump=" + base + ".dump", "--phase-trace=" + base + ".trace"},
                                          base + ".harness");
            if (h.exitCode != 0)
                throw std::runtime_error("harness exit " + std::to_string(h.exitCode) + ": " + h.err.substr(0, 2000));
            const Verdict ph = verdict(phaseAtKicks(base + ".trace", a), a);
            const Verdict evr = verdict(readEvents(base + ".dump"), a);
            allPass = allPass && ph.pass;
            print("phase at the kicks (the verdict)", mode, seed, ph);
            print("event residual (plan 4.17, information)", mode, seed, evr);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "ERROR seed %d: %s\n", seed, e.what());
            error = true;
        }
    }
    if (keep.empty()) std::filesystem::remove_all(tmp);
    if (error) return 1;
    const bool ok = (expect == "pass") == allPass;
    std::printf("L7 mode=%s: %s (expected %s)\n", mode.c_str(), allPass ? "every seed passes" : "a seed fails",
                expect.c_str());
    return ok ? 0 : 1;
}
