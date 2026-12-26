// H2's synthetic known-answer test (docs/COUPLED_RHYTHM_PLAN_2026_12.md 5.3h): the hi-hat grid as period evidence on the
// real tracker (the harness binary it is given), on scenes whose answers are known by construction. A CI gate.
//
// The scenes (tests/tracker/scene_synth.h: synth.py's kick and hat; 60 s, -10 dBFS RMS, then the device's -50 dB):
//   SYNC   the 3-3-2 kick at 128 BPM (trap's and dnb-liquid's shape, plan 9: kicks on steps 0, 6 and 12 of every bar,
//          so the kick intervals are 1.5, 1.5 and 1 beats), closed hats on every 16th. Today's choice holds 1.5 beats
//          (or its multiples) on most decisions; the hats' grid is the beat's binary subdivision, which contradicts it.
//   BARE   the same kicks with no hats: no tatum.
//   STOP   SYNC for 30 s, then the same kicks with no hats: the tatum goes once its 4.1 s window has passed the last hat.
// Each decision's period (the harness's --tatum-period-dump: today's choice, H2's decision) is read against the true
// beat B: "whole beats" when P / B is within 4% of a whole number 1..8 (any metre: three beats count), "cross-family"
// otherwise. From 8 s (the tatum's window and the tracker's warm-up), seeds 0-3:
//   1. SYNC, off: today's choice is cross-family on at least a third of the decisions (the scene contradicts it);
//   2. SYNC, beat: the tatum is present on at least 90% of the decisions and within 2% of the 16th wherever present;
//      every decision where H2 acted (kept a candidate) is in whole beats; and the cross-family share falls to at most
//      a tenth of off's;
//   3. BARE, beat and period: the tatum is absent at every decision, and every row of the harness's output equals the
//      run with the switch off, byte for byte (today's choice kept where there is no tatum).
//   4. STOP, beat: from 36 s (the last hat at 30 s, the window 4.1 s, a 2 s margin) the tatum is absent at every
//      decision and H2's decision is today's (no stale tatum).
// The same with --tatum-period=period on SYNC (2) is reported, not tested.
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -Itests/tracker tests/tracker/tatum_period_scene.cpp -o build/tatum_period_scene
//   build/tatum_period_scene --harness build/tracker_harness [--seeds 0,1,2,3] [--keep DIR] [--expect pass|fail]
// Exit 0 when the verdict is the expected one (default pass), 1 otherwise or on any harness failure.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "gate_io.h"
#include "scene_synth.h"

namespace {

constexpr double BPM = 128.0;
constexpr double FRAMES_PER_S = 62.5;
constexpr double FROM_S = 8.0;
constexpr double TOL = 0.04;

std::vector<double> synth(bool hats, uint64_t seed, double hatsUntil = 60.0) {
    gate::Noise rng(0x7A7A11ull * 1000003ull + seed);
    const std::vector<double> K = scene::kick(rng), H = scene::hat(rng);
    const double beat = 60.0 / BPM, bar = 4.0 * beat, step16 = beat / 4.0;
    scene::Mix m(60.0);
    for (int b = 0; b * bar < 60.0; b++) {
        const double t0 = b * bar;
        for (int st : {0, 6, 12}) m.hit(K, t0 + st * step16);
        if (hats)
            for (int st = 0; st < 16; st++)
                if (t0 + st * step16 < hatsUntil) m.hit(H, t0 + st * step16);
    }
    return m.render();
}

struct Line {
    double t;   // the snapshot, s
    int action;
    double tau, unfiltered, h2;
};

std::vector<Line> readDump(const std::string& path) {
    std::vector<Line> out;
    std::istringstream in(gate::slurp(path));
    std::string line;
    std::getline(in, line);   // the header
    while (std::getline(in, line)) {
        const auto f = gate::splitComma(line);
        if (f.size() != 6) throw std::runtime_error("a malformed line in " + path + ": " + line);
        out.push_back({std::stod(f[0]) / FRAMES_PER_S, std::stoi(f[1]), std::stod(f[2]), std::stod(f[3]),
                       std::stod(f[4])});
    }
    return out;
}

// P in whole beats of B (1..8, within 4%)?
bool wholeBeats(double P, double B) {
    for (int n = 1; n <= 8; n++)
        if (std::fabs(P - n * B) <= TOL * n * B) return true;
    return false;
}

struct Stats {
    int n = 0, tau = 0, tauOff = 0, acted = 0, actedCross = 0, crossToday = 0, crossH2 = 0;
};

Stats stats(const std::vector<Line>& ls, double B) {
    Stats s;
    const double tatumWant = B / 4.0;   // the 16th
    for (const auto& l : ls) {
        if (l.t < FROM_S || !(l.unfiltered > 0.0)) continue;
        s.n++;
        if (l.tau > 0.0) {
            s.tau++;
            if (std::fabs(l.tau / tatumWant - 1.0) > 0.02) s.tauOff++;
        }
        if (l.action == 3) {
            s.acted++;
            if (!wholeBeats(l.h2, B)) s.actedCross++;
        }
        s.crossToday += !wholeBeats(l.unfiltered, B);
        s.crossH2 += !wholeBeats(l.h2, B);
    }
    return s;
}

gate::Run harness(const std::string& h, const std::string& base, const std::string& pcm, const std::string& mode) {
    const gate::Run r = gate::run({h, pcm, base + ".csv", "60", "0.25", "1", "--tatum-period=" + mode,
                                   "--tatum-period-dump=" + base + ".tp"},
                                  base + ".harness");
    if (r.exitCode != 0) throw std::runtime_error(base + ": harness exit " + std::to_string(r.exitCode) + ": " +
                                                  r.err.substr(0, 2000));
    return r;
}

int usage(const char* a0) {
    std::fprintf(stderr, "usage: %s --harness PATH [--seeds 0,1,2,3] [--keep DIR] [--expect pass|fail]\n", a0);
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    std::string h, keep, expect = "pass";
    std::vector<int> seeds = {0, 1, 2, 3};
    for (int i = 1; i < argc; i++) {
        const std::string k = argv[i];
        if (i + 1 >= argc) return usage(argv[0]);
        const std::string v = argv[++i];
        if (k == "--harness") h = v;
        else if (k == "--keep") keep = v;
        else if (k == "--expect") expect = v;
        else if (k == "--seeds") {
            seeds.clear();
            std::stringstream ss(v);
            std::string x;
            while (std::getline(ss, x, ',')) seeds.push_back(std::stoi(x));
        } else return usage(argv[0]);
    }
    if (h.empty() || seeds.empty() || (expect != "pass" && expect != "fail")) return usage(argv[0]);
    const char* tmpEnv = std::getenv("TMPDIR");
    std::string tmpl = std::string(tmpEnv && *tmpEnv ? tmpEnv : "/tmp") + "/tatum_period_scene.XXXXXX";
    if (keep.empty() && !mkdtemp(tmpl.data())) {
        std::perror("mkdtemp");
        return 1;
    }
    if (!keep.empty()) std::filesystem::create_directories(keep);
    const std::string tmp = keep.empty() ? tmpl : keep;
    const double B = FRAMES_PER_S * 60.0 / BPM;
    bool pass = true, error = false;
    for (int seed : seeds) {
        try {
            const std::string sd = tmp + "/s" + std::to_string(seed);
            gate::writePcm(sd + "_sync.pcm", synth(true, static_cast<uint64_t>(seed)));
            gate::writePcm(sd + "_bare.pcm", synth(false, static_cast<uint64_t>(seed)));
            harness(h, sd + "_sync_off", sd + "_sync.pcm", "off");
            harness(h, sd + "_sync_beat", sd + "_sync.pcm", "beat");
            harness(h, sd + "_sync_period", sd + "_sync.pcm", "period");
            const Stats off = stats(readDump(sd + "_sync_off.tp"), B);
            const Stats on = stats(readDump(sd + "_sync_beat.tp"), B);
            const Stats per = stats(readDump(sd + "_sync_period.tp"), B);
            const bool c1 = off.n > 0 && off.crossToday * 3 >= off.n;
            const bool c2 = on.n > 0 && on.tau * 10 >= on.n * 9 && on.tauOff == 0 && on.acted > 0 &&
                            on.actedCross == 0 && on.crossH2 * 10 <= off.crossToday;
            std::printf("seed %d SYNC: %d decisions from %.0f s; off cross-family %d (%.0f%%): %s | beat: tau on %d "
                        "(%d off the 16th), acted %d (%d cross), cross-family %d: %s | period (reported): acted %d, "
                        "cross-family %d\n",
                        seed, off.n, FROM_S, off.crossToday, 100.0 * off.crossToday / off.n, c1 ? "ok" : "FAIL",
                        on.tau, on.tauOff, on.acted, on.actedCross, on.crossH2, c2 ? "ok" : "FAIL", per.acted,
                        per.crossH2);
            bool c3 = true;
            harness(h, sd + "_bare_off", sd + "_bare.pcm", "off");
            const std::string offRows = gate::slurp(sd + "_bare_off.csv");
            for (const char* m : {"beat", "period"}) {
                harness(h, sd + "_bare_" + m, sd + "_bare.pcm", m);
                int present = 0, acted = 0;
                for (const auto& l : readDump(sd + "_bare_" + m + ".tp")) {
                    present += l.tau > 0.0;
                    acted += l.action != 1;
                }
                const bool same = gate::slurp(sd + "_bare_" + m + ".csv") == offRows;
                std::printf("seed %d BARE %s: tau present on %d, not absent on %d, rows %s the off run's\n", seed, m,
                            present, acted, same ? "equal to" : "DIFFERENT from");
                c3 = c3 && present == 0 && acted == 0 && same;
            }
            gate::writePcm(sd + "_stop.pcm", synth(true, static_cast<uint64_t>(seed), 30.0));
            harness(h, sd + "_stop_beat", sd + "_stop.pcm", "beat");
            int after = 0, present = 0, notToday = 0;
            for (const auto& l : readDump(sd + "_stop_beat.tp")) {
                if (l.t < 36.0) continue;
                after++;
                present += l.tau > 0.0 || l.action != 1;
                notToday += l.h2 != l.unfiltered;
            }
            const bool c4 = after > 0 && present == 0 && notToday == 0;
            std::printf("seed %d STOP beat: %d decisions from 36 s, tau present or not absent on %d, H2 not today's on %d: "
                        "%s\n", seed, after, present, notToday, c4 ? "ok" : "FAIL");
            pass = pass && c1 && c2 && c3 && c4;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "ERROR seed %d: %s\n", seed, e.what());
            error = true;
        }
    }
    if (keep.empty()) std::filesystem::remove_all(tmp);
    if (error) return 1;
    std::printf("H2 scenes: %s (expected %s)\n", pass ? "every seed passes" : "a seed fails", expect.c_str());
    return (expect == "pass") == pass ? 0 : 1;
}
