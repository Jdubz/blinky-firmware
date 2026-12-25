// Stress the tracker harness with pathological input at extreme loop rates (a CI gate, C++: CLAUDE.md, "C++ Only for
// Audio Logic and Studies").
//
// Signals are synthesized here (no fixtures): digital silence, a mid-track gap, full-scale clipping, white noise, a
// 50 Hz hum and 128 BPM clicks, each at 15, 60 and 250 loop fps. Build the harness with
// -fsanitize=undefined,float-cast-overflow,float-divide-by-zero -fno-sanitize-recover=all (or ASan) so any UB aborts
// it. Fails (exit 1) if the harness exits non-zero (a UB abort; exit 3 when a firmware BLINKY_ASSERT fired after
// begin()), reports a sanitizer error, writes no rows, or emits a non-finite phase, bpm or period.
//
// Also checks the level normalizer on a smooth, transient-free noise riser (#176): `level` must not stay pinned at
// 1.0 for RISER_MAX_PIN_S or longer during the rise (it used to sit at 1.0 for about 9 s of a 20 dB / 20 s sweep),
// and a single loud hit mid-rise, shorter than one 16 ms PDM block, must not hijack the riser target.
//
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror tests/tracker/stress_gate.cpp -o build/stress_gate
//   build/stress_gate build/tracker_harness_ubsan

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "gate_io.h"

namespace {

constexpr int SR = 16000;
constexpr double DUR_S = 40.0;
constexpr double FPS[] = {15.0, 60.0, 250.0};
constexpr double RISER_MAX_PIN_S = 2.0;
constexpr double RISER_HIT_MAX_DROP = 0.15;
constexpr double HIT_S = 0.010;            // one loud block, under one 16 ms PDM block: the instant-adapt path
                                           // (two consecutive loud blocks) ignores it by design
constexpr double RISE_LO = 10.0, RISE_HI = 30.0;   // the riser's rise (s)
constexpr double PI = 3.14159265358979323846;

using Signal = std::vector<double>;

std::vector<std::pair<std::string, Signal>> signals() {
    const size_t n = static_cast<size_t>(SR * DUR_S);
    gate::Noise rng(1);
    Signal clicks(n, 0.0);
    const size_t period = static_cast<size_t>(SR * 60.0 / 128.0);
    for (size_t i = 0; i < n; i += period)
        for (size_t k = 0; k < 160 && i + k < n; k++)   // a Hann window of 160 samples (np.hanning)
            clicks[i + k] = (0.5 - 0.5 * std::cos(2.0 * PI * static_cast<double>(k) / 159.0)) * 0.9;
    Signal gap = clicks;
    for (size_t i = static_cast<size_t>(n * 0.4); i < static_cast<size_t>(n * 0.6); i++) gap[i] = 0.0;  // 8 s dropout
    Signal clip(n), noise(n), tone(n);
    for (size_t i = 0; i < n; i++) {
        const double t = static_cast<double>(i) / SR;
        const double c = clicks[i] * 8.0 + 0.5 * std::sin(2.0 * PI * 60.0 * t);
        clip[i] = c < -1.0 ? -1.0 : (c > 1.0 ? 1.0 : c);
        noise[i] = rng.uniform();
        tone[i] = 0.8 * std::sin(2.0 * PI * 50.0 * t);
    }
    return {{"zeros", Signal(n, 0.0)}, {"gap", gap}, {"clip", clip}, {"noise", noise}, {"tone50", tone},
            {"click128", clicks}};
}

// 10 s of steady noise, a 20 dB / 20 s noise sweep, 10 s at the top; optionally one loud burst at hitAt (s).
Signal riser(double hitAt = -1.0) {
    gate::Noise rng(5);
    Signal s;
    for (int i = 0; i < 10 * SR; i++) s.push_back(rng.uniform() * 0.15);
    const int n = 20 * SR;
    for (int i = 0; i < n; i++)   // np.geomspace(0.03, 0.3, n)
        s.push_back(rng.uniform() * 0.03 * std::pow(10.0, static_cast<double>(i) / (n - 1)));
    for (int i = 0; i < 10 * SR; i++) s.push_back(rng.uniform() * 0.3);
    if (hitAt >= 0.0) {
        const size_t i0 = static_cast<size_t>(hitAt * SR);
        for (size_t k = 0; k < static_cast<size_t>(HIT_S * SR); k++) s[i0 + k] = rng.uniform() * 0.95;
    }
    return s;
}

std::string tail(const std::string& s, size_t n) { return s.size() > n ? s.substr(s.size() - n) : s; }

std::string fmtFps(double fps) {
    char b[16];
    std::snprintf(b, sizeof b, "%.0f", fps);
    return b;
}

struct Harness {
    std::string exe, tmp;
    // Runs the harness on sig at fps; on success fills csv and returns "", else the failure.
    std::string run(const Signal& sig, double fps, const std::string& tag, gate::Csv& csv) const {
        const std::string pcm = tmp + "/" + tag + ".pcm", out = tmp + "/" + tag + ".csv";
        gate::writePcm(pcm, sig);
        const gate::Run r = gate::run({exe, pcm, out, fmtFps(fps)}, tmp + "/" + tag);
        if (r.exitCode != 0) {
            // Exit 3: a firmware BLINKY_ASSERT fired after begin(); its [ASSERT] text goes to stdout (the Serial stub).
            std::string asserts;
            size_t a = 0;
            while (a < r.out.size()) {
                size_t b = r.out.find('\n', a);
                if (b == std::string::npos) b = r.out.size();
                const std::string line = r.out.substr(a, b - a);
                if (line.find("[ASSERT]") != std::string::npos || line.find("[FALLBACK]") != std::string::npos)
                    asserts += line + "\n";
                a = b + 1;
            }
            return tag + ": exit " + std::to_string(r.exitCode) + "\n" + tail(r.err, 2000) + tail(asserts, 2000);
        }
        if (r.err.find("runtime error") != std::string::npos) return tag + ": sanitizer report\n" + tail(r.err, 2000);
        csv = gate::readCsv(out);
        if (csv.rows == 0) return tag + ": no output rows";
        return "";
    }
};

bool allFinite(const std::vector<double>& v) {
    for (double x : v)
        if (!std::isfinite(x)) return false;
    return true;
}

// The run's (t, level) over the whole run, checked: a level column, finite, and at least 10 rows in the rise.
std::string levelOf(const Harness& h, const Signal& sig, double fps, const std::string& tag, std::vector<double>& t,
                    std::vector<double>& lv) {
    gate::Csv c;
    const std::string err = h.run(sig, fps, tag, c);
    if (!err.empty()) return err;
    if (!c.has("level")) return tag + ": no level output";
    t.clear();
    for (double ms : c["t_ms"]) t.push_back(ms / 1000.0);
    lv = c["level"];
    size_t inRise = 0, bad = 0;
    for (size_t i = 0; i < t.size(); i++) {
        if (t[i] >= RISE_LO && t[i] < RISE_HI) inRise++;
        if (!std::isfinite(lv[i])) bad++;
    }
    if (inRise < 10) return tag + ": only " + std::to_string(inRise) + " rows in the rise window";
    if (bad) return tag + ": non-finite level (" + std::to_string(bad) + " rows)";
    return "";
}

// level must not stay pinned at 1.0 for RISER_MAX_PIN_S during a smooth rise (#176).
std::string checkRiser(const Harness& h, double fps) {
    const std::string tag = "riser@" + fmtFps(fps) + "fps";
    std::vector<double> t, lv;
    const std::string err = levelOf(h, riser(), fps, tag, t, lv);
    if (!err.empty()) return err;
    std::vector<double> tt;
    std::vector<bool> pinned;
    for (size_t i = 0; i < t.size(); i++)
        if (t[i] >= RISE_LO && t[i] < RISE_HI) {
            tt.push_back(t[i]);
            pinned.push_back(lv[i] >= 0.999);
        }
    double longest = 0.0, cur = 0.0;
    for (size_t i = 1; i < tt.size(); i++) {
        cur = (pinned[i] && pinned[i - 1]) ? cur + (tt[i] - tt[i - 1]) : 0.0;
        if (cur > longest) longest = cur;
    }
    if (longest >= RISER_MAX_PIN_S) {
        char b[160];
        std::snprintf(b, sizeof b, ": level pinned at 1.0 for %.1f s during the rise (limit %.0f s, #176)", longest,
                      RISER_MAX_PIN_S);
        return tag + b;
    }
    return "";
}

// A single loud hit mid-rise must not hijack the riser target (#176 review): the level 0.5-3 s after the hit,
// against the same riser without it.
std::string checkRiserHit(const Harness& h, double fps) {
    const std::string tag = "riser_hit@" + fmtFps(fps) + "fps";
    const double hit = 20.0;
    std::vector<double> tb, lb, th, lh;
    std::string err = levelOf(h, riser(), fps, tag + "_base", tb, lb);
    if (!err.empty()) return err;
    err = levelOf(h, riser(hit), fps, tag, th, lh);
    if (!err.empty()) return err;
    double drop = 0.0;
    for (int i = 0; i < 50; i++) {   // np.linspace(hit + 0.5, hit + 3.0, 50)
        const double q = hit + 0.5 + 2.5 * i / 49.0;
        drop += gate::interp(q, tb, lb) - gate::interp(q, th, lh);
    }
    drop /= 50.0;
    if (drop > RISER_HIT_MAX_DROP) {
        char b[200];
        std::snprintf(b, sizeof b,
                      ": level after a single mid-rise hit is %.2f below the no-hit run (limit %.2f); the hit "
                      "hijacked the riser peak",
                      drop, RISER_HIT_MAX_DROP);
        return tag + b;
    }
    return "";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s HARNESS\n", argv[0]);
        return 2;
    }
    char tmpl[] = "/tmp/stress_gate.XXXXXX";
    if (!mkdtemp(tmpl)) {
        std::perror("mkdtemp");
        return 2;
    }
    const Harness h{argv[1], tmpl};
    std::vector<std::string> failures;
    int total = 0;
    try {
        for (const auto& [name, x] : signals())
            for (double fps : FPS) {
                total++;
                const std::string label = name + "@" + fmtFps(fps) + "fps";
                gate::Csv c;
                const std::string err = h.run(x, fps, label, c);
                if (!err.empty()) {
                    failures.push_back(err);
                    continue;
                }
                std::string bad;
                for (const char* col : {"phase", "bpm", "period_f"})
                    if (!allFinite(c[col])) bad += std::string(bad.empty() ? "" : ", ") + col;
                if (!bad.empty()) {
                    failures.push_back(label + ": non-finite " + bad);
                    continue;
                }
                std::printf("ok  %-18s rows=%6zu bpm_end=%7.2f\n", label.c_str(), c.rows, c["bpm"].back());
            }
        for (double fps : FPS)
            for (const auto& [name, check] :
                 std::vector<std::pair<std::string, std::function<std::string(const Harness&, double)>>>{
                     {"riser", checkRiser}, {"riser_hit", checkRiserHit}}) {
                total++;
                const std::string err = check(h, fps);
                if (err.empty())
                    std::printf("ok  %s@%sfps\n", name.c_str(), fmtFps(fps).c_str());
                else
                    failures.push_back(err);
            }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "stress_gate: %s\n", e.what());
        std::filesystem::remove_all(tmpl);
        return 2;
    }
    std::filesystem::remove_all(tmpl);
    for (const auto& f : failures) std::printf("FAIL %s\n", f.c_str());
    std::printf("%d/%d passed\n", total - static_cast<int>(failures.size()), total);
    return failures.empty() ? 0 : 1;
}
