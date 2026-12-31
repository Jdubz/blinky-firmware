#pragma once
// Synthetic drum scenes in C++ for the harness-level tests (no Python: CLAUDE.md, "C++ Only"): tests/tracker/synth.py's
// kick and hat (the same formulas; the noise is SplitMix64's, gate_io.h, not numpy's, so the audio matches synth.py's in
// kind, not sample for sample), placed on a 16-step grid and mixed at -10 dBFS RMS, then the device's -50 dB.
// Used by l7_step.cpp (4f's A7) and tatum_period_scene.cpp (H2's scenes).

#include <algorithm>
#include <cmath>
#include <vector>

#include "gate_io.h"

namespace scene {

constexpr int SR = 16000;
constexpr double MIX_RMS_DBFS = -10.0, DEVICE_LEVEL_DB = -50.0;

// synth.py's kick: 0.30 s, f = 50 + 70 exp(-t / 0.03), the body decaying at 0.08 s, a noise click at 0.002 s x 0.3.
inline std::vector<double> kick(gate::Noise& rng) {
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
inline std::vector<double> hat(gate::Noise& rng) {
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

// synth.py's room: a kick the hit score knows, with a noise layer (once differenced, so without lows; decaying at 0.05 s),
// and pink noise (white through Kellet's three-pole filter) of RMS 0.05 to lay it over. In digital silence the score
// puts every bare kick near 0, and the pattern lock has no kick to predict.
inline std::vector<double> roomKick(gate::Noise& rng) {
    std::vector<double> x = kick(rng);
    double last = 0.0;
    for (size_t i = 0; i < x.size(); i++) {
        const double w = rng.uniform() * std::sqrt(1.5);   // its difference has unit RMS
        x[i] += 0.35 * (w - last) * std::exp(-static_cast<double>(i) / SR / 0.05);
        last = w;
    }
    return x;
}
inline void addRoom(std::vector<double>& x, gate::Noise& rng) {
    std::vector<double> p(x.size());
    double b0 = 0.0, b1 = 0.0, b2 = 0.0, ss = 0.0;
    for (double& v : p) {
        const double w = rng.uniform();
        b0 = 0.99765 * b0 + w * 0.0990460;
        b1 = 0.96300 * b1 + w * 0.2965164;
        b2 = 0.57000 * b2 + w * 1.0526913;
        v = b0 + b1 + b2 + w * 0.1848;
        ss += v * v;
    }
    const double g = 0.05 / std::sqrt(ss / static_cast<double>(std::max<size_t>(p.size(), 1)));
    for (size_t i = 0; i < x.size(); i++) x[i] += g * p[i];
}

// A mix buffer of `seconds`: hits added at their sample (rounded), cut at the end.
struct Mix {
    std::vector<double> x;
    double duration;
    explicit Mix(double seconds) : x(static_cast<size_t>(seconds * SR) + SR, 0.0), duration(seconds) {}
    void hit(const std::vector<double>& s, double t) {
        if (t >= duration) return;
        const long i0 = std::lround(t * SR);
        for (size_t k = 0; k < s.size() && i0 + static_cast<long>(k) < static_cast<long>(x.size()); k++)
            x[static_cast<size_t>(i0) + k] += s[k];
    }
    // The mix at MIX_RMS_DBFS, then DEVICE_LEVEL_DB (-1..1 at the device level).
    std::vector<double> render() const {
        std::vector<double> y(x.begin(), x.begin() + static_cast<long>(duration * SR));
        double ss = 0.0;
        for (double v : y) ss += v * v;
        const double g = std::pow(10.0, MIX_RMS_DBFS / 20.0) / std::sqrt(ss / y.size()) *
                         std::pow(10.0, DEVICE_LEVEL_DB / 20.0);
        for (double& v : y) v *= g;
        return y;
    }
};

}  // namespace scene
