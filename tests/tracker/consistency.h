#pragma once
// Repetition consistency (#340): does repeated audio get repeated light? (host only, for the corpus gate; C++ only:
// CLAUDE.md, "C++ Only for Audio Logic and Studies")
//
// Music repeats. Where a track's audio at time t matches its audio one repeat later (t + L), a detector that follows
// the music as a person hears it fires the same hits at both, with the same strengths. Where it doesn't, the same
// hit shows in one bar and is silent in the next: "somewhat random which hits trigger". This scores exactly that,
// and it needs no labels: the reference is the track's own audio.
//
//   1. Features: log-mel frames of the clean decoded file (not the device-level copy, whose quantization noise is
//      part of what is being tested), on a finer, overlapping hop than the firmware's 16 ms frames. With the
//      firmware's framing, a hit's strength depends on where it lands in a frame (#178), and a repeat it changed
//      would drop out of the regions instead of being scored.
//   2. Repeat lag L: the peak of the mean frame-to-frame similarity over lags in [LAG_MIN_S, LAG_MAX_S] that stands
//      highest above the curve's local median (short lags are always more alike, so the raw maximum drifts to the
//      floor). Only local maxima count, never an end of the range; refined to a fraction of a frame.
//   3. Repeated regions: frames whose +-PATCH_S patch correlates with the patch one lag later above that track's own
//      null: the same correlation at random lags off the 16th-note grid (L may span 1, 2 or 4 bars: the most that
//      keeps a bar >= MIN_BAR_S), where the audio may genuinely repeat, at least NULL_OFF_GRID of a grid step from
//      every grid line; quantile NULL_QUANTILE. Breakdowns, fills and transitions drop out, so only audio that
//      really repeats is scored.
//   4. Agreement: detections in a repeated region, matched one-to-one with detections one lag later (+-MATCH_TOL_S).
//
//   rep       2 * matched / (detections in the regions + detections one lag later).
//             1 = every hit that fires in one repeat fires in the next.
//   repS      Strength agreement: 1 - sum|s_a - s_b| / sum max(s_a, s_b), where an unmatched detection pairs with 0.
//             1 = same hits at the same strengths.
//   coverage  Share of the scored time that is a repeated region.
//   n         Detections scored (in a repeated region, or one lag after one). Below MIN_SCORED, rep and repS are
//             NaN: too few to say anything.
//
// The null's lags are drawn with a seeded SplitMix64 (gate_io.h), not numpy's generator, which the Python original
// used: the threshold moves by sampling noise, the method doesn't. Built without -ffast-math (it returns NaN).

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gate_io.h"

namespace consistency {

constexpr int SR = 16000;
constexpr int HOP = 128;  // 8 ms, half the firmware's frame (see 1. above)
constexpr int WIN = 1024;
constexpr int N_MELS = 40;
constexpr double FMIN = 30.0, FMAX = 8000.0;
constexpr double LAG_MIN_S = 1.5, LAG_MAX_S = 8.0;  // a bar at 160 BPM up to two bars at 60
constexpr double PATCH_S = 0.25;
constexpr double NULL_QUANTILE = 0.99;
constexpr int NULL_LAGS = 64;
constexpr double MIN_BAR_S = 1.3;       // a 4-beat bar at 185 BPM, faster than anything in edm/
constexpr double NULL_OFF_GRID = 0.35;  // of a 16th-note step: null lags sit between grid lines
constexpr double BASELINE_S = 0.5;      // local-median window of the lag curve
constexpr double MATCH_TOL_S = 0.032;   // two frames: a hit that moves by one frame still counts
constexpr int MIN_SCORED = 20;          // fewer detections in repeated audio than this is no evidence either way
constexpr double PI = 3.14159265358979323846;
constexpr double NaN = std::numeric_limits<double>::quiet_NaN();

using Frames = std::vector<std::vector<double>>;  // [frame][band]

struct Repetition {
    double lagS = 0, frameS = 0, threshold = 0;
    std::vector<bool> mask;  // per frame: true where the patch here repeats one lag later

    bool repeated(double t) const {
        const double i = std::nearbyint(t / frameS);  // np.round: half to even
        return i >= 0 && i < static_cast<double>(mask.size()) && mask[static_cast<size_t>(i)];
    }
};

// In-place iterative radix-2 FFT (n a power of two).
inline void fft(std::vector<std::complex<double>>& a) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; i++) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        const double ang = -2.0 * PI / static_cast<double>(len);
        for (size_t i = 0; i < n; i += len)
            for (size_t k = 0; k < len / 2; k++) {
                const std::complex<double> w(std::cos(ang * k), std::sin(ang * k));
                const auto u = a[i + k], v = a[i + k + len / 2] * w;
                a[i + k] = u + v;
                a[i + k + len / 2] = u - v;
            }
    }
}

inline std::vector<std::vector<double>> melFilterbank() {
    auto hzToMel = [](double f) { return 2595.0 * std::log10(1.0 + f / 700.0); };
    const double m0 = hzToMel(FMIN), m1 = hzToMel(FMAX);
    std::vector<double> edges(N_MELS + 2);
    const double step = (m1 - m0) / (N_MELS + 1);
    for (int i = 0; i < N_MELS + 2; i++) {  // np.linspace: start + i * step, the end exact
        const double m = i == N_MELS + 1 ? m1 : i * step + m0;
        edges[i] = 700.0 * (std::pow(10.0, m / 2595.0) - 1.0);
    }
    const int nb = WIN / 2 + 1;
    const double binHz = 1.0 / (WIN * (1.0 / SR));  // np.fft.rfftfreq(WIN, 1 / SR): k * binHz
    std::vector<std::vector<double>> fb(N_MELS, std::vector<double>(nb, 0.0));
    for (int m = 0; m < N_MELS; m++) {
        const double lo = edges[m], mid = edges[m + 1], hi = edges[m + 2];
        double sum = 0;
        for (int k = 0; k < nb; k++) {
            const double b = k * binHz;
            fb[m][k] = std::max(0.0, std::min((b - lo) / (mid - lo), (hi - b) / (hi - mid)));
            sum += fb[m][k];
        }
        if (!(sum > 0)) throw std::logic_error("empty mel band");
    }
    return fb;
}

// Log-mel frames (n_frames, N_MELS) at HOP, from float samples.
inline Frames logMel(const std::vector<double>& x) {
    if (x.size() < static_cast<size_t>(WIN))
        throw std::runtime_error("audio too short for one frame (" + std::to_string(x.size()) + " samples)");
    const size_t n = 1 + (x.size() - WIN) / HOP;
    const auto fb = melFilterbank();
    std::vector<double> win(WIN);
    for (int k = 0; k < WIN; k++) win[k] = 0.5 - 0.5 * std::cos(2.0 * PI * k / (WIN - 1));  // np.hanning
    Frames out(n, std::vector<double>(N_MELS));
    std::vector<std::complex<double>> buf(WIN);
    std::vector<double> mag(WIN / 2 + 1);
    for (size_t f = 0; f < n; f++) {
        for (int k = 0; k < WIN; k++) buf[k] = x[f * HOP + k] * win[k];
        fft(buf);
        for (int k = 0; k <= WIN / 2; k++) mag[k] = std::abs(buf[k]);
        for (int m = 0; m < N_MELS; m++) {
            double s = 0;
            for (int k = 0; k <= WIN / 2; k++) s += mag[k] * fb[m][k];
            out[f][m] = std::log1p(1000.0 * s);
        }
    }
    return out;
}

// Sum over frames [i-half, i+half] (clipped at the ends), for each frame i.
inline std::vector<double> windowSums(const std::vector<double>& v, int half) {
    const size_t n = v.size();
    std::vector<double> c(n + 1, 0.0);
    for (size_t i = 0; i < n; i++) c[i + 1] = c[i] + v[i];
    std::vector<double> out(n);
    for (size_t i = 0; i < n; i++)
        out[i] = c[std::min(i + half + 1, n)] - c[i >= static_cast<size_t>(half) ? i - half : 0];
    return out;
}

// Pearson r between the patch at frame i and the patch at i + lag, for i < n - lag.
inline std::vector<double> patchCorr(const Frames& f, size_t lag, int half) {
    const size_t m = f.size() - lag;
    std::vector<double> ones(m, 1.0), a1(m), b1(m), aa(m), bb(m), ab(m);
    for (size_t i = 0; i < m; i++) {
        double s1 = 0, s2 = 0, s11 = 0, s22 = 0, s12 = 0;
        for (int k = 0; k < N_MELS; k++) {
            const double a = f[i][k], b = f[i + lag][k];
            s1 += a, s2 += b, s11 += a * a, s22 += b * b, s12 += a * b;
        }
        a1[i] = s1, b1[i] = s2, aa[i] = s11, bb[i] = s22, ab[i] = s12;
    }
    auto k = windowSums(ones, half);
    const auto sa = windowSums(a1, half), sb = windowSums(b1, half), saa = windowSums(aa, half),
               sbb = windowSums(bb, half), sab = windowSums(ab, half);
    std::vector<double> r(m);
    for (size_t i = 0; i < m; i++) {
        k[i] *= N_MELS;
        const double cov = sab[i] - sa[i] * sb[i] / k[i];
        const double var = (saa[i] - sa[i] * sa[i] / k[i]) * (sbb[i] - sb[i] * sb[i] / k[i]);
        // A flat patch (digital silence) has no variance: it repeats nothing, so r = 0.
        r[i] = var > 1e-12 ? cov / std::sqrt(std::max(var, 1e-12)) : 0.0;
    }
    return r;
}

inline double median(std::vector<double> v) {  // np.median
    const size_t n = v.size(), h = n / 2;
    std::nth_element(v.begin(), v.begin() + h, v.end());
    if (n % 2) return v[h];
    const double hi = v[h];
    return 0.5 * (*std::max_element(v.begin(), v.begin() + h) + hi);
}

inline double quantile(std::vector<double> v, double q) {  // np.quantile, linear
    std::sort(v.begin(), v.end());
    const double pos = (v.size() - 1) * q;
    const size_t lo = static_cast<size_t>(std::floor(pos)), hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (v[hi] - v[lo]) * (pos - lo);
}

// The repeat lag and the repeated regions of clean float audio at 16 kHz.
inline Repetition findRepetition(const std::vector<double>& x, uint64_t seed = 0) {
    Frames f = logMel(x);
    const size_t n = f.size();
    std::vector<bool> silent(n);
    std::vector<double> mean(N_MELS, 0.0);
    for (size_t i = 0; i < n; i++) {
        bool any = false;
        for (int k = 0; k < N_MELS; k++) any |= f[i][k] != 0.0;  // digital silence: log1p(0) = 0 in every band
        silent[i] = !any;
        for (int k = 0; k < N_MELS; k++) mean[k] += f[i][k];
    }
    for (auto& m : mean) m /= static_cast<double>(n);
    for (size_t i = 0; i < n; i++)
        for (int k = 0; k < N_MELS; k++)
            // A silent frame stays flat after centering (-mean would make two silent patches correlate at 1).
            f[i][k] = silent[i] ? 0.0 : f[i][k] - mean[k];
    const double frameS = static_cast<double>(HOP) / SR;
    const size_t lo = static_cast<size_t>(LAG_MIN_S / frameS), hi = static_cast<size_t>(LAG_MAX_S / frameS);
    if (n < 2 * hi) throw std::runtime_error("audio too short to find a repeat");
    Frames norm = f;
    for (auto& row : norm) {
        double s = 0;
        for (double v : row) s += v * v;
        const double d = std::max(std::sqrt(s), 1e-9);
        for (double& v : row) v /= d;
    }
    std::vector<double> sim;
    for (size_t lag = lo; lag <= hi; lag++) {
        double s = 0;
        for (size_t i = 0; i + lag < n; i++)
            for (int k = 0; k < N_MELS; k++) s += norm[i][k] * norm[i + lag][k];
        sim.push_back(s / static_cast<double>(n - lag));
    }
    std::vector<size_t> peaks;
    for (size_t k = 1; k + 1 < sim.size(); k++)
        if (sim[k] > sim[k - 1] && sim[k] >= sim[k + 1]) peaks.push_back(k);
    if (peaks.empty()) throw std::runtime_error("no repeat: frame similarity has no peak inside the lag range");
    const long w = std::lround(std::nearbyint(BASELINE_S / frameS));
    size_t k = peaks[0];
    double best = -std::numeric_limits<double>::infinity();
    for (size_t p : peaks) {
        const size_t a = p >= static_cast<size_t>(w) ? p - w : 0, b = std::min(sim.size(), p + w + 1);
        const double e = sim[p] - median(std::vector<double>(sim.begin() + a, sim.begin() + b));
        if (e > best) best = e, k = p;  // np.argmax: the first of equals
    }
    const double y0 = sim[k - 1], y1 = sim[k], y2 = sim[k + 1], den = y0 - 2 * y1 + y2;
    const double frac = den < 0 ? 0.5 * (y0 - y2) / den : 0.0;
    const size_t lag = lo + k;
    const int half = static_cast<int>(std::nearbyint(PATCH_S / frameS));
    const auto r = patchCorr(f, lag, half);
    int bars = 1;
    while ((lag + frac) * frameS / (2 * bars) >= MIN_BAR_S) bars *= 2;
    const double grid = (lag + frac) / (16 * bars);  // a 16th note, in frames
    std::vector<size_t> cands;
    for (size_t L = lo; L <= hi; L++)
        if (std::fabs(L / grid - std::nearbyint(L / grid)) > NULL_OFF_GRID) cands.push_back(L);
    if (cands.empty()) throw std::runtime_error("no off-grid lag for the null");
    gate::Noise rng(seed);
    for (size_t i = cands.size() - 1; i > 0; i--) std::swap(cands[i], cands[rng.next() % (i + 1)]);  // Fisher-Yates
    std::vector<double> null;
    for (size_t c = 0; c < std::min<size_t>(NULL_LAGS, cands.size()); c++) {
        const auto rc = patchCorr(f, cands[c], half);
        for (size_t i = 0; i < rc.size(); i += half) null.push_back(rc[i]);
    }
    Repetition rep;
    rep.lagS = (lag + frac) * frameS;
    rep.frameS = frameS;
    rep.threshold = quantile(null, NULL_QUANTILE);
    rep.mask.assign(n, false);
    for (size_t i = 0; i < r.size(); i++) rep.mask[i] = r[i] > rep.threshold;
    return rep;
}

// One-to-one pairs (i, j) with |a_i - b_j| <= tol over sorted a and b, a maximum matching: chronological, two
// pointers (each a_i takes the earliest b_j still free within tol; the drum scorer's match_count policy).
inline std::vector<std::pair<size_t, size_t>> match(const std::vector<double>& a, const std::vector<double>& b,
                                                    double tol) {
    std::vector<std::pair<size_t, size_t>> pairs;
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (b[j] < a[i] - tol) j++;
        else if (b[j] > a[i] + tol) i++;
        else pairs.emplace_back(i++, j++);
    }
    return pairs;
}

struct Score {
    double rep = NaN, repS = NaN, coverage = NaN, lagS = NaN;
    int n = 0;
};

// rep / repS / coverage for detections (seconds, 0-1 strengths) scored over [tStart, tEnd].
inline Score score(std::vector<std::pair<double, double>> det, const Repetition& rep, double tStart, double tEnd) {
    std::stable_sort(det.begin(), det.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
    const double L = rep.lagS, lo = tStart, hi = tEnd - L;
    Score s;
    s.lagS = L;
    {
        long f0 = static_cast<long>(std::ceil(lo / rep.frameS)), f1 = static_cast<long>(hi / rep.frameS);
        long cnt = 0, in = 0;
        for (long i = f0; i <= f1; i++, cnt++) in += rep.repeated(i * rep.frameS);
        if (cnt > 0) s.coverage = static_cast<double>(in) / cnt;
    }
    // A pair counts when either side lies in the region; a lone detection only when it lies strictly inside.
    // Otherwise a hit on a region's edge loses its partner to a fraction of a frame of lag error (or the tolerance).
    const double tol = MATCH_TOL_S;
    const long grow = static_cast<long>(std::ceil(tol / rep.frameS));
    Repetition nearRep = rep;
    for (size_t i = 0; i < rep.mask.size(); i++) {
        bool any = false;
        for (long d = -grow; d <= grow && !any; d++) {
            const long j = static_cast<long>(i) + d;
            any = j >= 0 && j < static_cast<long>(rep.mask.size()) && rep.mask[j];
        }
        nearRep.mask[i] = any;
    }
    std::vector<double> ta, sa, tb, sb;
    std::vector<bool> ka, kb;
    for (const auto& [t, st] : det) {
        if (t >= lo - tol && t <= hi + tol && nearRep.repeated(t))
            ta.push_back(t), sa.push_back(st), ka.push_back(t >= lo && t <= hi && rep.repeated(t));
        const double u = t - L;
        if (u >= lo - tol && u <= hi + tol && nearRep.repeated(u))
            tb.push_back(u), sb.push_back(st), kb.push_back(u >= lo && u <= hi && rep.repeated(u));
    }
    std::vector<bool> usedA(ta.size()), usedB(tb.size());
    double diff = 0, top = 0, lone = 0;
    int pairs = 0;
    for (const auto& [i, j] : match(ta, tb, tol))
        if (ka[i] || kb[j]) {
            usedA[i] = usedB[j] = true;
            pairs++;
            diff += std::fabs(sa[i] - sb[j]);
            top += std::max(sa[i], sb[j]);
        }
    int loneN = 0;
    for (size_t i = 0; i < ta.size(); i++)
        if (ka[i] && !usedA[i]) loneN++, lone += sa[i];
    for (size_t j = 0; j < tb.size(); j++)
        if (kb[j] && !usedB[j]) loneN++, lone += sb[j];
    s.n = 2 * pairs + loneN;
    if (s.n < MIN_SCORED) return s;
    s.rep = 2.0 * pairs / s.n;
    const double den = top + lone;
    s.repS = den > 0 ? 1.0 - (diff + lone) / den : NaN;
    return s;
}

}  // namespace consistency
