#pragma once

#include <math.h>

// Is a multiplied tempo candidate's period more than its sub-period repeated? (coupled-rhythm plan 9, "The
// nested-period test", 2026-12-22). Pure, so AudioTracker's pass 2 and the batch reference
// (tests/tracker/acf_reference.h) run the same arithmetic and tests/unit/test_acf_peak_lag.cpp tests it.
//
// Pass 2 used to divide a candidate's score by sqrt(multiplier), so a bar had to fold to m times the beat's variance.
// var(fold at mP) = var(the P fold tiled) + R, R the structure the bar adds; sqrt(m) asked R >= (m - 1) var(P fold),
// the bar's extra structure against the beat's own contrast, not against noise: the stronger the beat, the more a real
// bar was refused (beats that differ: a clap kit, a bass line every two beats, a breakbeat).
//
// The test asks whether the d sub-periods of a candidate's period differ by more than their epoch-to-epoch noise:
// the nested form of the phase-binned one-way ANOVA period test (Schwarzenberg-Czerny 1989, the AoV periodogram;
// Davies 1990), the question astronomy asks of a doubled period (alternate eclipses accepted as different only beyond
// their errors, ~3 sigma), and the meter as the period at which beat segments recur (Gouyon & Herrera 2003). A
// candidate the test rejects is explained by its sub-period (Sethares & Staley 1999: the smallest period that explains
// the signal), and pass 2 doesn't score it.
//
// The sampled onset signal is not exactly sub-periodic below a frame. An onset lands on a whole frame, so where m P is
// near a whole frame count each beat position keeps the same quantization offset every bar: alike beats differ by up
// to a frame of timing, deterministically, and no epoch-to-epoch noise covers it (on synthetic audio there is none). A
// pure noise test then accepts x3 on an isochronous kick train at 146 BPM (77.05 ~ 77 frames; z 7.5): the
// lag-quantization bias the own-peak work removed. So the null allows it (the plan's one mechanism fix, found by unit
// case 9 before any track was read):
//   - each sub-period is compared smoothed over +-BOX frames (a trapezoid, box +-1 then box +-(BOX - 1)), so a
//     sub-frame shift moves its profile linearly; +-3 frames is the pattern-lock scorer's hit window (+-50 ms at
//     62.5 Hz): two beats whose events agree within it predict the same hits;
//   - a class's value at bin j differs from the common profile only by how far it falls outside the common profile's
//     range over j +- QUANT frames (one frame: the quantization width): the LB_Keogh envelope (Keogh &
//     Ratanamahatana 2005) with a warping window of one frame. Each onset may sit a frame off on its own, which a
//     single shift per class could not allow (the first form of this fix: x8 accepted at 164 BPM, z 9). The envelope
//     only shrinks residuals, so under pure noise the test is conservative.
//
// Effective degrees of freedom: Kish's n_eff = (sum w)^2 / sum w^2 for the recency-weighted epochs; tau = (1 + rho1) /
// (1 - rho1) (the AR(1) correction, Bartlett 1946) for the correlated bins, rho1 from the within-class residuals.
// Accept when the between-class mean square exceeds the within-class one by 3 sigma of F's normal approximation,
// 1 + 3 sqrt(2 / nu1 + 2 / nu2). Neither 3 sigma nor +-3 frames is tuned (plan 9's gate fixes both).
namespace NestedPeriod {

constexpr int BOX = 3;            // the area window's half-width, frames (the scorer's +-50 ms)
constexpr float SIGMAS = 3.0f;    // the acceptance in sigmas of the null
constexpr int MAX_CLASSES = 3;
constexpr int QUANT = 1;          // the timing an onset may differ by under the null: one frame (onset quantization)
constexpr int MAX_KERN = 2 * BOX + 1;

// The sub-period a multiplier is tested against: half the period for an even multiplier (x2 against the beat, x4
// against the half-bar, a derived x2 / x4 likewise), a third for x3.
inline int classesFor(int multiplier) { return multiplier % 2 == 0 ? 2 : 3; }

struct Accum {
    int d = 0;          // classes (sub-periods per period)
    int lb = 0;         // bins per class
    float sub = 0.0f;   // the sub-period, frames
    float w = 0.0f;     // sum of epoch weights
    float w2 = 0.0f;    // sum of squared weights
    float q = 0.0f;     // sum w a^2 over every class bin
    float c = 0.0f;     // sum w a_j a_j+1 within each class
    float* sum = nullptr;   // d * lb weighted sums (the caller's storage)
    float* seg = nullptr;   // lb samples of one sub-segment (the caller's storage)
    int kh = 0;             // the smoothing kernel's half-width
    float kern[MAX_KERN] = {};
};

inline float sampleAt(const float* x, float idx) {   // AudioTracker::sampleLinear
    const int i = static_cast<int>(idx);
    const float f = idx - static_cast<float>(i);
    return f > 0.0f ? x[i] + f * (x[i + 1] - x[i]) : x[i];
}

// Set up the test of a candidate of integer period `period` (its fold's bins) and fractional `periodF`, multiplier
// > 1. Every class's bins are read inside the period's own epoch: (d - 1) sub + lb <= period - 1, so an epoch starting
// at count - period never reads past the newest sample. false: a sub-period under 2 BOX + 2 frames, too short to
// compare by area; pass 2 doesn't score the candidate (its sub-period, above 2 BOX + 2 for every multiplied
// candidate of a beat lag >= 20, is the explanation the rule keeps). Unreachable from AudioTracker's lags.
inline bool begin(Accum& a, int multiplier, int period, float periodF, float* sum, float* seg, int box = BOX) {
    a = Accum();
    a.d = classesFor(multiplier);
    a.sub = periodF / static_cast<float>(a.d);
    int lb = static_cast<int>(a.sub);
    while (lb > 0 && static_cast<float>(a.d - 1) * a.sub + static_cast<float>(lb) > static_cast<float>(period - 1)) lb--;
    if (lb < 2 * box + 2) return false;
    a.lb = lb;
    // The trapezoid: box +-1 convolved with box +-(box - 1) (half-width box; box 0: no smoothing, the mutant).
    a.kh = box;
    if (box == 0) {
        a.kern[0] = 1.0f;
    } else {
        for (int i = -1; i <= 1; i++)
            for (int j = -(box - 1); j <= box - 1; j++) a.kern[box + i + j] += 1.0f;
    }
    a.sum = sum;
    a.seg = seg;
    for (int i = 0; i < a.d * lb; i++) sum[i] = 0.0f;
    return true;
}

// One epoch starting at `start` (the period's epoch, as pass 2 folds it), weight `wt`.
inline void epoch(Accum& a, const float* x, float start, float wt) {
    const int lb = a.lb;
    for (int k = 0; k < a.d; k++) {
        const float s0 = start + static_cast<float>(k) * a.sub;
        for (int j = 0; j < lb; j++) a.seg[j] = sampleAt(x, s0 + static_cast<float>(j));
        // Smoothed over the segment's own bins (truncated at its edges, alike in every class).
        float prev = 0.0f;
        float* row = a.sum + k * lb;
        for (int j = 0; j < lb; j++) {
            float v = 0.0f;
            const int lo = j - a.kh < 0 ? 0 : j - a.kh, hi = j + a.kh >= lb ? lb - 1 : j + a.kh;
            for (int i = lo; i <= hi; i++) v += a.kern[i - j + a.kh] * a.seg[i];
            row[j] += wt * v;
            a.q += wt * v * v;
            if (j > 0) a.c += wt * prev * v;
            prev = v;
        }
    }
    a.w += wt;
    a.w2 += wt * wt;
}

// The verdict: are the sub-periods different beyond noise? acceptAll: the test's must-fail variant (every candidate
// accepted, as with no test and no sqrt(m)).
struct Verdict { bool ok; float z; float thr; float tau; };   // z = between / within mean square; thr its 3 sigma

inline Verdict test(const Accum& a);
inline bool accept(const Accum& a, bool acceptAll = false) { return acceptAll || test(a).ok; }

inline Verdict test(const Accum& a) {
    Verdict r{false, 0.0f, 0.0f, 0.0f};
    if (a.w <= 0.0f || a.w2 <= 0.0f) return r;
    const int d = a.d, lb = a.lb, n = d * lb;
    const float v1 = a.w - a.w2 / a.w;              // the reliability-weight denominator per bin
    const float neff = a.w * a.w / a.w2;
    if (v1 <= 0.0f || neff <= 1.0f) return r;
    // The common profile g (the classes' mean) at bin j, from the weighted sums.
    auto common = [&](int j) {
        float g = 0.0f;
        for (int k = 0; k < d; k++) g += a.sum[k * lb + j];
        return g / (static_cast<float>(d) * a.w);
    };
    float sumM2 = 0.0f, lag = 0.0f, ssb = 0.0f;
    for (int j = 0; j < lb; j++) {
        float lo = common(j), hi = lo;   // the envelope: the common profile's range over j +- QUANT
        for (int t = j - QUANT; t <= j + QUANT; t++) {
            if (t < 0 || t >= lb || t == j) continue;
            const float c = common(t);
            lo = c < lo ? c : lo;
            hi = c > hi ? c : hi;
        }
        for (int k = 0; k < d; k++) {
            const float m = a.sum[k * lb + j] / a.w;
            sumM2 += m * m;
            const float res = m > hi ? m - hi : (m < lo ? m - lo : 0.0f);
            ssb += res * res;
            if (j + 1 < lb) lag += m * (a.sum[k * lb + j + 1] / a.w);
        }
    }
    const float ssw = a.q - a.w * sumM2;
    const float meanSq = a.q / (a.w * static_cast<float>(n));
    // No measurable noise (every epoch alike to float precision: synthetic audio): any difference beyond rounding is
    // structure. The one case the statistic can't form; the correct answer, not a fallback.
    if (ssw <= 1e-6f * meanSq * a.w * static_cast<float>(n)) { r.ok = ssb > 1e-6f * meanSq; r.z = r.ok ? 1e9f : 0.0f; return r; }
    const float s2 = ssw / (static_cast<float>(n) * v1);                              // within, per sample
    float rho = ((a.c - a.w * lag) / (static_cast<float>(d * (lb - 1)) * v1)) / s2;
    rho = rho < 0.0f ? 0.0f : (rho > 0.95f ? 0.95f : rho);
    const float tau = (1.0f + rho) / (1.0f - rho);
    const int dfb = (d - 1) * lb;                           // between: (d - 1) lb
    const float msb = ssb / (static_cast<float>(dfb) * a.w2 / (a.w * a.w));   // between, per sample (H0)
    const float nu1 = static_cast<float>(dfb) / tau;
    const float nu2 = (neff - 1.0f) * static_cast<float>(n) / tau;
    r.thr = 1.0f + SIGMAS * sqrtf(2.0f / nu1 + 2.0f / nu2);
    r.z = msb / s2;
    r.tau = tau;
    r.ok = msb > r.thr * s2;
    return r;
}

}  // namespace NestedPeriod
