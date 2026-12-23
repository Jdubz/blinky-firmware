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
// The test asks whether the q sub-periods of a candidate's period (q a prime) differ by more than their epoch-to-epoch
// noise: the nested form of the phase-binned one-way ANOVA period test (Schwarzenberg-Czerny 1989, the AoV periodogram;
// Davies 1990), the question astronomy asks of a doubled period (alternate eclipses accepted as different only beyond
// their errors, ~3 sigma), and the meter as the period at which beat segments recur (Gouyon & Herrera 2003). A
// candidate the test rejects is explained by its sub-period (Sethares & Staley 1999: the smallest period that explains
// the signal), and pass 2 doesn't score it. As in their small-to-large search, every divisor counts: the period is
// tested against P / q for each prime q dividing the ratio of any metrical interpretation of it (TempoPrior.h), so a
// 5-beat cycle is asked about its fifth, a 6-beat one about its half and its third (2026-12-22: tested only against
// its half, a 5-beat cycle of an isochronous train passed, its half-cycles being 2.5 beats apart).
//
// Each class is read at whole frames, start + round(k P / q): read between samples (sampleLinear), a sharp peak's
// shape changes with its fractional offset, not just its timing, and on a noise-free train that alone gave z 1187
// (2026-12-22). Rounded reads leave a timing offset of at most half a frame, which the envelope below allows.
//
// The sampled onset signal is not exactly sub-periodic below a frame. An onset lands on a whole frame, so where m P is
// near a whole frame count each beat position keeps the same quantization offset every bar: alike beats differ by up
// to a frame of timing, deterministically, and no epoch-to-epoch noise covers it (on synthetic audio there is none). A
// pure noise test then accepts x3 on an isochronous kick train at 146 BPM (77.05 ~ 77 frames; z 7.5): the
// lag-quantization bias the own-peak work removed. So the null allows it (the plan's one mechanism fix, found by unit
// case 9 before any track was read): a class's value at bin j differs from another class only by how far it falls outside that class's range over
//     j +- QUANT bins: the LB_Keogh envelope (Keogh & Ratanamahatana 2005) with a warping window of QUANT, exact for
//     any shift within it; the residual is that distance averaged over the other classes. QUANT = 2 bins: a class may
//     sit off by its onsets' floor (< 1 frame) plus its whole-frame read's rounding (<= 0.5). Each onset may sit off on
//     its own, which a single shift per class could not allow (the first form of this fix: x8 accepted at 164 BPM,
//     z 9), and against the classes' average a pure shift still left a residual at every peak (averaging shifted
//     copies lowers the top). The envelope only shrinks residuals, so under pure noise the test is conservative.
// Each epoch's sub-periods are compared smoothed over +-BOX frames, the scorer's +-50 ms hit window (a trapezoid: box
// +-1 convolved with box +-(BOX - 1)). A one-frame onset that lands a frame earlier or later from epoch to epoch swings
// a bin between its peak and its tail, and that within-class spread swamped real differences: two-beat cycles whose
// beats alternate 1 and 0.5 read z 1.67 against 1.86 unsmoothed (unit case 10). The trapezoid keeps a hit's area in
// place under a frame of jitter. (Its mutant passes case 9, kick trains with nothing to jitter between, and for that
// the smoothing was briefly removed; case 10 is the case it serves, and its mutant fails there.)
//
// Every epoch the buffer holds weighs the same, as in the AoV (each cycle a replicate): under the null the
// minimum-variance choice. (2026-12-22: the first form reused pass 2's recency weights, exp(-0.2 e); four chance drops
// in a row at one beat of A10's newest epochs, ~64 % of the weight, then read z 6.8 against 6.2, and 3.1 against 5.8
// unweighted.) The weight algebra below stays general (w, w2; Kish's n_eff = (sum w)^2 / sum w^2 = epochs here).
// Degrees of freedom. The bins are neither
// independent (the smoothing alone correlates neighbours 0.92) nor of equal variance (an onset's bins carry nearly all
// of it): the repeated-measures case, whose standard answer is the Greenhouse-Geisser epsilon (Greenhouse & Geisser
// 1959, from Box 1954's theorem on quadratic forms in ANOVA): both mean squares are scaled chi-squares on
// epsilon times their nominal dof, epsilon = (tr S)^2 / (lb tr S^2), S the bins' within-class covariance. Deviation: S
// is modelled separably, S_ij = rho_|i-j| sigma_i sigma_j (per-bin variances, Satterthwaite 1946; one lag correlation
// pooled over bins), banded at 2 BOX lags (the smoothing's span), for lb + 2 BOX + 1 floats rather than lb (2 BOX + 1).
// (2026-12-22: the first form used tau = (1 + rho1) / (1 - rho1), Bartlett's factor for the variance of a MEAN, where a
// mean square's needs squared correlations; with the smoothing that left nu1 ~ 2.)
// Accept when the F ratio exceeds its 3-sigma point, from the Paulson (1942) cube-root normal transform of F
// (Abramowitz & Stegun 26.6.15; within ~3 % of the exact quantile at nu1 = 2). The first form used F's linear normal
// approximation, 1 + 3 sqrt(2 / nu1 + 2 / nu2), 3.8 at nu1 ~ 2 where F's 3-sigma point is ~6.6: A10's randomly
// dropped kicks then passed x3. None of 3 sigma, QUANT and BOX is tuned (plan 9's gate fixed 3 sigma; QUANT and BOX
// are derived).
namespace NestedPeriod {

constexpr int BOX = 3;            // the smoothing half-width, frames (the scorer's +-50 ms at 62.5 Hz)
constexpr float SIGMAS = 3.0f;    // the acceptance in sigmas of the null
constexpr int QUANT = 2;          // bins a class may be off by under the null: onset floor (< 1) + read rounding (<= 0.5)
constexpr int MAX_KERN = 2 * BOX + 1;
constexpr int LAGS = 2 * BOX;     // the covariance band, lags (the smoothing's span)
constexpr int MAX_PRIMES = 6;
// The fewest epochs the test reads. The F null assumes Gaussian bins; an onset train's noise is hits present or
// absent, and with few epochs a chance absence at one position in every epoch leaves no within-class noise to see:
// a null simulation (isochronous impulse trains, hits dropped at random, 4000 seeds a cell) accepted 0.8-3.7 % at 2-3
// epochs against the nominal 0.13 %, and at 5 epochs <= 0.03 % with 20 % drops and <= 0.23 % with 40 % (q 2, 3, 4).
// Derived from that simulation, not from any track. (No test of any form can claim 3 sigma from two repetitions: a
// distribution-free one over 2 epochs x 3 classes has 15 partitions, p >= 0.067.)
constexpr int MIN_EPOCHS = 5;     // distinct primes of the ratios (a ratio is at most 264 / 20 = 13)

// The distinct prime factors of m, ascending; returns how many (at most maxOut).
inline int primeFactors(int m, int* out, int maxOut) {
    int n = 0;
    for (int p = 2; p * p <= m; p++) {
        if (m % p) continue;
        if (n < maxOut) out[n++] = p;
        while (m % p == 0) m /= p;
    }
    if (m > 1 && n < maxOut) out[n++] = m;
    return n;
}

// Adds m's primes to a distinct set.
inline int addPrimes(int m, int* set, int n, int maxOut) {
    int f[MAX_PRIMES];
    const int k = primeFactors(m, f, MAX_PRIMES);
    for (int i = 0; i < k; i++) {
        bool have = false;
        for (int j = 0; j < n; j++) have = have || set[j] == f[i];
        if (!have && n < maxOut) set[n++] = f[i];
    }
    return n;
}

struct Verdict {
    bool tested;      // false: under 2 QUANT + 2 bins, MIN_EPOCHS epochs or the dof F's transform needs
    bool explained;   // the period is its sub-period repeated, within noise
    float z;          // between / within mean square (F)
    float thr;        // F's 3-sigma point at the effective dof
    float rel;        // the residual beyond the envelope over the classes' own variance (a diagnostic)
    float eps;        // the Greenhouse-Geisser epsilon (a diagnostic)
};

// F's upper SIGMAS point on (nu1, nu2) dof: z(F) = SIGMAS solved in u = F^(1/3) from Paulson's transform, z(F) =
// ((1 - 2 / (9 nu2)) u - (1 - 2 / (9 nu1))) / sqrt(2 / (9 nu1) + u^2 2 / (9 nu2)). Returns < 0 when nu2 is too small
// for the transform to reach SIGMAS (no finite point).
inline float fPoint(float nu1, float nu2) {
    const float c = 2.0f / (9.0f * nu1), d = 2.0f / (9.0f * nu2);
    const float a = 1.0f - d, b = 1.0f - c, z2 = SIGMAS * SIGMAS;
    const float A = a * a - z2 * d;
    if (A <= 0.0f) return -1.0f;
    const float disc = a * a * b * b - A * (b * b - z2 * c);
    const float u = (a * b + sqrtf(disc > 0.0f ? disc : 0.0f)) / A;
    return u * u * u;
}

// Does the test show the period is more than its sub-period? Only a tested verdict can: a period that can't be
// compared with its sub-period (too few epochs or dof, early in a track) is not shown to repeat at its own length, and
// the smallest period that explains the signal stands (Sethares & Staley). (2026-12-22: untested candidates were
// scored, and x3 / x4 won for a few decisions in the first seconds of every scenario.)
struct Verdict;
inline bool showsMore(const Verdict& v);

// Is a candidate of integer period `period` (its fold's bins), fractional `periodF`, explained by its sub-period
// periodF / q? Its own pass over the epochs pass 2 folds (newest at count - period, stepped by periodF, all weighted
// alike; an epoch too near the buffer's start for the margin ends the pass). sum: the caller's storage, cap floats; lb
// shrinks until the q profiles and the per-bin moments fit it (q (lb + 2 quant) + lb <= cap). quant: the envelope's
// half-width, box the smoothing's (0: none; the mutants); minEpochs the fewest epochs read (2: the mutant).
// Each class's profile is kept quant bins beyond the lb it is compared on, so the envelope sees an onset a class
// boundary splits.
inline Verdict byDivisor(const float* x, int count, int period, float periodF, int q, float* sum, int cap,
                         int quant = QUANT, int box = BOX, int minEpochs = MIN_EPOCHS) {
    Verdict r{false, false, 0.0f, 0.0f, 0.0f, 0.0f};
    const float sub = periodF / static_cast<float>(q);
    const int margin = quant + box;   // reads beyond a class's compared bins: the envelope's and the smoothing's
    // Every read inside the newest epoch: round((q - 1) sub) + lb + margin <= period.
    int lb = static_cast<int>(sub);
    while (lb > 0 && static_cast<float>(q - 1) * sub + 0.5f + static_cast<float>(lb + margin) > static_cast<float>(period)) lb--;
    while (lb > 0 && q * (lb + 2 * quant) + lb > cap) lb--;
    if (lb < 2 * QUANT + 2) return r;
    const int l2 = lb + 2 * quant;   // a class's profile: lb compared bins and quant either side
    r.tested = true;
    float kern[MAX_KERN] = {};
    if (box == 0) {
        kern[0] = 1.0f;
    } else {
        for (int i = -1; i <= 1; i++)
            for (int j = -(box - 1); j <= box - 1; j++) kern[box + i + j] += 1.0f;
    }
    const int n = q * lb;
    float* binSq = sum + q * l2;   // per compared bin: the weighted sum of squares over epochs and classes
    for (int i = 0; i < q * l2 + lb; i++) sum[i] = 0.0f;
    float w = 0.0f, w2 = 0.0f, sq = 0.0f;
    float lagSum[LAGS + 1] = {};   // per lag d >= 1: sum of weighted products v_j v_(j+d) within a class
    int epochs = 0;
    for (float start = static_cast<float>(count - period); start >= static_cast<float>(margin); start -= periodF) {
        const float wt = 1.0f;
        for (int k = 0; k < q; k++) {
            const int s0 = static_cast<int>(start + static_cast<float>(k) * sub + 0.5f) - quant;
            float* row = sum + k * l2;
            float ring[LAGS + 1] = {};   // the last LAGS compared values, newest at (j - quant) % (LAGS + 1)
            for (int j = 0; j < l2; j++) {
                float v = 0.0f;
                for (int i = -box; i <= box; i++) v += kern[i + box] * x[s0 + j + i];
                row[j] += wt * v;
                if (j < quant || j >= quant + lb) continue;   // the moments over the compared bins only
                const int jj = j - quant;
                sq += wt * v * v;
                binSq[jj] += wt * v * v;
                for (int dl = 1; dl <= LAGS && dl <= jj; dl++) lagSum[dl] += wt * v * ring[(jj - dl) % (LAGS + 1)];
                ring[jj % (LAGS + 1)] = v;
            }
        }
        w += wt;
        w2 += wt * wt;
        epochs++;
    }
    if (epochs < minEpochs) { r.tested = false; return r; }
    const float v1 = w - w2 / w;                // the reliability-weight denominator per bin
    const float neff = w * w / w2;
    if (v1 <= 0.0f || neff <= 1.0f) { r.tested = false; return r; }
    auto at = [&](int k, int j) { return sum[k * l2 + j] / w; };   // class k's mean profile at profile bin j
    float sumM2 = 0.0f, ssb = 0.0f, mean = 0.0f, msq = 0.0f;
    float lagM[LAGS + 1] = {};   // per lag: sum over classes and bins of m_j m_(j+d)
    for (int j = quant; j < quant + lb; j++) {
        for (int k = 0; k < q; k++) {
            const float m = at(k, j);
            sumM2 += m * m;
            mean += m;
            msq += m * m;
            for (int dl = 1; dl <= LAGS && j + dl < quant + lb; dl++) lagM[dl] += m * at(k, j + dl);
            // How far class k falls outside each other class's envelope over j +- QUANT (LB_Keogh against a
            // series, exact for any shift within the window), averaged over the others.
            float d2 = 0.0f;
            for (int l = 0; l < q; l++) {
                if (l == k) continue;
                float lo = at(l, j), hi = lo;
                for (int t = j - quant; t <= j + quant; t++) {
                    const float c = at(l, t);
                    lo = c < lo ? c : lo;
                    hi = c > hi ? c : hi;
                }
                const float dd = m > hi ? m - hi : (m < lo ? m - lo : 0.0f);
                d2 += dd * dd;
            }
            ssb += d2 / static_cast<float>(q - 1);
        }
    }
    // On the ANOVA scale: sum_k (m_k - mean)^2 = (q - 1) / (2 q) sum_k mean_{l != k} (m_k - m_l)^2, exactly with no
    // envelope (2026-12-22: left on the pairwise scale, 2q / (q - 1) times too large, pure noise read z ~ 3 for thirds
    // and 4 for halves: A10's randomly dropped kicks passed x3).
    ssb *= static_cast<float>(q - 1) / (2.0f * static_cast<float>(q));
    mean /= static_cast<float>(n);
    const float var = msq - static_cast<float>(n) * mean * mean;
    r.rel = var > 0.0f ? ssb / var : 0.0f;
    const float ssw = sq - w * sumM2;
    const float meanSq = sq / (w * static_cast<float>(n));
    // No measurable noise (every epoch alike to float precision: synthetic audio): any difference beyond rounding is
    // structure. The one case the statistic can't form; the correct answer, not a fallback.
    if (ssw <= 1e-6f * meanSq * w * static_cast<float>(n)) {
        r.explained = !(ssb > 1e-6f * meanSq);
        r.z = r.explained ? 0.0f : 1e9f;
        return r;
    }
    const float s2 = ssw / (static_cast<float>(n) * v1);   // within, per sample
    // Greenhouse-Geisser epsilon, separable S: sigma_j^2 per bin (pooled over classes), rho_d pooled over bins.
    float trS = 0.0f, sumS4 = 0.0f;
    for (int j = 0; j < lb; j++) {
        float mm = 0.0f;
        for (int k = 0; k < q; k++) mm += at(k, quant + j) * at(k, quant + j);
        float sj = (binSq[j] - w * mm) / (static_cast<float>(q) * v1);
        sj = sj > 0.0f ? sj : 0.0f;
        binSq[j] = sj;   // reused: now sigma_j^2
        trS += sj;
        sumS4 += sj * sj;
    }
    float trS2 = sumS4;
    for (int dl = 1; dl <= LAGS && dl < lb; dl++) {
        const float c = (lagSum[dl] - w * lagM[dl]) / (static_cast<float>(q * (lb - dl)) * v1);
        float rh = c / s2;
        rh = rh > 1.0f ? 1.0f : (rh < -1.0f ? -1.0f : rh);
        float cross = 0.0f;
        for (int j = 0; j + dl < lb; j++) cross += binSq[j] * binSq[j + dl];
        trS2 += 2.0f * rh * rh * cross;
    }
    const float eps = trS2 > 0.0f ? (trS * trS) / (static_cast<float>(lb) * trS2) : 1.0f;
    r.eps = eps;
    const int dfb = (q - 1) * lb;
    const float msb = ssb / (static_cast<float>(dfb) * w2 / (w * w));   // between, per sample (under the null)
    const float nu1 = static_cast<float>(dfb) * eps;
    const float nu2 = (neff - 1.0f) * static_cast<float>(n) * eps;
    r.z = msb / s2;
    r.thr = fPoint(nu1, nu2);
    if (r.thr < 0.0f) { r.tested = false; return r; }   // too few dof to tell: nothing shown
    r.explained = !(msb > r.thr * s2);
    return r;
}

inline bool showsMore(const Verdict& v) { return v.tested && !v.explained; }

}  // namespace NestedPeriod
