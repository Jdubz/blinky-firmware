#pragma once
// Part C's Design 2 (docs/COUPLED_RHYTHM_PLAN_2026_12.md, "Part C, Design 2"): the hit score's refit, held out by
// track. The rules hit_refit.cpp runs, apart from its file handling, so tests/tracker/test_hit_refit.cpp checks them
// on synthetic tracks whose answers are known (must-fail mutants HRF_MUTANT 1-8).
//
// Data: per track and candidate floor (a share of the picker's delta, AudioTracker::pickOnset's shadow under
// softrecall), every scored candidate the snare score decided (the harness's --refit-dump): its 44 raw features and 6 z
// values on the target configuration's columns (SnareCfgNrf's, which the ESP32-S3's are), the pumping score's two
// terms (SnareCtx: duck, in force), the shipped hit score's p, and its truth: blinky_scoring::drum_pick_truth (the drum
// score's one-to-one matching at the drum tolerance, at the lag score_drums measures on the floor-1 candidates): a hit
// (1), false (0), or on a minor hit (left out). hits: the track's labelled drum hits (a kick and a snare in unison one).
//
// The model (SnareScore's hit logit): an L2 logistic regression on the columns standardised over the training rows (a
// column constant there gets no weight), the penalty lambda/2 |w|^2 on the standardised weights (not the bias), fitted
// by Newton's method (IRLS) to a gradient below 1e-8 per row, then carried back to the raw scale the chip computes:
// w_raw = w / sd, bias = b - sum w mean / sd.
//
// The nested evaluation, leave one track out (outer), each choice made on the other tracks only (inner, leave one of
// them out in turn):
//   lambda  for each floor, the lambda of LAMBDAS whose inner held-out log loss (pooled over the inner tracks' rows) is
//           smallest
//   floor   of FLOORS, the one whose inner held-out soft F (the mean over the inner tracks) is largest, each at its
//           lambda. Soft F is the F of the p-weighted train K_soft folds: 2 sum_true p / (sum p + hits), the minor hits'
//           candidates left out of both sums
//   fit     on the other tracks at the chosen floor and lambda; the held-out track's candidates at that floor are
//           scored with it
// The final model (the generated header's) is the same choice and fit over every track.
// Pumping (owner, 2026-12-26: a feature of the logistic, kept only if it raises held-out AUROC): the nested evaluation
// at floor 1 (today's candidates, so the two models score the same rows) with and without the two pumping terms; kept
// iff the pooled held-out AUROC with them minus without is above 0 with its 95% by-track bootstrap interval above 0.
// AUROC: P(a true candidate scores above a false one), a tie a half (mid-ranks); pooled over tracks, the interval from
// pls::N_BOOT resamples of the tracks (seed pls::SEED).
//
// Mutants: 1 the outer fit sees the held-out track, 2 the header check ignores the weights, 3 the floor chosen on the
// held-out track, 4 pumping kept without the AUROC gain (the interval's lower end not required), 5 the raw-scale bias
// without the means, 6 an AUROC tie counted as a win, 7 the penalty on the bias, 8 soft F with the minor hits' p.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "blinky_scoring/pattern_lock.h"   // SplitMix64
#include "study_stats.h"

#ifndef HRF_MUTANT
#define HRF_MUTANT 0
#endif

namespace hrf {

constexpr int NRAW = 44, NZ = 6, NPUMP = 2;
constexpr int NBASE = NRAW + NZ;            // the score's own columns
constexpr int NMAX = NBASE + NPUMP;
// Set before any fit (the plan's Part C section): the candidate floors as shares of the picker's delta (1 is
// today's; 0.35 the lowest whose candidates fit K_soft's store of 160 on the three tracks tried), and lambda's grid.
const std::vector<double> FLOORS = {1.0, 0.8, 0.65, 0.5, 0.35};
const std::vector<double> LAMBDAS = {1.0, 10.0, 100.0, 1000.0};

struct Cand {
    float x[NBASE];       // 44 raw, then 6 z
    float pump[NPUMP];    // duck (dB, clipped as RhythmSignals clips it), in force
    double t = 0;         // its frame's end on the track clock (s)
    double phit = 0;      // the shipped hit score's p (the harness's dump at that floor)
    int truth = 0;        // 1 hit, 0 false, -1 a minor hit (left out)
};
struct FloorSet {
    std::vector<Cand> c;
};
struct Track {
    std::string stem;
    long long hits = 0;               // labelled drum hits in the run
    std::vector<FloorSet> f;          // per FLOORS entry
};

struct Model {
    double floor = 1.0, lambda = 0.0;
    bool pump = false;
    double bias = 0.0;
    std::vector<double> w;            // raw scale: NBASE (+ NPUMP when pump)
};

inline int ncols(bool pump) { return pump ? NMAX : NBASE; }
inline double col(const Cand& c, int j) { return j < NBASE ? static_cast<double>(c.x[j]) : static_cast<double>(c.pump[j - NBASE]); }
inline double sigmoid(double l) { return l >= 0 ? 1.0 / (1.0 + std::exp(-l)) : std::exp(l) / (1.0 + std::exp(l)); }
inline double logit(const Model& m, const Cand& c) {
    double l = m.bias;
    for (int j = 0; j < static_cast<int>(m.w.size()); j++) l += m.w[static_cast<size_t>(j)] * col(c, j);
    return l;
}
inline double predict(const Model& m, const Cand& c) { return sigmoid(logit(m, c)); }

// Solves A x = b (A symmetric positive definite, n x n row-major) by Cholesky; false if it isn't.
inline bool cholSolve(std::vector<double> A, std::vector<double>& b, int n) {
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < i; k++) A[i * n + i] -= A[i * n + k] * A[i * n + k];
        if (!(A[i * n + i] > 0)) return false;
        A[i * n + i] = std::sqrt(A[i * n + i]);
        for (int r = i + 1; r < n; r++) {
            double s = A[r * n + i];
            for (int k = 0; k < i; k++) s -= A[r * n + k] * A[i * n + k];
            A[r * n + i] = s / A[i * n + i];
        }
    }
    for (int i = 0; i < n; i++) {
        double s = b[i];
        for (int k = 0; k < i; k++) s -= A[i * n + k] * b[k];
        b[i] = s / A[i * n + i];
    }
    for (int i = n - 1; i >= 0; i--) {
        double s = b[i];
        for (int k = i + 1; k < n; k++) s -= A[k * n + i] * b[k];
        b[i] = s / A[i * n + i];
    }
    return true;
}

// The rows a fit reads: every candidate of the given tracks at floor index fi, minor hits left out.
inline std::vector<const Cand*> rows(const std::vector<Track>& tr, const std::vector<int>& use, int fi) {
    std::vector<const Cand*> out;
    for (int t : use)
        for (const Cand& c : tr[static_cast<size_t>(t)].f[static_cast<size_t>(fi)].c)
            if (c.truth >= 0) out.push_back(&c);
    return out;
}

// The L2 logistic fit (the header comment's), on the raw scale.
inline Model fit(const std::vector<const Cand*>& R, bool pump, double lambda) {
    const int d = ncols(pump), n1 = d + 1;
    if (R.empty()) throw std::runtime_error("hit_refit: a fit of no rows");
    std::vector<double> mean(static_cast<size_t>(d), 0.0), sd(static_cast<size_t>(d), 0.0);
    long long pos = 0;
    for (const Cand* c : R) {
        for (int j = 0; j < d; j++) mean[static_cast<size_t>(j)] += col(*c, j);
        pos += c->truth == 1;
    }
    if (pos == 0 || pos == static_cast<long long>(R.size())) throw std::runtime_error("hit_refit: a fit of one class");
    const double N = static_cast<double>(R.size());
    for (double& m : mean) m /= N;
    for (const Cand* c : R)
        for (int j = 0; j < d; j++) {
            const double v = col(*c, j) - mean[static_cast<size_t>(j)];
            sd[static_cast<size_t>(j)] += v * v;
        }
    std::vector<bool> on(static_cast<size_t>(d));
    for (int j = 0; j < d; j++) {
        sd[static_cast<size_t>(j)] = std::sqrt(sd[static_cast<size_t>(j)] / N);
        on[static_cast<size_t>(j)] = sd[static_cast<size_t>(j)] > 1e-12 * (1.0 + std::fabs(mean[static_cast<size_t>(j)]));
    }
    // standardised design, bias last; theta = (w_std, b)
    std::vector<double> X(static_cast<size_t>(R.size()) * static_cast<size_t>(n1)), y(R.size());
    for (size_t i = 0; i < R.size(); i++) {
        for (int j = 0; j < d; j++)
            X[i * static_cast<size_t>(n1) + static_cast<size_t>(j)] =
                on[static_cast<size_t>(j)] ? (col(*R[i], j) - mean[static_cast<size_t>(j)]) / sd[static_cast<size_t>(j)] : 0.0;
        X[i * static_cast<size_t>(n1) + static_cast<size_t>(d)] = 1.0;
        y[i] = R[i]->truth == 1 ? 1.0 : 0.0;
    }
    std::vector<double> th(static_cast<size_t>(n1), 0.0);
    th[static_cast<size_t>(d)] = std::log(static_cast<double>(pos) / (N - static_cast<double>(pos)));
    const double penB = HRF_MUTANT == 7 ? lambda : 0.0;   // mutant 7: the bias penalised
    auto objective = [&](const std::vector<double>& t) {
        double f = 0.0;
        for (size_t i = 0; i < R.size(); i++) {
            double l = 0.0;
            for (int j = 0; j < n1; j++) l += X[i * static_cast<size_t>(n1) + static_cast<size_t>(j)] * t[static_cast<size_t>(j)];
            f += (l > 0 ? l + std::log1p(std::exp(-l)) : std::log1p(std::exp(l))) - y[i] * l;
        }
        for (int j = 0; j < d; j++) f += 0.5 * lambda * t[static_cast<size_t>(j)] * t[static_cast<size_t>(j)];
        f += 0.5 * penB * t[static_cast<size_t>(d)] * t[static_cast<size_t>(d)];
        return f;
    };
    double fCur = objective(th);
    for (int it = 0; it < 100; it++) {
        std::vector<double> g(static_cast<size_t>(n1), 0.0), H(static_cast<size_t>(n1 * n1), 0.0);
        for (size_t i = 0; i < R.size(); i++) {
            const double* xi = &X[i * static_cast<size_t>(n1)];
            double l = 0.0;
            for (int j = 0; j < n1; j++) l += xi[j] * th[static_cast<size_t>(j)];
            const double p = sigmoid(l), r = p - y[i], w = p * (1.0 - p);
            for (int j = 0; j < n1; j++) {
                g[static_cast<size_t>(j)] += r * xi[j];
                const double wx = w * xi[j];
                if (wx != 0.0)
                    for (int k = 0; k <= j; k++) H[static_cast<size_t>(j * n1 + k)] += wx * xi[k];
            }
        }
        for (int j = 0; j < n1; j++)
            for (int k = 0; k < j; k++) H[static_cast<size_t>(k * n1 + j)] = H[static_cast<size_t>(j * n1 + k)];
        for (int j = 0; j < d; j++) {
            g[static_cast<size_t>(j)] += lambda * th[static_cast<size_t>(j)];
            H[static_cast<size_t>(j * n1 + j)] += lambda;
        }
        g[static_cast<size_t>(d)] += penB * th[static_cast<size_t>(d)];
        H[static_cast<size_t>(d * n1 + d)] += penB + 1e-12;
        double gmax = 0.0;
        for (double v : g) gmax = std::max(gmax, std::fabs(v));
        if (gmax < 1e-8 * N) break;
        std::vector<double> step = g;
        if (!cholSolve(H, step, n1)) throw std::runtime_error("hit_refit: the Hessian isn't positive definite");
        double a = 1.0;
        for (int ls = 0; ls < 40; ls++, a *= 0.5) {   // backtracking: Newton's step, halved until the loss falls
            std::vector<double> t2 = th;
            for (int j = 0; j < n1; j++) t2[static_cast<size_t>(j)] -= a * step[static_cast<size_t>(j)];
            const double f2 = objective(t2);
            if (f2 <= fCur) { th = t2; fCur = f2; break; }
        }
    }
    Model m;
    m.lambda = lambda;
    m.pump = pump;
    m.w.assign(static_cast<size_t>(d), 0.0);
    m.bias = th[static_cast<size_t>(d)];
    for (int j = 0; j < d; j++) {
        if (!on[static_cast<size_t>(j)]) continue;
        const double wr = th[static_cast<size_t>(j)] / sd[static_cast<size_t>(j)];
        m.w[static_cast<size_t>(j)] = wr;
        if (HRF_MUTANT != 5) m.bias -= wr * mean[static_cast<size_t>(j)];   // mutant 5: the means left in
    }
    return m;
}

// AUROC of score for label 1 against 0 (mid-ranks: a tie a half); NaN without both.
inline double auroc(const std::vector<double>& s, const std::vector<int>& y) {
    if (s.size() != y.size()) throw std::runtime_error("auroc: scores against labels");
    std::vector<size_t> idx(s.size());
    for (size_t i = 0; i < idx.size(); i++) idx[i] = i;
    std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return s[a] < s[b]; });
    double rs = 0.0;
    long long np = 0, nn = 0;
    for (size_t i = 0; i < idx.size();) {
        size_t j = i;
        while (j < idx.size() && s[idx[j]] == s[idx[i]]) j++;
        const double rank = HRF_MUTANT == 6 ? static_cast<double>(j) : static_cast<double>(i + 1 + j) / 2.0;   // mutant 6
        for (size_t k = i; k < j; k++)
            if (y[idx[k]]) rs += rank;
        i = j;
    }
    for (int v : y) (v ? np : nn)++;
    if (!np || !nn) return NAN;
    return (rs - static_cast<double>(np) * (static_cast<double>(np) + 1) / 2.0) / (static_cast<double>(np) * static_cast<double>(nn));
}

// Soft F of one track's candidates with p (the header comment's).
inline double softF(const std::vector<double>& p, const std::vector<int>& truth, long long hits) {
    if (p.size() != truth.size()) throw std::runtime_error("softF: p against truth");
    double tp = 0.0, all = 0.0;
    for (size_t i = 0; i < p.size(); i++) {
        if (truth[i] < 0 && HRF_MUTANT != 8) continue;   // mutant 8: the minor hits' p counted
        all += p[i];
        if (truth[i] == 1) tp += p[i];
    }
    const double den = all + static_cast<double>(hits);
    return den > 0 ? 2.0 * tp / den : 0.0;
}

// The scores of one track's candidates at floor fi under m (minor hits included, marked -1 in truth).
struct Scored {
    std::vector<double> p, ship;
    std::vector<int> truth;
};
inline Scored score(const Track& t, int fi, const Model& m) {
    Scored s;
    for (const Cand& c : t.f[static_cast<size_t>(fi)].c) {
        s.p.push_back(predict(m, c));
        s.ship.push_back(c.phit);
        s.truth.push_back(c.truth);
    }
    return s;
}
inline double logLoss(const Scored& s) {
    double l = 0.0;
    for (size_t i = 0; i < s.p.size(); i++) {
        if (s.truth[i] < 0) continue;
        const double p = std::min(std::max(s.p[i], 1e-15), 1.0 - 1e-15);
        l -= s.truth[i] == 1 ? std::log(p) : std::log(1.0 - p);
    }
    return l;
}

// The inner choice over `use` (leave one of them out in turn): lambda per floor by pooled held-out log loss, then the
// floor by mean held-out soft F. floors: the FLOORS indices allowed (floor 1 alone for the pumping comparison).
struct Choice {
    int fi = 0;
    double lambda = 0.0;
    std::vector<double> softF;   // per allowed floor, at its lambda (the inner mean)
};
inline Choice choose(const std::vector<Track>& tr, const std::vector<int>& use, const std::vector<int>& floors, bool pump) {
    if (use.size() < 2) throw std::runtime_error("hit_refit: an inner choice needs two tracks");
    Choice best;
    double bestF = -1.0;
    for (int fi : floors) {
        double bestLoss = INFINITY, lam = LAMBDAS[0];
        std::vector<double> fAtBest;
        for (double l : LAMBDAS) {
            double loss = 0.0;
            std::vector<double> fs;
            for (size_t k = 0; k < use.size(); k++) {
                std::vector<int> train;
                for (size_t q = 0; q < use.size(); q++)
                    if (q != k) train.push_back(use[q]);
                const Model m = fit(rows(tr, train, fi), pump, l);
                const Track& held = tr[static_cast<size_t>(use[k])];
                const Scored s = score(held, fi, m);
                loss += logLoss(s);
                fs.push_back(softF(s.p, s.truth, held.hits));
            }
            if (loss < bestLoss) { bestLoss = loss; lam = l; fAtBest = fs; }
        }
        const double mf = pls::mean(fAtBest);
        best.softF.push_back(mf);
        if (mf > bestF) { bestF = mf; best.fi = fi; best.lambda = lam; }
    }
    return best;
}

// The nested evaluation: per held-out track, the choice and fit on the others, and its candidates scored.
struct Fold {
    Model model;         // fitted without the track
    int fi = 0;          // its chosen floor
    Scored held;         // its candidates at that floor: refit p and shipped p
    double softF = 0, softFShip = 0;
};
inline Fold nestedFold(const std::vector<Track>& tr, const std::vector<int>& floors, bool pump, int t) {
    const int n = static_cast<int>(tr.size());
    std::vector<int> others;
    for (int q = 0; q < n; q++)
        if (q != t) others.push_back(q);
    std::vector<int> inner = others;
    if (HRF_MUTANT == 3) inner.push_back(t);   // mutant 3: the held-out track in the floor's (and lambda's) choice
    const Choice ch = choose(tr, inner, floors, pump);
    std::vector<int> train = others;
    if (HRF_MUTANT == 1) train.push_back(t);   // mutant 1: the fit sees the held-out track
    Fold f;
    f.model = fit(rows(tr, train, ch.fi), pump, ch.lambda);
    f.model.floor = FLOORS[static_cast<size_t>(ch.fi)];
    f.fi = ch.fi;
    f.held = score(tr[static_cast<size_t>(t)], ch.fi, f.model);
    f.softF = softF(f.held.p, f.held.truth, tr[static_cast<size_t>(t)].hits);
    f.softFShip = softF(f.held.ship, f.held.truth, tr[static_cast<size_t>(t)].hits);
    return f;
}
inline std::vector<Fold> nested(const std::vector<Track>& tr, const std::vector<int>& floors, bool pump) {
    std::vector<Fold> o;
    for (int t = 0; t < static_cast<int>(tr.size()); t++) o.push_back(nestedFold(tr, floors, pump, t));
    return o;
}
// The folds' held-out scores as pooled() reads them: a = refit p, b = shipped p (or another fold set's p).
struct Arms {
    std::vector<std::vector<double>> a, b;
    std::vector<std::vector<int>> y;
};
inline Arms refitVsShipped(const std::vector<Fold>& f) {
    Arms r;
    for (const Fold& x : f) { r.a.push_back(x.held.p); r.b.push_back(x.held.ship); r.y.push_back(x.held.truth); }
    return r;
}
inline Arms foldsVsFolds(const std::vector<Fold>& a, const std::vector<Fold>& b) {
    if (a.size() != b.size()) throw std::runtime_error("foldsVsFolds: unequal tracks");
    Arms r;
    for (size_t t = 0; t < a.size(); t++) {
        if (a[t].held.truth != b[t].held.truth) throw std::runtime_error("foldsVsFolds: the two arms' candidates differ");
        r.a.push_back(a[t].held.p); r.b.push_back(b[t].held.p); r.y.push_back(a[t].held.truth);
    }
    return r;
}
inline Model fitFinal(const std::vector<Track>& tr, const std::vector<int>& floors, bool pump) {
    std::vector<int> all;
    for (int t = 0; t < static_cast<int>(tr.size()); t++) all.push_back(t);
    const Choice ch = choose(tr, all, floors, pump);
    Model m = fit(rows(tr, all, ch.fi), pump, ch.lambda);
    m.floor = FLOORS[static_cast<size_t>(ch.fi)];
    return m;
}

// Pooled AUROC of two scores on the same candidates (a over b), with the 95% by-track bootstrap intervals of a's and of
// a - b.
struct Pooled {
    double a = NAN, b = NAN, aLo = NAN, aHi = NAN, dLo = NAN, dHi = NAN;
    int within = 0, withinOf = 0;   // tracks whose own AUROC of a is above b's
};
inline Pooled pooled(const std::vector<std::vector<double>>& A, const std::vector<std::vector<double>>& B,
                     const std::vector<std::vector<int>>& Y, int nBoot = pls::N_BOOT) {
    const size_t n = A.size();
    if (B.size() != n || Y.size() != n || n == 0) throw std::runtime_error("pooled: unequal or empty tracks");
    auto pool = [&](const std::vector<size_t>& pick, std::vector<double>& a, std::vector<double>& b, std::vector<int>& y) {
        a.clear(); b.clear(); y.clear();
        for (size_t t : pick)
            for (size_t i = 0; i < A[t].size(); i++) {
                if (Y[t][i] < 0) continue;
                a.push_back(A[t][i]);
                b.push_back(B[t][i]);
                y.push_back(Y[t][i]);
            }
    };
    Pooled r;
    std::vector<size_t> all(n);
    for (size_t t = 0; t < n; t++) all[t] = t;
    std::vector<double> a, b;
    std::vector<int> y;
    pool(all, a, b, y);
    r.a = auroc(a, y);
    r.b = auroc(b, y);
    for (size_t t = 0; t < n; t++) {
        pool({t}, a, b, y);
        const double x = auroc(a, y), z = auroc(b, y);
        if (std::isfinite(x) && std::isfinite(z)) { r.withinOf++; r.within += x > z; }
    }
    blinky_scoring::SplitMix64 rng(pls::SEED);
    std::vector<double> qa, qd;
    std::vector<size_t> pick(n);
    for (int k = 0; k < nBoot; k++) {
        for (size_t t = 0; t < n; t++) pick[t] = static_cast<size_t>(rng.integers(0, static_cast<long long>(n)));
        pool(pick, a, b, y);
        const double x = auroc(a, y), z = auroc(b, y);
        if (std::isfinite(x)) qa.push_back(x);
        if (std::isfinite(x) && std::isfinite(z)) qd.push_back(x - z);
    }
    if (qa.empty() || qd.empty()) throw std::runtime_error("pooled: no resample with both classes");
    r.aLo = pls::quantile(qa, 0.025);
    r.aHi = pls::quantile(qa, 0.975);
    r.dLo = pls::quantile(qd, 0.025);
    r.dHi = pls::quantile(qd, 0.975);
    return r;
}

// Pumping's rule: kept iff the held-out AUROC with it is above without, the interval of the gain above 0.
inline bool keepPump(const Pooled& withOverWithout) {
    if (HRF_MUTANT == 4) return withOverWithout.a >= withOverWithout.b;   // mutant 4: the interval not required
    return withOverWithout.a > withOverWithout.b && withOverWithout.dLo > 0.0;
}

// ---- the model's text forms: the harness's --hit-refit file and the generated header ----
inline std::string g9(double v) {
    char b[40];
    std::snprintf(b, sizeof b, "%.9g", static_cast<double>(static_cast<float>(v)));
    return b;
}
inline std::string refitFile(const Model& m) {
    std::string s = "floor " + g9(m.floor) + "\nbias " + g9(m.bias) + "\npump " + (m.pump ? "1" : "0");
    for (int k = 0; k < NPUMP; k++) s += " " + g9(m.pump ? m.w[static_cast<size_t>(NBASE + k)] : 0.0);
    s += "\nraw " + std::to_string(NRAW);
    for (int j = 0; j < NRAW; j++) s += " " + g9(m.w[static_cast<size_t>(j)]);
    s += "\nz " + std::to_string(NZ);
    for (int j = 0; j < NZ; j++) s += " " + g9(m.w[static_cast<size_t>(NRAW + j)]);
    return s + "\n";
}
inline std::string f32(double v) {
    std::string s = g9(v);
    if (s.find_first_of(".eEn") == std::string::npos) s += ".0";
    return s + "f";
}
inline std::string list(const std::vector<double>& v, size_t from, size_t n) {
    std::string s = "{";
    for (size_t i = 0; i < n; i++) {
        if (i % 6 == 0) s += "\n    ";
        s += f32(v[from + i]);
        if (i + 1 < n) s += i % 6 == 5 ? "," : ", ";
    }
    return s + "}";
}
// The header (SnareWeightsRefit.h) from the two chips' models and the JSON's source line.
inline std::string header(const Model& nrf, const Model& s3, const std::string& source) {
    std::string h =
        "#pragma once\n"
        "// GENERATED by tests/tracker/hit_refit.cpp --emit-header from tests/tracker/hit_refit_weights.json; do not edit\n"
        "// (tests/tracker/test_hit_refit.sh regenerates it and fails if it differs).\n"
        "// Source: " + source + "\n"
        "// Part C's Design 2 (COUPLED_RHYTHM_PLAN_2026_12.md, \"Part C, Design 2\"): the hit score refit, read only under the\n"
        "// setting softrecall (SnareScore's SnareCtx::refit): its weights on the target configuration's columns (RAW / Z, as\n"
        "// SnareWeights.h's HIT_W_RAW / HIT_W_Z), the pumping terms (SnareCtx's duck and in-force; 0 and unread unless PUMP)\n"
        "// and the un-biased candidates' floor, a share of the picker's delta (AudioTracker::pickOnset's shadow).\n"
        "\n#include <stdint.h>\n\n#include \"../hal/Platform.h\"\n";
    auto one = [&](const Model& m, const char* name) {
        std::vector<double> pw(NPUMP, 0.0);
        if (m.pump)
            for (int k = 0; k < NPUMP; k++) pw[static_cast<size_t>(k)] = m.w[static_cast<size_t>(NBASE + k)];
        std::string s = "\nnamespace SnareRefit" + std::string(name) + "Data {\n";
        s += "constexpr float HIT_W_RAW[" + std::to_string(NRAW) + "] = " + list(m.w, 0, NRAW) + ";\n";
        s += "constexpr float HIT_W_Z[" + std::to_string(NZ) + "] = " + list(m.w, NRAW, NZ) + ";\n";
        s += "constexpr float PUMP_W[" + std::to_string(NPUMP) + "] = {" + f32(pw[0]) + ", " + f32(pw[1]) + "};\n";
        s += "}  // namespace SnareRefit" + std::string(name) + "Data\n";
        s += "struct SnareRefit" + std::string(name) + " {\n";
        s += "    static constexpr int NRAW = " + std::to_string(NRAW) + ";\n";
        s += "    static constexpr int NZ = " + std::to_string(NZ) + ";\n";
        s += "    static constexpr float HIT_BIAS = " + f32(m.bias) + ";\n";
        s += std::string("    static constexpr bool PUMP = ") + (m.pump ? "true" : "false") + ";\n";
        s += "    static constexpr float FLOOR = " + f32(m.floor) + ";\n";
        const std::string d = "SnareRefit" + std::string(name) + "Data::";
        s += "    static constexpr float hitWRaw(int i) { return " + d + "HIT_W_RAW[i]; }\n";
        s += "    static constexpr float hitWZ(int j) { return " + d + "HIT_W_Z[j]; }\n";
        s += "    static constexpr float pumpW(int k) { return " + d + "PUMP_W[k]; }\n";
        s += "};\n";
        return s;
    };
    h += one(nrf, "Nrf");
    h += one(s3, "S3");
    h += "\n#if defined(BLINKY_PLATFORM_ESP32S3)\nusing SnareRefitTarget = SnareRefitS3;\n"
         "#elif defined(BLINKY_PLATFORM_NRF52840)\nusing SnareRefitTarget = SnareRefitNrf;\n#else\n"
         "#error \"SnareWeightsRefit.h: no target platform (BLINKY_PLATFORM_ESP32S3 or BLINKY_PLATFORM_NRF52840)\"\n#endif\n";
    return h;
}
// The header check: the file is the header these models give, byte for byte.
inline bool headerMatches(const std::string& file, const Model& nrf, const Model& s3, const std::string& source) {
    if (HRF_MUTANT == 2) {   // mutant 2: the digits (every weight) left out of the comparison
        auto strip = [](std::string x) {
            x.erase(std::remove_if(x.begin(), x.end(), [](char ch) { return ch >= '0' && ch <= '9'; }), x.end());
            return x;
        };
        return strip(file) == strip(header(nrf, s3, source));
    }
    return file == header(nrf, s3, source);
}

}  // namespace hrf
