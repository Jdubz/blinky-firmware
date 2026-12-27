// Known-answer tests of Part C's Design 2 refit (tests/tracker/hit_refit.h) and its PCM replay clocks
// (tests/tracker/pcm_replay.h), on synthetic tracks whose answers are known by construction. Each must-fail mutant
// (HRF_MUTANT 1-10, hit_refit.h's and pcm_replay.h's headers) must fail at least one check: tests/tracker/test_hit_refit.sh.

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "hit_refit.h"
#include "pcm_replay.h"

namespace {

int g_fail = 0;
#define CHECK(cond, ...)                                    \
    do {                                                    \
        if (!(cond)) {                                      \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                       \
            std::printf("\n");                              \
            g_fail++;                                       \
        }                                                   \
    } while (0)

using blinky_scoring::SplitMix64;

double gauss(SplitMix64& r) {
    const double u = r.uniform01(), v = r.uniform01();
    return std::sqrt(-2.0 * std::log(u + 1e-300)) * std::cos(6.283185307179586 * v);
}

// A track of n candidates at each of nf floors: every column noise N(0, 1), except that col (signal) = y * gap +
// N(0, sd) where gap[floor] says how well it separates there (0: not at all). y ~ Bernoulli(prev). hits: the true ones.
hrf::Track synth(SplitMix64& r, int n, const std::vector<double>& gap, int col, double prev = 0.4, double sd = 1.0) {
    hrf::Track t;
    t.f.resize(gap.size());
    for (size_t fi = 0; fi < gap.size(); fi++) {
        for (int i = 0; i < n; i++) {
            hrf::Cand c;
            c.truth = r.uniform01() < prev ? 1 : 0;
            for (int j = 0; j < hrf::NBASE; j++) c.x[j] = static_cast<float>(gauss(r));
            c.x[col] = static_cast<float>(c.truth * gap[fi] + sd * gauss(r));
            c.pump[0] = static_cast<float>(gauss(r));
            c.pump[1] = r.uniform01() < 0.5 ? 1.0f : 0.0f;
            c.phit = 0.5;
            t.f[fi].c.push_back(c);
        }
    }
    long long h = 0;
    for (const auto& c : t.f[0].c) h += c.truth == 1;
    t.hits = h;
    return t;
}

void testFit() {
    // only column 0 matters, on a raw scale far from standard: x0 = 5 + 3 g, logit = 2 x0 - 11
    SplitMix64 r(1);
    hrf::Track t;
    t.f.resize(1);
    for (int i = 0; i < 20000; i++) {
        hrf::Cand c;
        for (int j = 0; j < hrf::NBASE; j++) c.x[j] = static_cast<float>(gauss(r));
        c.x[0] = static_cast<float>(5.0 + 3.0 * gauss(r));
        const double p = hrf::sigmoid(0.6 * c.x[0] - 3.0);
        c.truth = r.uniform01() < p ? 1 : 0;
        t.f[0].c.push_back(c);
    }
    const std::vector<hrf::Track> tr = {t};
    const hrf::Model m = hrf::fit(hrf::rows(tr, {0}, 0), false, 1.0);
    CHECK(std::fabs(m.w[0] - 0.6) < 0.05, "fit: w0 %.4f, not 0.6", m.w[0]);
    CHECK(std::fabs(m.bias + 3.0) < 0.3, "fit: bias %.4f, not -3 (the raw scale's means)", m.bias);
    double maxOther = 0;
    for (int j = 1; j < hrf::NBASE; j++) maxOther = std::max(maxOther, std::fabs(m.w[static_cast<size_t>(j)]));
    CHECK(maxOther < 0.06, "fit: a noise column's weight %.4f", maxOther);
    // the raw-scale model predicts as the standardised one: mean p matches the prevalence (logistic's calibration)
    double sp = 0, sy = 0;
    for (const auto& c : t.f[0].c) { sp += hrf::predict(m, c); sy += c.truth; }
    CHECK(std::fabs(sp - sy) < 0.01 * t.f[0].c.size(), "fit: mean p %.4f against prevalence %.4f", sp / 20000, sy / 20000);
    // an enormous penalty leaves the bias alone at the prevalence's logit (the bias isn't penalised)
    hrf::Track z;
    z.f.resize(1);
    for (int i = 0; i < 5000; i++) {
        hrf::Cand c;
        for (int j = 0; j < hrf::NBASE; j++) c.x[j] = static_cast<float>(gauss(r));
        c.truth = i % 5 == 0 ? 1 : 0;
        z.f[0].c.push_back(c);
    }
    const std::vector<hrf::Track> zt = {z};
    const hrf::Model mz = hrf::fit(hrf::rows(zt, {0}, 0), false, 1e7);
    CHECK(std::fabs(mz.bias - std::log(0.25)) < 0.01, "fit: bias %.4f under a huge penalty, not logit(0.2) %.4f", mz.bias,
          std::log(0.25));
    // minor hits are left out of the rows
    hrf::Track mi = z;
    mi.f[0].c[0].truth = -1;
    const std::vector<hrf::Track> mt = {mi};
    CHECK(hrf::rows(mt, {0}, 0).size() == 4999, "rows: a minor hit read");
}

void testAurocSoftF() {
    CHECK(std::fabs(hrf::auroc({0.1, 0.4, 0.35, 0.8}, {0, 0, 1, 1}) - 0.75) < 1e-12, "auroc: not 0.75");
    CHECK(std::fabs(hrf::auroc({0.5, 0.5}, {1, 0}) - 0.5) < 1e-12, "auroc: a tie isn't a half");
    CHECK(std::isnan(hrf::auroc({0.5, 0.6}, {1, 1})), "auroc: one class isn't NaN");
    const double f = hrf::softF({0.9, 0.5, 0.2}, {1, 0, -1}, 2);
    CHECK(std::fabs(f - 2 * 0.9 / 3.4) < 1e-12, "softF %.6f, not %.6f (minor hits left out)", f, 2 * 0.9 / 3.4);
    // pooled: the pooled AUROC is the AUROC of every track's candidates together
    const hrf::Pooled p = hrf::pooled({{0.1, 0.9}, {0.2, 0.3}}, {{0.5, 0.5}, {0.5, 0.5}}, {{0, 1}, {1, 0}}, 200);
    CHECK(std::fabs(p.a - hrf::auroc({0.1, 0.9, 0.2, 0.3}, {0, 1, 1, 0})) < 1e-12, "pooled: a %.4f", p.a);
    CHECK(p.within == 1 && p.withinOf == 2, "pooled: within %d of %d, not 1 of 2", p.within, p.withinOf);
}

void testHeldOut() {
    // three tracks of noise, one whose column 5 separates its own labels perfectly: held out, nothing can know it
    SplitMix64 r(7);
    std::vector<hrf::Track> tr;
    for (int k = 0; k < 3; k++) tr.push_back(synth(r, 400, {0.0}, 5));
    tr.push_back(synth(r, 400, {6.0}, 5, 0.4, 0.3));
    const hrf::Fold f = hrf::nestedFold(tr, {0}, false, 3);
    std::vector<int> y;
    for (int v : f.held.truth) y.push_back(v == 1);
    const double a = hrf::auroc(f.held.p, y);
    CHECK(a < 0.7, "held out: AUROC %.3f on a track whose separator only it has (the fit saw it)", a);
    // and on a separator every track shares, the held-out fit finds it
    std::vector<hrf::Track> sh;
    for (int k = 0; k < 4; k++) sh.push_back(synth(r, 400, {2.0}, 5));
    const hrf::Fold g = hrf::nestedFold(sh, {0}, false, 3);
    std::vector<int> y2;
    for (int v : g.held.truth) y2.push_back(v == 1);
    CHECK(hrf::auroc(g.held.p, y2) > 0.8, "held out: a shared separator not found (%.3f)", hrf::auroc(g.held.p, y2));
}

void testFloorChoice() {
    // the other tracks separate best at floor 0 (gap 3 against 1.5); the held-out track only at floor 1, and with
    // enough candidates that its own reading would carry the inner mean: the choice is the others' floor 0
    SplitMix64 r(11);
    std::vector<hrf::Track> tr;
    for (int k = 0; k < 3; k++) tr.push_back(synth(r, 300, {3.0, 1.5}, 2));
    tr.push_back(synth(r, 1500, {0.0, 8.0}, 2, 0.4, 0.3));
    const hrf::Fold f = hrf::nestedFold(tr, {0, 1}, false, 3);
    CHECK(f.fi == 0, "floor: chose %d on the held-out track's preference, not the others' 0", f.fi);
    const hrf::Choice c = hrf::choose(tr, {0, 1, 2}, {0, 1}, false);
    CHECK(c.fi == 0 && c.softF.size() == 2 && c.softF[0] > c.softF[1], "choose: floor %d, soft F %.3f / %.3f", c.fi,
          c.softF.empty() ? 0.0 : c.softF[0], c.softF.size() < 2 ? 0.0 : c.softF[1]);
    std::vector<int> all = {0, 1, 2, 3};
    const hrf::Choice w = hrf::choose(tr, all, {0, 1}, false);
    CHECK(w.fi == 1, "choose: the held-out track alone should flip the choice when it is inside (%d): the test's premise", w.fi);
}

void testPumpRule() {
    hrf::Pooled p;
    p.a = 0.80, p.b = 0.79, p.dLo = -0.01, p.dHi = 0.03;
    CHECK(!hrf::keepPump(p), "pump: kept with the gain's interval below 0");
    p.dLo = 0.002;
    CHECK(hrf::keepPump(p), "pump: not kept with the gain's interval above 0");
    p.a = 0.79, p.b = 0.79, p.dLo = 0.0;
    CHECK(!hrf::keepPump(p), "pump: kept with no gain");
}

void testHeader() {
    hrf::Model a, b;
    a.floor = 0.65, a.bias = -2.5, a.pump = true;
    b.floor = 1.0, b.bias = -3.25;
    for (int j = 0; j < hrf::NMAX; j++) a.w.push_back(0.01 * j - 0.2);
    for (int j = 0; j < hrf::NBASE; j++) b.w.push_back(-0.02 * j);
    const std::string h = hrf::header(a, b, "test");
    CHECK(hrf::headerMatches(h, a, b, "test"), "header: its own text doesn't match");
    hrf::Model a2 = a;
    a2.w[7] += 0.5;
    CHECK(!hrf::headerMatches(h, a2, b, "test"), "header: a changed weight still matches");
    hrf::Model b2 = b;
    b2.bias = -1.25;
    CHECK(!hrf::headerMatches(h, a, b2, "test"), "header: a changed bias still matches");
    CHECK(h.find("static constexpr bool PUMP = true;") != std::string::npos && h.find("FLOOR = 0.649999976f") != std::string::npos,
          "header: the pumping flag or the floor isn't written");
    // the refit file: the harness's form, every field
    const std::string f = hrf::refitFile(a);
    CHECK(f.rfind("floor 0.649999976\nbias -2.5\npump 1 ", 0) == 0 && f.find("\nraw 44 ") != std::string::npos &&
              f.find("\nz 6 ") != std::string::npos,
          "refit file: %s", f.substr(0, 60).c_str());
}

void testPcmDelay() {
    // a click track with decaying noise bursts at irregular times; the recording: 0.73 s of room noise, then the track
    // from 20 s, quieter, with noise
    SplitMix64 r(5);
    const int n = 140 * pcmr::RATE;
    std::vector<double> clean(static_cast<size_t>(n), 0.0);
    double t = 0.05;
    while (t < 139.0) {
        const int s = static_cast<int>(t * pcmr::RATE);
        for (int i = 0; i < 1200 && s + i < n; i++) clean[static_cast<size_t>(s + i)] += 0.5 * std::exp(-i / 300.0) * gauss(r);
        t += 0.2 + 0.4 * r.uniform01();
    }
    const double d = 0.73, seek = 20.0;
    std::vector<double> rec;
    for (int i = 0; i < static_cast<int>(d * pcmr::RATE); i++) rec.push_back(0.001 * gauss(r));
    for (int i = static_cast<int>(seek * pcmr::RATE); i < n; i++) rec.push_back(0.3 * clean[static_cast<size_t>(i)] + 0.001 * gauss(r));
    const pcmr::Delay e = pcmr::estimateDelay(rec, clean, static_cast<size_t>(seek * pcmr::RATE));
    CHECK(std::fabs(e.d - d) <= 0.011, "pcm: delay %.3f s, not %.2f", e.d, d);
    CHECK(e.peak > e.second + 0.2, "pcm: the peak %.2f isn't clear of the next %.2f", e.peak, e.second);
    CHECK(std::fabs(pcmr::shiftOf(seek, e) - (seek - e.d)) < 1e-12, "pcm: the shift isn't seek - delay");
    CHECK(e.clear(), "pcm: a clear delay refused (margin %.2f)", e.peak - e.second);
    // a recording of something else (noise) has no clear delay
    std::vector<double> other;
    for (int i = 0; i < 100 * pcmr::RATE; i++) other.push_back(0.1 * gauss(r));
    const pcmr::Delay o = pcmr::estimateDelay(other, clean, static_cast<size_t>(seek * pcmr::RATE));
    CHECK(!o.clear(), "pcm: noise gave a clear delay %.2f s (peak %.2f, next %.2f)", o.d, o.peak, o.second);
    // one chip's delays resolved together: the median of the clear ones, then each recording's peak within 0.1 s of it
    {
        auto curve = [](std::vector<std::pair<double, double>> peaks) {   // (delay s, height) triangles 30 ms wide
            pcmr::Delay d;
            d.c.assign(101, 0.0);
            for (auto [t, h] : peaks)
                for (int L = 0; L <= 100; L++)
                    d.c[static_cast<size_t>(L)] = std::max(d.c[static_cast<size_t>(L)], h * std::max(0.0, 1.0 - std::fabs(L - t * 100) / 3.0));
            int best = 0;
            for (int L = 1; L <= 100; L++)
                if (d.c[static_cast<size_t>(L)] > d.c[static_cast<size_t>(best)]) best = L;
            d.d = best / 100.0;
            d.peak = d.c[static_cast<size_t>(best)];
            for (int L = 0; L <= 100; L++)
                if (std::abs(L - best) > 5) d.second = std::max(d.second, d.c[static_cast<size_t>(L)]);
            return d;
        };
        // clear at 0.22, 0.24, 0.21, 0.30; a beat twin (0.66 above 0.23, not clear) and a clear twin (0.68 well above 0.25)
        std::vector<pcmr::Delay> ds = {curve({{0.22, 0.9}}), curve({{0.24, 0.8}}), curve({{0.21, 0.7}}),
                                       curve({{0.30, 0.8}}), curve({{0.23, 0.5}, {0.66, 0.55}}),
                                       curve({{0.25, 0.3}, {0.68, 0.9}})};
        CHECK(ds[0].clear() && !ds[4].clear() && ds[5].clear(), "pcm: the rig test's premise");
        double med = -1;
        try {
            med = pcmr::resolveRig({"a", "b", "c", "e", "f", "g"}, ds);
        } catch (const std::exception& e) {
            CHECK(false, "pcm: the rig refused: %s", e.what());
        }
        CHECK(std::fabs(med - 0.24) < 1e-9, "pcm: the rig's delay %.3f, not the clear ones' median 0.24", med);
        CHECK(std::fabs(ds[4].d - 0.23) < 1e-9 && ds[4].byRig, "pcm: the beat twin kept (%.2f)", ds[4].d);
        CHECK(std::fabs(ds[5].d - 0.25) < 1e-9 && ds[5].byRig, "pcm: the clear twin kept (%.2f)", ds[5].d);
        CHECK(std::fabs(ds[0].d - 0.22) < 1e-9 && !ds[0].byRig, "pcm: a clear delay moved (%.2f)", ds[0].d);
        // no peak in the window, or too few clear: refused
        std::vector<pcmr::Delay> none = {curve({{0.22, 0.9}}), curve({{0.24, 0.8}}), curve({{0.70, 0.6}})};
        bool threw = false;
        try {
            pcmr::resolveRig({"a", "b", "c"}, none);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw, "pcm: a recording without a peak near the rig's delay passed");
        std::vector<pcmr::Delay> few = {curve({{0.22, 0.9}}), curve({{0.23, 0.5}, {0.66, 0.55}}),
                                        curve({{0.23, 0.5}, {0.66, 0.55}})};
        threw = false;
        try {
            pcmr::resolveRig({"a", "b", "c"}, few);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw, "pcm: the rig resolved from fewer than half clear");
    }
    // the recording's time t is the track's t + seek - d: a burst at recording time d + 1 s is at track time seek + 1
    CHECK(std::fabs((d + 1.0 + pcmr::shiftOf(seek, e)) - (seek + 1.0)) <= 0.011, "pcm: the clock is off");
}

}  // namespace

int main() {
    testFit();
    testAurocSoftF();
    testHeldOut();
    testFloorChoice();
    testPumpRule();
    testHeader();
    testPcmDelay();
    if (g_fail) {
        std::printf("%d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("hit_refit: all checks passed\n");
    return 0;
}
