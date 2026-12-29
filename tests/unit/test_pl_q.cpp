/**
 * K_Q unit tests: the trust Q chooses the pattern lock's predictor (blinky-things/audio/PatternLockSignal.h, K_Q;
 * docs/COUPLED_RHYTHM_PLAN_2026_12.md 5.3b), native C++ at -O1 and -Ofast. Known answers from each case's
 * construction, every report's bins against K_SNARE's and K_SOFT's run on the same input (stage D's events and the
 * scored candidates on different frames, so the two predictors differ, checked):
 *
 *   1. Q above 0.5 reads K_SNARE at every report, below it K_SOFT; exactly 0.5 reads K_SNARE; no Q yet (no trust
 *      passed, or one without Q) reads K_SNARE.
 *   2. Q falling mid-run: K_SNARE up to the report before the fall, K_SOFT from the report it falls at (its own
 *      report's Q, not the previous one's), K_SNARE again from the report it rises back above 0.5.
 *   3. The host's secondary gates: repPred's map alone and peakiness's map alone (Q ignored; no value: K_SNARE); Q or
 *      the switch rate and Q and the switch rate, on a flapping period (the rate rises through 10 a minute), each
 *      against K_GATE's own choice on the same input.
 *   4. The switch rate is K_GATE's, kept under K_Q (the rates equal report for report), and the lock is checked as
 *      K_SNARE's (stage D's events count: the lock on).
 *   5. End to end through RhythmSignals: the choice at each report is RhythmSignals' trust as of that report (Q < 0.5
 *      with Q present), with peaky and flat patterns so Q is both above and below 0.5; the rep and peak gates read
 *      its map values.
 *
 * Must-fail mutants: PatternLockSignal.h's PL_MUTANT 45-47 (the threshold's side flipped, the switch rate read instead
 * of Q, the trust of the previous report). CI builds this file once per mutant and requires a failure
 * (pr-validation.yml, "K_Q unit tests").
 *
 *   g++ -std=c++17 -O1 -I blinky-things tests/unit/test_pl_q.cpp -o build/test_pl_q
 */
#ifndef ARDUINO_ARCH_NRF52
#define ARDUINO_ARCH_NRF52 1   // hal/Platform.h: RhythmSignals owns the snare score; the host builds the nRF52840's
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "audio/PatternLockSignal.h"
#include "audio/RhythmSignals.h"

static int failures = 0;
#define CHECK(cond, ...)                                    \
    do {                                                    \
        if (!(cond)) {                                      \
            failures++;                                     \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                       \
            std::printf("\n");                              \
        }                                                   \
    } while (0)

typedef PatternLockSignal PL;
typedef PL::TrustView TV;
// The trust passed at report k (nullptr: none).
typedef std::function<const TV*(size_t)> TrustAt;

static TV tv(float q, bool hasQ = true) { return TV{hasQ, q, false, 0.0f, false, 0.0f}; }

// One run: reports at the cumulative frames of `periods` from 64. Scored candidates (p 0.9) at 5 frames into every 32,
// stage D's events at 21 frames into every 32 (decided 2 frames late): K_SNARE predicts the events' bin, K_SOFT the
// candidates'. With `scored`, stage D's events are scored candidates too (p 1), as on a chip: the lock reads the
// candidates. Each report's bins, K_Q's and K_GATE's choice, the rate and the lock.
struct QRun {
    std::vector<std::vector<int>> bins;
    std::vector<bool> qSoft, gateSoft, locked;
    std::vector<float> rate;
};
static QRun qRun(uint8_t variant, const std::vector<float>& periods, const TrustAt& trust, bool scored = false) {
    PL pl;
    pl.setVariant(variant);
    static float a[PL::MAX_BINS], b[PL::MAX_BINS];
    QRun out;
    double at = 64.0;
    size_t k = 0;
    for (uint32_t f = 0; k < periods.size(); f++) {
        pl.onFrame(f);
        if (f >= 2 && f - 2 >= 64) {
            if ((f - 2 - 64) % 32 == 5) pl.onCandidate(f - 2, 0.9f);
            if ((f - 2 - 64) % 32 == 21) {
                if (scored) pl.onCandidate(f - 2, 1.0f);
                pl.onSnare(f - 2);
            }
        }
        if (f == (uint32_t)std::lround(at)) {
            pl.onCycle(f, (float)(f - at), periods[k], a, b, nullptr, 0, nullptr, trust ? trust(k) : nullptr);
            std::vector<int> v;
            for (int j = 0; j < pl.len(); j++)
                if (pl.predicted(j)) v.push_back(j);
            out.bins.push_back(v);
            out.qSoft.push_back(pl.qSoft());
            out.gateSoft.push_back(pl.gateSoft());
            out.locked.push_back(pl.locked());
            out.rate.push_back(pl.switchRate());
            at += periods[k++];
        }
    }
    return out;
}

static std::string str(const std::vector<int>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); i++) s += (i ? "," : "") + std::to_string(v[i]);
    return s + "]";
}

// K_Q's run against the references: report k must be K_SOFT's bins where soft(k), else K_SNARE's, and K_Q's choice
// must say so. Returns the reports wrong; `differ` counts the reports where the two references differ.
static int against(const QRun& q, const QRun& sn, const QRun& so, const std::function<bool(size_t)>& soft, int& differ) {
    int wrong = 0;
    differ = 0;
    for (size_t k = 0; k < q.bins.size(); k++) {
        const bool s = soft(k);
        if (q.qSoft[k] != s || q.bins[k] != (s ? so.bins[k] : sn.bins[k])) {
            if (wrong < 3)
                std::printf("  report %zu: soft %d (want %d), bins %s, K_snare %s, K_soft %s\n", k, (int)q.qSoft[k],
                            (int)s, str(q.bins[k]).c_str(), str(sn.bins[k]).c_str(), str(so.bins[k]).c_str());
            wrong++;
        }
        if (sn.bins[k] != so.bins[k]) differ++;
    }
    return wrong;
}

// --- 1, 2 ---
static void testChoice() {
    const std::vector<float> steady(60, 32.0f);
    const QRun sn = qRun(PL::K_SNARE, steady, nullptr), so = qRun(PL::K_SOFT, steady, nullptr);
    int differ = 0;
    const TV hi = tv(0.8f), lo = tv(0.2f), half = tv(0.5f), justBelow = tv(0.49999997f), noQ = tv(0.1f, false);
    int w = against(qRun(PL::K_Q, steady, [&](size_t) { return &hi; }), sn, so, [](size_t) { return false; }, differ);
    CHECK(w == 0 && differ > 40, "Q 0.8: %d reports not K_snare's (the references differ on %d)", w, differ);
    w = against(qRun(PL::K_Q, steady, [&](size_t) { return &lo; }), sn, so, [](size_t) { return true; }, differ);
    CHECK(w == 0, "Q 0.2: %d reports not K_soft's", w);
    w = against(qRun(PL::K_Q, steady, [&](size_t) { return &half; }), sn, so, [](size_t) { return false; }, differ);
    CHECK(w == 0, "Q exactly 0.5: %d reports not K_snare's", w);
    w = against(qRun(PL::K_Q, steady, [&](size_t) { return &justBelow; }), sn, so, [](size_t) { return true; }, differ);
    CHECK(w == 0, "Q a float below 0.5: %d reports not K_soft's", w);
    w = against(qRun(PL::K_Q, steady, nullptr), sn, so, [](size_t) { return false; }, differ);
    CHECK(w == 0, "no trust passed: %d reports not K_snare's", w);
    w = against(qRun(PL::K_Q, steady, [&](size_t) { return &noQ; }), sn, so, [](size_t) { return false; }, differ);
    CHECK(w == 0, "no Q yet (0.1 without its flag): %d reports not K_snare's", w);
    // Q falling mid-run at report 25, rising back above 0.5 at report 40 (high again), each read at its own report
    std::vector<TV> path;
    for (size_t k = 0; k < steady.size(); k++) path.push_back(tv(k < 25 ? 0.9f : (k < 40 ? 0.3f : 0.6f)));
    w = against(qRun(PL::K_Q, steady, [&](size_t k) { return &path[k]; }), sn, so,
                [](size_t k) { return k >= 25 && k < 40; }, differ);
    CHECK(w == 0, "Q falling at report 25, back at 40: %d reports wrong", w);
    // and a fall at every other report: each report's own Q
    std::vector<TV> alt;
    for (size_t k = 0; k < steady.size(); k++) alt.push_back(tv(k % 2 ? 0.1f : 0.9f));
    w = against(qRun(PL::K_Q, steady, [&](size_t k) { return &alt[k]; }), sn, so, [](size_t k) { return k % 2 == 1; },
                differ);
    CHECK(w == 0, "Q alternating report by report: %d reports wrong", w);
}

// --- 3 ---
static void testSecondaryGates() {
    const std::vector<float> steady(60, 32.0f);
    const QRun sn = qRun(PL::K_SNARE, steady, nullptr), so = qRun(PL::K_SOFT, steady, nullptr);
    int differ = 0;
    // rep alone: Q high, rep's map low from report 20; peak's map low throughout (ignored)
    std::vector<TV> t;
    for (size_t k = 0; k < steady.size(); k++) t.push_back(TV{true, 0.9f, true, k < 20 ? 0.7f : 0.3f, true, 0.1f});
    PL::qGate() = PL::QG_REP;
    int w = against(qRun(PL::K_Q, steady, [&](size_t k) { return &t[k]; }), sn, so, [](size_t k) { return k >= 20; },
                    differ);
    CHECK(w == 0, "the rep gate: %d reports wrong", w);
    // rep's map without its value: K_SNARE
    std::vector<TV> t2 = t;
    for (auto& x : t2) x.hasRep = false;
    w = against(qRun(PL::K_Q, steady, [&](size_t k) { return &t2[k]; }), sn, so, [](size_t) { return false; }, differ);
    CHECK(w == 0, "the rep gate with no rep value: %d reports wrong", w);
    // peak alone: Q high, peak's map low (0.1) throughout, rep ignored; exactly 0.5 reads K_SNARE
    PL::qGate() = PL::QG_PEAK;
    w = against(qRun(PL::K_Q, steady, [&](size_t k) { return &t[k]; }), sn, so, [](size_t) { return true; }, differ);
    CHECK(w == 0, "the peak gate: %d reports wrong", w);
    std::vector<TV> t3 = t;
    for (auto& x : t3) x.peak = 0.5f;
    w = against(qRun(PL::K_Q, steady, [&](size_t k) { return &t3[k]; }), sn, so, [](size_t) { return false; }, differ);
    CHECK(w == 0, "the peak gate at exactly 0.5: %d reports wrong", w);
    for (auto& x : t3) x.hasPeak = false, x.peak = 0.1f;
    w = against(qRun(PL::K_Q, steady, [&](size_t k) { return &t3[k]; }), sn, so, [](size_t) { return false; }, differ);
    CHECK(w == 0, "the peak gate with no peak value: %d reports wrong", w);

    // Q with the switch rate, on a flapping period (a switch every report: the rate rises through 10 a minute)
    std::vector<float> flap;
    for (int i = 0; i < 80; i++) flap.push_back(i % 2 ? 32.0f : 34.0f);
    const QRun fsn = qRun(PL::K_SNARE, flap, nullptr), fso = qRun(PL::K_SOFT, flap, nullptr);
    const QRun gate = qRun(PL::K_GATE, flap, nullptr);
    int first = -1;
    for (size_t k = 0; k < gate.gateSoft.size(); k++)
        if (gate.gateSoft[k] && first < 0) first = (int)k;
    CHECK(first > 1 && first < 30, "flapping: K_gate reads K_soft from report %d", first);
    const auto rateSoft = [&](size_t k) { return (bool)gate.gateSoft[k]; };
    std::vector<TV> qh(flap.size(), tv(0.9f)), ql(flap.size(), tv(0.2f));
    // Q falling at report 10 (before the rate's), rising at 50
    std::vector<TV> qp;
    for (size_t k = 0; k < flap.size(); k++) qp.push_back(tv(k >= 10 && k < 50 ? 0.2f : 0.9f));
    PL::qGate() = PL::QG_Q_OR_RATE;
    w = against(qRun(PL::K_Q, flap, [&](size_t k) { return &qh[k]; }), fsn, fso, rateSoft, differ);
    CHECK(w == 0 && differ > 20, "Q or the rate, Q high: %d reports not K_gate's choice (the references differ on %d)",
          w, differ);
    w = against(qRun(PL::K_Q, flap, [&](size_t k) { return &ql[k]; }), fsn, fso, [](size_t) { return true; }, differ);
    CHECK(w == 0, "Q or the rate, Q low: %d reports not K_soft's", w);
    w = against(qRun(PL::K_Q, flap, [&](size_t k) { return &qp[k]; }), fsn, fso,
                [&](size_t k) { return rateSoft(k) || (k >= 10 && k < 50); }, differ);
    CHECK(w == 0, "Q or the rate, Q falling at 10 and back at 50: %d reports wrong", w);
    PL::qGate() = PL::QG_Q_AND_RATE;
    w = against(qRun(PL::K_Q, flap, [&](size_t k) { return &qh[k]; }), fsn, fso, [](size_t) { return false; }, differ);
    CHECK(w == 0, "Q and the rate, Q high: %d reports not K_snare's", w);
    w = against(qRun(PL::K_Q, flap, [&](size_t k) { return &ql[k]; }), fsn, fso, rateSoft, differ);
    CHECK(w == 0, "Q and the rate, Q low: %d reports not K_gate's choice", w);
    w = against(qRun(PL::K_Q, flap, [&](size_t k) { return &qp[k]; }), fsn, fso,
                [&](size_t k) { return rateSoft(k) && k >= 10 && k < 50; }, differ);
    CHECK(w == 0, "Q and the rate, Q falling at 10 and back at 50: %d reports wrong", w);
    // the primary on the flapping period: Q alone, the rate ignored
    PL::qGate() = PL::QG_Q;
    w = against(qRun(PL::K_Q, flap, [&](size_t k) { return &qh[k]; }), fsn, fso, [](size_t) { return false; }, differ);
    CHECK(w == 0, "Q alone, flapping, Q high: %d reports not K_snare's", w);
    w = against(qRun(PL::K_Q, flap, [&](size_t k) { return &qp[k]; }), fsn, fso,
                [](size_t k) { return k >= 10 && k < 50; }, differ);
    CHECK(w == 0, "Q alone, flapping, Q falling at 10 and back at 50: %d reports wrong", w);
}

// --- 4 ---
static void testRateAndLock() {
    std::vector<float> flap;
    for (int i = 0; i < 80; i++) flap.push_back(i % 2 ? 32.0f : 34.0f);
    const TV hi = tv(0.9f);
    const QRun g = qRun(PL::K_GATE, flap, nullptr), q = qRun(PL::K_Q, flap, [&](size_t) { return &hi; });
    CHECK(g.rate == q.rate && g.gateSoft == q.gateSoft, "the switch rate under K_q isn't K_gate's");
    // under K_Q's K_SNARE choice the lock is K_SNARE's (checked against stage D's events too): on, as K_SNARE's
    const std::vector<float> steady(60, 32.0f);
    const QRun sn = qRun(PL::K_SNARE, steady, nullptr, true), qs = qRun(PL::K_Q, steady, [&](size_t) { return &hi; }, true);
    CHECK(sn.locked == qs.locked && qs.locked.back(), "K_q's lock isn't K_snare's (locked at the end %d, K_snare %d)",
          (int)qs.locked.back(), (int)sn.locked.back());
    // and the cycle record carries variant 7
    PL pl;
    pl.setVariant(PL::K_Q);
    static float a[PL::MAX_BINS], b[PL::MAX_BINS];
    for (uint32_t f = 0; f <= 100; f++) pl.onFrame(f);
    pl.onCycle(100, 0.0f, 32.0f, a, b, nullptr, 0, nullptr, &hi);
    PL::Record r = PL::Record();
    CHECK(pl.record(r) && r.variant == 7 && PL::VARIANTS == 8, "the record's variant %d (VARIANTS %d)", (int)r.variant,
          (int)PL::VARIANTS);
}

// --- 5: end to end through RhythmSignals ---
static void testEndToEnd() {
    static float a[PL::MAX_BINS], b[PL::MAX_BINS];
    for (int gate = PL::QG_Q; gate <= PL::QG_PEAK; gate++) {
        PL::qGate() = (PL::QGate)gate;
        RhythmSignals r;
        r.setPatternLockVariant(PL::K_Q);
        // kicks every 32 frames from 10, 4-beat cycles of 128 frames; the tracker's pattern peaky (peakiness 15/16,
        // its map 0.83) except on reports 8-11 and 20-21 (flat: peakiness 0, its map 0, Q 0 at once, then a 2 s rise)
        float peaky[16] = {1.0f}, flat[16];
        for (int i = 0; i < 16; i++) flat[i] = 0.5f;
        int reports = 0, wrong = 0, soft = 0, snare = 0, withQ = 0;
        // the kicks move 16 frames on in cycles 14-16 (from frame 10 + 14 x 128), so repPred falls there
        const auto kick = [](uint32_t f) {
            const bool moved = f >= 10 + 14 * 128 && f < 10 + 17 * 128;
            return f >= 10 && (f - 10 + (moved ? 16u : 0u)) % 32 == 0;
        };
        for (uint32_t f = 0; f <= 10 + 128 * 30; f++) {
            r.onFrame(f, kick(f) ? 1.0f : 0.0f, 0.0f, kick(f) ? 20.0f : 0.0f);
            if (f >= 10 && (f - 10) % 128 == 0) {
                const int k = (int)((f - 10) / 128);
                const bool isFlat = (k >= 8 && k < 12) || (k >= 20 && k < 22);
                r.onPattern(isFlat ? flat : peaky, 16);
                r.onCycle(f, 0.0f, 128.0f, a, b);
                bool want = r.hasTrust() && r.trust() < PL::Q_SOFT;
                if (gate == PL::QG_REP) want = r.hasRepPred() && r.repMap() < PL::Q_SOFT;
                if (gate == PL::QG_PEAK) want = r.hasPeakiness() && r.peakMap() < PL::Q_SOFT;
                if (r.patternLock().qSoft() != want) {
                    if (wrong < 3)
                        std::printf("  gate %d report %d: soft %d, Q %g (has %d), rep map %g, peak map %g\n", gate, k,
                                    (int)r.patternLock().qSoft(), (double)r.trust(), (int)r.hasTrust(),
                                    (double)r.repMap(), (double)r.peakMap());
                    wrong++;
                }
                withQ += r.hasTrust() ? 1 : 0;
                (want ? soft : snare)++;
                reports++;
            }
        }
        CHECK(wrong == 0 && soft >= 3 && snare >= 3 && withQ > 20,
              "RhythmSignals' trust, gate %d: %d of %d reports wrong (soft %d, snare %d, with Q %d)", gate, wrong,
              reports, soft, snare, withQ);
    }
    PL::qGate() = PL::QG_Q;
}

int main() {
    std::printf("sizeof(PatternLockSignal) = %zu, sizeof(RhythmSignals) = %zu\n", sizeof(PL), sizeof(RhythmSignals));
    testChoice();
    testSecondaryGates();
    PL::qGate() = PL::QG_Q;
    testRateAndLock();
    testEndToEnd();
    if (failures) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("K_Q: all passed (PL_MUTANT %d)\n", PL_MUTANT);
    return 0;
}
