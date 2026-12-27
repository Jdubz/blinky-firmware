/**
 * Part C's Design 1, the bar-cycle filter for K_soft's cycle (blinky-things/audio/BarCycle.h, PatternLockSignal's
 * barStep and softBarF; docs/COUPLED_RHYTHM_PLAN_2026_12.md, 5.3-D1, Part C's "Design 1"), native C++: known answers by
 * construction.
 *
 *   1. The families: the octave collapse (30, 60 x2, 120 x4 and 60 x1 are one family, 45 another), the 4% edge across
 *      the canonical range (20.2 and 39.9), the score order, the cut to N with the tracker's family kept.
 *   2. The bars: barMult's rule, Davies & Plumbley's duple/triple test (two standard errors; a tie is duple), its
 *      variance, a triple bar's beats.
 *   3. The weights: the first decision at the prior (0.6, 0.2, 0.2 for three families, the tracker's first), one Hedge
 *      step (lw -= 2 x loss) by hand, one fixed-share step (w <- 0.9 w + 0.1 pi at a 100-frame cycle) by hand, alpha's
 *      rule, a new family entering at alpha x pi; two families with the same bar merged (summed weight, the tracker's
 *      slot kept, else the heavier); H2's soft factor in the prior at 4 bits, and TatumPeriod::factor's answers.
 *      The tracker's family always gets a slot, every slot full and its family last in score order.
 *   4. The fallback: with no scores the choice is the tracker's family, and follows it when the tracker's family
 *      changes; a decision's families matched within the family keep their slots and weights.
 *   5. The return: after a run where one hypothesis wins, the other wins within 8 rounds of the evidence turning.
 *   6. The phase: the tracker's family snaps to the tracker's cycle start plus whole 16ths, offsets by hand; due()'s
 *      timing (LATE frames after the cycle's end).
 *   7. The prequential score through PatternLockSignal::barStep, by hand: a 128-frame bar, two epochs of one hit at bin
 *      10 (p = 1, or p = 0.5 stored as 128/255): the hit repeated scores -x^2 + 127 x^2 / 65536, the hit moved to bin 50
 *      scores x^2 - 2 x^2 / 256 + 127 x^2 / 65536 (K_soft's CV blend: an empty bin forecasts half the fold's mean). The
 *      spread: at most READS / (E + 1) bins a frame, two passes; the lock's own epoch counts untouched.
 *   8. The output: softBarF is today's bar for the tracker's family (within 4%) and the hypothesis's otherwise; K_soft
 *      tiles a 96-frame bar over a 192-frame cycle (bins 5, 53, 101 and 149), lastMultiple() 0.
 *
 *   9. The tatum's proposal (propose()): its canonical beat, the duple bar, none when a kept family is that beat duple or
 *      there is no tatum, still made beside a triple one; it enters at alpha x pi, keeps its slot beside the triple
 *      reading of its beat, always gets one with every slot full (the tracker's too), and joins the duple bar once the
 *      tracker's candidates list it.
 *
 *  10. What a held hypothesis carries: twins listed for 1200 decisions with no evidence leave the prior's weights, take
 *      no slot, and follow the tracker's family onto the dropped beat; the same beat with another metre enters as
 *      another hypothesis; H2's factor is this decision's, scored or no longer listed.
 *
 * Must-fail mutants (BC_MUTANT 1-13, BarCycle.h; CI builds this file once per mutant and requires a failure):
 *   1 the scored cycle inside its own fold (case 7, the moved hit), 2 hard events (case 7 at p = 0.5), 3 no octave
 *   collapse (case 1), 4 alpha = 0 (cases 3 and 5), 5 a flat prior (case 3), 6 the target from the biased picker's
 *   onsets (case 7), 7 the tatum never proposes, 8 no hand-over (case 9),
 *   9 bars an octave apart merged (case 3), 10 a refined proposal keeps its old beats (case 9), 11 a
 *   twin enters again at every decision, 12 a metre flip keeps the other metre's weight, 13 H2's factor kept from the
 *   last decision that listed the hypothesis (case 10).
 *
 *   g++ -std=c++17 -O1 -I blinky-things tests/unit/test_bar_cycle.cpp -o build/test_bar_cycle
 */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#ifndef ARDUINO_ARCH_NRF52
#define ARDUINO_ARCH_NRF52 1   // hal/Platform.h: the host builds the nRF52840's
#endif
#include "audio/BarCycle.h"
#include "audio/PatternLockSignal.h"
#include "audio/TatumPeriod.h"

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

static bool near(double x, double y, double tol = 1e-5) { return std::fabs(x - y) <= tol; }

struct BarCycleTest {
    static void scored(BarCycle& c, int h, float loss) { c.scored(h, loss, true); }
    static void share(BarCycle& c, float a) { c.share(a); }
    static void choose(BarCycle& c) { c.choose(); }
    static uint16_t startQ4(const BarCycle& c, int h) { return c.h_[h].startQ4; }
    static void setStart(BarCycle& c, int h, uint16_t s) { c.h_[h].startQ4 = s; }
    static void setLw(BarCycle& c, int h, float lw) { c.h_[h].lw = lw; }
    static BarCycle& bar(PatternLockSignal& pl) { return pl.bar_; }
    static int bin(const PatternLockSignal& pl) { return pl.bar_.bin_; }
    static bool passB(const PatternLockSignal& pl) { return (pl.bar_.flags_ & BarCycle::F_PASS_B) != 0; }
    static int lastEpochs(const PatternLockSignal& pl) { return pl.lastEpochs_; }
    static void setCur(BarCycle& c, int h) { c.cur_ = (uint8_t)h; }
};

static BarCycle::Cand cand(float periodF, float score, int mult = 1) {
    BarCycle::Cand c;
    c.periodF = periodF;
    c.score = score;
    c.mult = (uint8_t)mult;
    return c;
}

// A family as AudioTracker hands it over: the canonical beat, duple, H2's factor 1.
static BarCycle::Family fam(float beat, bool tri = false) {
    BarCycle::Family f;
    f.beat = beat;
    f.score = 1.0f;
    f.h2 = 1.0f;
    f.triple = tri;
    f.tatum = false;
    f.mult = BarCycle::barBeats(beat, tri);
    return f;
}

// --- 1 ---
static void testFamilies() {
    const BarCycle::Cand cs[] = {cand(30.0f, 1.0f), cand(60.0f, 0.9f, 2), cand(120.0f, 0.8f, 4), cand(45.0f, 0.7f),
                                 cand(60.0f, 0.6f), cand(90.0f, 0.5f, 3), cand(70.0f, -1.0f)};
    BarCycle::Family f[BarCycle::N];
    int trk = -1;
    int nf = BarCycle::collapse(cs, 7, 3, f, trk);
    CHECK(nf == 2 && near(f[0].beat, 30.0) && near(f[1].beat, 22.5) && trk == 1,
          "octaves collapse: %d families, beats %g %g, tracker %d", nf, nf > 0 ? (double)f[0].beat : 0.0,
          nf > 1 ? (double)f[1].beat : 0.0, trk);
    CHECK(nf >= 1 && near(f[0].score, 1.0) && !f[0].triple && f[0].mult == 0,
          "the family's best member, no verdict yet");
    // a derived candidate's beat is its derived beat (90 / 3 = 30): the same family
    const BarCycle::Cand cd[] = {cand(30.0f, 1.0f), cand(90.0f, 0.5f, 3)};
    nf = BarCycle::collapse(cd, 2, 0, f, trk);
    CHECK(nf == 1 && trk == 0, "a derived x3: %d families", nf);
    // more families than MAX_FAM, the tracker's the worst scored: still among the N, last
    BarCycle::Cand many[16];
    float b = 20.5f;
    for (int i = 0; i < 16; i++, b *= 1.042f) many[i] = cand(b, 1.0f - 0.05f * (float)i);
    nf = BarCycle::collapse(many, 16, 15, f, trk);
    CHECK(nf == BarCycle::N && trk == BarCycle::N - 1 && near(f[trk].beat, many[15].periodF, 1e-3),
          "%d families, the tracker's at %d, beat %g", nf, trk, trk >= 0 ? (double)f[trk].beat : 0.0);
    // the canonical range's edge: 20.2 and 39.9 are one level apart within 4%
    CHECK(BarCycle::famEq(BarCycle::canonical(20.2f), BarCycle::canonical(39.9f)), "20.2 and 39.9: one family");
    CHECK(near(BarCycle::canonical(80.0f), 20.0) && near(BarCycle::canonical(10.0f), 20.0) &&
              near(BarCycle::canonical(39.0f), 39.0) && near(BarCycle::canonical(40.0f), 20.0),
          "canonical levels");
    CHECK(!BarCycle::famEq(BarCycle::canonical(30.0f), BarCycle::canonical(45.0f)), "3:2 is another family");
    // the cut to N: six families, the tracker's (the weakest) replaces the N-th
    const BarCycle::Cand c6[] = {cand(21.0f, 0.9f), cand(23.0f, 0.8f), cand(25.0f, 0.7f), cand(28.0f, 0.6f),
                                 cand(32.0f, 0.5f), cand(36.0f, 0.4f)};
    nf = BarCycle::collapse(c6, 6, 5, f, trk);
    CHECK(nf == BarCycle::N && trk == BarCycle::N - 1 && near(f[3].beat, 36.0) && near(f[0].beat, 21.0) &&
              near(f[2].beat, 25.0),
          "the cut: %d families, tracker %d, last %g", nf, trk, nf ? (double)f[nf - 1].beat : 0.0);
    nf = BarCycle::collapse(c6, 6, -1, f, trk);
    CHECK(nf == BarCycle::N && trk == -1 && near(f[3].beat, 28.0), "no tracker's family: the best N");
}

// --- 2 ---
static void testBars() {
    CHECK(BarCycle::barMult(32.0f) == 4 && BarCycle::barMult(22.0f) == 8 && BarCycle::barMult(24.0f) == 4 &&
              BarCycle::barMult(100.0f) == 1,
          "barMult");
    // the variance: 4 windows of WIN lags, 1/N each; at N = 800, 16/800 = 0.02, so triple needs d > 2 sqrt(0.02) = 0.283
    CHECK(near(BarCycle::metreVar(800), 0.02) && BarCycle::metreVar(0) == 0.0f, "metreVar");
    CHECK(BarCycle::triple(0.29f, 0.02f) && !BarCycle::triple(0.28f, 0.02f) && !BarCycle::triple(0.0f, 0.02f) &&
              !BarCycle::triple(-1.0f, 0.02f) && !BarCycle::triple(5.0f, 0.0f),
          "Davies & Plumbley's test: two standard errors, a tie and no source duple");
    CHECK(BarCycle::barBeats(30.0f, false) == 4 && BarCycle::barBeats(30.0f, true) == 6 &&
              BarCycle::barBeats(40.0f, true) == 3 && BarCycle::barBeats(22.0f, false) == 8,
          "bar beats: %d %d %d %d", BarCycle::barBeats(30.0f, false), BarCycle::barBeats(30.0f, true),
          BarCycle::barBeats(40.0f, true), BarCycle::barBeats(22.0f, false));
    BarCycle c;
    c.setOn(true);
    const BarCycle::Family f[] = {fam(36.0f, true), fam(36.0f, false)};
    c.onDecision(100, f, 1, 0, 36.0f);
    CHECK(c.count() == 1 && c.beats(0) == 3 && near(c.barF(0), 108.0), "a 3/4 bar: %d beats, %g frames", c.beats(0),
          (double)c.barF(0));
}

// --- 3 ---
static void testWeights() {
    BarCycle c;
    c.onDecision(0, nullptr, 0, -1, 32.0f);
    CHECK(c.count() == 0, "off: nothing");
    c.setOn(true);
    const BarCycle::Family f[] = {fam(32.0f), fam(24.0f), fam(21.0f)};
    c.onDecision(100, f, 3, 0, 32.0f);
    float w[BarCycle::N];
    c.weights(w);
    CHECK(c.count() == 3 && near(w[0], 0.6) && near(w[1], 0.2) && near(w[2], 0.2) && c.chosen() == 0 &&
              c.trackerFamily() == 0,
          "the prior: %g %g %g, chosen %d", (double)w[0], (double)w[1], (double)w[2], c.chosen());
    // one Hedge step: loss 0.5 on the tracker's family: 0.6 e^-1, 0.2, 0.2, normalised
    BarCycleTest::scored(c, 0, 0.5f);
    c.weights(w);
    const double e = 0.6 * std::exp(-1.0), W = e + 0.4;
    CHECK(near(w[0], e / W) && near(w[1], 0.2 / W) && near(w[2], 0.2 / W), "one Hedge step: %g %g %g", (double)w[0],
          (double)w[1], (double)w[2]);
    // one fixed-share step through a cycle report (alpha = 100 / 1000): w <- 0.9 w + 0.1 pi
    CHECK(near(BarCycle::alpha(100.0f), 0.1) && near(BarCycle::alpha(32.0f), 0.032) &&
              near(BarCycle::alpha(900.0f), 0.5),
          "alpha: %g", (double)BarCycle::alpha(100.0f));
    c.onCycle(200, 0.0f, 100.0f);
    float v[BarCycle::N];
    c.weights(v);
    CHECK(near(v[0], 0.9 * e / W + 0.06) && near(v[1], 0.9 * 0.2 / W + 0.02) && near(v[2], 0.9 * 0.2 / W + 0.02),
          "one fixed-share step: %g %g %g", (double)v[0], (double)v[1], (double)v[2]);
    // a new family at a later decision enters at alpha x pi (the tracker's cycle 50: alpha 0.05, pi (1 - RHO) / 3)
    const BarCycle::Family g[] = {fam(32.0f), fam(24.0f), fam(21.0f), fam(28.0f)};
    c.onDecision(300, g, 4, 0, 50.0f);
    CHECK(c.count() == 4 && near(c.logWeight(3), std::log(0.05 * 0.5 / 3.0), 1e-4), "a new family's entry: %g",
          (double)c.logWeight(3));
    // H2's soft factor times the prior, held at 4 bits (1/16 to 1): 1, 0.5 and 1e-6 (read as 1/16, never a veto)
    BarCycle q;
    q.setOn(true);
    BarCycle::Family hf[] = {fam(32.0f), fam(24.0f), fam(21.0f)};
    hf[1].h2 = 0.5f;
    hf[2].h2 = 1e-6f;
    q.onDecision(0, hf, 3, 0, 32.0f);
    q.weights(w);
    {
        const double p0 = 0.5, p1 = 0.5 / 3.0 * 0.5, p2 = 0.5 / 3.0 / 16.0, P = p0 + p1 + p2;
        CHECK(near(q.h2(1), 0.5) && near(q.h2(2), 1.0 / 16.0) && near(w[0], p0 / P) && near(w[1], p1 / P) &&
                  near(w[2], p2 / P),
              "H2's factor in the prior: %g %g %g", (double)w[0], (double)w[1], (double)w[2]);
    }
    // TatumPeriod::factor, the factor AudioTracker passes: 1 with no tatum, 1 on the tatum's binary family, small at 3:2
    {
        const Tatum::Measured none{false, 0.0f}, t{true, 8.0f};
        const float on = TatumPeriod::factor(t, 4.0f * Tatum::vote(8.0f));
        const float off = TatumPeriod::factor(t, 1.5f * Tatum::vote(8.0f));
        CHECK(TatumPeriod::factor(none, 30.0f) == 1.0f && near(on, 1.0) && off > 0.0f && off < 1e-3,
              "H2's factor: no tatum %g, the family %g, 3:2 %g", (double)TatumPeriod::factor(none, 30.0f), (double)on,
              (double)off);
    }
    // the same bar from two families (three beats of 26.8 twice, eight of 20.1: 160.8 frames) is one
    // hypothesis, its weight the sum: the tracker's slot kept
    BarCycle m;
    m.setOn(true);
    const BarCycle::Family t[] = {fam(32.0f), fam(26.8f, true), fam(20.1f)};
    CHECK(near(BarCycle::barBeats(26.8f, true) * 26.8, 160.8, 1e-3) && BarCycle::barBeats(20.1f, false) == 8,
          "the twins' bars");
    m.onDecision(0, t, 3, 2, 32.0f);
    m.weights(w);
    const int k = m.trackerFamily();
    CHECK(m.count() == 2 && k >= 0 && near(m.beat(k), 20.1) && near(w[k], 0.8) && near(w[1 - k], 0.2),
          "twins merged into the tracker's: %d hypotheses, the tracker's %g weight %g", m.count(),
          k >= 0 ? (double)m.beat(k) : -1.0, k >= 0 ? (double)w[k] : -1.0);
    // neither the tracker's: the heavier kept (a tie: the lower slot), the tracker's slot follows the move
    BarCycle n;
    n.setOn(true);
    n.onDecision(0, t, 3, 0, 32.0f);
    n.weights(w);
    const int j = n.trackerFamily();
    CHECK(n.count() == 2 && j >= 0 && near(n.beat(j), 32.0) && near(w[j], 0.6) && near(n.beat(1 - j), 26.8) &&
              near(w[1 - j], 0.4),
          "twins merged: %d hypotheses, weights %g %g", n.count(), (double)w[0], (double)w[1]);
    // bars nearly an octave apart (three beats of 31.5, 94.5 frames; eight of 23, 184) are two folds, never one
    BarCycle o;
    o.setOn(true);
    const BarCycle::Family oct[] = {fam(31.5f, true), fam(23.0f)};
    o.onDecision(0, oct, 2, 0, 94.5f);
    CHECK(o.count() == 2 && near(o.barF(0), 94.5, 1e-3) && near(o.barF(1), 184.0, 1e-3), "octave bars kept apart: %d hypotheses",
          o.count());
}

// What a held hypothesis carries from one decision to the next.
static void testHeld() {
    float w[BarCycle::N];
    // Twins (161 frames twice) listed beside the tracker's family at every decision, 20 a cycle, no scores: the weights
    // are the prior's over the two folds, 0.5 and 1/6 (normalised 0.75, 0.25), however many decisions there were
    {
        BarCycle c;
        c.setOn(true);
        const BarCycle::Family t[] = {fam(30.0f), fam(40.2f), fam(26.8f, true)};
        for (int r = 0; r < 60; r++) {
            for (int d = 0; d < 20; d++) c.onDecision((uint32_t)(r * 120 + d * 6), t, 3, 0, 120.0f);
            c.onCycle((uint32_t)(r * 120 + 119), 0.0f, 120.0f);
        }
        c.weights(w);
        const int k = c.trackerFamily();
        CHECK(c.count() == 2 && k >= 0 && c.chosen() == k && near(w[k], 0.75, 1e-3),
              "twins and no evidence: %d hypotheses, the tracker's %g", c.count(), k >= 0 ? (double)w[k] : -1.0);
        // the tracker moves to the dropped twin's beat: the one hypothesis is the tracker's, at its beat and weight
        const float before = c.logWeight(1 - k);
        const BarCycle::Family u[] = {fam(26.8f, true), fam(30.0f)};
        c.onDecision(7300, u, 2, 0, 120.0f);
        const int j = c.trackerFamily();
        CHECK(c.count() == 2 && j == 1 - k && near(c.beat(j), 26.8) && c.beats(j) == 6 && c.logWeight(j) == before,
              "the tracker's twin: slot %d, beat %g", j, j >= 0 ? (double)c.beat(j) : -1.0);
    }
    // every slot full: a twin takes no slot from the hypothesis no longer listed
    {
        BarCycle c;
        c.setOn(true);
        const BarCycle::Family a[] = {fam(30.0f), fam(40.2f), fam(35.0f), fam(24.0f)};
        c.onDecision(0, a, 4, 0, 120.0f);
        const BarCycle::Family b[] = {fam(30.0f), fam(40.2f), fam(35.0f), fam(26.8f, true)};
        c.onDecision(6, b, 4, 0, 120.0f);
        CHECK(c.count() == 4 && near(c.beat(3), 24.0), "a twin evicts nothing: %d hypotheses", c.count());
    }
    // the same beat, now read triple: another fold, so it enters at alpha x pi beside the duple bar, which keeps its
    // weight and bar
    {
        BarCycle c;
        c.setOn(true);
        const BarCycle::Family a[] = {fam(40.2f), fam(26.8f)};
        c.onDecision(0, a, 2, 0, 100.0f);
        BarCycleTest::setLw(c, 1, -0.05f);
        const BarCycle::Family b[] = {fam(35.0f), fam(26.8f, true)};
        c.onDecision(100, b, 2, 0, 100.0f);
        int tri = -1;
        for (int h = 0; h < c.count(); h++)
            if (c.beats(h) % 3 == 0) tri = h;
        CHECK(c.beats(1) == 4 && near(c.logWeight(1), -0.05), "the duple bar kept: x %d, weight %g", c.beats(1),
              (double)c.logWeight(1));
        // (40.2 x 4 is the triple bar's twin, held: they are one hypothesis, so no third fold)
        CHECK(tri == -1 && c.count() == 3, "the triple bar is the held 161-frame fold: %d hypotheses", c.count());
        const BarCycle::Family d[] = {fam(32.0f), fam(24.0f)};
        BarCycle e;
        e.setOn(true);
        e.onDecision(0, d, 2, 0, 100.0f);
        BarCycleTest::setLw(e, 1, -0.05f);
        const BarCycle::Family g[] = {fam(32.0f), fam(24.0f, true)};
        e.onDecision(100, g, 2, 0, 100.0f);
        CHECK(e.count() == 3 && e.beats(1) == 4 && near(e.logWeight(1), -0.05) && e.beats(2) == 6 &&
                  near(e.logWeight(2), std::log(0.1 * 0.5 / 3.0), 1e-4),
              "a metre flip: %d hypotheses, x %d at %g", e.count(), e.beats(2), (double)e.logWeight(2));
    }
    // H2's factor is this decision's: for the hypothesis being scored, and (refreshH2) for one no longer listed
    {
        BarCycle c;
        c.setOn(true);
        BarCycle::Family a[] = {fam(32.0f), fam(24.0f), fam(21.0f)};
        c.onDecision(0, a, 3, 0, 32.0f);
        BarCycleTest::setCur(c, 1);
        a[1].h2 = 0.25f;
        c.onDecision(6, a, 3, 0, 32.0f);
        CHECK(near(c.h2(1), 0.25) && near(c.beat(1), 24.0), "the scored one's factor: %g", (double)c.h2(1));
        c.refreshH2([](float beat) { return beat < 22.0f ? 0.5f : 1.0f; });
        c.onDecision(12, a, 2, 0, 32.0f);
        CHECK(near(c.h2(2), 0.5) && near(c.h2(1), 0.25) && near(c.h2(0), 1.0), "an unlisted one's factor: %g",
              (double)c.h2(2));
    }
}

// The tracker's family always gets a slot: every slot full (slot 0 the tracker's and the chosen, slot 3 being
// scored), a cross-family move bringing three new families with the tracker's last in score order.
static void testTrackerSlot() {
    BarCycle c;
    c.setOn(true);
    const BarCycle::Family f[] = {fam(32.0f), fam(24.0f), fam(21.0f), fam(28.0f)};
    c.onDecision(0, f, 4, 0, 32.0f);
    BarCycleTest::setCur(c, 3);
    CHECK(c.count() == 4 && c.trackerFamily() == 0 && c.chosen() == 0, "four slots, the tracker's chosen");
    const BarCycle::Family g[] = {fam(36.0f), fam(22.5f), fam(26.0f)};
    c.onDecision(100, g, 3, 2, 32.0f);
    const int t = c.trackerFamily();
    CHECK(t >= 0 && near(c.beat(t), 26.0) && c.count() == 4, "the tracker's new family has a slot: %d (beat %g)", t,
          t >= 0 ? (double)c.beat(t) : -1.0);
    CHECK(near(c.beat(3), 28.0), "the scored slot kept (%g)", (double)c.beat(3));
}

// --- 9 ---
static void testProposal() {
    BarCycle::Family p{};
    const BarCycle::Family old[] = {fam(40.2f), fam(26.8f, true)};
    // the vote 13.4 (a 16th grid's 8ths at 140 BPM): canonical beat 26.8, four beats
    CHECK(BarCycle::propose(old, 2, 13.4f, p) && near(p.beat, 26.8) && p.mult == 4 && !p.triple && p.tatum && p.h2 == 1.0f,
          "proposed beside the triple reading: beat %g x %d", (double)p.beat, p.mult);
    CHECK(BarCycle::propose(old, 1, 13.4f, p), "proposed: no family at that beat");
    CHECK(!BarCycle::propose(old, 2, 20.1f, p), "a kept duple family (40.2): nothing to propose");
    CHECK(!BarCycle::propose(old, 2, 0.0f, p), "no tatum");
    // refined 1% across the canonical edge, either way: the bar stays about 160 frames
    CHECK(BarCycle::propose(old, 0, 20.02f, p) && p.mult == 8, "a vote just above 20: x %d", p.mult);
    BarCycle::rebeat(p, 19.82f);
    CHECK(near(p.beat, 39.64, 1e-4) && p.mult == 4, "refined below 20: beat %g x %d", (double)p.beat, p.mult);
    BarCycle::rebeat(p, 40.1f);
    CHECK(near(p.beat, 20.05, 1e-4) && p.mult == 8, "refined above 40: beat %g x %d", (double)p.beat, p.mult);
    // A B A's return: the old family (161 frames) the tracker's; the triple reading of the new beat merges into it; the
    // proposal (107 frames) enters beside it at alpha x pi (the tracker's cycle 160.8: alpha 0.1608, pi 1/6)
    BarCycle c;
    c.setOn(true);
    c.onDecision(0, old, 1, 0, 160.8f);
    BarCycle::Family f[] = {fam(40.2f), fam(26.8f, true), fam(26.8f)};
    f[2].tatum = true;
    c.onDecision(100, f, 3, 0, 160.8f);
    int t = -1;
    for (int h = 0; h < c.count(); h++)
        if (c.tatum(h)) t = h;
    CHECK(c.count() == 2 && t >= 0 && near(c.barF(t), 107.2, 1e-3) && c.beats(t) == 4 &&
              near(c.logWeight(t), std::log(0.1608 / 6.0), 1e-4),
          "the proposal's slot: %d hypotheses, slot %d", c.count(), t);
    // the same proposal keeps its slot and weight
    if (t >= 0) BarCycleTest::setLw(c, t, -1.0f);
    c.onDecision(200, f, 3, 0, 160.8f);
    CHECK(c.count() == 2 && t >= 0 && c.tatum(t) && near(c.logWeight(t), -1.0), "held at the next decision");
    // the tracker moves to that beat, duple: one hypothesis with it, the tracker's
    const BarCycle::Family g[] = {fam(26.8f), fam(40.2f)};
    c.onDecision(300, g, 2, 0, 160.8f);
    const int k = c.trackerFamily();
    CHECK(c.count() == 2 && k >= 0 && near(c.beat(k), 26.8) && c.beats(k) == 4 && !c.tatum(k) &&
              near(c.logWeight(k), -1.0),
          "joined with the tracker's: %d hypotheses, tracker %d", c.count(), k);
    // the hand-over with every slot full: a heavy proposal the candidates now list keeps its slot and weight, and back
    // again when they no longer list it
    {
        BarCycle e;
        e.setOn(true);
        BarCycle::Family x[] = {fam(40.2f), fam(33.5f), fam(30.1f), fam(26.8f)};
        x[3].tatum = true;
        e.onDecision(0, x, 4, 0, 32.0f);
        int s = -1;   // the proposal's slot (it enters before the rest)
        for (int h = 0; h < e.count(); h++)
            if (e.tatum(h)) s = h;
        CHECK(e.count() == 4 && s >= 0, "every slot full, one the proposal's (%d)", s);
        if (s < 0) return;
        BarCycleTest::setLw(e, s, -0.7f);
        x[3].tatum = false;
        e.onDecision(100, x, 4, 0, 32.0f);
        CHECK(e.count() == 4 && near(e.beat(s), 26.8) && !e.tatum(s) && near(e.logWeight(s), -0.7),
              "handed to the candidates' family: weight %g", (double)e.logWeight(s));
        x[3].tatum = true;
        e.onDecision(200, x, 4, 0, 32.0f);
        CHECK(e.count() == 4 && e.tatum(s) && near(e.logWeight(s), -0.7), "and back: weight %g", (double)e.logWeight(s));
    }
    // every slot full and in this decision, the tracker's family new and last, slot 3 being scored: the tracker's and
    // the proposal both enter, the chosen and the scored stay
    BarCycle d;
    d.setOn(true);
    const BarCycle::Family a[] = {fam(32.0f), fam(24.0f), fam(21.0f), fam(28.0f)};
    d.onDecision(0, a, 4, 0, 32.0f);
    BarCycleTest::setCur(d, 3);
    BarCycle::Family b[] = {fam(24.0f), fam(21.0f), fam(28.0f), fam(36.0f), fam(26.0f)};
    b[4].tatum = true;
    d.onDecision(100, b, 5, 3, 32.0f);
    int q = -1;
    for (int h = 0; h < d.count(); h++)
        if (d.tatum(h)) q = h;
    const int u = d.trackerFamily();
    CHECK(d.count() == 4 && u >= 0 && near(d.beat(u), 36.0) && q >= 0 && near(d.beat(q), 26.0) &&
              near(d.beat(3), 28.0) && d.chosen() == 0 && near(d.beat(0), 32.0),
          "both enter with every slot full: tracker %d, proposal %d", u, q);
}

// --- 4 ---
static void testFallback() {
    BarCycle c;
    c.setOn(true);
    const BarCycle::Family f[] = {fam(32.0f), fam(24.0f), fam(21.0f)};
    c.onDecision(0, f, 3, 1, 32.0f);
    for (int k = 0; k < 50; k++) c.onCycle(32 * (k + 1), 0.0f, 32.0f);
    CHECK(c.chosen() >= 0 && c.chosen() == c.trackerFamily() && near(c.beat(c.chosen()), 24.0),
          "no evidence: the tracker's family (%d)", c.chosen());
    // the tracker moves to family 2 (its beat within 4%, the same family): its slot is kept, and the choice follows it
    const BarCycle::Family g[] = {fam(32.0f), fam(24.0f), fam(21.5f)};
    const float lw0 = c.logWeight(0);
    c.onDecision(1700, g, 3, 2, 32.0f);
    CHECK(c.count() == 3 && c.trackerFamily() == 2 && near(c.beat(2), 21.5) && c.logWeight(0) == lw0,
          "matched within the family: %d slots, tracker %d", c.count(), c.trackerFamily());
    int k = 0;
    for (; k < 400 && c.chosen() != 2; k++) c.onCycle(1700 + 32 * (k + 1), 0.0f, 32.0f);
    CHECK(c.chosen() == 2 && k < 400, "the choice follows the tracker's family after %d reports", k);
    // off resets
    c.setOn(false);
    CHECK(c.count() == 0 && c.chosen() == -1 && !c.on(), "off: reset");
}

// --- 5 ---
static void testReturn() {
    BarCycle c;
    c.setOn(true);
    const BarCycle::Family f[] = {fam(32.0f), fam(24.0f)};
    c.onDecision(0, f, 2, 0, 100.0f);
    for (int k = 0; k < 30; k++) {   // A: the second family wins every round
        BarCycleTest::scored(c, 1, -0.5f);
        BarCycleTest::scored(c, 0, 0.0f);
        c.onCycle(100 * (k + 1), 0.0f, 100.0f);
    }
    CHECK(c.chosen() == 1, "A: the second family (%d)", c.chosen());
    int k = 0;
    for (; k < 30 && c.chosen() != 0; k++) {   // B: the first wins every round
        BarCycleTest::scored(c, 0, -0.5f);
        BarCycleTest::scored(c, 1, 0.0f);
        c.onCycle(3100 + 100 * k, 0.0f, 100.0f);
    }
    CHECK(c.chosen() == 0 && k <= 8, "the return after %d rounds", k);
}

// --- 6 ---
static void testPhase() {
    BarCycle c;
    c.setOn(true);
    const BarCycle::Family f[] = {fam(32.0f), fam(24.0f)};
    c.onDecision(100, f, 2, 0, 32.0f);   // both cycles start at frame 100 (Q4 1600)
    // the tracker's cycle started at frame 200 (back 0): the tracker's family snaps to 200 - 12 x 8 (its 16ths are 8
    // frames) = frame 104, offset -12 mod 16 = 4; the other family's 16ths are 6 frames: -100 / 6 = -16.67 -> -17 mod 16
    // = 15, its start unchanged
    c.onCycle(200, 0.0f, 32.0f);
    CHECK(BarCycleTest::startQ4(c, 0) == 104 * 16 && c.offset16(0) == 4, "the tracker's family: start %u, offset %d",
          (unsigned)BarCycleTest::startQ4(c, 0), c.offset16(0));
    CHECK(BarCycleTest::startQ4(c, 1) == 100 * 16 && c.offset16(1) == 15, "another family: start %u, offset %d",
          (unsigned)BarCycleTest::startQ4(c, 1), c.offset16(1));
    // due: the bar (128 frames from 104) ends at 232; scored from 237; the other (96 from 100) at 201
    CHECK(c.due(200) == -1 && c.due(201) == 1, "due at the other's end + LATE: %d %d", c.due(200), c.due(201));
    BarCycleTest::setStart(c, 1, 300 * 16);
    CHECK(c.due(236) == -1 && c.due(237) == 0, "due at the tracker family's end + LATE");
}

// --- 7: the prequential score through PatternLockSignal ---
// One hypothesis (beat 32: a 128-frame bar) entering at frame `start`; candidates p at frame 10 of every bar before it
// (the epochs) and at `hitInCycle` of the scored bar. Returns the loss (from the log-weight's fall) and the frames the
// spread took; checks each frame's bins against the READS budget.
static double scoreOne(float p, int hitInCycle, int& frames, int& maxStep, int& lockEpochs) {
    PatternLockSignal pl;
    pl.setVariant(PatternLockSignal::K_SOFT);
    pl.setBarCycle(true);
    float a[PatternLockSignal::MAX_BINS], b[PatternLockSignal::MAX_BINS];
    const uint32_t start = 256;   // two epochs before it: frames 0 and 128
    frames = 0;
    maxStep = 0;
    float lw0 = 0.0f;
    lockEpochs = -1;
    for (uint32_t f = 0; f < 600; f++) {
        pl.onFrame(f);
        const bool hit = f < start ? f % 128 == 10 : (f < start + 128 && (int)(f - start) == hitInCycle);
        if (hit) pl.onCandidate(f, p);
        if (f == start) {
            const BarCycle::Family fm[] = {fam(32.0f)};
            pl.onBarDecision(f, fm, 1, 0, 32.0f);
            lw0 = pl.barCycle().logWeight(0);
            lockEpochs = BarCycleTest::lastEpochs(pl);
        }
        if (f > start) {
            const int bin0 = BarCycleTest::bin(pl);
            const bool b0 = BarCycleTest::passB(pl);
            const bool was = pl.barCycle().scoring() >= 0;
            pl.barStep(f, a, b);
            const bool now = pl.barCycle().scoring() >= 0;
            if (was || now) frames++;
            const int bin1 = BarCycleTest::bin(pl);
            if (now && b0 == BarCycleTest::passB(pl) && bin1 - bin0 > maxStep) maxStep = bin1 - bin0;
            if (was && !now) {
                if (BarCycleTest::lastEpochs(pl) != lockEpochs) lockEpochs = -2;
                return (lw0 - pl.barCycle().logWeight(0)) / BarCycle::ETA;
            }
        }
    }
    return 1e9;
}

static void testScore() {
    const double unitHalf = 1.0 / 256.0;   // an empty bin's forecast: half the fold's mean, 1/128 x 1/2, for x = 1
    for (int pi = 0; pi < 2; pi++) {
        const float p = pi == 0 ? 1.0f : 0.5f;
        const double x = pi == 0 ? 1.0 : 128.0 / 255.0;   // p as the signal stores it
        int frames = 0, maxStep = 0, le = 0;
        double loss = scoreOne(p, 10, frames, maxStep, le);
        double want = -x * x + 127.0 * (x * unitHalf) * (x * unitHalf);
        CHECK(near(loss, want, 2e-5), "p %g, the hit repeated: loss %.7f, want %.7f", (double)p, loss, want);
        // E = 2: READS / 3 bins a frame over the 128 bins, two passes
        const int per = BarCycle::READS / 3, wantFrames = 2 * ((128 + per - 1) / per);
        CHECK(frames == wantFrames && maxStep <= per && le != -2, "the spread: %d frames (want %d), %d bins a frame",
              frames, wantFrames, maxStep);
        loss = scoreOne(p, 50, frames, maxStep, le);
        want = x * x - 2.0 * (x * unitHalf) * x + 127.0 * (x * unitHalf) * (x * unitHalf);
        CHECK(near(loss, want, 2e-5), "p %g, the hit moved: loss %.7f, want %.7f", (double)p, loss, want);
    }
}

// --- 8: the output ---
static void testOutput() {
    PatternLockSignal pl;
    pl.setVariant(PatternLockSignal::K_SOFT);
    CHECK(pl.softBarF(48.0f) == 96.0f, "off: today's bar");
    pl.setBarCycle(true);
    pl.onFrame(0);
    const BarCycle::Family f24[] = {fam(24.0f)};
    pl.onBarDecision(0, f24, 1, 0, 48.0f);
    CHECK(pl.softBarF(48.0f) == 96.0f && pl.softBarF(47.0f) == 94.0f, "the tracker's family: today's exact bar (%g)",
          (double)pl.softBarF(47.0f));
    CHECK(pl.softBarF(192.0f) == 96.0f && pl.softBarF(30.0f) == 96.0f, "another bar: the hypothesis's (%g, %g)",
          (double)pl.softBarF(192.0f), (double)pl.softBarF(30.0f));

    // K_soft over a 192-frame cycle on a 96-frame bar with hits at 5 and 53: tiled, bins 5, 53, 101, 149
    PatternLockSignal q;
    q.setVariant(PatternLockSignal::K_SOFT);
    q.setBarCycle(true);
    float a[PatternLockSignal::MAX_BINS], b[PatternLockSignal::MAX_BINS];
    bool decided = false;
    for (uint32_t fr = 0; fr <= 960; fr++) {
        q.onFrame(fr);
        if (fr >= 2 && (fr - 2) % 96 == 5) q.onCandidate(fr - 2, 0.9f);
        if (fr >= 2 && (fr - 2) % 96 == 53) q.onCandidate(fr - 2, 0.9f);
        if (!decided) {
            q.onBarDecision(fr, f24, 1, 0, 192.0f);
            decided = true;
        }
        if (fr % 192 == 0 && fr > 0) q.onCycle(fr, 0.0f, 192.0f, a, b);
    }
    std::vector<int> v;
    for (int j = 0; j < q.len(); j++)
        if (q.predicted(j)) v.push_back(j);
    std::string s;
    for (int j : v) s += std::to_string(j) + " ";
    CHECK(q.len() == 192 && q.lastMultiple() == 0 && v == std::vector<int>({5, 53, 101, 149}),
          "the tiled bar: %d bins, x%d, predicted %s", q.len(), q.lastMultiple(), s.c_str());
}

int main() {
    testFamilies();
    testBars();
    testWeights();
    testHeld();
    testTrackerSlot();
    testProposal();
    testFallback();
    testReturn();
    testPhase();
    testScore();
    testOutput();
    std::printf("sizeof(BarCycle) = %zu\n", sizeof(BarCycle));
    if (failures) {
        std::printf("%d check(s) FAILED\n", failures);
        return 1;
    }
    std::printf("bar cycle: all checks passed\n");
    return 0;
}
