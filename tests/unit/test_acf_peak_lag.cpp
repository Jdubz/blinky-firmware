/**
 * The tempo ACF's beat-peak lag (coupled-rhythm plan 11; tests/tracker/acf_reference.h, the batch copy of
 * AudioTracker's pass 1 that the --acf-trace gate holds the firmware to) — native C++, L1 known answer.
 *
 * Pass 1 scans lags on a step-2 grid. Until 2026-12-07 a peak's lag was the vertex of the parabola through its three
 * grid samples, rounded. On a narrow peak that vertex sits too close to the middle sample, so a 29.3-frame beat came
 * out at 30. Pass 2 folds each candidate at its integer period, and a fold at 30 drifts 0.7 frame a beat, which on a
 * sharp source cost the beat its contrast (A4's breakbeat then went to 1.5 beats with the per-frame source 2).
 *
 *   1. A sharp pulse train (one-frame attack, fast decay) at 29.3 frames: the decision's period is 29.
 *      Wrong variant (exactPeakLag = false, the rounded vertex): 30. It must fail the check.
 *   2. The same train smeared (decay 0.9 a frame, a wide ACF peak): 29 both ways, so the variant differs only where the
 *      parabola is biased.
 *   3. A sharp train at 21.4 frames (the peak beside an odd lag): 21; the rounded vertex gives 22.
 *   4. A pulse train at exactly 30 frames: 30 (the exact peak never moves a peak already on the grid).
 *   5. Two syncopation-derived bars within 10% of each other (one source): the one with the higher ACF stays. An 88-frame
 *      bar with hits at 21 and 55 (beat peaks at 34 and 54) and a ghost at 59: the 34-frame peak's bar is 4 x 23 = 92
 *      (ACF from the ghost only), the 54-frame peak's 4 x 22 = 88 (the bar). The decision is the 88-frame bar.
 *      Wrong variant (strongerDerivedBar = false, the first one stays): 92 hides 88. It must fail the check.
 *      The case behind it: dnb-liquid-jungle under the exact lag, whose 1.5-beat peak moved 33 -> 34.
 *
 *   6. The falling flank below lag 20 (2026-12-21). A smeared pulse train at 18.4 frames (decay 0.8): its ACF falls
 *      from the 18-frame peak through lags 19..22, so no lag in 19..21 is a local maximum. Pass 1's beat peaks must
 *      hold none there, and must hold the train's own peak near 37.
 *      Wrong variant (seedBelowMinLag = false, the detector starts from zeros): lag 20 "rose" from 0 and enters as a
 *      beat peak. It must fail the check.
 *
 *   7. A breakbeat bar (kicks on 16ths 0, 6, 10, snares 4, 12, 8th hats), onsets at fractional
 *      frames (2026-12-22, plan 9 "The bar candidates' own evidence"). Its 1.5- and 2.5-beat ACF peaks are strong and its
 *      true beat weak; the bar repeats exactly. At 127 BPM (bar 118.1) the bar candidate sits at its own ACF peak
 *      (117..119, strength >= 0.85: the family's, here the bar's) and the decision is in the beat's family.
 *      Wrong variant (barOwnPeak = false: an ordinary xm candidate carries its parent's strength at the nominal lag, 120,
 *      and suppresses a derived bar): no candidate at the bar's peak, and the decision is 1.5 beats. It must fail.
 *      The sweep over tempos is printed, not asserted (the family at 11 of 16 tempos, as before 4).
 *
 *   8. A sharp impulse train at 29.3 frames (128 BPM; one-frame pulses, as the rhythm oracle feeds every source). A beat
 *      peak's levels (x1..x4) share one strength, the family's best: the decision is in the beat's family.
 *      Wrong variant (familyStrength = false: each level its own-peak ACF): x3 wins, its lag 88 sitting on 87.9 while
 *      the beat's 29 splits its peak with 30 (the quantization bias CI's oracle test found). It must fail the check.
 *
 *   9. An isochronous kick train (one-frame attack, decay 0.3) at 120-180 BPM by 2, onsets at fractional frames. Every
 *      level of the beat folds to the same shape, so pass 2 must choose x1 (since 2026-12-22 the nested-period test
 *      refuses every multiplied level: its sub-periods are alike; before, sqrt(m)): pass 2 folds each
 *      candidate at its fractional period (the decision's refinement), and x1 wins at 24 or more of 31 tempos, x3 never.
 *      Wrong variant (fractionalPass2 = false: the integer period, whose epochs drift by the fraction, so a 29.3-frame
 *      beat folded at 29 loses its contrast while x3 at 88 keeps it): x1 at 21 or fewer. It must fail the check.
 *
 *  10. Beats that differ (2026-12-22, plan 9 "The nested-period test"): kicks on every beat at heights 1, 0.5, 1, 0.5
 *      and a hit a 16th after beat 2 (0.6), onsets at fractional frames, 120-180 BPM by 2: the music repeats every bar
 *      and its beats are unlike. A bar level (x2 or x4) at 90% or more of the 31 tempos.
 *      Wrong variants: nestedTest = false (the sqrt(multiplier) penalty on the raw variance, the FRAC build): 50% or
 *      fewer; priorBestBeat = false (the tempo prior at the candidate's parent's lag, so a bar generated as x2 of the
 *      2-beat peak is weighed as a 64 BPM beat): under 90%; nestedSmooth = false (sub-periods unsmoothed, so a frame of
 *      onset jitter between epochs swamps the difference): under 90%. Each must fail the check.
 *
 *  11. The nested test's own mutants on case 9's isochronous sweep, where x1 must stay at 24 or more and x3 never:
 *      nestedEnvelope = false (no timing allowance, so onset quantization counts as structure) and nestedAcceptAll
 *      (every candidate accepted: no test, no sqrt(multiplier)) must each fail that check.
 *  12. The nested test's null (NestedPeriod::byDivisor alone): an isochronous impulse train at 29.3 frames, each hit
 *      dropped at random (20 % and 40 %), cut into q = 2, 3, 4 classes at 5 and 7 epochs, 1000 seeds a cell: the test
 *      shows a period more than its sub-period on <= 0.3 % of each cell (3 sigma one-sided is 0.13 %; the design
 *      simulation measured <= 0.23 %). Mutant: minEpochs = 2 at 2 and 3 epochs, the form before MIN_EPOCHS, must
 *      exceed 0.5 % in some cell.
 *
 * Compile and run (CI: pr-validation.yml, the tracker harness job):
 *   g++ -std=c++17 -O2 -I blinky-things tests/unit/test_acf_peak_lag.cpp -o build/test_acf_peak_lag
 *   build/test_acf_peak_lag
 */
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "../tracker/acf_reference.h"

static int g_failed = 0;
#define EXPECT(cond, ...) do { if (!(cond)) { g_failed++; std::printf("  FAIL %s:%d ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static constexpr int N = 792;   // AudioTracker's source buffers (12.7 s at 62.5 Hz)

// Pulses at k * period (+ 0.4, so no onset is an exact integer), each a one-frame attack with a per-frame decay,
// mean-subtracted as AudioTracker's snapshot is. Rhythm source 2 (the level); sources 0 and 1 are silent.
static int decide(float period, float decay, bool exact) {
    std::vector<float> lvl(N, 0.0f), zero(N, 0.0f);
    for (float t = 0.4f; t < N; t += period) {
        float v = 1.0f;
        for (int i = static_cast<int>(t); i < N && v > 1e-4f; i++, v *= decay) lvl[i] += v;
    }
    double mean = 0.0;
    for (float x : lvl) mean += x;
    mean /= N;
    for (float& x : lvl) x -= static_cast<float>(mean);
    const float* src[3] = { zero.data(), zero.data(), lvl.data() };
    const int counts[3] = { N, N, N };
    AcfRefParams prm{0.2f, 1.0f, 0.8f};   // AudioTracker's defaults (plpDecayRate, syncopatedCandidateScale, tempoPriorWidth)
    prm.exactPeakLag = exact;
    // The rounded-vertex variant is read as it was written (2026-12-07), before the bar candidates took their own ACF
    // peak: since then a x2 candidate finds the true double beat (58.6) even from a beat peak rounded to 30, so the
    // variant alone no longer misses the beat. Each named variant isolates its own mechanism. Likewise the nested-period
    // test (2026-12-22): it scores an explained bar at its sub-period, the bar's fractional period over q, which lands
    // on the beat from a rounded vertex too; so the variant runs with the sqrt(m) scoring it was written against.
    if (!exact) { prm.barOwnPeak = false; prm.nestedTest = false; prm.priorBestBeat = false; }
    const AcfRefDecision d = acfReferenceDecision(src, counts, prm);
    if (!d.valid) return -1;
    return d.period / d.multiplier;
}

// Case 6: pass 1's beat peaks for a pulse train (as decide()); returns the decision with its peak list.
static AcfRefDecision peaks(float period, float decay, bool seed) {
    std::vector<float> lvl(N, 0.0f), zero(N, 0.0f);
    for (float t = 0.4f; t < N; t += period) {
        float v = 1.0f;
        for (int i = static_cast<int>(t); i < N && v > 1e-4f; i++, v *= decay) lvl[i] += v;
    }
    double mean = 0.0;
    for (float x : lvl) mean += x;
    mean /= N;
    for (float& x : lvl) x -= static_cast<float>(mean);
    const float* src[3] = { zero.data(), zero.data(), lvl.data() };
    const int counts[3] = { N, N, N };
    AcfRefParams prm{0.2f, 1.0f, 0.8f};
    prm.seedBelowMinLag = seed;
    return acfReferenceDecision(src, counts, prm);
}
static bool hasPeakIn(const AcfRefDecision& d, int lo, int hi) {
    for (int k = 0; k < 5; k++) if (d.beatPeakLag[k] >= lo && d.beatPeakLag[k] <= hi && d.beatPeakStrength[k] > 0.0f) return true;
    return false;
}

// Case 5: hits at `hits` (frame offsets in a `bar`-frame bar, weights `w`), one-frame attack, decay 0.3. Returns the
// decision's period (its multiplier in *mult). 88 can only come from a derived bar here (34k and 54k miss it).
static int decideBar(int bar, const std::vector<float>& hits, const std::vector<float>& w, bool stronger, int* mult) {
    std::vector<float> lvl(N, 0.0f), zero(N, 0.0f);
    for (int b0 = 0; b0 < N; b0 += bar)
        for (size_t h = 0; h < hits.size(); h++) {
            float v = w[h];
            for (int i = b0 + static_cast<int>(hits[h]); i < N && v > 1e-4f; i++, v *= 0.3f) lvl[i] += v;
        }
    double mean = 0.0;
    for (float x : lvl) mean += x;
    mean /= N;
    for (float& x : lvl) x -= static_cast<float>(mean);
    const float* src[3] = { zero.data(), zero.data(), lvl.data() };
    const int counts[3] = { N, N, N };
    AcfRefParams prm{0.2f, 1.0f, 0.8f};
    prm.strongerDerivedBar = stronger;
    if (!stronger) prm.barOwnPeak = false;   // the first-stays variant as written (plan 11), before the bars' own peaks
    const AcfRefDecision d = acfReferenceDecision(src, counts, prm);
    if (mult) *mult = d.multiplier;
    return d.valid ? d.period : -1;
}

// Case 7: a breakbeat bar (kicks on 16ths 0, 6, 10; snares 4, 12; 8th hats at a third of the weight) at `bpm`, one-frame
// attack, decay 0.3, onsets at their fractional frames (+0.4). Returns the decision's period over the beat (0: none).
static AcfRefDecision breakbeat(float bpm, bool own) {
    const float beat = 62.5f * 60.0f / bpm, s16 = beat / 4.0f;
    std::vector<float> lvl(N, 0.0f), zero(N, 0.0f);
    const int kick[] = {0, 6, 10}, snare[] = {4, 12};
    for (float b0 = 0.4f; b0 < N; b0 += 4.0f * beat) {
        auto hit = [&](float t, float w) { float v = w; for (int i = static_cast<int>(t); i < N && v > 1e-4f; i++, v *= 0.3f) lvl[i] += v; };
        for (int k : kick) hit(b0 + k * s16, 1.0f);
        for (int k : snare) hit(b0 + k * s16, 0.8f);
        for (int k = 0; k < 16; k += 2) hit(b0 + k * s16, 0.3f);
    }
    double mean = 0.0;
    for (float x : lvl) mean += x;
    mean /= N;
    for (float& x : lvl) x -= static_cast<float>(mean);
    const float* src[3] = { zero.data(), zero.data(), lvl.data() };
    const int counts[3] = { N, N, N };
    AcfRefParams prm{0.2f, 1.0f, 0.8f};
    prm.barOwnPeak = own;
    return acfReferenceDecision(src, counts, prm);
}
static float ratio(const AcfRefDecision& d, float bpm) { return d.valid ? d.period / (62.5f * 60.0f / bpm) : 0.0f; }
static int candidateIn(const AcfRefDecision& d, int lo, int hi) {
    for (int c = 0; c < d.numCandidates; c++) if (d.candPeriod[c] >= lo && d.candPeriod[c] <= hi) return c;
    return -1;
}
// Case 8: a sharp impulse train (one-frame pulses, the next frame at half) at `period` frames, as the rhythm oracle
// feeds every source. Returns the decision's period over the period.
static float impulseRatio(float period, bool family) {
    std::vector<float> lvl(N, 0.0f), zero(N, 0.0f);
    for (float t = 0.4f; t < N; t += period) {
        const int i = static_cast<int>(t);
        lvl[i] += 1.0f;
        if (i + 1 < N) lvl[i + 1] += 0.5f;
    }
    double mean = 0.0;
    for (float x : lvl) mean += x;
    mean /= N;
    for (float& x : lvl) x -= static_cast<float>(mean);
    const float* src[3] = { lvl.data(), lvl.data(), lvl.data() };
    const int counts[3] = { N, N, N };
    AcfRefParams prm{0.2f, 1.0f, 0.8f};
    prm.familyStrength = family;
    // The per-level variant is read with the sqrt(multiplier) penalty it was written against (2026-12-22): the nested-
    // period test alone refuses x3 on an impulse train, so each named variant isolates its own mechanism.
    if (!family) { prm.nestedTest = false; prm.priorBestBeat = false; }
    const AcfRefDecision d = acfReferenceDecision(src, counts, prm);
    return d.valid ? d.period / period : 0.0f;
}
// Case 9: kicks on every beat (one-frame attack, decay 0.3), onsets at fractional frames, at `bpm`. Returns the
// decision's period over the beat.
static float pulseRatio(float bpm, const AcfRefParams& prm);
static float pulseRatio(float bpm, bool fractional) {
    AcfRefParams prm{0.2f, 1.0f, 0.8f};
    prm.fractionalPass2 = fractional;
    if (!fractional) { prm.nestedTest = false; prm.priorBestBeat = false; }   // the integer-fold variant as written
    return pulseRatio(bpm, prm);
}
static float pulseRatio(float bpm, const AcfRefParams& prm) {
    const float beat = 62.5f * 60.0f / bpm;
    std::vector<float> lvl(N, 0.0f), zero(N, 0.0f);
    for (float t = 0.4f; t < N; t += beat) {
        float v = 1.0f;
        for (int i = static_cast<int>(t); i < N && v > 1e-4f; i++, v *= 0.3f) lvl[i] += v;
    }
    double mean = 0.0;
    for (float x : lvl) mean += x;
    mean /= N;
    for (float& x : lvl) x -= static_cast<float>(mean);
    const float* src[3] = { lvl.data(), lvl.data(), lvl.data() };
    const int counts[3] = { N, N, N };
    const AcfRefDecision d = acfReferenceDecision(src, counts, prm);
    return d.valid ? d.period / beat : 0.0f;
}
// Case 10: kicks on every beat at 1, 0.5, 1, 0.5 and a hit a 16th after beat 2 (0.6), decay 0.3, onsets at fractional
// frames, at `bpm`. Returns the decision's period over the beat.
static float unlikeRatio(float bpm, bool nested, bool bestBeat = true, bool smooth = true) {
    const float beat = 62.5f * 60.0f / bpm;
    std::vector<float> lvl(N, 0.0f);
    auto hit = [&](float t, float w) { float v = w; for (int i = static_cast<int>(t); i < N && v > 1e-4f; i++, v *= 0.3f) lvl[i] += v; };
    for (float b0 = 0.4f; b0 < N; b0 += 4.0f * beat) {
        for (int k = 0; k < 4; k++) hit(b0 + k * beat, k % 2 ? 0.5f : 1.0f);
        hit(b0 + 1.25f * beat, 0.6f);
    }
    double mean = 0.0;
    for (float x : lvl) mean += x;
    mean /= N;
    for (float& x : lvl) x -= static_cast<float>(mean);
    const float* src[3] = { lvl.data(), lvl.data(), lvl.data() };
    const int counts[3] = { N, N, N };
    AcfRefParams prm{0.2f, 1.0f, 0.8f};
    prm.nestedTest = nested;
    prm.priorBestBeat = nested && bestBeat;   // the sqrt(multiplier) variant as the FRAC build had it
    prm.nestedSmooth = smooth;
    const AcfRefDecision d = acfReferenceDecision(src, counts, prm);
    return d.valid ? d.period / beat : 0.0f;
}
struct Sweep { int x1 = 0, x3 = 0, n = 0; };
static Sweep pulseSweep(const AcfRefParams& prm) {
    Sweep w;
    for (float bpm = 120.0f; bpm <= 180.0f; bpm += 2.0f) {
        const float r = pulseRatio(bpm, prm);
        w.x1 += std::fabs(r - 1.0f) <= 0.04f; w.x3 += std::fabs(r / 3.0f - 1.0f) <= 0.04f; w.n++;
    }
    return w;
}
// Case 12: the share of null trials (an isochronous train, hits dropped at random) the nested test calls more than the
// sub-period, for q classes over `epochs` epochs.
static float nullShowsMore(int q, int epochs, float drop, int minEpochs) {
    const float beat = 29.3f, periodF = q * beat;
    const int period = static_cast<int>(periodF + 0.5f);
    const int count = static_cast<int>(epochs * periodF) + NestedPeriod::QUANT + NestedPeriod::BOX + 1;
    static float sum[400];
    int shows = 0, n = 0;
    for (int seed = 0; seed < 1000; seed++) {
        std::mt19937 g(static_cast<unsigned>(seed));
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        std::vector<float> x(count, 0.0f);
        for (float t = u(g) * beat; t < count; t += beat) {
            if (u(g) < drop) continue;
            const int i = static_cast<int>(t);
            const float shape[3] = {1.0f, 0.4f, 0.15f};
            for (int k = 0; k < 3 && i + k < count; k++) x[i + k] += shape[k];
        }
        const NestedPeriod::Verdict v = NestedPeriod::byDivisor(x.data(), count, period, periodF, q, sum, 400,
                                                                NestedPeriod::QUANT, NestedPeriod::BOX, minEpochs);
        n++;
        shows += NestedPeriod::showsMore(v);
    }
    return static_cast<float>(shows) / static_cast<float>(n);
}

static bool inFamily(float ratio) {
    for (float m : {1.0f, 2.0f, 4.0f}) if (std::fabs(ratio / m - 1.0f) <= 0.04f) return true;
    return false;
}

int main() {
    const int sharp = decide(29.3f, 0.3f, true), sharpOld = decide(29.3f, 0.3f, false);
    EXPECT(sharp == 29, "sharp 29.3-frame train: beat lag %d, want 29", sharp);
    EXPECT(sharpOld != 29, "the wrong variant (rounded vertex) must miss 29 on the sharp train: got %d", sharpOld);
    const int wide = decide(29.3f, 0.9f, true), wideOld = decide(29.3f, 0.9f, false);
    EXPECT(wide == 29 && wideOld == 29, "smeared 29.3-frame train: beat lags %d and %d, want 29 both", wide, wideOld);
    const int odd = decide(21.4f, 0.3f, true), oddOld = decide(21.4f, 0.3f, false);
    EXPECT(odd == 21 && oddOld != 21, "sharp 21.4-frame train: beat lag %d (rounded vertex %d), want 21 (the variant: not 21)", odd, oddOld);
    const int onGrid = decide(30.0f, 0.3f, true);
    EXPECT(onGrid == 30, "30-frame train: beat lag %d, want 30", onGrid);
    int der = 0, derOld = 0;
    const std::vector<float> hits{21.0f, 55.0f, 59.0f}, w{1.0f, 1.0f, 0.3f};
    const int bar = decideBar(88, hits, w, true, &der), barOld = decideBar(88, hits, w, false, &derOld);
    EXPECT(bar == 88, "88-frame bar, derived bars 92 and 88: decision %d (x%d), want the 88 bar", bar, der);
    EXPECT(barOld != 88, "the wrong variant (the first derived bar stays) must miss 88: got %d", barOld);
    const AcfRefDecision fl = peaks(18.4f, 0.8f, true), flOld = peaks(18.4f, 0.8f, false);
    EXPECT(!hasPeakIn(fl, 19, 21), "18.4-frame smeared train: a beat peak at 19..21 (the flank of the 18-frame peak)");
    EXPECT(hasPeakIn(fl, 36, 38), "18.4-frame smeared train: no beat peak at 36..38 (its own second peak)");
    EXPECT(hasPeakIn(flOld, 19, 21), "the wrong variant (detector from zeros) must report the lag-20 flank peak");
    // Case 7: the breakbeat at 127 BPM (bar 118.1 frames). The bar candidate sits at its own ACF peak, 117..119, with
    // that peak's strength, and the decision is the bar; the wrong variant (barOwnPeak = false) has its bar at the
    // nominal 4 x 30 = 120 with the beat peak's strength, and decides 1.5 beats.
    const AcfRefDecision bb = breakbeat(127.0f, true), bbOld = breakbeat(127.0f, false);
    const int cb = candidateIn(bb, 117, 119), cbOld = candidateIn(bbOld, 117, 119);
    EXPECT(cb >= 0 && bb.candMult[cb] == 4 && bb.candStrength[cb] >= 0.85f,
           "breakbeat 127 BPM: no x4 candidate at 117..119 with strength >= 0.85 (index %d)", cb);
    EXPECT(inFamily(ratio(bb, 127.0f)), "breakbeat 127 BPM: decision x%.2f, want the beat's family", ratio(bb, 127.0f));
    EXPECT(cbOld < 0, "the wrong variant must have no candidate at the bar's own peak 117..119");
    EXPECT(std::fabs(ratio(bbOld, 127.0f) / 1.5f - 1.0f) <= 0.04f, "the wrong variant must decide 1.5 beats: x%.2f", ratio(bbOld, 127.0f));
    // Reported, not asserted: the same over 120-180 BPM. Not every tempo reaches the family: pass 2 still scores the
    // 1.5-beat peak as a beat (no multiplier penalty), and the beat's family competes with it on strength alone.
    int fam = 0, famOld = 0, n7 = 0;
    std::printf("breakbeat period / beat, own peak (as before):");
    for (float bpm = 120.0f; bpm <= 180.0f; bpm += 4.0f) {
        const float r = ratio(breakbeat(bpm, true), bpm), rOld = ratio(breakbeat(bpm, false), bpm);
        fam += inFamily(r); famOld += inFamily(rOld); n7++;
        std::printf(" %.0f:%.2f(%.2f)", bpm, r, rOld);
    }
    std::printf("; in the family %d (%d) of %d\n", fam, famOld, n7);
    // Case 8: a sharp impulse train at 29.3 frames (128 BPM). The beat's levels share one strength, and the decision is
    // in the family; the wrong variant (familyStrength = false: each level its own-peak ACF) takes x3, whose lag 88 sits
    // on 87.9 while the beat's 29 splits its peak with 30.
    const float imp = impulseRatio(29.3f, true), impOld = impulseRatio(29.3f, false);
    EXPECT(inFamily(imp), "impulse train 29.3: decision x%.2f, want the beat's family", imp);
    EXPECT(std::fabs(impOld / 3.0f - 1.0f) <= 0.04f, "the wrong variant (per-level strength) must take x3: x%.2f", impOld);
    std::printf("impulse train 29.3: x%.2f (per-level strength x%.2f)\n", imp, impOld);
    // Case 9: an isochronous kick train, 120-180 BPM by 2. Every level folds to the same shape, so pass 2's sqrt(m)
    // penalty must choose x1: at 24 or more of the 31 tempos, and never x3. The wrong variant (fractionalPass2 =
    // false: each candidate folded at its integer period) must choose x1 at 21 or fewer.
    int x1 = 0, x1Old = 0, x3 = 0, n9 = 0;
    for (float bpm = 120.0f; bpm <= 180.0f; bpm += 2.0f) {
        const float r = pulseRatio(bpm, true), rOld = pulseRatio(bpm, false);
        x1 += std::fabs(r - 1.0f) <= 0.04f; x1Old += std::fabs(rOld - 1.0f) <= 0.04f;
        x3 += std::fabs(r / 3.0f - 1.0f) <= 0.04f; n9++;
    }
    EXPECT(x1 >= 24 && x3 == 0, "kick train: x1 at %d of %d tempos (want >= 24), x3 at %d (want 0)", x1, n9, x3);
    EXPECT(x1Old <= 21, "the wrong variant (integer-period fold) must choose x1 at 21 or fewer: %d", x1Old);
    std::printf("kick train: x1 at %d of %d tempos (integer-period fold %d)\n", x1, n9, x1Old);
    // Case 10: beats that differ, 120-180 BPM by 2: a bar level (x2 or x4) at >= 90% of tempos; the sqrt(multiplier)
    // variant (nestedTest = false) at <= 50%.
    int bars = 0, barsOld = 0, barsLabel = 0, barsRaw = 0, n10 = 0;
    std::printf("unlike beats period / beat (sqrt(m)):");
    for (float bpm = 120.0f; bpm <= 180.0f; bpm += 2.0f) {
        const float r = unlikeRatio(bpm, true), rOld = unlikeRatio(bpm, false);
        auto isBar = [](float q) { return std::fabs(q / 2.0f - 1.0f) <= 0.04f || std::fabs(q / 4.0f - 1.0f) <= 0.04f; };
        bars += isBar(r); barsOld += isBar(rOld); barsLabel += isBar(unlikeRatio(bpm, true, false));
        barsRaw += isBar(unlikeRatio(bpm, true, true, false)); n10++;
        std::printf(" %.0f:%.2f(%.2f)", bpm, r, rOld);
    }
    std::printf("; a bar level at %d (%d) of %d; the parent's-lag prior %d; unsmoothed %d\n", bars, barsOld, n10, barsLabel, barsRaw);
    EXPECT(bars * 10 >= n10 * 9, "unlike beats: a bar level at %d of %d tempos, want >= 90%%", bars, n10);
    EXPECT(barsOld * 2 <= n10, "the wrong variant (sqrt(multiplier)) must take a bar level at <= 50%%: %d of %d", barsOld, n10);
    EXPECT(barsLabel * 10 < n10 * 9, "the wrong variant (the prior at the parent's lag) must miss 90%%: %d of %d", barsLabel, n10);
    EXPECT(barsRaw * 10 < n10 * 9, "the mutant (no smoothing) must miss 90%%: %d of %d", barsRaw, n10);
    // Case 11: the nested test's mutants on case 9's sweep must fail its check (x1 >= 24, x3 never).
    AcfRefParams noBox{0.2f, 1.0f, 0.8f}, all{0.2f, 1.0f, 0.8f};
    noBox.nestedEnvelope = false;
    all.nestedAcceptAll = true;
    const Sweep sb = pulseSweep(noBox), sa = pulseSweep(all);
    EXPECT(!(sb.x1 >= 24 && sb.x3 == 0), "the no-envelope mutant must fail the kick-train check: x1 %d, x3 %d", sb.x1, sb.x3);
    EXPECT(!(sa.x1 >= 24 && sa.x3 == 0), "the accept-all mutant must fail the kick-train check: x1 %d, x3 %d", sa.x1, sa.x3);
    std::printf("kick train mutants: no envelope x1 %d x3 %d; accept all x1 %d x3 %d (of %d)\n", sb.x1, sb.x3, sa.x1, sa.x3, sb.n);

    // Case 12: the nested test's null.
    float worst = 0.0f, worstMutant = 0.0f;
    std::printf("nested null (shows more, %% of 1000):");
    for (int q : {2, 3, 4})
        for (float drop : {0.2f, 0.4f}) {
            for (int e : {5, 7}) {
                const float r = nullShowsMore(q, e, drop, NestedPeriod::MIN_EPOCHS);
                worst = r > worst ? r : worst;
                std::printf(" q%d/%.0f%%/E%d %.1f", q, drop * 100.0f, e, r * 100.0f);
            }
            for (int e : {2, 3}) {
                const float r = nullShowsMore(q, e, drop, 2);
                worstMutant = r > worstMutant ? r : worstMutant;
            }
        }
    std::printf("; worst %.2f%%, the 2-epoch mutant at 2-3 epochs %.2f%%\n", worst * 100.0f, worstMutant * 100.0f);
    EXPECT(worst <= 0.003f, "the nested test's null: shows more on %.2f%% of a cell, want <= 0.3%%", worst * 100.0f);
    EXPECT(worstMutant > 0.005f, "the 2-epoch mutant must exceed 0.5%% somewhere: worst %.2f%%", worstMutant * 100.0f);
    std::printf("flank train peaks:");
    for (int k = 0; k < 5; k++) std::printf(" %d(%.2f)", fl.beatPeakLag[k], fl.beatPeakStrength[k]);
    std::printf("; from zeros:");
    for (int k = 0; k < 5; k++) std::printf(" %d(%.2f)", flOld.beatPeakLag[k], flOld.beatPeakStrength[k]);
    std::printf("\n");
    std::printf("derived bars: %d (x%d), the first-stays variant %d (x%d)\n", bar, der, barOld, derOld);
    std::printf("beat lag: sharp %d (rounded vertex %d), smeared %d (%d), 21.4 %d (%d), on the grid %d\n", sharp,
                sharpOld, wide, wideOld, odd, oddOld, onGrid);
    if (g_failed) { std::printf("%d FAILED\n", g_failed); return 1; }
    std::printf("all passed\n");
    return 0;
}
