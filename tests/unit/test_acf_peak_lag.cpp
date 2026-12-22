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
 * Compile and run (CI: pr-validation.yml, the tracker harness job):
 *   g++ -std=c++17 -O2 -I blinky-things tests/unit/test_acf_peak_lag.cpp -o build/test_acf_peak_lag
 *   build/test_acf_peak_lag
 */
#include <cmath>
#include <cstdio>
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
    const AcfRefDecision d = acfReferenceDecision(src, counts, prm);
    if (mult) *mult = d.multiplier;
    return d.valid ? d.period : -1;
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
