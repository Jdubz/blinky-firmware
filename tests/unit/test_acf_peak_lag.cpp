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
    std::printf("beat lag: sharp %d (rounded vertex %d), smeared %d (%d), 21.4 %d (%d), on the grid %d\n", sharp,
                sharpOld, wide, wideOld, odd, oddOld, onGrid);
    if (g_failed) { std::printf("%d FAILED\n", g_failed); return 1; }
    std::printf("all passed\n");
    return 0;
}
