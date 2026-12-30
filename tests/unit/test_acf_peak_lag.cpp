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
 *   3. A sharp train at 21.4 frames (the peak beside an odd lag): pass 1's beat peak is at 21; the rounded vertex gives
 *      22. The peak, not the decision: the train repeats exactly at 5 beats (107), which case 13 offers and pass 2 may choose.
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
 *      level of the beat folds to the same shape, so pass 2's sqrt(m) penalty must choose x1: pass 2 folds each
 *      candidate at its fractional period (the decision's refinement), and x1 wins at 24 or more of 31 tempos, x3 never.
 *      Wrong variant (fractionalPass2 = false: the integer period, whose epochs drift by the fraction, so a 29.3-frame
 *      beat folded at 29 loses its contrast while x3 at 88 keeps it): x1 at 21 or fewer. It must fail the check.
 *
 *  10. Bar-level candidates on their own ACF peaks (2026-12-23, plan 9 "The fractional-period fallback"). Four bar
 *      patterns (half-time dubstep, 2-step garage, trap, a breakbeat; hats on the 8ths or 16ths), 120-180 BPM by 4,
 *      onsets at fractional frames. Every x2-x4 or derived candidate must sit on a local maximum of its source's
 *      unbiased ACF (within its nominal's +-2 frames; beyond, it is dropped, not moved: cases 1-9 hold that).
 *      Wrong variant (ownPeakLocalMax = false: the window's largest value, whatever it is): candidates on another
 *      lag's flank. It must fail the check.
 *  11. The same sweep: no bar-level candidate's fractional period (pass 2's fold period) is its integer period
 *      where its own peak's parabola vertex is more than 0.05 frame away (refined at its own peak it has that
 *      fraction). Wrong variant (refineOwnLag = false: refined at period / m
 *      and rescaled, back to the integer beyond 1.5 frames): the fallback, on dubstep 201 of 1,210 decisions on the
 *      host. It must fail the check.
 *
 *  12. One estimator for every candidate's strength (2026-12-23, plan 9 "The candidates' strength: one estimator").
 *      Case 10's bar patterns: a derived candidate's strength is the biased normalized ACF at its lag (pass 1's
 *      estimator), and an ordinary bar-level one's (its family's best) is at least that. Wrong variant
 *      (oneEstimator = false: the unbiased value, 1/(1 - L/N) above, 1.18 at a 120-frame bar): derived strengths off
 *      the biased value. It must fail the check. (Not "no level above its beat": frame quantization can make a
 *      near-integer multiple's ACF exceed a split beat's on either estimator, which is why a family shares one
 *      strength, case 8.)
 *
 *  13. The long cycle (plan 5.3n, longCycle): a 167-frame phrase whose hits share no beat lag is a candidate at its own
 *      length and is decided. Wrong variant (longCycle = false, the candidates from beat peaks only): neither.
 *  14. Its strength is the biased ACF, 1 - 167/N. Wrong variant (longBiased = false): the unbiased value, 1.
 *  15. An even kick train's decision (case 9's tempos) is the same with the long candidate and without.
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
static AcfRefDecision decision(float period, float decay, bool exact) {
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
    // variant alone no longer misses the beat. Each named variant isolates its own mechanism.
    // The long cycle (case 13) likewise offers the train's true multiples whatever the beat peak.
    if (!exact) prm.barOwnPeak = prm.longCycle = false;
    return acfReferenceDecision(src, counts, prm);
}
static int decide(float period, float decay, bool exact) {
    const AcfRefDecision d = decision(period, decay, exact);
    return d.valid ? d.period / d.multiplier : -1;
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
    if (!own) prm.longCycle = false;   // the variant as written, before the long cycle offered the bar's own peak (case 13)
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
    prm.oneEstimator = family;   // the first build (2026-12-22): per-level strengths, each its unbiased own-peak ACF
    const AcfRefDecision d = acfReferenceDecision(src, counts, prm);
    return d.valid ? d.period / period : 0.0f;
}
// Case 9: kicks on every beat (one-frame attack, decay 0.3), onsets at fractional frames, at `bpm`. Returns the
// decision's period over the beat.
static float pulseRatio(float bpm, bool fractional) {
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
    AcfRefParams prm{0.2f, 1.0f, 0.8f};
    prm.fractionalPass2 = fractional;
    const AcfRefDecision d = acfReferenceDecision(src, counts, prm);
    return d.valid ? d.period / beat : 0.0f;
}
// Cases 10 and 11: the four bar patterns over 120-180 BPM by 4 on one source (2). Counts the bar-level candidates
// (x2-x4 or derived), those not on a local maximum of the source's unbiased normalized ACF, and those whose fractional
// period is their integer one though their own peak's vertex is not.
struct BarSweep { int cands = 0, flank = 0, integer = 0, derived = 0, offBiased = 0; };
static float unbiasedR(const std::vector<float>& x, int L) {
    double z = 0.0, s = 0.0;
    for (int i = 0; i < N; i++) z += x[i] * x[i];
    for (int i = 0; i < N - L; i++) s += x[i] * x[i + L];
    return static_cast<float>(s / (N - L) / (z / N));
}
static float biasedR(const std::vector<float>& x, int L) {
    double z = 0.0, s = 0.0;
    for (int i = 0; i < N; i++) z += x[i] * x[i];
    for (int i = 0; i < N - L; i++) s += x[i] * x[i + L];
    return static_cast<float>(s / z);
}
static BarSweep barSweep(bool localMax, bool ownLag, bool oneEstimator = true) {
    struct Hit { float s16, w; };
    const std::vector<std::vector<Hit>> pats = {
        {{0, 1}, {8, 0.9f}, {0, 0.3f}, {2, 0.3f}, {4, 0.3f}, {6, 0.3f}, {8, 0.3f}, {10, 0.3f}, {12, 0.3f}, {14, 0.3f}},
        {{0, 1}, {7, 1}, {10, 0.9f}, {4, 0.8f}, {12, 0.8f}, {2, 0.3f}, {6, 0.3f}, {10, 0.3f}, {14, 0.3f}},
        {{0, 1}, {3, 0.9f}, {6, 0.9f}, {11, 0.8f}, {8, 0.9f}, {0, 0.3f}, {1, 0.3f}, {2, 0.3f}, {3, 0.3f}, {4, 0.3f},
         {5, 0.3f}, {6, 0.3f}, {7, 0.3f}, {8, 0.3f}, {9, 0.3f}, {10, 0.3f}, {11, 0.3f}, {12, 0.3f}, {13, 0.3f},
         {14, 0.3f}, {15, 0.3f}},
        {{0, 1}, {6, 1}, {10, 1}, {4, 0.8f}, {12, 0.8f}, {0, 0.3f}, {2, 0.3f}, {4, 0.3f}, {6, 0.3f}, {8, 0.3f},
         {10, 0.3f}, {12, 0.3f}, {14, 0.3f}},
    };
    BarSweep out;
    for (const auto& pat : pats)
        for (float bpm = 120.0f; bpm <= 180.0f; bpm += 4.0f) {
            const float beat = 62.5f * 60.0f / bpm, s16 = beat / 4.0f;
            std::vector<float> lvl(N, 0.0f), zero(N, 0.0f);
            for (float b0 = 0.4f; b0 < N; b0 += 4.0f * beat)
                for (const Hit& h : pat) {
                    float v = h.w;
                    for (int i = static_cast<int>(b0 + h.s16 * s16); i < N && v > 1e-4f; i++, v *= 0.3f) lvl[i] += v;
                }
            double mean = 0.0;
            for (float x : lvl) mean += x;
            mean /= N;
            for (float& x : lvl) x -= static_cast<float>(mean);
            const float* src[3] = { zero.data(), zero.data(), lvl.data() };
            const int counts[3] = { N, N, N };
            AcfRefParams prm{0.2f, 1.0f, 0.8f};
            prm.ownPeakLocalMax = localMax;
            prm.refineOwnLag = ownLag;
            prm.oneEstimator = oneEstimator;
            const AcfRefDecision d = acfReferenceDecision(src, counts, prm);
            for (int c = 0; c < d.numCandidates && c < 43; c++) {
                if (d.candMult[c] == 1 && !d.candDerived[c]) continue;
                const int L = d.candPeriod[c];
                out.cands++;
                const float r0 = unbiasedR(lvl, L);
                if (unbiasedR(lvl, L - 1) > r0 || unbiasedR(lvl, L + 1) > r0) out.flank++;
                // the fallback: the integer period although the own peak's parabola vertex is elsewhere (a symmetric
                // peak's vertex is the integer, and a lag too long for the K-th-repetition refinement keeps it)
                const float a = unbiasedR(lvl, L - 1), cc = unbiasedR(lvl, L + 1), den = a - 2.0f * r0 + cc;
                const float vertex = den < -1e-12f ? 0.5f * (a - cc) / den : 0.0f;
                if (d.candPeriodF[c] == static_cast<float>(L) && std::fabs(vertex) > 0.05f) out.integer++;
                // case 12: the strength on pass 1's estimator
                const float rb = biasedR(lvl, L);
                if (d.candDerived[c]) { out.derived++; if (std::fabs(d.candStrength[c] - std::fmin(rb, 1.0f)) > 1e-4f) out.offBiased++; }
                else if (d.candStrength[c] < rb - 1e-4f) out.offBiased++;
            }
        }
    return out;
}

// Cases 13 and 14 (plan 5.3n): hits at `at` frames within a phrase of `phrase` frames (one-frame attack, decay 0.3) on
// one source (0), the others silent.
static AcfRefDecision phrase(float phraseLen, const std::vector<float>& at, bool longCycle, bool biased = true) {
    std::vector<float> lvl(N, 0.0f), zero(N, 0.0f);
    for (float p0 = 0.4f; p0 < N; p0 += phraseLen)
        for (float h : at) {
            float v = 1.0f;
            for (int i = static_cast<int>(p0 + h); i < N && v > 1e-4f; i++, v *= 0.3f) lvl[i] += v;
        }
    double mean = 0.0;
    for (float x : lvl) mean += x;
    mean /= N;
    for (float& x : lvl) x -= static_cast<float>(mean);
    const float* src[3] = { lvl.data(), zero.data(), zero.data() };
    const int counts[3] = { N, N, N };
    AcfRefParams prm{0.2f, 1.0f, 0.8f};
    prm.longCycle = longCycle;
    prm.longBiased = biased;
    return acfReferenceDecision(src, counts, prm);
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
    const AcfRefDecision odd = decision(21.4f, 0.3f, true), oddOld = decision(21.4f, 0.3f, false);
    EXPECT(hasPeakIn(odd, 21, 21) && !hasPeakIn(odd, 22, 22), "sharp 21.4-frame train: its beat peak must be at 21");
    EXPECT(hasPeakIn(oddOld, 22, 22) && !hasPeakIn(oddOld, 21, 21), "the wrong variant (rounded vertex) must put it at 22");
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
    // 0.85 on the unbiased ACF; the strength is the biased one (case 12), the same evidence times (1 - L/N)
    EXPECT(cb >= 0 && bb.candMult[cb] == 4 && bb.candStrength[cb] >= 0.85f * (1.0f - bb.candPeriod[cb] / static_cast<float>(N)),
           "breakbeat 127 BPM: no x4 candidate at 117..119 with strength >= 0.85 (1 - L/N) (index %d)", cb);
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
    // in the family; the wrong variant (the first build: familyStrength and oneEstimator false, each level its unbiased
    // own-peak ACF) takes x3, whose lag 88 sits on 87.9 while the beat's 29 splits its peak with 30.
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
    // Cases 10 and 11: the bar-level candidates on their own peaks, refined there.
    const BarSweep bs = barSweep(true, true), bsFlank = barSweep(false, true), bsRescaled = barSweep(true, false);
    EXPECT(bs.cands > 100 && bs.flank == 0, "bar patterns: %d of %d bar-level candidates on a flank, want 0", bs.flank,
           bs.cands);
    EXPECT(bsFlank.flank > 0, "the wrong variant (+-2-frame window) must leave a candidate on a flank: %d of %d",
           bsFlank.flank, bsFlank.cands);
    EXPECT(bs.integer == 0, "bar patterns: %d of %d bar-level candidates refined to their integer period, want 0",
           bs.integer, bs.cands);
    EXPECT(bsRescaled.integer > 0, "the wrong variant (refined at period / m) must fall back to an integer: %d of %d",
           bsRescaled.integer, bsRescaled.cands);
    std::printf("bar patterns: %d bar-level candidates; on a flank %d (+-2 window %d); integer period %d (rescaled %d)\n",
                bs.cands, bs.flank, bsFlank.flank, bs.integer, bsRescaled.integer);
    // Case 12: every candidate's strength on pass 1's estimator.
    const BarSweep bsUnbiased = barSweep(true, true, false);
    EXPECT(bs.derived > 20 && bs.offBiased == 0, "bar patterns: %d of %d bar-level strengths off the biased ACF, want 0",
           bs.offBiased, bs.cands);
    EXPECT(bsUnbiased.offBiased > 0, "the wrong variant (unbiased strengths) must leave strengths off it: %d of %d",
           bsUnbiased.offBiased, bsUnbiased.cands);
    std::printf("bar patterns: %d derived; strengths off the biased ACF %d (unbiased %d)\n", bs.derived, bs.offBiased,
                bsUnbiased.offBiased);
    // Case 13: a phrase of 167 frames (8 beats of 334 ms) whose hits share no beat: their distances are all different, so
    // no beat-range lag repeats more than one of them. Each input's own long repeat finds the phrase and it is decided;
    // the wrong variant (longCycle = false, the rule before) has no candidate there and decides something else.
    const std::vector<float> ruler{0.0f, 23.0f, 58.0f, 76.0f, 129.0f};
    const AcfRefDecision ph = phrase(167.0f, ruler, true), phOld = phrase(167.0f, ruler, false);
    const int cp = candidateIn(ph, 167, 167);
    EXPECT(cp >= 0 && ph.candMult[cp] == 4, "167-frame phrase: candidate %d, x%d, want one at 167, x4 (prior over sqrt(m): 0.872 / 2 = 0.436 at a 41.8-frame beat, x6 0.978 / 2.449 = 0.399)",
           cp, cp >= 0 ? ph.candMult[cp] : 0);
    EXPECT(ph.valid && ph.period == 167, "167-frame phrase: decision %d, want 167", ph.period);
    EXPECT(candidateIn(phOld, 164, 170) < 0 && phOld.period != 167, "the wrong variant (no long candidate) must miss the phrase: %d", phOld.period);
    std::printf("167-frame phrase: %d (x%d); without the long candidate %d (x%d)\n", ph.period, ph.multiplier, phOld.period, phOld.multiplier);
    // Case 14: its strength on pass 1's estimator: 1 - 167/N of an exact repeat, not 1 (the wrong variant).
    const AcfRefDecision phU = phrase(167.0f, ruler, true, false);
    const int cu = candidateIn(phU, 167, 167);
    const float want = 1.0f - 167.0f / static_cast<float>(N);
    EXPECT(cp >= 0 && std::fabs(ph.candStrength[cp] - want) < 0.03f, "167-frame phrase: strength %.3f, want %.3f", cp >= 0 ? ph.candStrength[cp] : 0.0f, want);
    EXPECT(cu >= 0 && phU.candStrength[cu] > want + 0.1f, "the wrong variant (unbiased strength) must exceed it");
    // Case 15: an even kick train's decision stays, 120-180 BPM by 2: its long repeats are its own beats.
    for (float bpm = 120.0f; bpm <= 180.0f; bpm += 2.0f) {
        const float beat = 62.5f * 60.0f / bpm;
        const AcfRefDecision on = phrase(beat, {0.0f}, true), off = phrase(beat, {0.0f}, false);
        EXPECT(on.period == off.period, "kick train at %.0f BPM: decision %d with the long candidate, %d without", bpm, on.period, off.period);
    }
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
