#pragma once
// Reference copy of the tempo decision as AudioTracker::runAcf computed it
// before the incremental ACF (ACF phase 1): the batch ACF over
// the mean-subtracted snapshot buffers, verbatim except that it takes the
// snapshot as arguments and returns the decision instead of applying it.
// The lag sums accumulate in double (2026-12-22): the firmware's tables are exact (int64), and a float sum's
// rounding (~1e-5 relative over ~400 products) flipped a near-tie in the long-lag refinement's argmax (garage,
// 0.3 frame). Double keeps the reference at the exact maths the firmware computes.
// Test-only (tests/tracker, --acf-trace): the firmware's spread, table-driven
// decision is compared against it on the same snapshots. Remove it when a
// change to the tempo maths (phase 2) makes the two differ on purpose.
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <algorithm>

#include "audio/NestedPeriod.h"   // the nested-period test, the firmware's own arithmetic
#include "audio/TempoPrior.h"     // pass 2's tempo prior, likewise

struct AcfRefParams {
    float plpDecayRate;
    float syncopatedCandidateScale;
    float tempoPriorWidth;
    bool foldFractional = true;  // plan 4g: fold the accent at the fractional period (AudioTracker::plpFoldFractional)
    // Plan 11: a beat peak's lag is the exact integer peak (the firmware since 2026-12-07). false: the rounded
    // parabola vertex it was before, kept as the named wrong variant of tests/unit/test_acf_peak_lag.cpp.
    bool exactPeakLag = true;
    // Plan 11: of two same-source derived bar candidates within 10%, the one with the higher ACF stays (the firmware
    // since 2026-12-08). false: the first one stays, as before; the named wrong variant of test_acf_peak_lag.cpp.
    bool strongerDerivedBar = true;
    // Plan 11 (2026-12-21): the peak detector starts from r(16) and r(18), not from zeros (the firmware since then).
    // false: zeros, so the falling flank of a peak below lag 20 counted as a beat peak at 20; the named wrong variant
    // of tests/unit/test_acf_peak_lag.cpp.
    bool seedBelowMinLag = true;
    // Plan 9 (2026-12-22, "The bar candidates' own evidence"): every multiplied or derived candidate at its source's
    // largest unbiased ACF within 2 frames of its nominal lag; a derived one's strength that value, a beat peak's levels
    // one strength (the max of the beat's peak and its members' own-peak ACFs); one same-source dedupe rule
    // (the higher ACF stays, ordinary or derived); candidates generated from the beat peaks strongest first.
    // false: as before (an ordinary xm candidate carries its parent beat peak's strength at the nominal lag and
    // suppresses a derived one; the peaks in slot order); the named wrong variant of tests/unit/test_acf_peak_lag.cpp.
    bool barOwnPeak = true;
    // With barOwnPeak: a beat peak's levels share the family's best strength. false: each its own-peak ACF (the first
    // build, 2026-12-22), which ranked a family's levels by how near each lands to an integer lag; the named wrong
    // variant of tests/unit/test_acf_peak_lag.cpp case 8.
    bool familyStrength = true;
    // With barOwnPeak: pass 2 folds each candidate at its fractional period (the decision's refinement). false: at its
    // integer period, where a fractional period's epochs drift and lag quantization decides between candidates; the
    // named wrong variant of tests/unit/test_acf_peak_lag.cpp case 9.
    bool fractionalPass2 = true;
    // Plan 9 (2026-12-22, "The nested-period test"): a multiplied or derived candidate is scored only if its period is
    // more than its sub-period repeated (NestedPeriod.h), and every score is the fold's contrast less its noise, with
    // no sqrt(multiplier). false: the sqrt(multiplier) penalty on the raw variance (the FRAC build); the named wrong
    // variant of tests/unit/test_acf_peak_lag.cpp cases 10-11.
    bool nestedTest = true;
    // With nestedTest: the null allows each class NestedPeriod::QUANT bins of timing (the LB_Keogh envelope). false:
    // none, the mutant that shows onset quantization accepting x3 on an isochronous train.
    bool nestedEnvelope = true;
    // With nestedTest: each epoch's sub-periods smoothed over +-NestedPeriod::BOX frames. false: unsmoothed, the mutant
    // whose frame-jitter spread hides real differences (case 10).
    bool nestedSmooth = true;
    // With nestedTest: the must-fail mutant that accepts every candidate (no test, no sqrt(multiplier)).
    bool nestedAcceptAll = false;
    // Plan 9 (2026-12-22): pass 2 reads a candidate's metrical interpretation (TempoPrior.h): the tempo prior at the beat
    // that best explains the cycle, and the nested test on any multiple of a pass-1 beat peak. false: the prior at the
    // candidate's parent's lag (period / multiplier) and the test on its own multiplier; the named wrong variant of
    // test_acf_peak_lag.cpp case 10.
    bool priorBestBeat = true;
};

struct AcfRefDecision {
    bool valid;
    int period;
    float periodF;
    float accentBin;
    float targetPhase;  // phase at the snapshot frame
    int source;
    int multiplier;
    float strength;
    // Pass 1's beat peaks (lag 0 = an empty slot), for the known-answer tests.
    int beatPeakLag[5];
    float beatPeakStrength[5];
    // The candidates pass 2 scored (period, strength, multiplier, derived), for the known-answer tests.
    int numCandidates;
    int candPeriod[40];
    float candStrength[40];
    int candMult[40];
    bool candDerived[40];
    bool candScored[40];   // pass 2 scored it (false: too short, or refused by the nested-period test)
    float candZ[40], candThr[40], candScore[40];   // the nested test's statistic and threshold; pass 2's score
};

inline AcfRefDecision acfReferenceDecision(const float* const srcIn[3], const int countsIn[3],
                                           const AcfRefParams& prm) {
    using std::min;
    static constexpr int MAX_PATTERN_LEN = 264;
    static constexpr float OSS_FRAMES_PER_MIN = 62.5f * 60.0f;
    auto clampf = [](float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); };
    const float plpDecayRate = prm.plpDecayRate;
    const bool foldFractional = prm.foldFractional;
    const float syncopatedCandidateScale = prm.syncopatedCandidateScale;
    const float tempoPriorWidth = prm.tempoPriorWidth;
    static float scratchFold[MAX_PATTERN_LEN];
    static float nestSum[MAX_PATTERN_LEN + MAX_PATTERN_LEN / 2];
    const float* sources[3] = { srcIn[0], srcIn[1], srcIn[2] };
    const int sourceCounts[3] = { countsIn[0], countsIn[1], countsIn[2] };
    const int ossCount_ = sourceCounts[0];
    const float* ossLinear_ = sources[0];
    AcfRefDecision out = {};

    // --- Pass 1: Multi-source ACF at beat-level lags ---
    // Scan lags 20-80 (200-49 BPM beat rate) with step=2.
    // Bar-level candidates are generated from multiples, not scanned directly.
    // Cost: ~31 lags × 3 sources × ~700 overlap ≈ 65K MACs (~4ms on M4F).
    // Parabolic interpolation on peaks recovers sub-step resolution (odd lags).
    static constexpr int TOP_N = 5;
    static constexpr int ACF_MIN_LAG = 20;    // ~200 BPM beat rate
    static constexpr int ACF_MAX_LAG = 80;    // ~49 BPM beat rate
    static constexpr int ACF_STEP = 2;

    struct AcfPeak {
        float strength;   // Normalized ACF value at peak (0-1)
        int period;
        int source;
    };
    AcfPeak beatPeaks[TOP_N] = {};

    for (int src = 0; src < 3; src++) {
        int count = sourceCounts[src];
        if (count < ACF_MAX_LAG * 2) continue;
        const float* buf = sources[src];

        // Zero-lag energy for normalization (unbiased ACF)
        float zeroLag = 0.0f;
        for (int i = 0; i < count; i++) zeroLag += buf[i] * buf[i];
        if (zeroLag < 1e-10f) continue;

        // Scan ACF with local-maximum peak detection.
        // Extend one step past ACF_MAX_LAG so a peak AT the boundary is detected
        // (the 3-point detector looks one step back).
        int scanEnd = min(ACF_MAX_LAG + ACF_STEP, count / 2 - 1);
        auto rAt = [&](int L) { double v = 0.0; for (int i = 0; i < count - L; i++) v += buf[i] * buf[i + L]; return static_cast<float>(v / zeroLag); };
        float prevAcf = prm.seedBelowMinLag ? rAt(ACF_MIN_LAG - ACF_STEP) : 0.0f;
        float prevPrevAcf = prm.seedBelowMinLag ? rAt(ACF_MIN_LAG - 2 * ACF_STEP) : 0.0f;
        for (int lag = ACF_MIN_LAG; lag <= scanEnd; lag += ACF_STEP) {
            double sum = 0.0;
            int overlap = count - lag;
            for (int i = 0; i < overlap; i++) {
                sum += buf[i] * buf[i + lag];
            }
            float acfVal = sum / zeroLag;

            // Peak: previous sample was a local maximum above threshold
            // Only record if the peak lag is within the valid scan range
            if (prevAcf > prevPrevAcf && prevAcf > acfVal && prevAcf > 0.05f
                && (lag - ACF_STEP) >= ACF_MIN_LAG && (lag - ACF_STEP) <= ACF_MAX_LAG) {
                int peakLag = lag - ACF_STEP;
                float peakStrength = prevAcf;

                // Parabolic interpolation on the 3 step-2 samples: the peak's strength.
                int roundedLag = peakLag;
                float denom = prevPrevAcf - 2.0f * prevAcf + acfVal;
                if (fabsf(denom) > 1e-10f) {
                    float delta = 0.5f * (prevPrevAcf - acfVal) / denom;
                    if (delta > -1.0f && delta < 1.0f) {
                        peakStrength = prevAcf - 0.25f * (prevPrevAcf - acfVal) * delta;
                        const int refined = peakLag + static_cast<int>(roundf(delta * ACF_STEP));
                        if (!prm.exactPeakLag && refined >= ACF_MIN_LAG && refined <= ACF_MAX_LAG) roundedLag = refined;
                    }
                }
                // The peak's lag: the largest exact ACF of the grid lag and its two odd neighbours (the true integer
                // peak is one of them). Until 2026-12-07 the lag was the parabola's vertex rounded, which locks
                // toward the grid lag on a narrow peak (a parabola through a sharp peak puts its vertex too close to
                // the middle sample): a 29.3-frame beat came out at 30 instead of 29 on a sharp source, and the
                // candidate's integer fold then drifted 0.7 frame per beat and lost its contrast in pass 2, so the
                // 1.5-beat lag (44, nearly whole) outscored the beat on a breakbeat (coupled-rhythm plan 11, A4).
                // Ties keep the grid lag.
                int bestLag = peakLag;
                float bestAt = prevAcf;
                for (int L = peakLag - 1; L <= peakLag + 1; L += 2) {
                    if (L < ACF_MIN_LAG || L > ACF_MAX_LAG) continue;
                    float v = 0.0f;
                    for (int i = 0; i < count - L; i++) v += buf[i] * buf[i + L];
                    v /= zeroLag;
                    if (v > bestAt) { bestAt = v; bestLag = L; }
                }
                peakLag = prm.exactPeakLag ? bestLag : roundedLag;

                // Insert into top-N with 10% minimum period separation
                bool tooClose = false;
                for (int k = 0; k < TOP_N; k++) {
                    if (beatPeaks[k].strength > 0.01f &&
                        abs(peakLag - beatPeaks[k].period) <= beatPeaks[k].period / 10) {
                        if (peakStrength > beatPeaks[k].strength) {
                            beatPeaks[k] = { peakStrength, peakLag, src };
                        }
                        tooClose = true;
                        break;
                    }
                }
                if (!tooClose) {
                    int minIdx = 0;
                    for (int k = 1; k < TOP_N; k++) {
                        if (beatPeaks[k].strength < beatPeaks[minIdx].strength) minIdx = k;
                    }
                    if (peakStrength > beatPeaks[minIdx].strength) {
                        beatPeaks[minIdx] = { peakStrength, peakLag, src };
                    }
                }
            }
            prevPrevAcf = prevAcf;
            prevAcf = acfVal;
        }
    }

    // The beat peaks strongest first (ties: the shorter lag, then the lower source). The array's slot order was
    // whichever slot held the weakest peak when a new one arrived, so a rounding-level change in one weak peak
    // could reorder it, and the candidate dedupe below keeps the first candidate it meets (2026-12-22: on trap, the
    // order decided 54 x 2 = 108 against 34 x 3 = 102, and the decision). Now the stronger parent's candidate stays.
    if (prm.barOwnPeak) for (int i = 1; i < TOP_N; i++) {
        const AcfPeak p = beatPeaks[i];
        int j = i - 1;
        while (j >= 0 && (beatPeaks[j].strength < p.strength ||
                          (beatPeaks[j].strength == p.strength &&
                           (beatPeaks[j].period > p.period ||
                            (beatPeaks[j].period == p.period && beatPeaks[j].source > p.source))))) {
            beatPeaks[j + 1] = beatPeaks[j];
            j--;
        }
        beatPeaks[j + 1] = p;
    }

    for (int k = 0; k < TOP_N; k++) { out.beatPeakLag[k] = beatPeaks[k].period; out.beatPeakStrength[k] = beatPeaks[k].strength; }

    // --- Generate bar-level candidates from beat-peak multiples ---
    // Bar patterns are 2×/3×/4× the beat period. Epoch-fold variance scoring
    // selects bar-length periods over beat-length when the pattern is structured
    // (e.g., kick-snare-kick-snare has higher variance at 4× than at 1×).
    static constexpr int MULTIPLIERS[] = { 1, 2, 3, 4 };
    static constexpr int NUM_MULTIPLIERS = 4;
    // Syncopation-derived candidates (#166): per beat peak, 2 beat hypotheses
    // (L*2/3, L*2/5) x 2 bar multipliers (2x, 4x).
    static constexpr int SYNC_FRACS = 2;
    static constexpr int SYNC_MULTS = 2;
    static constexpr int MAX_CANDIDATES = TOP_N * (NUM_MULTIPLIERS + SYNC_FRACS * SYNC_MULTS);

    struct ScoredCandidate {
        float acfStrength;
        int period;
        int source;
        int multiplier;   // 1=beat, 2/3/4=bar-level
        bool derived;     // syncopation-derived (#166): score scaled by syncopatedCandidateScale
    };
    static_assert(MAX_CANDIDATES == TOP_N * (NUM_MULTIPLIERS + SYNC_FRACS * SYNC_MULTS),
                  "MAX_CANDIDATES invariant");
    ScoredCandidate candidates[MAX_CANDIDATES] = {};
    int numCandidates = 0;

    // A bar-level candidate's own evidence (AudioTracker's rAt / ownPeak): the unbiased normalized ACF at a lag, and
    // its largest value within 2 frames of a nominal lag, with that lag.
    static constexpr int BAR_PEAK_RADIUS = 2;
    auto rAt = [&](int src, int L) -> float {
        const float* buf = sources[src];
        const int count = sourceCounts[src];
        double zero = 0.0, sum = 0.0;
        for (int i = 0; i < count; i++) zero += buf[i] * buf[i];
        for (int i = 0; i < count - L; i++) sum += buf[i] * buf[i + L];
        return static_cast<float>(sum / static_cast<double>(count - L) / (zero / static_cast<double>(count)));
    };
    auto ownPeak = [&](int src, int nominal, int* lagOut) -> float {
        const int count = sourceCounts[src];
        float best = -1.0f;
        int bestLag = nominal;
        for (int L = nominal - BAR_PEAK_RADIUS; L <= nominal + BAR_PEAK_RADIUS; L++) {
            if (L <= 0 || L > MAX_PATTERN_LEN || L >= count / 2) continue;
            const float r = rAt(src, L);
            if (r > best) { best = r; bestLag = L; }
        }
        *lagOut = bestLag;
        return clampf(best, 0.0f, 1.0f);
    };

    for (int k = 0; k < TOP_N; k++) {
        if (beatPeaks[k].strength < 0.01f) continue;
        const int first = numCandidates;
        float family = beatPeaks[k].strength;   // AudioTracker: one strength per beat peak's levels, the family's best
        for (int m = 0; m < NUM_MULTIPLIERS; m++) {
            int cPeriod = beatPeaks[k].period * MULTIPLIERS[m];
            if (cPeriod > MAX_PATTERN_LEN) continue;
            if (cPeriod >= ossCount_ / 2) continue;  // Need 2+ epochs

            // Skip near-duplicates
            bool dup = false;
            for (int c = 0; c < numCandidates; c++) {
                if (abs(cPeriod - candidates[c].period) <= cPeriod / 10) { dup = true; break; }
            }
            if (dup) continue;

            if (prm.barOwnPeak && MULTIPLIERS[m] > 1) {
                const float own = ownPeak(beatPeaks[k].source, cPeriod, &cPeriod);
                if (own < 0.05f) continue;
                if (own > family) family = own;
            }
            if (numCandidates < MAX_CANDIDATES) {
                const float own = (prm.barOwnPeak && MULTIPLIERS[m] > 1) ? rAt(beatPeaks[k].source, cPeriod) : beatPeaks[k].strength;
                candidates[numCandidates++] = { own, cPeriod, beatPeaks[k].source, MULTIPLIERS[m], false };
            }
        }
        if (prm.barOwnPeak && prm.familyStrength)
            for (int c = first; c < numCandidates; c++) candidates[c].acfStrength = family;
    }

    // --- Syncopation-derived bar candidates (#166) ---
    // Breakbeat / DnB / 2-step accent patterns (kick on 1 and the "and" of 3,
    // snare on 2 and 4) put the strongest beat-range ACF peaks at 1.5 and 2.5
    // beats, while the true beat lag barely shows up in any source. The bar
    // (4 beats) still correlates strongly. So from each beat peak L derive the
    // beat hypotheses b = 2L/3 (L was 1.5 beats) and 2L/5 (L was 2.5 beats), and
    // add bar-level candidates at 2b and 4b scored with the ACTUAL ACF at that
    // lag, not the parent peak's. Wrong hypotheses get a weak ACF and lose in
    // Pass 2 on their own; nothing is forced. Cost: <= TOP_N*4 single-lag ACFs.
    if (syncopatedCandidateScale > 0.0f) {
        static constexpr int FRAC_NUM[SYNC_FRACS] = { 2, 2 };
        static constexpr int FRAC_DEN[SYNC_FRACS] = { 3, 5 };
        static constexpr int SYNC_MULT[SYNC_MULTS] = { 2, 4 };
        for (int k = 0; k < TOP_N; k++) {
            if (beatPeaks[k].strength < 0.01f) continue;
            const int src = beatPeaks[k].source;
            const float* buf = sources[src];
            const int count = sourceCounts[src];
            float zero = 0.0f;
            for (int i = 0; i < count; i++) zero += buf[i] * buf[i];
            if (zero < 1e-10f) continue;
            const float zeroMean = zero / static_cast<float>(count);
            for (int f = 0; f < SYNC_FRACS; f++) {
                // b is rounded BEFORE the bar multiplier, so 4-beat candidates
                // sit on multiples of 4 frames and can miss the exact bar peak
                // by up to 2 frames (L=56, 2/5 -> 88, true 90). Rounding once
                // after both factors was measured on edm/: tempo 0.729 ->
                // 0.735 but phase lock (excess) 0.094 -> 0.091 (more tracks
                // lock to bar cycles, which phase-lock worse). Phase lock drives
                // the visuals, so the coarser rounding stays until bar-level
                // phase alignment itself improves.
                const int b = (beatPeaks[k].period * FRAC_NUM[f] + FRAC_DEN[f] / 2) / FRAC_DEN[f];
                if (b < ACF_MIN_LAG) continue;
                for (int m = 0; m < SYNC_MULTS; m++) {
                    const int cPeriod = b * SYNC_MULT[m];
                    if (cPeriod > MAX_PATTERN_LEN || cPeriod >= count / 2) continue;
                    // Dedupe within this source only: the same period from a
                    // weak source (e.g. a flat bass ACF) must not hide the
                    // strong-source version, which is the whole point here.
                    //
                    // The rule before (barOwnPeak = false): same-source ordinary candidates
                    // DO suppress a derived one at the same period, deliberately. Letting derived bar
                    // candidates bypass them was measured on edm/: tempo
                    // 0.729 -> 0.748 but phase lock (excess) 0.094 -> 0.087,
                    // because more tracks then lock to bar-length cycles.
                    // Phase lock is what the visuals animate on, so it wins.
                    if (prm.barOwnPeak) {
                        // AudioTracker's rule since 2026-12-22: the first same-source candidate within 10%, ordinary
                        // or derived, is replaced when this bar's own-peak ACF is higher (strongerDerivedBar = false
                        // keeps the first, as plan 11's wrong variant).
                        int dup = -1;
                        for (int c = 0; c < numCandidates; c++)
                            if (candidates[c].source == src && abs(cPeriod - candidates[c].period) <= cPeriod / 10) { dup = c; break; }
                        int cP = cPeriod;
                        const float acf = ownPeak(src, cPeriod, &cP);
                        if (acf < 0.05f) continue;
                        if (dup >= 0) {
                            if (prm.strongerDerivedBar && cP != candidates[dup].period && acf > rAt(src, candidates[dup].period))
                                candidates[dup] = { acf, cP, src, SYNC_MULT[m], true };
                        } else if (numCandidates < MAX_CANDIDATES) {
                            candidates[numCandidates++] = { acf, cP, src, SYNC_MULT[m], true };
                        }
                        continue;
                    }
                    bool ordinaryDup = false;
                    int derivedDup = -1;
                    for (int c = 0; c < numCandidates; c++) {
                        if (candidates[c].source != src || abs(cPeriod - candidates[c].period) > cPeriod / 10) continue;
                        if (!candidates[c].derived || !prm.strongerDerivedBar) { ordinaryDup = true; break; }
                        if (derivedDup < 0) derivedDup = c;
                    }
                    if (ordinaryDup) continue;
                    // Unbiased normalized ACF at the bar lag.
                    const int overlap = count - cPeriod;
                    double sum = 0.0;
                    for (int i = 0; i < overlap; i++) sum += buf[i] * buf[i + cPeriod];
                    const float acf = clampf(sum / static_cast<float>(overlap) / zeroMean, 0.0f, 1.0f);
                    if (acf < 0.05f) continue;
                    if (derivedDup >= 0) {
                        if (acf > candidates[derivedDup].acfStrength)
                            candidates[derivedDup] = { acf, cPeriod, src, SYNC_MULT[m], true };
                    } else if (numCandidates < MAX_CANDIDATES) {
                        candidates[numCandidates++] = { acf, cPeriod, src, SYNC_MULT[m], true };
                    }
                }
            }
        }
    }

    static_assert(MAX_CANDIDATES <= 40, "AcfRefDecision's candidate arrays");
    out.numCandidates = numCandidates;
    for (int c = 0; c < numCandidates; c++) {
        out.candPeriod[c] = candidates[c].period; out.candStrength[c] = candidates[c].acfStrength;
        out.candMult[c] = candidates[c].multiplier; out.candDerived[c] = candidates[c].derived;
        out.candScored[c] = false; out.candZ[c] = out.candThr[c] = out.candScore[c] = 0.0f;
    }

    auto refinePeriod = [&](int bestSource, int bestPeriod, int bestMultiplier, bool bestDerived) -> float {
        // --- Fractional period ---
        // Candidate periods are integer frames (the fold needs integer bins), but
        // a real tempo almost never is: 124 BPM = 30.24 frames. Advancing phase
        // by 1/30 would gain ~1% per beat and rely on corrections to claw it
        // back. Refine the beat-level lag at FULL resolution (the scan used
        // step 2) with parabolic interpolation on the winning source, then
        // scale by the multiplier.
        //
        // Syncopation-derived winners (#166) are refined at their BAR lag instead
        // and not rescaled: they exist precisely because the beat-lag ACF peak is
        // weak or absent, so refining at bestPeriod / bestMultiplier would chase
        // an unrelated peak (or keep the rounded integer) and leave period error
        // in the phase advance.
        float periodF = static_cast<float>(bestPeriod);
        {
            const float* buf = sources[bestSource];
            const int count = sourceCounts[bestSource];
            const int refineMultiplier = bestDerived ? 1 : bestMultiplier;
            int lag = bestPeriod / refineMultiplier;
            // UNBIASED estimator (divide by overlap). The plain sum shrinks
            // linearly with lag, which tilts the peak toward shorter lags —
            // measured ~0.7% short (29.07 vs 29.30 frames at 128 BPM), a steady
            // phase drift the corrections had to keep fighting.
            auto acfAt = [&](int L) -> float {
                double sum = 0.0;
                int overlap = count - L;
                for (int i = 0; i < overlap; i++) sum += buf[i] * buf[i + L];
                return (overlap > 0) ? sum / static_cast<float>(overlap) : 0.0f;
            };
            if (lag > 2 && lag + 1 < count / 2) {
                float a = acfAt(lag - 1), b = acfAt(lag), c = acfAt(lag + 1);
                // Hill-climb up to 2 steps if the step-2 scan landed beside the peak.
                for (int step = 0; step < 2; step++) {
                    if (a > b && lag - 2 > 2) { c = b; b = a; lag--; a = acfAt(lag - 1); }
                    else if (c > b && lag + 2 < count / 2) { a = b; b = c; lag++; c = acfAt(lag + 1); }
                    else break;
                }
                float frac = 0.0f;
                float denom = a - 2.0f * b + c;
                if (b >= a && b >= c && denom < -1e-12f) {
                    frac = clampf(0.5f * (a - c) / denom, -0.5f, 0.5f);
                }
                float lagF = static_cast<float>(lag) + frac;

                // Long-lag refinement. Onsets are quantized to whole frames, so
                // the ACF around one period is lopsided (e.g. 0 / .7 / .3 at lags
                // 28/29/30 for a true 29.3) and the parabola lands ~0.15 frame
                // short — a steady phase drift. The K-th repetition of the
                // period carries the same quantization error spread over K
                // periods: refine the peak near K·lagF and divide by K.
                int K = static_cast<int>((count / 2 - 2) / lagF);
                if (K > 12) K = 12;
                if (K >= 3) {
                    int center = static_cast<int>(K * lagF + 0.5f);
                    int halfWin = K / 2 + 1;  // ±0.5 frame/period uncertainty × K
                    int bestL = center;
                    float bestV = -1e30f;
                    for (int L = center - halfWin; L <= center + halfWin; L++) {
                        if (L < 2 || L + 1 >= count) continue;
                        float v = acfAt(L);
                        if (v > bestV) { bestV = v; bestL = L; }
                    }
                    float la = acfAt(bestL - 1), lb = bestV, lc = acfAt(bestL + 1);
                    float ld = la - 2.0f * lb + lc;
                    float lfrac = 0.0f;
                    if (lb >= la && lb >= lc && ld < -1e-12f) {
                        lfrac = clampf(0.5f * (la - lc) / ld, -0.5f, 0.5f);
                    }
                    float refined = (static_cast<float>(bestL) + lfrac) / static_cast<float>(K);
                    // Accept only if it agrees with the short-lag estimate (a
                    // different peak family at long lag would mean a tempo
                    // change inside the buffer).
                    if (fabsf(refined - lagF) < 0.75f) lagF = refined;
                }
                periodF = lagF * static_cast<float>(refineMultiplier);
                // The fold's integer period must stay the nearest integer.
                if (fabsf(periodF - static_cast<float>(bestPeriod)) > 1.5f) {
                    periodF = static_cast<float>(bestPeriod);
                }
            }
        }
        return periodF;
    };

    // --- Pass 2: Score candidates by epoch-fold pattern quality ---
    // Reuses tempogram Pass 2 logic: the period that produces the highest-contrast
    // pattern is the one that creates the best visual pulse. Each candidate is
    // scored using its own source buffer for fair cross-source comparison.
    float bestScore = -1.0f;
    float bestStrength = 0.0f;
    int bestPeriod = static_cast<int>(OSS_FRAMES_PER_MIN / 120.0f);
    float bestAccentBin = 0.0f;
    int bestSource = 0;
    int bestMultiplier = 1;
    bool bestDerived = false;

    for (int c = 0; c < numCandidates; c++) {
        int cPeriod = candidates[c].period;
        int cSource = candidates[c].source;
        const float* cBuf = sources[cSource];
        int cCount = sourceCounts[cSource];

        if (cCount < cPeriod * 2) continue;

        // Recency-weighted epoch fold; AudioTracker folds at the candidate's fractional period (fractionalPass2).
        const float stepF = (prm.barOwnPeak && prm.fractionalPass2)
            ? refinePeriod(cSource, cPeriod, candidates[c].multiplier, candidates[c].derived) : static_cast<float>(cPeriod);
        int lags[TOP_N];
        for (int k = 0; k < TOP_N; k++) lags[k] = beatPeaks[k].strength > 0.0f ? beatPeaks[k].period : 0;
        const TempoPrior::Interpretation interp = TempoPrior::interpret(
            cPeriod, candidates[c].multiplier, lags, TOP_N, BAR_PEAK_RADIUS, tempoPriorWidth, OSS_FRAMES_PER_MIN);
        int primes[NestedPeriod::MAX_PRIMES];
        int numPrimes = 0;
        if (prm.priorBestBeat) {
            numPrimes = interp.numPrimes;
            for (int i = 0; i < numPrimes; i++) primes[i] = interp.primes[i];
        } else {
            numPrimes = NestedPeriod::addPrimes(candidates[c].multiplier, primes, 0, NestedPeriod::MAX_PRIMES);
        }
        if (prm.nestedTest && !prm.nestedAcceptAll) {
            bool explained = false;
            for (int i = 0; i < numPrimes && !explained; i++) {
                const NestedPeriod::Verdict v = NestedPeriod::byDivisor(cBuf, cCount, cPeriod, stepF, primes[i],
                                                                       plpDecayRate, nestSum,
                                                                       MAX_PATTERN_LEN + MAX_PATTERN_LEN / 2,
                                                                       prm.nestedEnvelope ? NestedPeriod::QUANT : 0,
                                                                       prm.nestedSmooth ? NestedPeriod::BOX : 0);
                out.candZ[c] = v.z; out.candThr[c] = v.thr;
                explained = !NestedPeriod::showsMore(v);
            }
            if (explained) continue;
        }
        float* fold = scratchFold;
        memset(fold, 0, cPeriod * sizeof(float));
        float totalWeight = 0.0f, totalWeight2 = 0.0f, sumSq = 0.0f;
        int epochs = 0;
        for (float start = static_cast<float>(cCount - cPeriod); start >= 0.0f; start -= stepF) {
            float weight = expf(-plpDecayRate * epochs);  // ~3-epoch half-life
            for (int j = 0; j < cPeriod; j++) {
                const float idx = start + j;
                const int i = static_cast<int>(idx);
                const float f = idx - static_cast<float>(i);
                const float x = f > 0.0f ? cBuf[i] + f * (cBuf[i + 1] - cBuf[i]) : cBuf[i];
                fold[j] += x * weight;
                sumSq += x * x * weight;
            }
            totalWeight += weight;
            totalWeight2 += weight * weight;
            epochs++;
        }
        if (epochs < 2) continue;
        out.candScored[c] = true;
        for (int j = 0; j < cPeriod; j++) fold[j] /= totalWeight;

        // Pattern variance (contrast) — higher = more structured
        float mean = 0.0f;
        for (int j = 0; j < cPeriod; j++) mean += fold[j];
        mean /= cPeriod;
        float variance = 0.0f;
        for (int j = 0; j < cPeriod; j++) {
            float d = fold[j] - mean;
            variance += d * d;
        }
        variance /= cPeriod;

        // Combined score: ACF periodicity × pattern contrast.
        // Multiplier penalty: higher multipliers (2×/3×/4×) must produce
        // proportionally more variance to beat the base period. Without this,
        // 4× bar periods always win because they capture more structure.
        // Penalty: divide by sqrt(multiplier) — 2× needs 1.41× more contrast,
        // 4× needs 2× more contrast to win over the beat-level period.
        float score;
        if (prm.nestedTest) {   // AudioTracker::acfScoreCandidates: the contrast less its noise
            float ssWithin = sumSq;
            for (int j = 0; j < cPeriod; j++) ssWithin -= totalWeight * fold[j] * fold[j];
            const float v1 = totalWeight - totalWeight2 / totalWeight;
            const float noise = (ssWithin > 0.0f ? ssWithin : 0.0f) / (static_cast<float>(cPeriod) * v1)
                                * totalWeight2 / (totalWeight * totalWeight);
            const float contrast = variance - noise;
            score = candidates[c].acfStrength * sqrtf(contrast > 0.0f ? contrast : 0.0f);
        } else {
            float multiplierPenalty = sqrtf(static_cast<float>(candidates[c].multiplier));
            score = candidates[c].acfStrength * sqrtf(variance) / multiplierPenalty;
        }
        if (candidates[c].derived) score *= syncopatedCandidateScale;

        // Tempo prior on the BEAT lag (Ellis 2007-style log-Gaussian around
        // 120 BPM). ACF peaks at 1.5x / 2x the true beat lag are often as
        // strong as the beat itself on syncopated material; multiplied up to
        // bar length they produced 6-8-beat "cycles". The prior breaks those
        // ties toward musically common tempi without forbidding any.
        if (prm.priorBestBeat) {
            score *= interp.prior;
        } else if (tempoPriorWidth > 0.0f) {
            float beatLag = static_cast<float>(cPeriod) / static_cast<float>(candidates[c].multiplier);
            float oct = log2f(beatLag / (OSS_FRAMES_PER_MIN / 120.0f)) / tempoPriorWidth;
            score *= expf(-0.5f * oct * oct);
        }
        out.candScore[c] = score;

        if (score > bestScore) {
            // Phase from epoch-fold peak position (where the main accent falls).
            // Parabolic interpolation on the 3 bins around the peak gives sub-frame
            // precision (~0.3% vs ~3% integer-bin at 120 BPM). Same technique used
            // in the ACF peak finder. Handles wrap-around for peaks at bin 0.
            int peakBin = 0;
            float peakVal = fold[0];
            for (int j = 1; j < cPeriod; j++) {
                if (fold[j] > peakVal) { peakVal = fold[j]; peakBin = j; }
            }
            // Parabolic interpolation for sub-frame phase
            float refinedBin = static_cast<float>(peakBin);
            if (cPeriod >= 3) {
                int prev = (peakBin - 1 + cPeriod) % cPeriod;  // wrap-around
                int next = (peakBin + 1) % cPeriod;
                float denom = fold[prev] - 2.0f * fold[peakBin] + fold[next];
                if (fabsf(denom) > 1e-6f) {
                    float delta = 0.5f * (fold[prev] - fold[next]) / denom;
                    delta = clampf(delta, -0.5f, 0.5f);
                    refinedBin += delta;
                    if (refinedBin < 0.0f) refinedBin += cPeriod;
                }
            }

            bestScore = score;
            bestStrength = candidates[c].acfStrength;
            bestPeriod = cPeriod;
            bestAccentBin = refinedBin;
            bestSource = cSource;
            bestMultiplier = candidates[c].multiplier;
            bestDerived = candidates[c].derived;
        }
    }

    // (acfPeakStrength_ / periodicityStrength_ updates omitted: outputs only)
    out.strength = bestStrength;
    if (bestScore < 0.0f) { out.valid = false; return out; }

    // The fractional period (AudioTracker::acfRefinePeriod): the winner's, as pass 2 folded it.
    float periodF = refinePeriod(bestSource, bestPeriod, bestMultiplier, bestDerived);

    // --- Accent position from the TRANSIENT source ---
    // The winning period may come from the bass-energy or NN buffer, but
    // those are smooth/level-like: with a long (bar-level) period there are
    // only ~3-4 epochs in the buffer, recency weighting favours the newest,
    // and any loudness trend puts the fold maximum at the newest frames —
    // i.e. the "accent" tracked "now" and phase hovered just below 1.0
    // (measured on techno-dub-groove: 30% of the time in 0.9-1.0). The OSS
    // buffer is half-wave-rectified bass flux (kick onsets, no trend), so
    // its fold peak is where the kick actually lands in the cycle.
    if (ossCount_ >= bestPeriod * 2) {
        float* fold = scratchFold;
        memset(fold, 0, bestPeriod * sizeof(float));
        float totalWeight = 0.0f;
        int epochs = 0;
        // As the firmware (plan 4g): epochs at multiples of the fractional period, read between samples.
        const float step = foldFractional ? periodF : static_cast<float>(bestPeriod);
        for (float start = static_cast<float>(ossCount_ - bestPeriod); start >= 0.0f; start -= step) {
            float weight = expf(-plpDecayRate * epochs);
            for (int j = 0; j < bestPeriod; j++) {
                const float idx = start + j;
                const int i = static_cast<int>(idx);
                const float f = idx - static_cast<float>(i);
                fold[j] += (f > 0.0f ? ossLinear_[i] + f * (ossLinear_[i + 1] - ossLinear_[i]) : ossLinear_[i]) * weight;
            }
            totalWeight += weight;
            epochs++;
        }
        if (epochs >= 2 && totalWeight > 0.0f) {
            int peakBin = 0;
            float peakVal = fold[0];
            float mean = 0.0f;
            for (int j = 0; j < bestPeriod; j++) {
                mean += fold[j];
                if (fold[j] > peakVal) { peakVal = fold[j]; peakBin = j; }
            }
            mean /= bestPeriod;
            // Only trust a fold with a real peak (flat fold = no kick structure).
            if (peakVal > mean + 1e-6f) {
                float refined = static_cast<float>(peakBin);
                int prev = (peakBin - 1 + bestPeriod) % bestPeriod;
                int next = (peakBin + 1) % bestPeriod;
                float denom = fold[prev] - 2.0f * fold[peakBin] + fold[next];
                if (fabsf(denom) > 1e-9f) {
                    refined += clampf(0.5f * (fold[prev] - fold[next]) / denom, -0.5f, 0.5f);
                    if (refined < 0.0f) refined += bestPeriod;
                }
                bestAccentBin = refined;
            }
        }
    }

    float framesSinceAccent = static_cast<float>(bestPeriod - 1) - bestAccentBin;
    if (framesSinceAccent < 0.0f) framesSinceAccent += static_cast<float>(bestPeriod);
    float targetPhase = framesSinceAccent / periodF;
    targetPhase -= floorf(targetPhase);
    out.valid = true;
    out.period = bestPeriod;
    out.periodF = periodF;
    out.accentBin = bestAccentBin;
    out.targetPhase = targetPhase;
    out.source = bestSource;
    out.multiplier = bestMultiplier;
    return out;
}
