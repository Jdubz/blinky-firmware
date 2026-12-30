#include "SharedSpectralAnalysis.h"
#include "EventBands.h"
#include "../types/BlinkyAssert.h"
#include "../types/FiniteBits.h"
#include <math.h>
#include <string.h>

// CMSIS-DSP Radix-4 FFT — ~2x faster than ArduinoFFT's Radix-2 on Cortex-M4F.
// The library is already linked by the Seeeduino BSP (-larm_cortexM4lf_math).
// The parity harness (tests/parity/) links this file for pure feature-math
// validation and never calls process() — magnitudes are injected directly —
// so the FFT dependency is stubbed under BLINKY_PARITY_HARNESS.
#ifdef BLINKY_PARITY_HARNESS
// No FFT deps; computeFFT() body is also guarded below.
#elif defined(BLINKY_HOST_HARNESS)
// Host tracker harness (tests/tracker/): plain DFT below, no CMSIS.
#elif defined(BLINKY_PLATFORM_NRF52840)
#include <arm_math.h>
static arm_rfft_fast_instance_f32 rfftInstance;
static arm_rfft_fast_instance_f32 onsetRfftInstance;  // ONSET_FFT_SIZE, set up in begin()
#elif defined(BLINKY_PLATFORM_ESP32S3)
// ESP-DSP (Espressif's DSP library, bundled with arduino-esp32 as espressif__esp-dsp): its
// radix-2 complex FFT has an ESP32-S3 SIMD build (dsps_fft2r_fc32 -> _aes3). It replaced
// ArduinoFFT, whose generic radix-2 left the S3 slower than the nRF52840 at the same work
// (the onset latency budget, `json listener` prePickUs: 5.8 vs 5.3 ms). Only magnitudes are
// used downstream, so the FFTs agree up to float rounding.
#include "esp_dsp.h"
// Twiddles for the largest FFT here (the onset STFT); smaller FFTs use the same table. The
// S3's SIMD build (_aes3) loads 16 bytes at a time: both buffers must be 16-byte aligned.
alignas(16) static float dspTwiddles_[SpectralConstants::ONSET_FFT_SIZE];
alignas(16) static float dspWork_[2 * SpectralConstants::ONSET_FFT_SIZE];  // interleaved re, im
// Forward FFT of n real samples (n a power of two, <= ONSET_FFT_SIZE) into dspWork_ as
// interleaved complex bins 0..n-1 (bin k at [2k], [2k+1]). After dspInit() (begin()).
static void dspRealFft(const float* in, int n) {
    for (int i = 0; i < n; i++) {
        dspWork_[2 * i] = in[i];
        dspWork_[2 * i + 1] = 0.0f;
    }
    dsps_fft2r_fc32(dspWork_, n);
    dsps_bit_rev_fc32(dspWork_, n);
}
// One-time check against a direct DFT of a fixed signal (two tones and an offset, 256 points):
// a wrong FFT (layout, alignment, scaling) fails loudly here instead of quietly feeding the
// detector bad spectra.
static void dspSelfCheck() {
    constexpr int N = SpectralConstants::FFT_SIZE;
    static float x[N];
    for (int n = 0; n < N; n++) {
        x[n] = 0.25f + sinf(2.0f * 3.14159265f * 5.0f * n / N) +
               0.5f * cosf(2.0f * 3.14159265f * 37.0f * n / N);
    }
    dspRealFft(x, N);
    float worst = 0.0f;
    for (int k = 0; k < N / 2; k++) {
        double re = 0.0, im = 0.0;
        for (int n = 0; n < N; n++) {
            const double a = -2.0 * 3.14159265358979 * k * n / N;
            re += x[n] * cos(a);
            im += x[n] * sin(a);
        }
        const float ref = (float)sqrt(re * re + im * im);
        const float got = sqrtf(dspWork_[2 * k] * dspWork_[2 * k] + dspWork_[2 * k + 1] * dspWork_[2 * k + 1]);
        const float err = fabsf(got - ref);
        if (err > worst) worst = err;
    }
    // Peaks are N/2 = 128 (bin 5) and 64 (bin 37); float rounding stays far below 0.01.
    BLINKY_ASSERT(worst < 0.01f, "ESP-DSP FFT disagrees with a direct DFT (self-check)");
}
static void dspInit() {
    const esp_err_t err = dsps_fft2r_init_fc32(dspTwiddles_, SpectralConstants::ONSET_FFT_SIZE);
    BLINKY_ASSERT(err == ESP_OK, "ESP-DSP FFT init failed");
    dspSelfCheck();  // after a failed init too: it says how wrong the spectra are
}
#else
#error "SharedSpectralAnalysis: no FFT for this platform (add one; never a silent placeholder)"
#endif

// Band-weighted spectral flux constants.
// Weights emphasize rhythmically informative frequencies for BPM estimation.
// Each band's raw flux is normalized by its bin count before weighting,
// so these weights represent actual emphasis (not bin-count-scaled contribution).
// Band flux weights moved to SharedSpectralAnalysis public members (v74) for tuning.
// Previous hardcoded values: BASS=0.5, MID=0.2, HIGH=0.3
static constexpr float BASS_BIN_COUNT = static_cast<float>(
    SpectralConstants::BASS_MAX_BIN - SpectralConstants::BASS_MIN_BIN + 1);  // 6
static constexpr float MID_BIN_COUNT = static_cast<float>(
    SpectralConstants::MID_MAX_BIN - SpectralConstants::MID_MIN_BIN + 1);    // 26
static constexpr float HIGH_BIN_COUNT = static_cast<float>(
    SpectralConstants::NUM_BINS - SpectralConstants::HIGH_MIN_BIN);           // 95

// Mel filterbank bin boundaries — generated to match librosa.filters.mel(sr=16000,
// n_fft=256, n_mels=NUM_MEL_BANDS, fmin=MEL_MIN_FREQ, fmax=MEL_MAX_FREQ, htk=True,
// norm=None). MUST stay in sync with NUM_MEL_BANDS / MEL_MIN_FREQ / MEL_MAX_FREQ
// in SharedSpectralAnalysis.h — every change to those constants requires
// regenerating this table. The static_assert below catches mismatches at
// compile time; v33's regression (NUM_MEL_BANDS bumped 30 → 50 without
// regenerating the table) silently zero-filled bands 30-49 to {0,0,0}, all
// reading FFT bin 0 (DC) and producing identical mel ≈ 0.9 garbage. See
// ML_IMPROVEMENT_PLAN.md 2026-04-27 entry. Regenerate via:
//
//   import librosa, numpy as np
//   freqs = librosa.mel_frequencies(n_mels=N+2, fmin=FMIN, fmax=FMAX, htk=True)
//   bins = freqs * 256 / 16000     # FFT-256 / 16 kHz
//   for b in range(N):
//     print({floor(bins[b]), round(bins[b+1]), ceil(bins[b+2])})
static_assert(SpectralConstants::NUM_MEL_BANDS == 50
              && SpectralConstants::MEL_MIN_FREQ == 30.0f
              && SpectralConstants::MEL_MAX_FREQ == 8000.0f,
    "MEL_BANDS[] table below is only generated for 50 mel × 30-8000 Hz. "
    "Regenerate the table for the new triplet (and add the prior table to a "
    "branch if you need multi-config support).");
// 50 bands × 30-8000 Hz, 16 kHz / FFT-256 (Nyquist-spanning, v33+).
// This table, not an HTK filterbank, is the NN's front end: it is specified by
// tests/parity/spec/mel_frontend_v1.json (blinky_time's training builds its
// features from an identical copy), and CI (tests/parity/test_mel_contract.py,
// Mel Front End Contract job) fails if the two differ or if computeMelBandsFrom()
// stops producing tests/parity/spec/mel_golden_v1.npz.
// Changing it means a new spec version and a retrain (#295).
static constexpr MelBandDef MEL_BANDS[SpectralConstants::NUM_MEL_BANDS] = {
    {   0,   1,   2 },  // 0:     66 Hz center
    {   1,   2,   3 },  // 1:    105 Hz center
    {   1,   2,   3 },  // 2:    145 Hz center
    {   2,   3,   4 },  // 3:    187 Hz center
    {   2,   4,   5 },  // 4:    231 Hz center
    {   3,   4,   6 },  // 5:    277 Hz center
    {   4,   5,   7 },  // 6:    326 Hz center
    {   5,   6,   7 },  // 7:    377 Hz center
    {   6,   7,   8 },  // 8:    430 Hz center
    {   6,   8,   9 },  // 9:    487 Hz center
    {   7,   9,  10 },  // 10:    546 Hz center
    {   8,  10,  11 },  // 11:    608 Hz center
    {   9,  11,  12 },  // 12:    673 Hz center
    {  10,  12,  14 },  // 13:    741 Hz center
    {  11,  13,  15 },  // 14:    813 Hz center
    {  13,  14,  16 },  // 15:    888 Hz center
    {  14,  15,  17 },  // 16:    967 Hz center
    {  15,  17,  19 },  // 17:   1050 Hz center
    {  16,  18,  20 },  // 18:   1138 Hz center
    {  18,  20,  22 },  // 19:   1229 Hz center
    {  19,  21,  23 },  // 20:   1325 Hz center
    {  21,  23,  25 },  // 21:   1426 Hz center
    {  22,  25,  27 },  // 22:   1532 Hz center
    {  24,  26,  29 },  // 23:   1643 Hz center
    {  26,  28,  31 },  // 24:   1760 Hz center
    {  28,  30,  33 },  // 25:   1882 Hz center
    {  30,  32,  35 },  // 26:   2011 Hz center
    {  32,  34,  37 },  // 27:   2146 Hz center
    {  34,  37,  39 },  // 28:   2287 Hz center
    {  36,  39,  42 },  // 29:   2436 Hz center
    {  38,  41,  45 },  // 30:   2592 Hz center
    {  41,  44,  47 },  // 31:   2756 Hz center
    {  44,  47,  50 },  // 32:   2928 Hz center
    {  46,  50,  53 },  // 33:   3109 Hz center
    {  49,  53,  56 },  // 34:   3298 Hz center
    {  52,  56,  60 },  // 35:   3498 Hz center
    {  55,  59,  63 },  // 36:   3706 Hz center
    {  59,  63,  67 },  // 37:   3926 Hz center
    {  62,  66,  71 },  // 38:   4156 Hz center
    {  66,  70,  75 },  // 39:   4398 Hz center
    {  70,  74,  79 },  // 40:   4652 Hz center
    {  74,  79,  84 },  // 41:   4918 Hz center
    {  78,  83,  88 },  // 42:   5198 Hz center
    {  83,  88,  93 },  // 43:   5492 Hz center
    {  87,  93,  98 },  // 44:   5800 Hz center
    {  92,  98, 104 },  // 45:   6124 Hz center
    {  97, 103, 110 },  // 46:   6463 Hz center
    { 103, 109, 116 },  // 47:   6820 Hz center
    { 109, 115, 122 },  // 48:   7194 Hz center
    { 115, 121, 127 },  // 49:   7587 Hz center
};
// Every band in order and its centre bin inside the spectrum: the centre's weight is 1, so no band's weights sum to 0
// (a tail left out of the table reads {0, 0, 0}, which the order between bands refuses).
constexpr bool melBandsValid(int b) {
    return b == SpectralConstants::NUM_MEL_BANDS ||
           (MEL_BANDS[b].startBin <= MEL_BANDS[b].centerBin && MEL_BANDS[b].centerBin <= MEL_BANDS[b].endBin &&
            MEL_BANDS[b].centerBin > 0 && MEL_BANDS[b].centerBin < SpectralConstants::NUM_BINS &&
            (b == 0 || MEL_BANDS[b].centerBin >= MEL_BANDS[b - 1].centerBin) && melBandsValid(b + 1));
}
static_assert(melBandsValid(0), "MEL_BANDS[]: a band out of order, outside the spectrum or missing");

// SuperFlux filterbank edges (onset STFT bins): band m is the triangle
// EDGES[m] .. EDGES[m+1] (peak 1, not area-normalised) .. EDGES[m+2].
// Generated: centres 62.5 * 2^(i/24) Hz up to 8 kHz, rounded to bins
// (31.25 Hz each), clipped to 1..255, duplicates removed (numpy):
//   c = 62.5 * 2.0 ** (np.arange(0, np.log2(8000 / 62.5) * 24 + 1) / 24)
//   np.unique(np.clip(np.round(c / 31.25).astype(int), 1, 255))
static constexpr uint8_t SUPERFLUX_EDGES[] = {
    2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
    27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 43, 44, 45, 47, 48, 49, 51, 52, 54,
    55, 57, 59, 60, 62, 64, 66, 68, 70, 72, 74, 76, 78, 81, 83, 85, 88, 91, 93, 96, 99, 102, 105,
    108, 111, 114, 117, 121, 124, 128, 132, 136, 140, 144, 148, 152, 157, 161, 166, 171, 176, 181,
    186, 192, 197, 203, 209, 215, 222, 228, 235, 242, 249, 255,
};
static_assert(sizeof(SUPERFLUX_EDGES) == SpectralConstants::SUPERFLUX_BANDS + 2,
              "SUPERFLUX_EDGES must have SUPERFLUX_BANDS + 2 entries (regenerate the table)");
static_assert(SUPERFLUX_EDGES[SpectralConstants::SUPERFLUX_BANDS + 1] < SpectralConstants::ONSET_NUM_BINS,
              "SUPERFLUX_EDGES must stay below the onset STFT's Nyquist bin");
// Voting bands end at the last centre <= 5 kHz (bin 160): band m is centred
// on SUPERFLUX_EDGES[m + 1].
static_assert(SUPERFLUX_EDGES[SpectralConstants::SUPERFLUX_ONSET_BANDS] <= 160 &&
              SUPERFLUX_EDGES[SpectralConstants::SUPERFLUX_ONSET_BANDS + 1] > 160,
              "SUPERFLUX_ONSET_BANDS must end at the last band centred <= 5 kHz");

// Onset STFT tables, filled by begin(): the Hann window (numpy's
// np.hanning, as in the SuperFlux reference code; not normalised: lambda is
// on the paper's scale, see superFluxLambda) and the triangle weights of
// each band's interior bins lo < k < hi, flattened.
static constexpr int SUPERFLUX_WEIGHTS_MAX = 2 * SpectralConstants::ONSET_NUM_BINS;
static float onsetWindow_[SpectralConstants::ONSET_FFT_SIZE];
static float superFluxWeights_[SUPERFLUX_WEIGHTS_MAX];
static bool onsetTablesReady_ = false;

SharedSpectralAnalysis::SharedSpectralAnalysis()
    : sampleBuffer_{}
    , sampleCount_(0)
    , writeIndex_(0)
    , vReal_{}
    , vImag_{}
    , magnitudes_{}
    , preWhitenMagnitudes_{}
    , prevMagnitudes_{}
    , prevRawMagnitudes_{}
    , melBands_{}
    , rawMelBands_{}
    , linearMelBands_{}
    , linearMelInvWeightSum_{}
    , melRunningMax_{}
    , smoothedGainDb_(0.0f)
    , frameRmsDb_(-200.0f)
    , totalEnergy_(0.0f)
    , spectralCentroid_(0.0f)
    , spectralFlux_(0.0f)
    , bassFlux_(0.0f)
    , rawSpectralFlux_(0.0f)
    , onsetRing_{}
    , onsetWrite_(0)
    , onsetIn_{}
    , onsetOut_{}
    , onsetMag_{}
    , superFlux_{}
    , prevBands_{}
    , hasPrevOnsetFrame_(false)
    , onsetSpliceFrames_(0)
    , rawCentroid_(0.0f)
    , rawCrest_(0.0f)
    , rawRolloff_(0.0f)
    , rawHFC_(0.0f)
    , rawFlatness_(0.0f)
    , frameReady_(false)
    , hasPrevFrame_(false)
    , frameCount_(0)
{
}

void SharedSpectralAnalysis::begin() {
    // Precompute inverse weight sums for linear mel band computation (PCEN).
    // Weights are constant (triangular filterbank from MEL_BANDS[]).
    // Every band's weights sum to at least 1 (melBandsValid, a static_assert), so the division is safe.
    for (int band = 0; band < SpectralConstants::NUM_MEL_BANDS; band++) {
        const MelBandDef& def = MEL_BANDS[band];
        float weightSum = 0.0f;
        for (int bin = def.startBin; bin <= def.endBin && bin < SpectralConstants::NUM_BINS; bin++) {
            float weight;
            if (bin <= def.centerBin) {
                weight = (def.centerBin > def.startBin)
                    ? (float)(bin - def.startBin) / (def.centerBin - def.startBin) : 1.0f;
            } else {
                weight = (def.endBin > def.centerBin)
                    ? 1.0f - (float)(bin - def.centerBin) / (def.endBin - def.centerBin) : 1.0f;
            }
            weightSum += weight;
        }
        linearMelInvWeightSum_[band] = 1.0f / weightSum;
    }

    // Onset STFT tables (#178).
    constexpr int N = SpectralConstants::ONSET_FFT_SIZE;
    for (int n = 0; n < N; n++) {
        onsetWindow_[n] = (0.5f - 0.5f * cosf(2.0f * 3.14159265f * n / (N - 1))) / 32768.0f;
    }
    int w = 0;
    for (int m = 0; m < SpectralConstants::SUPERFLUX_BANDS; m++) {
        const int lo = SUPERFLUX_EDGES[m], c = SUPERFLUX_EDGES[m + 1], hi = SUPERFLUX_EDGES[m + 2];
        for (int k = lo + 1; k < hi; k++) {
            BLINKY_ASSERT(w < SUPERFLUX_WEIGHTS_MAX, "SuperFlux weight table overflow");
            superFluxWeights_[w++] = (k <= c) ? static_cast<float>(k - lo) / static_cast<float>(c - lo)
                                              : static_cast<float>(hi - k) / static_cast<float>(hi - c);
        }
    }
#if defined(BLINKY_PLATFORM_NRF52840) && !defined(BLINKY_PARITY_HARNESS) && !defined(BLINKY_HOST_HARNESS)
    BLINKY_ASSERT(arm_rfft_fast_init_f32(&rfftInstance, SpectralConstants::FFT_SIZE) == ARM_MATH_SUCCESS,
                  "mel rfft init failed");
    BLINKY_ASSERT(arm_rfft_fast_init_f32(&onsetRfftInstance, N) == ARM_MATH_SUCCESS,
                  "onset rfft init failed");
#elif defined(BLINKY_PLATFORM_ESP32S3) && !defined(BLINKY_PARITY_HARNESS) && !defined(BLINKY_HOST_HARNESS)
    dspInit();  // the FFT twiddles, once, here rather than on the first frame
#endif
    onsetTablesReady_ = true;
    reset();
}

void SharedSpectralAnalysis::reset() {
    sampleCount_ = 0;
    writeIndex_ = 0;
    frameReady_ = false;
    hasPrevFrame_ = false;
    totalEnergy_ = 0.0f;
    spectralCentroid_ = 0.0f;

    // Clear all buffers
    for (int i = 0; i < SpectralConstants::FFT_SIZE; i++) {
        sampleBuffer_[i] = 0;
        vReal_[i] = 0.0f;
        vImag_[i] = 0.0f;
    }
    for (int i = 0; i < SpectralConstants::NUM_BINS; i++) {
        magnitudes_[i] = 0.0f;
        preWhitenMagnitudes_[i] = 0.0f;
        prevMagnitudes_[i] = 0.0f;
        prevRawMagnitudes_[i] = 0.0f;
    }
    for (int i = 0; i < BASS_MEL_BANDS; i++) {
        melBands_[i] = 0.0f;
        melRunningMax_[i] = 0.0f;
    }
    rawMelFrame_ = NO_FRAME;
    smoothedGainDb_ = 0.0f;
    frameRmsDb_ = -200.0f;
    frameMeanAbs_ = 0.0f;
    spectralFlux_ = 0.0f;
    bassFlux_ = 0.0f;
    rawSpectralFlux_ = 0.0f;
    for (int i = 0; i < SpectralConstants::ONSET_RING_SIZE; i++) onsetRing_[i] = 0;
    onsetWrite_ = 0;
    for (int i = 0; i < SpectralConstants::ONSET_FRAMES_PER_FRAME; i++) superFlux_[i] = 0.0f;
    memset(prevBands_, 0, sizeof prevBands_);
    onsetNoise_.reset();
    hasPrevOnsetFrame_ = false;
    onsetSpliceFrames_ = 0;
}

bool SharedSpectralAnalysis::addSamples(const int16_t* samples, int count) {
    int i = 0;
    for (; i < count && sampleCount_ < SpectralConstants::FFT_SIZE; i++) {
        sampleBuffer_[writeIndex_] = samples[i];
        writeIndex_ = (writeIndex_ + 1) % SpectralConstants::FFT_SIZE;
        sampleCount_++;
    }
    // Samples beyond window capacity are lost — the next window would no
    // longer be contiguous with this one. Callers must size reads with
    // samplesNeeded(); a nonzero counter means a caller regressed.
    if (i < count) {
        accumulatorOverflowSamples_ += (uint32_t)(count - i);
        BLINKY_ASSERT_ONCE(false, "SharedSpectralAnalysis::addSamples overflow (read sized past samplesNeeded)");
    }
    return sampleCount_ >= SpectralConstants::FFT_SIZE;
}

void SharedSpectralAnalysis::process() {
    if (sampleCount_ < SpectralConstants::FFT_SIZE) {
        return;  // Not enough samples
    }

    // Copy samples to vReal_, starting from oldest sample in ring buffer
    uint32_t sumAbs = 0;  // at most FFT_SIZE * 32768: fits
    for (int i = 0; i < SpectralConstants::FFT_SIZE; i++) {
        int idx = (writeIndex_ + i) % SpectralConstants::FFT_SIZE;
        const int32_t s = sampleBuffer_[idx];
        sumAbs += static_cast<uint32_t>(s < 0 ? -s : s);
        // Normalize int16 to float (-1.0 to 1.0)
        vReal_[i] = sampleBuffer_[idx] / 32768.0f;
        vImag_[i] = 0.0f;
        // The same samples, in order, into the onset STFT's history.
        onsetRing_[onsetWrite_] = sampleBuffer_[idx];
        onsetWrite_ = (onsetWrite_ + 1) % SpectralConstants::ONSET_RING_SIZE;
    }
    // AdaptiveMic's arithmetic (consumeISR, update): float mean, then / 32768.
    frameMeanAbs_ = (static_cast<float>(sumAbs) / static_cast<float>(SpectralConstants::FFT_SIZE)) / 32768.0f;

    // SuperFlux on the onset STFT (#178): ONSET_FRAMES_PER_FRAME frames, one
    // hop apart, the last ending at this frame's newest sample.
    // The fine cost clock (ISystemTime::costTicks; audio/CostWindow.h), wall time in us.
    const uint32_t onsetT0 = clock_->costTicks();
    for (int j = 0; j < SpectralConstants::ONSET_FRAMES_PER_FRAME; j++) {
        computeOnsetFrame((ONSET_FRAMES_LAST - j) * SpectralConstants::ONSET_HOP, j);
    }
    {
        const uint32_t dt = (clock_->costTicks() - onsetT0) / clock_->costTicksPerUs();
        onsetUsSum_ += dt;
        onsetUsCount_++;
        if (dt > onsetUsMax_) onsetUsMax_ = dt;
        const uint32_t now = clock_->millis();
        if (now - onsetWindowStartMs_ >= ONSET_TIMING_WINDOW_MS) {
            onsetUsMean_ = onsetUsSum_ / onsetUsCount_;
            onsetUsMaxClosed_ = onsetUsMax_;
            onsetUsSum_ = onsetUsCount_ = onsetUsMax_ = 0;
            onsetWindowStartMs_ = now;
        }
    }

    // Apply windowing
    applyHammingWindow();

    // Compute FFT
    computeFFT();

    // Extract magnitudes and phases from FFT output
    computeMagnitudesAndPhases();

    // Save the magnitudes BEFORE compressor/whitening for the
    // features that handle their own normalisation (raw mels, SuperFlux).
    for (int i = 0; i < SpectralConstants::NUM_BINS; i++) {
        preWhitenMagnitudes_[i] = magnitudes_[i];
    }

    // Compute raw SuperFlux + save previous-frame buffer. Extracted into a
    // helper so tests/parity/ can invoke it on injected magnitudes without
    // re-running the full process() pipeline.
    computeRawSpectralFluxAndSavePrev();

    // Phase 2a shape features (centroid, crest, rolloff, HFC) on pre-compressor
    // magnitudes. Must run BEFORE applyCompressor() so values match the Python
    // reference (ml-training/analysis/features.py), which computes on raw STFT.
    computeShapeFeaturesRaw();

    // Frame-level soft-knee compression (normalizes gross signal level)
    applyCompressor();

    // Compute derived features (energy, centroid) from compressed magnitudes
    // NOTE: totalEnergy_ and spectralCentroid_ reflect compressed-but-not-whitened
    // magnitudes, which getMagnitudes() also returns (no per-bin whitening, #182).
    computeDerivedFeatures();

    // Band-weighted spectral flux (energy synthesis, pickOnset presence and
    // bass ratio; onset detection uses getSuperFlux()), from
    // compressed-but-not-whitened magnitudes.
    // Using compressed (not whitened) magnitudes preserves absolute transient contrast.
    // Per-bin whitening (running max, 5s decay) would normalize away the peaks
    // that ACF needs for periodicity detection.
    //
    // Band weighting emphasizes rhythmically important frequencies:
    //   Bass (bins 1-6, 62-375 Hz): kicks — strongest periodic signal
    //   High (bins 33-127, 2-8 kHz): snares, hi-hats — transient markers
    //   Mid (bins 7-32, 437-2000 Hz): vocals, pads — less rhythmic
    if (hasPrevFrame_) {
        float bassFlux = 0.0f, midFlux = 0.0f, highFlux = 0.0f;
        for (int i = 1; i < SpectralConstants::NUM_BINS; i++) {  // skip DC
            // SuperFlux (Bock & Widmer 2013): 3-wide frequency max filter on
            // previous frame absorbs slow harmonic shifts (vibrato, chord
            // changes) into the reference. Only sharp broadband transients
            // (kicks, snares) produce positive flux.
            float ref = prevMagnitudes_[i];
            if (i > 1) ref = fmaxf(ref, prevMagnitudes_[i - 1]);
            if (i < SpectralConstants::NUM_BINS - 1) ref = fmaxf(ref, prevMagnitudes_[i + 1]);
            float diff = magnitudes_[i] - ref;
            if (diff > 0.0f) {
                if (i <= SpectralConstants::BASS_MAX_BIN)
                    bassFlux += diff;
                else if (i <= SpectralConstants::MID_MAX_BIN)
                    midFlux += diff;
                else
                    highFlux += diff;
            }
        }
        // Normalize each band by its bin count so the weights reflect
        // actual emphasis rather than bin-count dominance (bass=6, mid=26,
        // high=95 bins — without normalization, high band would dominate).
        bassFlux_ = bassFlux / BASS_BIN_COUNT;
        float normMidFlux = midFlux / MID_BIN_COUNT;
        float normHighFlux = highFlux / HIGH_BIN_COUNT;
        highFlux_ = normHighFlux;
        spectralFlux_ = bassFluxWeight * bassFlux_
                       + midFluxWeight * normMidFlux
                       + highFluxWeight * normHighFlux;
    } else {
        spectralFlux_ = 0.0f;
        bassFlux_ = 0.0f;
        highFlux_ = 0.0f;
    }

    computeSnareBandFlux();

    // Save compressed magnitudes for next frame's flux computation.
    // Must happen AFTER flux computation.
    savePrevCompressedMagnitudes();

    // --- Mel bands ---
    // Computed from the compressed (un-whitened) bin magnitudes, then
    // whitened per band (whitenMelBands: running max, coarse and perceptual).
    // Whitening bins before aggregating would lose the relative energy between
    // bins within a band. (Per-bin whitening of the FFT bins was removed in
    // #182: its output was never read.)
    computeMelBands();
    whitenMelBands();

    // Mark frame as ready
    frameReady_ = true;
    frameCount_++;
    hasPrevFrame_ = true;

    // Reset sample buffer for next frame
    sampleCount_ = 0;
}

// Precomputed Hamming window (avoids cosf() per sample every frame)
static float hammingWindow_[SpectralConstants::FFT_SIZE];
static bool hammingInitialized_ = false;

static void initHammingWindow() {
    if (hammingInitialized_) return;
    const float alpha = 0.54f;
    const float beta = 0.46f;
    const float twoPiOverN = 2.0f * 3.14159265f / (SpectralConstants::FFT_SIZE - 1);
    for (int i = 0; i < SpectralConstants::FFT_SIZE; i++) {
        hammingWindow_[i] = alpha - beta * cosf(twoPiOverN * i);
    }
    hammingInitialized_ = true;
}

void SharedSpectralAnalysis::applyHammingWindow() {
    initHammingWindow();
    for (int i = 0; i < SpectralConstants::FFT_SIZE; i++) {
        vReal_[i] *= hammingWindow_[i];
    }
}

void SharedSpectralAnalysis::computeFFT() {
#ifdef BLINKY_PARITY_HARNESS
    // Parity harness injects magnitudes directly — this path is never hit
    // in harness builds. Assert loudly if it is, to catch test misuse.
    BLINKY_ASSERT_ONCE(false, "FFT called in the parity harness");
#elif defined(BLINKY_HOST_HARNESS)
    // Host tracker harness: direct real DFT (O(N^2), fine off-device).
    // Same layout the CMSIS branch produces: bins 0..NUM_BINS-1 in
    // vReal_/vImag_, DC imaginary = 0.
    {
        static constexpr int N = SpectralConstants::FFT_SIZE;
        float re[SpectralConstants::NUM_BINS], im[SpectralConstants::NUM_BINS];
        static double tw[SpectralConstants::NUM_BINS][N][2];   // the same doubles the loop would compute, once
        static bool twReady = false;
        if (!twReady) {
            for (int k = 0; k < SpectralConstants::NUM_BINS; k++) {
                for (int n = 0; n < N; n++) {
                    const double ang = -2.0 * 3.14159265358979323846 * k * n / N;
                    tw[k][n][0] = cos(ang);
                    tw[k][n][1] = sin(ang);
                }
            }
            twReady = true;
        }
        for (int k = 0; k < SpectralConstants::NUM_BINS; k++) {
            double sr = 0.0, si = 0.0;
            for (int n = 0; n < N; n++) {
                sr += vReal_[n] * tw[k][n][0];
                si += vReal_[n] * tw[k][n][1];
            }
            re[k] = (float)sr; im[k] = (float)si;
        }
        for (int k = 0; k < SpectralConstants::NUM_BINS; k++) { vReal_[k] = re[k]; vImag_[k] = im[k]; }
        vImag_[0] = 0.0f;
    }
#elif defined(BLINKY_PLATFORM_NRF52840)
    // CMSIS-DSP Radix-4 real FFT — hardware-optimized for Cortex-M4F.
    // arm_rfft_fast_f32 operates in-place: input is real samples in vReal_,
    // output is interleaved complex [Re0, Re(N/2), Re1, Im1, Re2, Im2, ...].
    // rfft needs a separate output buffer (cannot be truly in-place for real FFT)
    float fftOutput[SpectralConstants::FFT_SIZE];
    arm_rfft_fast_f32(&rfftInstance, vReal_, fftOutput, 0);

    // Unpack interleaved complex output into separate real/imag arrays.
    // CMSIS format: [DC_real, Nyquist_real, Re1, Im1, Re2, Im2, ...]
    vReal_[0] = fftOutput[0];   // DC component (real only)
    vImag_[0] = 0.0f;
    for (int i = 1; i < SpectralConstants::NUM_BINS; i++) {
        vReal_[i] = fftOutput[2 * i];
        vImag_[i] = fftOutput[2 * i + 1];
    }
#elif defined(BLINKY_PLATFORM_ESP32S3)
    // ESP-DSP complex FFT of the real frame: bins 0..NUM_BINS-1, DC imaginary = 0 (the CMSIS
    // branch's layout).
    dspRealFft(vReal_, SpectralConstants::FFT_SIZE);
    for (int i = 0; i < SpectralConstants::NUM_BINS; i++) {
        vReal_[i] = dspWork_[2 * i];
        vImag_[i] = dspWork_[2 * i + 1];
    }
    vImag_[0] = 0.0f;
#endif
}

void SharedSpectralAnalysis::computeMagnitudesAndPhases() {
    // Compute magnitude and phase for each frequency bin
    // Only need first half (bins 0 to NUM_BINS-1) due to symmetry.
    // Finite by construction (int16 samples through an FFT). A NaN or Inf from an upstream bug goes on as it is, and
    // the frame's sums say so (computeShapeFeaturesRaw, computeDerivedFeatures): never replaced by a 0.
    for (int i = 0; i < SpectralConstants::NUM_BINS; i++) {
        const float real = vReal_[i];
        const float imag = vImag_[i];
        magnitudes_[i] = sqrtf(real * real + imag * imag);
        // (Per-bin phase via atan2f was computed here for every frame but
        // had no consumer — removed b208, ~128 atan2f/frame.)
    }
}

void SharedSpectralAnalysis::computeOnsetFrame(int endOffset, int slot) {
    // One onset STFT frame (#178): the ONSET_FFT_SIZE samples ending
    // endOffset samples before the newest, Hann-windowed (right-aligned at
    // the frame's newest sample, as in Boeck et al. DAFx-12), then SuperFlux.
    BLINKY_ASSERT_ONCE(onsetTablesReady_, "onset STFT used before SharedSpectralAnalysis::begin()");
    constexpr int N = SpectralConstants::ONSET_FFT_SIZE;
    constexpr int R = SpectralConstants::ONSET_RING_SIZE;
    const int first = onsetWrite_ - endOffset - N + 2 * R;  // + 2R keeps it non-negative
    // onsetWindow_ carries the int16 scale (1 / 32768, a power of two: the same floats as dividing first).
    for (int n = 0, i = first % R; n < N; n++) {
        onsetIn_[n] = static_cast<float>(onsetRing_[i]) * onsetWindow_[n];
        if (++i == R) i = 0;
    }
    computeOnsetFFT();
    // onsetOut_ is in CMSIS rfft layout: [Re0, Re(N/2), Re1, Im1, ...].
    // The bins the bands below read: the first band's edge has weight 0, and so has the last one's.
    static_assert(SUPERFLUX_EDGES[SpectralConstants::SUPERFLUX_ONSET_BANDS + 2] <
                      SpectralConstants::ONSET_NUM_BINS, "the onset bands stay below Nyquist");
    for (int k = SUPERFLUX_EDGES[0] + 1; k < SUPERFLUX_EDGES[SpectralConstants::SUPERFLUX_ONSET_BANDS + 2]; k++) {
        const float re = onsetOut_[2 * k], im = onsetOut_[2 * k + 1];
        onsetMag_[k] = sqrtf(re * re + im * im);
    }

    constexpr int BANDS = SpectralConstants::SUPERFLUX_ONSET_BANDS + 1;   // the voting bands and the top one's neighbour
    static_assert(BANDS <= SpectralConstants::SUPERFLUX_BANDS, "the +-1 band max filter reads band SUPERFLUX_ONSET_BANDS");
    float bands[BANDS];
    int w = 0;
    float total = 0.0f;  // a NaN or Inf in any band reaches it; the flux below would drop it (r > 1 is false)
    for (int m = 0; m < BANDS; m++) {
        const int lo = SUPERFLUX_EDGES[m], hi = SUPERFLUX_EDGES[m + 2];
        // Edge bins have weight 0: only lo < k < hi contribute.
        float sum = 0.0f;
        for (int k = lo + 1; k < hi; k++) sum += onsetMag_[k] * superFluxWeights_[w++];
        bands[m] = sum;
        total += sum;
    }
    BLINKY_ASSERT_ONCE(finiteBits(total), "onset spectrum non-finite");
    float flux = 0.0f;
    const bool spliced = onsetSpliceFrames_ > 0;  // markDiscontinuity()
    if (spliced) onsetSpliceFrames_--;
    if (hasPrevOnsetFrame_ && !spliced) {
        // Reference = previous onset frame (one hop back: the paper's ratio-0.5 rule) max-filtered over +-1 band
        // (vibrato suppression); half-wave rectified, summed unweighted over the voting bands (<= 5 kHz).
        // Each band's rise is log10((S + R) / (P + R)), R = 1 / lambda + ONSET_NOISE_WEIGHT * its noise floor
        // (per-channel energy normalisation's compression against the band's own background, Wang et al. 2017 and
        // Lostanlen et al. 2019, with Martin's minimum as the background; plan 5.3o). With no floor that is
        // log10(lambda S + 1) - log10(lambda P + 1). The rises are summed as one log of the product: a division a band, not a log (~100 logs a step on the M4's
        // FPU, which has no log). A ratio is at most lambda * S + 1 < 1e8, so the product stays finite below the flush.
        const float eps = 1.0f / superFluxLambda;
        float product = 1.0f;
        for (int m = 0; m < SpectralConstants::SUPERFLUX_ONSET_BANDS; m++) {
            float ref = fmaxf(prevBands_[m], prevBands_[m + 1]);
            if (m > 0) ref = fmaxf(ref, prevBands_[m - 1]);
            if (bands[m] <= ref) continue;
            const float r = eps + ONSET_NOISE_WEIGHT * onsetNoise_.floor(m);
            product *= (bands[m] + r) / (ref + r);
            if (product > 1e25f) { flux += log10f(product); product = 1.0f; }
        }
        flux += log10f(product);
    }
    superFlux_[slot] = flux;
    // A window over a discontinuity isn't the room's: it says nothing about the noise.
    if (!spliced) onsetNoise_.step(bands);
    for (int m = 0; m < BANDS; m++) prevBands_[m] = bands[m];
    hasPrevOnsetFrame_ = !spliced;
}

void SharedSpectralAnalysis::computeOnsetFFT() {
#ifdef BLINKY_PARITY_HARNESS
    // The parity harness never calls process() (magnitudes are injected).
    BLINKY_ASSERT_ONCE(false, "onset FFT called in the parity harness");
#elif defined(BLINKY_HOST_HARNESS)
    // Host tracker harness: iterative radix-2 complex FFT in double, packed
    // into the CMSIS rfft layout the device branch produces.
    constexpr int N = SpectralConstants::ONSET_FFT_SIZE;
    static double tw[N / 2][2];
    static bool twReady = false;
    if (!twReady) {
        for (int k = 0; k < N / 2; k++) {
            tw[k][0] = cos(-2.0 * 3.14159265358979323846 * k / N);
            tw[k][1] = sin(-2.0 * 3.14159265358979323846 * k / N);
        }
        twReady = true;
    }
    double re[N], im[N];
    for (int n = 0; n < N; n++) { re[n] = onsetIn_[n]; im[n] = 0.0; }
    for (int i = 1, j = 0; i < N; i++) {  // bit-reversal permutation
        int bit = N >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { const double t = re[i]; re[i] = re[j]; re[j] = t; }
    }
    for (int len = 2; len <= N; len <<= 1) {
        const int step = N / len;
        for (int i = 0; i < N; i += len) {
            for (int k = 0; k < len / 2; k++) {
                const double wr = tw[k * step][0], wi = tw[k * step][1];
                const int a = i + k, b = i + k + len / 2;
                const double xr = re[b] * wr - im[b] * wi, xi = re[b] * wi + im[b] * wr;
                re[b] = re[a] - xr; im[b] = im[a] - xi;
                re[a] += xr; im[a] += xi;
            }
        }
    }
    onsetOut_[0] = (float)re[0];
    onsetOut_[1] = (float)re[N / 2];
    for (int k = 1; k < N / 2; k++) {
        onsetOut_[2 * k] = (float)re[k];
        onsetOut_[2 * k + 1] = (float)im[k];
    }
#elif defined(BLINKY_PLATFORM_NRF52840)
    // CMSIS-DSP real FFT (modifies its input).
    arm_rfft_fast_f32(&onsetRfftInstance, onsetIn_, onsetOut_, 0);
#elif defined(BLINKY_PLATFORM_ESP32S3)
    // ESP-DSP, packed to the CMSIS rfft layout: [Re0, Re(N/2), Re1, Im1, ...].
    constexpr int N = SpectralConstants::ONSET_FFT_SIZE;
    dspRealFft(onsetIn_, N);
    onsetOut_[0] = dspWork_[0];
    onsetOut_[1] = dspWork_[2 * (N / 2)];
    for (int k = 1; k < N / 2; k++) {
        onsetOut_[2 * k] = dspWork_[2 * k];
        onsetOut_[2 * k + 1] = dspWork_[2 * k + 1];
    }
#endif
}

void SharedSpectralAnalysis::computeMelBandsFrom(const float* inputMagnitudes, float* outputMelBands, int bands) {
    // Apply triangular mel filterbank to magnitude spectrum and log-compress.
    // Shared implementation for both compressed (melBands_) and raw (rawMelBands_) paths: the lowest `bands` bands.

    for (int band = 0; band < bands; band++) {
        const MelBandDef& def = MEL_BANDS[band];
        float sum = 0.0f;
        float weightSum = 0.0f;

        // Rising edge: start to center
        // The start and end bins carry weight 0, so band 0 ({0,1,2}) reads bin 1
        // alone. The (centerBin > startBin) guard gives weight 1 to a band whose
        // start equals its centre, and avoids a division by zero.
        for (int bin = def.startBin; bin <= def.centerBin && bin < SpectralConstants::NUM_BINS; bin++) {
            float weight = (def.centerBin > def.startBin)
                ? (float)(bin - def.startBin) / (def.centerBin - def.startBin)
                : 1.0f;
            sum += inputMagnitudes[bin] * weight;
            weightSum += weight;
        }

        // Falling edge: center to end
        for (int bin = def.centerBin + 1; bin <= def.endBin && bin < SpectralConstants::NUM_BINS; bin++) {
            float weight = (def.endBin > def.centerBin)
                ? 1.0f - (float)(bin - def.centerBin) / (def.endBin - def.centerBin)
                : 1.0f;
            sum += inputMagnitudes[bin] * weight;
            weightSum += weight;
        }

        float bandEnergy = sum / weightSum;  // weightSum >= 1 (melBandsValid)

        // Special-case silence to ensure mel bands are truly zero. Training
        // reproduces this (ml-training/spec/mel_frontend_v1.json, #295).
        const float silenceThreshold = 1e-6f;
        if (bandEnergy < silenceThreshold) {
            outputMelBands[band] = 0.0f;
            continue;
        }

        // Log compression: map [-MEL_DB_RANGE, 0] dB to [0, 1]
        const float epsilon = 1e-7f;  // Above ARM Cortex-M4 denormal range
        float logEnergy = 10.0f * log10f(bandEnergy + epsilon);
        logEnergy = (logEnergy + SpectralConstants::MEL_DB_RANGE)
                  / SpectralConstants::MEL_DB_RANGE;

        outputMelBands[band] = clamp01(logEnergy);
    }
}

void SharedSpectralAnalysis::computeMelBands() {
    computeMelBandsFrom(magnitudes_, melBands_, BASS_MEL_BANDS);
}

void SharedSpectralAnalysis::computeRawMelBands() const {
    // Compute mel bands from raw (pre-compressor) magnitudes.
    // Uses preWhitenMagnitudes_ saved before applyCompressor().
    computeMelBandsFrom(preWhitenMagnitudes_, rawMelBands_, SpectralConstants::NUM_MEL_BANDS);
    rawMelFrame_ = frameCount_;

    // Saturation telemetry: raw mels clamp at 1.0 (0 dB re magnitude 1.0).
    // A loud bass tone pins its band, after which kicks stop changing it —
    // the NN loses low-band contrast at high SPL. Counted, not corrected:
    // a fix (digital pre-gain / PCEN) has to be mirrored in training.
    for (int band = 0; band < SpectralConstants::NUM_MEL_BANDS; band++) {
        if (rawMelBands_[band] >= 0.99f) rawMelSaturated_++;
    }
    rawMelTotal_ += SpectralConstants::NUM_MEL_BANDS;
    // Keep the ratio, avoid uint32 wrap (~16 days of uptime at 50 bands).
    if (rawMelTotal_ >= 0x80000000u) {
        rawMelTotal_ >>= 1;
        rawMelSaturated_ >>= 1;
    }

    // Also store linear mel energy (before log compression) for PCEN.
    // Uses precomputed invWeightSum_ to avoid per-frame weight sum + division.
    for (int band = 0; band < SpectralConstants::NUM_MEL_BANDS; band++) {
        const MelBandDef& def = MEL_BANDS[band];
        float sum = 0.0f;
        for (int bin = def.startBin; bin <= def.endBin && bin < SpectralConstants::NUM_BINS; bin++) {
            float weight;
            if (bin <= def.centerBin) {
                weight = (def.centerBin > def.startBin)
                    ? (float)(bin - def.startBin) / (def.centerBin - def.startBin) : 1.0f;
            } else {
                weight = (def.endBin > def.centerBin)
                    ? 1.0f - (float)(bin - def.centerBin) / (def.endBin - def.centerBin) : 1.0f;
            }
            sum += preWhitenMagnitudes_[bin] * weight;
        }
        linearMelBands_[band] = sum * linearMelInvWeightSum_[band];
    }
}

void SharedSpectralAnalysis::whitenMelBands() {
    // Adaptive whitening on mel bands (Stowell & Plumbley 2007 adapted)
    //
    // Each mel band is normalized by its recent running maximum.
    // This makes change-based detectors (SpectralFlux, Novelty) invariant
    // to sustained spectral content: a pad holding a chord will have
    // whitened mel bands near 1.0, and only NEW spectral changes will spike.
    //
    // Applied to mel bands (not raw magnitudes) because:
    // - HFC/ComplexDomain need raw magnitudes for absolute energy metrics
    // - Mel bands are perceptually meaningful (26 bands vs 128 bins)
    // - Log-compression is already applied, so whitening operates in dB space

    const float decay = 0.97f;   // Running max decay per spectral frame (time constant ~0.53 s at 62.5 fps)
    const float floor = 0.01f;   // Floor at -54dB normalized (avoids amplifying noise)

    for (int i = 0; i < BASS_MEL_BANDS; i++) {
        float current = melBands_[i];

        // Update running max: max(decayed previous, current)
        float decayedMax = melRunningMax_[i] * decay;
        melRunningMax_[i] = (current > decayedMax) ? current : decayedMax;

        // Whiten: normalize by running max
        float maxVal = (melRunningMax_[i] > floor) ? melRunningMax_[i] : floor;
        melBands_[i] = current / maxVal;
    }
}

void SharedSpectralAnalysis::applyCompressor() {
    // Always compute frame RMS for debug monitoring
    float sumSq = 0.0f;
    for (int i = 1; i < SpectralConstants::NUM_BINS; i++) {
        sumSq += magnitudes_[i] * magnitudes_[i];
    }
    float rms = sqrtf(sumSq / (SpectralConstants::NUM_BINS - 1));

    // Floor to avoid log10f(0). Triggers during true silence (all-zero FFT).
    const float floorLin = 1e-10f;
    if (rms < floorLin) rms = floorLin;
    float rmsDb = 20.0f * log10f(rms);
    frameRmsDb_ = rmsDb;  // Store for debug access

    if (!compressorEnabled) {
        // Fade smoothed gain toward 0 rather than hard-reset, so toggling
        // mid-session doesn't cause an abrupt level jump
        smoothedGainDb_ *= 0.9f;
        return;
    }

    // Soft-knee gain computation (Giannoulis/Massberg/Reiss 2012)
    float gainDb = 0.0f;
    float halfKnee = compKneeDb * 0.5f;
    float diff = rmsDb - compThresholdDb;

    if (diff <= -halfKnee) {
        // Below knee: no compression
        gainDb = 0.0f;
    } else if (diff >= halfKnee) {
        // Above knee: full ratio compression (also handles hard knee when compKneeDb == 0)
        gainDb = (1.0f - 1.0f / compRatio) * (compThresholdDb - rmsDb);
    } else {
        // Within soft knee: quadratic interpolation (only reachable when compKneeDb > 0)
        float x = diff + halfKnee;
        gainDb = (1.0f / compRatio - 1.0f) * x * x / (2.0f * compKneeDb);
    }

    // Add makeup gain
    gainDb += compMakeupDb;

    // Asymmetric EMA smoothing (fast attack, slow release)
    // Frame period = FFT_SIZE / SAMPLE_RATE = 256/16000 = 16ms (~62.5 fps)
    // This is correct because hop size = FFT_SIZE (no overlap)
    static constexpr float framePeriod = (float)SpectralConstants::FFT_SIZE / SpectralConstants::SAMPLE_RATE;
    float attackAlpha = (compAttackTau > 0.0f) ? (1.0f - expf(-framePeriod / compAttackTau)) : 1.0f;
    float releaseAlpha = (compReleaseTau > 0.0f) ? (1.0f - expf(-framePeriod / compReleaseTau)) : 1.0f;

    float alpha = (gainDb < smoothedGainDb_) ? attackAlpha : releaseAlpha;
    smoothedGainDb_ += alpha * (gainDb - smoothedGainDb_);

    // Apply linear gain to all magnitudes (a non-finite gain shows in computeDerivedFeatures' energy).
    float linearGain = powf(10.0f, smoothedGainDb_ / 20.0f);

    for (int i = 0; i < SpectralConstants::NUM_BINS; i++) {
        magnitudes_[i] *= linearGain;
    }
}

void SharedSpectralAnalysis::computeDerivedFeatures() {
    // Total spectral energy
    float energy = 0.0f;
    float weightedSum = 0.0f;
    float magSum = 0.0f;

    for (int i = 1; i < SpectralConstants::NUM_BINS; i++) {  // Skip DC
        float mag = magnitudes_[i];
        energy += mag * mag;
        weightedSum += i * mag;
        magSum += mag;
    }

    // Every magnitude after the compressor is in this sum, so one test finds a NaN or Inf from the FFT, the noise
    // estimate or the gain. It is said and counted, and the value goes on.
    BLINKY_ASSERT_ONCE(finiteBits(energy), "compressed spectrum non-finite");
    totalEnergy_ = energy;

    // Spectral centroid (centre of mass, in Hz). Silence has no spectral mass and no centroid: 0 says so.
    spectralCentroid_ = magSum > 0.0f ? weightedSum / magSum * SpectralConstants::BIN_FREQ_HZ : 0.0f;
}

void SharedSpectralAnalysis::computeRawSpectralFluxAndSavePrev() {
    // SuperFlux (Bock & Widmer 2013) on pre-compressor magnitudes.
    // Matches `ml-training/analysis/features.py raw_superflux` bit-for-bit.
    //
    // NOTE: keep this loop structurally in sync with the compressed flux loop
    // in process() (same 3-wide max filter, same bass/mid/high split, same
    // weighting). If you change one, update the other or the NN input will
    // drift from what ACF uses for tempo analysis.
    //
    // Writes `rawSpectralFlux_` and then advances `prevRawMagnitudes_` so
    // the next frame has the reference it needs. The parity harness calls
    // this directly; process() calls it after preWhitenMagnitudes_ is set.
    if (hasPrevFrame_) {
        float rawBassFlux = 0.0f, rawMidFlux = 0.0f, rawHighFlux = 0.0f;
        for (int i = 1; i < SpectralConstants::NUM_BINS; i++) {
            float ref = prevRawMagnitudes_[i];
            if (i > 1) ref = fmaxf(ref, prevRawMagnitudes_[i - 1]);
            if (i < SpectralConstants::NUM_BINS - 1) ref = fmaxf(ref, prevRawMagnitudes_[i + 1]);
            float diff = preWhitenMagnitudes_[i] - ref;
            if (diff > 0.0f) {
                if (i <= SpectralConstants::BASS_MAX_BIN)
                    rawBassFlux += diff;
                else if (i <= SpectralConstants::MID_MAX_BIN)
                    rawMidFlux += diff;
                else
                    rawHighFlux += diff;
            }
        }
        rawSpectralFlux_ = bassFluxWeight * (rawBassFlux / BASS_BIN_COUNT)
                         + midFluxWeight * (rawMidFlux / MID_BIN_COUNT)
                         + highFluxWeight * (rawHighFlux / HIGH_BIN_COUNT);
    } else {
        rawSpectralFlux_ = 0.0f;
    }
    for (int i = 0; i < SpectralConstants::NUM_BINS; i++) {
        prevRawMagnitudes_[i] = preWhitenMagnitudes_[i];
    }
    // NOTE: hasPrevFrame_ is NOT updated here. process() sets it at the end
    // of the full frame so the compressed-flux loop (which runs later in
    // process()) still sees the correct "this is the first frame" state.
    // The parity harness's test hook manages hasPrevFrame_ explicitly.
}

// Sum of natural logs of positive normal floats at the cost of one: the exponents add up as integers and the mantissas,
// each in [1, 2), multiply (the product is folded back into [1, 2) every step).
struct LogSum {
    int32_t exponent = 0;
    float mantissa = 1.0f;
    void add(float x) {
        mantissa *= split(x);
        mantissa = split(mantissa);
    }
    float sum() const { return static_cast<float>(exponent) * 0.69314718056f + logf(mantissa); }

private:
    float split(float x) {
        uint32_t b;
        memcpy(&b, &x, sizeof b);
        exponent += static_cast<int32_t>(b >> 23) - 127;
        b = (b & 0x007FFFFFu) | 0x3F800000u;
        memcpy(&x, &b, sizeof x);
        return x;
    }
};

void SharedSpectralAnalysis::computeShapeFeaturesRaw() {
    // Five "shape" features computed from preWhitenMagnitudes_ to match the
    // Python reference in ml-training/analysis/features.py. Uses bin indices
    // 1..NUM_BINS-1 (DC skipped), same framing as Python.
    //
    // Centroid    = Σ(k · |X[k]|) / Σ|X[k]|              — bin-index weighted
    // Crest       = max|X[k]| / sqrt(Σ|X[k]|² / N)       — peak / RMS
    // HFC         = Σ(k · |X[k]|²)                       — Masri 1996
    // Rolloff85   = smallest k where Σ|X[0..k]|² ≥ 0.85 · total_energy
    // RawFlatness = geo-mean / arith-mean of |X| over valid bins (Wiener entropy)
    //
    // All features scan the same 127 bins once (skipping DC) with simple
    // accumulators — well under the 0.5 ms target.
    //
    // Flatness is computed HERE (on raw/pre-compressor mags) to match the
    // Python training pipeline's `append_hybrid_features`, which uses raw
    // STFT magnitudes. The separate compressed-mag flatness (computed on
    // demand by getSpectralFlatness() from post-compressor magnitudes) is retained for
    // backwards compatibility with the serial debug stream's "flat" field
    // but is NOT what the NN consumes — AudioTracker routes getRawFlatness()
    // into FrameOnsetNN::infer. See the train-inference alignment audit in
    // docs/HYBRID_FEATURE_ANALYSIS_PLAN.md (gap 4).
    constexpr int FIRST = 1;  // skip DC
    constexpr int LAST = SpectralConstants::NUM_BINS;
    constexpr int N = LAST - FIRST;  // 127 for NUM_BINS=128

    // Cache per-bin energy (|X|²) from the first loop so rolloff below does not
    // recompute mag*mag. 127 floats = 508 bytes on stack — well within the
    // nRF52840's ~32 KB stack budget.
    float binEnergy[N];

    float weightedSum = 0.0f;    // Σ k · |X|
    float magSum = 0.0f;         // Σ |X|            (for centroid — unfloored)
    float energySum = 0.0f;      // Σ |X|²
    float hfcSum = 0.0f;         // Σ k · |X|²
    float peakMag = 0.0f;        // max |X|
    LogSum logMagFloor;          // Σ log(max(|X|, 1e-10))   for flatness geo-mean
    float magFloorSum = 0.0f;    // Σ max(|X|, 1e-10)         for flatness arith-mean
    for (int i = FIRST; i < LAST; i++) {
        float mag = preWhitenMagnitudes_[i];
        float e = mag * mag;
        binEnergy[i - FIRST] = e;
        weightedSum += i * mag;
        magSum += mag;
        energySum += e;
        hfcSum += i * e;
        if (mag > peakMag) peakMag = mag;
        // Flatness accumulators use FLOORED magnitudes (1e-10 minimum) to
        // match the Python training pipeline's `np.maximum(mags, 1e-10)`
        // before Wiener-entropy — every bin contributes, quiet bins are
        // clamped rather than skipped.
        float magFloor = mag < 1e-10f ? 1e-10f : mag;
        logMagFloor.add(magFloor);
        magFloorSum += magFloor;
    }

    // Every pre-compressor magnitude is in energySum, so one test finds a NaN or Inf from the FFT.
    BLINKY_ASSERT_ONCE(finiteBits(energySum), "raw spectrum non-finite");
    // A quiet frame (sums <= 1e-10, denormals) has no centroid and no crest: 0 says so.
    rawCentroid_ = magSum > 1e-10f ? weightedSum / magSum : 0.0f;
    if (energySum > 1e-10f) {
        float rms = sqrtf(energySum / static_cast<float>(N));
        rawCrest_ = (rms > 1e-10f) ? (peakMag / rms) : 0.0f;
    } else {
        rawCrest_ = 0.0f;
    }

    rawHFC_ = hfcSum;

    // Raw flatness — Wiener entropy on floored mags over ALL bins. Matches
    // the Python training pipeline's `append_hybrid_features` bit-for-bit
    // (within float rounding): np.maximum(mags, 1e-10) → geo_mean / arith_mean.
    // The deployed NN was trained on THIS flatness, not the compressed one
    // in computeDerivedFeatures.
    if (magFloorSum > 1e-10f) {
        float geoMean = expf(logMagFloor.sum() / static_cast<float>(N));
        float ariMean = magFloorSum / static_cast<float>(N);
        float flat = (ariMean > 1e-10f) ? geoMean / ariMean : 0.0f;
        rawFlatness_ = (flat < 0.0f) ? 0.0f : (flat > 1.0f) ? 1.0f : flat;
    } else {
        rawFlatness_ = 0.0f;
    }

    // Rolloff: first bin where cumulative |X|² ≥ 0.85 * total energy.
    // Reuses the energies cached in binEnergy[] from the first loop.
    if (energySum > 1e-10f) {
        float threshold = 0.85f * energySum;
        float cum = 0.0f;
        int rolloffBin = 0;
        for (int j = 0; j < N; j++) {
            cum += binEnergy[j];
            if (cum >= threshold) {
                rolloffBin = j;  // Python indexing: 0..N-1 excluding DC
                break;
            }
        }
        rawRolloff_ = static_cast<float>(rolloffBin);
    } else {
        rawRolloff_ = 0.0f;
    }
}

float SharedSpectralAnalysis::getSpectralFlatness() const {
    // On demand from magnitudes_, which after process() hold the compressed
    // spectrum this was previously computed from every frame (#182).
    // Spectral flatness (Wiener entropy): geometric_mean / arithmetic_mean.
    // Range 0-1: 0 = pure tone (energy in one bin), 1 = white noise (equal energy).
    // Drums are noise-like (broadband transient), pitched instruments are tonal.
    // Debug/stream only; the NN consumes getRawFlatness() (pre-compressor).
    // Both means use the same set of bins (mag > 1e-10, skipping DC) for consistency.
    // Uses logf/expf instead of log10f/powf — same result (log base cancels in
    // geo/ari ratio) but ~2-3× faster on Cortex-M4F (no hardware power instruction).
    float logSum = 0.0f;
    float flatMagSum = 0.0f;
    int validBins = 0;
    for (int i = 1; i < SpectralConstants::NUM_BINS; i++) {
        float mag = magnitudes_[i];
        if (mag > 1e-10f) {
            logSum += logf(mag);
            flatMagSum += mag;
            validBins++;
        }
    }
    if (validBins > 0 && flatMagSum > 1e-10f) {
        float geoMean = expf(logSum / validBins);
        float ariMean = flatMagSum / validBins;
        float flat = geoMean / ariMean;
        return (flat < 0.0f) ? 0.0f : (flat > 1.0f) ? 1.0f : flat;
    }
    return 0.0f;  // no energy: flatness undefined, 0 = silence sentinel
}

void SharedSpectralAnalysis::computeSnareBandFlux() {
    // Snare stage D (SNARE_DETECTION_RESEARCH_2026_12.md 9, D.3): per band, the plain half-wave difference of the
    // compressed magnitudes against the previous frame's, as a per-bin mean (no max filter: the host harness's frame
    // dump columns f0-f10 the snare score was fitted on); summed over the noise bands (6-9) and over all 11. Every
    // frame, the first included (prevMagnitudes_ is zero after reset(), as the dump's own copy is).
    float noise = 0.0f, all = 0.0f;
    for (int b = 0; b < EventBands::NB; b++) {
        float f = 0.0f;
        for (int i = EventBands::EDGES[b]; i < EventBands::EDGES[b + 1]; i++) {
            const float d = magnitudes_[i] - prevMagnitudes_[i];
            if (d > 0.0f) f += d;
        }
        f /= static_cast<float>(EventBands::EDGES[b + 1] - EventBands::EDGES[b]);
        all += f;
        if (b >= 6 && b <= 9) noise += f;
    }
    snareNoiseFlux_ = noise;
    snareBandFluxSum_ = all;
}

void SharedSpectralAnalysis::savePrevCompressedMagnitudes() {
    // Save compressed-but-not-whitened magnitudes for spectral flux computation.
    // Called AFTER applyCompressor().
    // Flux = current_compressed - prev_compressed, so both frames are in the
    // same domain (compressor-normalized but not whitened). This preserves
    // absolute transient contrast that per-bin whitening would remove.
    for (int i = 0; i < SpectralConstants::NUM_BINS; i++) {
        prevMagnitudes_[i] = magnitudes_[i];
    }
}


