#pragma once

#include "RhythmSignals.h"
#include "RsOwnTime.h"
#include "CostWindow.h"
#include "BarCycle.h"
#include "S1Cycle.h"
#include "TatumPeriod.h"
#include "PhaseS5.h"
#include "VerifierVote.h"
#include "AudioControl.h"
#include "../hal/Platform.h"

// Onset NN build switch. OFF on devices: on the edm/ corpus with the hat's
// CPU cost model (tests/tracker), tuned spectral flux scores F1 0.542 at
// 178 fps; the v33 NN scores 0.480 and costs ~12 ms/inference, holding the
// loop at 48 fps. Visual smoothness comes first, so a model is enabled only
// when it beats flux under that same measurement (cheaper export: #174).
// The host NN harness (BLINKY_HOST_NN) keeps the NN path tested in CI.
#ifndef BLINKY_ONSET_NN_ENABLED
#  ifdef BLINKY_HOST_NN
#    define BLINKY_ONSET_NN_ENABLED 1
#  else
#    define BLINKY_ONSET_NN_ENABLED 0
#  endif
#endif

#if (defined(BLINKY_PLATFORM_NRF52840) && !defined(BLINKY_HOST_HARNESS))     || defined(BLINKY_HOST_NN) \
    || (defined(BLINKY_PLATFORM_ESP32S3) && BLINKY_ONSET_NN_ENABLED)
// nRF52840 device builds, and host harness builds linked against a host-compiled
// TFLite Micro (BLINKY_HOST_NN, see tests/tracker/README.md, #203). The ESP32-S3
// links no TFLite while its NN is off (its toolchain pins none; an S3 onset NN on
// ESP-NN kernels is the P3 investigation, #50), and takes the stub below.
#include "FrameOnsetNN.h"
#else
// Builds without TFLite have no onset NN (BLINKY_ONSET_NN_ENABLED 0): spectral flux is their detector.
struct FrameOnsetNN {
    static constexpr int INPUT_MEL_BANDS = 26;
    bool begin()                                    { return false; }
    bool isReady() const                            { return false; }
    float infer(const float*, const float* = nullptr, float = 0.0f, float = 0.0f) { return 0.0f; }
    void pushFrame(const float*, const float* = nullptr, float = 0.0f, float = 0.0f) {}
    float invoke()                                  { return 0.0f; }
    float getLastOnset() const                       { return 0.0f; }
    void setProfileEnabled(bool)                    {}
    template <typename P> void printDiagnostics(P&) const {}
};
#endif

#include "SharedSpectralAnalysis.h"
#include "OnsetDetector.h"
#include "PhaseClock.h"
#include "SlidingAcf.h"
#include "../inputs/AdaptiveMic.h"
#include "../hal/interfaces/IPdmMic.h"
#include "../hal/interfaces/ISystemTime.h"

// Pattern slot cache (v82): caches PLP patterns for instant section recall
static constexpr int SLOT_COUNT = 4;
static constexpr int SLOT_BINS = 16;

// T1.5 — spectral feature snapshot captured at each onset (either detector).
// Emitted in the transient JSON so offline analysis can cluster TP vs FP
// firings by spectral signature without needing persist_raw signal_frames
// replay.
struct PulseFeatureSnapshot {
    float flatness;
    float rawFlux;
    float centroid;
    float crest;
    float rolloff;
    float hfc;
    float bassRatio;
    float plpPulse;
    float plpConfidence;
};


struct PatternSlot {
    float bins[SLOT_BINS];   // Resampled PLP pattern digest
    float confidence;         // PLP confidence when snapshot taken
    uint16_t totalBars;      // Bars observed with this pattern
    uint8_t age;             // LRU counter (0 = most recent)
    bool valid;              // Is this slot populated?
    bool seeded;             // Template-seeded (one-shot per slot)
};

/**
 * AudioTracker - Audio analysis with decoupled tempo/onset architecture
 *
 * ACF + PLP architecture:
 *   Period path:  spectral flux + bass energy → ACF → beat period → bar multipliers
 *   Onset path:   FrameOnsetNN → pulse detection (visual sparks)
 *   Pattern path:  PLP epoch-folds the bass-flux OSS at the detected (fractional) period → repeating pattern
 *
 * Key design: Period estimation uses multi-source ACF (bass + flux, NN-independent).
 * Beat-level ACF peaks are multiplied (2×/3×/4×) to find bar-level candidates.
 * Epoch-fold variance scoring selects the period with the best pattern contrast.
 * NN onset drives visual pulse and gates the epoch-fold source for pattern quality.
 */
class AudioTracker {
public:
    AudioTracker(IPdmMic& pdm, ISystemTime& time);
    ~AudioTracker();

    bool begin(uint32_t sampleRate = 16000);
    void end();

    const AudioControl& update(float dt);
    const AudioControl& getControl() const { return control_; }

    // === Accessors for SerialConsole / ConfigStorage ===
    AdaptiveMic& getMicForTuning() { return mic_; }
    const AdaptiveMic& getMic() const { return mic_; }
    SharedSpectralAnalysis& getSpectral() { return spectral_; }
    const SharedSpectralAnalysis& getSpectral() const { return spectral_; }
    const FrameOnsetNN& getFrameOnsetNN() const { return nnDetector_.model(); }
    // The onset detector in use (OnsetDetector.h): "spectral-flux" or "onset-nn".
    const char* getOnsetDetectorName() const { return detector_->name(); }
    // Switch detector at runtime by name ("spectral-flux", or "onset-nn" when
    // built in and ready). False for an unknown or unavailable one.
    bool selectOnsetDetector(const char* name);
    float getCurrentBpm() const { return bpm_; }
    int getPlpPeriod() const { return plpBestPeriod_; }  // ACF period in spectral frames (62.5 Hz), integer
    float getPlpPeriodF() const { return plpPeriodF_; }  // Fractional period (frames) — drives phase advance
    int getHwGain() const;

    // === Debug accessors ===
    float getPeriodicityStrength() const { return periodicityStrength_; }
    float getLastPulseStrength() const { return lastPulseStrength_; }
    // T1.4/T1.5 — per-firing diagnostics, populated only when a pulse fires
    // (pulseStrength > 0). Values persist until next firing.
    uint8_t getLastPulseGateMask() const { return lastPulseGateMask_; }
    const PulseFeatureSnapshot& getLastPulseFeatures() const { return lastPulseFeatures_; }
    uint16_t getBeatCount() const { return beatCount_; }
    float getPlpPhase() const { return plpPhase_; }
    float getPlpConfidence() const { return plpConfidence_; }
    float getPlpAccentPhase() const { return plpAccentPhase_; }
    float getPlpPulseValue() const { return plpPulseValue_; }
    int getPlpPatternLen() const { return plpPatternLen_; }
    float getAcfPeakStrength() const { return acfPeakStrength_; }
    int getPlpBestSource() const { return plpBestSource_; }
    float getPlpNNAgreement() const { return plpNNAgreement_; }
    float getPlpReliability() const { return plpMeanReliability_; }
    float getOnsetDensity() const { return onsetDensity_; }
    float getBpmMin() const { return bpmMin; }
    float getBpmMax() const { return bpmMax; }
    uint32_t getLastAcfMs() const { return lastAcfDurationMs_; }
    uint32_t getLastPlpMs() const { return lastPlpMs_; }
    // Tempo analysis cost, mean and max in us over the last closed 5 s window (0 until one
    // closes), like SharedSpectralAnalysis's onsetUs. acf = one decision's ACF work (snapshot,
    // pass 1, syncopation candidates, pass 2, refinement, accent fold), summed over the frames
    // it is spread across; plp = updatePlpAnalysis per decision. A decision is spread over the
    // frames of one acfPeriodMs cycle, so what a single loop iteration carries is the slice:
    // all tempo work in one spectral frame (the incremental ACF update plus whatever analysis
    // steps fall in it). `json info` reports these next to maxFrameMs.
    // Every cost here is wall time on the fine cost clock (ISystemTime::costTicks; CostWindow.h):
    // TIMER4 at 16 MHz on the nRF52840 (hal/nrf52840/CostClock.h; micros() there is the FreeRTOS
    // tick, ~977 us steps), esp_timer on the ESP32-S3. A span counts whatever preempts it (the
    // render loop, USB, the SoftDevice), as before; only the resolution changed.
    uint32_t getAcfUs() const { return acfCost_.mean; }
    uint32_t getAcfMaxUs() const { return acfCost_.maxClosed; }
    uint32_t getPlpUs() const { return plpCost_.mean; }
    uint32_t getPlpMaxUs() const { return plpCost_.maxClosed; }
    uint32_t getAcfSliceUs() const { return acfSliceCost_.mean; }
    uint32_t getAcfSliceMaxUs() const { return acfSliceCost_.maxClosed; }
    // Per-stage cost (AcfStage order): mean / max over the last closed 5 s window.
    enum AcfStage { ACF_STAGE_LINEARIZE = 0, ACF_STAGE_PASS1, ACF_STAGE_SYNC, ACF_STAGE_PASS2,
                    ACF_STAGE_REFINE, ACF_STAGE_ACCENT, ACF_STAGE_UPDATE, ACF_STAGE_COUNT };
    uint32_t getAcfStageUs(int stage) const { return acfStageCost_[stage].mean; }
    uint32_t getAcfStageMaxUs(int stage) const { return acfStageCost_[stage].maxClosed; }

#ifdef BLINKY_HOST_HARNESS
    // Test hook (tests/tracker, ACF equivalence): each tempo decision when it is applied, with
    // the analysis snapshot it was computed from (linearized, mean-subtracted sources; valid
    // until the next snapshot), so a test can recompute it with the old batch code.
    struct AcfTrace {
        const float* sources[3];
        int counts[3];
        uint32_t snapFrame;      // frame the snapshot was taken (old code decided here)
        uint32_t applyFrame;     // frame the decision was applied
        bool valid;              // false: no candidate (period and phase kept)
        int period;
        float periodF;
        float accentBin;
        float snapTargetPhase;   // phase target at snapFrame (before the elapsed-frame shift)
        float priorBin;          // the accent bin the running phase predicts (the continuity prior), -1 for none
        int source;
        int multiplier;
        float strength;
    };
    using AcfTraceHook = void (*)(void* ctx, const AcfTrace& trace);
    void setAcfTraceHook(AcfTraceHook hook, void* ctx) { acfTraceHook_ = hook; acfTraceCtx_ = ctx; }
    // Test read (tests/tracker confidence study): the accent-aligned pattern, getPlpPatternLen() bins.
    const float* getPlpPatternForTest() const { return plpPattern_; }
    // Test hook (coupled-rhythm plan D1): replace the value pushed into rhythm source `src` (0 bass flux,
    // 1 bass energy, 2 mic level) for this frame, e.g. with an oracle built from human kicks.
    // Test hook (plan L3): every call into RhythmSignals ('F' frame, 'D' decision, 'C' cycle, 'P' pattern) with
    // its inputs, after the call (the host harness's --signals-trace).
    using SignalsTraceHook = void (*)(void* ctx, char kind, const float* in, int n, const RhythmSignals& out);
    void setSignalsTraceHook(SignalsTraceHook hook, void* ctx) { signalsTraceHook_ = hook; signalsTraceCtx_ = ctx; }
    // Test switches (L4): one part of RhythmSignals off; every other output must stay byte-identical.
    void setKickEvidenceForTest(bool on) { rhythmSignals_.setKickEvidence(on); }
    void setKickGateForTest(bool on) { rhythmSignals_.setKickGate(on); }
    void setSnareForTest(bool on) { rhythmSignals_.setSnare(on); }
    void setPatternLockOffForTest(int n) { rhythmSignals_.setPatternLockOff(n); }
    using RhythmOverrideHook = float (*)(void* ctx, int src, float value);
    void setRhythmOverrideHook(RhythmOverrideHook hook, void* ctx) { rhythmOverrideHook_ = hook; rhythmOverrideCtx_ = ctx; }
    // Test hook (plan 4.16, the hi-hat grid's what-if): once per decision, after pass 1 has listed its candidates and
    // before pass 2 scores any, with the snapshot's frame on RhythmSignals' clock and each candidate's period,
    // multiplier and derived flag; the hook sets keep[i] (all true on entry), and pass 2 skips a candidate it clears.
    // Unset (the default, and every device build): every candidate is scored, as without it.
    using CandidateFilterHook = void (*)(void* ctx, uint32_t signalFrame, const int* period, const int* multiplier,
                                         const bool* derived, int n, bool* keep);
    void setCandidateFilterHook(CandidateFilterHook hook, void* ctx) { candFilterHook_ = hook; candFilterCtx_ = ctx; }
    // Test hook (plan 4.17, the phase filter's shadow, reported only): what a second phase estimate beside today's needs
    // to know of the tracker, with the frame on RhythmSignals' clock. 'D' each applied decision, after the phase
    // correction: v = {target phase, fractional period, 1 if the phase snapped (period jump) else 0}. 'A' each PLP
    // analysis that wrote plpPattern_: v = {the frame (fractional) where its bin 0 sits, 1 if rotated to the accent},
    // then the pattern. 'S' each slot check (it may blend a cached pattern in, keeping bin 0): the pattern.
    // Unset (the default, and every device build): nothing is called.
    using PhaseTraceHook = void (*)(void* ctx, char kind, uint32_t signalFrame, const double* v, int nv,
                                    const float* pattern, int n);
    void setPhaseTraceHook(PhaseTraceHook hook, void* ctx) { phaseTraceHook_ = hook; phaseTraceCtx_ = ctx; }
    // Test hook (plan 5.3h, H2's invariants): once per decision, after H2 and 4c chose, with the snapshot's frame on
    // RhythmSignals' clock, H2's state (its tau and action), every scored candidate (fractional period, integer period,
    // multiplier, score; n of them, in pass 2's order), the running best's fractional period (0: none), H2's decision
    // (what S1 reads; 0: none) and the period put in force (0: none). Unset (the default, and every device build):
    // nothing is called.
    struct TatumPeriodTrace {
        uint32_t snapSignalFrame;
        const TatumPeriod* tp;
        const float* periodF;
        const int16_t* period;
        const uint8_t* multiplier;
        const float* score;
        int n;
        float unfilteredF, h2F, inForceF;
    };
    using TatumPeriodHook = void (*)(void* ctx, const TatumPeriodTrace& t);
    void setTatumPeriodHook(TatumPeriodHook hook, void* ctx) { tatumPeriodHook_ = hook; tatumPeriodCtx_ = ctx; }
#endif

    // Alias for JSON audio stream ("onset" field)
    float getLastOnsetStrength() const { return lastPulseStrength_; }

    // Onset activation (0-1, either detector) of the last frame with fresh
    // evidence, before peak picking and gates.
    float getOnsetActivation() const { return onsetActivation_; }

    // Absolute mic-sample index (AdaptiveMic ring counter) at which the most
    // recent spectral frame's window ended. Same timeline as record-mode audio.
    uint32_t getLastFrameEndSampleIdx() const { return lastFrameEndSampleIdx_; }
    uint32_t getSignalFrame() const { return signalFrame_; }   // RhythmSignals' clock (the last frame's)
    // Call once at the end of setup(): drops the audio captured while setup
    // ran, uncounted (AdaptiveMic::discardBacklog, #275). Returns samples dropped.
    uint32_t discardSetupBacklog();

    // Pulse strength fired by the frame most recently processed (0 = none).
    // getLastOnsetStrength() is the max over all frames of the last update().
    float getLastFramePulse() const { return lastFramePulse_; }
    // The picker's own strength this frame, before 4e's vote (VerifierVote.h): equal to getLastFramePulse() while the
    // vote is off. The onset verifier (RhythmSignals::onPick) reports on these picks whatever the vote does.
    float getLastPickPulse() const { return lastPickPulse_; }
    const VerifierVote& getVerifierVote() const { return vote_; }
    // The un-biased shadow picker's strength this frame (0 = no onset): the picker's step without the pattern bias
    // (snare stage D's candidates, R3). Equal to getLastFramePulse() at onsetPatternBias 0.
    float getUnbiasedPulse() const { return unbiasedPulse_; }
    // The picker's margin this frame (reported only, the stream's "pkf"; COUPLED_RHYTHM_PLAN 7a): the largest ODF
    // step of the frame and the picker's moving mean at that step. The picker fires where odf >= mean + delta x the
    // pattern bias (and the max and gap rules hold), so these say how close each frame came, on each chip's own scale.
    float getPickerOdf() const { return pickerOdf_; }
    float getPickerMean() const { return pickerMean_; }
    // Rhythm source 2 as the most recent frame wrote it: that frame's own level (plan 11).
    float getLastFrameLevel() const { return nnOnsetBuffer_[(nnWriteIdx_ + NN_BUFFER_SIZE - 1) % NN_BUFFER_SIZE]; }

    // Every onset the last update() fired, in order (one per frame at most): the audio
    // listener counts them into AudioBus's onset sequence (core/audio/AudioBus.h).
    // update()'s frame budget (8), plus the one onset 4e's vote can hold across an update (emitted in the next)
    static constexpr int MAX_ONSETS_PER_UPDATE = 9;
    int getOnsetsThisUpdate() const { return onsetsThisUpdate_; }
    int getFramesThisUpdate() const { return framesThisUpdate_; }  // spectral frames the last update() processed
    // Scaled by audioAmp as control_.onset is: the audio task publishes these and the renderer reads them in its place.
    float getUpdateOnset(int i) const {
        const float x = updateOnsets_[i];
        if (audioAmp == 1.0f) return x;
        return x * audioAmp > 1.0f ? 1.0f : x * audioAmp;
    }
    // When onset i of the last update() happened: its audio frame's completion, micros().
    uint32_t getUpdateOnsetUs(int i) const { return updateOnsetUs_[i]; }
    // The picker's own strength of it (getUpdateOnset() less audioAmp).
    float getUpdateOnsetRaw(int i) const { return updateOnsets_[i]; }
    // How long before the newest processed frame onset i was heard, in audio time: 0 for one of that frame, two frames
    // for one the vote held (4e). A whole number of frames; the time since then on the clock is getUpdateOnsetHeardAgeMs.
    uint32_t getUpdateOnsetAgeMs(int i) const {
        return (signalFrame_ - updateOnsetFrame_[i]) * static_cast<uint32_t>(SpectralConstants::FFT_SIZE) * 1000u /
               static_cast<uint32_t>(SpectralConstants::SAMPLE_RATE);
    }
    // How long before nowMs (millis()) onset i was heard: its frame's age, and the time since the newest processed frame's
    // last sample arrived, on the mic's sample count. update() runs up to 39 ms after its samples on the nRF52840 (p99;
    // the tempo job, #537), so an onset stamped by when update() ran is late by that, and by another amount at its next
    // repeat. Whatever stamps an onset with the time it goes out subtracts this.
    uint32_t getUpdateOnsetHeardAgeMs(int i, uint32_t nowMs) const {
        return mic_.samplesHeardSince(lastFrameEndSampleIdx_, nowMs) * 1000u /
                   static_cast<uint32_t>(SpectralConstants::SAMPLE_RATE) +
               getUpdateOnsetAgeMs(i);
    }
    // Is the last pick's snapshot (getLastPulseFeatures, getLastPulseGateMask) onset i's? Not for a held onset with a
    // later pick already in.
    bool updateOnsetHasFeatures(int i) const { return updateOnsetFrame_[i] == lastPulseFeaturesFrame_; }
    // Latency budget (`json listener` onsetLatency): when the last update() started, when it
    // decided its first onset (pickOnset fired), and the mic samples already waiting when it
    // started (each waited that long before any processing). The pick time is valid only when
    // getOnsetsThisUpdate() > 0.
    uint32_t getUpdateStartUs() const { return updateStartUs_; }
    uint32_t getFirstPickUs() const { return firstPickUs_; }
    uint32_t getPendingAtStart() const { return pendingAtStart_; }

    // Load shedding (core/audio/LoadGovernor.h; the audio listener sets it before each
    // update()). halfExpensive: the detector's expensive per-frame work (the onset NN) runs on
    // at most every other frame; noExpensive: on none; deferTempo: tempo decisions start every other ACF
    // cycle. The NN's input window takes every frame either way. Default: nothing shed.
    void setLoadShed(bool halfExpensive, bool noExpensive, bool deferTempo) {
        shedHalfExpensive_ = halfExpensive;
        shedAllExpensive_ = noExpensive;
        shedDeferTempo_ = deferTempo;
    }
    // Frames of the last update() that were allowed the expensive work (the NN guard and the
    // shedding both applied): `listener burn` burns once for each, as the NN would run.
    int getExpensiveFramesThisUpdate() const { return expensiveFramesThisUpdate_; }

    // The whole audio frame's cost, so the stages add up to the listener's step (`json info`;
    // mean / max us over the last closed 5 s window, like onsetUs):
    //   mic       mic_.update(), per update() (the I2S/PDM read and conversion)
    //   spectral  SharedSpectralAnalysis::process() per spectral frame: the 256-point FFT,
    //             the mel bands, and the onset front end (onsetUs is the part of it)
    //   frame     one spectral frame end to end: samples in, process(), processFrame()
    //             (onset decision, rhythm buffers, the tempo slice: acfSliceUs is part of it)
    //   update    the whole update(): mic, every frame, pattern slots, output synthesis
    uint32_t getMicUs() const { return micCost_.mean; }
    uint32_t getSpectralUs() const { return spectralCost_.mean; }
    uint32_t getSpectralMaxUs() const { return spectralCost_.maxClosed; }
    uint32_t getFrameUs() const { return frameCost_.mean; }
    uint32_t getFrameMaxUs() const { return frameCost_.maxClosed; }
    uint32_t getUpdateUs() const { return updateCost_.mean; }
    uint32_t getUpdateMaxUs() const { return updateCost_.maxClosed; }
    // RhythmSignals (coupled-rhythm plan, L6): every call in a spectral frame (its picks, a decision's S1/S2, a
    // cycle's S3 and peakiness), summed per frame; mean / max us over the last closed window, like the costs above.
    uint32_t getRhythmSignalsUs() const { return rsCost_.mean; }
    uint32_t getRhythmSignalsMaxUs() const { return rsCost_.maxClosed; }
    // Where that time goes, per spectral frame (mean / max us over the same window), on the fine cost clock
    // (ISystemTime::costTicks): the kick evidence's band means (in the tracker), the per-frame pickers and events, the
    // kick evidence (plan 4.25), a tempo decision's S1/S2, a cycle's S3 with peakiness and trust, the snare score
    // (stage D), S2's event votes. json info rsStageUs.
    // RS_STAGE_DECISION is S1 and S2's agreement; S2's event votes are RS_STAGE_VOTES. The pattern-sequence table's and
    // the cycle choice's stages (after S3) went with them on 2026-12-08: the snare and the votes moved up two. The
    // pattern lock signal's cycle work (plan 4.27: the check and the fold) is RS_STAGE_PATTERN_LOCK, appended
    // 2026-12-10 (RS_STAGE_S3 no longer includes it). The hi-hat grid's tau at a decision (plan 4.16) is RS_STAGE_TATUM,
    // appended 2026-12-24 (RS_STAGE_DECISION no longer includes it).
    enum RsStage { RS_STAGE_KE_BANDS = 0, RS_STAGE_PICKERS, RS_STAGE_KICK_EVIDENCE, RS_STAGE_DECISION, RS_STAGE_S3,
                   RS_STAGE_SNARE, RS_STAGE_VOTES, RS_STAGE_PATTERN_LOCK, RS_STAGE_TATUM, RS_STAGES };
    uint32_t getRsStageUs(int k) const { return (k >= 0 && k < RS_STAGES) ? rsStageCost_[k].mean : 0; }
    uint32_t getRsStageMaxUs(int k) const { return (k >= 0 && k < RS_STAGES) ? rsStageCost_[k].maxClosed : 0; }
    // The code's own time (audio/RsOwnTime.h): per stage, its mean per call over the spans no interrupt landed in
    // (ISystemTime::costExceptions) times its calls per frame over every frame, summed; unknown (json null) if a stage
    // that ran had no clean span in the window. Same window as rsUs. The longest frame none landed in, and the share of
    // frames none did / one did (%, rounded). Without an exception counter (the ESP32-S3) every span is clean: own =
    // wall, and the shares are null.
    uint32_t getRsCleanUs() const { return rsOwn_.ownUs(); }
    bool rsCleanKnown() const { return rsOwn_.known(); }
    uint32_t getRsCleanMaxUs() const { return rsOwn_.cleanMaxUs(); }
    uint32_t getRsStageCleanUs(int k) const { return (k >= 0 && k < RS_STAGES) ? rsOwn_.stageOwnUs(k) : 0; }
    bool rsStageCleanKnown(int k) const { return k >= 0 && k < RS_STAGES && rsOwn_.stageKnown(k); }
    uint32_t getRsCleanPct() const { return rsOwn_.cleanPct(); }
    uint32_t getRsInterruptedPct() const { return rsOwn_.interruptedPct(); }
    bool rsExceptionsKnown() const { return time_.costExceptionsKnown(); }
    // RhythmSignals' cost-profile state, bytes (json info rsProfBytes): not in rsBytes (sizeof(RhythmSignals)), which
    // is the rhythm signals' own state. The tracker's cost windows, the per-frame tick counts and own-time window
    // (this class), and RsProfile's function pointer and stage accumulators (RhythmSignals.h), and the pointer the
    // tracker gives it (AudioTracker.cpp).
    static constexpr uint32_t rsProfileBytes() {
        return static_cast<uint32_t>(sizeof(CostWindow) * (2 + RS_STAGES) + sizeof(uint32_t) * (RS_STAGES + 2) +
                                     sizeof(RsOwn) + sizeof(bool) + sizeof(RsProfile::Now) +
                                     sizeof(uint32_t) * RsProfile::COUNT + sizeof(void*));
    }
    // The snare score's share (stage D, L6): its time per spectral frame, mean / max us, same window (RS_STAGE_SNARE).
    uint32_t getSnareUs() const { return snCost_.mean; }
    uint32_t getSnareMaxUs() const { return snCost_.maxClosed; }

    // Per-frame observer: called at the end of every processed spectral
    // frame (loop task, inside update()). Record mode uses it to log every
    // frame — not just the last one of each update().
    using FrameHook = void (*)(void* ctx);
    void setFrameHook(FrameHook hook, void* ctx) { frameHook_ = hook; frameHookCtx_ = ctx; }

    // Pattern slot cache (v82)
    int getActiveSlotId() const { return activeSlot_; }
    // Slot-cache resets on a tempo jump since begin() (BpmJump::resetsSlots; the host harness's slot_resets column).
    uint32_t getSlotResetCount() const { return slotResets_; }
    const RhythmSignals& getRhythmSignals() const { return rhythmSignals_; }
    // The pattern lock's shadow record (plan Part C; PatternLockSignal::Shadow, reported only): its store, two slots (0
    // the one each cycle report writes while `plshadow` is on, 1 the stream's copy, the loop task's alone). On the heap,
    // allocated the first time the setting is on (allocPlShadow, from the loop task) and kept, so the default costs one
    // pointer and none of R6 (rsBytes). nullptr until then.
    PatternLockSignal::Shadow* plShadowStore() const { return __atomic_load_n(&plShadow_, __ATOMIC_ACQUIRE); }
    // Allocates the store once; false when the heap refused it (the caller logs it).
    bool allocPlShadow();
    // The host harness's own store (two slots, as allocPlShadow's).
    void setPlShadowStore(PatternLockSignal::Shadow* s) { __atomic_store_n(&plShadow_, s, __ATOMIC_RELEASE); }
    static constexpr uint32_t plShadowBytes() { return static_cast<uint32_t>(2 * sizeof(PatternLockSignal::Shadow)); }
    const struct PatternSlot& getSlot(int i) const { return slots_[i]; }
    static constexpr int getSlotCount() { return SLOT_COUNT; }
    void resetSlots();

    // === Tunable parameters ===
    // Diagnostic: scale all downstream AudioControl values (energy, pulse,
    // plpPulse, rhythmStrength) by this multiplier before generators see
    // them. Default 1.0 = no change. Set to a large value (e.g. 100) to
    // saturate the audio chain and visually distinguish "wired correctly
    // but subtle" from "not wired at all" — every non-zero input clamps
    // to 1.0, so generators should show fully-saturated response on any
    // audio activity. Set to 0 to verify ambient-only baseline.
    float audioAmp = 1.0f;

    // Core tempo
    float bpmMin = 15.0f;              // Captures full-bar patterns (4 beats at 60 BPM = 264 frames)
    float bpmMax = 200.0f;
    float tempoSmoothing = 0.85f;
    float tempoPriorWidth = 0.8f;      // Beat-lag prior width in octaves around 120 BPM (0 = off).
                                       // tests/tracker sweep: 0.8 lifts valid-tempo time 0.60 -> 0.67
                                       // and phase alignment 0.079 -> 0.103 vs off (as fw#26 records).
    float syncopatedCandidateScale = 1.0f;  // Bar candidates derived from 1.5/2.5-beat peaks; score scale (0 = off) (#166)
    uint16_t acfPeriodMs = 100;

    // Rhythm activation
    float activationThreshold = 0.3f;

    // PLP (Predominant Local Pulse)
    float plpConfAlpha = 0.25f;        // Confidence EMA smoothing rate (was 0.15)
    float plpNovGain = 1.0f;           // Pattern contrast: power-law exponent (>1 sharpens peaks, 1.0=linear)
    float plpSignalFloor = 0.10f;      // Mic level for full confidence activation
    float plpVarianceSens = 0.0f;      // Epoch-fold variance suppression (0=disabled, sweep showed best autoCorr)
    float plpDecayRate = 0.2f;         // Epoch-fold recency decay (sweep: 0.2 best plp@T+autoCorr)
    float plpPhaseGain = 0.3f;         // Fraction of measured phase error removed per analysis (~every 100 ms)
    // Fold the accent and the PLP pattern at the fractional period (coupled-rhythm plan 4g). The integer
    // period put each older epoch (period - integer) frames off, shifting the accent by ~4x that with the
    // recency weights: up to ~26 ms, by tempo (correlation 0.95 on synthetic tempos). false = the old fold.
    bool plpFoldFractional = true;
    // The accent's continuity prior (2026-12-23, coupled-rhythm plan section 9 "The beat phase on off-beat kicks"):
    // of the accent fold's peaks, the one nearest the accent the running phase predicts wins a tie, weighted by a
    // Gaussian of PHASE_PRIOR_SIGMA periods (Davies & Plumbley 2007's context-dependent state; BTrack's W2). Not on a
    // period jump (the phase snaps). false = the fold's largest value, as before (harness --no-phase-prior=1).
    bool plpPhasePrior = true;
    static constexpr float PHASE_PRIOR_SIGMA = 0.25f;   // periods
    // Coupled-rhythm signals, reported only (plan phase 3): nothing in the tracker reads them but the vote
    // (the hit score) and its memory (the pattern lock's state). false = not
    // computed (harness --no-rhythm-signals=1 proves the existing outputs don't depend on them, plan L4).
    bool rhythmSignalsEnabled = true;
    // The pattern lock signal's predicted-hits rule (plan 4.27, PatternLockSignal::Variant; its lock gates voteMemory LOCKED): serial
    // `plvariant`, runtime only, so the box can measure each rule on the chips. Applied at each cycle call.
    uint8_t patternLockVariant = PatternLockSignal::DEFAULT_VARIANT;
    // K_MEM's bias b (plan 5.3; PatternLockSignal::memBias): serial `plmembias`, runtime only, so the box can run K_MEM
    // at each b on the chips. Applied at each cycle call; no other variant reads it.
    uint8_t patternLockMemBias = PatternLockSignal::MEM_BIAS;
    // Part C's Design 1 (BarCycle.h; plan 5.3-D1): the bar-cycle filter for K_soft's cycle, reported only. Serial
    // `barcycle`, runtime only (off: K_soft folds at barMultiple of the tracker's period, today's), so the box can run it
    // on the chips; the harness's --bar-cycle sets the same field. Read every frame.
    bool barCycle = false;
    // The lock's gaps filled from repeated confident hits (plan 5.3m; PatternLockSignal::fillGaps): serial `plfill`,
    // runtime only, so the box can measure it against today's lock on the chips. Applied at each cycle call.
    bool patternLockFill = false;
    // K_soft's beats share their evidence round the bar (plan 5.3n; PatternLockSignal::shareBeats): serial `plshare`,
    // runtime only, so the box can measure it on the chips. Applied at each cycle call.
    bool patternLockShare = false;
    // Each input's own strongest repeat above the beat range as a tempo candidate (plan 5.3n; acfLongCandidates): serial
    // `longcycle`, runtime only, so the box can measure it against today's candidates on the chips. Read at each
    // decision's snapshot.
    bool longCycle = false;
    // H2, the hi-hat grid as period evidence (plan 5.3h; TatumPeriod::Mode): serial `tatumperiod`, runtime only, so
    // part C can run it on the chips. 0 off (the default: today's decision), 1 the candidates' beat in the tatum's
    // family, 2 the whole period in it. Read at each decision's snapshot.
    uint8_t tatumPeriod = TatumPeriod::OFF;
    // The pattern lock's shadow record (plan Part C): every expert's mask and the lock's target events at each cycle
    // report, in the stream's "pls" (SerialConsole). Serial `plshadow`, runtime only, off by default: on, each cycle
    // report computes K_SNARE's, K_SOFT's and K_MEM's predictions and the memories alone (a few folds), and the stream
    // line after it carries up to PatternLockSignal::SHADOW_CHARS more characters. Nothing else changes.
    bool patternLockShadow = false;
    // Plan 4a: beat-synced effects gate on the trust Q (control.beatGate = Q rescaled) instead of rhythmStrength.
    // Off by default (the owner turns it on after the before/after); runtime setting beatgatetrust.
    bool beatGateTrust = false;

    // NN profiling
    bool nnProfile = false;

    // Spectral flux contrast (power-law sharpening before ACF)
    float odfContrast = 1.25f;

    // Pulse detection
    // Spectral-flux picker delta, as a share of the ODF's recent peak (FluxOnsetDetector, OnsetPeakLevel.h).
    float fluxPeakWeight = OnsetPeakLevel::WEIGHT_DEFAULT;
    // NN activation threshold (the NN's picker delta). With the online
    // picker (no 96 ms window or cooldown) the old 0.20 fired 10/s; edm/
    // host sweep, drum F at 0 dB: 0.4 0.587 | 0.5 0.632 | 0.55 0.641 |
    // 0.6 0.638 | 0.7 0.607 (-20 dB: 0.5 0.656 | 0.55 0.669 | 0.6 0.671).
    static constexpr float PULSE_ONSET_FLOOR_DEFAULT = 0.55f;
    float pulseOnsetFloor = PULSE_ONSET_FLOOR_DEFAULT;
    // Rhythm outputs need recent onsets (see update()): full for
    // RHYTHM_HOLD_S after the last onset, then fade to 0 over RHYTHM_FADE_S.
    static constexpr float RHYTHM_HOLD_S = 2.0f;
    static constexpr float RHYTHM_FADE_S = 2.0f;

    // === Shared onset gate (AudioTracker::pickOnset) ===
    // Applied to every detector's candidates alike (OnsetDetector.h). The
    // bass-ratio gate and the presence gate (pulseMinLevel) were deleted
    // with the online picker (#280): on edm/ the bass gate cost both
    // detectors recall for no drum F (flux 0.649 -> 0.648 off, -20 dB
    // 0.640 -> 0.647; NN 0.641 -> 0.644), and presence never blocked an
    // onset, in music or in noise (the old flux fired 3-6/s on steady
    // noise at -60..-30 dBFS with it on; SuperFlux fires 0).
    //
    // Rhythm-pattern bias: while the PLP pattern is confident, a candidate
    // at a position the pattern predicts no hit needs up to this much more
    // activation (scaled by confidence and by how low the pattern is there;
    // 0 = off). Wanted: triggers prefer the music's pattern. Tune and
    // improve it where the pattern tracker is wrong or too strict (#340);
    // keep it switchable for A/B tests. Was NN-only.
    static constexpr float ONSET_PATTERN_BIAS_DEFAULT = 0.3f;
    float onsetPatternBias = ONSET_PATTERN_BIAS_DEFAULT;
    // 4e, the onset verifier as a vote (VerifierVote.h, plan 5.3g; owner 2026-12-26): VerifierVote::Mode, serial
    // `verifiervote`, runtime only. 0 off (every pick emitted at its frame), 1 wait (a scored pick held until its
    // pHit is known, 2 frames, and dropped below 0.1), 2 early (the default, owner 2026-12-27: wait, except picks whose
    // early score already clears the cut). The pattern bias above stays beside it.
    uint8_t verifierVote = VerifierVote::DEFAULT_MODE;
    // The vote's memory (VoteMemory.h, plan 5.3g): VoteMemory::Mode, serial `votememory`, runtime only. 0 off,
    // 1 while the pattern lock is locked (the default, owner 2026-12-28), 2 whenever there is a period.
    uint8_t voteMemory = VoteMemory::DEFAULT_MODE;
    float voteBarF() const;   // the bar the vote's memory reads at, frames; 0 when it isn't read

    // Pulse envelope decay (synthesizeOutputs). Shorter than the gaps between
    // drum hits, so each hit shows as its own flash: kick+snare inter-onset
    // intervals on edm/ are p10 112 / p25 157 / p50 240 ms, and at 100 ms the
    // envelope is down to ~21% by the p25 gap. Host, device level, drum hits
    // that make a visible flash (a jump >= 0.2) by tau: 60 ms 79%, 100 ms
    // 77%, 150 ms 74%, 240 ms 68% (#280).
    // 100 ms read as a glitch on hat_v1 (owner): default 150 ms (74%), and
    // runtime-tunable (`pulsedecay`, ms) to set the look by eye.
    static constexpr float PULSE_DECAY_MS_DEFAULT = 150.0f;
    float pulseDecayMs = PULSE_DECAY_MS_DEFAULT;

    // === Shared peak picker (AudioTracker::pickOnset) ===
    // Online peak picking, Boeck, Krebs & Schedl, "Evaluating the online
    // capabilities of onset detection methods" (ISMIR 2012): frame t is an
    // onset if its ODF is the maximum of the last W1 frames and itself, it
    // reaches (mean of the last W3 frames and itself) + delta, and the last
    // onset was more than W5 frames ago. Their online values are 30 / 100 /
    // 30 ms; at 62.5 fps W1 = 2, W3 = 6, W5 = 2. No look-ahead: the onset is
    // reported at the frame that peaks. W3 and delta are per detector
    // (OnsetDetector::averageFrames / delta). This replaces the 96 ms
    // local-max window, the tempo-adaptive 40-150 ms cooldown, the adaptive
    // flux baseline and the crest / beat-grid / re-arm gates: on edm/ the
    // cooldown blocked 61-71% of the kicks the old picker missed (#280).
    // W1 / W3 / W5 are in spectral frames (62.5 fps) and scale by the
    // detector's evidence rate, so their length in time is the same at any
    // rate (OnsetDetector::evidenceRate; SuperFlux 2 per frame, #178).
    static constexpr int PICKER_WINDOW_MAX_FRAMES = 16;  // settings range for W1 / W3
    static constexpr int ONSET_HISTORY_MAX = PICKER_WINDOW_MAX_FRAMES * ONSET_EVIDENCE_MAX;  // picker steps of ODF history
    static constexpr uint8_t ONSET_MAX_FRAMES_DEFAULT = 2;   // W1
    static constexpr uint8_t ONSET_MIN_GAP_FRAMES_DEFAULT = 2;  // W5
    uint8_t onsetMaxFrames = ONSET_MAX_FRAMES_DEFAULT;
    uint8_t onsetMinGapFrames = ONSET_MIN_GAP_FRAMES_DEFAULT;
    uint8_t fluxAverageFrames = FluxOnsetDetector::AVERAGE_FRAMES_DEFAULT;  // W3, flux

    // ODF peak-hold decay
    float odfPeakHoldDecay = 0.85f;    // Peak-hold release rate (~100ms at 62.5Hz)

    // Energy synthesis blend weights (should sum to ~1.0 for expected behavior;
    // not auto-normalized — setting all low under-drives energy, all high over-drives)
    float energyMicWeight = 0.30f;     // Broadband mic level weight
    float energyMelWeight = 0.30f;     // Bass mel energy weight
    float energyOdfWeight = 0.40f;     // ODF peak-hold transient weight

    // Pattern slot cache (v82): caches PLP patterns for instant section recall
    float slotSwitchThreshold = 0.70f;   // Cosine sim to recall cached slot
    float slotNewThreshold = 0.40f;      // Below this: allocate new slot
    float slotUpdateRate = 0.15f;        // EMA rate for active slot reinforcement
    float slotSaveMinConf = 0.25f;       // Min PLP confidence to save/update slots (was 0.50)
    float slotSeedBlend = 0.70f;         // Blend ratio when seeding from cached slot

private:
    // === Audio input ===
    ISystemTime& time_;
    AdaptiveMic mic_;
    SharedSpectralAnalysis spectral_;
    // Onset detectors (OnsetDetector.h). detector_ is the one in use: the NN
    // when built in and ready, otherwise spectral flux (devices: flux).
    FluxOnsetDetector fluxDetector_;
    NNOnsetDetector<FrameOnsetNN> nnDetector_;
    OnsetDetector* detector_ = &fluxDetector_;
    uint32_t lastSpectralFrameCount_ = 0;  // Track new frames via getFrameCount()

    // === OSS buffer (~12 seconds: 792 samples @ 62.5 Hz) ===
    // Sized for 3 epochs at MAX_PATTERN_LEN (264 × 3 = 792)
    static constexpr int OSS_BUFFER_SIZE = 792;
    // THE clock for all rhythm analysis: one OSS sample, one NN inference,
    // one pulse-detector step and one phase step per spectral frame.
    // 16 kHz / 256-sample non-overlapping frames = exactly 62.5 Hz.
    // (Was 66.0 and per-loop-iteration — see docs/AUDIO_ARCHITECTURE.md
    // "Frame clock": phase drifted at loopFps/62.5 and skipped frames were
    // invisible to tempo/NN.)
    static constexpr float OSS_FRAME_RATE =
        SpectralConstants::SAMPLE_RATE / static_cast<float>(SpectralConstants::FFT_SIZE);
    static_assert(OSS_FRAME_RATE > 62.49f && OSS_FRAME_RATE < 62.51f, "frame clock must be 62.5 Hz");
    static constexpr float OSS_FRAMES_PER_MIN = OSS_FRAME_RATE * 60.0f;
    float ossBuffer_[OSS_BUFFER_SIZE] = {0};       // Ungated spectral flux (NN-independent, for ACF period detection)
    float ossLinear_[OSS_BUFFER_SIZE] = {0};        // Linearized ungated flux (for period detection)
    // midFluxBuffer_ / highFluxBuffer_ removed — band selection tested in v82,
    // regressed on 8-10/18 tracks. Broadband (ossBuffer_) is the sole PLP source.
    // Saves 6336 bytes RAM (2 × 792 floats).
    int ossWriteIdx_ = 0;
    int ossCount_ = 0;

    // === Tempo state ===
    float bpm_ = 120.0f;
    float periodicityStrength_ = 0.0f;

    // === PLP state (Predominant Local Pulse) ===
    static constexpr int BASS_BUFFER_SIZE = 792;  // Same size as OSS buffer
    static constexpr int NN_BUFFER_SIZE = 792;    // NN onset activation history
    static constexpr int MAX_PATTERN_LEN = 264;   // 1 bar at 60 BPM (4 beats × 66 frames/beat)
    float bassBuffer_[BASS_BUFFER_SIZE] = {0};
    float bassLinear_[BASS_BUFFER_SIZE] = {0};    // Linearized bass (shared by ACF + PLP)
    int bassWriteIdx_ = 0;
    int bassCount_ = 0;
    // Rhythm source 2. Holds MIC LEVEL per frame in both modes (#155), not the
    // NN activation, despite the nn* names: the NN drives onsets only.
    float nnOnsetBuffer_[NN_BUFFER_SIZE] = {0};   // Mic level per frame (source 2)
    float nnLinear_[NN_BUFFER_SIZE] = {0};        // Linearized source 2 (shared by ACF + PLP)
    int nnWriteIdx_ = 0;
    int nnCount_ = 0;

    float plpPattern_[MAX_PATTERN_LEN] = {0};   // Epoch-folded pattern (one period), ACCENT-ALIGNED: bin 0 = accent
    int plpPatternLen_ = 33;                     // Current pattern length (BPM-dependent)
    float plpPhase_ = 0.0f;                     // 0→1 phase since the accent. Advanced 1/plpPeriodF_ per frame,
                                                // pulled toward the measured accent position at each analysis.
    float plpPeriodF_ = 33.0f;                  // Fractional period (frames) refined from full-resolution ACF
    float plpAccentBin_ = 0.0f;                 // Accent position in the end-aligned fold (bin P-1 = newest frame)
    bool phaseLocked_ = false;                  // First analysis snaps phase; later ones correct gradually
    bool skipNextWrap_ = false;                 // Phase stepped back across 0 — that beat was already counted
    // 4f (PhaseS5.h, plan 5.3f): the live synchrony, S5's update on each kick event's offset from the predictions as the
    // phase stands now; read only with PhaseS5::mode() on (a host switch: the chips run OFF) or the harness's hook.
    Synchrony phaseSync_;
    float plpConfidence_ = 0.0f;                // Pattern confidence (ACF × signal × NN agreement)
    float plpNNAgreement_ = 0.5f;               // Cross-correlation between flux fold and source-2 (mic level) fold (0-1)
                                                // Starts at 0.5 (neutral) so PLP confidence isn't penalized during warmup
    float plpMeanReliability_ = 0.0f;           // Mean per-bin reliability (low CV = consistent events)
    float plpPulseValue_ = 0.5f;               // Current pulse value (pattern at phase position)
    float cachedBassEnergy_ = 0.0f;            // Cached bass mel energy (shared by PLP + energy synthesis)
    float acfPeakStrength_ = 0.0f;                   // Normalized ACF peak of winning period (0-1)
    int plpBestPeriod_ = 33;                   // Winning period from ACF + epoch-fold scoring (frames)
    float plpAccentPhase_ = 0.0f;             // Epoch-fold accent position (0-1 within period)
    uint8_t plpBestSource_ = 0;                // 0=flux, 1=bass, 2=nn (which source won)
    uint16_t beatCount_ = 0;                    // Beat counter (increments on phase wrap)
    uint32_t lastCycleFrame_ = 0;               // The last counted accent's cycle: reported at this frame,
    float lastCycleBack_ = 0.0f;                // this many frames after it began (correctPlpPhase's newAccent)
    bool haveCycle_ = false;

    // === Onset picking (shared by every detector, see OnsetDetector.h) ===
    // Outputs never know which detector ran: control_.onset is the strength
    // (0-1 activation at the peak), control_.pulse the envelope of the
    // activation, onset density the count of picked onsets.
    float odfPeakHold_ = 0.0f;        // Peak-hold of spectral flux: energy synthesis + presence gate
    float lastPulseStrength_ = 0.0f;  // Max pulse fired by any frame processed in the last update()
    float lastFramePulse_ = 0.0f;     // Pulse fired by the most recent frame
    float lastPickPulse_ = 0.0f;      // the picker's own pulse this frame, before 4e's vote
    VerifierVote vote_;               // 4e (VerifierVote.h): untouched while verifierVote is off
    float updateOnsets_[MAX_ONSETS_PER_UPDATE] = {0};  // onsets of the last update(), in order
    uint32_t updateOnsetUs_[MAX_ONSETS_PER_UPDATE] = {0};  // their frames' completion, micros()
    uint32_t updateOnsetFrame_[MAX_ONSETS_PER_UPDATE] = {0};  // and those frames (signalFrame_)
    uint32_t lastPulseFeaturesFrame_ = 0;  // the frame lastPulseFeatures_ is from
    uint32_t currentFrameEndUs_ = 0;  // the frame processFrame() is on: when it completed
    uint32_t lastPulseUs_ = 0;        // when the strongest onset of the last update() happened
    int onsetsThisUpdate_ = 0;
    uint32_t updateStartUs_ = 0;   // time_.micros() at update() entry (onset times)
    uint32_t updateStartTicks_ = 0;  // costNow() at update() entry (mic, update costs)
    uint32_t firstPickUs_ = 0;     // time_.micros() when this update() fired its first onset
    uint32_t pendingAtStart_ = 0;  // mic samples waiting at update() entry
    FrameHook frameHook_ = nullptr;
    void* frameHookCtx_ = nullptr;
    uint32_t lastPulseFrame_ = 0;     // frameClock_ of the last onset (rhythm presence)
    bool hadOnset_ = false;           // lastPulseFrame_ is an onset's (none since boot: no rhythm presence)
    uint32_t pickerStepsSinceOnset_ = UINT32_MAX / 2;  // picker steps since the last onset (minimum gap W5)
    uint32_t shadowStepsSinceOnset_ = UINT32_MAX / 2;  // the un-biased shadow's own gap counter (snare stage D)
    float unbiasedPulse_ = 0.0f;                         // the shadow's strength this frame
    float pickerOdf_ = 0.0f;                             // the frame's largest ODF step (getPickerOdf)
    float pickerMean_ = 0.0f;                            // the picker's mean at that step (getPickerMean)
    // T1.4/T1.5 — per-onset diagnostics captured by pickOnset at every onset
    // (either detector). Consumed by the TRANSIENT JSON emitter in
    // blinky-things.ino for offline FP/TP class clustering.
    uint8_t lastPulseGateMask_ = 0;
    PulseFeatureSnapshot lastPulseFeatures_ = {0};

    // ODF of the last fresh frames, newest first ([0] = t-1). The picker's
    // max and moving-average windows read it.
    float odfHistory_[ONSET_HISTORY_MAX] = {0};
    float onsetActivation_ = 0.0f;     // Max activation over the last fresh frame's picker steps (getOnsetActivation)

    // Epoch-fold linearized buffer (raw, not mean-subtracted — for pattern extraction)
    float epochFoldLinear_[OSS_BUFFER_SIZE] = {0};

    // === Incremental ACF (SlidingAcf.h) ===
    // Exact running lag products of the three rhythm sources over the OSS window, updated
    // every frame. The decision reads them instead of recomputing the ACF from scratch.
    // Lags read: pass 1 up to ACF_MAX_LAG + ACF_STEP, syncopation bar lags up to
    // MAX_PATTERN_LEN, refinement up to count/2 + ACF_REFINE_MAX_K/2 + 1 (long-lag window
    // and its parabola neighbour).
    static constexpr int ACF_REFINE_MAX_K = 12;
    static constexpr int ACF_TABLE_MAX_LAG = OSS_BUFFER_SIZE / 2 + ACF_REFINE_MAX_K / 2 + 2;
    static_assert(ACF_TABLE_MAX_LAG >= MAX_PATTERN_LEN + 3, "table must cover the syncopation and bar-refine lags");
    // Pushes the table may be held for: from a snapshot to the refinement that reads it
    // (<= 4 frames, see runAcfJob) plus the catch-up after it.
    static constexpr int ACF_TABLE_SLACK = 16;
    using RhythmAcf = SlidingAcf<OSS_BUFFER_SIZE, ACF_TABLE_MAX_LAG, ACF_TABLE_SLACK>;
    RhythmAcf acfTable_[3];                       // 0 = bass flux (OSS), 1 = bass energy, 2 = mic level
    // Each source's window end sums (RhythmAcf::prefixSums), kept for the decision and extended as reads reach
    // longer lags (acfCentered). One pool, a region per source: up to a bar's lags (tier 267) every source keeps its
    // own, so pass 2 switching between sources rebuilds nothing; a source reading the whole table (the long-lag
    // refinement) takes 405 entries and evicts the source it overlaps. The pool is the two head and tail arrays it
    // replaced (2026-12-25).
    static constexpr int ACF_PREFIX_POOL = 2 * (ACF_TABLE_MAX_LAG + 1);
    static constexpr int ACF_PREFIX_REGION = ACF_PREFIX_POOL / 3;
    int64_t acfPrefix_[ACF_PREFIX_POOL] = {};
    int acfPrefixStart_[3] = {0, 0, 0};
    int acfPrefixMaxLag_[3] = {-1, -1, -1};   // -1: none built for this window
    double acfSumOverN2_[3] = {0.0, 0.0, 0.0};
    // acfCentered's values this decision, direct-mapped by (lag, source): pass 2 reads a lag again within a few reads
    // (rAt then rB, a refinement re-reading a peak), ~110 of ~450 reads a decision. Key src * 405 + lag, -1 empty.
    static constexpr int ACF_MEMO = 128;
    int16_t acfMemoKey_[ACF_MEMO];
    float acfMemoVal_[ACF_MEMO] = {0};
    void acfTablesChanged();                      // the tables' window moved: forget every sum and value read from it
    static_assert(ACF_PREFIX_REGION > MAX_PATTERN_LEN + 3, "a bar's lags fit a source's prefix region");
    static_assert(ACF_PREFIX_REGION + ACF_TABLE_MAX_LAG + 1 <= ACF_PREFIX_POOL, "source 1's whole table fits the pool");
    static_assert(3 * (ACF_TABLE_MAX_LAG + 1) <= 32767, "memo key fits int16_t");
    static_assert((ACF_MEMO & (ACF_MEMO - 1)) == 0, "memo size is a power of two");

    // === Tempo decision, spread over one acfPeriodMs cycle (runAcfJob) ===
    // Frame 0 snapshots the sources (linearized, mean-subtracted) and the ACF tables, and
    // runs pass 1 + candidate generation; pass 2 scores the candidates across the next
    // frames; then refinement + accent fold decide and apply; then PLP. Every step reads
    // the snapshot, so the decision is the one the old inline code made at frame 0; it is
    // applied a few frames later with the phase target moved on by the frames elapsed.
    struct AcfCandidate {
        float acfStrength;
        int period;
        int source;
        int multiplier;   // 1=beat, 2/3/4=bar-level (6 and 8 too for a long repeat, longCycle)
        bool derived;     // syncopation-derived (#166): score scaled by syncopatedCandidateScale
    };
    static constexpr int ACF_TOP_N = 5;
    static constexpr int ACF_NUM_MULTIPLIERS = 4;
    static constexpr int ACF_SYNC_FRACS = 2;
    static constexpr int ACF_SYNC_MULTS = 2;
    static constexpr int ACF_SOURCES = 3;
    // each beat peak's multiples and derived bars, and one long repeat per source (longCycle)
    static constexpr int ACF_MAX_CANDIDATES = ACF_TOP_N * (ACF_NUM_MULTIPLIERS + ACF_SYNC_FRACS * ACF_SYNC_MULTS) + ACF_SOURCES;
    static constexpr int ACF_MAX_PASS2_GROUPS = 3;
    AcfCandidate acfCands_[ACF_MAX_CANDIDATES] = {};
    int acfNumCands_ = 0;
    int acfNextCand_ = 0;
    // Pass 2 running best
    float acfBestScore_ = -1.0f;
    float acfBestStrength_ = 0.0f;
    float acfBestAccentBin_ = 0.0f;
    int acfBestPeriod_ = 0;
    float acfBestPeriodF_ = 0.0f;   // the winner's fractional period (acfRefinePeriod)
    int acfBestSource_ = 0;
    int acfBestMultiplier_ = 1;
    bool acfBestDerived_ = false;
    // 4c (plan 5.3c; S1Cycle.h): the bests kept in S1's lock's family beside the running best above, which stays the
    // unfiltered decision S1 reads; the host switch S1Cycle::mode() is OFF on the chips (nothing kept, as before)
    S1Cycle s1c_;
    // Design 1 (BarCycle.h): each candidate's pass-2 score this decision (-1: not scored) and fractional period, for
    // the hypotheses' families at acfDecide
    float acfCandScore_[ACF_MAX_CANDIDATES] = {0};
    float acfCandPeriodF_[ACF_MAX_CANDIDATES] = {0};
    // H2 (plan 5.3h; TatumPeriod.h): the best kept among the candidates the tatum supports, beside the running best;
    // tatumPeriod 0 (the default) keeps nothing, as before
    TatumPeriod tp_;
    // Design 1 (BarCycle.h): the tatum at this decision's snapshot, for H2's soft factor (none while barcycle is off)
    Tatum::Measured barTau_ = {false, 0.0f};
    bool barTauMeasured_ = false;   // measured at this snapshot (RhythmSignals' report reuses it, as H2's)
    // Snapshot
    int acfSnapCount_[3] = {0, 0, 0};
    float acfSnapLevelEnv_ = 0.0f;
    uint32_t acfSnapFrame_ = 0;
    // Job schedule (frame offsets from the snapshot frame; see runAcfJob)
    bool acfJobActive_ = false;
    bool acfJobDecided_ = false;   // refinement done: the tables may move again
    int acfJobOffset_ = 0;
    int acfJobGroups_ = 1;
    int acfJobPeriodFrames_ = 1;
    float acfJobPhaseFrames_ = 0.0f;  // phase time (frames) elapsed since the snapshot frame
    // Pass 2's scoring parameters as at the snapshot: the job spreads over frames and the console can change them in
    // between, so every candidate of one decision is scored with one set (2026-12-08).
    float acfJobDecay_ = 0.0f;        // plpDecayRate
    // The epochs' recency weights at acfJobDecay_ (acfEpochWeight): expf(-acfJobDecay_ * k), each computed once per
    // decision, k < acfDecayCount_ (0 at the snapshot). 48 holds every epoch of a fold at a period above 16.5 frames
    // (792 / 48); a later epoch's weight is computed as before.
    static constexpr int ACF_DECAY_TABLE = 48;
    float acfDecayTable_[ACF_DECAY_TABLE] = {0};
    int acfDecayCount_ = 0;
    float acfJobPriorWidth_ = 0.0f;   // tempoPriorWidth
    float acfJobSyncScale_ = 1.0f;    // syncopatedCandidateScale
    uint32_t acfJobPass2Ticks_ = 0;  // this decision's pass 2 so far (cost clock ticks)
    uint32_t acfJobTicks_ = 0;       // this decision's ACF work so far (cost clock ticks; acfCost_)
#ifdef BLINKY_HOST_HARNESS
    AcfTraceHook acfTraceHook_ = nullptr;
    void* acfTraceCtx_ = nullptr;
    SignalsTraceHook signalsTraceHook_ = nullptr;
    void* signalsTraceCtx_ = nullptr;
    RhythmOverrideHook rhythmOverrideHook_ = nullptr;
    void* rhythmOverrideCtx_ = nullptr;
    CandidateFilterHook candFilterHook_ = nullptr;
    void* candFilterCtx_ = nullptr;
    PhaseTraceHook phaseTraceHook_ = nullptr;
    void* phaseTraceCtx_ = nullptr;
    bool acfCandKeep_[ACF_MAX_CANDIDATES] = {};
    TatumPeriodHook tatumPeriodHook_ = nullptr;
    void* tatumPeriodCtx_ = nullptr;
    uint32_t acfSnapSignalFrame_ = 0;   // the snapshot's frame on RhythmSignals' clock (H2's trace)
    // pass 2's scored candidates, in its order (H2's trace)
    float acfScoredF_[ACF_MAX_CANDIDATES] = {};
    int16_t acfScoredP_[ACF_MAX_CANDIDATES] = {};
    uint8_t acfScoredM_[ACF_MAX_CANDIDATES] = {};
    float acfScoredS_[ACF_MAX_CANDIDATES] = {};
    int acfScoredN_ = 0;
#endif
    uint32_t lastFrameEndSampleIdx_ = 0;  // See getLastFrameEndSampleIdx()
    bool haveFrameEnd_ = false;           // lastFrameEndSampleIdx_ is a real frame end (PhaseClock)

    // === Onset density ===
    float onsetDensity_ = 0.0f;
    int onsetCountInWindow_ = 0;
    uint32_t onsetDensityWindowStart_ = 0;

    // === Pulse envelope (driven by the onset activation) ===
    float pulseEnvelope_ = 0.0f;     // Decaying envelope triggered by onset events

    // === Frame clock ===
    uint32_t frameClock_ = 0;         // Spectral frames processed since boot
    RhythmSignals rhythmSignals_;     // coupled-rhythm signals, reported only
    PatternLockSignal::Shadow* plShadow_ = nullptr;   // the shadow record's store (plShadowStore), on the heap
    uint32_t signalFrame_ = 0;        // their clock: frames of audio (processed + lost to overruns), as the phase
    int srcBestLag_[3] = {0, 0, 0};   // each rhythm source's best beat lag at the last snapshot (S2's votes, plan 4.6)
    float srcBestStr_[3] = {0.0f, 0.0f, 0.0f};
    int framesThisUpdate_ = 0;        // Frames processed by the last update() (0 = no new audio)
    int framesSinceAcf_ = 0;          // ACF/PLP analysis cadence is counted in frames

    // === Smoothed levels (gating must not sample one instant) ===
    float levelEnv_ = 0.0f;           // ~1 s EMA of mic normalized level (PLP confidence gate)

    // === ACF timing ===
    uint32_t lastAcfDurationMs_ = 0;  // Timing: last runAcf()+updatePlpAnalysis() duration
    uint32_t lastPlpMs_ = 0;       // Timing: last updatePlpAnalysis() duration

    // The cost windows (CostWindow.h): us of the fine cost clock, the last closed window.
    static constexpr uint32_t COST_WINDOW_MS = CostWindow::WINDOW_MS;
    // A cost span's ends (costNow) and its length in us (costUs); ticks are uint32 differences.
    uint32_t costNow() const { return time_.costTicks(); }
    uint32_t costUs(uint32_t ticks) const { return ticks / time_.costTicksPerUs(); }
    CostWindow acfCost_;
    CostWindow plpCost_;
    CostWindow acfSliceCost_;
    CostWindow acfStageCost_[ACF_STAGE_COUNT];
    CostWindow micCost_;
    CostWindow spectralCost_;
    CostWindow frameCost_;
    CostWindow updateCost_;
    // RhythmSignals' cost profile: rsProfileBytes() counts these (keep it in step).
    CostWindow rsCost_;
    uint32_t rsFrameUs_ = 0;   // this frame's RhythmSignals ticks so far (ISystemTime::costTicks; us when added)
    CostWindow rsStageCost_[RS_STAGES];
    uint32_t rsStageTicks_[RS_STAGES] = {0};
    typedef RsOwnTime<RS_STAGES, COST_WINDOW_MS> RsOwn;
    RsOwn rsOwn_;                  // own time per stage, from each timed span (rsSpan)
    bool rsFrameDirty_ = false;    // an interrupt landed in one of this frame's timed spans
    CostWindow snCost_;
    uint32_t snFrameUs_ = 0;   // this frame's snare-score ticks (part of rsFrameUs_)

    // === Load shedding (setLoadShed) ===
    bool shedHalfExpensive_ = false;
    bool shedAllExpensive_ = false;
    bool shedDeferTempo_ = false;
    int expensiveFramesThisUpdate_ = 0;
    uint16_t framesSinceExpensive_ = 0xFFFF;  // frames since one ran the expensive work


    // === Pattern slot cache (v82) ===
    PatternSlot slots_[SLOT_COUNT] = {};
    float currentDigest_[SLOT_BINS] = {0};
    int activeSlot_ = -1;
    uint16_t lastSlotCheckBeat_ = 0;
    float prevBpm_ = 120.0f;          // For BPM shift detection
    uint32_t slotResets_ = 0;         // slot-cache resets on a tempo jump (getSlotResetCount)

    // === Scratch buffers (loop-task only) ===
    // The Arduino loop task has a 4 KB stack (core LOOP_STACK_SZ = 256*4
    // words) with FreeRTOS overflow checking on. runAcf/updatePlpAnalysis/
    // checkPatternSlots used to put up to four 1 KB arrays on it at once —
    // a stack overflow there is a crash loop on a sealed device. Members
    // cost static RAM (plenty free) instead of stack. Never used re-entrantly:
    // all callers run sequentially inside update() on the loop task.
    float scratchFold_[MAX_PATTERN_LEN];  // runAcf folds, checkPatternSlots resample
    float scratchRaw_[MAX_PATTERN_LEN];   // updatePlpAnalysis patternRaw; the pattern lock's fold at a cycle call
    float scratchVar_[MAX_PATTERN_LEN];   // updatePlpAnalysis perBinVariance; the pattern lock's fold at a cycle call
    float scratchNN_[MAX_PATTERN_LEN];    // updatePlpAnalysis NN fold

    // === Output ===
    AudioControl control_;

    // === Internal methods ===
    // Everything that must run exactly once per spectral frame. elapsedFrames:
    // real time the frame covers on the sample clock (1, more after an overrun).
    // mayRunExpensive: this frame may run the detector's expensive work.
    void processFrame(bool mayRunExpensive, float elapsedFrames);
    void addOssSample(float ungatedFlux);
    void addBassSample(float bassEnergy);
    void pushRhythmSample(int src, float x);    // incremental ACF table (deferred apply)
    float acfCentered(int src, int lag);         // mean-subtracted lag sum of the snapshot window
    float acfEpochWeight(int k);                 // epoch k's recency weight in this decision's folds
    void phaseS5Event();                          // 4f: one kick event's coupling (PhaseS5.h)
    void emitOnset(float pulse, uint32_t us, uint32_t frame);     // one frame's onset into the outputs (after 4e's vote, if on)
    void voteFrame(float pulse);                  // 4e: the vote's step (VerifierVote.h)
    void signalsDecision(float periodF);          // feed a tempo decision to rhythmSignals_ (0 = no candidate)
    // a counted accent starts a cycle for rhythmSignals_; laterAccents: accents crossed after it in this frame
    void signalsCycle(float period, uint32_t laterAccents = 0);
    void rsSpan(int stage, uint32_t ticks, bool clean);  // one timed span's share of a stage (rsStageTicks_, rsOwn_)
    static float trustToGate(float q);            // Q onto the rhythmStrength gate scale (plan 4a)
    const float* acfSource(int src) const;       // linearized, mean-subtracted snapshot of a source
    void acfSnapshot(int periodFrames);          // frame 0: linearize, pass 1, candidates
    void sourceVote(int src, int count, int step, float zeroLag);   // S2's per-source vote (srcBestLag_)
    void sourceVoteAt(int src, int lag, float r);
    int acfLongCandidates(int n, const float* zeroLags);   // longCycle: each source's strongest repeat; the new count
    void acfScoreCandidates(int upTo);           // pass 2 for candidates [acfNextCand_, upTo)
    float acfRefinePeriod(int src, int period);  // a candidate's fractional period
    void acfDecide();                            // refinement, accent fold, apply period + phase
    void barCycleDecision(float cycleF);         // Design 1: the decision's families, their bars, to RhythmSignals
    void acfMetre(float beat, float& d, float& var);   // Design 1: Davies & Plumbley's duple/triple sums at a beat
    void runAcfJob(bool finishAll);              // the steps due at this frame offset
    bool acfPlpDue() const;                      // PLP runs in this frame's job step
    float pickOnset(const OnsetEvidence& ev, const OnsetDetectorParams& params);  // One frame; returns onset strength (0 = none)
    OnsetDetectorParams detectorParams() const;
    void updatePlpAnalysis();       // Epoch-fold + bass ACF + cross-correlate (ACF cadence)
    void advancePlpPhase(float frames);  // Advance phase by `frames` + read pattern value
    float patternValueAt(float phase) const;  // accent-aligned PLP pattern, interpolated
    void correctPlpPhase(float targetPhase, float gain);
    void countBeat();
    void synthesizeOutputs(float dt, uint32_t nowMs);

    // Pattern slot cache methods
    void checkPatternSlots();
    int allocateSlot();
    static void resamplePattern(const float* src, int srcLen, float* dst, int dstLen);
    static float cosineSimilarity(const float* a, const float* b, int len);

};
