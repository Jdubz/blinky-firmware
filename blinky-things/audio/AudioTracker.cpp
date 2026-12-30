#include "AudioTracker.h"
#include "../types/BlinkyAssert.h"
#include "../types/FiniteBits.h"
#include "HostCostHook.h"
#include "BpmJump.h"
#include "SeedTemplates.h"
#include "FoldLinear.h"
#include "PatternBias.h"
#include <math.h>
#include <string.h>
#include <new>  // std::nothrow (the shadow record's store)

// Constants moved to AudioTracker public members (v74) for tuning via serial console.
// Previous hardcoded values: ODF_CONTRAST=2.0, PULSE_THRESHOLD_MULT=2.0,
// PULSE_MIN_LEVEL=0.03, PULSE_ONSET_FLOOR=0.1

static constexpr float TWO_PI_F = 6.28318530718f;

// Cold-start template bank (SeedTemplates.h, shared with the pattern lock signal's K_MEM): used ONLY for 1-bar seeding
// during cold start, not for runtime matching or caching.
static_assert(SLOT_BINS == SEED_TEMPLATE_BINS, "SLOT_BINS must match SEED_TEMPLATE_BINS for cosine similarity");

static inline float clampf(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

// ============================================================================
// Construction / Lifecycle
// ============================================================================

// RhythmSignals' cost profile reads the fine cost clock through a plain function (RsProfile::now): the system time the
// tracker was built with. One tracker per firmware; the host harness builds one at a time.
static ISystemTime* g_profileTime = nullptr;
static uint32_t profileNow() { return g_profileTime ? g_profileTime->costTicks() : 0u; }

AudioTracker::AudioTracker(IPdmMic& pdm, ISystemTime& time)
    : time_(time)
    , mic_(pdm, time)
    , spectral_()
{
    g_profileTime = &time;
    RsProfile::now() = profileNow;
    acfTablesChanged();   // the memo's keys start empty (-1)
}

AudioTracker::~AudioTracker() {
    end();
}

bool AudioTracker::begin(uint32_t sampleRate) {
    if (!mic_.begin(sampleRate)) return false;
    spectral_.begin();
    spectral_.setClock(&time_);  // times the onset STFT for `json info` (#178)
    haveFrameEnd_ = false;

    // Onset detector selection (OnsetDetector.h).
#if BLINKY_ONSET_NN_ENABLED
    // An NN build has one detector: if the model doesn't initialize (a build or model-export bug), it says so and
    // detects no onsets. It never runs another detector in the NN's name.
    BLINKY_ASSERT(nnDetector_.begin(), "FrameOnsetNN failed to initialize (getInitError()): no onsets");
    detector_ = &nnDetector_;
#  ifdef ONSET_MODEL_USE_PCEN
    nnDetector_.model().setPcenEnabled(true);
#  endif
#else
    // Disabled by design (see BLINKY_ONSET_NN_ENABLED in AudioTracker.h):
    // onsets come from spectral flux, the only detector in this build (`show nn` says so).
    detector_ = &fluxDetector_;
#endif

    // Initialize all time-based state to current time to avoid
    // instant triggers on first update (nowMs >> 0 would fire immediately)
    uint32_t now = time_.millis();
    onsetDensityWindowStart_ = now;
    resetSlots();

    return true;
}

OnsetDetectorParams AudioTracker::detectorParams() const {
    return OnsetDetectorParams{fluxPeakWeight, fluxAverageFrames, pulseOnsetFloor, nnProfile};
}

bool AudioTracker::selectOnsetDetector(const char* name) {
    if (strcmp(name, fluxDetector_.name()) == 0) { detector_ = &fluxDetector_; return true; }
    if (strcmp(name, nnDetector_.name()) == 0 && nnDetector_.model().isReady()) {
        detector_ = &nnDetector_;
        return true;
    }
    return false;
}

void AudioTracker::end() {
    mic_.end();
}

int AudioTracker::getHwGain() const {
    return mic_.getHwGain();
}

void AudioTracker::resetSlots() {
    for (int i = 0; i < SLOT_COUNT; i++) {
        memset(slots_[i].bins, 0, sizeof(slots_[i].bins));
        slots_[i].confidence = 0.0f;
        slots_[i].totalBars = 0;
        slots_[i].age = 0;
        slots_[i].valid = false;
        slots_[i].seeded = false;
    }
    memset(currentDigest_, 0, sizeof(currentDigest_));
    activeSlot_ = -1;
    lastSlotCheckBeat_ = 0;
}

uint32_t AudioTracker::discardSetupBacklog() {
    const uint32_t dropped = mic_.discardBacklog();
    haveFrameEnd_ = false;  // the first frame after this starts the sample clock afresh
    return dropped;
}

// ============================================================================
// Main Update Loop
// ============================================================================

const AudioControl& AudioTracker::update(float dt) {
    uint32_t nowMs = time_.millis();
    updateStartUs_ = time_.micros();
    updateStartTicks_ = costNow();

    // 1. Mic input
    mic_.update(dt);
    micCost_.add(costUs(costNow() - updateStartTicks_), nowMs);

    // Per-update aggregates: update() may process 0..N spectral frames.
    lastPulseStrength_ = 0.0f;
    lastPulseUs_ = 0;
    framesThisUpdate_ = 0;
    expensiveFramesThisUpdate_ = 0;
    onsetsThisUpdate_ = 0;

    // 2. Drain the PDM ring, processing EVERY spectral frame exactly once.
    //
    // The spectral frame (62.5 Hz) is the only clock for rhythm analysis.
    // Each frame runs the full chain in processFrame(): NN inference, pulse
    // detection, OSS/bass/NN buffers, ACF cadence, PLP phase step. The main
    // loop's rate only decides how many frames are handled per call.
    //
    // History: pre-b208 only the LAST frame of a catch-up burst reached the
    // NN / OSS / pulse detector, and the PLP phase advanced once per loop
    // iteration. With the loop at ~43 fps a third of all frames were
    // invisible to tempo + onset detection, the NN's input window held
    // frames unevenly spaced in time (unlike training), and phase drifted
    // at loopFps/62.5 of the true tempo.
    //
    // Reads are sized with samplesNeeded() so the accumulator never
    // discards samples (windows stay contiguous).
    static int16_t sampleBuffer[SpectralConstants::FFT_SIZE];  // static: avoid stack churn
    // A full mic ring holds this many frames; draining that many per call
    // means a stall never leaves backlog that would later overrun.
    constexpr int MAX_DRAIN_ITERS = 8;
    // cppcheck-suppress knownConditionTrueFalse  // a compile-time check: true is the point
    static_assert(MAX_ONSETS_PER_UPDATE >= MAX_DRAIN_ITERS + 1,
                  "one onset per frame, plus 4e's vote's one held onset: the onset list must hold a whole update");
    // Drain only the samples already waiting when update() starts. Samples
    // that arrive while we process (one NN inference is ~12 ms, close to the
    // 16 ms frame period) wait for the next update(). Chasing them was the
    // b208-b210 livelock: every frame looked like the newest, every frame
    // ran the NN, and update() returned only after MAX_DRAIN_ITERS frames,
    // starving the renderer (hat_v1 b210: 12 fps, 62.4 inferences/s).
    uint32_t samplesBudget = mic_.getPendingSamples();
    pendingAtStart_ = samplesBudget;
    for (int drainIter = 0; drainIter < MAX_DRAIN_ITERS && samplesBudget > 0; drainIter++) {
        const uint32_t tFrame = costNow();
        uint32_t overrunsBefore = AdaptiveMic::getOverrunCount();
        uint32_t want = static_cast<uint32_t>(spectral_.samplesNeeded());
        if (want > samplesBudget) want = samplesBudget;
        int samplesRead = mic_.getSamplesForExternal(sampleBuffer, static_cast<int>(want));
        samplesBudget -= static_cast<uint32_t>(samplesRead);
        if (AdaptiveMic::getOverrunCount() != overrunsBefore) {
            spectral_.markDiscontinuity();  // samples were dropped inside this window
        }
        if (samplesRead == 0) break;  // ring empty
        spectral_.addSamples(sampleBuffer, samplesRead);
        if (!spectral_.hasSamples()) break;  // partial window — rest arrives next update()
        const uint32_t tSpectral = costNow();
        spectral_.process();
        spectralCost_.add(costUs(costNow() - tSpectral), time_.millis());
        BLINKY_HOST_COST(HostCost::FRAME);
        // Absolute mic-sample index at which this window ended. Shared
        // timeline with the record stream (RecordStream).
        const uint32_t frameEnd = mic_.getExternalReadIndex();
        // When this frame's last sample arrived: now, less the audio heard since (on the mic's sample count, so not
        // later when update() runs late).
        currentFrameEndUs_ = time_.micros() - static_cast<uint32_t>(
            static_cast<uint64_t>(mic_.samplesHeardSince(frameEnd, time_.millis())) * 1000000ULL /
            static_cast<uint32_t>(SpectralConstants::SAMPLE_RATE));
        // Real time this frame covers on the sample clock (#261): one frame
        // normally, more when an overrun dropped samples inside it. The
        // phase advances by this, so dropped audio doesn't put the beat
        // behind real time.
        float elapsedFrames = 1.0f;
        if (haveFrameEnd_) {
            const uint32_t span = frameEnd - lastFrameEndSampleIdx_;
            // A span beyond any real stall means the index jumped (mic
            // restart): count it as one frame, and say so.
            BLINKY_ASSERT_ONCE(span <= PhaseClock::MAX_FRAME_SPAN_SAMPLES,
                "AudioTracker: frame span beyond any real stall (mic sample index jumped)");
            if (span <= PhaseClock::MAX_FRAME_SPAN_SAMPLES) {
                elapsedFrames = PhaseClock::framesFromSamples(span);
            }
        }
        lastFrameEndSampleIdx_ = frameEnd;
        haveFrameEnd_ = true;
        // CPU guard: run the NN only on the last complete frame of this
        // update's budget. Every frame is still pushed into the NN window, so
        // its input stays evenly spaced; NN cost per update() is at most one
        // inference. The budget is fixed at entry, so arrivals during the
        // inference can't turn the next frame into "the newest" again.
        bool moreFramesPending =
            samplesBudget >= static_cast<uint32_t>(SpectralConstants::FFT_SIZE);
        // Load shedding (setLoadShed, core/audio/LoadGovernor.h) on top of that guard. Half:
        // at least one frame without the expensive work since the last one that had it
        // (counted, not by frame parity: with the guard picking each update's last frame, a
        // run of 2-frame updates would always land on one parity, all or nothing).
        const bool shedAllows = !shedAllExpensive_ && (!shedHalfExpensive_ || framesSinceExpensive_ >= 1);
        const bool expensive =
            (!moreFramesPending || drainIter == MAX_DRAIN_ITERS - 1) && shedAllows;
        if (expensive) {
            expensiveFramesThisUpdate_++;
            framesSinceExpensive_ = 0;
        } else if (framesSinceExpensive_ < 0xFFFF) {
            framesSinceExpensive_++;
        }
        processFrame(expensive, elapsedFrames);
        framesThisUpdate_++;
        frameCost_.add(costUs(costNow() - tFrame), time_.millis());
        if (rhythmSignalsEnabled) {
            // Ticks of the fine cost clock (ISystemTime::costTicks: TIMER4 at 16 MHz on the nRF52840), as us.
            const uint32_t tpu = time_.costTicksPerUs();
            const uint32_t now = time_.millis();
            rsCost_.add(rsFrameUs_ / tpu, now);
            snCost_.add(snFrameUs_ / tpu, now);
            // Preemption (ISystemTime::costExceptions): the wall windows count every frame; the own-time window took
            // each span's stages as they ran (rsSpan) and closes with rsCost_ (same frames, same time).
            rsOwn_.frame(!rsFrameDirty_, rsFrameUs_ / tpu, tpu, now);
            for (int k = 0; k < RS_STAGES; k++) {
                rsStageCost_[k].add(rsStageTicks_[k] / tpu, now);
                rsStageTicks_[k] = 0;
            }
        }
        rsFrameUs_ = 0;
        rsFrameDirty_ = false;
        snFrameUs_ = 0;
    }

    // 3. No silence detection. Every detector tried (relative level, a
    // fixed absolute gate, an adaptive noise floor) either reset tempo in
    // breakdowns / dense music or swallowed quiet music on this weak mic.
    // On edm/ at device-like levels the adaptive floor reset 487-2159 times
    // in music; never resetting gave 0 false resets and re-locked on a new
    // song as fast or faster (2.1-12.0 s vs 2.7-12.3 s). When music stops,
    // rhythm confidence falls as the analysis buffers fill with room noise.

    // Smoothed normalized level for PLP confidence gating (~1 s EMA). A
    // single instantaneous sample often lands in the sidechain dip between
    // kicks and reads ~0, repeatedly collapsing confidence.
    {
        float a = 1.0f - expf(-dt / 1.0f);
        levelEnv_ += a * (mic_.getLevel() - levelEnv_);
    }

    // 4. Pattern slot cache: check every bar (4 beats)
    if ((beatCount_ & 3) == 0 && beatCount_ != lastSlotCheckBeat_) {
        lastSlotCheckBeat_ = beatCount_;
        if (plpConfidence_ > 0.1f) {
            checkPatternSlots();
#ifdef BLINKY_HOST_HARNESS
            if (phaseTraceHook_) phaseTraceHook_(phaseTraceCtx_, 'S', signalFrame_, nullptr, 0, plpPattern_, plpPatternLen_);
#endif
        }
    }

    // 5. Output synthesis
    synthesizeOutputs(dt, nowMs);

    if (framesThisUpdate_ > 0) updateCost_.add(costUs(costNow() - updateStartTicks_), time_.millis());
    return control_;
}

// ============================================================================
// Per-frame processing (the frame clock)
// ============================================================================

void AudioTracker::processFrame(bool mayRunExpensive, float elapsedFrames) {
    frameClock_++;
    // The rhythm signals' clock advances as the phase does: by the audio this frame covers (1 normally, more
    // after an overrun dropped samples), so kick times and cycle starts stay on one clock.
    {
        const long adv = lroundf(elapsedFrames);
        signalFrame_ += static_cast<uint32_t>(adv < 1 ? 1 : adv);
    }

    // --- Onset evidence for this frame (the detector in use) ---
    // Only onset detection reads it; the rhythm buffers below take bass flux,
    // bass energy and mic level whichever detector runs (#155).
    const OnsetDetectorParams params = detectorParams();
    const OnsetEvidence ev = detector_->process(spectral_, params, mayRunExpensive);

    // --- Discrete onset + activation: shared peak picking and gates ---
    float pulse = pickOnset(ev, params);
    lastPickPulse_ = pulse;
    // 4e (VerifierVote.h, plan 5.3g): with the vote on, the frame's onset is decided after the frame's snare step
    // (below); off, it goes out here as before. A held onset still goes out if the vote is switched off.
    BLINKY_ASSERT_ONCE(verifierVote < VerifierVote::MODES, "AudioTracker: verifierVote out of range");
    const bool voteOn = verifierVote != VerifierVote::OFF || vote_.holding();
    if (!voteOn) {
        vote_.idle();
        emitOnset(pulse, currentFrameEndUs_, signalFrame_);
    }

    // --- Rhythm buffers ---
    // Bass-only flux for ACF period detection — isolates kick energy.
    // Hi-hats/snares in the high band create non-periodic ACF peaks that
    // overwhelm the kick pattern (especially in breakbeat/DnB).
    float bassFlux = spectral_.getBassFlux();
    const uint32_t kicksBefore = rhythmSignals_.kickEvents();   // 4f: a kick event this frame (phaseS5Event)
    if (rhythmSignalsEnabled) {
        const uint32_t xRs = time_.costExceptions();
        const uint32_t tRs = time_.costTicks();
        // The kick evidence's input (plan 4.25): the 11 bands' mean magnitude before the compressor.
        static_assert(KickEvidence::LAST_BIN_END == SpectralConstants::NUM_BINS,
                      "the kick evidence's bands end at the last bin");
        float rawBands[KickEvidence::NB];
        KickEvidence::bandMeans(spectral_.getPreWhitenMagnitudes(), rawBands);
        const uint32_t tBands = time_.costTicks();
        const uint32_t ke0 = RsProfile::acc()[RsProfile::KICK_EVIDENCE];
        rhythmSignals_.onFrame(signalFrame_, bassFlux, spectral_.getHighFlux(), spectral_.getSuperFlux(), rawBands);
        const uint32_t tEnd = time_.costTicks();
        const uint32_t ke = RsProfile::acc()[RsProfile::KICK_EVIDENCE] - ke0;
        // cppcheck-suppress knownConditionTrueFalse ; a hardware counter: it moves when an interrupt lands
        const bool cleanF = time_.costExceptions() == xRs;
        rsSpan(RS_STAGE_KE_BANDS, tBands - tRs, cleanF);
        if (ke) rsSpan(RS_STAGE_KICK_EVIDENCE, ke, cleanF);
        rsSpan(RS_STAGE_PICKERS, (tEnd - tBands) - ke, cleanF);
        rsFrameUs_ += tEnd - tRs;
        // The snare score (stage D, reported only): the un-biased shadow picker's candidates and this frame's spectrum,
        // the inputs the host harness's frame dump records under the same names.
        const SnareFrame sf{unbiasedPulse_, spectral_.getMagnitudes(), onsetActivation_, spectral_.getSuperFlux(),
                            spectral_.getSpectralFlux(), bassFlux, spectral_.getHighFlux(), spectral_.getRawHFC(),
                            spectral_.getRawFlatness(), spectral_.getRawCrest(), spectral_.getSpectralCentroid(),
                            spectral_.getRawRolloff(), spectral_.getRawSpectralFlux(),
                            spectral_.getSnareNoiseBandFlux(), spectral_.getSnareBandFluxSum()};
        const uint32_t xSn = time_.costExceptions();
        const uint32_t tSn = time_.costTicks();
        if (pulse > 0.0f) rhythmSignals_.onPick(signalFrame_);   // the onset verifier: before its candidate's step
        if (VV_MUTANT == 9 && voteOn) voteFrame(pulse);   // mutant 9: the vote before the snare step
        rhythmSignals_.onSnareFrame(signalFrame_, sf);
        snFrameUs_ = time_.costTicks() - tSn;
        // cppcheck-suppress knownConditionTrueFalse ; a hardware counter: it moves when an interrupt lands
        rsSpan(RS_STAGE_SNARE, snFrameUs_, time_.costExceptions() == xSn);
        rsFrameUs_ += snFrameUs_;
        // Part C's Design 1 (BarCycle.h): at most one hypothesis's spread fold advances (updatePlpAnalysis' buffers
        // are free between calls), timed as the pattern lock's work
        rhythmSignals_.setBarCycle(barCycle);
        if (barCycle) {
            const uint32_t xB = time_.costExceptions();
            const uint32_t tB = time_.costTicks();
            rhythmSignals_.onBarFrame(signalFrame_, scratchRaw_, scratchVar_);
            const uint32_t dB = time_.costTicks() - tB;
            // cppcheck-suppress knownConditionTrueFalse ; a hardware counter: it moves when an interrupt lands
            rsSpan(RS_STAGE_PATTERN_LOCK, dB, time_.costExceptions() == xB);
            rsFrameUs_ += dB;
        }
#ifdef BLINKY_HOST_HARNESS
        if (signalsTraceHook_) {
            float in[4 + KickEvidence::NB] = {static_cast<float>(signalFrame_), bassFlux, spectral_.getHighFlux(),
                                              spectral_.getSuperFlux()};
            for (int b = 0; b < KickEvidence::NB; b++) in[4 + b] = rawBands[b];
            signalsTraceHook_(signalsTraceCtx_, 'F', in, 4 + KickEvidence::NB, rhythmSignals_);
        }
#endif
    }
    // 4e: the vote, after the snare step has started the candidate at a pick's frame (or decided a held pick's)
    if (voteOn && VV_MUTANT != 9) voteFrame(pulse);

    float bassContrast;
    if (odfContrast == 2.0f) {
        bassContrast = bassFlux * bassFlux;
    } else if (odfContrast == 1.0f) {
        bassContrast = bassFlux;
    } else if (odfContrast == 0.5f) {
        bassContrast = sqrtf(bassFlux);
    } else {
        bassContrast = powf(bassFlux, odfContrast);
    }
    bassContrast = clampf(bassContrast, 0.0f, 1.0f);
#ifdef BLINKY_HOST_HARNESS
    if (rhythmOverrideHook_) bassContrast = rhythmOverrideHook_(rhythmOverrideCtx_, 0, bassContrast);
#endif

    addOssSample(bassContrast);
    pushRhythmSample(0, bassContrast);

    // Bass energy (PLP dual-source AND energy synthesis). Mel bands 0-5
    // cover the bass region (mel band indices, not FFT bins).
    const float* mel = spectral_.getBassMelBands();  // member array, never null
    cachedBassEnergy_ = 0.0f;
    for (int i = 0; i < SharedSpectralAnalysis::BASS_MEL_BANDS; i++) cachedBassEnergy_ += mel[i];
    cachedBassEnergy_ /= static_cast<float>(SharedSpectralAnalysis::BASS_MEL_BANDS);
    float rhythmSource1 = cachedBassEnergy_;
#ifdef BLINKY_HOST_HARNESS
    if (rhythmOverrideHook_) rhythmSource1 = rhythmOverrideHook_(rhythmOverrideCtx_, 1, rhythmSource1);
#endif
    addBassSample(rhythmSource1);
    pushRhythmSample(1, rhythmSource1);

    // Tempo/phase source 2 is the mic level in BOTH modes, never the NN
    // activation. The NN fires on every percussive hit, off-beat hats
    // included, so as an ACF source it locked straight 4/4 to 2/3 tempo
    // and broke DnB (#155: corpus tempo 0.726 -> 0.621). The NN still drives
    // onset detection (pickOnset); tempo tracking stays on the
    // signals it was tuned on.
    // The level of THIS frame's own samples, through the mic's peak/valley
    // window. Until 2026-12-07 it was mic_.getLevel(): one value per update(),
    // from the samples the mic consumed then, so every frame of a multi-frame
    // update carried the same level (a step at the loop/frame beat, inside the
    // ACF's lag range), and the level of newer audio than the frame's (plan 11).
    nnOnsetBuffer_[nnWriteIdx_] = mic_.normalizeLevel(spectral_.getFrameMeanAbs());
#ifdef BLINKY_HOST_HARNESS
    if (rhythmOverrideHook_) nnOnsetBuffer_[nnWriteIdx_] = rhythmOverrideHook_(rhythmOverrideCtx_, 2, nnOnsetBuffer_[nnWriteIdx_]);
#endif
    pushRhythmSample(2, nnOnsetBuffer_[nnWriteIdx_]);
    nnWriteIdx_ = (nnWriteIdx_ + 1) % NN_BUFFER_SIZE;
    if (nnCount_ < NN_BUFFER_SIZE) nnCount_++;

    // --- Phase step for THIS frame (before analysis, so a correction made
    // below refers to the frame just added — the newest bin of the fold) ---
    advancePlpPhase(elapsedFrames);
    // 4f (PhaseS5.h): the kick event this frame, if any, against the predictions placed by the phase just advanced
    // (its frame's end, where S5 places it too).
    if (rhythmSignals_.kickEvents() != kicksBefore) phaseS5Event();

    // --- ACF period detection + PLP pattern analysis, cadence in frames ---
    // Warmup: 100 frames (1.6 s); ACF_MAX_LAG (80) is the hard minimum.
    // A decision starts every acfPeriodFrames and is spread over that cycle
    // (runAcfJob), so no single frame carries the whole analysis.
    const uint32_t tSlice = costNow();
    if (acfJobActive_) acfJobPhaseFrames_ += elapsedFrames;
    framesSinceAcf_++;
    int acfPeriodFrames = static_cast<int>(acfPeriodMs * OSS_FRAME_RATE / 1000.0f + 0.5f);
    if (acfPeriodFrames < 1) acfPeriodFrames = 1;
    // Load shedding (setLoadShed): a decision every other cycle. The job itself keeps its
    // own schedule (acfJobPeriodFrames_ is set at the snapshot), so nothing runs late.
    const int startAfter = shedDeferTempo_ ? acfPeriodFrames * 2 : acfPeriodFrames;
    const bool startDecision = framesSinceAcf_ >= startAfter && ossCount_ >= 100;
    if (startDecision) {
        framesSinceAcf_ = 0;
        // A cycle shortened at runtime (acfPeriodMs) can start before the last
        // decision finished: finish it first, on its own snapshot.
        if (acfJobActive_) runAcfJob(true);
    }
    // Incremental ACF: the tables take this frame's samples, except while a
    // decision still has to read them at its snapshot (until acfDecide). Then
    // they catch up.
    if (!acfJobActive_ || acfJobDecided_) {
        const int pending = acfTable_[0].pending();
        if (pending > 0) {
            const uint32_t tu = costNow();
            // Up to 3 per frame, 1 in the frame that runs PLP (the heaviest
            // step), all before a snapshot.
            const int n = startDecision ? -1 : (acfPlpDue() ? 1 : 3);
            for (int src = 0; src < 3; src++) acfTable_[src].applyPending(n);
            acfTablesChanged();
            acfStageCost_[ACF_STAGE_UPDATE].add(costUs(costNow() - tu), time_.millis());
        }
    }
    if (startDecision) acfSnapshot(acfPeriodFrames);
    if (acfJobActive_) runAcfJob(false);
    acfSliceCost_.add(costUs(costNow() - tSlice), time_.millis());

    if (frameHook_) frameHook_(frameHookCtx_);
}

// ============================================================================
// OSS Buffer
// ============================================================================

void AudioTracker::addOssSample(float ungatedFlux) {
    ossBuffer_[ossWriteIdx_] = ungatedFlux;
    ossWriteIdx_ = (ossWriteIdx_ + 1) % OSS_BUFFER_SIZE;
    if (ossCount_ < OSS_BUFFER_SIZE) ossCount_++;
}

// Pass 1 scans beat lags ACF_MIN_LAG..ACF_MAX_LAG in steps of ACF_STEP.
static constexpr int ACF_MIN_LAG = 20;    // ~200 BPM beat rate
static constexpr int ACF_MAX_LAG = 80;    // ~49 BPM beat rate
static_assert(Tatum::VOTE_MIN == ACF_MIN_LAG && Tatum::REDUCE_MAX == ACF_MAX_LAG, "the hi-hat grid's beat range is the ACF's");
static constexpr int ACF_STEP = 2;
static constexpr int BAR_PEAK_RADIUS = 2;  // frames: a bar-level candidate's own ACF peak around its nominal lag

void AudioTracker::pushRhythmSample(int src, float x) {
    // The rhythm sources are in [0, 1]: bass flux contrast and mic level are
    // clamped there, whitened mel energy is a ratio to its running max. The
    // table's int64 bound relies on it (SlidingAcf.h).
    BLINKY_ASSERT_ONCE(finiteBits(x) && x >= 0.0f && x <= 1.0f, "AudioTracker: rhythm source outside [0, 1]");
    // Refused once held past ACF_TABLE_SLACK frames: a scheduling bug (runAcfJob reads the table at most 4 frames
    // after a snapshot).
    const bool pushed = acfTable_[src].push(RhythmAcf::quantize(x));
    BLINKY_ASSERT_ONCE(pushed, "AudioTracker: ACF table held past its slack (sample lost)");
}

const float* AudioTracker::acfSource(int src) const {
    switch (src) {
        case 0: return ossLinear_;
        case 1: return bassLinear_;
        case 2: return nnLinear_;
    }
    BLINKY_ASSERT(false, "AudioTracker: unknown rhythm source");
    return nullptr;  // never another source in its place
}

float AudioTracker::acfCentered(int src, int lag) {
    // sum_{i < count-lag} (x_i - mean)(x_{i+lag} - mean) over the snapshot
    // window: what the per-decision loops over the mean-subtracted buffers
    // computed before the incremental tables.
    const RhythmAcf& t = acfTable_[src];
    if (!(lag >= 0 && lag <= ACF_TABLE_MAX_LAG && lag < t.count())) {
        BLINKY_ASSERT_ONCE(false, "AudioTracker: ACF lag outside the table");
        return 0.0f;
    }
    // A value read before from this window: the same function of the same frozen table (acfTablesChanged).
    const int key = src * (ACF_TABLE_MAX_LAG + 1) + lag;
    const int slot = (lag * 3 + src) & (ACF_MEMO - 1);
    if (acfMemoKey_[slot] == key) return acfMemoVal_[slot];
    if (lag > acfPrefixMaxLag_[src]) {
        // End sums (O(maxLag)) up to the end of the lag range this read
        // belongs to: pass 1 (beat lags), syncopation / bar refinement (up to a
        // bar), or long-lag refinement (the whole table).
        int maxLag = ACF_TABLE_MAX_LAG;
        if (lag <= ACF_MAX_LAG + ACF_STEP + 3) maxLag = ACF_MAX_LAG + ACF_STEP + 3;
        else if (lag <= MAX_PATTERN_LEN + 3) maxLag = MAX_PATTERN_LEN + 3;
        if (maxLag > t.count() - 1) maxLag = t.count() - 1;
        // The source's region; the whole table doesn't fit one, so it runs into the next (source 2's ends the pool).
        const int start = maxLag < ACF_PREFIX_REGION ? ACF_PREFIX_REGION * src
                        : (src == 2 ? ACF_PREFIX_POOL - (ACF_TABLE_MAX_LAG + 1) : ACF_PREFIX_REGION * src);
        const int from = (acfPrefixMaxLag_[src] >= 0 && acfPrefixStart_[src] == start) ? acfPrefixMaxLag_[src] : 0;
        acfSumOverN2_[src] = t.prefixSums(acfPrefix_ + start, from, maxLag);
        acfPrefixStart_[src] = start;
        acfPrefixMaxLag_[src] = maxLag;
        for (int other = 0; other < 3; other++) {
            if (other == src || acfPrefixMaxLag_[other] < 0) continue;
            const int oStart = acfPrefixStart_[other];
            if (oStart < start + maxLag + 1 && start < oStart + acfPrefixMaxLag_[other] + 1)
                acfPrefixMaxLag_[other] = -1;   // overwritten: rebuilt when read again
        }
    }
    const float v = t.centered(lag, acfPrefix_ + acfPrefixStart_[src], acfSumOverN2_[src]);
    acfMemoKey_[slot] = static_cast<int16_t>(key);
    acfMemoVal_[slot] = v;
    return v;
}

void AudioTracker::acfTablesChanged() {
    for (int src = 0; src < 3; src++) acfPrefixMaxLag_[src] = -1;
    for (int i = 0; i < ACF_MEMO; i++) acfMemoKey_[i] = -1;
}

// Copy a circular buffer's last `count` samples, oldest first (two runs, no
// modulo per element; also into out2 if given), and return their float sum
// in that order: the same sum the mean-subtraction loop used to take. One
// pass, and not a plain copy, so it is not turned into a memcpy call
// (newlib-nano's is the size-optimized byte loop).
static float linearizeRing(const float* ring, int size, int writeIdx, int count, float* out, float* out2) {
    const int start = (writeIdx - count + size) % size;
    const int first = (size - start < count) ? size - start : count;
    float sum = 0.0f;
    const float* src = ring + start;
    for (int i = 0; i < first; i++) {
        const float v = src[i];
        out[i] = v;
        if (out2) out2[i] = v;
        sum += v;
    }
    for (int i = first; i < count; i++) {
        const float v = ring[i - first];
        out[i] = v;
        if (out2) out2[i] = v;
        sum += v;
    }
    return sum;
}

bool AudioTracker::acfPlpDue() const {
    if (!acfJobActive_ || !acfJobDecided_) return false;
    const int plpSlot = acfJobGroups_ + 2;
    const int last = acfJobPeriodFrames_ - 1;
    return (plpSlot < last ? plpSlot : last) <= acfJobOffset_;
}

void AudioTracker::runAcfJob(bool finishAll) {
    // Steps by frame offset k from the snapshot frame (P = acfPeriodFrames at
    // the snapshot, G = pass-2 groups = clamp(P - 3, 1, 3)):
    //   k = 0        snapshot + pass 1 + candidates (acfSnapshot, already run)
    //   k = 1..G     pass 2, a third of the candidates each (at P >= 6)
    //   k = G + 1    refinement + accent fold: the decision is applied
    //   k = G + 2    PLP
    // Each slot is clamped to P - 1, so a decision always finishes inside its
    // own cycle (P = 1 runs everything in the snapshot frame, as before).
    // The table is held at the snapshot until the decision is applied, then
    // catches up (processFrame). Typical device cost per frame at P = 6
    // (14 candidates): ~1.6 ms at k = 0 (catch-up, linearize, pass 1,
    // syncopation), ~0.8 ms at k = 1..3, ~1.1 ms at k = 4, PLP (1-2 ms) at
    // k = 5; the whole decision was 17-19.5 ms in one frame before.
    const int k = finishAll ? 1 << 20 : acfJobOffset_;
    const int last = acfJobPeriodFrames_ - 1;
    auto slot = [last](int s) { return s < last ? s : last; };
    if (!acfJobDecided_) {
        for (int g = 0; g < acfJobGroups_; g++) {
            if (slot(1 + g) > k) break;
            const int groupEnd = (acfNumCands_ * (g + 1)) / acfJobGroups_;
            if (groupEnd > acfNextCand_) {
                const uint32_t t0 = costNow();
                acfScoreCandidates(groupEnd);
                const uint32_t dt = costNow() - t0;
                acfJobPass2Ticks_ += dt;
                acfJobTicks_ += dt;
            }
        }
        if (slot(acfJobGroups_ + 1) <= k) {
            const uint32_t nowMs = time_.millis();
            acfStageCost_[ACF_STAGE_PASS2].add(costUs(acfJobPass2Ticks_), nowMs);
            acfDecide();
            acfJobDecided_ = true;
            const uint32_t acfUs = costUs(acfJobTicks_);
            acfCost_.add(acfUs, time_.millis());
            lastAcfDurationMs_ = acfUs / 1000;  // Profile: ACF only ([FPS] log)
        }
    }
    if (acfJobDecided_ && slot(acfJobGroups_ + 2) <= k) {
        const uint32_t t0 = costNow();
        updatePlpAnalysis();
        const uint32_t dt = costUs(costNow() - t0);
        lastPlpMs_ = dt / 1000;                 // Profile: PLP analysis only
        plpCost_.add(dt, time_.millis());
        acfJobActive_ = false;
    }
    acfJobOffset_++;
}

// ============================================================================
// Multi-Source ACF — Period Detection + Epoch-Fold Pattern Scoring
// ============================================================================
// Replaces the Fourier Tempogram (Goertzel DFT, 75ms) with autocorrelation.
// ACF scans beat-level lags (20-80) on 3 sources, then generates bar-level
// candidates via integer multiples (2×/3×/4×). Epoch-fold variance scoring
// selects the period with the best pattern contrast, biasing toward full-bar
// patterns over single-beat periods. The ACF values come from the exact
// incremental tables (SlidingAcf.h) instead of per-decision loops.

// S2's per-source vote (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.6): each ACF source's best beat lag is the lag in
// ACF_MIN_LAG..ACF_MAX_LAG (every lag, below count) where its mean-subtracted autocorrelation over its zero-lag value
// is largest, the definition phase 2 measured S2 with (the harness's --acf-trace src*_lag). Until 2026-12-04 the vote
// was pass 1's strongest local maximum on its 2-lag grid, parabolically refined, which is not that lag (on
// techno-minimal-01 source 0 voted outside the study's family on every decision; plan 4.6). The largest value wins;
// equal values go to the shorter lag, whatever order the lags are read in. srcBestStr_ stays 0 (no vote) when no lag
// is above 0, or the source is silent or constant (zero-lag energy below 1e-10, as pass 1).
void AudioTracker::sourceVoteAt(int src, int lag, float r) {
    if (r > srcBestStr_[src] || (r == srcBestStr_[src] && r > 0.0f && lag < srcBestLag_[src])) {
        srcBestStr_[src] = r;
        srcBestLag_[src] = lag;
    }
}

// step 1: reads every lag (pass 1 skipped the source; zeroLag is read here). step 2: the lags pass 1 doesn't read,
// the odd ones and ACF_MAX_LAG (pass 1 stops at count / 2 - 1, below 80 for a count of 160 or 161; reading a lag
// twice gives the same value, so it changes nothing).
void AudioTracker::sourceVote(int src, int count, int step, float zeroLag) {
    if (count <= ACF_MIN_LAG) return;
    if (step == 1) zeroLag = acfCentered(src, 0);
    if (zeroLag < 1e-10f) return;
    const int first = step == 1 ? ACF_MIN_LAG : ACF_MIN_LAG + 1;
    for (int lag = first; lag <= ACF_MAX_LAG && lag < count; lag += step)
        sourceVoteAt(src, lag, acfCentered(src, lag) / zeroLag);
    if (step == 2 && ACF_MAX_LAG < count) sourceVoteAt(src, ACF_MAX_LAG, acfCentered(src, ACF_MAX_LAG) / zeroLag);
}

void AudioTracker::acfSnapshot(int periodFrames) {
    const uint32_t tLin = costNow();
    acfSnapFrame_ = frameClock_;
    acfSnapCount_[0] = ossCount_;
    acfSnapCount_[1] = bassCount_;
    acfSnapCount_[2] = nnCount_;
    acfSnapLevelEnv_ = levelEnv_;  // PLP's confidence gate reads the level at the snapshot

    // Linearize all source circular buffers into class members. The raw
    // OSS copy (epochFoldLinear_) is the PLP epoch-fold source.
    float sums[3];
    sums[0] = linearizeRing(ossBuffer_, OSS_BUFFER_SIZE, ossWriteIdx_, ossCount_, ossLinear_, epochFoldLinear_);
    sums[1] = linearizeRing(bassBuffer_, BASS_BUFFER_SIZE, bassWriteIdx_, bassCount_, bassLinear_, nullptr);
    sums[2] = linearizeRing(nnOnsetBuffer_, NN_BUFFER_SIZE, nnWriteIdx_, nnCount_, nnLinear_, nullptr);

    // Mean-subtract each source IN-PLACE (removes DC for clean epoch folds).
    // NOTE: pass 2, the accent fold and updatePlpAnalysis() read these.
    float* sources[3] = { ossLinear_, bassLinear_, nnLinear_ };
    const int* sourceCounts = acfSnapCount_;
    for (int src = 0; src < 3; src++) {
        int count = sourceCounts[src];
        if (count < 20) continue;
        float mean = sums[src];
        mean /= count;
        for (int i = 0; i < count; i++) sources[src][i] -= mean;
    }
    // The tables hold the same window (all pending samples applied by the caller).
    acfTablesChanged();
    for (int src = 0; src < 3; src++) {
        BLINKY_ASSERT_ONCE(acfTable_[src].pending() == 0 && acfTable_[src].count() == sourceCounts[src],
                           "AudioTracker: ACF table out of step with its source buffer");
    }
    const uint32_t tP1 = costNow();

    // --- Pass 1: Multi-source ACF at beat-level lags ---
    // Scan lags 20-80 (200-49 BPM beat rate) with step=2.
    // Bar-level candidates are generated from multiples, not scanned directly.
    // Parabolic interpolation on peaks recovers sub-step resolution (odd lags).
    struct AcfPeak {
        float strength;   // Normalized ACF value at peak (0-1)
        int period;
        int source;
    };
    AcfPeak beatPeaks[ACF_TOP_N] = {};
    float zeroLags[3] = {0.0f, 0.0f, 0.0f};  // zero-lag energy, once per source (pass 1 and syncopation)

    for (int src = 0; src < 3; src++) { srcBestLag_[src] = 0; srcBestStr_[src] = 0.0f; }
    for (int src = 0; src < 3; src++) {
        int count = sourceCounts[src];
        if (count < ACF_MAX_LAG * 2) {
            if (rhythmSignalsEnabled) sourceVote(src, count, 1, 0.0f);   // pass 1 skips it: every lag here
            continue;
        }

        // Zero-lag energy for normalization (unbiased ACF)
        float zeroLag = acfCentered(src, 0);
        zeroLags[src] = zeroLag;
        if (zeroLag < 1e-10f) continue;
        // S2's vote from this source (plan 4.6): pass 1 reads the even lags below; the odd ones are read here. Same
        // source and lag tier as pass 1, so its cached head/tail sums (and so its values) are unchanged.
        if (rhythmSignalsEnabled) sourceVote(src, count, 2, zeroLag);

        // Scan ACF with local-maximum peak detection.
        // Extend one step past ACF_MAX_LAG so a peak AT the boundary is detected
        // (the 3-point detector looks one step back).
        int scanEnd = min(ACF_MAX_LAG + ACF_STEP, count / 2 - 1);
        // The detector starts from the two grid lags below the scan (16 and 18), not from zeros. From zeros, lag 20
        // passed the "rose from the lag before" test whatever r(18) was, so the falling flank of a peak below 20
        // (a fast hat or 16th pulse) entered the top 5 as a beat peak at 20 (2026-12-21: about 3,000 such flank
        // peaks on techno-machine-drum's decisions, 834 on afrobeat, 1,119 on amapiano). Lags 16 and 18 can't be
        // peaks themselves (the range check below), and S2's vote doesn't read them.
        float prevPrevAcf = acfCentered(src, ACF_MIN_LAG - 2 * ACF_STEP) / zeroLag;
        float prevAcf = acfCentered(src, ACF_MIN_LAG - ACF_STEP) / zeroLag;
        for (int lag = ACF_MIN_LAG; lag <= scanEnd; lag += ACF_STEP) {
            float acfVal = acfCentered(src, lag) / zeroLag;
            if (rhythmSignalsEnabled && lag <= ACF_MAX_LAG) sourceVoteAt(src, lag, acfVal);

            // Peak: previous sample was a local maximum above threshold
            // Only record if the peak lag is within the valid scan range
            if (prevAcf > prevPrevAcf && prevAcf > acfVal && prevAcf > 0.05f
                && (lag - ACF_STEP) >= ACF_MIN_LAG && (lag - ACF_STEP) <= ACF_MAX_LAG) {
                int peakLag = lag - ACF_STEP;
                float peakStrength = prevAcf;

                // Parabolic interpolation on the 3 step-2 samples: the peak's strength.
                float denom = prevPrevAcf - 2.0f * prevAcf + acfVal;
                if (fabsf(denom) > 1e-10f) {
                    float delta = 0.5f * (prevPrevAcf - acfVal) / denom;
                    if (delta > -1.0f && delta < 1.0f) {
                        peakStrength = prevAcf - 0.25f * (prevPrevAcf - acfVal) * delta;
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
                    const float v = acfCentered(src, L) / zeroLag;
                    if (v > bestAt) { bestAt = v; bestLag = L; }
                }
                peakLag = bestLag;

                // Insert into top-N with 10% minimum period separation
                bool tooClose = false;
                for (int k = 0; k < ACF_TOP_N; k++) {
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
                    for (int k = 1; k < ACF_TOP_N; k++) {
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
    for (int i = 1; i < ACF_TOP_N; i++) {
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

    // --- Generate bar-level candidates from beat-peak multiples ---
    // Bar patterns are 2×/3×/4× the beat period. Epoch-fold variance scoring
    // selects bar-length periods over beat-length when the pattern is structured
    // (e.g., kick-snare-kick-snare has higher variance at 4× than at 1×).
    static constexpr int MULTIPLIERS[ACF_NUM_MULTIPLIERS] = { 1, 2, 3, 4 };
    AcfCandidate* candidates = acfCands_;
    int numCandidates = 0;

    // A bar-level candidate's own evidence (2026-12-22, plan section 9 "The bar candidates' own evidence"). Each metrical
    // level's period comes from its own periodicity (Klapuri, Eronen & Astola 2006):
    //   - every multiplied or syncopation-derived candidate sits at the largest unbiased ACF of its source within
    //     BAR_PEAK_RADIUS frames of its nominal lag. The nominal lag is quantized (an integer beat lag times m, or a
    //     derived beat rounded before the bar multiplier) and misses a fractional bar by up to 2 frames, so the radius
    //     is that bound, not a fitted constant;
    //   - the levels of one beat peak (x1..x4) describe one periodicity, so they share one strength: the family's best
    //     evidence, the max of the beat's pass-1 peak and its members' own-peak ACFs. Per-member strengths ranked a
    //     family's levels by how near each lands to an integer lag (a 29.3-frame beat: r(29) split, r(88) whole), so a
    //     sharp four-on-the-floor took x3. Until 2026-12-22 every member carried the beat's own strength, so a
    //     breakbeat's true bar (its beat's x4, ACF 0.90) lost to the 1.5-beat peak (0.67) on the beat's 0.45.
    // Two estimators, each for its job (2026-12-23, plan section 9 "The candidates' strength: one estimator"):
    //   - rAt, the unbiased normalized ACF (divided by the overlap), LOCATES a peak: the plain sum shrinks with lag
    //     and tilts a peak short (acfRefinePeriod);
    //   - rB, the biased one (the plain sum over the zero lag), is every candidate's STRENGTH, as pass 1's beat peaks
    //     are, so strengths at different lags compare (Ellis 2007, librosa and madmom use it throughout). Until
    //     2026-12-23 a bar's strength was its unbiased value: 1/(1 - L/N) above a beat's at the same periodicity
    //     (1.18 at a 120-frame bar, 1.43 at 240), with twice the noise at N/2 (Bartlett 1946).
    auto rAt = [&](int src, int L) -> float {
        const int count = sourceCounts[src];
        return acfCentered(src, L) / static_cast<float>(count - L) / (zeroLags[src] / static_cast<float>(count));
    };
    auto rB = [&](int src, int L) -> float { return acfCentered(src, L) / zeroLags[src]; };
    auto ownPeak = [&](int src, int nominal, int* lagOut) -> float {
        // The candidate's own ACF peak (its strength rB at that lag): the largest rAt within BAR_PEAK_RADIUS of its nominal lag (the nominal's
        // own precision: m times an integer beat peak, +-m/2; a derived bar from a rounded beat, +-2), if it is a
        // peak. A largest value on the window's edge with a higher one just beyond is the flank of a peak outside
        // the hypothesis' precision: the ACF doesn't support it, so no candidate (-1). Until 2026-12-23 the largest
        // value was taken whatever it was: on dubstep 40% of these searches ended on a rising edge, and the winners
        // among them fell back to the integer period (plan section 9, "The fractional-period fallback"). A wider
        // window is wrong too: a derived bar's window then reaches another multiple's strong peak (a 21.4-frame
        // train's 5 beats, 107, from a 104 nominal) and wins with it.
        const int count = sourceCounts[src];
        const int radius = BAR_PEAK_RADIUS;
        float best = -1.0f;
        int bestLag = nominal;
        for (int L = nominal - radius; L <= nominal + radius; L++) {
            if (L <= 0 || L > MAX_PATTERN_LEN || L >= count / 2) continue;
            const float r = rAt(src, L);
            if (r > best) { best = r; bestLag = L; }
        }
        if (best < 0.0f) return -1.0f;   // no lag in range
        // the window's edges as searched (cut at MAX_PATTERN_LEN and count / 2): a largest value there is checked
        // against the lag just beyond
        int lo = nominal - radius, hi = nominal + radius;
        if (lo < 1) lo = 1;
        if (hi > MAX_PATTERN_LEN) hi = MAX_PATTERN_LEN;
        if (hi > count / 2 - 1) hi = count / 2 - 1;
        const int out = bestLag == lo ? bestLag - 1 : (bestLag == hi ? bestLag + 1 : 0);
        if (out > 0 && out < count / 2 && rAt(src, out) > best) return -1.0f;   // beyond MAX_PATTERN_LEN too
        *lagOut = bestLag;
        return clampf(rB(src, bestLag), 0.0f, 1.0f);   // located on rAt, its strength on pass 1's estimator
    };

    for (int k = 0; k < ACF_TOP_N; k++) {
        if (beatPeaks[k].strength < 0.01f) continue;
        const int first = numCandidates;
        float family = beatPeaks[k].strength;   // the beat itself: its own pass-1 peak
        for (int m = 0; m < ACF_NUM_MULTIPLIERS; m++) {
            int cPeriod = beatPeaks[k].period * MULTIPLIERS[m];
            if (cPeriod > MAX_PATTERN_LEN) continue;
            if (cPeriod >= sourceCounts[0] / 2) continue;  // Need 2+ epochs (OSS window)

            // Skip near-duplicates
            bool dup = false;
            for (int c = 0; c < numCandidates; c++) {
                if (abs(cPeriod - candidates[c].period) <= cPeriod / 10) { dup = true; break; }
            }
            if (dup) continue;

            if (MULTIPLIERS[m] > 1) {
                const float own = ownPeak(beatPeaks[k].source, cPeriod, &cPeriod);
                if (own < 0.05f) continue;   // no peak of its own (-1), or too weak
                if (own > family) family = own;
            }
            if (numCandidates < ACF_MAX_CANDIDATES) {
                candidates[numCandidates++] = { 0.0f, cPeriod, beatPeaks[k].source, MULTIPLIERS[m], false };
            }
        }
        for (int c = first; c < numCandidates; c++) candidates[c].acfStrength = family;
    }
    const uint32_t tSync = costNow();

    // --- Syncopation-derived bar candidates (#166) ---
    // Breakbeat / DnB / 2-step accent patterns (kick on 1 and the "and" of 3,
    // snare on 2 and 4) put the strongest beat-range ACF peaks at 1.5 and 2.5
    // beats, while the true beat lag barely shows up in any source. The bar
    // (4 beats) still correlates strongly. So from each beat peak L derive the
    // beat hypotheses b = 2L/3 (L was 1.5 beats) and 2L/5 (L was 2.5 beats), and
    // add bar-level candidates at 2b and 4b, each at its own ACF peak (ownPeak
    // above). Wrong hypotheses get a weak ACF and lose in Pass 2 on their own;
    // nothing is forced. Cost: <= TOP_N*4*5 table reads.
    if (syncopatedCandidateScale > 0.0f) {
        static constexpr int FRAC_NUM[ACF_SYNC_FRACS] = { 2, 2 };
        static constexpr int FRAC_DEN[ACF_SYNC_FRACS] = { 3, 5 };
        static constexpr int SYNC_MULT[ACF_SYNC_MULTS] = { 2, 4 };
        for (int k = 0; k < ACF_TOP_N; k++) {
            if (beatPeaks[k].strength < 0.01f) continue;
            const int src = beatPeaks[k].source;
            const int count = sourceCounts[src];
            if (zeroLags[src] < 1e-10f) continue;  // a beat peak's source passed pass 1's zero-lag check
            for (int f = 0; f < ACF_SYNC_FRACS; f++) {
                // b is rounded before the bar multiplier, so a nominal bar sits
                // on a multiple of 4 frames and can miss the true bar by up to 2
                // (L=56, 2/5 -> 88, true 90); ownPeak finds the bar's own peak.
                const int b = (beatPeaks[k].period * FRAC_NUM[f] + FRAC_DEN[f] / 2) / FRAC_DEN[f];
                if (b < ACF_MIN_LAG) continue;
                for (int m = 0; m < ACF_SYNC_MULTS; m++) {
                    const int cPeriod = b * SYNC_MULT[m];
                    if (cPeriod > MAX_PATTERN_LEN || cPeriod >= count / 2) continue;
                    // Dedupe within this source only: the same period from a
                    // weak source (e.g. a flat bass ACF) must not hide the
                    // strong-source version, which is the whole point here.
                    // One rule for every same-source candidate within 10%,
                    // ordinary or derived: the one with the higher own-lag ACF
                    // stays (2026-12-22; an ordinary one's own-lag ACF, not its
                    // family's strength). Until then an ordinary candidate always
                    // suppressed a derived one, a choice #166 made for phase lock,
                    // the visual target before the pattern lock; and of two derived
                    // bars the higher ACF stayed (plan 11: dnb-liquid-jungle's 92
                    // had hidden its true 88).
                    int dup = -1;
                    for (int c = 0; c < numCandidates; c++) {
                        if (candidates[c].source == src && abs(cPeriod - candidates[c].period) <= cPeriod / 10) { dup = c; break; }
                    }
                    int cP = cPeriod;
                    const float acf = ownPeak(src, cPeriod, &cP);
                    if (acf < 0.05f) continue;
                    if (dup >= 0) {
                        // At the same lag it is the same candidate (the same ACF, up to rounding): the first stays.
                        if (cP != candidates[dup].period && acf > rB(src, candidates[dup].period))
                            candidates[dup] = { acf, cP, src, SYNC_MULT[m], true };
                    } else if (numCandidates < ACF_MAX_CANDIDATES) {
                        candidates[numCandidates++] = { acf, cP, src, SYNC_MULT[m], true };
                    }
                }
            }
        }
    }
    if (longCycle) numCandidates = acfLongCandidates(numCandidates, zeroLags);
    const uint32_t tEnd = costNow();

    acfNumCands_ = numCandidates;
    acfNextCand_ = 0;
    for (int c = 0; c < numCandidates; c++) acfCandScore_[c] = -1.0f;   // Design 1: none scored yet
#ifdef BLINKY_HOST_HARNESS
    for (int c = 0; c < numCandidates; c++) acfCandKeep_[c] = true;
    if (candFilterHook_ && numCandidates > 0) {
        int per[ACF_MAX_CANDIDATES], mult[ACF_MAX_CANDIDATES];
        bool der[ACF_MAX_CANDIDATES];
        for (int c = 0; c < numCandidates; c++) {
            per[c] = candidates[c].period;
            mult[c] = candidates[c].multiplier;
            der[c] = candidates[c].derived;
        }
        candFilterHook_(candFilterCtx_, signalFrame_, per, mult, der, numCandidates, acfCandKeep_);
    }
#endif
    acfBestScore_ = -1.0f;
    acfBestStrength_ = 0.0f;
    acfBestPeriod_ = static_cast<int>(OSS_FRAMES_PER_MIN / 120.0f);
    acfBestPeriodF_ = static_cast<float>(acfBestPeriod_);
    acfBestAccentBin_ = 0.0f;
    acfBestSource_ = 0;
    acfBestMultiplier_ = 1;
    acfBestDerived_ = false;
    // 4c (plan 5.3c): S1's lock as at this snapshot, for the whole decision (OFF on the chips: nothing kept)
    s1c_.begin(S1Cycle::mode(), rhythmSignalsEnabled ? S1Cycle::lockOf(rhythmSignals_) : 0.0f);
    // H2 (plan 5.3h; TatumPeriod.h): the tatum on the high band's window at this snapshot, for the whole decision.
    // Off (the default) measures nothing here; on, RhythmSignals' report at the decision reuses this measurement
    // (signalsDecision), so a decision still measures tau once.
    {
        // tatumperiod is registered 0..MODES-1, so an out-of-range value is a bug
        BLINKY_ASSERT_ONCE(tatumPeriod < TatumPeriod::MODES, "AudioTracker: tatumperiod out of range");
        const TatumPeriod::Mode tm = static_cast<TatumPeriod::Mode>(tatumPeriod);
        float tau = 0.0f;
        bool have = false;
        // Design 1 reads the same tatum for H2's soft factor (barCycleDecision), so it measures it here too when on
        if ((tm != TatumPeriod::OFF || barCycle) && rhythmSignalsEnabled) {
            const uint32_t xTa = time_.costExceptions();
            const uint32_t tTa = time_.costTicks();
            have = rhythmSignals_.tatumWindow().compute(tau);
            // cppcheck-suppress duplicateExpression ; a hardware counter read twice: it moves while compute runs
            const uint32_t dTa = time_.costTicks() - tTa;
            // cppcheck-suppress knownConditionTrueFalse ; a hardware counter: it moves when an interrupt lands
            rsSpan(RS_STAGE_TATUM, dTa, time_.costExceptions() == xTa);   // the hi-hat grid's tau (plan 4.16)
            rsFrameUs_ += dTa;
        }
        tp_.begin(tm, have, tau);
        barTauMeasured_ = barCycle && rhythmSignalsEnabled;
        barTau_ = Tatum::Measured{barTauMeasured_ && have && tau > 0.0f, barTauMeasured_ && have ? tau : 0.0f};
    }
#ifdef BLINKY_HOST_HARNESS
    acfSnapSignalFrame_ = signalFrame_;
    acfScoredN_ = 0;
#endif

    acfJobActive_ = true;
    acfJobDecided_ = false;
    acfJobOffset_ = 0;
    acfJobPeriodFrames_ = periodFrames;
    int groups = periodFrames - 3;
    if (groups > ACF_MAX_PASS2_GROUPS) groups = ACF_MAX_PASS2_GROUPS;
    if (groups < 1) groups = 1;
    acfJobGroups_ = groups;
    acfJobPhaseFrames_ = 0.0f;
    acfJobDecay_ = plpDecayRate;
    acfDecayCount_ = 0;   // the weights are this decay's (acfEpochWeight)
    acfJobPriorWidth_ = tempoPriorWidth;
    acfJobSyncScale_ = syncopatedCandidateScale;
    acfJobPass2Ticks_ = 0;
    acfJobTicks_ = tEnd - tLin;

    const uint32_t nowMs = time_.millis();
    acfStageCost_[ACF_STAGE_LINEARIZE].add(costUs(tP1 - tLin), nowMs);
    acfStageCost_[ACF_STAGE_PASS1].add(costUs(tSync - tP1), nowMs);
    acfStageCost_[ACF_STAGE_SYNC].add(costUs(tEnd - tSync), nowMs);
}

int AudioTracker::acfLongCandidates(int n, const float* zeroLags) {
    // The long cycle (plan 5.3n). Every other candidate is built from a beat peak, so a phrase that repeats while its
    // beat doesn't (dubstep's and dnb-energetic's 8 beats) was never offered. Here each source offers the strongest
    // local maximum of its own ACF above the beat range: the measure's period from its own periodicity (Klapuri,
    // Eronen & Astola 2006). Located on the unbiased ACF, its strength the biased one (as ownPeak's), and scored by
    // pass 2 as the rest. Its multiplier (the prior's beat and the sqrt(m) penalty) is the one of MULTS with its beat
    // in the beat range that those two terms rate highest.
    static constexpr int MULTS[] = { 2, 3, 4, 6, 8 };
    static_assert(MAX_PATTERN_LEN <= 8 * ACF_MAX_LAG && ACF_MAX_LAG >= 2 * ACF_MIN_LAG,
                  "every long lag has a multiplier with its beat in the beat range");
    for (int src = 0; src < ACF_SOURCES; src++) {
        const int count = acfSnapCount_[src];
        if (zeroLags[src] < 1e-10f) continue;   // silent, or too short a window for pass 1
        const float perFrame = zeroLags[src] / static_cast<float>(count);
        auto rAt = [&](int L) -> float { return acfCentered(src, L) / static_cast<float>(count - L) / perFrame; };
        const int hi = min(MAX_PATTERN_LEN, count / 2 - 2);   // two epochs, and the lag after it readable
        int lag = 0;
        float best = 0.0f;
        float before = rAt(ACF_MAX_LAG), at = rAt(ACF_MAX_LAG + 1);
        for (int L = ACF_MAX_LAG + 1; L <= hi; L++) {
            const float after = rAt(L + 1);
            if (at > before && at >= after && at > best) { best = at; lag = L; }
            before = at;
            at = after;
        }
        if (lag == 0) continue;   // no peak up there
        const float strength = clampf(acfCentered(src, lag) / zeroLags[src], 0.0f, 1.0f);
        if (strength < 0.05f) continue;
        int mult = 0;
        float bestWeight = -1.0f;
        for (const int m : MULTS) {
            const float beat = static_cast<float>(lag) / static_cast<float>(m);
            if (beat < ACF_MIN_LAG || beat > ACF_MAX_LAG) continue;
            const float octaves = log2f(beat / (OSS_FRAMES_PER_MIN / 120.0f)) / tempoPriorWidth;
            const float weight = expf(-0.5f * octaves * octaves) / sqrtf(static_cast<float>(m));
            if (weight > bestWeight) { bestWeight = weight; mult = m; }
        }
        // One rule for every same-source candidate within 10%: the higher own-lag ACF stays (as the derived bars').
        int dup = -1;
        for (int c = 0; c < n; c++) {
            if (acfCands_[c].source == src && abs(lag - acfCands_[c].period) <= lag / 10) { dup = c; break; }
        }
        if (dup >= 0) {
            if (lag != acfCands_[dup].period && strength > acfCentered(src, acfCands_[dup].period) / zeroLags[src])
                acfCands_[dup] = { strength, lag, src, mult, false };
        } else {
            BLINKY_ASSERT_ONCE(n < ACF_MAX_CANDIDATES, "AudioTracker: no room for a long candidate");
            if (n < ACF_MAX_CANDIDATES) acfCands_[n++] = { strength, lag, src, mult, false };
        }
    }
    return n;
}

void AudioTracker::acfScoreCandidates(int upTo) {
    // --- Pass 2: Score candidates by epoch-fold pattern quality ---
    // Reuses tempogram Pass 2 logic: the period that produces the highest-contrast
    // pattern is the one that creates the best visual pulse. Each candidate is
    // scored using its own source buffer for fair cross-source comparison.
    // Called in slices; candidates are scored in order with a running best, so
    // the winner is the one a single pass would pick.
    for (int c = acfNextCand_; c < upTo; c++) {
        const AcfCandidate& cand = acfCands_[c];
#ifdef BLINKY_HOST_HARNESS
        if (!acfCandKeep_[c]) continue;   // the what-if's filter (plan 4.16): not scored
#endif
        int cPeriod = cand.period;
        int cSource = cand.source;
        const float* cBuf = acfSource(cSource);
        int cCount = acfSnapCount_[cSource];

        if (cCount < cPeriod * 2) continue;

        // Recency-weighted epoch fold at the candidate's fractional period: epoch k starts k periods before the
        // newest one, its frames read between samples (as 4g's accent fold).
        const float periodF = acfRefinePeriod(cSource, cPeriod);
        float* fold = scratchFold_;
        memset(fold, 0, cPeriod * sizeof(float));
        float totalWeight = 0.0f;
        int epochs = 0;
        for (float start = static_cast<float>(cCount - cPeriod); start >= 0.0f; start -= periodF) {
            float weight = acfEpochWeight(epochs);  // ~3-epoch half-life
            FoldLinear::addRuns(fold, cBuf, start, cPeriod, weight);
            totalWeight += weight;
            epochs++;
        }
        if (epochs < 2) continue;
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
        float multiplierPenalty = sqrtf(static_cast<float>(cand.multiplier));
        float score = cand.acfStrength * sqrtf(variance) / multiplierPenalty;
        if (cand.derived) score *= acfJobSyncScale_;

        // Tempo prior on the BEAT lag (Ellis 2007-style log-Gaussian around
        // 120 BPM). ACF peaks at 1.5x / 2x the true beat lag are often as
        // strong as the beat itself on syncopated material; multiplied up to
        // bar length they produced 6-8-beat "cycles". The prior breaks those
        // ties toward musically common tempi without forbidding any.
        if (acfJobPriorWidth_ > 0.0f) {
            float beatLag = static_cast<float>(cPeriod) / static_cast<float>(cand.multiplier);
            float oct = log2f(beatLag / (OSS_FRAMES_PER_MIN / 120.0f)) / acfJobPriorWidth_;
            score *= expf(-0.5f * oct * oct);
        }
        acfCandScore_[c] = score;   // Design 1 (BarCycle.h): every scored candidate's score, for its families
        acfCandPeriodF_[c] = periodF;

#ifdef BLINKY_HOST_HARNESS
        acfScoredF_[acfScoredN_] = periodF;
        acfScoredP_[acfScoredN_] = static_cast<int16_t>(cPeriod);
        acfScoredM_[acfScoredN_] = static_cast<uint8_t>(cand.multiplier);
        acfScoredS_[acfScoredN_++] = score;
#endif
        // 4c (plan 5.3c): a candidate in S1's lock's family that beats the best kept there is kept too; the running
        // best below stays every candidate's. H2 (plan 5.3h): one the tatum supports that beats H2's kept best is
        // kept too; while H2 acts, 4c sees only the candidates H2 supports (H2 is evidence: S1 reads its decision).
        const bool better = score > acfBestScore_;
        const bool tKept = tp_.wants(periodF, cPeriod, cand.multiplier, score);
        const bool kept = (!tp_.acting() || tp_.passes(periodF, cPeriod, cand.multiplier)) && s1c_.wants(periodF, score);
        if (better || kept || tKept) {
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

            if (better) {
                acfBestScore_ = score;
                acfBestStrength_ = cand.acfStrength;
                acfBestPeriod_ = cPeriod;
                acfBestPeriodF_ = periodF;
                acfBestAccentBin_ = refinedBin;
                acfBestSource_ = cSource;
                acfBestMultiplier_ = cand.multiplier;
                acfBestDerived_ = cand.derived;
            }
            if (kept || tKept) {
                S1Cycle::Best b;
                b.score = score;
                b.strength = cand.acfStrength;
                b.periodF = periodF;
                b.accentBin = refinedBin;
                b.period = static_cast<int16_t>(cPeriod);
                b.source = static_cast<uint8_t>(cSource);
                b.multiplier = static_cast<uint8_t>(cand.multiplier);
                b.derived = cand.derived;
                if (kept) s1c_.offer(b);
                if (tKept) tp_.offer(b);
            }
        }
    }
    if (upTo > acfNextCand_) acfNextCand_ = upTo;
}

// A candidate's fractional period (pass 2 folds at it; the decision applies the winner's). Pass 2 used to fold every
// candidate at its integer period, and a fractional period's epochs drift by the fraction each: a 29.3-frame beat
// folded at 29 lost three quarters of its contrast while x3 at 88 (87.9) kept it, so lag quantization decided
// between candidates (2026-12-22, plan section 9 "The bar candidates' own evidence"). Folding at a trial fractional
// period is epoch folding as the period search does it (Leahy et al. 1983); 4g's accent fold already did.
float AudioTracker::acfRefinePeriod(int src, int period) {
    // --- Fractional period ---
    // Candidate periods are integer frames (the fold needs integer bins), but
    // a real tempo almost never is: 124 BPM = 30.24 frames. Advancing phase
    // by 1/30 would gain ~1% per beat and rely on corrections to claw it
    // back. Refine the lag at FULL resolution (the scan used step 2) with
    // parabolic interpolation on the candidate's source.
    //
    // Every bar-level candidate (x2-x4 and the syncopation-derived, #166) sits
    // at its own ACF peak (ownPeak) and is refined there, not rescaled from
    // period / multiplier: that lag is the beat's peak, which the bar's own
    // need not be twice or four times of. Until 2026-12-23 an ordinary xm one
    // was refined at period / m and fell back to the integer period when that
    // landed more than 1.5 frames away (dubstep: 201 of 1,210 decisions).
    float periodF = static_cast<float>(period);
    {
        const int count = acfSnapCount_[src];
        int lag = period;
        // UNBIASED estimator (divide by overlap). The plain sum shrinks
        // linearly with lag, which tilts the peak toward shorter lags —
        // measured ~0.7% short (29.07 vs 29.30 frames at 128 BPM), a steady
        // phase drift the corrections had to keep fighting.
        auto acfAt = [&](int L) -> float {
            int overlap = count - L;
            return (overlap > 0) ? acfCentered(src, L) / static_cast<float>(overlap) : 0.0f;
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
            if (K > ACF_REFINE_MAX_K) K = ACF_REFINE_MAX_K;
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
            periodF = lagF;
            // The fold's integer period must stay the nearest integer.
            if (fabsf(periodF - static_cast<float>(period)) > 1.5f) {
                periodF = static_cast<float>(period);
            }
        }
    }
    return periodF;
}

void AudioTracker::acfDecide() {
    // Any candidates a shortened schedule left unscored (runAcfJob slots).
    if (acfNextCand_ < acfNumCands_) acfScoreCandidates(acfNumCands_);

#ifdef BLINKY_HOST_HARNESS
    const float unfilteredF = acfBestScore_ < 0.0f ? 0.0f : acfBestPeriodF_;
#endif
    // H2 (plan 5.3h; TatumPeriod.h): the best the tatum supports, while it is present and one was scored; else today's
    // (absent, abstain, or the switch off: the chips' default).
    tp_.decide();
    if (const TatumPeriod::Best* in = tp_.inForce()) {
        acfBestScore_ = in->score;
        acfBestStrength_ = in->strength;
        acfBestPeriod_ = in->period;
        acfBestPeriodF_ = in->periodF;
        acfBestAccentBin_ = in->accentBin;
        acfBestSource_ = in->source;
        acfBestMultiplier_ = in->multiplier;
        acfBestDerived_ = in->derived;
    } else if (tp_.action() == TatumPeriod::A_NONE) {
        acfBestScore_ = -1.0f;   // mutant 2 (no abstain): no candidate in force, the last period kept
    }
    // 4c (plan 5.3c; S1Cycle.h): S1 reads the decision before its own filter, H2's (0: no candidate); the period in
    // force is the best kept in S1's lock's family while it has one, else that decision (abstain, no lock, or the
    // switch off: the chips).
    const float s1Unfiltered = acfBestScore_ < 0.0f ? 0.0f : acfBestPeriodF_;
    s1c_.decide();
    if (const S1Cycle::Best* in = s1c_.inForce()) {
        acfBestScore_ = in->score;
        acfBestStrength_ = in->strength;
        acfBestPeriod_ = in->period;
        acfBestPeriodF_ = in->periodF;
        acfBestAccentBin_ = in->accentBin;
        acfBestSource_ = in->source;
        acfBestMultiplier_ = in->multiplier;
        acfBestDerived_ = in->derived;
    } else if (s1c_.choice() == S1Cycle::C_NONE) {
        acfBestScore_ = -1.0f;   // mutant 2 (no abstain): no candidate in force, the last period kept
    }
#ifdef BLINKY_HOST_HARNESS
    if (tatumPeriodHook_) {
        const TatumPeriodTrace tr{acfSnapSignalFrame_, &tp_, acfScoredF_, acfScoredP_, acfScoredM_, acfScoredS_,
                                  acfScoredN_, unfilteredF, s1Unfiltered,
                                  acfBestScore_ < 0.0f ? 0.0f : acfBestPeriodF_};
        tatumPeriodHook_(tatumPeriodCtx_, tr);
    }
#endif

    const uint32_t tRefine = costNow();
    const float bestScore = acfBestScore_;
    const float bestStrength = acfBestStrength_;
    const int bestPeriod = acfBestPeriod_;
    float bestAccentBin = acfBestAccentBin_;
    const int bestSource = acfBestSource_;

    acfPeakStrength_ = bestStrength;

    // Periodicity strength from ACF peak (already normalized 0-1)
    float newStrength = clampf(bestStrength, 0.0f, 1.0f);
    periodicityStrength_ = periodicityStrength_ * 0.5f + newStrength * 0.5f;

    // No candidate (silence / flat buffers): keep the last period and phase
    // rather than steering toward the default placeholder period.
    if (bestScore < 0.0f) {
#ifdef BLINKY_HOST_HARNESS
        if (acfTraceHook_) {
            AcfTrace tr = {};
            for (int s = 0; s < 3; s++) { tr.sources[s] = acfSource(s); tr.counts[s] = acfSnapCount_[s]; }
            tr.snapFrame = acfSnapFrame_;
            tr.applyFrame = frameClock_;
            tr.valid = false;
            acfTraceHook_(acfTraceCtx_, tr);
        }
#endif
        signalsDecision(S1Cycle::s1Input(s1Unfiltered, 0.0f));
        const uint32_t t = costNow() - tRefine;
        acfStageCost_[ACF_STAGE_REFINE].add(costUs(t), time_.millis());
        acfJobTicks_ += t;
        return;
    }

    // The fractional period: the winner's, from pass 2 (acfRefinePeriod).
    const float periodF = acfBestPeriodF_;
    const uint32_t tAccent = costNow();

    // --- Accent position from the TRANSIENT source ---
    // The winning period may come from the bass-energy or NN buffer, but
    // those are smooth/level-like: with a long (bar-level) period there are
    // only ~3-4 epochs in the buffer, recency weighting favours the newest,
    // and any loudness trend puts the fold maximum at the newest frames —
    // i.e. the "accent" tracked "now" and phase hovered just below 1.0
    // (measured on techno-dub-groove: 30% of the time in 0.9-1.0). The OSS
    // buffer is half-wave-rectified bass flux (kick onsets, no trend), so
    // its fold peak is where the kick actually lands in the cycle.
    // A period jump > 10% means a different rhythm interpretation: snap phase.
    bool periodJump = !phaseLocked_ ||
                      abs(bestPeriod - plpBestPeriod_) > plpBestPeriod_ / 10;
    // The accent the running phase predicts, at the snapshot (the decision is applied acfJobPhaseFrames_ frames
    // after it): the continuity prior's centre, -1 for none (a period jump snaps the phase instead).
    float priorBin = -1.0f;
    if (plpPhasePrior && !periodJump && plpPeriodF_ > 1.0f) {
        float snapPhase = plpPhase_ - acfJobPhaseFrames_ / plpPeriodF_;
        snapPhase -= floorf(snapPhase);
        priorBin = static_cast<float>(bestPeriod - 1) - snapPhase * periodF;
        priorBin -= floorf(priorBin / static_cast<float>(bestPeriod)) * static_cast<float>(bestPeriod);
    }
    const int ossCount = acfSnapCount_[0];
    if (ossCount >= bestPeriod * 2) {
        float* fold = scratchFold_;
        memset(fold, 0, bestPeriod * sizeof(float));
        float totalWeight = 0.0f;
        int epochs = 0;
        // Epoch k starts k periods before the newest one. At the fractional period (4g) its frames are
        // read between samples; at the integer period each older epoch drifted (period - integer) frames.
        const float step = plpFoldFractional ? periodF : static_cast<float>(bestPeriod);
        for (float start = static_cast<float>(ossCount - bestPeriod); start >= 0.0f; start -= step) {
            float weight = acfEpochWeight(epochs);
            FoldLinear::addRuns(fold, ossLinear_, start, bestPeriod, weight);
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
            // The continuity prior: of the fold's peaks (local maxima, circular), the one with the largest height
            // above the mean times a Gaussian in its wrapped distance from priorBin. It picks a peak and never moves
            // one (the refinement below reads the raw fold). Where two peaks are equally strong (kicks on beats 0 and
            // 1.5 fold to phases 0 and 1/2 of the beat, one a bar each) the recency weights made the newest kick the
            // largest, so the accent flipped every beat; any real imbalance larger than the prior's ratio still wins,
            // and a moved accent wins once the old peak has decayed. No threshold, no hold.
            if (priorBin >= 0.0f) {
                const float sigma = PHASE_PRIOR_SIGMA * static_cast<float>(bestPeriod);
                float bestPeak = 0.0f;
                for (int j = 0; j < bestPeriod; j++) {
                    const float h = fold[j] - mean;
                    if (h <= 0.0f) continue;
                    const float prv = fold[(j - 1 + bestPeriod) % bestPeriod], nxt = fold[(j + 1) % bestPeriod];
                    if (!(fold[j] > prv && fold[j] >= nxt)) continue;
                    float d = fabsf(static_cast<float>(j) - priorBin);
                    if (d > 0.5f * bestPeriod) d = static_cast<float>(bestPeriod) - d;
                    const float score = h * expf(-0.5f * (d / sigma) * (d / sigma));
                    if (score > bestPeak) { bestPeak = score; peakBin = j; peakVal = fold[j]; }
                }
            }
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
    const uint32_t tApply = costNow();

    plpBestPeriod_ = bestPeriod;
    plpPeriodF_ = periodF;
    signalsDecision(S1Cycle::s1Input(s1Unfiltered, periodF));
    plpBestSource_ = static_cast<uint8_t>(bestSource);
    plpAccentBin_ = bestAccentBin;
    plpAccentPhase_ = bestAccentBin / static_cast<float>(bestPeriod);  // diagnostic

    // --- Phase from the fold ---
    // The fold is END-ALIGNED: bin P-1 holds the newest frame of the snapshot.
    // So the time since the accent is (P-1 - accentBin) frames, which gives
    // the phase at the snapshot frame. (Pre-b208 the code treated the accent
    // bin as a fixed offset from a free-running counter, but it rotates by one
    // bin per frame as the buffer advances — phase ran ~2x tempo and jumped
    // every analysis.) The decision is applied acfJobPhaseFrames_ (N) frames of
    // phase time after the snapshot (0 when it runs in the snapshot frame), so
    // the target moves on by those frames at the new period. That is the phase
    // the old inline correction would have reached by now when the period is
    // unchanged or the phase snaps (gain 1). With a partial gain and a period
    // change (under 10%: a larger one snaps) the live phase ran those N frames
    // at the old period, so the result differs from the inline correction by
    // (1 - gain) x N x (1/Pold - 1/Pnew) of a cycle: under 1.5% at the default
    // 100 ms decisions (N <= 5, gain 0.3, P ~30 frames), and the next decision
    // pulls it in like any other phase error. Accepted (2026-12-08 review).
    float framesSinceAccent = static_cast<float>(bestPeriod - 1) - bestAccentBin;
    if (framesSinceAccent < 0.0f) framesSinceAccent += static_cast<float>(bestPeriod);
    float targetPhase = (framesSinceAccent + acfJobPhaseFrames_) / periodF;
    targetPhase -= floorf(targetPhase);
    // 4f (PhaseS5.h): under ON the fold's pull is weighted down by the live synchrony; OFF and EVENTS keep today's.
    const PhaseS5::Mode ps5 = PhaseS5::mode();
    const float ps5W = PhaseS5::weight(phaseSync_);
    const float foldGain = PhaseS5::foldGain(ps5, plpPhaseGain, ps5W);
    correctPlpPhase(targetPhase, periodJump ? 1.0f : foldGain);
#ifdef BLINKY_HOST_HARNESS
    if (PhaseS5::hook()) {
        const float v[4] = {periodJump ? 1.0f : foldGain, ps5W, plpPhaseGain, periodJump ? 1.0f : 0.0f};
        PhaseS5::hook()('D', signalFrame_, v, 4);
    }
#endif
    phaseLocked_ = true;
#ifdef BLINKY_HOST_HARNESS
    if (phaseTraceHook_) {
        const double v[3] = {targetPhase, periodF, periodJump ? 1.0 : 0.0};
        phaseTraceHook_(phaseTraceCtx_, 'D', signalFrame_, v, 3, nullptr, 0);
    }
#endif

#ifdef BLINKY_HOST_HARNESS
    if (acfTraceHook_) {
        AcfTrace tr = {};
        for (int s = 0; s < 3; s++) { tr.sources[s] = acfSource(s); tr.counts[s] = acfSnapCount_[s]; }
        tr.snapFrame = acfSnapFrame_;
        tr.applyFrame = frameClock_;
        tr.valid = true;
        tr.period = bestPeriod;
        tr.periodF = periodF;
        tr.accentBin = bestAccentBin;
        float snapTarget = framesSinceAccent / periodF;
        tr.snapTargetPhase = snapTarget - floorf(snapTarget);
        tr.priorBin = priorBin;
        tr.source = bestSource;
        tr.multiplier = acfBestMultiplier_;
        tr.strength = bestStrength;
        acfTraceHook_(acfTraceCtx_, tr);
    }
#endif

    // BPM from the fractional period (informational + pulse cooldown)
    // Always smoothed toward the estimate. (Was: only updated when the
    // change exceeded 5%, so the reported BPM could sit up to 5% stale
    // indefinitely — e.g. 123 BPM displayed for a 128 BPM track.)
    float newBpm = OSS_FRAMES_PER_MIN / periodF;
    newBpm = clampf(newBpm, bpmMin, bpmMax);
    bpm_ = bpm_ * tempoSmoothing + newBpm * (1.0f - tempoSmoothing);

    // Invalidate pattern slots on a tempo jump (BpmJump.h)
    if (prevBpm_ > 0.0f && BpmJump::resetsSlots(prevBpm_, newBpm, tempoSmoothing)) {
        resetSlots();
        slotResets_++;
    }
    prevBpm_ = bpm_;

    // Part C's Design 1: this decision's families and their bars (the tables are still the snapshot's)
    // (timed as its fold's frames are, processFrame())
    if (rhythmSignalsEnabled && barCycle) {
        const uint32_t xB = time_.costExceptions();
        const uint32_t tB = time_.costTicks();
        barCycleDecision(periodF);
        const uint32_t dB = time_.costTicks() - tB;
        // cppcheck-suppress knownConditionTrueFalse ; a hardware counter: it moves when an interrupt lands
        rsSpan(RS_STAGE_PATTERN_LOCK, dB, time_.costExceptions() == xB);
        rsFrameUs_ += dB;
    }

    const uint32_t tEnd = costNow();
    const uint32_t nowMs = time_.millis();
    acfStageCost_[ACF_STAGE_REFINE].add(costUs(tAccent - tRefine), nowMs);
    acfStageCost_[ACF_STAGE_ACCENT].add(costUs(tApply - tAccent), nowMs);
    acfJobTicks_ += tEnd - tRefine;
}

// Davies & Plumbley's duple/triple sums for a beat of `beat` frames (BarCycle::triple): over the three sources, the
// normalised unbiased ACF summed over BarCycle::WIN lags around 2, 3, 4 and 6 beats, d += (W3 + W6) - (W2 + W4), var +=
// BarCycle::metreVar(N). A source with no energy (its zero lag), or a window outside its table or half its count, is
// not read.
void AudioTracker::acfMetre(float beat, float& d, float& var) {
    static const int K[4] = {2, 3, 4, 6};
    static const float SIGN[4] = {-1.0f, 1.0f, -1.0f, 1.0f};
    d = var = 0.0f;
    for (int src = 0; src < 3; src++) {
        const int count = acfSnapCount_[src];
        if (count < 2) continue;
        const float r0 = acfCentered(src, 0) / static_cast<float>(count);
        if (!(r0 > 1e-12f)) continue;   // silence: a source with no energy has no metre to read (duple is correct)
        float ds = 0.0f;
        bool ok = true;
        for (int k = 0; k < 4 && ok; k++) {
            const int l0 = static_cast<int>(floorf(static_cast<float>(K[k]) * beat)) - 1;
            float w = 0.0f;
            for (int l = l0; l < l0 + BarCycle::WIN; l++) {
                if (l < 1 || l > ACF_TABLE_MAX_LAG || l >= count / 2) {
                    ok = false;
                    break;
                }
                w += acfCentered(src, l) / static_cast<float>(count - l);
            }
            ds += SIGN[k] * w / r0;
        }
        if (!ok) continue;
        d += ds;
        var += BarCycle::metreVar(count);
    }
}

// Design 1 (BarCycle.h, "HYPOTHESES"): pass 2's scored candidates collapsed into at most BarCycle::N families, the
// one in force among them; each takes Davies & Plumbley's duple/triple test at its canonical beat (acfMetre); H2's
// factor where H2 provides one.
void AudioTracker::barCycleDecision(float cycleF) {
    BarCycle::Cand cs[ACF_MAX_CANDIDATES];
    int decided = -1;
    for (int c = 0; c < acfNumCands_; c++) {
        const AcfCandidate& k = acfCands_[c];
        cs[c] = {acfCandPeriodF_[c], acfCandScore_[c], static_cast<uint8_t>(k.multiplier)};
        if (decided < 0 && cs[c].score >= 0.0f && cs[c].periodF == acfBestPeriodF_ &&
            k.multiplier == acfBestMultiplier_ && k.derived == acfBestDerived_ && k.source == acfBestSource_)
            decided = c;
    }
    BarCycle::Family f[BarCycle::N + 1];   // and the tatum's own (BarCycle::propose)
    int trk = -1;
    int nf = BarCycle::collapse(cs, acfNumCands_, decided, f, trk);
    // H2's soft factor at the snapshot's tatum (BarCycle.h, "WEIGHTS"): (0, 1] by construction
    const auto h2 = [this](float beat) {
        const float w = TatumPeriod::factor(barTau_, beat);
        BLINKY_ASSERT_ONCE(w > 0.0f && w <= 1.0f, "AudioTracker: H2's factor outside (0, 1]");
        return w;
    };
    rhythmSignals_.refreshBarH2(h2);
    for (int i = 0; i < nf; i++) {
        float d = 0.0f, var = 0.0f;
        acfMetre(f[i].beat, d, var);
        f[i].triple = BarCycle::triple(d, var);
        f[i].mult = BarCycle::barBeats(f[i].beat, f[i].triple);
        f[i].h2 = h2(f[i].beat);
    }
    if (barTau_.have && BarCycle::propose(f, nf, Tatum::vote(barTau_.tau), f[nf])) {
        // its beat measured at bar length: a 2% error smears the fold it is scored by
        BarCycle::rebeat(f[nf], rhythmSignals_.tatumWindow().refined(f[nf].beat));
        nf++;
    }
    rhythmSignals_.onBarDecision(signalFrame_, f, nf, trk, cycleF);
}

// ============================================================================
// PLP (Predominant Local Pulse) — Dual-Source Pattern Extraction
// ============================================================================

void AudioTracker::addBassSample(float bassEnergy) {
    bassBuffer_[bassWriteIdx_] = bassEnergy;
    bassWriteIdx_ = (bassWriteIdx_ + 1) % BASS_BUFFER_SIZE;
    if (bassCount_ < BASS_BUFFER_SIZE) bassCount_++;
}

float AudioTracker::trustToGate(float q) {
    // Q onto the rhythmStrength scale the generators' thresholds use, monotone and piecewise linear through the
    // points where each threshold opens the same share of windows on the reviews (plan 4.11):
    // Water 0.3 <-> Q 0.051, Fire 0.5 <-> Q 0.462.
    static const float QX[4] = {0.0f, 0.051f, 0.462f, 1.0f};
    static const float GY[4] = {0.0f, 0.3f, 0.5f, 1.0f};
    if (!(q > 0.0f)) return 0.0f;
    if (q >= 1.0f) return 1.0f;
    int i = 0;
    while (i < 2 && q > QX[i + 1]) i++;
    return GY[i] + (q - QX[i]) * (GY[i + 1] - GY[i]) / (QX[i + 1] - QX[i]);
}

bool AudioTracker::allocPlShadow() {
    if (plShadowStore()) return true;
    PatternLockSignal::Shadow* s = new (std::nothrow) PatternLockSignal::Shadow[2]();   // value-initialised: no report yet
    if (!s) return false;
    setPlShadowStore(s);
    return true;
}

void AudioTracker::signalsCycle(float period, uint32_t laterAccents) {
    // The cycle began where the phase crossed 0: phase x period frames before this frame's end, plus a whole period
    // for each accent crossed after it in the same frame (a multi-beat overrun).
    const float back = (plpPhase_ + static_cast<float>(laterAccents)) * period;
    lastCycleFrame_ = signalFrame_;   // the last counted accent, signals or not (correctPlpPhase)
    lastCycleBack_ = back;
    haveCycle_ = true;
    if (!rhythmSignalsEnabled) return;
    const uint32_t xRs = time_.costExceptions();
    const uint32_t tRs = time_.costTicks();
    // Fold peakiness of the pattern the coming cycle is predicted with (at the cycle start: plan 4a found it a
    // better trust input there than at each analysis).
    if (plpPatternLen_ > 0) {
        rhythmSignals_.onPattern(plpPattern_, plpPatternLen_);
#ifdef BLINKY_HOST_HARNESS
        if (signalsTraceHook_) signalsTraceHook_(signalsTraceCtx_, 'P', plpPattern_, plpPatternLen_, rhythmSignals_);
#endif
    }
    // The pattern lock's fold borrows updatePlpAnalysis' buffers: never in use across calls (all on this task).
    // cppcheck-suppress knownConditionTrueFalse  // equal today; the assert guards a later change
    static_assert(PatternLockSignal::MAX_BINS <= MAX_PATTERN_LEN, "the pattern lock's fold fits the scratch buffers");
    // and the tracker's pattern fits the pattern lock's reference mask (its predicted bins at this report)
    // cppcheck-suppress knownConditionTrueFalse  // equal today; the assert guards a later change
    static_assert(MAX_PATTERN_LEN <= PatternLockSignal::MAX_BINS, "the tracker's pattern fits the pattern lock's mask");
    // Registered in range, so a value the pattern lock refuses is a bug: it says so and runs what it ran
    const bool variantOk = rhythmSignals_.setPatternLockVariant(patternLockVariant);
    BLINKY_ASSERT_ONCE(variantOk, "AudioTracker: plvariant out of range (refused)");
    const bool biasOk = rhythmSignals_.setPatternLockMemBias(patternLockMemBias);
    rhythmSignals_.setPatternLockFill(patternLockFill);
    rhythmSignals_.setPatternLockShare(patternLockShare);
    BLINKY_ASSERT_ONCE(biasOk, "AudioTracker: plmembias out of range (refused)");
    const uint32_t pl0 = RsProfile::acc()[RsProfile::PATTERN_LOCK];
    // the shadow record (plan Part C) while plshadow is on and its store exists (the loop task allocates it)
    PatternLockSignal::Shadow* const shadow = patternLockShadow ? plShadowStore() : nullptr;
    rhythmSignals_.onCycle(signalFrame_, back, period, scratchRaw_, scratchVar_,
                           plpPatternLen_ > 0 ? plpPattern_ : nullptr, plpPatternLen_, shadow);
    const uint32_t dCy = time_.costTicks() - tRs;
    const uint32_t pl = RsProfile::acc()[RsProfile::PATTERN_LOCK] - pl0;
    rsFrameUs_ += dCy;
    // cppcheck-suppress knownConditionTrueFalse ; a hardware counter: it moves when an interrupt lands
    const bool cleanC = time_.costExceptions() == xRs;
    rsSpan(RS_STAGE_S3, dCy - pl, cleanC);   // S3, peakiness, trust, S1's switch: the whole cycle less the pattern lock
    rsSpan(RS_STAGE_PATTERN_LOCK, pl, cleanC);
    // A cycle longer than S3's 88 bins (2.8 s) isn't measured: by design (slow bar-length locks, and the periods the
    // ACF decides in silence), not a fault, so not a [FALLBACK] (the hardware test fails on those). It is visible:
    // rp is null for it and the stream's "s3x" counts them.
#ifdef BLINKY_HOST_HARNESS
    if (signalsTraceHook_) {
        const float in[3] = {static_cast<float>(signalFrame_), back, period};
        signalsTraceHook_(signalsTraceCtx_, 'C', in, 3, rhythmSignals_);
    }
#endif
}

void AudioTracker::signalsDecision(float periodF) {
    if (!rhythmSignalsEnabled) return;
    const uint32_t xRs = time_.costExceptions();
    const uint32_t vo0 = RsProfile::acc()[RsProfile::VOTES];
    const uint32_t ta0 = RsProfile::acc()[RsProfile::TATUM];
    const uint32_t tRs = time_.costTicks();
    // H2 on (plan 5.3h) or Design 1 on (BarCycle.h, plan 5.3-D1): the tatum measured at this decision's snapshot,
    // reused (its cost counted there, in the same stage); both off: measured here, as before
    const bool h2On = tp_.currentMode() != TatumPeriod::OFF;
    const Tatum::Measured pre = h2On ? Tatum::Measured{tp_.hasTau(), tp_.tau()} : barTau_;
    const bool reuse = h2On || barTauMeasured_;
    rhythmSignals_.onDecision(signalFrame_, periodF, srcBestLag_, srcBestStr_, reuse ? &pre : nullptr);
    const uint32_t dDe = time_.costTicks() - tRs;
    const uint32_t vo = RsProfile::acc()[RsProfile::VOTES] - vo0;
    const uint32_t ta = RsProfile::acc()[RsProfile::TATUM] - ta0;
    // cppcheck-suppress knownConditionTrueFalse ; a hardware counter: it moves when an interrupt lands
    const bool cleanD = time_.costExceptions() == xRs;
    rsFrameUs_ += dDe;
    rsSpan(RS_STAGE_DECISION, dDe - vo - ta, cleanD);   // S1 and S2's agreement
    if (vo) rsSpan(RS_STAGE_VOTES, vo, cleanD);         // S2's event votes (the inter-event-interval modes)
    if (ta) rsSpan(RS_STAGE_TATUM, ta, cleanD);         // the hi-hat grid's tau (plan 4.16)
#ifdef BLINKY_HOST_HARNESS
    if (signalsTraceHook_) {
        const float in[8] = {static_cast<float>(signalFrame_), periodF,
                             static_cast<float>(srcBestLag_[0]), static_cast<float>(srcBestLag_[1]),
                             static_cast<float>(srcBestLag_[2]), srcBestStr_[0], srcBestStr_[1], srcBestStr_[2]};
        signalsTraceHook_(signalsTraceCtx_, 'D', in, 8, rhythmSignals_);
    }
#endif
}

void AudioTracker::rsSpan(int stage, uint32_t ticks, bool clean) {
    rsStageTicks_[stage] += ticks;
    rsOwn_.span(stage, ticks, clean);
    if (!clean) rsFrameDirty_ = true;
}

// Epoch k's weight in pass 2's and the accent fold's recency weighting: expf(-acfJobDecay_ * k), the expression both
// computed for every epoch of every candidate (~300 expf a decision), so the same float. Each k is computed once per
// decision and kept (the folds count k up from 0 one at a time); a k past the table is computed as before. One value
// per call on purpose: a fill loop could be vectorized with another expf (glibc's SIMD expf under -Ofast on the host).
float AudioTracker::acfEpochWeight(int k) {
    if (k < acfDecayCount_) return acfDecayTable_[k];
    const float w = expf(-acfJobDecay_ * k);
    if (k == acfDecayCount_ && k < ACF_DECAY_TABLE) acfDecayTable_[acfDecayCount_++] = w;
    return w;
}

void AudioTracker::updatePlpAnalysis() {
    // --- 1. Use raw period from ACF (not BPM-smoothed) ---
    int patLen = plpBestPeriod_;
    if (patLen < 2) patLen = 2;
    if (patLen > MAX_PATTERN_LEN) patLen = MAX_PATTERN_LEN;
    // plpPatternLen_ is committed only once plpPattern_ holds a pattern of
    // that length (below) — an early return here used to leave the new
    // length paired with the old pattern's contents.
    // Reads the analysis snapshot (acfSnapshot): the same window the period
    // came from, whichever frame of the cycle this runs in.
    const int ossCount = acfSnapCount_[0];
    const int nnCount = acfSnapCount_[2];
    if (ossCount < patLen * 2) return;

    // --- 2. Epoch fold for pattern extraction ---
    // Epoch-fold the bass-flux OSS (epochFoldLinear_, a copy of rhythm source 0: bass flux
    // ^ odfContrast) at the ACF period, fractional since plan 4g. (Mid/high flux bands
    // were tried as the fold source and regressed on 8-10/18 tracks.) Ungated by onsets,
    // NN-independent (Grosche 2011).
    //
    // Improvements over basic mean fold:
    //   1. NN-confidence-weighted epochs (high NN activation = more trustworthy)
    //   2. Per-bin reliability from coefficient of variation (consistent events
    //      like kick-on-1 preserved, random events smoothed toward mean)
    //   3. Winsorized mean: drop most extreme epoch per bin before averaging
    //   4. Cross-correlation with NN fold for pattern validation
    {
        int count = ossCount;  // epochFoldLinear_: raw OSS, linearized at the snapshot

        // Count epochs for Winsorized mean
        // Epoch k starts k periods before the newest one: at the fractional period (4g) when the period
        // is the decision's (patLen not clamped), else at the integer patLen.
        const float step = (plpFoldFractional && patLen == plpBestPeriod_ && plpPeriodF_ > 1.0f)
                               ? plpPeriodF_ : static_cast<float>(patLen);
        int numEpochs = 0;
        for (float start = static_cast<float>(count - patLen); start >= 0.0f; start -= step) numEpochs++;
        if (numEpochs < 2) return;

        // Epoch fold with NN-confidence weighting + collect per-epoch values for Winsorizing
        float* perBinVariance = scratchVar_;
        memset(perBinVariance, 0, patLen * sizeof(float));
        const float decayFactor = expf(-plpDecayRate);

        // Stack buffer for Winsorized mean: store per-epoch values per bin
        // Process one bin at a time to limit stack usage (6 floats + 6 floats weights)
        static constexpr int MAX_EPOCHS = 12;
        float epochVals[MAX_EPOCHS];
        float epochWeights[MAX_EPOCHS];
        int actualEpochs = (numEpochs < MAX_EPOCHS) ? numEpochs : MAX_EPOCHS;

        // First pass: compute weights (recency × level "confidence"). Source 2
        // holds mic level since #155; mean-subtracted above, so this term is
        // ~0 and the weight is ~0.5 x recency in both modes.
        {
            float w = 1.0f;
            int ep = 0;
            for (float start = static_cast<float>(count - patLen); start >= 0.0f && ep < actualEpochs; start -= step) {
                // Mean source-2 (mic level) value for this epoch
                float nnMean = 0.0f;
                if (nnCount >= count) {
                    for (int j = 0; j < patLen; j++) {
                        nnMean += FoldLinear::sample(nnLinear_, start + j);
                    }
                    nnMean /= patLen;
                }
                epochWeights[ep] = w * (0.5f + clampf(nnMean, 0.0f, 0.5f));
                w *= decayFactor;
                ep++;
            }
        }

        // Second pass: Winsorized weighted fold per bin
        float* patternRaw = scratchRaw_;  // every bin < patLen written below before read
        float foldMean = 0.0f;

        for (int j = 0; j < patLen; j++) {
            // Collect this bin's value across all epochs
            int ep = 0;
            for (float start = static_cast<float>(count - patLen); start >= 0.0f && ep < actualEpochs; start -= step) {
                epochVals[ep] = FoldLinear::sample(epochFoldLinear_, start + j);
                ep++;
            }

            // Winsorize: find min/max indices and exclude them from weighted sum
            // (only when we have enough epochs to afford dropping 2)
            float wSum = 0.0f, wTotal = 0.0f;
            float wSumSq = 0.0f;
            if (actualEpochs >= 4) {
                // Note: when all values are equal, minIdx==maxIdx==0 and only
                // one epoch is skipped instead of two. Harmless: flat signal
                // means zero variance regardless of epoch count.
                int minIdx = 0, maxIdx = 0;
                for (int e = 1; e < actualEpochs; e++) {
                    if (epochVals[e] < epochVals[minIdx]) minIdx = e;
                    if (epochVals[e] > epochVals[maxIdx]) maxIdx = e;
                }
                for (int e = 0; e < actualEpochs; e++) {
                    if (e == minIdx || e == maxIdx) continue;
                    wSum += epochVals[e] * epochWeights[e];
                    wSumSq += epochVals[e] * epochVals[e] * epochWeights[e];
                    wTotal += epochWeights[e];
                }
            } else {
                for (int e = 0; e < actualEpochs; e++) {
                    wSum += epochVals[e] * epochWeights[e];
                    wSumSq += epochVals[e] * epochVals[e] * epochWeights[e];
                    wTotal += epochWeights[e];
                }
            }

            float mean = (wTotal > 0) ? wSum / wTotal : 0.0f;
            float meanSq = (wTotal > 0) ? wSumSq / wTotal : 0.0f;
            float variance = meanSq - mean * mean;
            if (variance < 0.0f) variance = 0.0f;

            patternRaw[j] = mean;
            perBinVariance[j] = variance;
            foldMean += mean;
        }
        foldMean /= patLen;

        // Per-bin reliability: coefficient of variation.
        // Low CV = consistent event (kick on 1) → keep raw value.
        // High CV = random event (ghost note) → blend toward fold mean.
        float minVal = 1e30f, maxVal = -1e30f;
        float reliabilitySum = 0.0f;
        float reliabilityWeightSum = 0.0f;
        for (int j = 0; j < patLen; j++) {
            float mean = patternRaw[j];
            float variance = perBinVariance[j];

            float cv = (mean > 0.01f) ? sqrtf(variance) / mean : 1.0f;
            float reliability = 1.0f / (1.0f + cv * cv);
            patternRaw[j] = mean * reliability + foldMean * (1.0f - reliability);

            reliabilitySum += reliability * mean;
            reliabilityWeightSum += mean;

            if (patternRaw[j] < minVal) minVal = patternRaw[j];
            if (patternRaw[j] > maxVal) maxVal = patternRaw[j];
        }
        plpMeanReliability_ = (reliabilityWeightSum > 0.01f)
            ? reliabilitySum / reliabilityWeightSum : 0.0f;

        // Normalize to [0, 1] using min-max
        float range = maxVal - minVal;
        if (range > 1e-10f) {
            for (int j = 0; j < patLen; j++) {
                float normalized = (patternRaw[j] - minVal) / range;
                plpPattern_[j] = (plpNovGain != 1.0f) ? powf(normalized, plpNovGain) : normalized;
            }
        } else {
            for (int j = 0; j < patLen; j++) plpPattern_[j] = 0.0f;
        }
        plpPatternLen_ = patLen;

        // Cross-correlation with the source-2 fold (mic level since #155, not
        // the NN) for pattern validation. High agreement = the flux pattern
        // matches the energy envelope. Low = noise-driven.
        if (nnCount >= patLen * 2) {
            float* nnFold = scratchNN_;
            memset(nnFold, 0, patLen * sizeof(float));
            float nnWeight = 0.0f;
            float w = 1.0f;
            for (float start = static_cast<float>(nnCount - patLen); start >= 0.0f; start -= step) {
                FoldLinear::addRuns(nnFold, nnLinear_, start, patLen, w);
                nnWeight += w;
                w *= decayFactor;
                if (w < 0.01f) break;
            }
            if (nnWeight > 0) {
                for (int j = 0; j < patLen; j++) nnFold[j] /= nnWeight;
            }
            float agreement = cosineSimilarity(plpPattern_, nnFold, patLen);
            // Modulate confidence: low agreement reduces trust in the pattern
            plpNNAgreement_ = plpNNAgreement_ * 0.7f + clampf(agreement, 0.0f, 1.0f) * 0.3f;
        }

        // Rotate to ACCENT-ALIGNED storage: bin 0 = accent. The fold above is
        // end-aligned (bin P-1 = newest frame), so its rotation changes every
        // analysis as frames arrive. Reading it by phase, comparing it with
        // cached slots, or matching it to the seed templates (accent at bin
        // 0) all require a stable origin. acfDecide() measured the accent on
        // the same end-aligned fold at the same period, so its bin applies.
        if (patLen == plpBestPeriod_) {
            int shift = static_cast<int>(plpAccentBin_ + 0.5f) % patLen;
            if (shift < 0) shift += patLen;
            if (shift != 0) {
                // In-place left rotation by `shift` (three reversals): no
                // temporary buffer on the 4 KB loop stack.
                auto reverse = [this](int lo, int hi) {  // [lo, hi)
                    for (--hi; lo < hi; ++lo, --hi) {
                        float t = plpPattern_[lo]; plpPattern_[lo] = plpPattern_[hi]; plpPattern_[hi] = t;
                    }
                };
                reverse(0, shift);
                reverse(shift, patLen);
                reverse(0, patLen);
            }
        }
#ifdef BLINKY_HOST_HARNESS
        // Where this pattern's bin 0 sits, on RhythmSignals' clock: the fold is end-aligned at the snapshot
        // (acfJobPhaseFrames_ frames ago), bin patLen - 1 its newest frame; rotated, bin 0 is the accent, placed as the
        // phase target places it (fractional accent bin). Unrotated, bin 0 is the oldest frame of the newest epoch.
        if (phaseTraceHook_) {
            const bool rotated = patLen == plpBestPeriod_;
            const double v[2] = {static_cast<double>(signalFrame_) - acfJobPhaseFrames_ - (patLen - 1) +
                                     (rotated ? plpAccentBin_ : 0.0f),
                                 rotated ? 1.0 : 0.0};
            phaseTraceHook_(phaseTraceCtx_, 'A', signalFrame_, v, 2, plpPattern_, patLen);
        }
#endif
    }

    // --- 3. PLP confidence from ACF strength + steep signal gate ---
    float acfConf = clampf(acfPeakStrength_, 0.0f, 1.0f);
    // Smoothed (~1 s) level, not one instantaneous sample — see update().
    float signalPresence = clampf((acfSnapLevelEnv_ - plpSignalFloor * 0.5f) / (plpSignalFloor * 0.5f), 0.0f, 1.0f);
    float targetConf = acfConf * signalPresence * (0.5f + 0.5f * plpNNAgreement_);
    plpConfidence_ += (targetConf - plpConfidence_) * plpConfAlpha;
}

void AudioTracker::countBeat() {
    if (skipNextWrap_) {
        skipNextWrap_ = false;  // this accent was counted before a backward correction
        return;
    }
    beatCount_++;
}

void AudioTracker::correctPlpPhase(float targetPhase, float gain) {
    // Shortest signed error in [-0.5, 0.5)
    float err = targetPhase - plpPhase_;
    err -= floorf(err + 0.5f);
    float p = plpPhase_ + gain * err;
    if (p >= 1.0f) {
        p -= 1.0f;
        const float period = (plpPeriodF_ > 1.0f) ? plpPeriodF_ : 33.0f;
        if (skipNextWrap_) {
            skipNextWrap_ = false;  // the accent crossed was counted before a backward correction
        } else if (!haveCycle_ ||
                   PhaseClock::newAccent(static_cast<int32_t>(signalFrame_ - lastCycleFrame_), lastCycleBack_,
                                         p * period)) {
            plpPhase_ = p;          // corrected forward across a new accent: it starts a cycle and counts a beat
            signalsCycle(period);
            beatCount_++;
        }
        // Otherwise the cycle this phase implies began before the last one counted, or within 50 ms after it: a snap
        // to another period re-estimated the accent already counted. No second cycle and no second beat for it
        // (until 2026-12-09 both came, 21 times on 10 of the 18 reviews; plan 4.26, "Cycles in report order").
    } else if (p < 0.0f) {
        p += 1.0f;
        // stepped back across an accent: its crossing ahead isn't counted again, unless it is another one (a snap to
        // another period)
        const float period = (plpPeriodF_ > 1.0f) ? plpPeriodF_ : 33.0f;
        skipNextWrap_ = haveCycle_ &&
                        PhaseClock::sameAccentAhead(static_cast<int32_t>(signalFrame_ - lastCycleFrame_),
                                                    lastCycleBack_, (1.0f - p) * period, period);
    }
    plpPhase_ = p;
}

void AudioTracker::phaseS5Event() {
    // 4f (PhaseS5.h, plan 5.3f): the kick event's live offset from the fold's predicted kicks, the accuracy w of the
    // events before it, then the bounded coupling. OFF runs none of it on the chips; the harness's hook reads it in any
    // mode (OFF and its hook move nothing).
    const PhaseS5::Mode m = PhaseS5::mode();
#ifdef BLINKY_HOST_HARNESS
    const bool traced = PhaseS5::hook() != nullptr;
#else
    const bool traced = false;
#endif
    // cppcheck-suppress knownConditionTrueFalse ; traced is the harness's hook (false on the chips), mode() a host switch
    if (m == PhaseS5::OFF && !traced) return;
    if (!phaseLocked_ || !(plpPeriodF_ > 1.0f)) return;   // no phase yet: nothing places the event
    float off = 0.0f;
    const float pos = (PS5_MUTANT == 4 && haveCycle_)
                          ? static_cast<float>(signalFrame_ - lastCycleFrame_) + lastCycleBack_   // the cycle's start
                          : plpPhase_ * plpPeriodF_;
    if (!PhaseS5::liveOffset(rhythmSignals_.patternLock(), pos, plpPeriodF_, off)) return;
    const float offMs = off * PhaseS5::FRAME_MS;
    float w = PhaseS5::weight(phaseSync_);
    phaseSync_.update(offMs);
    if (PS5_MUTANT == 2) w = PhaseS5::weight(phaseSync_);
    const float corrMs = m == PhaseS5::OFF ? 0.0f : PhaseS5::eventCorrectionMs(w, offMs);
#ifdef BLINKY_HOST_HARNESS
    if (traced) {   // before the correction: a forward crossing reports a cycle, which moves the fold's bins on
        const float v[6] = {plpPhase_, plpPeriodF_, off, w, corrMs, phaseSync_.s};
        PhaseS5::hook()('E', signalFrame_, v, 6);
    }
#endif
    if (corrMs != 0.0f) correctPlpPhase(plpPhase_ - corrMs / (PhaseS5::FRAME_MS * plpPeriodF_), 1.0f);
#ifdef BLINKY_HOST_HARNESS
    if (traced) PhaseS5::hook()('A', signalFrame_, &plpPhase_, 1);
#endif
}

void AudioTracker::advancePlpPhase(float frames) {
    // `frames` of phase at the fractional period: the real time this
    // spectral frame covers on the sample clock (1.0 normally; more after an
    // overrun dropped samples, #261). Called exactly once per spectral frame
    // (processFrame), never per loop iteration. Every accent crossed is
    // counted, so beatCount keeps absolute time too.
    float period = (plpPeriodF_ > 1.0f) ? plpPeriodF_ : 33.0f;
    const PhaseClock::Advance a = PhaseClock::advance(plpPhase_, frames, period);
    plpPhase_ = a.phase;
    // A cycle starts at each accent the beat counter counts, oldest first, each at its own start: not at the
    // re-crossing after a backward correction (skipNextWrap_), which countBeat() skips too. More than one accent only
    // after a long overrun: each was a real beat, and each starts a cycle (until 2026-12-08 only the last did, so
    // rhythmSignals_ skipped the cycles inside the overrun while beatCount counted them).
    for (uint32_t k = 0; k < a.accents; k++) {
        if (!skipNextWrap_) signalsCycle(period, a.accents - 1 - k);
        countBeat();
    }

    plpPulseValue_ = patternValueAt(plpPhase_);
}

float AudioTracker::patternValueAt(float phase) const {
    // plpPattern_ is accent-aligned (bin 0 = accent), so phase indexes it
    // directly.
    int patLen = plpPatternLen_;
    if (patLen <= 1) return 0.5f;
    float idx = phase * static_cast<float>(patLen);
    int i0 = static_cast<int>(idx) % patLen;
    float frac = idx - floorf(idx);
    int i1 = (i0 + 1) % patLen;
    return clampf(plpPattern_[i0] * (1.0f - frac) + plpPattern_[i1] * frac, 0.0f, 1.0f);
}

// ============================================================================
// Onset Picking (online peak picker, Boeck et al. 2012)
// ============================================================================

// One frame's onset into the outputs: the frame's pulse, the update's strongest onset and its time, the onset list
// the listener publishes, the density count and the latency budget's first pick. `us` is when the onset was heard
// (its frame's completion) and `frame` that frame: a held onset (4e's vote) keeps its own frame's.
void AudioTracker::emitOnset(float pulse, uint32_t us, uint32_t frame) {
    lastFramePulse_ = pulse;
    if (pulse > lastPulseStrength_) {
        lastPulseStrength_ = pulse;
        lastPulseUs_ = us;
    }
    if (pulse > 0.0f) {
        if (onsetsThisUpdate_ == 0) firstPickUs_ = time_.micros();  // latency budget
        onsetCountInWindow_++;  // onset density counts detected onsets
        // At most one onset per frame and MAX_DRAIN_ITERS frames per update(), plus 4e's one held onset carried in
        // from the update before (static_assert in update()), so the list can't overflow.
        BLINKY_ASSERT_ONCE(onsetsThisUpdate_ < MAX_ONSETS_PER_UPDATE,
            "AudioTracker: more onsets in one update() than its frame budget (onset dropped)");
        if (onsetsThisUpdate_ < MAX_ONSETS_PER_UPDATE) {
            updateOnsetUs_[onsetsThisUpdate_] = us;
            updateOnsetFrame_[onsetsThisUpdate_] = frame;
            updateOnsets_[onsetsThisUpdate_++] = pulse;
        }
    }
}

// The vote's memory reads at the bar K_soft folds on (PatternLockSignal::softBarF of the tracker's period).
float AudioTracker::voteBarF() const {
    BLINKY_ASSERT_ONCE(voteMemory < VoteMemory::MODES, "AudioTracker: voteMemory out of range");
    if (voteMemory == VoteMemory::OFF || plpPeriodF_ < 2.0f) return 0.0f;
    const PatternLockSignal& pl = rhythmSignals_.patternLock();
    if (voteMemory == VoteMemory::LOCKED && !pl.locked()) return 0.0f;
#ifdef BLINKY_HOST_HARNESS
    return pl.softBarF(plpPeriodF_) * VoteMemory::barScale();
#else
    return pl.softBarF(plpPeriodF_);
#endif
}

// 4e (VerifierVote.h, plan 5.3g): the vote on this frame's pick and any held one. Without the rhythm signals there is
// no score: the vote passes the pick and flushes a held one (OFF).
void AudioTracker::voteFrame(float pulse) {
    const VerifierVote::Mode m =
        rhythmSignalsEnabled ? static_cast<VerifierVote::Mode>(verifierVote) : VerifierVote::OFF;
    const uint32_t anomalies = vote_.anomalies();
    VerifierVote::Emitted e;
    vote_.step(m, pulse, signalFrame_, currentFrameEndUs_, rhythmSignals_.snare(), e, voteBarF());
    BLINKY_ASSERT_ONCE(vote_.anomalies() == anomalies,
                       "AudioTracker: the verifier vote held two picks or lost a held pick's candidate (onset kept)");
    // every emission into the onset list, in order with its own time; the frame's pulse is the stronger
    if (e.n == 0) emitOnset(0.0f, currentFrameEndUs_, signalFrame_);
    for (uint8_t i = 0; i < e.n; i++) emitOnset(e.pulse[i], e.us[i], e.frame[i]);
    lastFramePulse_ = e.strongest();
}

float AudioTracker::pickOnset(const OnsetEvidence& ev, const OnsetDetectorParams& params) {
    // Runs exactly once per spectral frame (processFrame), for whichever
    // detector produced `ev` (OnsetDetector.h): one peak picker and one set
    // of gates, so swapping the detector changes only the evidence.
    // (Pre-b208 this ran once per loop iteration: duplicate samples failed
    // `prev > prevPrev` and real peaks were dropped above 62.5 fps.)

    // Spectral-flux peak hold for energy synthesis (detector-independent).
    // Tracked on every frame.
    const float flux = spectral_.getSpectralFlux();
    if (flux > odfPeakHold_) {
        odfPeakHold_ = flux;
    } else {
        odfPeakHold_ *= odfPeakHoldDecay;
    }

    float pulseStrength = 0.0f;

    if (ev.count == 0) {
        // No new evidence this frame (an expensive detector skipped it):
        // stepping the history with a held value would re-create the
        // duplicate-sample peak loss. The gap (W5) still counts the skipped
        // frame's time, so it lasts the same at any loop rate.
        const uint32_t skipped = static_cast<uint32_t>(detector_->evidenceRate());
        if (pickerStepsSinceOnset_ < UINT32_MAX / 2) pickerStepsSinceOnset_ += skipped;
        if (shadowStepsSinceOnset_ < UINT32_MAX / 2) shadowStepsSinceOnset_ += skipped;
        unbiasedPulse_ = 0.0f;
        return 0.0f;
    }

    // --- Shared gate, as a delta multiplier ---
    // Rhythm-pattern bias: while the PLP pattern is confident, raise the
    // threshold at positions where it predicts no hit. Soft (scaled by
    // confidence and pattern level), never a hard gate; onsetPatternBias 0
    // turns it off. One value per spectral frame (the PLP phase steps per
    // spectral frame).
    float patternBias = 1.0f;
    // 4d (plan 5.3e; PatternBias.h): a host switch, the chips run OFF (today's rule, below, unchanged)
    const PatternBias::Mode biasMode = PatternBias::mode();
    // cppcheck-suppress knownConditionTrueFalse ; a host switch: the harness sets it, the chips never do
    if (biasMode != PatternBias::OFF && rhythmSignalsEnabled) {
        PatternBias::Inputs in;
        patternBias = PatternBias::multiplier(biasMode, onsetPatternBias, rhythmSignals_, plpConfidence_,
                                              plpPulseValue_, plpPhase_, plpPeriodF_, in);
#ifdef BLINKY_HOST_HARNESS
        if (PatternBias::hook) PatternBias::hook(biasMode, onsetPatternBias, in, plpPhase_, plpPeriodF_, patternBias,
                                                 rhythmSignals_);
#endif
    } else {
        // at the pattern's minimum 1 + onsetPatternBias x confidence, at its maximum 1; only above CONF_MIN confidence
        patternBias = PatternBias::today(onsetPatternBias, plpConfidence_, plpPulseValue_);
#ifdef BLINKY_HOST_HARNESS
        if (PatternBias::hook) {
            PatternBias::Inputs in;
            in.conf = plpConfidence_;
            in.v = clampf(plpPulseValue_, 0.0f, 1.0f);
            PatternBias::hook(PatternBias::OFF, onsetPatternBias, in, plpPhase_, plpPeriodF_, patternBias,
                              rhythmSignals_);
        }
#endif
    }

    // --- Online peak picking (Boeck, Krebs & Schedl 2012; AudioTracker.h) ---
    // One step per ODF value, at the detector's rate. On the ODF at step t:
    //   max:  odf[t] >= odf[t-1 .. t-W1]
    //   mean: odf[t] >= mean(odf[t-W3 .. t]) + delta (W3 = 0: delta alone)
    //   gap:  more than W5 steps since the last onset
    // W1 / W3 / W5 are set in spectral frames and scaled by the rate, so the
    // windows keep their length in time (32 / 96 / 32 ms; the paper's online
    // values are 30 / 100 / 30 ms).
    const int rate = detector_->evidenceRate();
    // The windows index odfHistory_, so a setting past their range is refused: no onsets, said and counted.
    const bool windowsOk = rate >= 1 && rate <= ONSET_EVIDENCE_MAX && ev.count <= ONSET_EVIDENCE_MAX &&
                           onsetMaxFrames <= PICKER_WINDOW_MAX_FRAMES &&
                           detector_->averageFrames(params) <= PICKER_WINDOW_MAX_FRAMES;
    BLINKY_ASSERT_ONCE(windowsOk, "onset picker: evidence rate or window out of range (no onsets)");
    if (!windowsOk) return 0.0f;
    const int w1 = onsetMaxFrames * rate;
    const int w3 = detector_->averageFrames(params) * rate;
    const uint32_t w5 = static_cast<uint32_t>(onsetMinGapFrames) * static_cast<uint32_t>(rate);
    const int steps = ev.count;

    float maxAct = 0.0f;
    float shadowPulse = 0.0f;
    float bestOdf = 0.0f, bestMean = 0.0f;   // the frame's largest ODF step and its mean (reported only)
    for (int s = 0; s < steps; s++) {
        const float o = ev.odf[s];
        const float delta = detector_->delta(params);  // from the steps before this one
        bool isMax = true;
        for (int k = 0; k < w1 && isMax; k++) isMax = (o >= odfHistory_[k]);
        float mean = 0.0f;
        if (w3 > 0) {
            float sum = o;
            for (int k = 0; k < w3; k++) sum += odfHistory_[k];
            mean = sum / static_cast<float>(w3 + 1);
        }
        const float threshold = mean + delta * patternBias;
        if (s == 0 || o > bestOdf) {
            bestOdf = o;
            bestMean = mean;
        }
        if (pickerStepsSinceOnset_ < UINT32_MAX / 2) pickerStepsSinceOnset_++;
        const bool gapOk = pickerStepsSinceOnset_ > w5;

        // Activation against the ungated threshold: onset strength and the
        // pulse envelope, on the same 0-1 scale whichever detector runs.
        const float act = clampf(detector_->activation(o, mean, delta), 0.0f, 1.0f);
        if (act > maxAct) maxAct = act;

        // The un-biased shadow (snare stage D, SNARE_DETECTION_RESEARCH_2026_12.md 9 D.2): the same step without the
        // pattern bias, with its own gap. It reads the same ODF history and touches nothing the picker uses, so the
        // picks above are unchanged; at onsetPatternBias 0 it equals them step for step. Reported-only signals read it.
        if (shadowStepsSinceOnset_ < UINT32_MAX / 2) shadowStepsSinceOnset_++;
        if (isMax && o > 0.0f && o >= mean + delta && shadowStepsSinceOnset_ > w5) {
            if (act > shadowPulse) shadowPulse = act;
            shadowStepsSinceOnset_ = 0;
        }

        if (isMax && o > 0.0f && o >= threshold && gapOk) {
            if (act > pulseStrength) pulseStrength = act;
            pickerStepsSinceOnset_ = 0;
            lastPulseFrame_ = frameClock_;  // no look-ahead: this step is the peak
            hadOnset_ = true;

            // T1.4/T1.5 — gate state + spectral features at every onset, for
            // offline TP/FP analysis. Bits are "which gate came close":
            //   bit 1 — pattern bias raised the threshold (off-pattern position)
            //   bits 0, 2, 3 — bass-ratio / crest / beat-grid gates, deleted
            //               with the online picker (#280); never set
            lastPulseGateMask_ = 0;
            if (patternBias > 1.05f) lastPulseGateMask_ |= 0x02;
            // Bass share of the weighted flux: a feature only (the gate is gone).
            const float broadbandFlux = spectral_.getSpectralFlux();
            const float bassRatio = (broadbandFlux > 0.001f) ? spectral_.getBassFlux() / broadbandFlux : 0.5f;
            lastPulseFeaturesFrame_ = signalFrame_;
            lastPulseFeatures_.flatness = spectral_.getRawFlatness();
            lastPulseFeatures_.rawFlux = spectral_.getRawSpectralFlux();
            lastPulseFeatures_.centroid = spectral_.getSpectralCentroid();
            lastPulseFeatures_.crest = spectral_.getRawCrest();
            lastPulseFeatures_.rolloff = spectral_.getRawRolloff();
            lastPulseFeatures_.hfc = spectral_.getRawHFC();
            lastPulseFeatures_.bassRatio = bassRatio;
            lastPulseFeatures_.plpPulse = plpPulseValue_;
            lastPulseFeatures_.plpConfidence = plpConfidence_;
        }

        for (int k = ONSET_HISTORY_MAX - 1; k > 0; k--) odfHistory_[k] = odfHistory_[k - 1];
        odfHistory_[0] = o;
        detector_->stepped(o);
    }
    onsetActivation_ = maxAct;
    unbiasedPulse_ = shadowPulse;
    pickerOdf_ = bestOdf;
    pickerMean_ = bestMean;

    return pulseStrength;
}

// ============================================================================
// Pattern Slot Cache (v82): PLP pattern caching for instant section recall
// ============================================================================

void AudioTracker::resamplePattern(const float* src, int srcLen, float* dst, int dstLen) {
    if (srcLen <= 0) { memset(dst, 0, dstLen * sizeof(float)); return; }
    for (int i = 0; i < dstLen; i++) {
        float srcPos = static_cast<float>(i) / dstLen * srcLen;
        int idx0 = static_cast<int>(srcPos) % srcLen;
        float frac = srcPos - floorf(srcPos);
        int idx1 = (idx0 + 1) % srcLen;
        dst[i] = src[idx0] * (1.0f - frac) + src[idx1] * frac;
    }
}

float AudioTracker::cosineSimilarity(const float* a, const float* b, int len) {
    float dot = 0.0f, normA = 0.0f, normB = 0.0f;
    for (int i = 0; i < len; i++) {
        dot += a[i] * b[i];
        normA += a[i] * a[i];
        normB += b[i] * b[i];
    }
    float denom = sqrtf(normA) * sqrtf(normB);
    return (denom > 1e-10f) ? dot / denom : 0.0f;
}

int AudioTracker::allocateSlot() {
    // Find first invalid slot
    for (int i = 0; i < SLOT_COUNT; i++) {
        if (!slots_[i].valid) return i;
    }
    // All valid — evict oldest (highest age)
    int oldest = 0;
    for (int i = 1; i < SLOT_COUNT; i++) {
        if (slots_[i].age > slots_[oldest].age) oldest = i;
    }
    // Clear the evicted slot
    memset(slots_[oldest].bins, 0, sizeof(slots_[oldest].bins));
    slots_[oldest].valid = false;
    slots_[oldest].totalBars = 0;
    slots_[oldest].confidence = 0.0f;
    slots_[oldest].seeded = false;
    return oldest;
}

void AudioTracker::checkPatternSlots() {
    if (plpPatternLen_ < 2) return;

    // 1. Resample current PLP pattern to 16-bin digest
    resamplePattern(plpPattern_, plpPatternLen_, currentDigest_, SLOT_BINS);

    // 2. Compare against all valid slots
    int bestSlot = -1;
    float bestSim = 0.0f;
    for (int i = 0; i < SLOT_COUNT; i++) {
        if (!slots_[i].valid) continue;
        float sim = cosineSimilarity(currentDigest_, slots_[i].bins, SLOT_BINS);
        if (sim > bestSim) {
            bestSim = sim;
            bestSlot = i;
        }
    }

    // 3. Decision logic
    if (bestSlot >= 0 && bestSlot != activeSlot_ && bestSim > slotSwitchThreshold) {
        // INSTANT RECALL: previously-seen section returned
        activeSlot_ = bestSlot;
        // Refresh LRU ages
        for (int i = 0; i < SLOT_COUNT; i++) {
            if (slots_[i].valid && i != activeSlot_ && slots_[i].age < UINT8_MAX) slots_[i].age++;
        }
        slots_[activeSlot_].age = 0;
        // Blend cached pattern into PLP (slotSeedBlend controls mix ratio)
        float* tempPattern = scratchFold_;  // member scratch: keeps 1 KB off the loop stack
        resamplePattern(slots_[activeSlot_].bins, SLOT_BINS, tempPattern, plpPatternLen_);
        for (int j = 0; j < plpPatternLen_; j++) {
            plpPattern_[j] = tempPattern[j] * slotSeedBlend + plpPattern_[j] * (1.0f - slotSeedBlend);
        }
        // Confidence boost
        plpConfidence_ = fmaxf(plpConfidence_, slots_[activeSlot_].confidence * 0.8f);

    } else if (bestSlot == activeSlot_ && bestSim > slotNewThreshold && plpConfidence_ > slotSaveMinConf) {
        // REINFORCE active slot with current PLP pattern
        for (int i = 0; i < SLOT_BINS; i++) {
            slots_[activeSlot_].bins[i] =
                slots_[activeSlot_].bins[i] * (1.0f - slotUpdateRate) +
                currentDigest_[i] * slotUpdateRate;
        }
        slots_[activeSlot_].totalBars++;
        slots_[activeSlot_].confidence = plpConfidence_;
        slots_[activeSlot_].age = 0;  // Keep active slot fresh for LRU

    } else if (bestSim < slotNewThreshold && plpConfidence_ > slotSaveMinConf) {
        // NEW SECTION: allocate a new slot
        int newSlot = allocateSlot();
        memcpy(slots_[newSlot].bins, currentDigest_, sizeof(currentDigest_));
        slots_[newSlot].confidence = plpConfidence_;
        slots_[newSlot].totalBars = 1;
        slots_[newSlot].valid = true;
        slots_[newSlot].age = 0;
        slots_[newSlot].seeded = false;
        // Age all other slots
        for (int i = 0; i < SLOT_COUNT; i++) {
            if (i != newSlot && slots_[i].valid && slots_[i].age < UINT8_MAX) slots_[i].age++;
        }
        activeSlot_ = newSlot;

    } else if (activeSlot_ < 0 && plpConfidence_ > slotSaveMinConf) {
        // FIRST SLOT: no active slot yet, create one
        activeSlot_ = 0;
        memcpy(slots_[0].bins, currentDigest_, sizeof(currentDigest_));
        slots_[0].confidence = plpConfidence_;
        slots_[0].totalBars = 1;
        slots_[0].valid = true;
        slots_[0].age = 0;
        slots_[0].seeded = false;
    }

    // 4. Template seeding for new/young slots (one-shot, reuses SEED_TEMPLATES)
    if (activeSlot_ >= 0 && slots_[activeSlot_].valid && !slots_[activeSlot_].seeded &&
        slots_[activeSlot_].totalBars >= 1 && slots_[activeSlot_].totalBars <= 3) {
        float bestTemplateSim = 0.0f;
        int bestTemplate = -1;
        for (int t = 0; t < NUM_SEED_TEMPLATES; t++) {
            float sim = cosineSimilarity(slots_[activeSlot_].bins, SEED_TEMPLATES[t], SLOT_BINS);
            if (sim > bestTemplateSim) {
                bestTemplateSim = sim;
                bestTemplate = t;
            }
        }
        if (bestTemplate >= 0 && bestTemplateSim > 0.50f) {
            // Blend template into slot (use slotSeedBlend for consistency with recall path)
            float seedBlend = slotSeedBlend;
            for (int i = 0; i < SLOT_BINS; i++) {
                slots_[activeSlot_].bins[i] =
                    (1.0f - seedBlend) * slots_[activeSlot_].bins[i] + seedBlend * SEED_TEMPLATES[bestTemplate][i];
            }
            // Also seed PLP pattern
            float* tempPattern = scratchFold_;  // member scratch: keeps 1 KB off the loop stack
            resamplePattern(slots_[activeSlot_].bins, SLOT_BINS, tempPattern, plpPatternLen_);
            for (int j = 0; j < plpPatternLen_; j++) {
                plpPattern_[j] = tempPattern[j] * seedBlend + plpPattern_[j] * (1.0f - seedBlend);
            }
        }
        slots_[activeSlot_].seeded = true;  // One-shot: don't re-seed this slot
    }
}

// ============================================================================
// Output Synthesis
// ============================================================================

void AudioTracker::synthesizeOutputs(float dt, uint32_t nowMs) {
    // ========================================================================
    // Clean 3-signal audio API for generators:
    //
    //   energy    (0-1)  Normalized mic amplitude. Auto-ranged to fill 0-1
    //                    regardless of absolute volume. THE primary signal.
    //
    //   pulse     (0-1)  Onset envelope. Spikes to ~1.0 on transients (kicks,
    //                    snares), decays exponentially. Triggers visual events.
    //
    //   plpPulse  (0-1)  Breathing curve. Repeating pattern shape at detected
    //                    tempo. 0 with no rhythm (no cosine fallback).
    //
    // Generators consume ONLY these signals. They don't know about mic levels,
    // FFT, BPM, or detection internals.
    // ========================================================================

    // --- Energy: weighted blend of mic, bass mel, and ODF peak-hold ---
    // Three complementary signals: broadband mic level (overall loudness),
    // bass mel energy (low-frequency punch), ODF peak-hold (transient accent).
    float micEnergy = mic_.getLevel();
    float bassEnergy = clampf(cachedBassEnergy_, 0.0f, 1.0f);
    float odfEnergy = clampf(odfPeakHold_, 0.0f, 1.0f);
    float weightedEnergy = micEnergy * energyMicWeight
                         + bassEnergy * energyMelWeight
                         + odfEnergy * energyOdfWeight;

    // No noise-gate propagation: the absolute gate was removed (AdaptiveMic),
    // so energy, pulse, plpPulse, onset and rhythm are never zeroed by a
    // fixed level threshold. On this mic that threshold sat at quiet-music
    // level and silenced real music.

    // Smolder: hash-based deterministic noise (0.12-0.20) for baseline activity.
    const float smolder = AudioControl::smolderEnergy(nowMs);
    control_.energy = clampf(max(weightedEnergy, smolder), 0.0f, 1.0f);
    control_.level = clampf(mic_.getLevel(), 0.0f, 1.0f);

    // --- Pulse envelope (visual generators) ---
    // Driven by the picked onsets only: each onset raises the envelope to its
    // strength (the onset API's 0-1 scale, either detector), which then
    // decays with pulseDecayMs. Decay first, so an onset of the newest frame
    // shows at full strength in the update it fires. The envelope runs from when
    // each onset was heard, not from when it went out: one the vote held (4e), or
    // one of an earlier frame of a catch-up, enters already decayed by its age.
    // It used to max-hold a per-frame activation over 0.4, mapped
    // (a - 0.4) / 0.6 with a 240 ms decay: a second, threshold-only path
    // beside the picker, and a decay as long as the median gap between drum
    // hits, so a hit landing on the previous one's tail barely moved it. On
    // edm/ (host, device level) only 53% of drum hits made a visible flash
    // although the picker caught 79%; onset-driven with 100 ms: 77% (#280).
    pulseEnvelope_ *= expf(-dt * 1000.0f / pulseDecayMs);
    for (int i = 0; i < onsetsThisUpdate_; i++) {
        const uint32_t ageMs = getUpdateOnsetAgeMs(i);
        const float now = ageMs ? updateOnsets_[i] * expf(-static_cast<float>(ageMs) / pulseDecayMs) : updateOnsets_[i];
        if (now > pulseEnvelope_) pulseEnvelope_ = now;
    }
    if (pulseEnvelope_ < 0.01f) pulseEnvelope_ = 0.0f;

    control_.pulse = clampf(pulseEnvelope_, 0.0f, 1.0f);

    // --- Phase + PLP Pulse: breathing curve ---
    // Phase advances once per spectral frame at the fractional period and is
    // pulled toward the measured accent at each analysis (advancePlpPhase /
    // correctPlpPhase). plpPulseValue_ is the accent-aligned pattern at it.
    // Rhythm needs hits. In room noise the ACF still finds "periodicity"
    // (the slowly varying inputs self-correlate at beat lags: rhythm read
    // 0.45-0.77 after music stopped), and there is no level threshold to
    // tell noise from music on this mic. Onsets are the evidence: the flux
    // detector fires ~4.5/s in music (edm/) and not at all on steady noise
    // (white / pink, -70 to -30 dBFS; host harness, #280). After
    // RHYTHM_HOLD_S without an onset the rhythm outputs fade over
    // RHYTHM_FADE_S; the next onset restores them at once (no added delay).
    // Tempo/phase state is kept, so a breakdown can't wipe it (#172).
    // Before the first onset there is no hit to hold for: presence is 0 (until 2026-12-08 boot counted as one, so
    // the rhythm outputs ran for 2-4 s on whatever the ACF made of room noise, with no hit detected).
    const float sinceOnsetS = static_cast<float>(frameClock_ - lastPulseFrame_) / OSS_FRAME_RATE;
    const float rhythmPresence =
        hadOnset_ ? clampf(1.0f - (sinceOnsetS - RHYTHM_HOLD_S) / RHYTHM_FADE_S, 0.0f, 1.0f) : 0.0f;

    // Phase at the moment of drawing (#260): plpPhase_ is as of the last
    // processed frame, up to a frame plus an undelivered PDM block ago.
    // Extrapolated along the sample clock, held below an accent the tracker
    // hasn't counted yet (PhaseClock::outputPhase).
    float phaseNow = plpPhase_;
    if (haveFrameEnd_) {
        const uint32_t ahead = mic_.samplesHeardSince(lastFrameEndSampleIdx_, time_.millis());
        phaseNow = PhaseClock::outputPhase(plpPhase_, ahead, plpPeriodF_);
    }
    control_.phase = phaseNow;
    control_.beatCount = beatCount_;
    control_.plpPulse = patternValueAt(phaseNow) * rhythmPresence;
    control_.onset = lastPulseStrength_;
    control_.onsetUs = lastPulseStrength_ > 0.0f ? lastPulseUs_ : 0;

    // --- Rhythm Strength ---
    // Driven by ACF periodicity strength, present only while hits are.
    control_.rhythmStrength = periodicityStrength_ * rhythmPresence;

    // --- Beat trust and the beat gate (plan 4a) ---
    {
        const bool haveQ = rhythmSignalsEnabled && rhythmSignals_.hasTrust();
        control_.beatTrust = (haveQ ? rhythmSignals_.trust() : 0.0f) * rhythmPresence;
        control_.beatGate = beatGateTrust ? trustToGate(control_.beatTrust) : control_.rhythmStrength;
    }

    // --- Onset Density ---
    // Detected onsets per second (counted in processFrame). It used to count
    // rising edges of the pulse envelope through 0.1, which dense hits keep
    // high: it read ~1/s on dnb with 6 onsets/s (#280).
    if (nowMs - onsetDensityWindowStart_ >= 1000) {
        float newDensity = static_cast<float>(onsetCountInWindow_);
        onsetDensity_ = onsetDensity_ * 0.7f + newDensity * 0.3f;
        onsetCountInWindow_ = 0;
        onsetDensityWindowStart_ = nowMs;
    }
    control_.onsetDensity = onsetDensity_;

    // Diagnostic amplification: scale and clamp all downstream signals.
    // When audioAmp=1 this is a no-op. When audioAmp=100 any tiny non-zero
    // input clamps to 1.0, so a correctly-wired chain shows fully saturated
    // visual response on any audio activity — distinguishes "wired but
    // subtle" from "not wired" without ambiguity.
    if (audioAmp != 1.0f) {
        control_.energy        = clampf(control_.energy        * audioAmp, 0.0f, 1.0f);
        control_.level         = clampf(control_.level         * audioAmp, 0.0f, 1.0f);
        control_.pulse         = clampf(control_.pulse         * audioAmp, 0.0f, 1.0f);
        control_.onset         = clampf(control_.onset         * audioAmp, 0.0f, 1.0f);
        control_.plpPulse      = clampf(control_.plpPulse      * audioAmp, 0.0f, 1.0f);
        control_.rhythmStrength= clampf(control_.rhythmStrength* audioAmp, 0.0f, 1.0f);
        control_.beatTrust     = clampf(control_.beatTrust     * audioAmp, 0.0f, 1.0f);
        control_.beatGate      = clampf(control_.beatGate      * audioAmp, 0.0f, 1.0f);
    }
}
