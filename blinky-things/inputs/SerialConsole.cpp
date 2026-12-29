#include "SerialConsole.h"
#include "../render/HitLayer.h"               // hitlayer: the late hit layer's strength and stats
#include "FixedFloat.h"
#include "../hal/Platform.h"
#include "../types/BlinkyAssert.h"
#include "../config/TotemDefaults.h"
#include "AdaptiveMic.h"
#include "../audio/LoopMetrics.h"
#include "BatteryMonitor.h"
#include "../audio/AudioTracker.h"
#include "../devices/DeviceConfig.h"
#include "../config/ConfigStorage.h"
#include "../config/DeviceConfigLoader.h"  // v28: Runtime device config loading
#include "../types/Version.h"
#include "../render/RenderPipeline.h"
#include "../effects/HueRotationEffect.h"
#include "../ota/QspiOtaStaging.h"          // OtaUpdater on the nRF52840
#include "../hal/esp32s3/EspOtaUpdater.h"   // OtaUpdater on the ESP32-S3
#include <ArduinoJson.h>  // v28: JSON parsing for device config upload
#include "../config/DeviceConfigJson.h"
#include "../comms/BleNus.h"
#include "../hal/DeviceInfo.h"
#include "../hal/FaultCapture.h"          // json info lastFault
#ifdef BLINKY_PLATFORM_NRF52840
#include "../hal/nrf52840/BootHal.h"  // BootRegs::enterUf2 / enterBleDfu: the bootloader request
#endif  // json info (core/diag/DeviceInfo over platform::Info)
#include "SerialLine.h"          // log*: one write per line
#include "../core/audio/AudioListener.h"  // audioListener(): its settings mailbox
#include "../core/diag/FrameTiming.h"      // json frametime
#include "../core/diag/StreamCost.h"       // json info streamUs: the stream line's cost
#include "../hal/DefaultHal.h"             // the fine cost clock (StreamCost); Esp32PdmMic: `mic raw`
#ifdef BLINKY_PLATFORM_NRF52840
#include "../comms/BleScanner.h"
#include "../comms/RecordStream.h"
#elif defined(BLINKY_PLATFORM_ESP32S3)
#include <esp_core_dump.h>                     // `crash`: the last panic's core dump
#include <esp_system.h>                        // esp_reset_reason()
#endif

extern DeviceConfig config;  // v28: Changed to non-const for runtime loading

// Static instance for callbacks
SerialConsole* SerialConsole::instance_ = nullptr;

// Static debug channels - default to NONE (no debug output)
DebugChannel SerialConsole::debugChannels_ = DebugChannel::NONE;

// Callback for marking config dirty when parameters change
void onParamChanged() {
    if (SerialConsole::instance_) {
        ConfigStorage* storage = SerialConsole::instance_->getConfigStorage();
        if (storage) {
            storage->markDirty();
        }

        // CRITICAL: Update force adapters when wind/gravity/drag params change
        // The force adapter caches wind values via setWind(), so we must re-sync them
        Fire* fireGen = SerialConsole::instance_->fireGenerator_;
        Water* waterGen = SerialConsole::instance_->waterGenerator_;

        if (fireGen) {
            fireGen->syncPhysicsParams();
        }
        if (waterGen) {
            waterGen->syncPhysicsParams();
        }
    }
}

// (onHiResBassChanged removed v67 — BandFlux pipeline removed)

// The settings registry's way to the audio listener's values (its settings mailbox).
static bool listenerSettingWrite(void* ptr, uint8_t bytes, uint32_t bits) {
    return audioListener().settings().write(ptr, bytes, bits);
}
static bool listenerSettingPeek(const void* ptr, uint8_t bytes, uint32_t& bits) {
    return audioListener().settings().peek(ptr, bytes, bits);
}
static const ListenerSettingsPort kListenerSettingsPort = {listenerSettingWrite, listenerSettingPeek};

// File-scope storage for effect settings (accessible from both register and sync functions)
static float effectHueShift_ = 0.0f;
static float effectRotationSpeed_ = 0.0f;

// New constructor with RenderPipeline
SerialConsole::SerialConsole(RenderPipeline* pipeline, AdaptiveMic* mic)
    : pipeline_(pipeline), fireGenerator_(nullptr),
      waterGenerator_(nullptr),
      plasmaGenerator_(nullptr), audioVisGenerator_(nullptr), hueEffect_(nullptr), mic_(mic),
      battery_(nullptr), audioCtrl_(nullptr), configStorage_(nullptr) {
    instance_ = this;
    // Get generator pointers from pipeline
    if (pipeline_) {
        fireGenerator_ = pipeline_->getFireGenerator();
        waterGenerator_ = pipeline_->getWaterGenerator();
        plasmaGenerator_ = pipeline_->getPlasmaGlobeGenerator();
        audioVisGenerator_ = pipeline_->getAudioVisGenerator();
        hueEffect_ = pipeline_->getHueRotationEffect();
    }
}

void SerialConsole::setBleNus(BleNus* nus) {
    bleNus_ = nus;
    // Tee output to both USB Serial and BLE NUS: BleNus is-a Print (a paced ring buffer)
    out_.setSecondary(nus);
    settings_.setOutput(&out_);
}

void SerialConsole::begin() {
    // Note: Serial.begin() should be called by main setup() before this
#if BLINKY_SERIAL_OUT
    // USB output goes through SerialOut's ring (#23): the loop never waits
    // on the host. It passes straight through until setup() starts it.
    out_.setPrimary(&SerialOut::instance());
#endif
    settings_.setOutput(&out_);  // Route settings output through our tee
    settings_.begin();
    registerSettings();

    out_.println(F("Serial console ready."));
}

void SerialConsole::registerSettings() {
    // Get direct pointers to the fire generator's params
    FireParams* fp = nullptr;
    if (fireGenerator_) {
        fp = &fireGenerator_->getParamsMutable();
    }

    // Register all settings by category
    registerFireSettings(fp);

    // Register Water generator settings (use mutable ref so changes apply directly)
    if (waterGenerator_) {
        registerWaterSettings(&waterGenerator_->getParamsMutable());
    }

    // Register Lightning generator settings (use mutable ref so changes apply directly)
    if (plasmaGenerator_) {
        registerPlasmaSettings(&plasmaGenerator_->getParamsMutable());
    }

    // Register Audio visualization generator settings
    if (audioVisGenerator_) {
        registerAudioVisSettings(&audioVisGenerator_->getParamsMutable());
    }

    // Register effect settings (HueRotation)
    registerEffectSettings();

    // Audio settings: the audio listener's values (AdaptiveMic, AudioTracker, its spectral
    // analysis), so their writes go through its settings mailbox (core/audio/SettingsMailbox:
    // applied at its frame boundary; inline, right away).
    settings_.setListenerPort(&kListenerSettingsPort);
    settings_.beginListenerOwned();
    registerAudioSettings();
    // (registerTransientSettings/registerDetectionSettings/registerEnsembleSettings removed v67)
    // (registerRhythmSettings removed v74 — replaced by AudioTracker)
    registerTrackerSettings();
    settings_.endListenerOwned();
}

// === FIRE SETTINGS (Particle-based) ===
void SerialConsole::registerFireSettings(FireParams* fp) {
    if (!fp) return;

    // Spawn behavior
    settings_.registerFloat("basespawnchance", &fp->baseSpawnChance, "fire",
        "Ambient spawn density (x crossDim -> sparks/frame)", 0.0f, 0.5f, onParamChanged);
    settings_.registerFloat("audiospawnboost", &fp->audioSpawnBoost, "fire",
        "Extra spawn density at peak energy (x crossDim -> sparks/frame)", 0.0f, 0.5f, onParamChanged);
    settings_.registerFloat("burstsparks", &fp->burstSparks, "fire",
        "Burst sparks (x crossDim -> count)", 0.1f, 2.0f, onParamChanged);

    // Physics
    settings_.registerFloat("windvariation", &fp->windVariation, "fire",
        "Wind variation (x crossDim -> LEDs/sec)", 0.0f, 10.0f, onParamChanged);
    settings_.registerFloat("drag", &fp->drag, "fire",
        "Drag coefficient", 0.0f, 1.0f, onParamChanged);

    // Spark appearance
    settings_.registerFloat("sparkvelmin", &fp->sparkVelocityMin, "fire",
        "Min velocity (x traversalDim -> LEDs/sec)", 0.0f, 2.0f, onParamChanged);
    settings_.registerFloat("sparkvelmax", &fp->sparkVelocityMax, "fire",
        "Max velocity (x traversalDim -> LEDs/sec)", 0.0f, 2.0f, onParamChanged);
    settings_.registerFloat("sparkspread", &fp->sparkSpread, "fire",
        "Spread (x crossDim -> LEDs/sec)", 0.0f, 5.0f, onParamChanged);

    // Lifecycle
    settings_.registerUint8("defaultlifespan", &fp->defaultLifespan, "fire",
        "Default particle lifespan (centiseconds, 100=1s)", 1, 255, onParamChanged);
    settings_.registerUint8("intensitymin", &fp->intensityMin, "fire",
        "Minimum spawn intensity", 0, 255, onParamChanged);
    settings_.registerUint8("intensitymax", &fp->intensityMax, "fire",
        "Maximum spawn intensity", 0, 255, onParamChanged);

    // Audio reactivity
    settings_.registerFloat("organictransmin", &fp->organicTransientMin, "fire",
        "Min transient to trigger burst (legacy)", 0.0f, 1.0f, onParamChanged);

    // b199 event-driven burst params — all runtime-tunable so no rebuild loop
    settings_.registerFloat("burstthreshold", &fp->burstThreshold, "fire",
        "audio.pulse threshold to fire a burst (lower=more frequent)", 0.05f, 1.0f, onParamChanged);
    settings_.registerFloat("burstvelmult", &fp->burstVelMult, "fire",
        "Burst-particle velocity multiplier vs base", 0.5f, 12.0f, onParamChanged);
    settings_.registerFloat("burstlifemult", &fp->burstLifeMult, "fire",
        "Burst-particle lifespan multiplier vs base (lower=quicker fade)", 0.05f, 3.0f, onParamChanged);
    settings_.registerFloat("burstsizebase", &fp->burstSizeBase, "fire",
        "Burst size base (x crossDim particles)", 0.0f, 20.0f, onParamChanged);
    settings_.registerFloat("burstsizegain", &fp->burstSizeGain, "fire",
        "Burst size gain (x crossDim x strength)", 0.0f, 30.0f, onParamChanged);
    settings_.registerFloat("audiobright", &fp->audioBrightAmount, "fire",
        "How much brightness tracks audio amplitude (0=constant, 1=fully amplitude-driven).", 0.0f, 1.0f, onParamChanged);

    // b202 heightmap-flame params (the actual smolder/launch behavior)
    settings_.registerFloat("smolderheight", &fp->smolderHeight, "fire",
        "Idle flame height (fraction of tube). Default 0.15 = 15% smolder.", 0.0f, 0.5f, onParamChanged);
    settings_.registerFloat("maxflameheight", &fp->maxFlameHeight, "fire",
        "Hard cap on peak flame height (fraction of tube). Default 0.50.", 0.1f, 1.0f, onParamChanged);
    settings_.registerFloat("audioheightboost", &fp->audioHeightBoost, "fire",
        "Max additional height from audio impulse (fraction of tube). Default 0.30.", 0.0f, 0.8f, onParamChanged);
    settings_.registerFloat("noiseamplitude", &fp->noiseAmplitude, "fire",
        "Noise variation in smolder shape (0=flat, 1=full smolderHeight wiggle). Default 0.50.", 0.0f, 1.0f, onParamChanged);
    settings_.registerFloat("noisespatialscale", &fp->noiseSpatialScale, "fire",
        "Noise spatial frequency (low=wide patterns, high=tight). Default 0.30.", 0.05f, 2.0f, onParamChanged);
    settings_.registerFloat("noisebasespeed", &fp->noiseBaseSpeed, "fire",
        "Base noise animation speed when quiet. Default 0.8.", 0.05f, 5.0f, onParamChanged);
    settings_.registerFloat("noiseaudiospeedmult", &fp->noiseAudioSpeedMult, "fire",
        "How much louder audio speeds up the noise. Default 3.0.", 0.0f, 10.0f, onParamChanged);

    // Global particle velocity cap (declared in particles/Particle.h)
    settings_.registerFloat("maxvel", &MAX_PARTICLE_VELOCITY, "fire",
        "Global particle velocity cap (LEDs/sec) — was hardcoded 50, raised to 400", 10.0f, 2000.0f, onParamChanged);

    // Thermal physics
    settings_.registerFloat("thermalforce", &fp->thermalForce, "fire",
        "Thermal buoyancy (x traversalDim -> LEDs/sec^2)", 0.0f, 10.0f, onParamChanged);

    // Fluid dynamics heat grid
    settings_.registerFloat("gridcoolrate", &fp->gridCoolRate, "fire",
        "Heat grid decay per frame (0=instant, 0.99=persistent)", 0.0f, 0.99f, onParamChanged);
    settings_.registerFloat("buoyancycoupling", &fp->buoyancyCoupling, "fire",
        "Grid heat -> upward force multiplier", 0.0f, 5.0f, onParamChanged);
    settings_.registerFloat("pressurecoupling", &fp->pressureCoupling, "fire",
        "Lateral heat gradient -> clustering force", 0.0f, 3.0f, onParamChanged);
}

// === AUDIO SETTINGS ===
// Window/Range normalization: peak/valley tracking adapts to signal
void SerialConsole::registerAudioSettings() {
    if (!mic_) return;

    settings_.registerFloat("peaktau", &mic_->peakTau, "audio",
        "Peak adaptation speed (s)", 0.5f, 10.0f);
    settings_.registerFloat("releasetau", &mic_->releaseTau, "audio",
        "Peak release speed (s)", 1.0f, 30.0f);
}

// (registerTransientSettings/registerDetectionSettings/registerEnsembleSettings removed v67 — BandFlux pipeline removed)

// === TRACKER SETTINGS (AudioTracker — ACF+PLP, v80) ===
void SerialConsole::registerTrackerSettings() {
    if (!audioCtrl_) return;

    // Diagnostic: saturate-all-audio multiplier (default 1.0 = no change).
    // `set audio_amp 100` clamps every AudioControl signal to its max so
    // the visual chain shows fully-saturated response on any input —
    // distinguishes wiring bugs from "too subtle to see" tuning issues.
    settings_.registerFloat("audio_amp", &audioCtrl_->audioAmp, "tracker",
        "Diagnostic: scale all audio control signals (1.0=normal, 100=saturate, 0=mute)",
        0.0f, 1000.0f, onParamChanged);

    // Tempo range
    settings_.registerFloat("bpmmin", &audioCtrl_->bpmMin, "tracker",
        "Minimum detectable BPM", 10.0f, 119.0f, onParamChanged);
    settings_.registerFloat("bpmmax", &audioCtrl_->bpmMax, "tracker",
        "Maximum detectable BPM", 120.0f, 240.0f, onParamChanged);
    // (rayleighBpm + combFeedback removed v80 — comb filter bank removed)

    // PLP pattern-learned pulse
    settings_.registerFloat("plpconfalpha", &audioCtrl_->plpConfAlpha, "tracker",
        "PLP confidence EMA smoothing rate", 0.01f, 0.5f, onParamChanged);
    settings_.registerFloat("plpnovgain", &audioCtrl_->plpNovGain, "tracker",
        "PLP pattern novelty scaling", 0.1f, 5.0f, onParamChanged);
    settings_.registerFloat("plpsigfloor", &audioCtrl_->plpSignalFloor, "tracker",
        "Mic level for full PLP confidence", 0.01f, 0.5f, onParamChanged);
    settings_.registerFloat("plpvarsens", &audioCtrl_->plpVarianceSens, "tracker",
        "Epoch-fold variance suppression (higher=more aggressive)", 0.0f, 50.0f, onParamChanged);
    settings_.registerFloat("plpdecay", &audioCtrl_->plpDecayRate, "tracker",
        "Epoch-fold recency decay rate (0.3=1.2s half-life at 120bpm)", 0.05f, 1.0f, onParamChanged);
    settings_.registerBool("beatgatetrust", &audioCtrl_->beatGateTrust, "tracker",
        "Beat-synced effects gate on the trust Q, not rhythmStrength (plan 4a; runtime only)");
    settings_.registerBool("plpfoldfrac", &audioCtrl_->plpFoldFractional, "tracker",
        "Fold accent + pattern at the fractional period (plan 4g; 0 = integer, the old fold)");
    settings_.registerUint8("plvariant", &audioCtrl_->patternLockVariant, "tracker",
        "Pattern lock signal's predicted hits (plan 4.27; its lock gates votememory 1): 0 K, 1 K_freeze, 2 K_hold, 3 K_snare, 4 K_soft, 5 K_gate, 6 K_mem, 7 K_q",
        0, PatternLockSignal::VARIANTS - 1);
    settings_.registerUint8("plmembias", &audioCtrl_->patternLockMemBias, "tracker",
        "K_mem's bias b: memory weights max(H, 1e-3)^-b (plan 5.3; reported only; 0 = equal weights)",
        0, PatternLockSignal::MEM_BIAS_MAX);
    settings_.registerBool("barcycle", &audioCtrl_->barCycle, "tracker",
        "Part C Design 1: bar-cycle filter picks K_soft's cycle (reported only; runtime only, off by default)");
    settings_.registerBool("plfill", &audioCtrl_->patternLockFill, "tracker",
        "Pattern lock: fill its gaps from hits repeated a bar apart with a high score (plan 5.3m; runtime only, off by default)");
    settings_.registerBool("plshare", &audioCtrl_->patternLockShare, "tracker",
        "Pattern lock: K_soft's beats share their evidence round the bar (plan 5.3n; runtime only, off by default)");
    settings_.registerBool("longcycle", &audioCtrl_->longCycle, "tracker",
        "Tempo: each input's own strongest repeat above the beat range is a candidate (plan 5.3n; runtime only, off by default)");
    settings_.registerUint8("tatumperiod", &audioCtrl_->tatumPeriod, "tracker",
        "H2, the hi-hat grid as period evidence (plan 5.3h; runtime only): 0 off, 1 the candidates' beat in the tatum's family, 2 the whole period",
        0, TatumPeriod::MODES - 1);
    settings_.registerBool("plshadow", &audioCtrl_->patternLockShadow, "tracker",
        "Pattern lock shadow record (plan Part C; reported only): every expert's mask and the lock's events per cycle, stream pls");

    // Rhythm activation
    settings_.registerFloat("activationthreshold", &audioCtrl_->activationThreshold, "tracker",
        "Minimum periodicity to activate rhythm mode", 0.0f, 1.0f, onParamChanged);
    // Tempo smoothing
    settings_.registerFloat("temposmooth", &audioCtrl_->tempoSmoothing, "tracker",
        "BPM EMA smoothing factor (higher=slower)", 0.5f, 0.99f, onParamChanged);

    // (Phase-aware onset confidence modulation removed v78 — replaced by PLP)

    // NN profiling
    settings_.registerBool("nnprofile", &audioCtrl_->nnProfile, "tracker",
        "Enable NN inference profiling output");

    // === Newly exposed tuning constants (v74) ===
    // Spectral flux contrast
    settings_.registerFloat("odfcontrast", &audioCtrl_->odfContrast, "tracker",
        "Spectral flux contrast exponent (power-law sharpening)", 0.1f, 4.0f, onParamChanged);

    // Pulse detection

    // Pulse detection tuning
    settings_.registerFloat("pulseonsetfloor", &audioCtrl_->pulseOnsetFloor, "tracker",
        "NN activation threshold for peak-picking", 0.0f, 1.0f, onParamChanged);
    settings_.registerFloat("fluxpeak", &audioCtrl_->fluxPeakWeight, "tracker",
        "Spectral-flux picker delta above the SuperFlux moving average, as a share of its recent peak", 0.0f, 1.0f,
        onParamChanged);

    // Shared onset gates (AudioTracker::pickOnset, both detectors). Runtime
    // only: not persisted, so a test setting is gone after a reboot.
    settings_.registerFloat("onsetpatternbias", &audioCtrl_->onsetPatternBias, "tracker",
        "Onset rhythm-pattern bias: max threshold boost off-pattern (0=off)", 0.0f, 2.0f);
    // 4e, the onset verifier as a vote (VerifierVote.h, coupled-rhythm plan 5.3g). Runtime only.
    settings_.registerUint8("verifiervote", &audioCtrl_->verifierVote, "tracker",
        "Onset verifier vote (plan 5.3g): 0 off, 1 wait (hold each scored pick 32 ms, drop pHit < 0.1), 2 early",
        0, VerifierVote::MODES - 1);
    settings_.registerUint8("votememory", &audioCtrl_->voteMemory, "tracker",
        "Onset vote's memory of the bars before (plan 5.3g): 0 off, 1 while the pattern lock is locked, 2 always",
        0, VoteMemory::MODES - 1);
    // Online peak picker windows (Boeck 2012; AudioTracker.h). Runtime only.
    settings_.registerUint8("onsetmaxframes", &audioCtrl_->onsetMaxFrames, "tracker",
        "Onset picker: peak must be the max of this many previous frames (W1)", 0,
        AudioTracker::PICKER_WINDOW_MAX_FRAMES);
    settings_.registerUint8("onsetmingap", &audioCtrl_->onsetMinGapFrames, "tracker",
        "Onset picker: minimum frames between onsets (W5)", 0, 30);
    settings_.registerFloat("pulsedecay", &audioCtrl_->pulseDecayMs, "tracker",
        "Pulse envelope decay time constant after each onset (ms)", 30.0f, 600.0f);
    settings_.registerUint8("fluxavgframes", &audioCtrl_->fluxAverageFrames, "tracker",
        "Spectral-flux picker: moving-average frames before the peak (W3)", 0,
        AudioTracker::PICKER_WINDOW_MAX_FRAMES);

    // (Percival ACF harmonic enhancement removed v80 — percival2/percival4)

    settings_.registerFloat("odfpkdecay", &audioCtrl_->odfPeakHoldDecay, "tracker",
        "ODF peak-hold decay rate", 0.5f, 0.99f, onParamChanged);

    // Energy synthesis
    settings_.registerFloat("emicweight", &audioCtrl_->energyMicWeight, "tracker",
        "Energy: mic level weight", 0.0f, 1.0f, onParamChanged);
    settings_.registerFloat("emelweight", &audioCtrl_->energyMelWeight, "tracker",
        "Energy: bass mel weight", 0.0f, 1.0f, onParamChanged);
    settings_.registerFloat("eodfweight", &audioCtrl_->energyOdfWeight, "tracker",
        "Energy: ODF peak-hold weight", 0.0f, 1.0f, onParamChanged);
    // Spectral flux band weights (on SharedSpectralAnalysis, accessed via tracker)
    settings_.registerFloat("bassflux", &audioCtrl_->getSpectral().bassFluxWeight, "tracker",
        "Spectral flux: bass band weight (62-375Hz)", 0.0f, 1.0f, onParamChanged);
    settings_.registerFloat("midflux", &audioCtrl_->getSpectral().midFluxWeight, "tracker",
        "Spectral flux: mid band weight (437-2000Hz)", 0.0f, 1.0f, onParamChanged);
    settings_.registerFloat("highflux", &audioCtrl_->getSpectral().highFluxWeight, "tracker",
        "Spectral flux: high band weight (2-8kHz)", 0.0f, 1.0f, onParamChanged);

    // Pattern slot cache (v82)
    settings_.registerFloat("slotswitchthresh", &audioCtrl_->slotSwitchThreshold, "slots",
        "Cosine similarity threshold to recall cached slot", 0.50f, 0.95f, onParamChanged);
    settings_.registerFloat("slotnewthresh", &audioCtrl_->slotNewThreshold, "slots",
        "Below this similarity: allocate new slot", 0.20f, 0.60f, onParamChanged);
    settings_.registerFloat("slotupdaterate", &audioCtrl_->slotUpdateRate, "slots",
        "EMA rate for reinforcing active slot", 0.05f, 0.40f, onParamChanged);
    settings_.registerFloat("slotsaveconf", &audioCtrl_->slotSaveMinConf, "slots",
        "Min PLP confidence to save/update slots", 0.20f, 0.80f, onParamChanged);
    settings_.registerFloat("slotseedblend", &audioCtrl_->slotSeedBlend, "slots",
        "Blend ratio when seeding from cached slot", 0.30f, 0.95f, onParamChanged);
}

// (registerRhythmSettings removed v74 — ~250 lines of CBSS/Bayesian settings. See git history.)

void SerialConsole::update() {
    // Handle incoming commands
    if (Serial.available()) {
        // Buffer must accommodate full device config JSON (~550 bytes)
        static char buf[768];
        size_t len = Serial.readBytesUntil('\n', buf, sizeof(buf) - 1);
        // Explicit bounds check for safety
        if (len >= sizeof(buf)) {
            len = sizeof(buf) - 1;
        }
        buf[len] = '\0';
        // Trim CR/LF
        while (len > 0 && (buf[len-1] == '\r' || buf[len-1] == '\n')) {
            buf[--len] = '\0';
        }
        if (len > 0) {
            handleCommand(buf);
        }
    }

    // JSON streaming for web app
    streamTick();
}

void SerialConsole::handleCommand(const char* cmd) {
    // (handleEnsembleCommand dispatch removed v67 — BandFlux pipeline removed)

    // Check for beat tracking commands
    if (handleBeatTrackingCommand(cmd)) {
        return;
    }

    // Try settings registry (handles set/get/show/list/categories/settings)
    if (settings_.handleCommand(cmd)) {
        // Sync effect settings to actual effect after any settings change
        syncEffectSettings();
        // Warn about dangerous parameter interactions

        return;
    }

    // Then try special commands (JSON API, config management)
    if (handleSpecialCommand(cmd)) {
        return;
    }

    out_.println(F("Unknown command. Try 'settings' for help."));
}

bool SerialConsole::handleSpecialCommand(const char* cmd) {
    // Assert error counter
    if (strcmp(cmd, "show errors") == 0) {
        out_.print(F("{\"assertFails\":"));
        out_.print(BlinkyAssert::failCount);
        out_.println(F("}"));
        return true;
    }

#ifdef BLINKY_PLATFORM_ESP32S3
    // The last panic's record, from the core dump partition (the core writes one on every
    // panic, task and interrupt watchdogs included: CONFIG_ESP_COREDUMP_ENABLE_TO_FLASH,
    // ELF). It survives later boots and app flashes (blinky-server's esptool path writes
    // only the image, which ends before the partition), until the next panic replaces it.
    // json info resetReason folds the watchdogs into one bit; this says which and where.
    if (strcmp(cmd, "crash") == 0) {
        printCrashJson();
        return true;
    }
#endif

    // Dispatch to specialized handlers (order matters for prefix matching)
    // NOTE: handleBeatTrackingCommand is called BEFORE settings registry
    // in handleCommand() to avoid "set" conflicts
    if (handleJsonCommand(cmd)) return true;
    if (audioListener().handleCommand(cmd, out_)) return true;  // json listener, listener burn
    if (HitLayer::handleCommand(cmd, out_)) return true;        // hitlayer [0-100] (frame clock)
    if (handleSceneCommand(cmd)) return true;
    if (handleGeneratorCommand(cmd)) return true;
    if (handleEffectCommand(cmd)) return true;
    if (handleBatteryCommand(cmd)) return true;
    if (handleRecordCommand(cmd)) return true;   // Phone record mode (BLE)
    if (handleStreamCommand(cmd)) return true;
    if (handleTestCommand(cmd)) return true;   // testpattern (camera calibration)
    if (handleLedsCommand(cmd)) return true;   // leds (test box brightness override)
    if (handleAudioStatusCommand(cmd)) return true;
    if (handleModeCommand(cmd)) return true;
    if (handleConfigCommand(cmd)) return true;
    if (handleDeviceConfigCommand(cmd)) return true;  // Device config commands (v28+)
    if (handleLogCommand(cmd)) return true;
    if (handleDebugCommand(cmd)) return true;     // Debug channel commands
    if (handleFakeAudioCommand(cmd)) return true; // Fake audio for visual debug
    if (handleBleCommand(cmd)) return true;       // BLE diagnostics
    if (handleWifiCommand(cmd)) return true;      // Refuses: Wi-Fi is off
    if (handleOtaCommand(cmd)) return true;       // QSPI staged OTA
    return false;
}

#ifdef BLINKY_PLATFORM_ESP32S3
static void printJsonString(Print& out, const char* s) {
    // Quote and backslash as hex, not char literals: tools/validate_syntax.py strips
    // string literals before char literals, so a quote char literal unbalances its count.
    out.print(F("\""));
    for (; *s; s++) {
        const unsigned char c = static_cast<unsigned char>(*s);
        if (c == 0x22 || c == 0x5C) {  // quote, backslash: escaped
            out.print(F("\\"));
            out.print(static_cast<char>(c));
        } else if (c < 0x20) {
            out.print(F(" "));  // control characters (the reason's newlines) as spaces
        } else {
            out.print(static_cast<char>(c));
        }
    }
    out.print(F("\""));
}

static void printHex32(Print& out, uint32_t v) {
    char buf[16];  // "0x%08lx" with its quotes: 12 characters and the NUL
    snprintf(buf, sizeof(buf), "\"0x%08lx\"", static_cast<unsigned long>(v));
    out.print(buf);
}

void SerialConsole::printCrashJson() {
    // This boot's esp_reset_reason() as is (esp_reset_reason_t: 4 panic, 5 interrupt
    // watchdog, 6 task watchdog, 7 other watchdog, 3 software, 11 USB, 1 power-on).
    out_.print(F("{\"espResetReason\":"));
    out_.print(static_cast<int>(esp_reset_reason()));
    const esp_err_t chk = esp_core_dump_image_check();
    out_.print(F(",\"dump\":"));
    if (chk == ESP_ERR_NOT_FOUND) {
        out_.println(F("\"none\"}"));
        return;
    }
    if (chk != ESP_OK) {
        out_.print(F("\"invalid\",\"err\":"));
        out_.print(static_cast<int>(chk));
        out_.println('}');
        return;
    }
    out_.print(F("\"ok\""));
    // Static: ~300 bytes kept off the loop task's stack. Only the loop runs commands.
    static char reason[200];
    if (esp_core_dump_get_panic_reason(reason, sizeof(reason)) == ESP_OK) {
        reason[sizeof(reason) - 1] = '\0';
        out_.print(F(",\"reason\":"));
        printJsonString(out_, reason);
    }
    static esp_core_dump_summary_t sum;
    const esp_err_t err = esp_core_dump_get_summary(&sum);
    if (err != ESP_OK) {
        out_.print(F(",\"summaryErr\":"));
        out_.print(static_cast<int>(err));
        out_.println('}');
        return;
    }
    sum.exc_task[sizeof(sum.exc_task) - 1] = '\0';
    sum.app_elf_sha256[sizeof(sum.app_elf_sha256) - 1] = '\0';
    out_.print(F(",\"task\":"));
    printJsonString(out_, sum.exc_task);
    out_.print(F(",\"pc\":"));
    printHex32(out_, sum.exc_pc);
    out_.print(F(",\"cause\":"));
    out_.print(sum.ex_info.exc_cause);
    out_.print(F(",\"vaddr\":"));
    printHex32(out_, sum.ex_info.exc_vaddr);
    out_.print(F(",\"bt\":["));
    const uint32_t depth = sum.exc_bt_info.depth < 16 ? sum.exc_bt_info.depth : 16;
    for (uint32_t i = 0; i < depth; i++) {
        if (i) out_.print(',');
        printHex32(out_, sum.exc_bt_info.bt[i]);
    }
    out_.print(F("],\"btCorrupted\":"));
    out_.print(sum.exc_bt_info.corrupted ? F("true") : F("false"));
    // The crashed build's ELF SHA-256 prefix: which build's ELF decodes pc and bt.
    out_.print(F(",\"elfSha\":"));
    printJsonString(out_, reinterpret_cast<const char*>(sum.app_elf_sha256));
    out_.println('}');
}
#endif

// === JSON API COMMANDS (for web app) ===
bool SerialConsole::handleJsonCommand(const char* cmd) {
    // Handle "json settings" or "json settings <category>"
    if (strncmp(cmd, "json settings", 13) == 0) {
        const char* category = cmd + 13;
        while (*category == ' ') category++;  // Skip whitespace

        if (*category == '\0') {
            settings_.printSettingsJson();    // All settings
        } else {
            settings_.printSettingsCategoryJson(category);  // Category only
        }
        return true;
    }

    // The render loop's frame interval in us over the last 5 s window (core/diag/FrameTiming).
    if (strcmp(cmd, "json frametime") == 0) {
        FrameTiming::printJson(out_);
        return true;
    }

    if (strcmp(cmd, "json info") == 0) {
        DeviceInfo::Sources src;
        src.config = configStorage_;
        src.pipeline = pipeline_;
        src.audio = audioCtrl_;
        src.nus = bleNus_;
#ifdef BLINKY_PLATFORM_NRF52840
        src.recordTask = recordStream_ ? recordStream_->senderTask() : nullptr;
#endif
        src.resetReason = resetReason_;
        src.lastFault = platform::FaultCapture::last();
        DeviceInfo::printJson(out_, src);
        return true;
    }

    if (strcmp(cmd, "json state") == 0) {
        if (!pipeline_) {
            out_.println(F("{\"error\":\"Pipeline not available\"}"));
            return true;
        }
        out_.print(F("{\"generator\":\""));
        out_.print(pipeline_->getGeneratorName());
        out_.print(F("\",\"effect\":\""));
        out_.print(pipeline_->getEffectName());
        out_.print(F("\",\"generators\":["));
        for (int i = 0; i < RenderPipeline::NUM_GENERATORS; i++) {
            if (i > 0) out_.print(',');
            out_.print('"');
            out_.print(RenderPipeline::getGeneratorNameByIndex(i));
            out_.print('"');
        }
        out_.print(F("],\"effects\":["));
        for (int i = 0; i < RenderPipeline::NUM_EFFECTS; i++) {
            if (i > 0) out_.print(',');
            out_.print('"');
            out_.print(RenderPipeline::getEffectNameByIndex(i));
            out_.print('"');
        }
        out_.println(F("]}"));
        return true;
    }

    return false;
}

// === BATTERY COMMANDS ===
bool SerialConsole::handleBatteryCommand(const char* cmd) {
    if (strcmp(cmd, "battery debug") == 0 || strcmp(cmd, "batt debug") == 0) {
        if (battery_) {
            out_.println(F("=== Battery Debug Info ==="));
            out_.print(F("Connected: "));
            out_.println(battery_->isBatteryConnected() ? F("Yes") : F("No"));
            out_.print(F("Voltage: "));
            out_.print(battery_->getVoltage(), 3);
            out_.println(F("V"));
            out_.print(F("Percent: "));
            out_.print(battery_->getPercent());
            out_.println(F("%"));
            out_.print(F("Charging: "));
            out_.println(battery_->isCharging() ? F("Yes") : F("No"));
            out_.println(F("(Use 'battery raw' for detailed ADC values)"));
        } else {
            out_.println(F("Battery monitor not available"));
        }
        return true;
    }

    if (strcmp(cmd, "battery") == 0 || strcmp(cmd, "batt") == 0) {
        if (battery_) {
            float voltage = battery_->getVoltage();
            uint8_t percent = battery_->getPercent();
            bool charging = battery_->isCharging();
            bool connected = battery_->isBatteryConnected();

            out_.print(F("{\"battery\":{"));
            out_.print(F("\"voltage\":"));
            out_.print(voltage, 2);
            out_.print(F(",\"percent\":"));
            out_.print(percent);
            out_.print(F(",\"charging\":"));
            out_.print(charging ? F("true") : F("false"));
            out_.print(F(",\"connected\":"));
            out_.print(connected ? F("true") : F("false"));
            out_.println(F("}}"));
        } else {
            out_.println(F("{\"error\":\"Battery monitor not available\"}"));
        }
        return true;
    }

    return false;
}

// === RECORD COMMANDS (phone record mode, docs/PHONE_RECORD_MODE_PLAN.md) ===
bool SerialConsole::handleRecordCommand(const char* cmd) {
    if (strncmp(cmd, "record", 6) != 0 || (cmd[6] != '\0' && cmd[6] != ' ')) return false;
    const char* arg = cmd + 6;
    while (*arg == ' ') arg++;

#ifdef BLINKY_PLATFORM_NRF52840
    if (!recordStream_) {
        out_.println(F("{\"error\":\"record mode not initialized\"}"));
        return true;
    }
    if (strcmp(arg, "start") == 0 || strcmp(arg, "start mel") == 0) {
        bool withMel = (strcmp(arg, "start mel") == 0);
        // JSON streams share the BLE link with record packets and would eat
        // the audio budget — turn them off for the session, and say so.
        if (streamEnabled_ || streamNN_ || streamPcm_) {
            streamEnabled_ = false;
            streamNN_ = false;
            streamPcm_ = false;
            out_.println(F("{\"info\":\"stream disabled for record session\"}"));
        }
        recordStream_->start(withMel, out_);
        return true;
    }
    if (strcmp(arg, "stop") == 0) {
        recordStream_->stop(out_);
        return true;
    }
    if (strcmp(arg, "status") == 0 || *arg == '\0') {
        recordStream_->printStatus(out_);
        return true;
    }
    out_.println(F("{\"error\":\"usage: record start [mel] | record stop | record status\"}"));
#else
    out_.println(F("{\"error\":\"record mode is nRF52840-only\"}"));
#endif
    return true;
}

// === STREAM COMMANDS ===
bool SerialConsole::handleStreamCommand(const char* cmd) {
#ifdef BLINKY_PLATFORM_NRF52840
    // Refuse JSON streaming during a record session (shares the BLE link).
    if (strncmp(cmd, "stream", 6) == 0 && strcmp(cmd, "stream off") != 0 &&
        recordStream_ && recordStream_->isActive()) {
        out_.println(F("{\"error\":\"stream unavailable while recording (record stop first)\"}"));
        return true;
    }
#endif
    if (strcmp(cmd, "stream on") == 0) {
        streamEnabled_ = true;
        streamPcm_ = false;
        plRecordSent_ = false;
        out_.println(F("OK"));
        return true;
    }

    if (strcmp(cmd, "stream off") == 0) {
        streamEnabled_ = false;
        streamNN_ = false;
        streamPcm_ = false;
        out_.println(F("OK"));
        return true;
    }

    if (strcmp(cmd, "stream debug") == 0) {
        streamEnabled_ = true;
        plRecordSent_ = false;
        streamDebug_ = true;
        streamPcm_ = false;
        out_.println(F("OK debug"));
        return true;
    }

    if (strcmp(cmd, "stream normal") == 0) {
        streamDebug_ = false;
        streamFast_ = false;
        streamNN_ = false;
        streamPcm_ = false;
        out_.println(F("OK normal"));
        return true;
    }

    if (strcmp(cmd, "stream nn") == 0) {
        streamEnabled_ = false;  // Disable timer-based stream to avoid TX overflow
        // Only a fresh start emits unconditionally (skip = 0). Re-sending
        // `stream nn` while it's on must not re-emit the last frame: replay
        // treats a repeated fc as a fatal counter reset.
        // (core/audio/AudioListener::nnLine: the first line after a fresh start has skip = 0.)
        streamNN_ = true;        // one NN line per listener step with a new frame
        streamFast_ = false;
        streamPcm_ = false;
        out_.println(F("OK nn"));
        return true;
    }

    // The mic's raw samples (inputs/PcmStream.h), alone: about 45 kB/s.
    if (strcmp(cmd, "stream pcm") == 0) {
        streamEnabled_ = false;
        streamNN_ = false;
        streamFast_ = false;
        streamPcm_ = true;
        out_.println(F("OK pcm"));
        return true;
    }

    if (strcmp(cmd, "stream fast") == 0) {
        streamEnabled_ = true;
        plRecordSent_ = false;
        streamFast_ = true;
        streamPcm_ = false;
        out_.println(F("OK fast"));
        return true;
    }

    return false;
}

// === TEST MODE COMMANDS ===
// Parse a whole decimal token into [lo, hi]; false (nothing written) otherwise.
static bool parseIntToken(const char* tok, long lo, long hi, long& out) {
    if (!tok || !*tok) return false;
    char* end;
    long v = strtol(tok, &end, 10);
    if (*end != '\0' || v < lo || v > hi) return false;
    out = v;
    return true;
}

// "testpattern ...": camera calibration patterns for the test box (render/TestPattern.h).
// Runtime only, never saved; "testpattern off" or a reboot returns to the generator.
bool SerialConsole::handleTestCommand(const char* cmd) {
    if (strncmp(cmd, "testpattern", 11) != 0) return false;
    if (cmd[11] != ' ' && cmd[11] != '\0') return false;
    static const char USAGE[] =
        "Usage: testpattern off | solid R G B | pixel X Y R G B"
        " | flash R G B ON_MS PERIOD_MS COUNT | status [FROM]";
    if (!pipeline_ || !pipeline_->getPixelMatrix()) {
        out_.println(F("ERROR: testpattern unavailable (no render pipeline)"));
        return true;
    }
    TestPattern& tp = pipeline_->testPattern();
    const PixelMatrix& m = *pipeline_->getPixelMatrix();

    char buf[80];
    const char* args = cmd[11] ? cmd + 12 : "";
    if (strlen(args) >= sizeof(buf)) {  // never parse a truncated command
        out_.println(F("ERROR: testpattern arguments too long"));
        return true;
    }
    strncpy(buf, args, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = '\0';
    char* tok[8] = {nullptr};
    int n = 0;
    char* p = buf;
    while (*p && n < 8) {
        while (*p == ' ') p++;
        if (!*p) break;
        tok[n++] = p;
        while (*p && *p != ' ') p++;
        if (*p) { *p = '\0'; p++; }
    }
    while (*p == ' ') p++;
    if (*p) n = 9;  // more than 8 tokens: refused as a usage error below
    if (n == 0) {
        out_.println(USAGE);
        return true;
    }

    long v[7];
    if (strcmp(tok[0], "off") == 0 && n == 1) {
        tp.off();
        out_.println(F("OK testpattern off"));
        return true;
    }
    if (strcmp(tok[0], "status") == 0 && (n == 1 || n == 2)) {
        // `status FROM`: the edges from index FROM, at most kEdgePage of them (with "from" and "recorded" to page
        // on). A whole 256-flash train is about 4.7 KB, past the BLE console's 4 KB TX ring, which a synchronous
        // reply overflows; a page fits it. `status` alone prints every edge (USB).
        static constexpr int kEdgePage = 128;
        long from = 0;
        if (n == 2 && !parseIntToken(tok[1], 0, TestPattern::MAX_FLASHES, from)) {
            out_.print(F("ERROR: status FROM: 0-"));
            out_.println(TestPattern::MAX_FLASHES);
            return true;
        }
        out_.print(F("{\"mode\":\""));
        out_.print(TestPattern::modeName(tp.mode()));
        out_.print(F("\",\"done\":"));
        out_.print(tp.done() ? F("true") : F("false"));
        out_.print(F(",\"millis\":"));
        out_.print(millis());
        // The LEDs latch the frame after its DMA: 24 bits at 800 kHz per pixel. With ledPin2
        // the pixels split evenly across two strands sent at the same time.
        if (!configStorage_ || !configStorage_->isDeviceConfigValid()) {
            out_.println(F(",\"error\":\"no device config: strand count unknown\"}"));
            return true;
        }
        const int strands = configStorage_->getDeviceConfig().ledPin2 != 0 ? 2 : 1;
        const int perStrand = (m.getTotalPixels() + strands - 1) / strands;
        out_.print(F(",\"pixels\":"));
        out_.print(m.getTotalPixels());
        out_.print(F(",\"strands\":"));
        out_.print(strands);
        out_.print(F(",\"usPerPixel\":30,\"latchUs\":"));
        out_.print(perStrand * 30);
        int end = tp.recorded();
        if (n == 2) {
            if (end > from + kEdgePage) end = static_cast<int>(from) + kEdgePage;
            out_.print(F(",\"from\":"));
            out_.print(from);
            out_.print(F(",\"recorded\":"));
            out_.print(tp.recorded());
        }
        out_.print(F(",\"edges\":["));
        for (int i = static_cast<int>(from); i < end; i++) {
            if (i > from) out_.print(',');
            out_.print('[');
            out_.print(tp.edge(i).onMs);
            out_.print(',');
            out_.print(tp.edge(i).offMs);
            out_.print(']');
        }
        out_.println(F("]}"));
        return true;
    }
    if (strcmp(tok[0], "solid") == 0 && n == 4) {
        if (parseIntToken(tok[1], 0, 255, v[0]) && parseIntToken(tok[2], 0, 255, v[1]) &&
            parseIntToken(tok[3], 0, 255, v[2])) {
            tp.solid((uint8_t)v[0], (uint8_t)v[1], (uint8_t)v[2]);
            out_.println(F("OK testpattern solid"));
        } else {
            out_.println(F("ERROR: solid R G B, each 0-255"));
        }
        return true;
    }
    if (strcmp(tok[0], "pixel") == 0 && n == 6) {
        if (parseIntToken(tok[1], 0, m.getWidth() - 1, v[0]) &&
            parseIntToken(tok[2], 0, m.getHeight() - 1, v[1]) &&
            parseIntToken(tok[3], 0, 255, v[2]) && parseIntToken(tok[4], 0, 255, v[3]) &&
            parseIntToken(tok[5], 0, 255, v[4])) {
            tp.pixel((int)v[0], (int)v[1], (uint8_t)v[2], (uint8_t)v[3], (uint8_t)v[4]);
            out_.println(F("OK testpattern pixel"));
        } else {
            out_.print(F("ERROR: pixel X Y R G B: X 0-"));
            out_.print(m.getWidth() - 1);
            out_.print(F(", Y 0-"));
            out_.print(m.getHeight() - 1);
            out_.println(F(", colours 0-255"));
        }
        return true;
    }
    if (strcmp(tok[0], "flash") == 0 && n == 7) {
        bool ok = parseIntToken(tok[1], 0, 255, v[0]) && parseIntToken(tok[2], 0, 255, v[1]) &&
                  parseIntToken(tok[3], 0, 255, v[2]) && parseIntToken(tok[4], 1, 10000, v[3]) &&
                  parseIntToken(tok[5], 2, 20000, v[4]) &&
                  parseIntToken(tok[6], 1, TestPattern::MAX_FLASHES, v[5]);
        uint32_t now = millis();
        if (ok && tp.flash((uint8_t)v[0], (uint8_t)v[1], (uint8_t)v[2], (uint16_t)v[3],
                           (uint16_t)v[4], (int)v[5], now)) {
            out_.print(F("OK testpattern flash start="));
            out_.println(now);
        } else {
            out_.print(F("ERROR: flash R G B ON_MS PERIOD_MS COUNT: colours 0-255, PERIOD_MS >= ON_MS + "));
            out_.print(TestPattern::MIN_DARK_MS);
            out_.print(F(", COUNT 1-"));
            out_.println(TestPattern::MAX_FLASHES);
        }
        return true;
    }
    out_.println(USAGE);
    return true;
}

// "leds ...": the test box's runtime LED brightness override (render/LedBrightness.h).
// Runtime only, never saved; "leds config" or a reboot returns to the device config's
// brightness. Every reply is the status line, or an ERROR line.
bool SerialConsole::handleLedsCommand(const char* cmd) {
    if (strncmp(cmd, "leds", 4) != 0) return false;
    if (cmd[4] != ' ' && cmd[4] != '\0') return false;
    if (!pipeline_ || !pipeline_->ledBrightness().attached()) {
        out_.println(F("ERROR: leds unavailable (no render pipeline)"));
        return true;
    }
    if (!configStorage_ || !configStorage_->isDeviceConfigValid()) {
        out_.println(F("ERROR: leds unavailable (no device config)"));
        return true;
    }
    LedBrightness& lb = pipeline_->ledBrightness();
    const uint8_t configured = configStorage_->getDeviceConfig().brightness;
    const LedBrightness::Parsed p = LedBrightness::parse(cmd + 4);
    switch (p.action) {
        case LedBrightness::Action::STATUS:
            break;
        case LedBrightness::Action::SET:
            lb.set(p.value);
            break;
        case LedBrightness::Action::CONFIG:
            lb.config(configured);
            break;
        case LedBrightness::Action::INVALID:
            out_.print(F("ERROR: "));
            out_.println(LedBrightness::usage());
            return true;
    }
    out_.print(F("{\"brightness\":"));
    out_.print(lb.current());
    out_.print(F(",\"config\":"));
    out_.print(configured);
    out_.print(F(",\"override\":"));
    out_.print(lb.overridden() ? F("true") : F("false"));
    out_.println(F("}"));
    return true;
}

// === AUDIO CONTROLLER STATUS ===
bool SerialConsole::handleAudioStatusCommand(const char* cmd) {
#ifdef BLINKY_PLATFORM_ESP32S3
    if (strcmp(cmd, "mic raw") == 0) {
        // The PDM front end as read (before the software gain), since the last call:
        // DC offset (mean), level (RMS with and without DC), extremes. One JSON line.
        // The statistics belong to the task that polls the mic (the audio listener): taken at
        // its frame boundary, so the sums can't be read mid-update.
        Esp32PdmMic& pdm = DefaultHal::pdm();
        struct Take { Esp32PdmMic* pdm; Esp32PdmMic::RawStats s; } take = {&pdm, {}};
        if (!onListener([](void* p) { Take* t = static_cast<Take*>(p); t->s = t->pdm->takeRawStats(); }, &take)) {
            out_.println(F("{\"error\":\"audio listener did not answer (stalled?)\"}"));
            return true;
        }
        const Esp32PdmMic::RawStats& s = take.s;
        out_.print(F("{\"samples\":"));
        out_.print(s.samples);
        out_.print(F(",\"mean\":"));
        out_.print(s.mean, 1);
        out_.print(F(",\"rms\":"));
        out_.print(s.rms, 1);
        out_.print(F(",\"acRms\":"));
        out_.print(s.acRms, 1);
        out_.print(F(",\"min\":"));
        out_.print(s.min);
        out_.print(F(",\"max\":"));
        out_.print(s.max);
        out_.print(F(",\"gain\":"));
        out_.print(pdm.softwareGain(), 2);
        out_.print(F(",\"dmaOverflows\":"));
        out_.print(pdm.dmaOverflows());
        out_.print(F(",\"dmaSamplesLost\":"));
        out_.print(pdm.dmaSamplesLost());
        out_.println(F("}"));
        return true;
    }
#endif
    if (strcmp(cmd, "music") == 0 || strcmp(cmd, "rhythm") == 0 || strcmp(cmd, "audio") == 0) {
        if (audioCtrl_) {
            const AudioControl& audio = audioCtrl_->getControl();
            out_.println(F("=== Audio Controller Status ==="));
            out_.print(F("Rhythm Active: "));
            out_.println(audio.rhythmStrength > audioCtrl_->activationThreshold ? F("YES") : F("NO"));
            out_.print(F("BPM: "));
            out_.println(audioCtrl_->getCurrentBpm(), 1);
            out_.print(F("Phase: "));
            out_.println(audio.phase, 2);
            out_.print(F("Rhythm Strength: "));
            out_.println(audio.rhythmStrength, 2);
            out_.print(F("Periodicity: "));
            out_.println(audioCtrl_->getPeriodicityStrength(), 2);
            out_.print(F("Energy: "));
            out_.println(audio.energy, 2);
            out_.print(F("Pulse: "));
            out_.println(audio.pulse, 2);
            out_.print(F("Onset Density: "));
            out_.print(audio.onsetDensity, 1);
            out_.println(F(" /s"));
            out_.print(F("BPM Range: "));
            out_.print(audioCtrl_->getBpmMin(), 0);
            out_.print(F("-"));
            out_.println(audioCtrl_->getBpmMax(), 0);

            // Advanced metrics
            out_.println(F("--- Advanced Metrics ---"));
            out_.print(F("Periodicity: "));
            out_.println(audioCtrl_->getPeriodicityStrength(), 2);
            out_.print(F("PLP Confidence: "));
            out_.println(audioCtrl_->getPlpConfidence(), 4);
        } else {
            out_.println(F("Audio controller not available"));
        }
        return true;
    }

    return false;
}

// === DETECTION MODE STATUS ===
bool SerialConsole::handleModeCommand(const char* cmd) {
    if (strcmp(cmd, "mode") == 0) {
        out_.println(F("=== Audio Detection Status ==="));
        if (audioCtrl_) {
            out_.print(F("Pulse Strength: "));
            out_.println(audioCtrl_->getLastPulseStrength(), 3);
            out_.print(F("BPM: "));
            out_.println(audioCtrl_->getCurrentBpm(), 1);
            out_.print(F("Rhythm Strength: "));
            out_.println(audioCtrl_->getPeriodicityStrength(), 3);
            out_.print(F("Beat Count: "));
            out_.println(audioCtrl_->getBeatCount());
        } else {
            out_.println(F("Audio controller not available"));
        }
        if (mic_) {
            out_.print(F("Audio Level: "));
            out_.println(mic_->getLevel(), 3);
            out_.print(F("Hardware Gain: "));
            out_.println(mic_->getHwGain());
        }
        return true;
    }

    return false;
}

// === CONFIGURATION COMMANDS ===
bool SerialConsole::handleConfigCommand(const char* cmd) {
    // "storage": where settings persist (the settings journal, #49). Read-only.
    if (strcmp(cmd, "storage") == 0) {
        if (configStorage_) configStorage_->printStorageStatus(out_);
        else out_.println(F("ERROR"));
        return true;
    }

    if (strcmp(cmd, "save") == 0) {
        if (configStorage_ && fireGenerator_ && waterGenerator_ && plasmaGenerator_ && mic_) {
            // The audio settings still waiting in the listener's mailbox land first (a call is
            // applied after every entry before it), so the save holds what was set.
            if (!onListener([](void*) {}, nullptr)) {
                out_.println(F("ERROR"));
                return true;
            }
            configStorage_->saveConfiguration(
                fireGenerator_->getParams(),
                waterGenerator_->getParams(),
                plasmaGenerator_->getParams(),
                *mic_,
                audioCtrl_
            );
            out_.println(F("OK"));
        } else {
            out_.println(F("ERROR"));
        }
        return true;
    }

    if (strcmp(cmd, "load") == 0) {
        if (configStorage_ && fireGenerator_ && waterGenerator_ && plasmaGenerator_ && mic_) {
            // Generators and audio alike, at the listener's frame boundary (the loop waits).
            const bool ok = configStorage_->settingsInRange() && onListener([](void* c) {
                SerialConsole* self = static_cast<SerialConsole*>(c);
                self->configStorage_->loadConfiguration(
                    self->fireGenerator_->getParamsMutable(),
                    self->waterGenerator_->getParamsMutable(),
                    self->plasmaGenerator_->getParamsMutable(),
                    *self->mic_,
                    self->audioCtrl_
                );
            }, this);
            out_.println(ok ? F("OK") : F("ERROR"));
        } else {
            out_.println(F("ERROR"));
        }
        return true;
    }

    // Restore runtime tunables (mic params, audio tracker config, generators).
    // Does NOT touch device identity (matrix size, deviceId, deviceName) or the
    // stored config in flash. This is the command deploy.sh sends after every
    // flash. Older 'defaults' alias kept for blinky-console + tooling rolling
    // forward; new 'restore_runtime_settings' name is self-documenting at the
    // operator layer (see #141).
    if (strcmp(cmd, "restore_runtime_settings") == 0 || strcmp(cmd, "defaults") == 0) {
        if (strcmp(cmd, "defaults") == 0) {
            logWarn(F("[DEPRECATED] 'defaults' renamed to 'restore_runtime_settings' "
                     "(only resets runtime tunables; does NOT wipe device identity). "
                     "Old name still works."));
        }
        out_.println(restoreDefaultsOnListener() ? F("OK") : F("ERROR"));
        return true;
    }

    // Wipe everything: device identity (matrix, deviceId) AND runtime tunables.
    // Heavy operation — used during reprovisioning or when a device's stored
    // config needs to be replaced with the firmware-baked default.
    // 'wipe_device_identity' is the new self-documenting name; 'reset'/'factory'
    // kept as deprecated aliases for one release cycle.
    if (strcmp(cmd, "wipe_device_identity") == 0
        || strcmp(cmd, "reset") == 0
        || strcmp(cmd, "factory") == 0) {
        if (strcmp(cmd, "reset") == 0 || strcmp(cmd, "factory") == 0) {
            logWarn(F("[DEPRECATED] 'reset'/'factory' renamed to 'wipe_device_identity' "
                     "(makes the destructive scope explicit). Old names still work."));
        }
        if (configStorage_) {
            configStorage_->factoryReset();
            out_.println(restoreDefaultsOnListener() ? F("OK") : F("ERROR"));
        } else {
            out_.println(F("ERROR"));
        }
        return true;
    }

    if (strcmp(cmd, "reboot") == 0) {
        // A queued settings write must reach flash first (#191).
        if (configStorage_) configStorage_->flushPendingSave();
        out_.println(F("Rebooting..."));
        BLINKY_SERIAL.flush();  // Ensure message is sent before reset
        delay(100);      // Brief delay for serial transmission
#ifdef BLINKY_PLATFORM_NRF52840
        NVIC_SystemReset();
#elif defined(BLINKY_PLATFORM_ESP32S3)
        if (configStorage_) configStorage_->end();  // Flush NVS before restart
        ESP.restart();
#endif
        return true;  // Never reached
    }

    // "bootloader" = UF2 mass storage mode (for USB firmware upload)
    // "bootloader ble" = BLE OTA DFU mode (for wireless firmware upload)
    if (strcmp(cmd, "bootloader") == 0 || strcmp(cmd, "bootloader ble") == 0) {
#ifdef BLINKY_PLATFORM_NRF52840
        const bool bleMode = (strcmp(cmd, "bootloader ble") == 0);
        if (configStorage_) configStorage_->flushPendingSave();  // #191
        out_.print(F("Entering "));
        out_.print(bleMode ? F("BLE DFU") : F("UF2"));
        out_.println(F(" bootloader..."));
        // Into the USB FIFO (bounded, #23), as before the output ring;
        // reaching the host stays best-effort.
        BLINKY_SERIAL.flush();
        // One implementation of the request (hal/nrf52840/BootHal.h): our bootloader's RAM
        // magic plus GPREGRET for stock bootloaders, set through the SoftDevice. Never returns.
        if (bleMode) nrf52840::BootRegs::enterBleDfu();
        else nrf52840::BootRegs::enterUf2();
#else
        out_.println(F("UF2 bootloader not available on this platform"));
#endif
        return true;
    }

    return false;
}

// === DEVICE CONFIGURATION COMMANDS (v28+) ===
bool SerialConsole::handleDeviceConfigCommand(const char* cmd) {
    if (strcmp(cmd, "device show") == 0 || strcmp(cmd, "device") == 0) {
        showDeviceConfig();
        return true;
    }

    if (strncmp(cmd, "device upload ", 14) == 0) {
        uploadDeviceConfig(cmd + 14);
        return true;
    }

    // Only show help if the command actually starts with "device"
    if (strncmp(cmd, "device", 6) == 0) {
        out_.println(F("Device configuration commands:"));
        out_.println(F("  device show          - Display current device config"));
        out_.println(F("  device upload <JSON> - Upload device config from JSON"));
        out_.println(F("\nExample JSON at: devices/registry/README.md"));
        return true;
    }
    return false;
}

void SerialConsole::showDeviceConfig() {
    if (!configStorage_) {
        out_.println(F("{\"error\":\"ConfigStorage not available\"}"));
        return;
    }

    if (!configStorage_->isDeviceConfigValid()) {
        out_.println(F("{\"error\":\"No device config\",\"status\":\"unconfigured\",\"safeMode\":true}"));
        return;
    }

    const ConfigStorage::StoredDeviceConfig& cfg = configStorage_->getDeviceConfig();

    // Use ArduinoJson for clean, maintainable JSON serialization
    JsonDocument doc;

    // Device identification
    doc["deviceId"] = cfg.deviceId;
    doc["deviceName"] = cfg.deviceName;

    // Matrix/LED configuration
    doc["ledWidth"] = cfg.ledWidth;
    doc["ledHeight"] = cfg.ledHeight;
    doc["ledPin"] = cfg.ledPin;
    doc["ledPin2"] = cfg.ledPin2;
    doc["brightness"] = cfg.brightness;
    doc["ledType"] = cfg.ledType;
    doc["orientation"] = cfg.orientation;
    doc["layoutType"] = cfg.layoutType;

    // Battery flag. Per-device thresholds are no longer configurable —
    // the runtime values come from Platform::Battery::* when battery is
    // true. We surface only the single boolean here so `device show`
    // mirrors the JSON schema the registry uses.
    doc["battery"] = cfg.battery;

    // IMU configuration
    doc["upVectorX"] = serialized(String(cfg.upVectorX, 2));
    doc["upVectorY"] = serialized(String(cfg.upVectorY, 2));
    doc["upVectorZ"] = serialized(String(cfg.upVectorZ, 2));
    doc["rotationDegrees"] = serialized(String(cfg.rotationDegrees, 2));
    doc["invertZ"] = cfg.invertZ;
    doc["swapXY"] = cfg.swapXY;
    doc["invertX"] = cfg.invertX;
    doc["invertY"] = cfg.invertY;

    // Serial configuration
    doc["baudRate"] = cfg.baudRate;
    doc["initTimeoutMs"] = cfg.initTimeoutMs;

    // Microphone configuration
    doc["sampleRate"] = cfg.sampleRate;
    doc["bufferSize"] = cfg.bufferSize;

    // Serialize through TeeStream (routes to Serial + BLE NUS)
    serializeJsonPretty(doc, out_);
    out_.println();
}

void SerialConsole::uploadDeviceConfig(const char* jsonStr) {
    if (!configStorage_) {
        out_.println(F("ERROR: ConfigStorage not available"));
        return;
    }

    // Parse JSON using ArduinoJson (1024 bytes to accommodate full device configs ~600 bytes)
    JsonDocument doc;
    DeserializationError error = deserializeJson(doc, jsonStr);

    if (error) {
        out_.print(F("ERROR: JSON parse failed - "));
        out_.println(error.c_str());
        out_.println(F("Example: device upload {\"deviceId\":\"hat_v1\",\"ledWidth\":89,...}"));
        return;
    }

    // Build StoredDeviceConfig from JSON (keys it doesn't name, e.g. the removed
    // buttonPin, are ignored; see config/DeviceConfigJson.h)
    ConfigStorage::StoredDeviceConfig newConfig = DeviceConfigJson::parse(doc);

    // Validate configuration. `DeviceConfigLoader::validate` runs the same
    // checks here at upload time that it runs on every loadFromFlash, so
    // a bad config is rejected before being persisted — no deferred
    // safe-mode boot. The specific field that failed is printed at WARN
    // by validate() right before it returns false, so the operator gets
    // the precise reason on the serial stream (the generic ERROR below
    // just points them at the WARN line).
    if (!DeviceConfigLoader::validate(newConfig)) {
        out_.println(F("ERROR: Device config validation failed"));
        out_.println(F("See [WARN] line above for the specific field. Common issues:"));
        out_.println(F("  - ledPin/ledPin2 out of range or colliding"));
        out_.println(F("  - LED count zero or exceeds platform limit"));
        out_.println(F("  - voltage thresholds inconsistent (min >= max)"));
        return;
    }

    // Save to flash
    configStorage_->setDeviceConfig(newConfig);

    // Trigger flash write by saving full configuration
    // Note: mic_ should always be available (audio initialized even in safe mode)
    // but generators may be null in safe mode
    if (fireGenerator_ && waterGenerator_ && plasmaGenerator_ && mic_) {
        // Normal mode: save with actual generator params
        configStorage_->saveConfiguration(
            fireGenerator_->getParams(),
            waterGenerator_->getParams(),
            plasmaGenerator_->getParams(),
            *mic_,
            audioCtrl_
        );
    } else if (mic_) {
        // Safe mode: generators null, but mic available
        // Save with default generator params (only device config matters)
        FireParams defaultFire;
        WaterParams defaultWater;
        PlasmaGlobeParams defaultPlasma;
        configStorage_->saveConfiguration(
            defaultFire,
            defaultWater,
            defaultPlasma,
            *mic_
        );
    } else {
        out_.println(F("ERROR: Cannot save config - mic not initialized"));
        return;
    }

    out_.println(F("✓ Device config saved to flash"));
    out_.print(F("Device: "));
    out_.print(newConfig.deviceName);
    out_.print(F(" ("));
    out_.print(newConfig.ledWidth * newConfig.ledHeight);
    out_.println(F(" LEDs)"));
    out_.println(F("\n**REBOOT DEVICE TO APPLY CONFIGURATION**"));
}

// fn(arg) where the audio listener's state may change: at its frame boundary, with the loop
// waiting (core/audio/SettingsMailbox; inline, right now). False, after an [ERROR] line, when
// the listener didn't take it in time (stalled): nothing was changed.
bool SerialConsole::onListener(void (*fn)(void*), void* arg) {
    if (audioListener().settings().call(fn, arg, Listener::kCallTimeoutMs)) return true;
    BLINKY_SERIAL.println(F("[ERROR] audio listener did not take the change in time (stalled?): not applied"));
    return false;
}

bool SerialConsole::restoreDefaultsOnListener() {
    return onListener([](void* c) { static_cast<SerialConsole*>(c)->restoreDefaults(); }, this);
}

void SerialConsole::restoreDefaults() {
    // NOTE: Particle-based generators get defaults from their constructors
    // Generator parameter reset is handled by ConfigStorage::loadDefaults()
    // which will be applied on next load/save cycle

    // Restore mic defaults (window/range normalization)
    // v72: AGC removed — only window/range normalization tunables remain
    if (mic_) {
        mic_->peakTau = Defaults::PeakTau;              // 2s peak adaptation
        mic_->releaseTau = Defaults::ReleaseTau;        // 5s peak release
    }

    // Restore audio tracker defaults (all tunable params)
    if (audioCtrl_) {
        // Core tempo
        audioCtrl_->bpmMin = 15.0f;
        audioCtrl_->bpmMax = 200.0f;
        audioCtrl_->tempoSmoothing = 0.85f;
        audioCtrl_->activationThreshold = 0.3f;
        audioCtrl_->odfContrast = 1.25f;
        // PLP
        audioCtrl_->plpConfAlpha = 0.25f;
        audioCtrl_->plpNovGain = 1.0f;
        audioCtrl_->plpSignalFloor = 0.10f;
        audioCtrl_->audioAmp = 1.0f;
        audioCtrl_->nnProfile = false;
        audioCtrl_->plpVarianceSens = 0.0f;
        audioCtrl_->plpDecayRate = 0.2f;
        audioCtrl_->plpFoldFractional = true;  // plan 4g (runtime only, not persisted)
        audioCtrl_->beatGateTrust = false;     // plan 4a (runtime only, not persisted)
        audioCtrl_->patternLockVariant = PatternLockSignal::DEFAULT_VARIANT;   // plan 4.27 (runtime only)
        audioCtrl_->patternLockMemBias = PatternLockSignal::MEM_BIAS;          // plan 5.3 (runtime only)
        audioCtrl_->patternLockFill = false;                                   // plan 5.3m (runtime only)
        audioCtrl_->patternLockShare = false;                                  // plan 5.3n (runtime only)
        audioCtrl_->longCycle = false;                                         // plan 5.3n (runtime only)
        audioCtrl_->barCycle = false;                                          // Part C Design 1 (runtime only)
        audioCtrl_->tatumPeriod = TatumPeriod::OFF;                            // plan 5.3h (runtime only)
        audioCtrl_->patternLockShadow = false;                                 // plan Part C (runtime only)
        // Pulse detection
        audioCtrl_->pulseOnsetFloor = AudioTracker::PULSE_ONSET_FLOOR_DEFAULT;
        audioCtrl_->fluxPeakWeight = OnsetPeakLevel::WEIGHT_DEFAULT;
        audioCtrl_->odfPeakHoldDecay = 0.85f;
        // Shared onset picker + gates (runtime only, OnsetDetector.h)
        audioCtrl_->onsetPatternBias = AudioTracker::ONSET_PATTERN_BIAS_DEFAULT;
        audioCtrl_->verifierVote = VerifierVote::DEFAULT_MODE;                      // plan 5.3g (runtime only)
        audioCtrl_->voteMemory = VoteMemory::DEFAULT_MODE;                          // plan 5.3g (runtime only)
        audioCtrl_->onsetMaxFrames = AudioTracker::ONSET_MAX_FRAMES_DEFAULT;
        audioCtrl_->onsetMinGapFrames = AudioTracker::ONSET_MIN_GAP_FRAMES_DEFAULT;
        audioCtrl_->fluxAverageFrames = FluxOnsetDetector::AVERAGE_FRAMES_DEFAULT;
        audioCtrl_->pulseDecayMs = AudioTracker::PULSE_DECAY_MS_DEFAULT;
        // Energy synthesis
        audioCtrl_->energyMicWeight = 0.30f;
        audioCtrl_->energyMelWeight = 0.30f;
        audioCtrl_->energyOdfWeight = 0.40f;
        // Pattern slot cache
        audioCtrl_->slotSwitchThreshold = 0.70f;
        audioCtrl_->slotNewThreshold = 0.40f;
        audioCtrl_->slotUpdateRate = 0.15f;
        audioCtrl_->slotSaveMinConf = 0.25f;
        audioCtrl_->slotSeedBlend = 0.70f;

        // Restore spectral processing defaults
        SharedSpectralAnalysis& spectral = audioCtrl_->getSpectral();
        spectral.bassFluxWeight = 0.5f;
        spectral.midFluxWeight = 0.2f;
        spectral.highFluxWeight = 0.3f;
        spectral.compressorEnabled = true;
        spectral.compThresholdDb = -30.0f;
        spectral.compRatio = 3.0f;
        spectral.compKneeDb = 15.0f;
        spectral.compMakeupDb = 6.0f;
        spectral.compAttackTau = 0.001f;
        spectral.compReleaseTau = 2.0f;
        // Noise estimation (v56)
        spectral.noiseEstEnabled = false;
        spectral.noiseSmoothAlpha = 0.92f;
        spectral.noiseReleaseFactor = 0.999f;
        spectral.noiseOversubtract = 1.5f;
        spectral.noiseFloorRatio = 0.02f;

        // (BandFlux detector defaults removed v67 — BandFlux pipeline removed)
    }

    // Restore effect defaults
    if (hueEffect_) {
        hueEffect_->setHueShift(0.0f);
        hueEffect_->setRotationSpeed(0.0f);
    }
}

// === GENERATOR COMMANDS ===
bool SerialConsole::handleGeneratorCommand(const char* cmd) {
    if (!pipeline_) return false;  // Legitimately null in safe mode (no device config)

    // "gen list" - list available generators
    if (strcmp(cmd, "gen list") == 0 || strcmp(cmd, "gen") == 0) {
        out_.println(F("Available generators:"));
        for (int i = 0; i < RenderPipeline::NUM_GENERATORS; i++) {
            const char* name = RenderPipeline::getGeneratorNameByIndex(i);
            bool active = (RenderPipeline::getGeneratorTypeByIndex(i) == pipeline_->getGeneratorType());
            out_.print(F("  "));
            out_.print(name);
            if (active) out_.print(F(" (active)"));
            out_.println();
        }
        return true;
    }

    // "gen <name>" - switch to generator
    if (strncmp(cmd, "gen ", 4) == 0) {
        const char* name = cmd + 4;

        // Match generator by name
        GeneratorType type = GeneratorType::FIRE;  // Default
        bool found = false;

        if (strcmp(name, "fire") == 0) {
            type = GeneratorType::FIRE;
            found = true;
        } else if (strcmp(name, "water") == 0) {
            type = GeneratorType::WATER;
            found = true;
        } else if (strcmp(name, "lightning") == 0 || strcmp(name, "plasma") == 0) {
            type = GeneratorType::LIGHTNING;
            found = true;
        } else if (strcmp(name, "audio") == 0) {
            type = GeneratorType::AUDIO;
            found = true;
        }

        if (found) {
            if (pipeline_->setGenerator(type)) {
                out_.print(F("OK switched to "));
                out_.println(pipeline_->getGeneratorName());
            } else {
                out_.println(F("ERROR: Failed to switch generator"));
            }
        } else {
            out_.print(F("Unknown generator: "));
            out_.println(name);
            out_.println(F("Use: fire, water, lightning, audio"));
        }
        return true;
    }

    return false;
}

// === EFFECT COMMANDS ===
bool SerialConsole::handleEffectCommand(const char* cmd) {
    if (!pipeline_) return false;

    // "effect list" - list available effects
    if (strcmp(cmd, "effect list") == 0 || strcmp(cmd, "effect") == 0) {
        out_.println(F("Available effects:"));
        for (int i = 0; i < RenderPipeline::NUM_EFFECTS; i++) {
            const char* name = RenderPipeline::getEffectNameByIndex(i);
            bool active = (RenderPipeline::getEffectTypeByIndex(i) == pipeline_->getEffectType());
            out_.print(F("  "));
            out_.print(name);
            if (active) out_.print(F(" (active)"));
            out_.println();
        }
        return true;
    }

    // "effect <name>" - switch to effect (or disable with "none")
    if (strncmp(cmd, "effect ", 7) == 0) {
        const char* name = cmd + 7;

        // Match effect by name
        EffectType type = EffectType::NONE;
        bool found = false;

        if (strcmp(name, "none") == 0 || strcmp(name, "off") == 0) {
            type = EffectType::NONE;
            found = true;
        } else if (strcmp(name, "hue") == 0 || strcmp(name, "huerotation") == 0) {
            type = EffectType::HUE_ROTATION;
            found = true;
        }

        if (found) {
            if (pipeline_->setEffect(type)) {
                out_.print(F("OK effect: "));
                out_.println(pipeline_->getEffectName());
            } else {
                out_.println(F("ERROR: Failed to set effect"));
            }
        } else {
            out_.print(F("Unknown effect: "));
            out_.println(name);
            out_.println(F("Use: none, hue"));
        }
        return true;
    }

    return false;
}

// === SCENE COMMAND (atomic bundle for fleet apply) ===
//
// `scene <generator> <effect_mode> <speed> <hue>` — one packet replaces the
// previous 4-command sequence (`gen X`, `effect Y`, `set huespeed Z`,
// `set hueshift W`) so a single BLE broadcast atomically lands the entire
// scene state. With the old 4-packet protocol, per-packet capture on the
// scanner was ~37% (measured 2026-05-17 on cart_inner/cart_outer at 3 ft
// with broadcaster on-air 3s per packet), so devices routinely caught a
// random subset of the 4 commands and landed on mismatched state. One
// packet at the broadcaster's 800 ms on-air gives ~16 retransmits per
// press, well above the threshold for reliable capture.
//
// Validation is all-or-nothing: bad args print an ERROR and apply nothing.
// No silent clamping (CLAUDE.md "No Silent Fallbacks"); the server-side
// Pydantic model already validates ranges, so a runtime out-of-range here
// means a wire-format or version mismatch worth surfacing.
bool SerialConsole::handleSceneCommand(const char* cmd) {
    if (strncmp(cmd, "scene", 5) != 0) return false;
    if (cmd[5] != ' ' && cmd[5] != '\0') return false;   // not "scene "/"scene"
    if (cmd[5] == '\0') {
        out_.println(F("Usage: scene <fire|water|lightning|audio> <off|rotate|static> <speed 0-2> <hue 0-1>"));
        return true;
    }

    if (!pipeline_) {
        out_.println(F("ERROR: scene unavailable (no render pipeline)"));
        return true;
    }

    // Tokenize 4 args in place from a local copy.
    char buf[64];
    strncpy(buf, cmd + 6, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = '\0';
    char* tok[4] = {nullptr, nullptr, nullptr, nullptr};
    int n = 0;
    char* p = buf;
    while (*p && n < 4) {
        while (*p == ' ') p++;
        if (!*p) break;
        tok[n++] = p;
        while (*p && *p != ' ') p++;
        if (*p) { *p = '\0'; p++; }
    }
    if (n != 4) {
        out_.println(F("Usage: scene <fire|water|lightning|audio> <off|rotate|static> <speed 0-2> <hue 0-1>"));
        return true;
    }

    // Generator name → enum
    GeneratorType genType;
    if      (strcmp(tok[0], "fire") == 0)      genType = GeneratorType::FIRE;
    else if (strcmp(tok[0], "water") == 0)     genType = GeneratorType::WATER;
    else if (strcmp(tok[0], "lightning") == 0) genType = GeneratorType::LIGHTNING;
    else if (strcmp(tok[0], "audio") == 0)     genType = GeneratorType::AUDIO;
    else {
        out_.print(F("ERROR: unknown generator: "));
        out_.println(tok[0]);
        return true;
    }

    // Effect mode token (matches server's EffectMode literal)
    bool modeOff    = (strcmp(tok[1], "off") == 0);
    bool modeRotate = (strcmp(tok[1], "rotate") == 0);
    bool modeStatic = (strcmp(tok[1], "static") == 0);
    if (!modeOff && !modeRotate && !modeStatic) {
        out_.print(F("ERROR: unknown effect mode: "));
        out_.println(tok[1]);
        return true;
    }

    // Float args. strtof's `end` pointer must land on '\0' for a clean parse.
    char* end;
    float speed = strtof(tok[2], &end);
    if (end == tok[2] || *end != '\0' || speed < 0.0f || speed > 2.0f) {
        out_.print(F("ERROR: speed must be 0-2: "));
        out_.println(tok[2]);
        return true;
    }
    float hue = strtof(tok[3], &end);
    if (end == tok[3] || *end != '\0' || hue < 0.0f || hue > 1.0f) {
        out_.print(F("ERROR: hue must be 0-1: "));
        out_.println(tok[3]);
        return true;
    }

    // Hue effect required for any non-off mode.
    if (!modeOff && !hueEffect_) {
        out_.println(F("ERROR: hue effect not available"));
        return true;
    }

    // All validated — apply atomically.
    if (!pipeline_->setGenerator(genType)) {
        out_.println(F("ERROR: setGenerator failed"));
        return true;
    }
    EffectType effType = modeOff ? EffectType::NONE : EffectType::HUE_ROTATION;
    if (!pipeline_->setEffect(effType)) {
        out_.println(F("ERROR: setEffect failed"));
        return true;
    }
    if (modeRotate) {
        effectRotationSpeed_ = speed;
        effectHueShift_ = 0.0f;
    } else if (modeStatic) {
        effectRotationSpeed_ = 0.0f;
        effectHueShift_ = hue;
    }
    // mode "off" leaves the hue params alone — they're irrelevant when the
    // effect is disabled, and preserving their last value keeps the next
    // rotate/static apply consistent with what the operator last set.
    syncEffectSettings();

    out_.print(F("OK scene "));
    out_.print(tok[0]);
    out_.print(F(" "));
    out_.print(tok[1]);
    out_.print(F(" "));
    out_.print(speed, 3);
    out_.print(F(" "));
    out_.println(hue, 3);
    return true;
}

// === WATER SETTINGS (Particle-based) ===
// Prefixed with "w_" to avoid name collisions with fire settings.
// Pool auto-sized in begin(): capacity = maxParticles * numLeds.
void SerialConsole::registerWaterSettings(WaterParams* wp) {
    if (!wp) return;

    // Spawn behavior
    settings_.registerFloat("w_spawnchance", &wp->baseSpawnChance, "water",
        "Baseline drop spawn probability", 0.0f, 1.0f, onParamChanged);
    settings_.registerFloat("w_audioboost", &wp->audioSpawnBoost, "water",
        "Audio reactivity multiplier", 0.0f, 2.0f, onParamChanged);

    // Physics (fractions × device dimensions)
    settings_.registerFloat("w_gravity", &wp->gravity, "water",
        "Gravity (x traversalDim -> LEDs/sec^2)", 0.0f, 5.0f, onParamChanged);
    settings_.registerFloat("w_windbase", &wp->windBase, "water",
        "Base wind force", -5.0f, 5.0f, onParamChanged);
    settings_.registerFloat("w_windvar", &wp->windVariation, "water",
        "Wind variation (x crossDim -> LEDs/sec)", 0.0f, 2.0f, onParamChanged);
    settings_.registerFloat("w_drag", &wp->drag, "water",
        "Drag coefficient", 0.9f, 1.0f, onParamChanged);

    // Drop appearance (fractions × device dimensions)
    settings_.registerFloat("w_dropvelmin", &wp->dropVelocityMin, "water",
        "Min velocity (x traversalDim -> LEDs/sec)", 0.0f, 2.0f, onParamChanged);
    settings_.registerFloat("w_dropvelmax", &wp->dropVelocityMax, "water",
        "Max velocity (x traversalDim -> LEDs/sec)", 0.0f, 2.0f, onParamChanged);
    settings_.registerFloat("w_dropspread", &wp->dropSpread, "water",
        "Spread (x crossDim -> LEDs/sec)", 0.0f, 5.0f, onParamChanged);

    // Splash behavior (fractions × device dimensions)
    settings_.registerFloat("w_splashparts", &wp->splashParticles, "water",
        "Splash particles (x crossDim -> count)", 0.0f, 5.0f, onParamChanged);
    settings_.registerFloat("w_splashvelmin", &wp->splashVelocityMin, "water",
        "Splash vel min (x traversalDim -> LEDs/sec)", 0.0f, 2.0f, onParamChanged);
    settings_.registerFloat("w_splashvelmax", &wp->splashVelocityMax, "water",
        "Splash vel max (x traversalDim -> LEDs/sec)", 0.0f, 2.0f, onParamChanged);
    settings_.registerUint8("w_splashint", &wp->splashIntensity, "water",
        "Splash particle intensity", 0, 255, onParamChanged);

    // Lifecycle
    settings_.registerFloat("w_maxparts", &wp->maxParticles, "water",
        "Max particles (× numLeds, clamped to pool)", 0.1f, 1.0f, onParamChanged);
    settings_.registerUint8("w_lifespan", &wp->defaultLifespan, "water",
        "Default particle lifespan (frames)", 20, 180, onParamChanged);
    settings_.registerUint8("w_intmin", &wp->intensityMin, "water",
        "Minimum spawn intensity", 0, 255, onParamChanged);
    settings_.registerUint8("w_intmax", &wp->intensityMax, "water",
        "Maximum spawn intensity", 0, 255, onParamChanged);

    // Audio reactivity
    settings_.registerFloat("w_transmin", &wp->organicTransientMin, "water",
        "Min transient to trigger burst", 0.0f, 1.0f, onParamChanged);

    // Background
    settings_.registerFloat("w_bgintensity", &wp->backgroundIntensity, "water",
        "Noise background brightness", 0.0f, 1.0f, onParamChanged);
}

// === LIGHTNING SETTINGS (Particle-based) ===
// Plasma globe settings — prefixed with "p_"
void SerialConsole::registerPlasmaSettings(PlasmaGlobeParams* pp) {
    if (!pp) return;

    settings_.registerFloat("p_bgdim", &pp->backgroundDim, "plasma",
        "Ambient background brightness", 0.0f, 0.1f, onParamChanged);
    settings_.registerFloat("p_orbbright", &pp->orbBrightness, "plasma",
        "Peak orb brightness", 0.0f, 1.0f, onParamChanged);
    settings_.registerFloat("p_orbradius", &pp->orbRadius, "plasma",
        "Orb radius (fraction of diagonal)", 0.05f, 0.5f, onParamChanged);
    settings_.registerFloat("p_driftspeed", &pp->driftSpeed, "plasma",
        "Noise-driven drift speed", 0.001f, 0.1f, onParamChanged);
    settings_.registerFloat("p_pulsedecay", &pp->pulseDecay, "plasma",
        "Beat pulse decay rate", 0.8f, 0.99f, onParamChanged);
    settings_.registerFloat("p_pulsebright", &pp->pulseBrightness, "plasma",
        "Extra brightness on pulse", 0.0f, 1.0f, onParamChanged);
    settings_.registerFloat("p_pulseexpand", &pp->pulseExpand, "plasma",
        "Radius expansion on pulse", 0.0f, 1.0f, onParamChanged);
}

// === AUDIO VISUALIZATION GENERATOR SETTINGS ===
void SerialConsole::registerAudioVisSettings(AudioParams* ap) {
    if (!ap) return;

    // Transient visualization (green gradient from top)
    settings_.registerFloat("transientrowfrac", &ap->transientRowFraction, "audiovis",
        "Fraction of height for transient indicator", 0.1f, 0.5f, onParamChanged);
    settings_.registerFloat("transientdecay", &ap->transientDecayRate, "audiovis",
        "Transient decay rate per frame", 0.01f, 0.5f, onParamChanged);
    settings_.registerUint8("transientbright", &ap->transientBrightness, "audiovis",
        "Maximum transient brightness", 0, 255, onParamChanged);

    // Energy level visualization (yellow row)
    settings_.registerUint8("levelbright", &ap->levelBrightness, "audiovis",
        "Energy level row brightness", 0, 255, onParamChanged);
    settings_.registerFloat("levelsmooth", &ap->levelSmoothing, "audiovis",
        "Energy level smoothing factor", 0.0f, 0.99f, onParamChanged);

    // Phase visualization (blue row, full height)
    settings_.registerUint8("phasebright", &ap->phaseBrightness, "audiovis",
        "Phase row maximum brightness", 0, 255, onParamChanged);
    settings_.registerFloat("musicmodethresh", &ap->musicModeThreshold, "audiovis",
        "Rhythm confidence threshold for phase display", 0.0f, 1.0f, onParamChanged);

    // Beat pulse (blue center band on beat)
    settings_.registerUint8("beatpulsebright", &ap->beatPulseBrightness, "audiovis",
        "Beat pulse band max brightness", 0, 255, onParamChanged);
    settings_.registerFloat("beatpulsedecay", &ap->beatPulseDecay, "audiovis",
        "Beat pulse decay rate per frame", 0.01f, 0.5f, onParamChanged);
    settings_.registerFloat("beatpulsewidth", &ap->beatPulseWidth, "audiovis",
        "Beat pulse band width as fraction of height", 0.05f, 0.5f, onParamChanged);

    // Background
    settings_.registerUint8("bgbright", &ap->backgroundBrightness, "audiovis",
        "Background brightness", 0, 255, onParamChanged);
}

// === EFFECT SETTINGS ===
void SerialConsole::registerEffectSettings() {
    if (!hueEffect_) return;

    // Initialize file-scope statics from current effect state
    effectHueShift_ = hueEffect_->getHueShift();
    effectRotationSpeed_ = hueEffect_->getRotationSpeed();

    settings_.registerFloat("hueshift", &effectHueShift_, "effect",
        "Static hue offset (0-1)", 0.0f, 1.0f);
    settings_.registerFloat("huespeed", &effectRotationSpeed_, "effect",
        "Auto-rotation speed (cycles/sec)", 0.0f, 2.0f);
}

void SerialConsole::syncEffectSettings() {
    if (!hueEffect_) return;

    // Apply file-scope statics (modified by SettingsRegistry) to the actual effect
    hueEffect_->setHueShift(effectHueShift_);
    hueEffect_->setRotationSpeed(effectRotationSpeed_);
}

void SerialConsole::streamTick() {
    if (!streamEnabled_ && !streamNN_) return;

    // Skip all formatting if no client is connected. The TeeStream would
    // silently discard the output, but float-to-string formatting and JSON
    // construction cost 10-50ms/frame — pure waste in production.
    bool hasClient = Serial;  // USB CDC: true when host has port open
    if (bleNus_) hasClient = hasClient || bleNus_->isConnected();
    if (!hasClient) return;

    // Buffer each line and write it once, instead of a write per formatted
    // field (#171). LineBuffer commits at every newline.
    LineBuffer line(out_);

#if BLINKY_SERIAL_OUT
    // Say so once the ring has room again: stream lines were skipped because
    // the USB host stopped reading (#23). Never silent: json info has the
    // running count (streamDropped) too.
    {
        static uint32_t reported = 0;
        const uint32_t dropped = SerialOut::instance().streamLinesDropped();
        if (dropped != reported && streamRoom()) {
            line.print(F("[FALLBACK] stream: "));
            line.print(dropped - reported);
            line.println(F(" line(s) skipped, the USB host was not reading (json info streamDropped)"));
            reported = dropped;
        }
    }
#endif

    uint32_t now = millis();

    // The NN diagnostic stream (`stream nn`) is the audio listener's: it is written where the
    // frame is made (core/audio/AudioListener::nnLine), through SerialOut.

    // STATUS update at ~1Hz: emitted from here, so the cadence holds only while update() runs every loop (it
    // does: the loop calls it each iteration).
    static uint32_t lastStatusMs = 0;
    // cppcheck-suppress knownConditionTrueFalse  // always room off the nRF52840 (no SerialOut)
    if (mic_ && (now - lastStatusMs >= 1000) && !streamRoom()) {
        lastStatusMs = now;  // this second's STATUS line is skipped, counted
        streamLineDropped();
    } else if (mic_ && (now - lastStatusMs >= 1000)) {
        lastStatusMs = now;
        line.print(F("{\"type\":\"STATUS\",\"ts\":"));
        line.print(now);
        line.print(F(",\"mode\":\"ensemble\""));
        line.print(F(",\"hwGain\":"));
        line.print(mic_->getHwGain());
        line.print(F(",\"level\":"));
        line.printFloat(mic_->getLevel(), 2);
        line.print(F(",\"peakLevel\":"));
        line.printFloat(mic_->getPeakLevel(), MIC_RAW_DECIMALS);
        line.println(F("}"));
    }

    // The pattern lock's shadow record (plan Part C): its store is allocated here, on the loop task, the first time
    // plshadow is on (the listener computes nothing without it); a refusal is logged once and json info shows it.
    const bool plShadowOn = audioCtrl_ && audioCtrl_->patternLockShadow;
    if (plShadowOn && !plShadowAllocFailed_ && !audioCtrl_->plShadowStore() && !audioCtrl_->allocPlShadow()) {
        plShadowAllocFailed_ = true;
        BLINKY_SERIAL.print(F("[FALLBACK] plshadow: the heap refused the shadow record's store ("));
        BLINKY_SERIAL.print(AudioTracker::plShadowBytes());
        BLINKY_SERIAL.println(F(" B): no pls"));
    }
    // A line may carry the shadow record while it is on: its reserve grows by the record's longest.
    const size_t lineReserve = STREAM_LINE_RESERVE + (plShadowOn ? PLS_RESERVE : 0);

    // Audio streaming at ~20Hz (normal) or ~100Hz (fast mode for testing)
    // Skip when NN-only stream is active (saves serial bandwidth for mel bands)
    uint16_t period = streamFast_ ? STREAM_FAST_PERIOD_MS : STREAM_PERIOD_MS;
    // cppcheck-suppress knownConditionTrueFalse  // always room off the nRF52840 (no SerialOut)
    if (streamEnabled_ && mic_ && (now - streamLastMs_ >= period) && !streamRoom(lineReserve)) {
        streamLastMs_ = now;  // this period's line is skipped, counted
        streamLineDropped();
    } else if (streamEnabled_ && mic_ && (now - streamLastMs_ >= period)) {
        streamLastMs_ = now;
        // The line's cost on the loop task (json info streamUs; core/diag/StreamCost.h): formatting and the write.
        const uint32_t t0 = DefaultHal::time().costTicks();

        // Output compact JSON for web app (abbreviated field names for serial bandwidth)
        // Format: {"a":{"l":0.45,"t":0.85,"pk":0.32,"vl":0.04,"raw":0.12,"h":32,"alive":1,"z":0.15}}
        //
        // Field Mapping (abbreviated → full name : range):
        // l     → level            : 0-1 (post-range-mapping output)
        // t     → transient        : 0-1 (ensemble transient strength from all detectors)
        // pk    → peak             : 0-1 (current tracked peak for window normalization, raw range)
        // vl    → valley           : 0-1 (current tracked valley for window normalization, raw range)
        // raw   → raw ADC level    : 0-1 (what HW gain targets, pre-normalization)
        // pk/vl/raw use MIC_RAW_DECIMALS: this mic's raw levels sit well below
        // 0.005 (room audio and quiet music alike), which 2 decimals print as 0.
        // h     → hardware gain    : 0-80 (PDM gain setting)
        // alive → PDM alive status : 0 or 1 (microphone health: 0=dead, 1=working)
        // z     → zero-crossing    : 0-1 (zero-crossing rate, for frequency classification)
        //
        // Debug mode additional fields:
        // agree → detector agreement : 0-7 (how many detectors fired)
        // conf  → ensemble confidence: 0-1 (combined confidence score)
        line.print(F("{\"a\":{\"l\":"));
        line.printFloat(mic_->getLevel(), 2);
        line.print(F(",\"t\":"));
        // Pulse strength from ODF-derived pulse detection (v67)
        float transient = 0.0f;
        if (audioCtrl_) {
            transient = audioCtrl_->getLastPulseStrength();
        }
        line.printFloat(transient, 2);
        line.print(F(",\"pk\":"));
        line.printFloat(mic_->getPeakLevel(), MIC_RAW_DECIMALS);
        line.print(F(",\"vl\":"));
        line.printFloat(mic_->getValleyLevel(), MIC_RAW_DECIMALS);
        line.print(F(",\"raw\":"));
        line.printFloat(mic_->getRawLevel(), MIC_RAW_DECIMALS);
        line.print(F(",\"h\":"));
        line.print(mic_->getHwGain());
        line.print(F(",\"alive\":"));
        line.print(mic_->isPdmAlive() ? 1 : 0);

        // Debug mode: add pulse and spectral state
        // (BandFlux per-band flux fields removed v67 — BandFlux pipeline removed)
        if (streamDebug_ && audioCtrl_) {
            line.print(F(",\"pulse\":"));
            line.printFloat(audioCtrl_->getLastPulseStrength(), 3);

            // Spectral processing state (compressor + whitening)
            const SharedSpectralAnalysis& spectral = audioCtrl_->getSpectral();
            line.print(F(",\"rms\":"));
            line.printFloat(spectral.getFrameRmsDb(), 1);
            line.print(F(",\"cg\":"));
            line.printFloat(spectral.getSmoothedGainDb(), 2);
        }

        line.print(F("}"));

        // AudioTracker music stream (v79 — PLP architecture)
        // Format: "m":{"a":1,"bpm":125.3,"ph":0.45,"pp":0.82,"str":0.72,"q":0,"e":0.5,"p":0.8,"od":3.2,"nn":0.123,"per":33}
        // a = rhythm active, bpm = tempo, ph = PLP phase (0-1)
        // pp = PLP pulse (extracted pattern value), str = rhythm strength
        // q = beat event (phase wrap), e = energy, p = pulse (transient)
        // od = onset density, nn = raw NN onset activation, per = ACF period in ~62.5Hz frames
        // Debug adds: conf = ACF periodicity, sl = slot cache {id, conf[]}
        if (audioCtrl_) {
            const AudioControl& audio = audioCtrl_->getControl();

            // Detect beat events via phase wrapping (>0.8 → <0.2)
            static float lastStreamPhase = 0.0f;
            float currentPhase = audio.phase;
            int beatEvent = (lastStreamPhase > 0.8f && currentPhase < 0.2f && audio.rhythmStrength > audioCtrl_->activationThreshold) ? 1 : 0;
            lastStreamPhase = currentPhase;

            line.print(F(",\"m\":{\"ts\":"));
            line.print(millis());  // firmware millis at frame emission — server uses + clock_offset for signal_frame alignment
            line.print(F(",\"a\":"));
            line.print(audio.rhythmStrength > audioCtrl_->activationThreshold ? 1 : 0);
            line.print(F(",\"bpm\":"));
            line.printFloat(audioCtrl_->getCurrentBpm(), 1);
            line.print(F(",\"ph\":"));
            line.printFloat(currentPhase, 2);
            line.print(F(",\"pp\":"));
            line.printFloat(audio.plpPulse, 3);
            line.print(F(",\"str\":"));
            line.printFloat(audio.rhythmStrength, 2);
            line.print(F(",\"q\":"));
            line.print(beatEvent);
            line.print(F(",\"e\":"));
            line.printFloat(audio.energy, 2);
            line.print(F(",\"p\":"));
            line.printFloat(audio.pulse, 2);
            line.print(F(",\"od\":"));
            line.printFloat(audioCtrl_->getOnsetDensity(), 1);
            // "nn" (name kept for the server's signal capture): the onset
            // activation of whichever detector runs (OnsetDetector.h).
            line.print(F(",\"nn\":"));
            line.printFloat(audioCtrl_->getOnsetActivation(), 3);
            line.print(F(",\"per\":"));  // ACF period in 62.5 Hz analysis frames
            line.print(audioCtrl_->getPlpPeriod());

            // Debug mode: add diagnostics
            if (streamDebug_) {
                const SharedSpectralAnalysis& spectral = audioCtrl_->getSpectral();
                // `flat` = compressed-mag flatness (legacy / historical streaming).
                // `rflat` = raw-mag flatness (pre-compressor) — this is what the
                // NN actually consumes and what the Python training pipeline
                // produces. Gap 4 fix in b136. Keep `flat` around so older
                // Phase 1-3 analysis captures can still be re-read.
                line.print(F(",\"flat\":"));
                line.printFloat(spectral.getSpectralFlatness(), 4);
                line.print(F(",\"rflat\":"));
                line.printFloat(spectral.getRawFlatness(), 4);
                line.print(F(",\"rflux\":"));
                line.printFloat(spectral.getRawSpectralFlux(), 4);
                // Phase 2a shape features (pre-compressor mags, match Python ref).
                line.print(F(",\"cent\":"));
                line.printFloat(spectral.getRawCentroid(), 2);
                line.print(F(",\"crest\":"));
                line.printFloat(spectral.getRawCrest(), 3);
                line.print(F(",\"roll\":"));
                line.printFloat(spectral.getRawRolloff(), 1);
                line.print(F(",\"hfc\":"));
                line.printFloat(spectral.getRawHFC(), 4);
                line.print(F(",\"conf\":"));
                line.printFloat(audioCtrl_->getPeriodicityStrength(), 3);
                line.print(F(",\"plpc\":"));
                line.printFloat(audioCtrl_->getPlpConfidence(), 3);
                line.print(F(",\"aph\":"));
                line.printFloat(audioCtrl_->getPlpAccentPhase(), 3);
                line.print(F(",\"src\":"));
                line.print(audioCtrl_->getPlpBestSource());
                // "nna": flux-fold vs source-2 fold agreement. Source 2 is mic
                // level since #155, so this is NOT an NN signal.
                line.print(F(",\"nna\":"));
                line.printFloat(audioCtrl_->getPlpNNAgreement(), 3);
                line.print(F(",\"rel\":"));
                line.printFloat(audioCtrl_->getPlpReliability(), 3);
                // Coupled-rhythm signals, reported only (docs/COUPLED_RHYTHM_PLAN_2026_12.md phase 3): S1's lock
                // period and support, S2's agreement (period in force / lock), S3's predictability and evidence,
                // fold peakiness ("fpk": "pk" is the mic peak in "a"). null until measured.
                {
                    // null while not measured: the has...() flags, never a NaN test (the firmware builds -Ofast).
                    const RhythmSignals& rs = audioCtrl_->getRhythmSignals();
                    // S5 (plan 4.8): synchrony ("sy") and its running signed offset in ms ("dph"), null until a
                    // kick event was placed on the fold's predictions. The onset verifier ("vp"): the last scored
                    // picked onset's hit score (SnareScore::pHit), null until one was scored. The hi-hat grid (plan
                    // 4.16), as of the last decision: the tatum in frames ("tt", null when absent) and S2's agreement
                    // with its vote added ("agt", null as "agr"); "tok" below. The pumping score (plan 4.19): the
                    // latest scored kick event's pad-band dip in dB ("dk", null until one is scored); "pmp" below.
                    const float vals[14] = {rs.lockPeriod(), rs.lockSupport(), rs.agree(), rs.agreeLock(),
                                            rs.repPred(), rs.repN(), rs.peakiness(), rs.trust(),
                                            rs.sync(), rs.syncPhaseMs(), rs.verifyP(), rs.tatum(), rs.agreeT(),
                                            rs.duck()};
                    const bool have[14] = {rs.lockPeriod() > 0.0f, rs.hasLockSupport(), rs.hasAgree(), rs.hasAgreeLock(),
                                           rs.hasRepPred(), rs.hasRepN(), rs.hasPeakiness(), rs.hasTrust(),
                                           rs.hasSync(), rs.hasSync(), rs.hasVerify(), rs.hasTatum(), rs.hasAgreeT(),
                                           rs.hasDuck()};
                    static const char* const keys[14] = {",\"lp\":", ",\"lsup\":", ",\"agr\":", ",\"agl\":",
                                                         ",\"rp\":", ",\"rn\":", ",\"fpk\":", ",\"tq\":",
                                                         ",\"sy\":", ",\"dph\":", ",\"vp\":", ",\"tt\":", ",\"agt\":",
                                                         ",\"dk\":"};
                    for (int vi = 0; vi < 14; vi++) {
                        line.print(keys[vi]);
                        if (!have[vi]) line.print(F("null"));
                        else line.printFloat(vals[vi], 3);
                    }
                    // the last decision's period a tatum multiple ("tok": 1 or 0; null without tau or a period)
                    line.print(F(",\"tok\":"));
                    if (!rs.hasTatumOk()) line.print(F("null"));
                    else line.print(rs.tatumOk() ? 1 : 0);
                    // pumping in force ("pmp": 1 or 0; null until 32 kick events were scored)
                    line.print(F(",\"pmp\":"));
                    if (!rs.hasPumping()) line.print(F("null"));
                    else line.print(rs.pumping() ? 1 : 0);
                    line.print(F(",\"s3x\":"));   // cycles too long for S3's bins (not measured, by design)
                    line.print(rs.s3SkippedLong());
                    // The kick evidence (plan 4.25): the share of decided kick events confirmed as percussive, an 8 s
                    // exponential average ("kcf"), and the last decided event's percussiveness in dB ("kpd"), each null
                    // until the first decision.
                    const KickEvidence& ke = rs.kickEvidence();
                    line.print(F(",\"kcf\":"));
                    if (!ke.hasConf()) line.print(F("null"));
                    else line.printFloat(ke.conf(), 3);
                    line.print(F(",\"kpd\":"));
                    if (!ke.hasLast()) line.print(F("null"));
                    else line.printFloat(ke.lastPDb(), 2);
                    // The snare score (SNARE_DETECTION_RESEARCH_2026_12.md section 9, stage D; reported only): the last
                    // decided candidate's p ("snp", null until one is scored), the snare events ("sne", p >= tau) and
                    // the candidates decided ("snc") since boot. The score reads sound, not role.
                    const SnareScore& sn = rs.snare();
                    line.print(F(",\"snp\":"));
                    if (!sn.hasP()) line.print(F("null"));
                    else line.printFloat(sn.p(), 3);
                    line.print(F(",\"sne\":"));
                    line.print(sn.events());
                    line.print(F(",\"snc\":"));
                    line.print(sn.decided());
                    // The onset picker's margin this frame (COUPLED_RHYTHM_PLAN 7a; reported only): the frame's largest
                    // ODF step and the picker's moving mean at it ("pkf": [odf, mean]). The picker fires at
                    // odf >= mean + delta x the pattern bias, so a scorer reads how close each kick came on this
                    // chip's own scale.
                    line.print(F(",\"pkf\":["));
                    line.printFloat(audioCtrl_->getPickerOdf(), 1);
                    line.print(',');
                    line.printFloat(audioCtrl_->getPickerMean(), 1);
                    line.print(']');
                    // The pattern lock signal for the LEDs (plan 4.27; reported only): the lock ("plk", 0/1), the hits
                    // among its last outcomes and their count ("plc": [hits, n], n <= 16), the frames to the next
                    // predicted hit ("pln", null when nothing is predicted) and the predicted bins of the cycle in
                    // force ("plm"). Then the frame those refer to ("sf": pln counts from its end) and, on the first
                    // line after each cycle report, the cycle record ("plr", PatternLockSignal::formatRecord: the
                    // cycle's start and period, the signal's and the chip's fold's whole masks and locks), from which
                    // a scorer places both predictors on the chip's frame clock.
                    const PatternLockSignal& pl = rs.patternLock();
                    const uint32_t sf = audioCtrl_->getSignalFrame();   // once: pln and sf name the same frame
                    const PatternLockSignal::Live lv = pl.live(sf);   // one report's, whole
                    line.print(F(",\"plk\":"));
                    line.print(lv.locked ? 1 : 0);
                    line.print(F(",\"plc\":["));
                    line.print(lv.hits);
                    line.print(',');
                    line.print(lv.history);
                    line.print(F("],\"pln\":"));
                    if (!lv.haveNext) line.print(F("null"));
                    else line.printFloat(lv.next, 1);
                    line.print(F(",\"plm\":"));
                    line.print(lv.predicted);
                    line.print(F(",\"sf\":"));
                    line.print(sf);
                    PatternLockSignal::Record rec;
                    // The shadow record (plan Part C, "pls"; PatternLockSignal::writeShadow) while plshadow is on: copied
                    // with the cycle record in one consistent read (slot 0 into slot 1, the loop's own), and sent with
                    // it when it is that report's (a report before the store existed, or with plshadow off, has none).
                    PatternLockSignal::Shadow* const shStore = plShadowOn ? audioCtrl_->plShadowStore() : nullptr;
                    // false before the first report, or while the audio core is inside a report: the next line sends it
                    if (pl.record(rec, shStore, shStore ? shStore + 1 : nullptr) &&
                        (!plRecordSent_ || rec.cycle != plRecordCycle_ || rec.frame != plRecordFrame_)) {
                        struct ToLine {
                            LineBuffer& l;
                            void put(char c) { l.write(static_cast<uint8_t>(c)); }
                        } toLine = {line};
                        line.print(F(",\"plr\":"));
                        PatternLockSignal::writeRecord(rec, toLine);
                        if (shStore && shStore[1].cycle == rec.cycle && shStore[1].frame == rec.frame) {
                            line.print(F(",\"pls\":"));
                            PatternLockSignal::writeShadow(shStore[1], toLine);
                        }
                        plRecordCycle_ = rec.cycle;
                        plRecordFrame_ = rec.frame;
                        plRecordSent_ = true;
                    }
                }
                line.print(F(",\"sl\":{\"id\":"));
                line.print(audioCtrl_->getActiveSlotId());
                line.print(F(",\"conf\":["));
                for (int si = 0; si < audioCtrl_->getSlotCount(); si++) {
                    if (si > 0) line.print(F(","));
                    const PatternSlot& slot = audioCtrl_->getSlot(si);
                    line.printFloat(slot.valid ? slot.confidence : 0.0f, 2);
                }
                line.print(F("]}"));
            }

            line.print(F("}"));
        }

        // Visual-layer metrics: per-frame measurements of the PixelMatrix
        // computed inside RenderPipeline (after generator + effect, before
        // LED driver). Lets an agent correlate audio control with the
        // actual visual response without subjective observation.
        //
        // Format: "v":{"l":120.3,"mx":255,"ct":78.2,"act":0.045,"cx":2.34,"cy":7.81,"sat":0.62}
        //   l   = avg luminance (0-255, Rec. 601)
        //   mx  = peak luminance in frame (0-255)
        //   ct  = RMS contrast (std-dev of luminance, 0-255)
        //   act = frame-to-frame activity (sum |dL| / N / 255, 0-1)
        //   cx, cy = luminance-weighted centroid (0..W-1, 0..H-1; 0 when dark)
        //   sat = mean HSV saturation (0-1)
        if (pipeline_ && pipeline_->isValid()) {
            const FrameMetrics& fm = pipeline_->getFrameMetrics();
            line.print(F(",\"v\":{\"l\":"));
            line.printFloat(fm.getAvgL(), 1);
            line.print(F(",\"mx\":"));
            line.printFloat(fm.getMaxL(), 0);
            line.print(F(",\"ct\":"));
            line.printFloat(fm.getRmsContrast(), 1);
            line.print(F(",\"act\":"));
            line.printFloat(fm.getActivity(), 3);
            line.print(F(",\"cx\":"));
            line.printFloat(fm.getCentroidX(), 2);
            line.print(F(",\"cy\":"));
            line.printFloat(fm.getCentroidY(), 2);
            line.print(F(",\"sat\":"));
            line.printFloat(fm.getSatMean(), 2);
            line.print(F("}"));
        }

        line.println(F("}"));
        StreamCost::line().add(
            (DefaultHal::time().costTicks() - t0) / DefaultHal::time().costTicksPerUs(), millis());
        // streamRoom() reserved lineReserve for this line (STREAM_LINE_RESERVE, and the shadow record's while plshadow
        // is on): a longer one could stall mid-line again.
        BLINKY_ASSERT_ONCE(line.lastLineLength() <= lineReserve,
                           "SerialConsole: a stream line is longer than its reserve (STREAM_LINE_RESERVE)");
    }

    // Battery streaming at ~1Hz
    // cppcheck-suppress knownConditionTrueFalse  // always room off the nRF52840 (no SerialOut)
    if (battery_ && (now - batteryLastMs_ >= BATTERY_PERIOD_MS) && !streamRoom()) {
        batteryLastMs_ = now;  // skipped, counted (#23)
        streamLineDropped();
    } else if (battery_ && (now - batteryLastMs_ >= BATTERY_PERIOD_MS)) {
        batteryLastMs_ = now;

        // Output battery status JSON
        // Format: {"b":{"n":true,"c":false,"v":3.85,"p":72}}
        // n = connected (battery detected)
        // c = charging (true if charging)
        // v = voltage (in volts)
        // p = percent (0-100)
        line.print(F("{\"b\":{\"n\":"));
        line.print(battery_->isBatteryConnected() ? F("true") : F("false"));
        line.print(F(",\"c\":"));
        line.print(battery_->isCharging() ? F("true") : F("false"));
        line.print(F(",\"v\":"));
        line.printFloat(battery_->getVoltage(), 2);
        line.print(F(",\"p\":"));
        line.print(battery_->getPercent());
        line.println(F("}}"));
    }
}

// (handleEnsembleCommand removed v67 — BandFlux pipeline removed)
// "show nn" moved to handleBeatTrackingCommand
// "pulsenear"/"pulsefar" commands moved to handleBeatTrackingCommand
// "show detectors"/"show ensemble"/ensemble_*/detector_* commands deleted

// === LOG LEVEL COMMANDS ===
bool SerialConsole::handleLogCommand(const char* cmd) {
    // "log" - show current level
    if (strcmp(cmd, "log") == 0) {
        out_.print(F("Log level: "));
        switch (logLevel_) {
            case LogLevel::OFF:   out_.println(F("off")); break;
            case LogLevel::ERROR: out_.println(F("error")); break;
            case LogLevel::WARN:  out_.println(F("warn")); break;
            case LogLevel::INFO:  out_.println(F("info")); break;
            case LogLevel::DEBUG: out_.println(F("debug")); break;
        }
        return true;
    }

    // "log off" - disable logging
    if (strcmp(cmd, "log off") == 0) {
        logLevel_ = LogLevel::OFF;
        out_.println(F("OK log off"));
        return true;
    }

    // "log error" - errors only
    if (strcmp(cmd, "log error") == 0) {
        logLevel_ = LogLevel::ERROR;
        out_.println(F("OK log error"));
        return true;
    }

    // "log warn" - warnings and errors
    if (strcmp(cmd, "log warn") == 0) {
        logLevel_ = LogLevel::WARN;
        out_.println(F("OK log warn"));
        return true;
    }

    // "log info" - info and above (default)
    if (strcmp(cmd, "log info") == 0) {
        logLevel_ = LogLevel::INFO;
        out_.println(F("OK log info"));
        return true;
    }

    // "log debug" - all messages
    if (strcmp(cmd, "log debug") == 0) {
        logLevel_ = LogLevel::DEBUG;
        out_.println(F("OK log debug"));
        return true;
    }

    return false;
}

// === DEBUG CHANNEL COMMANDS ===
// Controls per-subsystem JSON debug output independently from log levels
bool SerialConsole::handleDebugCommand(const char* cmd) {
    // "debug" - show enabled channels
    if (strcmp(cmd, "debug") == 0) {
        out_.println(F("Debug channels:"));
        out_.print(F("  transient:  ")); out_.println(isDebugChannelEnabled(DebugChannel::TRANSIENT) ? F("ON") : F("off"));
        out_.print(F("  rhythm:     ")); out_.println(isDebugChannelEnabled(DebugChannel::RHYTHM) ? F("ON") : F("off"));
        out_.print(F("  audio:      ")); out_.println(isDebugChannelEnabled(DebugChannel::AUDIO) ? F("ON") : F("off"));
        out_.print(F("  generator:  ")); out_.println(isDebugChannelEnabled(DebugChannel::GENERATOR) ? F("ON") : F("off"));
        out_.print(F("  ensemble:   ")); out_.println(isDebugChannelEnabled(DebugChannel::ENSEMBLE) ? F("ON") : F("off"));
        return true;
    }

    // Helper lambda to parse channel name
    auto parseChannel = [](const char* name) -> DebugChannel {
        if (strcmp(name, "transient") == 0)  return DebugChannel::TRANSIENT;
        if (strcmp(name, "rhythm") == 0)     return DebugChannel::RHYTHM;
        if (strcmp(name, "audio") == 0)      return DebugChannel::AUDIO;
        if (strcmp(name, "generator") == 0)  return DebugChannel::GENERATOR;
        if (strcmp(name, "ensemble") == 0)   return DebugChannel::ENSEMBLE;
        if (strcmp(name, "all") == 0)        return DebugChannel::ALL;
        return DebugChannel::NONE;
    };

    // "debug <channel> on" or "debug <channel> off"
    // Also handles "debug all on/off" via parseChannel returning ALL
    if (strncmp(cmd, "debug ", 6) == 0) {
        const char* rest = cmd + 6;
        char channelName[16] = {0};
        const char* space = strchr(rest, ' ');

        if (space && static_cast<size_t>(space - rest) < sizeof(channelName)) {
            strncpy(channelName, rest, space - rest);
            channelName[space - rest] = '\0';

            DebugChannel channel = parseChannel(channelName);
            if (channel == DebugChannel::NONE) {
                out_.print(F("Unknown channel: "));
                out_.println(channelName);
                out_.println(F("Valid: transient, rhythm, audio, generator, ensemble, all"));
                return true;
            }

            const char* action = space + 1;
            if (strcmp(action, "on") == 0) {
                enableDebugChannel(channel);
                out_.print(F("OK debug "));
                out_.print(channelName);
                out_.println(F(" on"));
                return true;
            } else if (strcmp(action, "off") == 0) {
                disableDebugChannel(channel);
                out_.print(F("OK debug "));
                out_.print(channelName);
                out_.println(F(" off"));
                return true;
            } else {
                out_.print(F("Invalid action: "));
                out_.println(action);
                out_.println(F("Use 'on' or 'off'"));
                return true;
            }
        }

        out_.println(F("Usage: debug <channel> on|off"));
        out_.println(F("Channels: transient, rhythm, audio, generator, ensemble, all"));
        return true;
    }

    return false;
}

// === FAKE AUDIO COMMANDS ===
// Synthetic 120 BPM 4/4 dance pattern for visual design and debugging.
// Overrides real audio in renderFrame() when enabled.
bool SerialConsole::handleFakeAudioCommand(const char* cmd) {
    if (strncmp(cmd, "fakeaudio", 9) != 0) return false;

    const char* arg = cmd + 9;
    while (*arg == ' ') arg++;  // skip spaces

    if (*arg == '\0') {
        // "fakeaudio" — show current state
        out_.print(F("fakeaudio: "));
        out_.println(fakeAudio_ && fakeAudio_->isEnabled() ? F("ON") : F("off"));
        out_.println(F("Usage: fakeaudio on|off"));
        return true;
    }

    if (!fakeAudio_) {
        out_.println(F("ERROR: FakeAudio not available"));
        return true;
    }

    if (strcmp(arg, "on") == 0) {
        fakeAudio_->enable();
        out_.println(F("OK fakeaudio ON — 120 BPM 4/4 synthetic pattern active"));
        return true;
    }

    if (strcmp(arg, "off") == 0) {
        fakeAudio_->disable();
        out_.println(F("OK fakeaudio off"));
        return true;
    }

    out_.println(F("Usage: fakeaudio on|off"));
    return true;
}

// === BLE DIAGNOSTICS ===
bool SerialConsole::handleBleCommand(const char* cmd) {
    if (strncmp(cmd, "ble", 3) != 0) return false;

    const char* arg = cmd + 3;
    while (*arg == ' ') arg++;

#ifdef BLINKY_PLATFORM_NRF52840
    if (*arg == '\0') {
        // "ble" — show NUS and scanner status
        if (bleNus_) {
            bleNus_->printDiagnostics(out_);
        }
        if (bleScanner_) {
            bleScanner_->printDiagnostics(out_);
        }
        if (!bleNus_ && !bleScanner_) {
            out_.println(F("[BLE] Not initialized"));
        }
        return true;
    }

    if (strcmp(arg, "nus") == 0) {
        if (bleNus_) {
            bleNus_->printDiagnostics(out_);
        } else {
            out_.println(F("[BLE] NUS not initialized"));
        }
        return true;
    }

    if (strcmp(arg, "scan") == 0) {
        // "ble scan" — show what the scanner has seen
        if (bleScanner_) {
            out_.println(F("[BLE] Passive scan active (matching packets shown via 'ble')"));
            out_.print(F("[BLE] Total received: "));
            out_.println(bleScanner_->getPacketsReceived());
            if (bleScanner_->getPacketsReceived() > 0) {  // cppcheck-suppress knownConditionTrueFalse
                out_.print(F("[BLE] Last RSSI: "));
                out_.print(bleScanner_->getLastRssi());
                out_.println(F("dBm"));
            }
        } else {
            out_.println(F("[BLE] Scanner not initialized"));
        }
        return true;
    }
#elif defined(BLINKY_PLATFORM_ESP32S3)
    if (*arg == '\0' || strcmp(arg, "status") == 0 || strcmp(arg, "nus") == 0) {
        // "ble" / "ble status" / "ble nus": NUS state and its loss counters
        if (bleNus_) {
            bleNus_->printDiagnostics(out_);
        } else {
            out_.println(F("[BLE] NUS not initialized"));
        }
        return true;
    }

    if (strncmp(arg, "broadcast", 9) == 0) {
        // Off on the S3 until fleet broadcast is redesigned: the old advertiser replaced
        // the NUS advertising data and held the loop ~150 ms per packet.
        out_.println(F("{\"error\":\"ble broadcast disabled on the ESP32-S3 until fleet broadcast is redesigned\"}"));
        return true;
    }

    out_.println(F("Usage: ble [status|nus]"));
    return true;
#endif

    out_.println(F("Usage: ble [scan|status|broadcast <payload>]"));
    return true;
}

// === WIFI COMMANDS (none: Wi-Fi is off) ===
// The ESP32-S3's Wi-Fi TCP command server took the full console, unauthenticated, from
// anyone on the network, so it is gone from the build along with the credential
// commands that started it. The radio stays off on both platforms (BLE only on the
// S3). A real, authenticated network design comes later (docs/NEXTGEN_ESP32S3_PLAN.md).
bool SerialConsole::handleWifiCommand(const char* cmd) {
    if (strncmp(cmd, "wifi", 4) != 0) return false;

    const char* arg = cmd + 4;
    while (*arg == ' ') arg++;

#ifdef BLINKY_PLATFORM_ESP32S3
    (void)arg;
    out_.println(F("{\"error\":\"wifi disabled: no network command server until an authenticated design lands\"}"));
    return true;
#else
    // WiFi not available on nRF52840
    out_.println(F("[WiFi] Not available on this platform"));
    return true;
#endif
}

// === TRACKER COMMANDS (AudioTracker) ===
bool SerialConsole::handleBeatTrackingCommand(const char* cmd) {
    if (!audioCtrl_) return false;

    // "show nn" - NN diagnostics
    if (strcmp(cmd, "show nn") == 0) {
        out_.print(F("Onset detector: "));
        out_.println(audioCtrl_->getOnsetDetectorName());
#if !BLINKY_ONSET_NN_ENABLED
        out_.println(F("NN disabled by build (BLINKY_ONSET_NN_ENABLED=0): onsets from spectral flux"));
#endif
        audioCtrl_->getFrameOnsetNN().printDiagnostics(out_);
        return true;
    }

    // "show visual" — snapshot of the visual-layer metrics computed in
    // RenderPipeline. Same fields as the streaming "v" block but emitted
    // as a single JSON line on demand, for agents that don't want to
    // spin up a continuous stream.
    if (strcmp(cmd, "show visual") == 0) {
        if (!pipeline_ || !pipeline_->isValid()) {
            out_.println(F("ERROR: render pipeline not initialized"));
            return true;
        }
        const FrameMetrics& fm = pipeline_->getFrameMetrics();
        out_.print(F("{\"l\":"));     out_.print(fm.getAvgL(), 1);
        out_.print(F(",\"mx\":"));    out_.print(fm.getMaxL(), 0);
        out_.print(F(",\"ct\":"));    out_.print(fm.getRmsContrast(), 1);
        out_.print(F(",\"act\":"));   out_.print(fm.getActivity(), 3);
        out_.print(F(",\"cx\":"));    out_.print(fm.getCentroidX(), 2);
        out_.print(F(",\"cy\":"));    out_.print(fm.getCentroidY(), 2);
        out_.print(F(",\"sat\":"));   out_.print(fm.getSatMean(), 2);
        out_.println(F("}"));
        return true;
    }

    // "show beat" - tracker state
    if (strcmp(cmd, "show beat") == 0) {
        out_.println(F("=== AudioTracker (ACF+PLP) ==="));
        out_.print(F("BPM: "));
        out_.println(audioCtrl_->getCurrentBpm(), 1);
        out_.print(F("Phase: "));
        out_.println(audioCtrl_->getPlpPhase(), 3);
        out_.print(F("Periodicity: "));
        out_.println(audioCtrl_->getPeriodicityStrength(), 3);
        out_.print(F("Beat Count: "));
        out_.println(audioCtrl_->getBeatCount());
        out_.print(F("PLP Confidence: "));
        out_.println(audioCtrl_->getPlpConfidence(), 4);
        out_.print(F("PLP Pulse: "));
        out_.println(audioCtrl_->getPlpPulseValue(), 3);
        out_.print(F("ACF Peak: "));
        out_.println(audioCtrl_->getAcfPeakStrength(), 3);
        { const char* srcNames[] = {"flux", "bass", "nn"};
          out_.print(F("PLP Source: "));
          out_.println(srcNames[audioCtrl_->getPlpBestSource()]); }
        out_.print(F("Pulse: "));
        out_.println(audioCtrl_->getLastPulseStrength(), 3);
        out_.print(F("Onset Density: "));
        out_.print(audioCtrl_->getControl().onsetDensity, 1);
        out_.println(F(" /s"));
        out_.println();
        return true;
    }

    // "json rhythm" / "json beat" - JSON output for test automation
    if (strcmp(cmd, "json rhythm") == 0 || strcmp(cmd, "json beat") == 0) {
        out_.print(F("{\"bpm\":"));
        out_.print(audioCtrl_->getCurrentBpm(), 1);
        out_.print(F(",\"phase\":"));
        out_.print(audioCtrl_->getPlpPhase(), 3);
        out_.print(F(",\"periodicity\":"));
        out_.print(audioCtrl_->getPeriodicityStrength(), 3);
        out_.print(F(",\"beatCount\":"));
        out_.print(audioCtrl_->getBeatCount());
        out_.print(F(",\"rhythmStrength\":"));
        out_.print(audioCtrl_->getControl().rhythmStrength, 3);
        out_.print(F(",\"pulse\":"));
        out_.print(audioCtrl_->getLastPulseStrength(), 3);
        out_.print(F(",\"plpConf\":"));
        out_.print(audioCtrl_->getPlpConfidence(), 3);
        out_.print(F(",\"plpPulse\":"));
        out_.print(audioCtrl_->getPlpPulseValue(), 3);
        out_.print(F(",\"onsetDensity\":"));
        out_.print(audioCtrl_->getControl().onsetDensity, 1);
        out_.println(F("}"));
        return true;
    }

    // "json pattern" / "json slots" - compact JSON for test automation (v82)
    if (strcmp(cmd, "json pattern") == 0 || strcmp(cmd, "json slots") == 0) {
        out_.print(F("{\"active\":"));
        out_.print(audioCtrl_->getActiveSlotId());
        out_.print(F(",\"slots\":["));
        for (int i = 0; i < audioCtrl_->getSlotCount(); i++) {
            if (i > 0) out_.print(F(","));
            const PatternSlot& slot = audioCtrl_->getSlot(i);
            out_.print(F("{\"conf\":"));
            out_.print(slot.confidence, 3);
            out_.print(F(",\"bars\":"));
            out_.print(slot.totalBars);
            out_.print(F(",\"valid\":"));
            out_.print(slot.valid ? F("true") : F("false"));
            out_.print(F(",\"bb\":["));
            for (int j = 0; j < SLOT_BINS; j++) {
                if (j > 0) out_.print(F(","));
                out_.print(slot.bins[j], 3);
            }
            out_.print(F("]}"));
        }
        out_.println(F("]}"));
        return true;
    }

    // "reset pattern" / "reset slots" - zero all slot cache state (for test automation)
    if (strcmp(cmd, "reset pattern") == 0 || strcmp(cmd, "reset slots") == 0) {
        const bool ok = onListener([](void* t) { static_cast<AudioTracker*>(t)->resetSlots(); }, audioCtrl_);
        out_.println(ok ? F("OK") : F("ERROR"));
        return true;
    }

    // "show pattern" / "show slots" - pattern slot cache state (v82)
    if (strcmp(cmd, "show pattern") == 0 || strcmp(cmd, "show slots") == 0) {
        out_.println(F("=== Pattern Slot Cache ==="));
        out_.print(F("  Active Slot: "));
        out_.println(audioCtrl_->getActiveSlotId());
        out_.print(F("  PLP Confidence: "));
        out_.println(audioCtrl_->getPlpConfidence(), 3);
        out_.print(F("  BPM: "));
        out_.println(audioCtrl_->getCurrentBpm(), 1);
        for (int i = 0; i < audioCtrl_->getSlotCount(); i++) {
            const PatternSlot& slot = audioCtrl_->getSlot(i);
            out_.print(F("  Slot "));
            out_.print(i);
            out_.print(F(": "));
            if (!slot.valid) {
                out_.println(F("[empty]"));
                continue;
            }
            out_.print(F("conf="));
            out_.print(slot.confidence, 3);
            out_.print(F(" bars="));
            out_.print(slot.totalBars);
            out_.print(F(" age="));
            out_.print(slot.age);
            if (i == audioCtrl_->getActiveSlotId()) out_.print(F(" *ACTIVE*"));
            out_.print(F("\n    bins=["));
            for (int j = 0; j < SLOT_BINS; j++) {
                if (j > 0) out_.print(F(","));
                out_.print(slot.bins[j], 2);
            }
            out_.println(F("]"));
        }
        out_.println();
        return true;
    }

    // "show spectral" - spectral processing state
    if (strcmp(cmd, "show spectral") == 0) {
        const SharedSpectralAnalysis& spectral = audioCtrl_->getSpectral();
        out_.println(F("=== Spectral Processing ==="));
        out_.println(F("-- Compressor --"));
        out_.print(F("  Enabled: ")); out_.println(spectral.compressorEnabled ? "yes" : "no");
        out_.print(F("  Threshold: ")); out_.print(spectral.compThresholdDb, 1); out_.println(F(" dB"));
        out_.print(F("  Ratio: ")); out_.print(spectral.compRatio, 1); out_.println(F(":1"));
        out_.print(F("  Knee: ")); out_.print(spectral.compKneeDb, 1); out_.println(F(" dB"));
        out_.print(F("  Makeup: ")); out_.print(spectral.compMakeupDb, 1); out_.println(F(" dB"));
        out_.print(F("  Attack: ")); out_.print(spectral.compAttackTau * 1000.0f, 1); out_.println(F(" ms"));
        out_.print(F("  Release: ")); out_.print(spectral.compReleaseTau, 2); out_.println(F(" s"));
        out_.print(F("  Frame RMS: ")); out_.print(spectral.getFrameRmsDb(), 1); out_.println(F(" dB"));
        out_.print(F("  Smoothed Gain: ")); out_.print(spectral.getSmoothedGainDb(), 2); out_.println(F(" dB"));
        out_.println();
        return true;
    }

    // "json spectral" - spectral processing state as JSON (for test automation)
    if (strcmp(cmd, "json spectral") == 0) {
        const SharedSpectralAnalysis& spectral = audioCtrl_->getSpectral();
        out_.print(F("{\"compEnabled\":"));
        out_.print(spectral.compressorEnabled ? 1 : 0);
        out_.print(F(",\"compThreshDb\":"));
        out_.print(spectral.compThresholdDb, 1);
        out_.print(F(",\"compRatio\":"));
        out_.print(spectral.compRatio, 1);
        out_.print(F(",\"compKneeDb\":"));
        out_.print(spectral.compKneeDb, 1);
        out_.print(F(",\"compMakeupDb\":"));
        out_.print(spectral.compMakeupDb, 1);
        out_.print(F(",\"compAttackMs\":"));
        out_.print(spectral.compAttackTau * 1000.0f, 2);
        out_.print(F(",\"compReleaseS\":"));
        out_.print(spectral.compReleaseTau, 2);
        out_.print(F(",\"rmsDb\":"));
        out_.print(spectral.getFrameRmsDb(), 1);
        out_.print(F(",\"gainDb\":"));
        out_.print(spectral.getSmoothedGainDb(), 2);
        out_.println(F("}"));
        return true;
    }

    return false;
}

// === LOGGING HELPERS ===
// These are static methods — use instance_->out_ when available, fall back to Serial.
// One write per line (SerialLine): the config writer task logs through these too, and a
// line it prints must not split a reply the loop is printing, nor be split by one.
void SerialConsole::logDebug(const __FlashStringHelper* msg) {
    if (getGlobalLogLevel() >= LogLevel::DEBUG) {
        SerialLine::write(instance_ ? (Print&)instance_->out_ : Serial, "[DEBUG] ", reinterpret_cast<const char*>(msg));
    }
}

void SerialConsole::logInfo(const __FlashStringHelper* msg) {
    if (getGlobalLogLevel() >= LogLevel::INFO) {
        SerialLine::write(instance_ ? (Print&)instance_->out_ : Serial, "[INFO] ", reinterpret_cast<const char*>(msg));
    }
}

void SerialConsole::logWarn(const __FlashStringHelper* msg) {
    if (getGlobalLogLevel() >= LogLevel::WARN) {
        SerialLine::write(instance_ ? (Print&)instance_->out_ : Serial, "[WARN] ", reinterpret_cast<const char*>(msg));
    }
}

void SerialConsole::logError(const __FlashStringHelper* msg) {
    if (getGlobalLogLevel() >= LogLevel::ERROR) {
        SerialLine::write(instance_ ? (Print&)instance_->out_ : Serial, "[ERROR] ", reinterpret_cast<const char*>(msg));
    }
}

// === SIGNED OTA COMMANDS ===
// Signed OTA only (ota/OtaUpdater.h: QspiOtaStaging on the nRF52840, EspOtaUpdater on the
// ESP32-S3; docs/WEB_FLASHER.md, docs/ESP32S3_OTA.md): replies are one
// "OK ota ..." / "ERR ota <reason>" line, or one JSON line for `ota status`.
bool SerialConsole::handleOtaCommand(const char* cmd) {
    if (strncmp(cmd, "ota ", 4) != 0 && strcmp(cmd, "ota") != 0) return false;

    const char* sub = cmd + 3;
    while (*sub == ' ') sub++;

    // Lazy-init on the first ota command (QSPI on the nRF52840, the other app slot on the S3)
    if (!ota_) {
        ota_ = new OtaUpdater();
        if (!ota_->begin()) {
            out_.print(F("ERR ota "));
            out_.println(OtaUpdater::initError());
            delete ota_;
            ota_ = nullptr;
            return true;
        }
    }

    if (strcmp(sub, "status") == 0) {
        uint16_t mtu = 0;
        if (bleNus_) mtu = bleNus_->currentMtu();
        ota_->printStatusJson(out_, mtu);
        return true;
    }

    if (strncmp(sub, "manifest ", 9) == 0) {
        const char* hex = sub + 9;
        while (*hex == ' ') hex++;
        ota_->beginSigned(hex, out_);
        return true;
    }

    // "ota chunk <offset> <crc16_hex> <base64>"
    if (strncmp(sub, "chunk ", 6) == 0) {
        const char* p = sub + 6;
        char* end = nullptr;
        uint32_t offset = strtoul(p, &end, 10);
        if (end == p || *end != ' ') {
            out_.println(F("ERR ota bad-offset"));
            return true;
        }
        p = end + 1;
        uint32_t crc = strtoul(p, &end, 16);
        if (end == p || *end != ' ' || crc > 0xFFFF) {
            out_.println(F("ERR ota bad-crc-field"));
            return true;
        }
        ota_->writeChunkSigned(offset, (uint16_t)crc, end + 1, out_);
        return true;
    }

    if (strcmp(sub, "commit") == 0) {
        if (configStorage_) configStorage_->flushPendingSave();  // reset follows (#191)
        ota_->commitSigned(out_, bleNus_);
        return true;  // Never reached if the commit succeeds (device resets)
    }

    if (strcmp(sub, "abort") == 0) {
        ota_->abort(out_);
        return true;
    }

    if (strcmp(sub, "selftest") == 0) {
        ota_->selfTest(out_);
        return true;
    }

    out_.println(F("OTA commands (signed images only):"));
    out_.println(F("  ota status                     JSON state"));
    out_.println(F("  ota manifest <hex>             signed manifest, prepares the target"));
    out_.println(F("  ota chunk <off> <crc16> <b64>  in-order image chunk"));
    out_.println(F("  ota commit                     verify + apply (device resets)"));
    out_.println(F("  ota abort                      drop a partial image"));
    out_.println(F("  ota selftest                   copy running firmware to the target, verify"));
    return true;
}
