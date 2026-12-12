#include "ConfigStorage.h"
#include "../inputs/SerialConsole.h"
#include "../audio/AudioTracker.h"
#include "../types/BlinkyAssert.h"
#include "../types/Version.h"

ConfigStorage::ConfigStorage() : valid_(false), dirty_(false), lastSaveMs_(0) {
    memset(&data_, 0, sizeof(data_));
}

void ConfigStorage::begin() {
    Backend::begin();  // nRF52840: LittleFS, the fresh-build check, the journal; ESP32-S3: NVS
    store_.setDebugLog(&SerialConsole::logDebug);
    store_.begin();    // the writer task (#191)

    if (loadFromFlash()) {
        Backend::reportLoaded(data_.device.deviceName, data_.device.isValid);
        valid_ = true;
    } else {
        Backend::reportDefaults();
        SerialConsole::logDebug(F("Using default config"));
        loadDefaults();
        valid_ = true;
    }
    // Boot, before the loop renders (nRF52840: the journal's erases and its
    // /config.bin copy, #49). The journal starts from what was loaded, or the defaults.
    stamp();
    store_.prepare(reinterpret_cast<const uint8_t*>(&data_));
}

void ConfigStorage::loadDeviceDefaults() {
    // Device config defaults - UNCONFIGURED state
    memset(&data_.device, 0, sizeof(StoredDeviceConfig));
    data_.device.isValid = false;  // No device configured - triggers safe mode
    strncpy(data_.device.deviceName, "UNCONFIGURED", sizeof(data_.device.deviceName) - 1);
    strncpy(data_.device.deviceId, "none", sizeof(data_.device.deviceId) - 1);
}

void ConfigStorage::loadSettingsDefaults() {
    // Settings defaults - called when SETTINGS_VERSION changes
    // Device config is preserved separately

    // Fire defaults (particle-based) - dimension-independent fractions (v69)
    // Values are multiplied by device dimensions at use-time.
    data_.fire.baseSpawnChance = 0.05f;   // density: expected sparks per crossDim-unit per frame
    data_.fire.audioSpawnBoost = 0.15f;   // additional density at max energy
    data_.fire.windVariation = 1.5f;        // × crossDim → curl turbulence amplitude
    data_.fire.drag = 0.985f;
    data_.fire.sparkVelocityMin = 0.33f;
    data_.fire.sparkVelocityMax = 0.67f;
    data_.fire.sparkSpread = 1.0f;
    data_.fire.organicTransientMin = 0.25f;
    data_.fire.thermalForce = 2.0f;         // × traversalDim → buoyancy LEDs/sec^2
    data_.fire.maxParticles = 0.75f;        // Pool sized at begin() only
    data_.fire.burstSparks = 0.5f;          // × crossDim → sparks per burst
    data_.fire.gridCoolRate = 0.88f;        // ~8-frame heat decay at 30fps
    data_.fire.buoyancyCoupling = 1.0f;     // Grid heat → plume upward reinforcement
    data_.fire.pressureCoupling = 0.5f;     // Lateral clustering toward hot columns
    data_.fire.defaultLifespan = 100;       // 1.0s (centiseconds)
    data_.fire.intensityMin = 150;
    data_.fire.intensityMax = 220;

    // Water defaults (particle-based) - dimension-independent fractions (v69)
    data_.water.baseSpawnChance = 0.8f;
    data_.water.audioSpawnBoost = 0.3f;
    data_.water.gravity = 1.67f;            // × traversalDim → downward acceleration
    data_.water.windBase = 0.0f;
    data_.water.windVariation = 0.2f;       // × crossDim → sway amplitude
    data_.water.drag = 0.995f;
    data_.water.dropVelocityMin = 0.4f;     // × traversalDim/sec
    data_.water.dropVelocityMax = 0.67f;    // × traversalDim/sec
    data_.water.dropSpread = 0.375f;        // × crossDim
    data_.water.splashVelocityMin = 0.27f;  // × traversalDim
    data_.water.splashVelocityMax = 0.53f;  // × traversalDim
    data_.water.organicTransientMin = 0.5f;
    data_.water.backgroundIntensity = 0.15f;
    data_.water.maxParticles = 0.5f;  // Fraction of numLeds (clamped to pool 30)
    data_.water.defaultLifespan = 90;
    data_.water.intensityMin = 80;
    data_.water.intensityMax = 200;
    data_.water.splashParticles = 0.75f; // × crossDim → particles per splash
    data_.water.splashIntensity = 120;

    // Plasma globe defaults (continuous field, replaces lightning)
    PlasmaGlobeParams plasmaDefaults;
    data_.plasma.backgroundDim = plasmaDefaults.backgroundDim;
    data_.plasma.orbBrightness = plasmaDefaults.orbBrightness;
    data_.plasma.orbRadius = plasmaDefaults.orbRadius;
    data_.plasma.driftSpeed = plasmaDefaults.driftSpeed;
    data_.plasma.pulseDecay = plasmaDefaults.pulseDecay;
    data_.plasma.pulseBrightness = plasmaDefaults.pulseBrightness;
    data_.plasma.pulseExpand = plasmaDefaults.pulseExpand;

    // Mic defaults (hardware-primary, window/range normalization)
    // Window/Range normalization (v72: AGC removed, gain fixed at platform default)
    // v72: changed from 1.0/3.0 to 2.0/5.0 — with fixed gain, slower tracking avoids
    // over-reacting to transients that the AGC would have absorbed. These values match
    // AdaptiveMic.h defaults and were tested on both nRF52840 and ESP32-S3.
    data_.mic.peakTau = 2.0f;        // 2s peak adaptation
    data_.mic.releaseTau = 5.0f;     // 5s peak release

    // (StoredMusicParams removed v76 — 312 bytes, 174 lines of dead AudioController defaults.
    //  See git history for v23-v75 content: CBSS, Bayesian fusion, octave checks,
    //  spectral processing, forward filter, particle filter, HMM, noise estimation, etc.)

    // AudioTracker defaults (v74+)
    data_.tracker.bpmMin = 15.0f;
    data_.tracker.bpmMax = 200.0f;
    data_.tracker.tempoSmoothing = 0.85f;
    data_.tracker.acfPeriodMs = 100;
    data_.tracker.activationThreshold = 0.3f;
    data_.tracker.pulseOnsetFloor = AudioTracker::PULSE_ONSET_FLOOR_DEFAULT;  // v99
    data_.tracker.odfContrast = 1.25f;
    data_.tracker.fluxPeakWeight = OnsetPeakLevel::WEIGHT_DEFAULT;  // v101
    data_.tracker.odfPeakHoldDecay = 0.85f;
    data_.tracker.energyMicWeight = 0.30f;
    data_.tracker.energyMelWeight = 0.30f;
    data_.tracker.energyOdfWeight = 0.40f;
    data_.tracker.plpActivation = 0.3f;
    data_.tracker.plpConfAlpha = 0.25f;
    data_.tracker.plpNovGain = 1.0f;
    data_.tracker.plpSignalFloor = 0.10f;
    data_.tracker.plpVarianceSens = 0.0f;
    data_.tracker.plpDecayRate = 0.2f;
    data_.tracker.bassFluxWeight = 0.5f;
    data_.tracker.midFluxWeight = 0.2f;
    data_.tracker.highFluxWeight = 0.3f;

    // Pattern slot cache (v82)
    data_.tracker.slotSwitchThreshold = 0.70f;
    data_.tracker.slotNewThreshold = 0.40f;
    data_.tracker.slotUpdateRate = 0.15f;
    data_.tracker.slotSaveMinConf = 0.25f;
    data_.tracker.slotSeedBlend = 0.70f;

    data_.brightness = 100;
}

void ConfigStorage::loadDefaults() {
    data_.magic = MAGIC_NUMBER;
    data_.deviceVersion = DEVICE_VERSION;
    data_.settingsVersion = SETTINGS_VERSION;

    loadDeviceDefaults();
    loadSettingsDefaults();
}

bool ConfigStorage::loadFromFlash() {
    // Zero-initialize so unread bytes (when file is smaller than current struct)
    // are deterministic rather than garbage stack values.
    ConfigData temp;
    memset(&temp, 0, sizeof(temp));

    // Minimum bytes required to read magic + both version fields + device config.
    // Device config lives immediately after the 4-byte header and must be fully
    // present for recovery to make sense.
    // cppcheck-suppress unreadVariable
    static const uint32_t MIN_DEVICE_BYTES =
        sizeof(uint16_t) +              // magic
        sizeof(uint8_t) +               // deviceVersion
        sizeof(uint8_t) +               // settingsVersion
        sizeof(StoredDeviceConfig);     // device config block

    // The backend's newest copy (nRF52840: the journal, or /config.bin when it
    // changed outside the journal; ESP32-S3: the NVS blob). It may be shorter than
    // sizeof(ConfigData) when the struct grew with a settings version bump.
    const uint32_t bytesRead = static_cast<uint32_t>(
        Backend::load(reinterpret_cast<uint8_t*>(&temp), sizeof(ConfigData)));

    // Nothing useful was read
    if (bytesRead < MIN_DEVICE_BYTES) return false;

    // Magic number mismatch: complete corruption, reset everything
    if (temp.magic != MAGIC_NUMBER) return false;

    // Start fresh with current defaults for both sections
    data_.magic = MAGIC_NUMBER;
    data_.deviceVersion = DEVICE_VERSION;
    data_.settingsVersion = SETTINGS_VERSION;

    // Handle device config version.
    // Device config bytes are always present as long as bytesRead >= MIN_DEVICE_BYTES
    // (checked above), so we only gate on version match, not on total file size.
    if (temp.deviceVersion == DEVICE_VERSION) {
        // Device config version matches - preserve it
        memcpy(&data_.device, &temp.device, sizeof(StoredDeviceConfig));
        SerialConsole::logDebug(F("Device config loaded from flash"));
    } else {
        // Device config version mismatch - use defaults (rare)
        loadDeviceDefaults();
        SerialConsole::logWarn(F("Device config version mismatch, using defaults"));
    }

    // Handle settings version.
    // Settings are only valid if both the version matches AND the file was large
    // enough to contain the full settings structs (i.e. not written by an older
    // firmware with a smaller ConfigData).
    // cppcheck-suppress unsignedLessThanZero
    if (temp.settingsVersion == SETTINGS_VERSION && bytesRead >= sizeof(ConfigData)) {
        // Settings version matches and file is the right size - preserve all settings
        memcpy(&data_.fire, &temp.fire, sizeof(StoredFireParams));
        memcpy(&data_.water, &temp.water, sizeof(StoredWaterParams));
        memcpy(&data_.plasma, &temp.plasma, sizeof(StoredPlasmaParams));
        memcpy(&data_.mic, &temp.mic, sizeof(StoredMicParams));
        // (StoredMusicParams memcpy removed v76 — struct deleted)
        memcpy(&data_.tracker, &temp.tracker, sizeof(StoredTrackerParams));
        data_.brightness = temp.brightness;
        SerialConsole::logDebug(F("Settings loaded from flash"));
    } else {
        // Settings version mismatch or struct grew - use defaults.
        // Device config was already recovered above.
        loadSettingsDefaults();
        SerialConsole::logWarn(F("Settings version mismatch, using defaults (device config preserved)"));
    }

    return true;
}

void ConfigStorage::stamp() {
    data_.magic = MAGIC_NUMBER;
    data_.deviceVersion = DEVICE_VERSION;
    data_.settingsVersion = SETTINGS_VERSION;
}

void ConfigStorage::saveToFlash() {
    stamp();
    store_.save(reinterpret_cast<const uint8_t*>(&data_));
}

void ConfigStorage::saveToFlashSync() {
    stamp();
    store_.saveSync(reinterpret_cast<const uint8_t*>(&data_));
}

bool ConfigStorage::flushPendingSave(uint32_t timeoutMs) {
    return store_.flush(timeoutMs);
}

void ConfigStorage::printStorageStatus(Print& out) const {
    Backend::printStatus(out);
}

bool ConfigStorage::quarantineDeviceConfig() {
    // Crash-loop recovery: blow away the `isValid` flag on the stored device
    // config, write to flash synchronously, and verify by re-reading. After
    // this call the caller is expected to reboot (either NVIC_SystemReset or
    // via the BLE DFU bootloader, nrf52840::CrashRecovery). On the next boot the
    // firmware sees no valid device config and falls through to safeMode —
    // the same path a freshly-flashed device takes when no config has ever
    // been uploaded.
    //
    // The caller (RebootFrequencyCounter::checkAndIncrement, on threshold)
    // is responsible for deciding when this fires. It must be rare —
    // wiping configs on transient blips would be worse than the disease.
    if (!data_.device.isValid) {
        // Already invalid; nothing to do.
        SerialConsole::logInfo(F("[QUARANTINE] device config already invalid; no-op"));
        return true;
    }

    SerialConsole::logError(F("[QUARANTINE] invalidating device config — next boot enters safeMode"));
    data_.device.isValid = false;

    // saveToFlashSync() logs internally on failure. Verify the
    // write by re-reading the config from flash and confirming `isValid` is
    // now false on the persisted copy. If the persisted copy still reads
    // valid, the write either failed outright or was rolled back — log it
    // loudly so the operator knows the next boot will replay the crash
    // instead of falling into safeMode.
    saveToFlashSync();

    // Re-read into a scratch struct without disturbing the in-RAM `data_`
    // (which other code paths may still depend on this boot session).
    //
    // Every copy the backend keeps must say invalid (nRF52840: the journal,
    // which this firmware loads, and /config.bin, which a pre-journal recovery
    // firmware loads, #49; ESP32-S3: the NVS blob). Pessimistic: a copy that
    // can't be read as far as the device config counts as still valid, so the
    // block below logs loudly and returns false. If we can't verify, it failed.
    bool persisted_valid = false;
    for (int i = 0; i < Backend::kCopies; i++) {
        ConfigData verify = {};
        const int n = Backend::readCopy(i, reinterpret_cast<uint8_t*>(&verify), sizeof(ConfigData));
        if (n < 0) continue;  // this copy isn't kept (the journal is off)
        const bool readable = static_cast<size_t>(n) >= offsetof(ConfigData, device) + sizeof(StoredDeviceConfig);
        persisted_valid = persisted_valid || !readable || verify.device.isValid;
    }

    // cppcheck-suppress knownConditionTrueFalse
    if (persisted_valid) {
        SerialConsole::logError(F("[QUARANTINE] FLASH WRITE DID NOT PERSIST — next "
                                  "boot will replay the crash. Recovery requires "
                                  "manual `factory` or BLE-DFU app reflash."));
        return false;
    }

    SerialConsole::logInfo(F("[QUARANTINE] flash write verified — safeMode armed"));
    return true;
}

void ConfigStorage::end() {
    Backend::end();  // ESP32-S3: closes the NVS handle (`reboot`, after flushPendingSave())
}

void ConfigStorage::loadConfiguration(FireParams& fireParams, WaterParams& waterParams, PlasmaGlobeParams& plasmaParams,
                                      AdaptiveMic& mic, AudioTracker* tracker) {
    // Validation helpers — clamp individual bad params to nearest bound.
    // Preserves all other settings instead of wiping everything.
    int fixedCount = 0;

    // Out-of-range stored config values are configuration corruption — flash
    // bit-rot, downgrade across an incompatible schema, or a bad save path.
    // Always log at ERROR (no opt-out) and bump the global error counter so
    // the corruption shows up in `show errors` even when WARN is gated off.
    // Clamp is the recovery path so the device boots with usable values; it
    // is not the silent-fallback path. See CLAUDE.md "No Silent Fallbacks".
    auto validateFloat = [&](float& value, float min, float max, const __FlashStringHelper* name) {
        if (value < min || value > max) {
            float clamped = value < min ? min : max;
            BLINKY_SERIAL.print(F("[ERROR] Corrupt config "));
            BLINKY_SERIAL.print(name);
            BLINKY_SERIAL.print(F(": "));
            BLINKY_SERIAL.print(value);
            BLINKY_SERIAL.print(F(" out of ["));
            BLINKY_SERIAL.print(min);
            BLINKY_SERIAL.print(F(", "));
            BLINKY_SERIAL.print(max);
            BLINKY_SERIAL.print(F("], clamped to "));
            BLINKY_SERIAL.println(clamped);
            BlinkyAssert::failCount++;
            value = clamped;
            fixedCount++;
        }
    };

    // Macro-based integer validator — works with uint8_t, uint16_t, uint32_t
    // (lambdas can't be templated in C++11)
    // Integer counterpart to validateFloat above. Same loud-failure rules:
    // ERROR-level log (no opt-out), bumps BlinkyAssert::failCount, then clamps
    // so the device still boots. See CLAUDE.md "No Silent Fallbacks".
    #define VALIDATE_INT(value, lo, hi, name) do { \
        if ((value) < (lo) || (value) > (hi)) { \
            auto _clamped = (value) < (lo) ? (lo) : (hi); \
            BLINKY_SERIAL.print(F("[ERROR] Corrupt config ")); \
            BLINKY_SERIAL.print(name); \
            BLINKY_SERIAL.print(F(": ")); \
            BLINKY_SERIAL.print(value); \
            BLINKY_SERIAL.print(F(" out of [")); \
            BLINKY_SERIAL.print(lo); \
            BLINKY_SERIAL.print(F(", ")); \
            BLINKY_SERIAL.print(hi); \
            BLINKY_SERIAL.print(F("], clamped to ")); \
            BLINKY_SERIAL.println(_clamped); \
            BlinkyAssert::failCount++; \
            (value) = _clamped; \
            fixedCount++; \
        } \
    } while(0)

    // Validate critical parameters - if out of range, use defaults
    validateFloat(data_.fire.baseSpawnChance, 0.0f, 1.0f, F("baseSpawnChance"));
    validateFloat(data_.fire.audioSpawnBoost, 0.0f, 2.0f, F("audioSpawnBoost"));

    // Validate window/range normalization parameters
    validateFloat(data_.mic.peakTau, 0.5f, 10.0f, F("peakTau"));
    validateFloat(data_.mic.releaseTau, 1.0f, 30.0f, F("releaseTau"));

    // (StoredMusicParams validation removed v76 — 174 lines of dead validation for
    //  CBSS, Bayesian, octave, spectral, noise estimation params. See git history.)

    if (fixedCount > 0) {
        BLINKY_SERIAL.print(F("[WARN] Fixed "));
        BLINKY_SERIAL.print(fixedCount);
        BLINKY_SERIAL.println(F(" bad config param(s) (other settings preserved)"));
    }

    // Debug: show loaded values
    if (SerialConsole::getGlobalLogLevel() >= LogLevel::DEBUG) {
        BLINKY_SERIAL.print(F("[DEBUG] baseSpawnChance=")); BLINKY_SERIAL.println(data_.fire.baseSpawnChance, 2);
    }

    fireParams.baseSpawnChance = data_.fire.baseSpawnChance;
    fireParams.audioSpawnBoost = data_.fire.audioSpawnBoost;
    fireParams.windVariation = data_.fire.windVariation;
    fireParams.drag = data_.fire.drag;
    fireParams.sparkVelocityMin = data_.fire.sparkVelocityMin;
    fireParams.sparkVelocityMax = data_.fire.sparkVelocityMax;
    fireParams.sparkSpread = data_.fire.sparkSpread;
    fireParams.organicTransientMin = data_.fire.organicTransientMin;
    fireParams.thermalForce = data_.fire.thermalForce;
    fireParams.maxParticles = data_.fire.maxParticles;
    fireParams.burstSparks = data_.fire.burstSparks;
    fireParams.gridCoolRate = data_.fire.gridCoolRate;
    fireParams.buoyancyCoupling = data_.fire.buoyancyCoupling;
    fireParams.pressureCoupling = data_.fire.pressureCoupling;
    fireParams.defaultLifespan = data_.fire.defaultLifespan;
    fireParams.intensityMin = data_.fire.intensityMin;
    fireParams.intensityMax = data_.fire.intensityMax;

    // === WATER PARAMETERS ===
    // Spawn behavior
    waterParams.baseSpawnChance = data_.water.baseSpawnChance;
    waterParams.audioSpawnBoost = data_.water.audioSpawnBoost;
    // Physics
    waterParams.gravity = data_.water.gravity;
    waterParams.windBase = data_.water.windBase;
    waterParams.windVariation = data_.water.windVariation;
    waterParams.drag = data_.water.drag;
    // Drop appearance
    waterParams.dropVelocityMin = data_.water.dropVelocityMin;
    waterParams.dropVelocityMax = data_.water.dropVelocityMax;
    waterParams.dropSpread = data_.water.dropSpread;
    // Splash behavior
    waterParams.splashVelocityMin = data_.water.splashVelocityMin;
    waterParams.splashVelocityMax = data_.water.splashVelocityMax;
    // Audio reactivity
    waterParams.organicTransientMin = data_.water.organicTransientMin;
    // Background
    waterParams.backgroundIntensity = data_.water.backgroundIntensity;
    // Lifecycle
    waterParams.defaultLifespan = data_.water.defaultLifespan;
    waterParams.intensityMin = data_.water.intensityMin;
    waterParams.intensityMax = data_.water.intensityMax;
    waterParams.splashParticles = data_.water.splashParticles;
    waterParams.splashIntensity = data_.water.splashIntensity;
    waterParams.maxParticles = data_.water.maxParticles;

    // === PLASMA GLOBE PARAMETERS ===
    validateFloat(data_.plasma.backgroundDim, 0.0f, 0.1f, F("p_bgdim"));
    validateFloat(data_.plasma.orbBrightness, 0.0f, 1.0f, F("p_orbbright"));
    validateFloat(data_.plasma.orbRadius, 0.05f, 0.5f, F("p_orbradius"));
    validateFloat(data_.plasma.driftSpeed, 0.001f, 0.1f, F("p_driftspeed"));
    validateFloat(data_.plasma.pulseDecay, 0.8f, 0.99f, F("p_pulsedecay"));
    validateFloat(data_.plasma.pulseBrightness, 0.0f, 1.0f, F("p_pulsebright"));
    validateFloat(data_.plasma.pulseExpand, 0.0f, 1.0f, F("p_pulseexpand"));

    plasmaParams.backgroundDim = data_.plasma.backgroundDim;
    plasmaParams.orbBrightness = data_.plasma.orbBrightness;
    plasmaParams.orbRadius = data_.plasma.orbRadius;
    plasmaParams.driftSpeed = data_.plasma.driftSpeed;
    plasmaParams.pulseDecay = data_.plasma.pulseDecay;
    plasmaParams.pulseBrightness = data_.plasma.pulseBrightness;
    plasmaParams.pulseExpand = data_.plasma.pulseExpand;

    // Window/Range normalization parameters (v72: AGC removed, only these remain)
    mic.peakTau = data_.mic.peakTau;
    mic.releaseTau = data_.mic.releaseTau;

    // AudioTracker params (v74)
    if (tracker) {
        // Validate tracker params
        validateFloat(data_.tracker.bpmMin, 10.0f, 120.0f, F("tracker.bpmMin"));
        validateFloat(data_.tracker.bpmMax, 120.0f, 240.0f, F("tracker.bpmMax"));
        // Cross-field: ensure bpmMin < bpmMax after individual clamping
        if (data_.tracker.bpmMin >= data_.tracker.bpmMax) {
            data_.tracker.bpmMin = 15.0f;
            data_.tracker.bpmMax = 200.0f;
            fixedCount++;
        }
        validateFloat(data_.tracker.tempoSmoothing, 0.5f, 0.99f, F("tracker.tempoSmooth"));
        validateFloat(data_.tracker.activationThreshold, 0.0f, 1.0f, F("tracker.actThresh"));
        validateFloat(data_.tracker.pulseOnsetFloor, 0.0f, 1.0f, F("tracker.pulseOnsetFloor"));
        validateFloat(data_.tracker.odfContrast, 0.1f, 4.0f, F("tracker.odfContrast"));
        validateFloat(data_.tracker.fluxPeakWeight, 0.0f, 1.0f, F("tracker.fluxPeakWeight"));
        validateFloat(data_.tracker.odfPeakHoldDecay, 0.5f, 0.99f, F("tracker.odfPkDecay"));
        validateFloat(data_.tracker.energyMicWeight, 0.0f, 1.0f, F("tracker.eMicW"));
        validateFloat(data_.tracker.energyMelWeight, 0.0f, 1.0f, F("tracker.eMelW"));
        validateFloat(data_.tracker.energyOdfWeight, 0.0f, 1.0f, F("tracker.eOdfW"));
        validateFloat(data_.tracker.plpActivation, 0.0f, 1.0f, F("tracker.plpAct"));
        validateFloat(data_.tracker.plpConfAlpha, 0.01f, 0.5f, F("tracker.plpConfAlpha"));
        validateFloat(data_.tracker.plpNovGain, 0.1f, 5.0f, F("tracker.plpNovGain"));
        validateFloat(data_.tracker.plpSignalFloor, 0.01f, 0.5f, F("tracker.plpSigFloor"));
        validateFloat(data_.tracker.plpVarianceSens, 0.0f, 50.0f, F("tracker.plpVarSens"));
        validateFloat(data_.tracker.plpDecayRate, 0.05f, 1.0f, F("tracker.plpDecay"));
        validateFloat(data_.tracker.bassFluxWeight, 0.0f, 1.0f, F("tracker.bassFluxW"));
        validateFloat(data_.tracker.midFluxWeight, 0.0f, 1.0f, F("tracker.midFluxW"));
        validateFloat(data_.tracker.highFluxWeight, 0.0f, 1.0f, F("tracker.highFluxW"));
        VALIDATE_INT(data_.tracker.acfPeriodMs, 50, 500, F("tracker.acfPeriod"));

        // Pattern slot cache (v82)
        validateFloat(data_.tracker.slotSwitchThreshold, 0.50f, 0.95f, F("tracker.slotSwitch"));
        validateFloat(data_.tracker.slotNewThreshold, 0.20f, 0.60f, F("tracker.slotNew"));
        validateFloat(data_.tracker.slotUpdateRate, 0.05f, 0.40f, F("tracker.slotUpdate"));
        validateFloat(data_.tracker.slotSaveMinConf, 0.20f, 0.80f, F("tracker.slotSaveConf"));
        validateFloat(data_.tracker.slotSeedBlend, 0.30f, 0.95f, F("tracker.slotSeedBlend"));

        // Copy to AudioTracker
        tracker->bpmMin = data_.tracker.bpmMin;
        tracker->bpmMax = data_.tracker.bpmMax;
        tracker->tempoSmoothing = data_.tracker.tempoSmoothing;
        tracker->acfPeriodMs = data_.tracker.acfPeriodMs;
        tracker->activationThreshold = data_.tracker.activationThreshold;
        tracker->pulseOnsetFloor = data_.tracker.pulseOnsetFloor;
        tracker->odfContrast = data_.tracker.odfContrast;
        tracker->fluxPeakWeight = data_.tracker.fluxPeakWeight;  // v101
        tracker->odfPeakHoldDecay = data_.tracker.odfPeakHoldDecay;
        tracker->energyMicWeight = data_.tracker.energyMicWeight;
        tracker->energyMelWeight = data_.tracker.energyMelWeight;
        tracker->energyOdfWeight = data_.tracker.energyOdfWeight;
        // plpActivation removed v83 (vestigial since v81 soft blend). Field kept in StoredTrackerParams for binary compat.
        tracker->plpConfAlpha = data_.tracker.plpConfAlpha;
        tracker->plpNovGain = data_.tracker.plpNovGain;
        tracker->plpSignalFloor = data_.tracker.plpSignalFloor;
        tracker->plpVarianceSens = data_.tracker.plpVarianceSens;
        tracker->plpDecayRate = data_.tracker.plpDecayRate;

        // Spectral flux weights go to SharedSpectralAnalysis via tracker accessor
        tracker->getSpectral().bassFluxWeight = data_.tracker.bassFluxWeight;
        tracker->getSpectral().midFluxWeight = data_.tracker.midFluxWeight;
        tracker->getSpectral().highFluxWeight = data_.tracker.highFluxWeight;

        // Pattern slot cache (v82)
        tracker->slotSwitchThreshold = data_.tracker.slotSwitchThreshold;
        tracker->slotNewThreshold = data_.tracker.slotNewThreshold;
        tracker->slotUpdateRate = data_.tracker.slotUpdateRate;
        tracker->slotSaveMinConf = data_.tracker.slotSaveMinConf;
        tracker->slotSeedBlend = data_.tracker.slotSeedBlend;
    }

    #undef VALIDATE_INT
}

void ConfigStorage::saveConfiguration(const FireParams& fireParams, const WaterParams& waterParams, const PlasmaGlobeParams& plasmaParams,
                                      const AdaptiveMic& mic, AudioTracker* tracker) {
    data_.fire.baseSpawnChance = fireParams.baseSpawnChance;
    data_.fire.audioSpawnBoost = fireParams.audioSpawnBoost;
    data_.fire.windVariation = fireParams.windVariation;
    data_.fire.drag = fireParams.drag;
    data_.fire.sparkVelocityMin = fireParams.sparkVelocityMin;
    data_.fire.sparkVelocityMax = fireParams.sparkVelocityMax;
    data_.fire.sparkSpread = fireParams.sparkSpread;
    data_.fire.organicTransientMin = fireParams.organicTransientMin;
    data_.fire.thermalForce = fireParams.thermalForce;
    data_.fire.maxParticles = fireParams.maxParticles;
    data_.fire.burstSparks = fireParams.burstSparks;
    data_.fire.gridCoolRate = fireParams.gridCoolRate;
    data_.fire.buoyancyCoupling = fireParams.buoyancyCoupling;
    data_.fire.pressureCoupling = fireParams.pressureCoupling;
    data_.fire.defaultLifespan = fireParams.defaultLifespan;
    data_.fire.intensityMin = fireParams.intensityMin;
    data_.fire.intensityMax = fireParams.intensityMax;

    // === WATER PARAMETERS ===
    // Spawn behavior
    data_.water.baseSpawnChance = waterParams.baseSpawnChance;
    data_.water.audioSpawnBoost = waterParams.audioSpawnBoost;
    // Physics
    data_.water.gravity = waterParams.gravity;
    data_.water.windBase = waterParams.windBase;
    data_.water.windVariation = waterParams.windVariation;
    data_.water.drag = waterParams.drag;
    // Drop appearance
    data_.water.dropVelocityMin = waterParams.dropVelocityMin;
    data_.water.dropVelocityMax = waterParams.dropVelocityMax;
    data_.water.dropSpread = waterParams.dropSpread;
    // Splash behavior
    data_.water.splashVelocityMin = waterParams.splashVelocityMin;
    data_.water.splashVelocityMax = waterParams.splashVelocityMax;
    // Audio reactivity
    data_.water.organicTransientMin = waterParams.organicTransientMin;
    // Background
    data_.water.backgroundIntensity = waterParams.backgroundIntensity;
    // Lifecycle
    data_.water.defaultLifespan = waterParams.defaultLifespan;
    data_.water.intensityMin = waterParams.intensityMin;
    data_.water.intensityMax = waterParams.intensityMax;
    data_.water.splashParticles = waterParams.splashParticles;
    data_.water.splashIntensity = waterParams.splashIntensity;
    data_.water.maxParticles = waterParams.maxParticles;

    // === PLASMA GLOBE PARAMETERS ===
    data_.plasma.backgroundDim = plasmaParams.backgroundDim;
    data_.plasma.orbBrightness = plasmaParams.orbBrightness;
    data_.plasma.orbRadius = plasmaParams.orbRadius;
    data_.plasma.driftSpeed = plasmaParams.driftSpeed;
    data_.plasma.pulseDecay = plasmaParams.pulseDecay;
    data_.plasma.pulseBrightness = plasmaParams.pulseBrightness;
    data_.plasma.pulseExpand = plasmaParams.pulseExpand;

    // Window/Range normalization (v72: AGC removed)
    data_.mic.peakTau = mic.peakTau;
    data_.mic.releaseTau = mic.releaseTau;

    // AudioTracker params (v74)
    if (tracker) {
        data_.tracker.bpmMin = tracker->bpmMin;
        data_.tracker.bpmMax = tracker->bpmMax;
        data_.tracker.tempoSmoothing = tracker->tempoSmoothing;
        data_.tracker.acfPeriodMs = tracker->acfPeriodMs;
        data_.tracker.activationThreshold = tracker->activationThreshold;
        data_.tracker.pulseOnsetFloor = tracker->pulseOnsetFloor;
        data_.tracker.odfContrast = tracker->odfContrast;
        data_.tracker.fluxPeakWeight = tracker->fluxPeakWeight;  // v101
        data_.tracker.odfPeakHoldDecay = tracker->odfPeakHoldDecay;
        data_.tracker.energyMicWeight = tracker->energyMicWeight;
        data_.tracker.energyMelWeight = tracker->energyMelWeight;
        data_.tracker.energyOdfWeight = tracker->energyOdfWeight;
        // plpActivation: vestigial field kept for binary compat, not saved from tracker
        data_.tracker.plpConfAlpha = tracker->plpConfAlpha;
        data_.tracker.plpNovGain = tracker->plpNovGain;
        data_.tracker.plpSignalFloor = tracker->plpSignalFloor;
        data_.tracker.plpVarianceSens = tracker->plpVarianceSens;
        data_.tracker.plpDecayRate = tracker->plpDecayRate;
        data_.tracker.bassFluxWeight = tracker->getSpectral().bassFluxWeight;
        data_.tracker.midFluxWeight = tracker->getSpectral().midFluxWeight;
        data_.tracker.highFluxWeight = tracker->getSpectral().highFluxWeight;

        // Pattern slot cache (v82)
        data_.tracker.slotSwitchThreshold = tracker->slotSwitchThreshold;
        data_.tracker.slotNewThreshold = tracker->slotNewThreshold;
        data_.tracker.slotUpdateRate = tracker->slotUpdateRate;
        data_.tracker.slotSaveMinConf = tracker->slotSaveMinConf;
        data_.tracker.slotSeedBlend = tracker->slotSeedBlend;
    }

    saveToFlash();
    dirty_ = false;
    lastSaveMs_ = millis();
}

void ConfigStorage::saveIfDirty(const FireParams& fireParams, const WaterParams& waterParams, const PlasmaGlobeParams& plasmaParams,
                                const AdaptiveMic& mic, AudioTracker* tracker) {
    // Trailing debounce (see markDirty): save once changes have been quiet
    // for 5 s. The old leading-edge form saved on the FIRST change and then
    // every 5 s during continued changes — a stall per step of a slider.
    if (dirty_ && (millis() - lastDirtyMs_ > 5000)) {
        saveConfiguration(fireParams, waterParams, plasmaParams, mic, tracker);
    }
}

void ConfigStorage::factoryReset() {
    SerialConsole::logInfo(F("Factory reset"));
    loadDefaults();
    saveToFlashSync();
}
