#pragma once

#include "../types/FiniteBits.h"

/**
 * The range of every stored setting that has one, at least what `set` accepts (inputs/SerialConsole.cpp). A record outside
 * them is corrupt (flash rot, a downgrade across an incompatible schema, a bad save path): nothing puts another value in
 * its place, and the device boots safe mode (ConfigStorage::settingsInRange, the sketch's setup()).
 *
 * D is ConfigStorage::ConfigData (a template so tests/unit/test_stored_ranges.cpp needs none of its includes).
 * bad(name, value, low, high) is called for each setting out of range; returns whether there was none.
 */
template <class D, class Bad>
bool storedSettingsInRange(const D& d, Bad bad) {
    bool ok = true;
    const auto in = [&](const char* name, float v, float lo, float hi) {
        if (finiteBits(v) && v >= lo && v <= hi) return true;
        ok = false;
        bad(name, v, lo, hi);
        return false;
    };
    in("baseSpawnChance", d.fire.baseSpawnChance, 0.0f, 1.0f);
    in("audioSpawnBoost", d.fire.audioSpawnBoost, 0.0f, 2.0f);

    in("p_bgdim", d.plasma.backgroundDim, 0.0f, 0.1f);
    in("p_orbbright", d.plasma.orbBrightness, 0.0f, 1.0f);
    in("p_orbradius", d.plasma.orbRadius, 0.05f, 0.5f);
    in("p_driftspeed", d.plasma.driftSpeed, 0.001f, 0.1f);
    in("p_pulsedecay", d.plasma.pulseDecay, 0.8f, 0.99f);
    in("p_pulsebright", d.plasma.pulseBrightness, 0.0f, 1.0f);
    in("p_pulseexpand", d.plasma.pulseExpand, 0.0f, 1.0f);

    in("peakTau", d.mic.peakTau, 0.5f, 10.0f);
    in("releaseTau", d.mic.releaseTau, 1.0f, 30.0f);

    // `set bpmmin` stops at 119, but took 120 until 2026-12-28: a stored 120 is good unless bpmMax is 120 too
    // (compared only once both are in range: under -Ofast a NaN can compare equal)
    const bool minOk = in("tracker.bpmMin", d.tracker.bpmMin, 10.0f, 120.0f);
    const bool maxOk = in("tracker.bpmMax", d.tracker.bpmMax, 120.0f, 240.0f);
    if (minOk && maxOk && d.tracker.bpmMin >= d.tracker.bpmMax) {
        ok = false;
        bad("tracker.bpmMin (equal to bpmMax)", d.tracker.bpmMin, 10.0f, 119.0f);
    }
    in("tracker.tempoSmooth", d.tracker.tempoSmoothing, 0.5f, 0.99f);
    in("tracker.actThresh", d.tracker.activationThreshold, 0.0f, 1.0f);
    in("tracker.pulseOnsetFloor", d.tracker.pulseOnsetFloor, 0.0f, 1.0f);
    in("tracker.odfContrast", d.tracker.odfContrast, 0.1f, 4.0f);
    in("tracker.fluxPeakWeight", d.tracker.fluxPeakWeight, 0.0f, 1.0f);
    in("tracker.odfPkDecay", d.tracker.odfPeakHoldDecay, 0.5f, 0.99f);
    in("tracker.eMicW", d.tracker.energyMicWeight, 0.0f, 1.0f);
    in("tracker.eMelW", d.tracker.energyMelWeight, 0.0f, 1.0f);
    in("tracker.eOdfW", d.tracker.energyOdfWeight, 0.0f, 1.0f);
    in("tracker.plpConfAlpha", d.tracker.plpConfAlpha, 0.01f, 0.5f);
    in("tracker.plpNovGain", d.tracker.plpNovGain, 0.1f, 5.0f);
    in("tracker.plpSigFloor", d.tracker.plpSignalFloor, 0.01f, 0.5f);
    in("tracker.plpVarSens", d.tracker.plpVarianceSens, 0.0f, 50.0f);
    in("tracker.plpDecay", d.tracker.plpDecayRate, 0.05f, 1.0f);
    in("tracker.bassFluxW", d.tracker.bassFluxWeight, 0.0f, 1.0f);
    in("tracker.midFluxW", d.tracker.midFluxWeight, 0.0f, 1.0f);
    in("tracker.highFluxW", d.tracker.highFluxWeight, 0.0f, 1.0f);
    in("tracker.acfPeriod", (float)d.tracker.acfPeriodMs, 50.0f, 500.0f);
    in("tracker.slotSwitch", d.tracker.slotSwitchThreshold, 0.50f, 0.95f);
    in("tracker.slotNew", d.tracker.slotNewThreshold, 0.20f, 0.60f);
    in("tracker.slotUpdate", d.tracker.slotUpdateRate, 0.05f, 0.40f);
    in("tracker.slotSaveConf", d.tracker.slotSaveMinConf, 0.20f, 0.80f);
    in("tracker.slotSeedBlend", d.tracker.slotSeedBlend, 0.30f, 0.95f);
    return ok;
}
