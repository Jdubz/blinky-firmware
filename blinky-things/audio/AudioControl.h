#pragma once

#include <math.h>
#include <stdint.h>

/**
 * AudioControl - Unified audio control signal for visual generators
 *
 * Synthesizes all audio analysis into a handful of parameters.
 * Generators receive this struct and don't need to know about:
 * - Microphone processing
 * - FFT/spectral analysis
 * - BPM detection algorithms
 * - Beat tracking internals
 *
 * Memory: 36 bytes
 */
struct AudioControl {
    // === ENERGY ===
    // Overall audio energy level, smoothed and normalized (0.0 - 1.0)
    // Combines: mic level, bass mel energy, ODF peak-hold
    // Use for: Baseline intensity, brightness, activity level
    float energy = 0.0f;

    // === LEVEL ===
    // Loudness of whatever the mic hears, auto-ranged to 0.0 - 1.0 by
    // AdaptiveMic's window/range normalizer (no gate, no smoothing beyond
    // the normalizer's own peak/valley tracking). Swings the full range with
    // the music; room sound also registers, since nothing gates it.
    // Use for: continuous "breathing with the music" response (height,
    // brightness) where energy's built-in floor would compress the swing.
    float level = 0.0f;

    // === PULSE ===
    // Hit envelope (0.0 - 1.0): each detected onset raises it to the onset's
    // strength (the same 0-1 scale as `onset`), then it decays with a 150 ms
    // time constant (AudioTracker::pulseDecayMs, `pulsedecay`), short enough
    // that each drum hit is its own flash.
    // Use for: Sparks, flashes, bursts, event triggers
    float pulse = 0.0f;

    // === ONSET ===
    // Discrete onset event: strength (0-1) of the onset fired during this
    // update, 0 when none fired. Exactly one non-zero value per detected
    // percussive event (the picker's 32 ms minimum gap), so generators can
    // edge-trigger on `onset > 0` without thresholding the decaying `pulse`
    // envelope.
    // Use for: Bursts, flashes — one visual event per drum hit
    float onset = 0.0f;

    // When that onset happened: the esp_timer time (micros(), low 32 bits) its audio frame
    // completed, the audio side's best moment of the hit. Valid when onset > 0. Generators use it
    // to start a hit's response from the hit, not from the frame that first saw it (HitClock),
    // and the late hit layer to age its flash (render/HitLayer.h).
    uint32_t onsetUs = 0;

    // === PHASE ===
    // Rhythm-cycle phase (0.0 - 1.0), 0 = accent. Advances once per audio
    // frame at the detected (fractional) period and is pulled toward the
    // measured accent position; small corrections can move it backward.
    // Use for: Continuous phase-based modulation. For "a beat happened",
    // use beatCount — phase thresholds misfire when phase is corrected.
    float phase = 0.0f;

    // === BEAT COUNT ===
    // Increments exactly once per rhythm cycle (phase wrap), never
    // decrements, even across backward phase corrections.
    // Use for: Beat-synced events: `if (audio.beatCount != lastBeatCount)`
    uint16_t beatCount = 0;

    // === PLP PULSE ===
    // Extracted dominant energy pattern value at current phase position (0.0 - 1.0)
    // The actual repeating energy shape (sharp kick attacks, fast decays — not a
    // synthesized sinusoid). Extracted via epoch-folding at detected tempo period.
    // Scaled by rhythm presence (fades to 0 with no onsets); there is no cosine
    // fallback.
    // Use for: Pulsing effects, breathing animations, beat-synced modulation
    float plpPulse = 0.0f;

    // === RHYTHM STRENGTH ===
    // Confidence in detected rhythm pattern (0.0 - 1.0)
    // ACF periodicity strength x rhythm presence (onset recency). Measured: it
    // tells easy tracks from hard ones, not right moments from wrong ones within
    // a track (docs/COUPLED_RHYTHM_PLAN_2026_12.md section 9).
    // 0.0 = no rhythm detected (use organic behavior)
    // 1.0 = strong rhythm locked (use beat-synced behavior)
    // Use for: Choosing between music mode vs organic mode behavior
    float rhythmStrength = 0.0f;

    // === BEAT TRUST / BEAT GATE (coupled-rhythm plan 4a) ===
    // beatTrust: Q, the measured trust that the next cycle's kicks are predicted (fold peakiness and S3
    // repetition through maps fitted on the owner's reviews), x rhythm presence. 0-1.
    // beatGate: what beat-synced effects gate on. rhythmStrength by default; Q rescaled so each generator's
    // threshold opens the same share of the time when AudioTracker::beatGateTrust is on (setting beatgatetrust).
    float beatTrust = 0.0f;
    float beatGate = 0.0f;

    // === ONSET DENSITY ===
    // Smoothed onsets per second (EMA, typical range 0-10+)
    // Dance music: 2-6/s, ambient: 0-1/s, complex: 4-10/s
    // Use for: Content classification, organic/music mode blending
    float onsetDensity = 0.0f;

    // === CONVENIENCE METHODS ===

    /**
     * Get beat-synced pulse intensity for breathing/pulsing effects.
     * Returns the PLP extracted pattern value — the actual repeating energy
     * shape of the music. Peaks at rhythmically periodic positions.
     * When PLP confidence is low, falls back to cosine pulse.
     */
    inline float phaseToPulse() const {
        return plpPulse;
    }

    /**
     * The energy floor ("smolder"): hash-based deterministic noise in 0.12-0.20, so the
     * visuals keep a baseline of activity in silence. AudioTracker floors energy with it,
     * and the renderer's organic mode (core/audio/AudioBus, stale audio) uses it as the
     * energy, so a stalled listener looks like silence.
     */
    static inline float smolderEnergy(uint32_t nowMs) {
        uint32_t h = nowMs;
        h ^= h >> 16; h *= 0x45d9f3bU; h ^= h >> 16;
        return 0.12f + 0.08f * (h & 0xFF) * (1.0f / 255.0f);
    }
};
