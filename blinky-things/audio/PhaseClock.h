#pragma once
#include <math.h>
#include <stdint.h>
#include "SharedSpectralAnalysis.h"

/**
 * The rhythm phase keeps ABSOLUTE time on the mic's sample clock.
 *
 * #261: the PLP phase used to advance one spectral frame per PROCESSED
 * frame. When the PDM ring overran, the dropped samples advanced nothing,
 * so the beat fell behind real time until the next phase correction. The
 * mic's read index counts every sample, dropped ones included, so the phase
 * now advances by the samples that actually elapsed.
 *
 * #260: renderers read the phase when they draw, up to one frame (plus the
 * PDM block not yet delivered) after the last processed frame. outputPhase()
 * extrapolates it to the moment of drawing.
 */
namespace PhaseClock {
    // Spectral frames are FFT_SIZE samples with no overlap (62.5 Hz at 16 kHz).
    constexpr float SAMPLES_PER_FRAME = static_cast<float>(SpectralConstants::FFT_SIZE);

    // Extrapolation never crosses an accent the tracker hasn't counted
    // (beatCount and the pattern stay consistent): it holds just below it
    // until the next frame advances the phase properly.
    constexpr float HOLD_BELOW_ACCENT = 0.9999f;

    // A render-time extrapolation covers the samples since the last frame
    // (< 1 frame) plus one undelivered PDM block (<= 512 samples). Beyond
    // that the audio path has stalled, and the phase should wait for it.
    constexpr uint32_t MAX_EXTRAPOLATE_SAMPLES = 4 * SpectralConstants::FFT_SIZE;

    // A frame can't really span more than this: only an overrun stretches
    // it, by the time the consumer was stalled. A larger span means the
    // sample index itself jumped (a mic restart), not that time passed.
    constexpr uint32_t MAX_FRAME_SPAN_SAMPLES =
        static_cast<uint32_t>(60.0f * SpectralConstants::SAMPLE_RATE);  // 60 s

    /**
     * Phase after advancing `phase` by `frames` at `periodFrames` per beat:
     * the wrapped phase in [0, 1) and how many accents were crossed. Constant
     * work for any span (a long overrun can cross several beats).
     */
    struct Advance {
        float phase;
        uint32_t accents;
    };

    inline Advance advance(float phase, float frames, float periodFrames) {
        float p = phase + frames / periodFrames;
        if (!(p >= 1.0f)) return {p, 0u};
        const float wraps = floorf(p);
        p -= wraps;
        if (p >= 1.0f) p = 0.0f;  // float rounding at an exact multiple
        return {p, static_cast<uint32_t>(wraps)};
    }

    // Two accents closer than this are one musical event: 50 ms, the tolerance every score of the coupled-rhythm plan
    // matches a hit within, and the one its pattern-lock anchors are deduplicated at (plan 4.26). No period the tracker
    // holds (20 frames or more) and no forward correction at a constant period (at least half a period on) puts a new
    // accent this close to the last one.
    constexpr float SAME_ACCENT_FRAMES = 0.050f * SpectralConstants::SAMPLE_RATE / SAMPLES_PER_FRAME;  // 3.125

    /**
     * Whether a forward phase correction across the accent counts a new accent. The cycle it implies began `back`
     * frames before this frame; the last cycle counted began `lastBack` frames before its own report, `sinceLast`
     * frames ago. A new accent only if the new cycle begins more than SAME_ACCENT_FRAMES after that one; otherwise
     * the correction re-estimates the accent already counted. Only a phase snap to another period gets there (its
     * phase error compares phases of two periods): breakbeat-drive snapped 80 -> 20 -> 80 frames at 8.9 s and counted
     * the accent of frame 557.2 again at frame 572, as one 2 frames earlier.
     */
    inline bool newAccent(int32_t sinceLast, float lastBack, float back) {
        return static_cast<float>(sinceLast) + lastBack - back > SAME_ACCENT_FRAMES;
    }

    /**
     * Whether the accent `ahead` frames after this frame, about to be crossed after a backward correction across the
     * accent, is the one already counted (so its crossing isn't counted again). The last cycle counted began
     * `lastBack` frames before its own report, `sinceLast` frames ago. At a constant period a correction moves the
     * phase by at most half a period, so the re-crossing comes at most half a period after that cycle began. After a
     * snap to another period it can be later: then it is a new accent (a snap 80 -> 20 frames 34 frames after the last
     * accent: until 2026-12-26 that beat and its cycle were lost).
     */
    inline bool sameAccentAhead(int32_t sinceLast, float lastBack, float ahead, float periodFrames) {
        return static_cast<float>(sinceLast) + lastBack + ahead <= 0.5f * periodFrames + SAME_ACCENT_FRAMES;
    }

    /** Spectral frames' worth of time in `samples` mic samples. */
    inline float framesFromSamples(uint32_t samples) {
        return static_cast<float>(samples) / SAMPLES_PER_FRAME;
    }

    /**
     * Phase at render time: `phase` (as of the last processed frame) plus
     * `samplesAhead` samples at `periodFrames` frames per beat. Monotonic in
     * samplesAhead, capped at MAX_EXTRAPOLATE_SAMPLES and held below 1.
     */
    inline float outputPhase(float phase, uint32_t samplesAhead, float periodFrames) {
        if (!(periodFrames > 1.0f)) return phase;
        if (samplesAhead > MAX_EXTRAPOLATE_SAMPLES) samplesAhead = MAX_EXTRAPOLATE_SAMPLES;
        const float p = phase + framesFromSamples(samplesAhead) / periodFrames;
        return (p < HOLD_BELOW_ACCENT) ? p : HOLD_BELOW_ACCENT;
    }
}
