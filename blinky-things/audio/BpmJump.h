#pragma once
#include <math.h>

// When a tempo decision is a jump that invalidates the pattern slot cache (AudioTracker::acfDecide, resetSlots).
// Pure, so tests/unit/test_bpm_jump.cpp tests it without the tracker.
//
// The check that stood until 2026-12-07 fired when the smoothed BPM (bpm = s * held + (1 - s) * decision) moved by more
// than 15% of the held value in one decision. That step is (1 - s) * (decision - held), so on an increase it fired
// once the decision was more than 1 + 0.15 / (1 - s) times the held BPM (2 at the default s = 0.85), and on a decrease
// it could never fire at s >= 0.85: the smoothed BPM falls by at most (1 - s) of itself (coupled-rhythm plan 11).
// The rule is now the same factor in both directions: an increase fires exactly as before, and a decrease fires once
// the decision is below the held BPM divided by that factor.
namespace BpmJump {

constexpr float STEP = 0.15f;  // the old check's threshold on the smoothed step, which sets the factor

// The factor a decision must move the held BPM by. smoothing is the tracker's tempoSmoothing (validated 0.5-0.99,
// so the divisor is at least 0.01).
inline float factor(float smoothing) { return 1.0f + STEP / (1.0f - smoothing); }

inline bool resetsSlots(float heldBpm, float decisionBpm, float smoothing) {
    const float smoothed = heldBpm * smoothing + decisionBpm * (1.0f - smoothing);
    return fabsf(smoothed - heldBpm) / heldBpm > STEP;
}

}  // namespace BpmJump
