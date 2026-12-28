#pragma once
#include <stdint.h>
#include "RenderClock.h"
#include "../audio/AudioControl.h"

/**
 * HitClock — catch-up for a hit's response in the body: seconds from the hit (AudioControl
 * onsetUs) to the time this frame is rendered for (RenderClock), 0 when the frame carries no
 * onset or no time. Bounded at 0.1 s. A generator that starts an envelope on an onset multiplies
 * by its own decay over this, so the response is where an instant reaction would have put it.
 */
namespace HitClock {
inline float since(const AudioControl& a) {
    // Only on the frame clock (both chips), where the late hit layer flashes first and the body takes
    // over from it. Free-running (the clock didn't start) a hit's response starts at full strength.
    if (!RenderClock::clocked()) return 0.0f;
    if (!(a.onset > 0.0f) || a.onsetUs == 0) return 0.0f;
    const int32_t d = static_cast<int32_t>(RenderClock::nowUs() - a.onsetUs);
    if (d <= 0) return 0.0f;
    return d > 100000 ? 0.1f : static_cast<float>(d) * 1e-6f;
}
}  // namespace HitClock
