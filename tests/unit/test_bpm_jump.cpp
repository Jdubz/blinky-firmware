/**
 * BpmJump unit tests (blinky-things/audio/BpmJump.h; coupled-rhythm plan 11) — native C++.
 *
 * The slot cache's reset on a tempo jump must fire in either direction. The check until 2026-12-07 measured the
 * smoothed BPM's step against 15% of the held BPM: on an increase that needs a decision more than 1 + 0.15 / (1 - s)
 * times the held BPM, and on a decrease it can never fire at s >= 0.85. The rule keeps the increase exactly and
 * mirrors it: a decision below held / factor fires.
 *
 *   - a decrease past the factor fires (it never did), at every smoothing the settings allow;
 *   - an increase fires exactly where the old check fired (away from the boundary's float rounding);
 *   - symmetric: x f(1 + e) and / f(1 + e) both fire, x f(1 - e) and / f(1 - e) neither;
 *   - period multiples at the factor itself (x2 and x1/2 at s = 0.85) don't fire, in either direction;
 *   - the must-fail variant (plan 3.3): the old check misses the decrease case.
 *
 * Compile and run (CI: pr-validation.yml, "Tracker Harness"):
 *   g++ -std=c++17 -Wall -Wextra -Werror -O1 -g -fsanitize=undefined -Iblinky-things tests/unit/test_bpm_jump.cpp \
 *     -o build/test_bpm_jump && build/test_bpm_jump
 */
#include <cmath>
#include <cstdio>
#include <initializer_list>

#include "audio/BpmJump.h"

static int g_failed = 0;
#define EXPECT(cond, ...) do { if (!(cond)) { g_failed++; std::printf("  FAIL %s:%d ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

// The check that stood until 2026-12-07 (AudioTracker::acfDecide): the smoothed BPM's step against 15% of the held.
static bool oldRule(float held, float decision, float s) {
    const float smoothed = held * s + decision * (1.0f - s);
    return std::fabs(smoothed - held) / held > 0.15f;
}

static const float SMOOTHING[] = {0.5f, 0.7f, 0.85f, 0.9f, 0.99f};
static const float HELD[] = {15.0f, 32.0f, 64.0f, 128.0f, 174.0f, 200.0f};

static bool decreaseFires(bool (*rule)(float, float, float)) {
    // A drop from 128 to 50 BPM (a decision 0.39 of the held) at the default smoothing.
    return rule(128.0f, 50.0f, 0.85f);
}

int main() {
    std::printf("BpmJump\n");

    // A decrease past the factor fires, at every allowed smoothing.
    for (float s : SMOOTHING) {
        const float f = BpmJump::factor(s);
        for (float h : HELD) {
            EXPECT(BpmJump::resetsSlots(h, h / (f * 1.05f), s), "decrease h=%g s=%g", h, s);
            EXPECT(!BpmJump::resetsSlots(h, h / (f * 0.95f), s), "small decrease h=%g s=%g", h, s);
        }
    }
    EXPECT(decreaseFires(BpmJump::resetsSlots), "128 -> 50 BPM at s = 0.85");

    // An increase fires exactly where the old check fired, on a grid away from the boundary (+-1%).
    for (float s : SMOOTHING) {
        const float f = BpmJump::factor(s);
        for (float h : HELD) {
            for (int i = 0; i <= 400; i++) {
                const float r = 1.0f + 0.01f * i;  // decision / held, 1 .. 5
                if (std::fabs(r / f - 1.0f) < 0.01f) continue;
                EXPECT(BpmJump::resetsSlots(h, h * r, s) == oldRule(h, h * r, s), "increase h=%g r=%g s=%g", h, r, s);
            }
        }
    }

    // Symmetric in the ratio.
    for (float s : SMOOTHING) {
        const float f = BpmJump::factor(s);
        for (float e : {0.02f, 0.1f, 0.5f}) {
            EXPECT(BpmJump::resetsSlots(100.0f, 100.0f * f * (1 + e), s), "up past s=%g e=%g", s, e);
            EXPECT(BpmJump::resetsSlots(100.0f, 100.0f / (f * (1 + e)), s), "down past s=%g e=%g", s, e);
            EXPECT(!BpmJump::resetsSlots(100.0f, 100.0f * f * (1 - e * 0.5f), s), "up short s=%g e=%g", s, e);
            EXPECT(!BpmJump::resetsSlots(100.0f, 100.0f / (f * (1 - e * 0.5f)), s), "down short s=%g e=%g", s, e);
        }
    }
    EXPECT(std::fabs(BpmJump::factor(0.85f) - 2.0f) < 1e-5f, "factor at the default smoothing: %g", BpmJump::factor(0.85f));

    // Period multiples at the factor itself don't fire (x2 and x1/2 at s = 0.85), nor small moves.
    EXPECT(!BpmJump::resetsSlots(128.0f, 128.0f * 1.98f, 0.85f), "x1.98");
    EXPECT(!BpmJump::resetsSlots(128.0f, 128.0f / 1.98f, 0.85f), "/1.98");
    EXPECT(!BpmJump::resetsSlots(128.0f, 132.0f, 0.85f), "128 -> 132");
    EXPECT(!BpmJump::resetsSlots(128.0f, 124.0f, 0.85f), "128 -> 124");

    // The must-fail variant: the old check never fires on the decrease.
    EXPECT(!decreaseFires(oldRule), "the old check fired on a decrease: the decrease case can't tell the rules apart");
    for (float h : HELD) EXPECT(!oldRule(h, 15.0f, 0.85f), "old check fired going down to 15 BPM from %g", h);

    if (g_failed) {
        std::printf("BpmJump: %d FAILED\n", g_failed);
        return 1;
    }
    std::printf("BpmJump: all passed\n");
    return 0;
}
