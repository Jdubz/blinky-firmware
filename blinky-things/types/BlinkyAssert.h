#pragma once

/**
 * BlinkyAssert: runtime checks that make a bug visible.
 *
 * A failed check logs `[ASSERT] <message>` and counts (failCount, in `show errors`). The test box fails a build on any
 * such line. It never halts: a sealed device that resets on every bug ends in its bootloader.
 *
 * There is no fallback after a check (owner's rule, 2026-12-28): one code path, no substitute value, no other mode.
 *   - The data is wrong: say so, and let it go on. Replacing it with a 0 or a default hides how wrong things are.
 *   - Going on would write or read outside a buffer: say so, and refuse the operation (no write, no onset, no spawn).
 *   - It can be known at compile time: static_assert, not this.
 *
 *   BLINKY_ASSERT(index >= 0 && index < MAX, "setFoo: index out of range (refused)");
 *
 * NaN and Inf: finiteBits() (types/FiniteBits.h). isfinite() is compiled away on the nRF52840.
 */

#include <Arduino.h>

namespace BlinkyAssert {
    // Global error counter - monotonically increasing, never reset except by reboot
    extern volatile uint16_t failCount;

    // Called when assertion fails. Logs message, increments counter.
    void onFail(const __FlashStringHelper* msg);
}

// BLINKY_ASSERT(condition, "message") - logs and counts if condition is false
#define BLINKY_ASSERT(cond, msg) \
    do { if (!(cond)) ::BlinkyAssert::onFail(F(msg)); } while(0)

// BLINKY_ASSERT_ONCE: the same check for code that runs every frame. The message is logged once per call site; every
// failure counts, so `show errors` gives the rate.
#define BLINKY_ASSERT_ONCE(cond, msg) \
    do { \
        static bool _blinky_warned = false; \
        if (!(cond)) { \
            if (!_blinky_warned) { _blinky_warned = true; ::BlinkyAssert::onFail(F(msg)); } \
            else { ++::BlinkyAssert::failCount; } \
        } \
    } while(0)
