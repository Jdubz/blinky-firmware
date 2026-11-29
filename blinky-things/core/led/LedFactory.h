#pragma once

#include <Arduino.h>
#include <new>
#include "../../hal/interfaces/ILedStrip.h"
#include "../../hal/hardware/CompositeLedStrip.h"
#include "../../inputs/SerialOut.h"  // BLINKY_SERIAL (#23)

/**
 * LedFactory — builds the device's LED strip from its config, on either platform. Strip is
 * the platform's StagedFrameStrip back end (DefaultHal's PlatformLedStrip).
 *
 * Multi-strand: when pin2 is non-zero, the pixels split evenly across two strands, each on
 * its own peripheral (PWM on the nRF52840, RMT channel on the S3). CompositeLedStrip routes
 * 0..N/2-1 to strand 1 (pin) and N/2..N-1 to strand 2 (pin2); the renderer sees one strip
 * of N pixels, and the two wires run concurrently.
 *
 * If the count is odd (no even split), or either strand (or the composite) can't be built,
 * the whole count goes on pin alone, with a [FALLBACK] line saying why and `degraded` set:
 * json info reports `ledMode: "degraded"` (the mode it runs), so the fleet console sees it
 * without log triage (PR #139 review). Recovery if this path crashes mid-init:
 * RebootFrequencyCounter's quarantine invalidates the config (safe mode next boot).
 *
 * Returns nullptr when even the single strand can't be built (logged); the caller halts.
 */
namespace LedFactory {

template <class Strip>
ILedStrip* create(uint16_t numLeds, int16_t pin, int16_t pin2, uint32_t ledType, bool& degraded) {
    degraded = false;
    if (pin2 != 0 && (numLeds % 2 != 0)) {
        BLINKY_SERIAL.print(F("[FALLBACK] ledPin2 "));
        BLINKY_SERIAL.print(pin2);
        BLINKY_SERIAL.print(F(" set but the LED count "));
        BLINKY_SERIAL.print(numLeds);
        BLINKY_SERIAL.print(F(" is odd (two strands need an even split): all on "));
        BLINKY_SERIAL.print(Strip::pinLabel());
        BLINKY_SERIAL.print(pin);
        BLINKY_SERIAL.println(F(", ledMode degraded"));
        degraded = true;
    } else if (pin2 != 0) {
        const uint16_t halfLeds = numLeds / 2;
        BLINKY_SERIAL.print(F("[INFO] Multi-strand init: "));
        BLINKY_SERIAL.print(halfLeds);
        BLINKY_SERIAL.print(F(" LEDs on "));
        BLINKY_SERIAL.print(Strip::pinLabel());
        BLINKY_SERIAL.print(pin);
        BLINKY_SERIAL.print(F(" + "));
        BLINKY_SERIAL.print(halfLeds);
        BLINKY_SERIAL.print(F(" LEDs on "));
        BLINKY_SERIAL.print(Strip::pinLabel());
        BLINKY_SERIAL.println(pin2);

        Strip* s1 = new(std::nothrow) Strip(halfLeds, pin, ledType);
        Strip* s2 = new(std::nothrow) Strip(halfLeds, pin2, ledType);
        const bool ok1 = s1 && s1->isValid();
        const bool ok2 = s2 && s2->isValid();
        if (ok1 && ok2) {
            auto* composite = new(std::nothrow) CompositeLedStrip(s1, s2);
            if (composite) {
                BLINKY_SERIAL.println(F("[INFO]   composite wrap OK"));
                return composite;
            }
            BLINKY_SERIAL.println(F("[ERROR] CompositeLedStrip alloc failed — falling back to single-strand"));
        } else {
            BLINKY_SERIAL.print(F("[ERROR] strand alloc/validity failed (strand 1 "));
            BLINKY_SERIAL.print(ok1 ? F("ok") : F("FAILED"));
            BLINKY_SERIAL.print(F(", strand 2 "));
            BLINKY_SERIAL.print(ok2 ? F("ok") : F("FAILED"));
            BLINKY_SERIAL.println(F(") — falling back to single-strand"));
        }
        delete s1;
        delete s2;
        degraded = true;
    }

    Strip* strip = new(std::nothrow) Strip(numLeds, pin, ledType);
    if (!strip || !strip->isValid()) {
        delete strip;
        return nullptr;
    }
    BLINKY_SERIAL.print(F("[INFO] LED driver: "));
    BLINKY_SERIAL.print(Strip::name());
    BLINKY_SERIAL.print(F(" (async, "));
    BLINKY_SERIAL.print(numLeds);
    BLINKY_SERIAL.println(degraded ? F(" LEDs, DEGRADED — multi-strand requested but fell back to single)")
                                   : F(" LEDs)"));
    return strip;
}

}  // namespace LedFactory
