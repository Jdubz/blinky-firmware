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
 * One path per config: two strands or, with pin2 0, one. A strand or the composite that can't be built returns nullptr
 * (logged) and the caller halts; a two-strand device never runs on one strand. An odd LED count with pin2 set is refused
 * with the config (DeviceConfigLoader::validate). A config that keeps failing here ends in the quarantine, then safe
 * mode (RebootFrequencyCounter).
 */
namespace LedFactory {

template <class Strip>
ILedStrip* create(uint16_t numLeds, int16_t pin, int16_t pin2, uint32_t ledType) {
    if (pin2 == 0) {
        Strip* strip = new(std::nothrow) Strip(numLeds, pin, ledType);
        if (!strip || !strip->isValid()) {
            delete strip;
            return nullptr;
        }
        BLINKY_SERIAL.print(F("[INFO] LED driver: "));
        BLINKY_SERIAL.print(Strip::name());
        BLINKY_SERIAL.print(F(" (async, "));
        BLINKY_SERIAL.print(numLeds);
        BLINKY_SERIAL.println(F(" LEDs)"));
        return strip;
    }

    const uint16_t halfLeds = numLeds / 2;  // even: DeviceConfigLoader::validate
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
    ILedStrip* composite = ok1 && ok2 ? new(std::nothrow) CompositeLedStrip(s1, s2) : nullptr;
    if (composite) return composite;
    BLINKY_SERIAL.print(F("[ERROR] multi-strand init failed: strand 1 "));
    BLINKY_SERIAL.print(ok1 ? F("ok") : F("FAILED"));
    BLINKY_SERIAL.print(F(", strand 2 "));
    BLINKY_SERIAL.print(ok2 ? F("ok") : F("FAILED"));
    BLINKY_SERIAL.println(F(", composite FAILED"));
    delete s1;
    delete s2;
    return nullptr;
}

}  // namespace LedFactory
