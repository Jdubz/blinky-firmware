#pragma once
#include <stdint.h>

/**
 * ISystemTime - Abstract interface for system timing
 *
 * Used by multiple components for timing operations.
 * Enables unit testing with controllable time.
 */
class ISystemTime {
public:
    virtual ~ISystemTime() = default;

    // Timing queries (const - reading time doesn't modify state)
    virtual uint32_t millis() const = 0;
    virtual uint32_t micros() const = 0;

    // Fine cost timing (the rhythm signals' and the snare score's cost windows, json info rsUs / snUs): a free-running
    // counter and its ticks per microsecond. Differences are taken in ticks (uint32 wrap-safe), then divided. Default:
    // micros(). On the nRF52840 micros() is the FreeRTOS tick (~977 us steps), so ArduinoSystemTime counts the DWT's
    // CPU cycles there.
    virtual uint32_t costTicks() const { return micros(); }
    virtual uint32_t costTicksPerUs() const { return 1; }
    // Exceptions taken while a cost span runs: a counter that moves when an interrupt or exception lands (on the
    // nRF52840 the DWT's 8-bit exception-overhead cycle counter, EXCCNT). A span whose two reads differ was preempted:
    // its wall time includes an ISR. costExceptionsKnown() false: no such counter (every span counts as clean).
    virtual uint32_t costExceptions() const { return 0; }
    virtual bool costExceptionsKnown() const { return false; }

    // Delays
    virtual void delay(uint32_t ms) = 0;
    virtual void delayMicroseconds(uint32_t us) = 0;

    // Interrupt control
    virtual void disableInterrupts() = 0;
    virtual void enableInterrupts() = 0;
};
