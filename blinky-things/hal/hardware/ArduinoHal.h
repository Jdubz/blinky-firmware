#pragma once
#include "../interfaces/IGpio.h"
#include "../interfaces/IAdc.h"
#include "../interfaces/ISystemTime.h"
#include "../Platform.h"
#include <Arduino.h>
#ifdef BLINKY_PLATFORM_NRF52840
#include "../nrf52840/CostClock.h"
#endif

/**
 * ArduinoGpio - IGpio implementation for Arduino platforms
 */
class ArduinoGpio : public IGpio {
public:
    void pinMode(int pin, uint8_t mode) override {
        switch (mode) {
            case INPUT_MODE:
                ::pinMode(pin, INPUT);
                break;
            case OUTPUT_MODE:
                ::pinMode(pin, OUTPUT);
                break;
            case INPUT_PULLUP_MODE:
                ::pinMode(pin, INPUT_PULLUP);
                break;
        }
    }

    void digitalWrite(int pin, uint8_t value) override {
        ::digitalWrite(pin, value == HIGH_LEVEL ? HIGH : LOW);
    }

    int digitalRead(int pin) const override {
        return ::digitalRead(pin) == HIGH ? HIGH_LEVEL : LOW_LEVEL;
    }
};

/**
 * ArduinoAdc - IAdc implementation for Arduino platforms
 */
class ArduinoAdc : public IAdc {
private:
    uint8_t currentBits_ = 10; // Default to 10-bit for Arduino

public:
    // Both cores implement analogReadResolution().
    void setResolution(uint8_t bits) override {
        currentBits_ = bits;
        analogReadResolution(bits);
    }

    void setReference(uint8_t reference) override {
        if (reference == REF_INTERNAL_2V4) {
#ifdef BLINKY_PLATFORM_NRF52840
            // AR_INTERNAL: the 0.6 V reference x 6 (0..3.6 V). Not AR_INTERNAL_2_4: the
            // old `#elif defined(AR_INTERNAL_2_4)` never matched (it is an enum in the
            // Seeeduino core, wiring_analog.h, not a macro), so this is what every build
            // has run; Platform::Battery::VREF_2V4 (2.76, measured) was calibrated on it.
            analogReference(AR_INTERNAL);
#elif defined(BLINKY_PLATFORM_ESP32S3)
            // No configurable ADC reference on the ESP32-S3.
#endif
        }
    }

    uint16_t analogRead(int pin) override {
        return ::analogRead(pin);
    }
};

/**
 * ArduinoSystemTime - ISystemTime implementation for Arduino platforms
 */
class ArduinoSystemTime : public ISystemTime {
public:
    uint32_t millis() const override {
        return ::millis();
    }

    uint32_t micros() const override {
        return ::micros();
    }

#if defined(BLINKY_PLATFORM_NRF52840)
    // The fine cost clock is TIMER4 at 16 MHz (hal/nrf52840/CostClock.h), not the DWT cycle counter: the core's
    // micros() is DWT->CYCCNT / 64 whenever the cycle counter is on, and the FreeRTOS tick (~977 us steps) only while
    // it is off, so turning it on (#320) moved every micros() in the firmware to a 67 s wrap off millis()'s base.
    bool beginCostClock() override {
        return nrf52840::CostClock::begin() != nrf52840::CostClock::Status::TimerDead;
    }
    uint32_t costTicks() const override { return nrf52840::CostClock::now(); }
    uint32_t costTicksPerUs() const override { return nrf52840::CostClock::kTicksPerUs; }
    // EXCCNT: cycles of exception entry/exit overhead, 8 bits, on without the cycle counter (CostClock). Any interrupt
    // that lands moves it by its entry and exit cycles (about 24), so a span whose reads differ was preempted. Known
    // only once begin() saw it move.
    uint32_t costExceptions() const override { return nrf52840::CostClock::exceptions(); }
    bool costExceptionsKnown() const override { return nrf52840::CostClock::exceptionsKnown(); }
#endif

    void delay(uint32_t ms) override {
        ::delay(ms);
    }

    void delayMicroseconds(uint32_t us) override {
        ::delayMicroseconds(us);
    }

    void disableInterrupts() override {
        noInterrupts();  // Arduino macro — no :: prefix so ESP32 do-while expansion works
    }

    void enableInterrupts() override {
        interrupts();    // Arduino macro — no :: prefix so ESP32 do-while expansion works
    }
};
