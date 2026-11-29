#pragma once

#include "Platform.h"
#include "hardware/ArduinoHal.h"

// The platform picks each peripheral's type; the code that uses them is written once.
#ifdef BLINKY_PLATFORM_NRF52840
  #include "hardware/Nrf52PdmMic.h"
  #include "hardware/Nrf52PwmLedStrip.h"
  using PlatformPdmMic = Nrf52PdmMic;
  using PlatformLedStrip = Nrf52PwmLedStrip;   // LedFactory::create<PlatformLedStrip>()
#elif defined(BLINKY_PLATFORM_ESP32S3)
  #include "hardware/Esp32PdmMic.h"
  #include "hardware/Esp32RmtLedStrip.h"
  using PlatformPdmMic = Esp32PdmMic;
  using PlatformLedStrip = Esp32RmtLedStrip;
#endif

/**
 * DefaultHal - Pre-configured HAL instances for production use
 *
 * Provides global singleton instances of all HAL implementations.
 * Use these in the main sketch for minimal code changes.
 *
 * Usage:
 *   #include "hal/DefaultHal.h"
 *   BatteryMonitor battery(DefaultHal::gpio(), DefaultHal::adc(), DefaultHal::time());
 */
namespace DefaultHal {

    // Global singleton instances
    inline ArduinoGpio& gpio() {
        static ArduinoGpio instance;
        return instance;
    }

    inline ArduinoAdc& adc() {
        static ArduinoAdc instance;
        return instance;
    }

    inline ArduinoSystemTime& time() {
        static ArduinoSystemTime instance;
        return instance;
    }

    inline PlatformPdmMic& pdm() {
        static PlatformPdmMic instance;
        return instance;
    }

}  // namespace DefaultHal
