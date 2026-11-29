#pragma once

/**
 * Platform.h - the one place that selects the platform.
 *
 * Translates the Arduino core's macros into BLINKY_PLATFORM_*. Everything else
 * branches on those, and includes this header itself (a file that tests
 * BLINKY_PLATFORM_* without it compiles as neither platform). No other file
 * tests ARDUINO_ARCH_*, ESP32, NRF52 or NRF52840_XXAA.
 *
 *   BLINKY_PLATFORM_NRF52840  Seeed XIAO nRF52840 Sense / Sense Plus, on the
 *                             Seeeduino nRF52 core (Adafruit-based; the mbed
 *                             core is not supported)
 *   BLINKY_PLATFORM_ESP32S3   Seeed XIAO ESP32-S3 Sense (arduino-esp32 3.x)
 *
 * Host builds (tests/, blinky-simulator/) define ARDUINO_ARCH_NRF52 and
 * BLINKY_PLATFORM_NRF52840 on the command line.
 */

// ESP32-S3: the board macro (-DARDUINO_XIAO_ESP32S3 from the board definition) or
// the IDF target macro (sdkconfig.h). The bare ESP32 guard is last: it matches
// every ESP32 variant, and the S3 is the only one this project builds.
#if defined(CONFIG_IDF_TARGET_ESP32S3) || \
    defined(ARDUINO_SEEED_XIAO_ESP32S3) || defined(ARDUINO_XIAO_ESP32S3)
  #define BLINKY_PLATFORM_ESP32S3 1
#elif defined(ESP32)
  #define BLINKY_PLATFORM_ESP32S3 1

// nRF52840: the Seeeduino nRF52 core defines ARDUINO_ARCH_NRF52 (from its
// platform.txt), NRF52 and NRF52840_XXAA.
#elif defined(ARDUINO_ARCH_NRF52) || defined(NRF52) || defined(NRF52840_XXAA)
  #define BLINKY_PLATFORM_NRF52840 1

#else
  #error "Unsupported platform. Add detection to hal/Platform.h"
#endif

// `platform::` names the selected platform's HAL types (hal/nrf52840/, hal/esp32s3/), so
// code that combines them with a core/ policy names no platform:
//   using SafeBootWatchdog = BootGuard<platform::BootRegs, platform::Watchdog>;
#ifdef __cplusplus
#ifdef BLINKY_PLATFORM_NRF52840
namespace nrf52840 {}
namespace platform = nrf52840;
#elif defined(BLINKY_PLATFORM_ESP32S3)
namespace esp32s3 {}
namespace platform = esp32s3;
#endif
#endif
