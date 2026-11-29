#pragma once
#include <stdint.h>
#include "../hal/interfaces/IGpio.h"
#include "../hal/interfaces/IAdc.h"
#include "../hal/interfaces/ISystemTime.h"
#include "../hal/PlatformConstants.h"
#include "../hal/Platform.h"

// Default pins for XIAO BLE / Sense (override via Config if your core differs).
// nRF52840: Arduino pin numbers on the Seeeduino core (its variant.h also defines
// PIN_VBAT 32). ESP32-S3: no onboard battery circuit, all -1 (battery monitoring off).
#ifndef PIN_VBAT
  #ifdef BLINKY_PLATFORM_NRF52840
    #define PIN_VBAT        32       // ADC input for VBAT divider - P0.31 = pin 32
  #elif defined(BLINKY_PLATFORM_ESP32S3)
    #define PIN_VBAT        (-1)     // No battery ADC on XIAO ESP32-S3
  #endif
#endif
#ifndef VBAT_ENABLE_PIN
  #ifdef BLINKY_PLATFORM_NRF52840
    #define VBAT_ENABLE_PIN 14       // LOW = enable divider to ADC, HIGH = disable
  #elif defined(BLINKY_PLATFORM_ESP32S3)
    #define VBAT_ENABLE_PIN (-1)     // No battery enable pin on XIAO ESP32-S3
  #endif
#endif

// HICHG (fast-charge) control:
#ifndef HICHG_PIN_DEFAULT
  #ifdef BLINKY_PLATFORM_NRF52840
    #define HICHG_PIN_DEFAULT 22
  #elif defined(BLINKY_PLATFORM_ESP32S3)
    #define HICHG_PIN_DEFAULT (-1)   // No charge control on XIAO ESP32-S3
  #endif
#endif

// CHG status pin:
#ifndef CHG_STATUS_PIN_DEFAULT
  #ifdef BLINKY_PLATFORM_NRF52840
    #define CHG_STATUS_PIN_DEFAULT 23     // green LED indicator
  #elif defined(BLINKY_PLATFORM_ESP32S3)
    #define CHG_STATUS_PIN_DEFAULT (-1)  // No charge status pin on XIAO ESP32-S3
  #endif
#endif

/**
 * BatteryMonitor - Monitors battery voltage and charging status
 *
 * Uses HAL interfaces for hardware abstraction, enabling unit testing.
 * All battery voltage thresholds are centralized in PlatformConstants.h.
 */
class BatteryMonitor {
public:
  struct Config {
    // Hardware pins
    int pinVBAT        = PIN_VBAT;
    int pinVBATEnable  = VBAT_ENABLE_PIN;   // set <0 to disable switching (always on)
    int pinHiChg       = HICHG_PIN_DEFAULT; // set <0 to disable fast-charge control
    int pinChgStatus   = CHG_STATUS_PIN_DEFAULT; // set <0 if not available

    // Behavior (defaults from PlatformConstants)
    bool hichgActiveLow   = Platform::Charging::HICHG_ACTIVE_LOW;
    bool chgActiveLow     = Platform::Charging::CHG_ACTIVE_LOW;
    bool useInternal2V4Ref= true;   // IAdc::REF_INTERNAL_2V4 (ArduinoAdc::setReference)
    uint8_t adcBits       = Platform::Adc::DEFAULT_RESOLUTION;
    uint8_t samples       = Platform::Adc::DEFAULT_SAMPLES;
    float dividerRatio    = Platform::Battery::DIVIDER_RATIO;

    // Reference voltage with useInternal2V4Ref (see PlatformConstants.h)
    float vrefVolts       = Platform::Battery::VREF_2V4;

    // Simple low-pass for update()
    float lpAlpha         = 0.25f;  // 0..1 (higher = quicker)
  };

  /**
   * Construct with HAL dependencies for testability
   */
  BatteryMonitor(IGpio& gpio, IAdc& adc, ISystemTime& time);

  bool begin();    // uses a default Config internally
  bool begin(const Config& cfg);      // explicit config

  // One-shot read (enables divider, samples, disables)
  float readVoltage();      // volts
  uint16_t readRaw();       // raw ADC units (0..2^adcBits-1)

  // Periodic smoother (calls readVoltage() internally)
  // FIX: Use time-based smoothing instead of frame-rate dependent alpha
  void update(float dt = 0.0f);  // dt in seconds (0 = use lpAlpha directly)
  float getVoltage() const { return lastVoltage_; }     // smoothed volts
  uint8_t getPercent() const { return lastPercent_; }   // 0..100 (approximate)

  // Battery presence detection
  bool isBatteryConnected() const; // true if voltage is in valid LiPo range

  // Charger helpers (optional)
  void setFastCharge(bool enable); // controls HICHG if configured
  bool isCharging() const;         // true if CHG pin present & active & battery connected

  // Utility: LiPo OCV → % (no load, rough curve)
  static uint8_t voltageToPercent(float v);

private:
  // HAL references
  IGpio& gpio_;
  IAdc& adc_;
  ISystemTime& time_;

  Config cfg_;
  bool inited_ = false;
  float lastVoltage_ = 0.0f;
  uint8_t lastPercent_ = 0;

  // Helpers
  void enableDivider_(bool on);
  uint16_t readOnceRaw_();
};
