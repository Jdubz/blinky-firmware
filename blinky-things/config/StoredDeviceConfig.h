#pragma once

#include <stddef.h>
#include <stdint.h>

/**
 * StoredDeviceConfig - Serializable device configuration for flash storage
 *
 * This structure enables runtime device selection without recompilation.
 * The entire device config (LED layout, pins, battery settings, etc.) is
 * stored in flash and loaded at boot time.
 *
 * Note: Uses fixed-size fields (no pointers) for reliable flash serialization.
 */
struct StoredDeviceConfig {
    char deviceName[32];        // Human-readable device name
    char deviceId[16];          // Unique device identifier (e.g., "hat_v1")

    // Matrix/LED configuration
    uint8_t ledWidth;           // LED matrix width (or total count for linear)
    uint8_t ledHeight;          // LED matrix height (1 for linear)
    uint8_t ledPin;             // GPIO pin for LED data
    uint8_t brightness;         // Default brightness (0-255)
    uint32_t ledType;           // NeoPixel type (e.g., NEO_GRB + NEO_KHZ800)
    uint8_t orientation;        // 0=HORIZONTAL, 1=VERTICAL
    uint8_t layoutType;         // 0=MATRIX, 1=LINEAR, 2=RANDOM

    // Charging configuration
    bool fastChargeEnabled;
    float lowBatteryThreshold;
    float criticalBatteryThreshold;
    float minVoltage;
    float maxVoltage;

    // IMU configuration
    float upVectorX;
    float upVectorY;
    float upVectorZ;
    float rotationDegrees;
    bool invertZ;
    bool swapXY;
    bool invertX;
    bool invertY;

    // Serial configuration
    uint32_t baudRate;
    uint16_t initTimeoutMs;

    // Microphone configuration
    uint16_t sampleRate;
    uint8_t bufferSize;

    // Reserved: was FireDefaults (removed v71 — old heat-diffusion model, never read by particle Fire)
    // Keep same byte layout to avoid DEVICE_VERSION bump and device config wipe.
    uint8_t _reserved_fire[4];      // was baseCooling, sparkHeatMin, sparkHeatMax, bottomRowsForSparks
    float _reserved_fire2[2];       // was sparkChance, audioSparkBoost
    int8_t _reserved_fire3;         // was coolingAudioBias

    // Validity flag
    bool isValid;               // Is this config populated and ready to use?

    // Second LED data pin (0 = single-strand, the historical case).
    // When non-zero, the pixel buffer is split evenly between two
    // physical strands: pixels [0..total/2) drive `ledPin`, pixels
    // [total/2..total) drive `ledPin2`. Total pixel count must be
    // even (validation rejects odd totals when ledPin2 is set).
    // Carved out of the original `reserved[8]` — same struct size,
    // no DEVICE_VERSION bump needed; older configs read back as
    // ledPin2 == 0 because that byte was zero-initialised.
    uint8_t ledPin2;

    // Reserved: was buttonPin, the generator-cycle button (removed: no device
    // has one). Same offset and size, so no DEVICE_VERSION bump and no device
    // config wipe; the byte is never read, and `device upload` writes it 0.
    uint8_t _reserved_button;

    // Battery-equipped flag. When true, runtime DeviceConfig.charging
    // gets populated with the static `Platform::Battery::*` constants
    // (VOLTAGE_FULL/EMPTY, DEFAULT_LOW/CRITICAL_THRESHOLD, fastCharge
    // always on); when false, battery monitoring is disabled entirely.
    // The previous per-device voltage / fastCharge / threshold fields
    // higher up in this struct are NO LONGER PARSED from incoming
    // JSON and NO LONGER WRITTEN at upload time — they're now firmware
    // constants per operator direction. Pre-existing flash bytes are
    // ignored at load time.
    //
    // Carved out of the original `reserved[6]` — same struct size, no
    // DEVICE_VERSION bump needed; older configs read back as
    // battery == false (zero-initialised), which is correct for the
    // non-battery majority. Battery-equipped devices (tube_v2, hat_v1)
    // need a one-time `device upload` with `"battery": true` to flip
    // the byte; this is captured in their registry JSON.
    bool battery;

    // Reserved for future expansion
    uint8_t reserved[5];

    // Total: 132 bytes (static_asserts below)
};

// The flash layout, on every compiler that builds this (ARM GCC, Xtensa GCC, the host
// tests): devices keep their stored config across firmware updates only while these
// hold. A changed layout needs ConfigStorage::DEVICE_VERSION bumped (wipes device
// identity); a removed field becomes a reserved byte of the same size instead.
static_assert(sizeof(StoredDeviceConfig) == 132, "StoredDeviceConfig size changed");
static_assert(offsetof(StoredDeviceConfig, ledType) == 52, "StoredDeviceConfig layout changed");
static_assert(offsetof(StoredDeviceConfig, baudRate) == 96, "StoredDeviceConfig layout changed");
static_assert(offsetof(StoredDeviceConfig, isValid) == 121, "StoredDeviceConfig layout changed");
static_assert(offsetof(StoredDeviceConfig, ledPin2) == 122, "StoredDeviceConfig layout changed");
static_assert(offsetof(StoredDeviceConfig, _reserved_button) == 123, "StoredDeviceConfig layout changed");
static_assert(offsetof(StoredDeviceConfig, battery) == 124, "StoredDeviceConfig layout changed");
static_assert(offsetof(StoredDeviceConfig, reserved) == 125, "StoredDeviceConfig layout changed");
