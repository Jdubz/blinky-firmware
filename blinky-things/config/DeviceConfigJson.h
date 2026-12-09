#pragma once

#include <ArduinoJson.h>
#include <string.h>

#include "StoredDeviceConfig.h"

/**
 * DeviceConfigJson - the `device upload` JSON -> StoredDeviceConfig mapping.
 *
 * Kept apart from SerialConsole so the host test (tests/unit/test_device_config_json.cpp)
 * runs it against the pinned ArduinoJson. Keys it doesn't name are ignored, so older tools
 * and stored registry JSON that still carry removed fields (buttonPin; the per-device
 * battery thresholds) upload unchanged. Validation is DeviceConfigLoader::validate's.
 */
namespace DeviceConfigJson {

// Takes the document itself, not a JsonVariantConst: reading through the const variant
// instantiates ArduinoJson's other lookup path, ~2.4 KB more flash on the nRF52840.
// Non-const for the same reason (a const document reads through JsonVariantConst).
// cppcheck-suppress constParameterReference
inline StoredDeviceConfig parse(JsonDocument& doc) {
    // Every byte 0 (padding too, so the flash record is deterministic): reserved and
    // removed fields stay 0.
    StoredDeviceConfig cfg;
    memset(&cfg, 0, sizeof(cfg));

    // Device identification
    strncpy(cfg.deviceId, doc["deviceId"] | "unknown", sizeof(cfg.deviceId) - 1);
    strncpy(cfg.deviceName, doc["deviceName"] | "Unnamed Device", sizeof(cfg.deviceName) - 1);

    // Matrix/LED configuration
    cfg.ledWidth = doc["ledWidth"] | 0;
    cfg.ledHeight = doc["ledHeight"] | 1;
    cfg.ledPin = doc["ledPin"] | 10;
    cfg.ledPin2 = doc["ledPin2"] | 0;   // 0 = single-strand (default)
    cfg.brightness = doc["brightness"] | 100;
    // Default 82 (NEO_GRB + NEO_KHZ800). The earlier default of 12390 was a
    // long-standing bug — its lower byte 0x66 decodes to r=2, g=1, b=2
    // (duplicate r/b offsets), which the validator now rejects. Pre-PR-142
    // builds silently corrupted colors; post-PR-142 the validator catches
    // it and the device boot-loops into BLE-DFU recovery. See
    // docs/POSTMORTEM_2026_05_18_LEDTYPE.md. Default-fallback is only used
    // when a JSON upload omits ``ledType``; correctness-written registry
    // files (devices/registry/*.json) all set it explicitly to 82 or 6.
    cfg.ledType = doc["ledType"] | 82;
    cfg.orientation = doc["orientation"] | 0;
    cfg.layoutType = doc["layoutType"] | 0;

    // Battery flag. Per operator rule, the threshold/voltage/fast-charge
    // values are NOT configurable per device — they're hardcoded in the
    // firmware (`Platform::Battery::*` constants for thresholds,
    // hardcoded `true` for fast charge). When `battery == true`,
    // blinky-things.ino allocates BatteryMonitor and references the
    // constants directly at the point of use; when `false`, the entire
    // battery subsystem is skipped (no allocation, no init, no per-loop
    // poll). The old per-device JSON keys (fastChargeEnabled,
    // lowBatteryThreshold, criticalBatteryThreshold, minVoltage,
    // maxVoltage) are no longer read and have no effect; their
    // StoredDeviceConfig fields stay zero, so partial uploads from an old
    // client can't leave stale flash bytes that a future revision might
    // misread.
    cfg.battery = doc["battery"] | false;

    // IMU configuration
    cfg.upVectorX = doc["upVectorX"] | 0.0f;
    cfg.upVectorY = doc["upVectorY"] | 0.0f;
    cfg.upVectorZ = doc["upVectorZ"] | 1.0f;
    cfg.rotationDegrees = doc["rotationDegrees"] | 0.0f;
    cfg.invertZ = doc["invertZ"] | false;
    cfg.swapXY = doc["swapXY"] | false;
    cfg.invertX = doc["invertX"] | false;
    cfg.invertY = doc["invertY"] | false;

    // Serial configuration
    cfg.baudRate = doc["baudRate"] | 115200;
    cfg.initTimeoutMs = doc["initTimeoutMs"] | 2000;

    // Microphone configuration
    cfg.sampleRate = doc["sampleRate"] | 16000;
    cfg.bufferSize = doc["bufferSize"] | 32;

    cfg.isValid = true;
    return cfg;
}

}  // namespace DeviceConfigJson
