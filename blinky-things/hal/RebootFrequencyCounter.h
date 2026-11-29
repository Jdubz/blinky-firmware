#pragma once
/**
 * RebootFrequencyCounter — the crash-loop detector for sealed devices: the shared policy
 * core/boot/CrashLoopDetector.h (thresholds, fault classification, the quarantine hook,
 * the stable clear on a task with retry, the logs) over this platform's storage, reset
 * reason and recovery (hal/nrf52840/BootHal.h, hal/esp32s3/BootHal.h).
 *
 *   nRF52840: the count in LittleFS (/.boot_freq, CRC-protected), RESETREAS, and at the
 *             threshold the BLE DFU bootloader after the quarantine hook.
 *   ESP32-S3: the count in NVS ("blinkyboot"), esp_reset_reason() mapped onto RESETREAS
 *             bits, and at the threshold the quarantine hook only (safe mode).
 *
 * Usage:
 *   void setup() {
 *     SafeBootWatchdog::begin();      // the register count (first)
 *     ...
 *     configStorage.begin();          // brings up the counter's storage
 *     RebootFrequencyCounter::setOnThresholdHook(...);  // quarantine the device config
 *     RebootFrequencyCounter::checkAndIncrement();      // the flash count (second)
 *     ...
 *   }
 *   void loop() {
 *     ...
 *     RebootFrequencyCounter::tickStable(millis());  // Idempotent
 *     ...
 *   }
 *
 * See docs/BOOTLOADER_WORKFLOW.md §5b (F4) for design rationale.
 */

#include "BootHal.h"
#include "../core/boot/CrashLoopDetector.h"

using RebootFrequencyCounter =
    CrashLoopDetector<platform::CrashCounter, platform::ResetReason, platform::CrashRecovery>;
