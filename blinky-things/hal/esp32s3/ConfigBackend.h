#pragma once
#include "../Platform.h"

#ifdef BLINKY_PLATFORM_ESP32S3

/**
 * ConfigBackend — the ESP32-S3's settings storage under core/storage/ConfigStore (the
 * async writer and skip-identical) and ConfigStorage (the record's schema, migration and
 * validation), the counterpart of hal/nrf52840/ConfigBackend.
 *
 * NVS (Preferences): the whole record as one blob, namespace "blinky", key "cfg". The
 * format is the devices' own; changing it loses their config on upgrade. NVS commits each
 * putBytes(), so a reset needs no copy brought up to date (beforeReset() does nothing).
 *
 * Writes run on the config writer task, below the loop. An NVS write still stops the
 * flash cache on both cores while it runs; that stall is a known follow-up
 * (docs/ESP32_REFACTOR_PLAN.md), not this task's to solve.
 */

#include <Arduino.h>

namespace esp32s3 {

struct ConfigBackend {
    static void begin();
    static bool ready();
    static size_t load(uint8_t* buf, size_t n);  // the stored blob; 0 for none
    static void reportLoaded(const char* deviceName, bool deviceValid);
    static void reportDefaults();
    static bool prepare(const uint8_t*, size_t) { return false; }  // nothing to prepare
    static bool write(const uint8_t* d, size_t n);
    static void beforeReset() {}
    static constexpr int kCopies = 1;            // the NVS blob
    static int readCopy(int i, uint8_t* buf, size_t n);
    static void printStatus(Print& out);
    // Close the NVS handle before ESP.restart() (`reboot`, after the writer has drained).
    static void end();
    // Below the loop task (idle priority, either core), with the stack NVS needs, like the
    // crash counter's clear task.
    static bool startWriterTask(TaskFunction_t fn, void* arg, TaskHandle_t* out) {
        return xTaskCreate(fn, "cfgw", 4096, arg, tskIDLE_PRIORITY, out) == pdPASS;
    }
};

}  // namespace esp32s3

#endif  // BLINKY_PLATFORM_ESP32S3
