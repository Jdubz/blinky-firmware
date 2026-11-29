#pragma once
#include "../Platform.h"

#ifdef BLINKY_PLATFORM_NRF52840

/**
 * ConfigBackend — the nRF52840's settings storage under core/storage/ConfigStore (the
 * async writer and skip-identical) and ConfigStorage (the record's schema, migration and
 * validation). The on-flash formats are the deployed fleet's; changing them loses every
 * device's config on upgrade.
 *
 *   - The settings journal (config/SettingsJournal over NrfJournalFlash, #49): three pages
 *     below the core's LittleFS. A save only writes flash; the erases happen at boot
 *     (prepare()), while nothing renders.
 *   - /config.bin in LittleFS (InternalFS): a copy of the journal's state, refreshed at boot
 *     and before a reset (beforeReset()), for a firmware that predates the journal, and the
 *     fallback when the journal is off. The journal records the copy's CRC (SYNC): a
 *     /config.bin that no longer matches was written by something else (an older firmware,
 *     after a downgrade) and wins at the next load().
 *   - The fresh-build check (OPEN_ISSUES §3.4): on the first boot of a new FIRMWARE_BUILD,
 *     LittleFS is reformatted around a snapshot of /config.bin (begin()).
 *
 * Writes run on the config writer task, below the loop (TASK_PRIO_LOWEST, #191).
 */

#include <Arduino.h>

namespace nrf52840 {

struct ConfigBackend {
    static void begin();                             // mount, fresh-build check, journal mount
    static bool ready();
    // The newest copy, into buf (zeroed past what was read): the journal, or /config.bin
    // when it changed outside the journal. Returns the bytes read, 0 for none.
    static size_t load(uint8_t* buf, size_t n);
    static void reportLoaded(const char* deviceName, bool deviceValid);
    static void reportDefaults();
    static bool prepare(const uint8_t* d, size_t n);
    static bool write(const uint8_t* d, size_t n);
    static void beforeReset();
    // The copies a quarantine must see invalidated: 0 the journal (as the next boot loads
    // it; -1 when the journal is off), 1 /config.bin (what a pre-journal firmware loads).
    static constexpr int kCopies = 2;
    static int readCopy(int i, uint8_t* buf, size_t n);
    static void printStatus(Print& out);
    static void end() {}
    // Below the loop task (TASK_PRIO_LOWEST): it runs only while the loop is blocked
    // (vTaskDelay each iteration, render waits), and the loop preempts it the moment it
    // wakes, so LittleFS's CPU work never delays a frame. Time slicing is off, so it
    // shares the lowest level with the idle task by blocking (on flash completions and
    // its wake semaphore). 1024 words: LittleFS + the SoftDevice flash path.
    static bool startWriterTask(TaskFunction_t fn, void* arg, TaskHandle_t* out) {
        return xTaskCreate(fn, "cfgw", 1024, arg, TASK_PRIO_LOWEST, out) == pdPASS;
    }
};

}  // namespace nrf52840

#endif  // BLINKY_PLATFORM_NRF52840
