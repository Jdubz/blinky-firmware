#pragma once

#include <Arduino.h>
#include <string.h>
#include "../../inputs/SerialOut.h"  // BLINKY_SERIAL (#23)
#include "../rt/Tasks.h"            // the writer's row: rt::TaskId::ConfigWriter

/**
 * ConfigStore — how the settings record reaches flash, written once for both platforms
 * (ConfigStorage holds one over platform::ConfigBackend: hal/nrf52840/ConfigBackend, the
 * settings journal + /config.bin in LittleFS; hal/esp32s3/ConfigBackend, NVS). The record
 * is N bytes (ConfigStorage::ConfigData); its schema, version migration and validation
 * are ConfigStorage's.
 *
 *   - save(): skip-identical, then the async writer. A record identical (CRC-32) to what
 *     flash will hold once the queued and in-flight writes land is not written (#152's
 *     skip-identical rule). Anything else is copied as the pending record, and the writer
 *     task (below the loop) writes it: a flash write waits on the radio for timeslots
 *     (nRF52840 SoftDevice) or stops the caches (ESP32-S3 NVS), and on the loop it held a
 *     frame for up to ~1.5 s (#191). The newest pending record wins.
 *   - saveSync(): the boot-time paths that re-read the write (quarantine, factory reset):
 *     the queue drains first, then the write runs on the calling task, then
 *     Backend::beforeReset() (the reset or DFU entry that follows doesn't flush).
 *   - flush(): before a reset, wait for the queue to drain (bounded), then
 *     Backend::beforeReset().
 *   - One backend write at a time (the writer task, saveSync(), prepare(), beforeReset()).
 *
 * Backend, all static:
 *   bool ready();                                   storage mounted (load and save allowed)
 *   bool write(const uint8_t* d, size_t n);         the record now, on the calling task; logs on failure
 *   bool prepare(const uint8_t* d, size_t n);       boot: true when flash now holds exactly d
 *   void beforeReset();                             a reset follows
 * The writer task is `cfgw` in core/rt/TaskTable.h (below the loop, the backend's stack).
 */
template <class Backend, size_t N>
class ConfigStore {
public:
    static uint32_t crc32(const uint8_t* p, size_t n) {
        uint32_t crc = 0xFFFFFFFFu;
        for (size_t i = 0; i < n; i++) {
            crc ^= p[i];
            for (int b = 0; b < 8; b++) crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
        }
        return ~crc;
    }

    // Boot, before the first save: the writer task and its locks.
    void begin() {
        if (writerTask_ != nullptr) return;
        stateMutex_ = xSemaphoreCreateMutex();
        writeMutex_ = xSemaphoreCreateMutex();
        writerWake_ = xSemaphoreCreateBinary();
        TaskHandle_t h = nullptr;
        if (stateMutex_ == nullptr || writeMutex_ == nullptr || writerWake_ == nullptr ||
            !rt::start<rt::TaskId::ConfigWriter>(writerMain, this, &h)) {
            BLINKY_SERIAL.println(F("[FALLBACK] config writer task not started: saves will stall the loop (#191)"));
            writerTask_ = nullptr;
            return;
        }
        writerTask_ = h;
    }

    // Boot: the backend's preparation of record d (nRF52840: the journal's erases and the
    // /config.bin copy, #49). When flash then holds exactly d, an identical save is skipped.
    void prepare(const uint8_t* d) {
        lockWrites();
        // Constant false on the ESP32-S3 (nothing to prepare).
        const bool same = Backend::prepare(d, N);
        unlockWrites();
        // cppcheck-suppress knownConditionTrueFalse
        if (same) {
            lastWrittenCrc_ = crc32(d, N);
            lastWrittenValid_ = true;
        }
    }

    void save(const uint8_t* d) {
        if (!Backend::ready()) {
            BLINKY_SERIAL.println(F("[WARN] Flash not available: settings not saved"));
            return;
        }
        if (writerTask_ == nullptr) {
            // begin() couldn't start the writer (logged at boot). Write here rather than lose
            // the setting, and say so every time: this stalls the loop (#191).
            BLINKY_SERIAL.println(F("[FALLBACK] config writer task missing: saving on the loop task (stalls)"));
            saveSync(d);
            return;
        }
        const uint32_t crc = crc32(d, N);
        auto mtx = static_cast<SemaphoreHandle_t>(stateMutex_);
        xSemaphoreTake(mtx, portMAX_DELAY);
        const bool same = pendingValid_ ? (crc == pendingCrc_)
                        : writerBusy_   ? (crc == inflightCrc_)
                        : (lastWrittenValid_ && crc == lastWrittenCrc_);
        if (same) {
            xSemaphoreGive(mtx);
            if (logDebug_) logDebug_(F("Config unchanged, flash write skipped"));
            return;
        }
        memcpy(pending_, d, N);
        pendingCrc_ = crc;
        pendingValid_ = true;
        xSemaphoreGive(mtx);
        xSemaphoreGive(static_cast<SemaphoreHandle_t>(writerWake_));
    }

    bool saveSync(const uint8_t* d) {
        if (!Backend::ready()) {
            BLINKY_SERIAL.println(F("[WARN] Flash not available: settings not saved"));
            return false;
        }
        // Let a queued write land first, so it can't overwrite this one later.
        flush();
        const uint32_t crc = crc32(d, N);
        auto mtx = static_cast<SemaphoreHandle_t>(stateMutex_);
        if (mtx) xSemaphoreTake(mtx, portMAX_DELAY);
        lastWrittenValid_ = false;  // the old copy may be gone before the write lands
        if (mtx) xSemaphoreGive(mtx);
        const bool ok = writeLocked(d);
        beforeReset();
        if (mtx) xSemaphoreTake(mtx, portMAX_DELAY);
        lastWrittenCrc_ = crc;
        lastWrittenValid_ = ok;
        if (mtx) xSemaphoreGive(mtx);
        return ok;
    }

    // Wait (up to timeoutMs) for a queued write to reach flash, then Backend::beforeReset().
    // False, after logging an error, on timeout.
    bool flush(uint32_t timeoutMs = 3000) {
        auto mtx = static_cast<SemaphoreHandle_t>(stateMutex_);
        if (mtx == nullptr || writerTask_ == nullptr) {  // no writer: saves were synchronous
            beforeReset();
            return true;
        }
        const uint32_t t0 = millis();
        for (;;) {
            xSemaphoreTake(mtx, portMAX_DELAY);
            const bool idle = !pendingValid_ && !writerBusy_;
            xSemaphoreGive(mtx);
            if (idle) {
                beforeReset();
                return true;
            }
            if (millis() - t0 > timeoutMs) {
                BLINKY_SERIAL.println(F("[ERROR] Settings write did not reach flash in time (pending change may be lost)"));
                return false;
            }
            vTaskDelay(pdMS_TO_TICKS(10));
        }
    }

    // Debug-level logs go through the console's level gate (SerialConsole::logDebug).
    void setDebugLog(void (*fn)(const __FlashStringHelper*)) { logDebug_ = fn; }

private:
    void lockWrites() {
        auto wm = static_cast<SemaphoreHandle_t>(writeMutex_);
        if (wm) xSemaphoreTake(wm, portMAX_DELAY);
    }
    void unlockWrites() {
        auto wm = static_cast<SemaphoreHandle_t>(writeMutex_);
        if (wm) xSemaphoreGive(wm);
    }
    bool writeLocked(const uint8_t* d) {
        lockWrites();
        const bool ok = Backend::write(d, N);
        unlockWrites();
        return ok;
    }
    void beforeReset() {
        lockWrites();
        Backend::beforeReset();
        unlockWrites();
    }

    static void writerMain(void* arg) {
        auto* self = static_cast<ConfigStore*>(arg);
        auto mtx = static_cast<SemaphoreHandle_t>(self->stateMutex_);
        auto wake = static_cast<SemaphoreHandle_t>(self->writerWake_);
        static uint8_t inflight[N];  // static: keep the record off this task's stack
        for (;;) {
            xSemaphoreTake(wake, portMAX_DELAY);
            for (;;) {
                xSemaphoreTake(mtx, portMAX_DELAY);
                if (!self->pendingValid_) {
                    xSemaphoreGive(mtx);
                    break;
                }
                memcpy(inflight, self->pending_, N);
                const uint32_t crc = self->pendingCrc_;
                self->pendingValid_ = false;
                self->writerBusy_ = true;
                self->inflightCrc_ = crc;
                self->lastWrittenValid_ = false;  // the old copy may be gone before the write lands
                xSemaphoreGive(mtx);

                const bool ok = self->writeLocked(inflight);

                xSemaphoreTake(mtx, portMAX_DELAY);
                self->lastWrittenCrc_ = crc;
                self->lastWrittenValid_ = ok;
                self->writerBusy_ = false;
                xSemaphoreGive(mtx);
            }
        }
    }

    uint8_t pending_[N];                  // newest record waiting for the writer
    bool pendingValid_ = false;
    uint32_t pendingCrc_ = 0;
    bool writerBusy_ = false;             // a write is on its way to flash
    uint32_t inflightCrc_ = 0;
    uint32_t lastWrittenCrc_ = 0;         // CRC-32 of the last record written this boot
    bool lastWrittenValid_ = false;
    void* writerTask_ = nullptr;          // TaskHandle_t
    void* writerWake_ = nullptr;          // SemaphoreHandle_t: binary, "work queued"
    void* stateMutex_ = nullptr;          // SemaphoreHandle_t: guards the fields above
    void* writeMutex_ = nullptr;          // SemaphoreHandle_t: one backend write at a time
    void (*logDebug_)(const __FlashStringHelper*) = nullptr;
};
