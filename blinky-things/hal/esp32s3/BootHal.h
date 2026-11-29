#pragma once
#include "../Platform.h"

#ifdef BLINKY_PLATFORM_ESP32S3

/**
 * The ESP32-S3's boot hardware for core/boot/ (BootGuard, CrashLoopDetector), the
 * counterparts of hal/nrf52840/BootHal.h (#50):
 *   BootRegs       the boot count in RTC no-init memory; recovery is the ROM's download mode
 *   Watchdog       the ESP-IDF task watchdog: both idle tasks, the loop task, and the audio
 *                  listener's task when it runs as one
 *   ResetReason    esp_reset_reason(), mapped onto the nRF52840's RESETREAS bits
 *   CrashCounter   the crash-loop count in NVS (namespace "blinkyboot")
 *   CrashRecovery  none: the boot goes on into safe mode
 * The policies, thresholds and logs are core/boot/'s.
 */

#include <Arduino.h>
#include <Preferences.h>
#include <esp_attr.h>
#include <esp_err.h>
#include <esp_ota_ops.h>
#include <esp_system.h>
#include <esp_task_wdt.h>
#include <soc/rtc_cntl_reg.h>
#include "../../inputs/SerialOut.h"  // BLINKY_SERIAL (#23)
#include "../../inputs/SerialLine.h"  // run-time lines: one write each

namespace esp32s3 {

namespace detail {
struct RtcBootRecord {
    uint32_t magic;
    uint32_t count;     // boots since the last markStable() (or power-on)
};
// RTC slow memory left uninitialised at boot: like GPREGRET2 it survives software, panic
// and watchdog resets and is lost on power-on (the magic tells a kept value from power-on
// garbage). Internal linkage: only the sketch's translation unit includes this header.
RTC_NOINIT_ATTR static RtcBootRecord rtcBoot_;
constexpr uint32_t RTC_BOOT_MAGIC = 0xB0075E35UL;
}  // namespace detail

struct BootRegs {
    static uint8_t readCount() {
        if (esp_reset_reason() == ESP_RST_POWERON || detail::rtcBoot_.magic != detail::RTC_BOOT_MAGIC) {
            detail::rtcBoot_.magic = detail::RTC_BOOT_MAGIC;
            detail::rtcBoot_.count = 0;
        }
        return detail::rtcBoot_.count > 255 ? 255 : static_cast<uint8_t>(detail::rtcBoot_.count);
    }

    static void writeCount(uint8_t val) { detail::rtcBoot_.count = val; }

    // The nRF52840 bootloader's app-handshake counter has no ROM counterpart.
    static void clearHandshake() {}

    // ESP-IDF app rollback (docs/ESP32S3_OTA.md): an image installed by `ota commit` boots
    // in the pending-verify state, and the bootloader goes back to the old slot if it resets
    // before this confirms it (markStable(), at 60 s of uptime). Arduino's own confirmation
    // at start-up is turned off by verifyRollbackLater() (hal/esp32s3/EspOtaRollback.cpp).
    // Writes otadata only on that first stable boot; every other boot reads and returns.
    static void confirmApp() {
        const esp_partition_t* running = esp_ota_get_running_partition();
        esp_ota_img_states_t state;
        if (!running || esp_ota_get_state_partition(running, &state) != ESP_OK ||
            state != ESP_OTA_IMG_PENDING_VERIFY) {
            return;
        }
        const esp_err_t err = esp_ota_mark_app_valid_cancel_rollback();
        char line[96];  // one write: at 60 s, from the loop (#23)
        if (err == ESP_OK) {
            snprintf(line, sizeof(line), "[BOOT] OTA image in %s confirmed (rollback cancelled)", running->label);
        } else {
            snprintf(line, sizeof(line), "[ERROR] OTA image in %s not confirmed: %s", running->label,
                     esp_err_to_name(err));
        }
        SerialLine::write(BLINKY_SERIAL, line);
    }

    // Park in ROM download mode (USB Serial/JTAG), where blinky-server's esptool path flashes
    // it, until flashed or power-cycled (forced through RTC_CNTL_OPTION1, then a restart;
    // the ROM bootloader can't be erased, so this needs no bootloader of ours). Never returns.
    static void enterRecovery() {
        BLINKY_SERIAL.println(F("[BOOT] SafeBootWatchdog: entering ROM download mode for recovery"));
        BLINKY_SERIAL.flush();
        REG_WRITE(RTC_CNTL_OPTION1_REG, RTC_CNTL_FORCE_DOWNLOAD_BOOT);
        esp_restart();
    }
};

// The core starts the task watchdog (idle task of core 0, 5 s). Reconfigure it to watch both
// cores' idle tasks (a task that never blocks starves its core's idle task: with the audio
// listener on core 0 and the renderer on core 1, either), and the loop task (setup() runs on
// it), with a panic and so a reset on timeout. The audio listener adds itself
// (watchCurrentTask(), core/audio/AudioListener) and feeds the watchdog every step.
struct Watchdog {
    static int start(uint32_t seconds) {
        esp_task_wdt_config_t cfg = {};
        cfg.timeout_ms = seconds * 1000UL;
        cfg.idle_core_mask = (1U << 0) | (1U << 1);
        cfg.trigger_panic = true;
        esp_err_t err = esp_task_wdt_reconfigure(&cfg);
        if (err == ESP_ERR_INVALID_STATE) err = esp_task_wdt_init(&cfg);
        if (err == ESP_OK) err = esp_task_wdt_add(nullptr);
        return err == ESP_OK ? 0 : static_cast<int>(err);
    }
    static void feed() { esp_task_wdt_reset(); }  // the calling task's
    // Watch the calling task too. 0, or the ESP-IDF error (the caller logs it).
    static int watchCurrentTask() {
        const esp_err_t err = esp_task_wdt_add(nullptr);
        return err == ESP_OK ? 0 : static_cast<int>(err);
    }
};

// esp_reset_reason() in the nRF52840's RESETREAS bits, so `json info` resetReason reads the
// same on both platforms (blinky-server and the deploy tools read it): 0x1 reset pin, 0x2
// watchdog, 0x4 soft reset, 0x8 CPU fault (lockup on the nRF52840; a panic here); 0
// power-on. Brownout, deep-sleep wakes and the rest map to 0, as on the nRF52840 where they
// leave RESETREAS clear. The fault reasons (panic and the watchdogs) are exactly the ones
// that map to 0x2 and 0x8, CrashLoopDetector::RESET_FAULT_MASK.
struct ResetReason {
    static uint32_t bits() {
        switch (esp_reset_reason()) {
            case ESP_RST_EXT:      return 0x1;
            case ESP_RST_INT_WDT:
            case ESP_RST_TASK_WDT:
            case ESP_RST_WDT:      return 0x2;
            case ESP_RST_SW:       return 0x4;
            case ESP_RST_PANIC:    return 0x8;
            default:               return 0;
        }
    }
    static void printRaw(Print& out) {
        out.print(F("esp_reset_reason="));
        out.print(static_cast<int>(esp_reset_reason()));
    }
};

// NVS keeps the count across power cycles like the nRF52840's LittleFS file. A failed
// NVS access is logged (one write each, SerialLine: the clear task writes at run time);
// read() returning false leaves detection degraded for the boot.
struct CrashCounter {
    static const char* nvsNamespace() { return "blinkyboot"; }
    static const char* nvsKey() { return "freq"; }

    static bool read(uint8_t& out) {
        Preferences p;
        if (!p.begin(nvsNamespace(), /*readOnly=*/false)) {
            SerialLine::write(BLINKY_SERIAL, "[FALLBACK] RebootFrequencyCounter: NVS open failed");
            return false;
        }
        out = p.getUChar(nvsKey(), 0);
        p.end();
        return true;
    }

    static bool write(uint8_t value) {
        Preferences p;
        if (!p.begin(nvsNamespace(), /*readOnly=*/false)) {
            SerialLine::write(BLINKY_SERIAL, "[FALLBACK] RebootFrequencyCounter: NVS open failed");
            return false;
        }
        const bool ok = p.putUChar(nvsKey(), value) == sizeof(uint8_t);
        p.end();
        if (!ok) SerialLine::write(BLINKY_SERIAL, "[FALLBACK] RebootFrequencyCounter: NVS write failed");
        return ok;
    }
};

// The ROM's download mode is always reachable, so there is no recovery bootloader to enter:
// the hook quarantines the device config and the boot goes on into safe mode.
struct CrashRecovery {
    static constexpr bool kIsBootloader = false;
    static const __FlashStringHelper* description() { return F("quarantining the device config (safe mode)"); }
    static void enter() {}
};

}  // namespace esp32s3

#endif  // BLINKY_PLATFORM_ESP32S3
