#pragma once
#include "../Platform.h"

#ifdef BLINKY_PLATFORM_NRF52840

/**
 * The nRF52840's boot hardware for core/boot/ (BootGuard, CrashLoopDetector):
 *   BootRegs       GPREGRET2 boot count, the bootloader handshake (GPREGRET 0x1N), recovery
 *   Watchdog       the hardware WDT
 *   ResetReason    RESETREAS, as the core captured it
 *   CrashCounter   the crash-loop count in LittleFS (/.boot_freq, CRC-protected)
 *   CrashRecovery  the BLE DFU bootloader
 * The policies, thresholds and logs are core/boot/'s.
 */

#include <Arduino.h>
#include <stdio.h>
#include <Adafruit_LittleFS.h>
#include <InternalFileSystem.h>
#include "../../inputs/SerialOut.h"  // BLINKY_SERIAL (#23)
#include "../../inputs/SerialLine.h"  // run-time lines: one write each

extern "C" {
  #include <nrf_sdm.h>
  #include <nrf_soc.h>
}

namespace nrf52840 {

/**
 * GPREGRET2 holds BootGuard's count: it survives watchdog, soft and fault resets and is
 * cleared by a power-on reset (hardware), so a USB power cycle gives a fresh start.
 * Accessed through the SoftDevice API while the SoftDevice is enabled (it owns POWER).
 */
struct BootRegs {
    static uint8_t readCount() {
        uint8_t sd_en = 0;
        sd_softdevice_is_enabled(&sd_en);
        if (sd_en) {
            uint32_t val = 0;
            sd_power_gpregret_get(1, &val);  // index 1 = GPREGRET2
            return static_cast<uint8_t>(val & 0xFF);
        }
        return static_cast<uint8_t>(NRF_POWER->GPREGRET2 & 0xFF);
    }

    static void writeCount(uint8_t val) {
        uint8_t sd_en = 0;
        sd_softdevice_is_enabled(&sd_en);
        if (sd_en) {
            sd_power_gpregret_clr(1, 0xFF);
            sd_power_gpregret_set(1, val);
        } else {
            NRF_POWER->GPREGRET2 = val;
        }
    }

    /**
     * Clear the bootloader's boot-attempt counter (OPEN_ISSUES §3.1).
     *
     * The bootloader encodes it in GPREGRET as 0x1N (N = 0..15, bootloader/src/src/main.c),
     * bumped before each app jump; after 3 consecutive misses (crashes before begin()) it
     * forces DFU. Cleared only when GPREGRET holds that pattern, so a magic value the
     * firmware wrote on its way into the bootloader (0x57 / 0xA8) is never stomped.
     * Older bootloaders leave GPREGRET at 0 between magic writes: a no-op there.
     *
     * BootGuard::begin()'s clear is the load-bearing one; loop()'s at 60 s is defense in
     * depth. A clear of a non-zero count is logged: the device was N misses away from a
     * forced DFU (at begin() Serial isn't up yet, so it shows from the 60 s clear).
     */
    // The bootloader installs a staged image only after checking it, and keeps no
    // rollback state: nothing to confirm.
    static void confirmApp() {}

    static void clearHandshake() {
        uint8_t sd_en = 0;
        sd_softdevice_is_enabled(&sd_en);
        uint32_t cur = 0;
        if (sd_en) {
            sd_power_gpregret_get(0, &cur);  // the SoftDevice owns POWER while it runs
        } else {
            cur = NRF_POWER->GPREGRET;
        }
        if ((cur & 0xF0) == 0x10) {
            if (sd_en) {
                sd_power_gpregret_clr(0, 0xFF);
            } else {
                NRF_POWER->GPREGRET = 0;
            }
            __DSB();
            __ISB();
            char line[64];  // one write: at 60 s, from the loop (#23)
            snprintf(line, sizeof(line), "[BOOT] Cleared BL boot-attempt counter (was 0x%X)", static_cast<unsigned>(cur));
            SerialLine::write(BLINKY_SERIAL, line);
        }
    }

    /**
     * Enter the bootloader (never returns). The ONE implementation: the `bootloader`
     * command, the 1200-baud touch and BootGuard's recovery all come here.
     *
     * Two requests, read by the bootloader in this order (bootloader/src/src/main.c,
     * check_dfu_mode):
     *   RAM 0x20007F7C   our bootloader's DFU_RAM_MAGIC_UF2 0xBEEF0057 / _BLE 0xBEEF00A8.
     *                    RAM survives this soft reset, not a loss of chip power (a hub port
     *                    power cycle that cuts the chip's supply clears it).
     *   GPREGRET         DFU_MAGIC_UF2_RESET 0x57 / DFU_MAGIC_OTA_RESET 0xA8: the stock
     *                    (Adafruit, Seeed factory) bootloaders' request, kept as a fallback.
     *                    It too survives the reset, not a power loss.
     * Until 2026-12 the UF2 path wrote 0x5A1AD5 to RAM, which is DFU_DBL_RESET_MAGIC: every
     * bootloader honours it only after a reset-PIN double tap, never after this soft reset.
     * And it wrote GPREGRET directly while the SoftDevice owns POWER. So no bootloader
     * took the request, and the box's flashes only reached UF2 through uf2_upload's
     * port power-cycle fallback (blinky_time#219).
     *
     * Also clears the boot count (GPREGRET2), so the next normal boot doesn't re-enter.
     */
    static constexpr uint32_t kRamMagicUf2 = 0xBEEF0057;   // DFU_RAM_MAGIC_UF2
    static constexpr uint32_t kRamMagicBle = 0xBEEF00A8;   // DFU_RAM_MAGIC_BLE
    static constexpr uint8_t kGpregretUf2 = 0x57;          // DFU_MAGIC_UF2_RESET
    static constexpr uint8_t kGpregretBle = 0xA8;          // DFU_MAGIC_OTA_RESET

    static void enterBootloader(uint32_t ramMagic, uint8_t gpregret) {
        volatile uint32_t* bootloader_ram = (volatile uint32_t*)0x20007F7C;
        *bootloader_ram = ramMagic;

        uint8_t sd_en = 0;
        sd_softdevice_is_enabled(&sd_en);
        if (sd_en) {
            // The SoftDevice owns POWER: GPREGRET goes through its API, as GPREGRET2 does.
            sd_power_gpregret_clr(0, 0xFF);
            sd_power_gpregret_set(0, gpregret);
            sd_power_gpregret_clr(1, 0xFF);
        } else {
            NRF_POWER->GPREGRET = gpregret;
            NRF_POWER->GPREGRET2 = 0;
        }

        __DSB(); __ISB();
        NVIC_SystemReset();
    }

    // UF2 mass storage (never returns): copy a .uf2 over USB to recover.
    static void enterUf2() { enterBootloader(kRamMagicUf2, kGpregretUf2); }

    // BLE DFU (never returns): the fleet server pushes firmware wirelessly.
    static void enterBleDfu() { enterBootloader(kRamMagicBle, kGpregretBle); }

    /**
     * BootGuard's recovery (never returns). UF2 when a USB cable is attached (VBUSDETECT:
     * the electrical state, so a charger counts too): a UF2 drop takes ~30 s against BLE
     * DFU's ~5.5 min. Sealed devices with no USB fall through to BLE DFU (OPEN_ISSUES §3.2).
     * A crash-looping device that neither USB nor BLE can reach has no automatic path
     * left: physical access or SWD.
     */
    static void enterRecovery() {
        const bool usb_present =
            (NRF_POWER->USBREGSTATUS & POWER_USBREGSTATUS_VBUSDETECT_Msk) != 0;
        if (usb_present) {
            enterUf2();
        } else {
            enterBleDfu();
        }
    }
};

// The hardware WDT. Once started it can't be stopped (nRF52 design).
//
// One chip-wide timer, fed by the loop. A task that asks to be watched (watchCurrentTask(): the
// audio listener, as on the ESP32-S3's task watchdog) feeds a heartbeat instead, and the loop's
// feed reloads the WDT only while that heartbeat is fresh (kWatchedStallMs): a hung listener
// stops the reloads and the WDT resets the chip, like a hung loop. The WDT's configuration is
// fixed once it runs, so this needs no second reload register.
struct Watchdog {
    static constexpr uint32_t kWatchedStallMs = 5000;  // the ESP32-S3 task watchdog's timeout

    static int start(uint32_t seconds) {
        NRF_WDT->CONFIG = 1;  // Run during SLEEP, pause during HALT (debug)
        NRF_WDT->CRV = seconds * 32768;  // 32.768 kHz clock
        NRF_WDT->RREN = 1;    // Enable reload register 0
        NRF_WDT->TASKS_START = 1;
        return 0;
    }
    // From the task to watch, once: from now on it must feed() at least every kWatchedStallMs.
    static int watchCurrentTask() {
        watched() = xTaskGetCurrentTaskHandle();
        watchedFedMs() = millis();
        return 0;
    }
    static void feed() {
        TaskHandle_t const self = xTaskGetCurrentTaskHandle();
        TaskHandle_t const w = watched();
        if (w && self == w) {
            watchedFedMs() = millis();  // the watched task's heartbeat
            return;
        }
        // A watched task that stopped feeding: let the WDT run out.
        if (w && millis() - watchedFedMs() > kWatchedStallMs) return;
        NRF_WDT->RR[0] = 0x6E524635;  // WDT reload magic value
    }

private:
    static TaskHandle_t& watched() {
        static TaskHandle_t t = nullptr;
        return t;
    }
    static volatile uint32_t& watchedFedMs() {
        static volatile uint32_t ms = 0;
        return ms;
    }
};

/**
 * This boot's RESETREAS, as the core captured it. Not NRF_POWER->RESETREAS: the core's
 * init() (wiring.c, before setup()) copies the register and clears it, so it always reads
 * 0 by setup(); that made every boot look clean and the quarantine never fired. The
 * bootloader leaves RESETREAS for the app (main.c), so each boot sees only its own reason.
 */
struct ResetReason {
    static uint32_t bits() { return readResetReason(); }
    static void printRaw(Print& out) {
        out.print(F("RESETREAS=0x"));
        out.print(bits(), HEX);
    }
};
static_assert(POWER_RESETREAS_DOG_Msk == 0x2 && POWER_RESETREAS_LOCKUP_Msk == 0x8,
              "CrashLoopDetector::RESET_FAULT_MASK is RESETREAS DOG | LOCKUP");

/**
 * The crash-loop count in LittleFS: /.boot_freq, 10 bytes (magic, count, 3 reserved,
 * CRC-16/CCITT over the first 8). The magic alone is weak (any 4 matching bytes pass, and
 * a bit flip from 1 to 5 would send a healthy device to recovery); LittleFS writes are
 * atomic but don't detect bit flips at rest. Needs InternalFS up (ConfigStorage::begin()).
 *
 * A missing, short, foreign or CRC-failing record reads as 0 (fail-safe: never a spurious
 * recovery on first install). The trade-off: on a genuinely corrupt LittleFS, detection
 * across power cycles is off; BootGuard (no flash) still catches setup() crashes.
 */
struct CrashCounter {
    static const char* fileName() { return "/.boot_freq"; }
    static constexpr uint32_t    RECORD_MAGIC = 0xB007FEEDUL;
    static constexpr size_t      RECORD_SIZE  = 10;

    struct __attribute__((packed)) Record {
        uint32_t magic;     // RECORD_MAGIC
        uint8_t  counter;
        uint8_t  reserved[3];
        uint16_t crc16;     // CRC-16/CCITT over the preceding 8 bytes
    };
    static_assert(sizeof(Record) == RECORD_SIZE, "Record size mismatch");

    // CRC-16/CCITT (poly 0x1021, init 0xFFFF), inline: 8 bytes, no dependency.
    static uint16_t crc16_ccitt(const uint8_t* data, size_t len) {
        uint16_t crc = 0xFFFF;
        for (size_t i = 0; i < len; i++) {
            crc ^= static_cast<uint16_t>(data[i]) << 8;
            for (int j = 0; j < 8; j++) {
                crc = (crc & 0x8000) ? static_cast<uint16_t>((crc << 1) ^ 0x1021)
                                     : static_cast<uint16_t>(crc << 1);
            }
        }
        return crc;
    }

    // Always true: LittleFS is local flash, and an unreadable record reads as 0.
    static bool read(uint8_t& out) {
        using namespace Adafruit_LittleFS_Namespace;
        out = 0;
        File f(InternalFS);
        if (!f.open(fileName(), FILE_O_READ)) return true;  // first install: no record yet
        Record rec;
        const size_t n = f.read(reinterpret_cast<uint8_t*>(&rec), sizeof(rec));
        f.close();
        if (n != sizeof(rec) || rec.magic != RECORD_MAGIC) return true;
        const uint16_t expected = crc16_ccitt(
            reinterpret_cast<const uint8_t*>(&rec), sizeof(rec) - sizeof(rec.crc16));
        if (rec.crc16 != expected) {
            char line[96];
            snprintf(line, sizeof(line),
                     "[FALLBACK] RebootFrequencyCounter: CRC mismatch (read=0x%X expected=0x%X) — treating as 0",
                     rec.crc16, expected);
            SerialLine::write(BLINKY_SERIAL, line);
            return true;
        }
        out = rec.counter;
        return true;
    }

    // Logs on failure (one write each, SerialLine: the clear task calls this at run time).
    static bool write(uint8_t value) {
        using namespace Adafruit_LittleFS_Namespace;
        Record rec = { RECORD_MAGIC, value, {0, 0, 0}, 0 };
        rec.crc16 = crc16_ccitt(
            reinterpret_cast<const uint8_t*>(&rec), sizeof(rec) - sizeof(rec.crc16));
        // Remove + recreate to ensure clean write (LittleFS handles wear).
        InternalFS.remove(fileName());
        File f(InternalFS);
        if (!f.open(fileName(), FILE_O_WRITE)) {
            SerialLine::write(BLINKY_SERIAL, "[FALLBACK] RebootFrequencyCounter: file open failed");
            return false;
        }
        const size_t written = f.write(reinterpret_cast<const uint8_t*>(&rec), sizeof(rec));
        f.close();
        if (written != sizeof(rec)) {
            char line[80];
            snprintf(line, sizeof(line), "[FALLBACK] RebootFrequencyCounter: short write (%u/%u bytes)",
                     static_cast<unsigned>(written), static_cast<unsigned>(sizeof(rec)));
            SerialLine::write(BLINKY_SERIAL, line);
            return false;
        }
        return true;
    }
};

// CrashLoopDetector's recovery: the BLE DFU bootloader, for sealed devices.
struct CrashRecovery {
    static constexpr bool kIsBootloader = true;
    static const __FlashStringHelper* description() { return F("entering BLE DFU recovery"); }
    static void enter() { BootRegs::enterBleDfu(); }  // never returns
};

}  // namespace nrf52840

#endif  // BLINKY_PLATFORM_NRF52840
