#pragma once

#include <Arduino.h>
#include "../../inputs/SerialOut.h"  // BLINKY_SERIAL (#23)

/**
 * BootGuard — the boot-fail policy, written once for both platforms (hal/SafeBootWatchdog.h
 * instantiates it as SafeBootWatchdog over the platform's boot register and watchdog).
 *
 *   - begin(), the first call in setup(): read the count of boots since the last
 *     markStable(); at BOOT_FAIL_THRESHOLD consecutive failed boots, clear it and enter
 *     recovery (never returns); else count this boot first (a crash later in setup()
 *     is already counted), then arm the hardware watchdog (WDT_TIMEOUT_SECONDS).
 *   - feed(), every loop iteration and at slow setup phases.
 *   - markStable(), deferred to 60 s of uptime by loop(): this boot is good.
 *
 * The count lives where a reset keeps it and a power cycle clears it (GPREGRET2 on the
 * nRF52840, RTC no-init memory on the S3), so a USB power cycle always gives the chip a
 * fresh start. CrashLoopDetector covers what that misses (crashes after markStable(),
 * crashes across power cycles).
 *
 * Regs (the boot register), all static:
 *   uint8_t readCount();          boots since the last markStable() (0 after power-on)
 *   void writeCount(uint8_t);
 *   void clearHandshake();        the bootloader's app-handshake counter, if it has one
 *   void confirmApp();            at markStable(): confirm a freshly updated image, if the
 *                                 bootloader can roll one back (S3: ESP-IDF app rollback)
 *   void enterRecovery();         never returns: nRF52840 UF2 / BLE DFU bootloader, S3 ROM download mode
 * Wdt (the hardware watchdog), all static:
 *   int start(uint32_t seconds);  0, or the error that left it unarmed
 *   void feed();
 */
template <class Regs, class Wdt>
class BootGuard {
public:
    // Enter recovery after this many consecutive failed boots.
    static constexpr uint8_t BOOT_FAIL_THRESHOLD = 3;

    // Longer than the worst-case setup() (NN init ~1 s, LED test ~3 s, serial delay ~1 s;
    // the slow phases feed() too).
    static constexpr uint32_t WDT_TIMEOUT_SECONDS = 15;

    static void begin() {
        // The bootloader's own pre-begin() counter (nRF52840: GPREGRET 0x1N): reaching
        // begin() means the app booted past static init, so its worry has passed. The
        // count below handles crashes from here on.
        Regs::clearHandshake();

        bootCount_ = Regs::readCount();
        if (bootCount_ >= BOOT_FAIL_THRESHOLD) {
            Regs::writeCount(0);    // the boot after recovery starts fresh
            Regs::enterRecovery();  // never returns
        }
        // Before anything else: if the next lines crash, this boot is already counted.
        Regs::writeCount(static_cast<uint8_t>(bootCount_ + 1));

        // If setup() hangs, the watchdog resets the chip.
        // Always 0 for the nRF52840's WDT (it can't refuse); the S3's task watchdog can.
        const int err = Wdt::start(WDT_TIMEOUT_SECONDS);
        // cppcheck-suppress knownConditionTrueFalse
        wdtStarted_ = (err == 0);
        // cppcheck-suppress knownConditionTrueFalse
        if (!wdtStarted_) {
            BLINKY_SERIAL.print(F("[FALLBACK] SafeBootWatchdog: watchdog not armed (err="));
            BLINKY_SERIAL.print(err);
            BLINKY_SERIAL.println(F("): a hung loop will not reset the chip"));
        }
        feed();  // the first timeout window starts now
    }

    static void feed() {
        if (wdtStarted_) Wdt::feed();
    }

    // This boot is good: clear the count, and confirm the image to a bootloader that would
    // otherwise roll it back (docs/ESP32S3_OTA.md).
    static void markStable() {
        Regs::writeCount(0);
        Regs::confirmApp();
        feed();
    }

    // loop() at 60 s, after markStable(): the handshake clear again, as defense in depth
    // (begin()'s is the load-bearing one).
    static void clearBootAttemptCounter() { Regs::clearHandshake(); }

    // Boots counted before this one (diagnostics).
    static uint8_t getBootCount() { return bootCount_; }
    static bool isWdtActive() { return wdtStarted_; }

private:
    static bool wdtStarted_;
    static uint8_t bootCount_;
};

template <class R, class W>
bool BootGuard<R, W>::wdtStarted_ = false;
template <class R, class W>
uint8_t BootGuard<R, W>::bootCount_ = 0;
