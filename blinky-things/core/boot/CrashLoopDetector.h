#pragma once

#include <Arduino.h>
#include <stdio.h>
#include "../../inputs/SerialOut.h"  // BLINKY_SERIAL (#23)
#include "../../inputs/SerialLine.h"  // run-time lines: one write each
#include "../rt/Tasks.h"              // the clear task's row: rt::TaskId::CrashClear

/**
 * CrashLoopDetector — the crash-loop policy, written once for both platforms
 * (hal/RebootFrequencyCounter.h instantiates it as RebootFrequencyCounter).
 *
 * Complements BootGuard (SafeBootWatchdog):
 *
 *   BootGuard (reset-kept register)      CrashLoopDetector (flash)
 *   ─────────────────────────────        ──────────────────────────────
 *   Survives:  watchdog / soft reset     Survives:  any reset, power cycle
 *   Wiped by:  power-on reset            Wiped by:  only this module
 *   Catches:   setup() crashes within    Catches:   runtime crashes that
 *              a single power session               survive markStable(),
 *                                                   even across power cycles
 *
 * A runtime bug that crashes after the 60 s markStable() clears BootGuard's count on
 * every boot, and a sculpture that loses power between crashes has no register history:
 * without a flash count, such a crash loop never reaches recovery.
 *
 *   1. checkAndIncrement(), early in setup() once the counter's storage is up: reads this
 *      boot's reset reason and the stored count. ONLY a fault reset (watchdog, or CPU
 *      lockup / panic) increments it; a clean power-on, brownout, reset pin or operator
 *      soft reset (`reboot`, DFU entry) leaves it unchanged, so rapid operator power
 *      cycling isn't mistaken for a crash loop (the 2026-10-15 cart blackout). Nor does a
 *      clean reset decrement it: a real crash history interleaved with power loss still
 *      accumulates across power cycles.
 *   2. At REBOOT_THRESHOLD: clear the count, call the hook (the sketch quarantines the
 *      device config, so the next boot runs safe mode instead of the crashing config),
 *      then the platform's recovery (nRF52840: the BLE DFU bootloader, never returns; S3:
 *      none, the boot goes on into safe mode, the ROM's download mode being always there).
 *      Where recovery is a bootloader, a failed clear skips it: the device would otherwise
 *      re-enter recovery on every power-on.
 *   3. tickStable(), from loop(): after STABLE_UPTIME_MS, clear the count, only if it isn't
 *      0 already (every healthy boot), and then from a task below the loop (`rfcc` in
 *      core/rt/TaskTable.h, with the stack the storage's write path needs), never the loop
 *      itself: a flash write can hold the loop for ~1 s (blinky-firmware#4, #191). The task
 *      retries every CLEAR_RETRY_MS until a write lands.
 *
 * Reset reasons are nRF52840 RESETREAS bits on both platforms (the S3 maps
 * esp_reset_reason() onto them), so `json info` resetReason reads the same:
 * 0x1 reset pin, 0x2 watchdog, 0x4 soft reset, 0x8 CPU lockup / panic; 0 power-on.
 *
 * Counter (the stored count), all static:
 *   bool read(uint8_t& out);   false: storage unreachable (detection degraded this boot).
 *                              A missing or corrupt record reads as 0 (fail-safe: never a
 *                              spurious recovery on first install); logs say which.
 *   bool write(uint8_t value); false on failure (logged)
 * Reason, all static:
 *   uint32_t bits();           this boot's reset reason as RESETREAS bits
 *   void printRaw(Print&);     the platform's own value, for the boot log
 * Recovery, all static:
 *   static constexpr bool kIsBootloader;     a failed clear must skip it (see 2.)
 *   const __FlashStringHelper* description();
 *   void enter();              may return (S3)
 */
template <class Counter, class Reason, class Recovery>
class CrashLoopDetector {
public:
    // Recovery once this many fault boots have accumulated without a stable boot between.
    static constexpr uint8_t REBOOT_THRESHOLD = 5;

    // Uptime before the count clears: longer than a "runs a while, then the bug" window,
    // short enough for the fleet server to observe and intervene.
    static constexpr uint32_t STABLE_UPTIME_MS = 5UL * 60UL * 1000UL;

    // A failed clear's retry period: only a degraded filesystem retries, and every loop
    // iteration would hammer it.
    static constexpr uint32_t CLEAR_RETRY_MS = 60UL * 1000UL;

    // Watchdog (DOG, 0x2) and CPU lockup (LOCKUP, 0x8). Not SREQ (our own `reboot` and DFU
    // entry) nor RESETPIN: operator and power actions must not look like a crash loop. The
    // accepted trade-off: a crash that resets without either bit (a fault handler calling
    // NVIC_SystemReset) doesn't count here; BootGuard still catches setup()-phase faults.
    static constexpr uint32_t RESET_FAULT_MASK = 0x2 | 0x8;

    using OnThresholdHook = void (*)();
    static void setOnThresholdHook(OnThresholdHook h) { hook_ = h; }

    static void checkAndIncrement() {
        lastResetReason_ = Reason::bits();
        uint8_t count = 0;
        if (!Counter::read(count)) {
            BLINKY_SERIAL.println(F("[FALLBACK] RebootFrequencyCounter: crash-loop detection degraded this boot"));
            bootCount_ = 0;
            flashCounter_ = 1;  // unknown: let tickStable() try to clear it
            return;
        }
        bootCount_ = count;
        flashCounter_ = count;

        if ((lastResetReason_ & RESET_FAULT_MASK) == 0) {
            BLINKY_SERIAL.print(F("[BOOT] RebootFrequencyCounter: non-fault reset ("));
            Reason::printRaw(BLINKY_SERIAL);
            BLINKY_SERIAL.print(F(") — counter held at "));
            BLINKY_SERIAL.print(count);
            BLINKY_SERIAL.print(F("/"));
            BLINKY_SERIAL.println(REBOOT_THRESHOLD);
            return;
        }
        BLINKY_SERIAL.print(F("[BOOT] RebootFrequencyCounter: fault reset ("));
        Reason::printRaw(BLINKY_SERIAL);
        BLINKY_SERIAL.println(F(")"));

        // uint16_t: the comparison stays right if the threshold ever crosses 255.
        const uint16_t next = static_cast<uint16_t>(count) + 1;
        if (next >= REBOOT_THRESHOLD) {
            BLINKY_SERIAL.print(F("[BOOT] RebootFrequencyCounter threshold reached ("));
            BLINKY_SERIAL.print(next);
            BLINKY_SERIAL.print(F("/"));
            BLINKY_SERIAL.print(REBOOT_THRESHOLD);
            BLINKY_SERIAL.print(F(") — "));
            BLINKY_SERIAL.println(Recovery::description());

            // Clear first: a power cycle in recovery would otherwise leave the count at the
            // threshold and re-enter recovery after every boot that follows.
            // cppcheck-suppress knownConditionTrueFalse
            if (Counter::write(0)) {
                flashCounter_ = 0;
            }
            // cppcheck-suppress knownConditionTrueFalse
            else if (Recovery::kIsBootloader) {
                // What's on flash is unknown after a failed write: flashCounter_ stays
                // non-zero, so tickStable() retries the clear. A normal boot is safer than
                // a recovery loop; if the bug persists the threshold trips again.
                BLINKY_SERIAL.println(F("[FALLBACK] RebootFrequencyCounter: clear failed, "
                                        "skipping recovery this boot to avoid a permanent loop"));
                return;
            }
            // The caller quarantines what may have caused the loop (the device config).
            // Best effort: the hook logs its own errors, and recovery follows either way.
            if (hook_) hook_();
            // setup() writes through SerialOut's ring: let these lines out before a reset
            // (bounded).
            BLINKY_SERIAL.flush();
            Recovery::enter();  // the nRF52840's never returns
            return;
        }

        // On failure what's on flash is unknown: treat it as non-zero so tickStable()
        // still clears it. A failed persist delays the trip by a boot (the safe direction),
        // but the operator should hear that detection is degraded.
        flashCounter_ = static_cast<uint8_t>(next);
        if (!Counter::write(static_cast<uint8_t>(next))) {
            BLINKY_SERIAL.println(F("[FALLBACK] RebootFrequencyCounter: counter persist "
                                    "failed — crash-loop detection degraded this boot"));
        }
        BLINKY_SERIAL.print(F("[BOOT] RebootFrequencyCounter: "));
        BLINKY_SERIAL.print(next);
        BLINKY_SERIAL.print(F("/"));
        BLINKY_SERIAL.println(REBOOT_THRESHOLD);
    }

    // Every loop iteration; idempotent and non-blocking.
    static void tickStable(uint32_t nowMs) {
        if (stableMarked_ || clearStarted_) return;
        if (nowMs < STABLE_UPTIME_MS) return;
        if (static_cast<int32_t>(nowMs - nextSyncAttemptMs_) < 0) return;
        clearStarted_ = true;
        if (flashCounter_ == 0) {  // nothing to write
            stableMarked_ = true;
            logCleared();
            return;
        }
        if (!rt::start<rt::TaskId::CrashClear>(clearTaskMain, nullptr, nullptr)) {
            BLINKY_SERIAL.println(F("[FALLBACK] RebootFrequencyCounter: clear task not started, "
                                    "clearing on the loop (it stalls frames, blinky-firmware#4)"));
            if (Counter::write(0)) {
                flashCounter_ = 0;
                stableMarked_ = true;
                logCleared();
            } else {
                clearStarted_ = false;  // retry, at most once a CLEAR_RETRY_MS
                nextSyncAttemptMs_ = nowMs + CLEAR_RETRY_MS;
            }
        }
    }

    // The count read at boot, BEFORE this boot's increment (the 3rd consecutive fault boot
    // reads 2). Named for that off-by-one (PR #139 review).
    static uint8_t getPriorBootCount() { return bootCount_; }

    // This boot's reset reason (RESETREAS bits). 0 until checkAndIncrement() runs.
    static uint32_t getLastResetReason() { return lastResetReason_; }

private:
    // The one-shot clear task, below the loop: it runs only while the loop is blocked, so a
    // flash write's waits never hold a frame. Marks stable only once a write lands, so a
    // transient storage error never disarms the clear for the power session.
    static void clearTaskMain(void*) {
        while (!Counter::write(0)) {  // write() logged the failure
            vTaskDelay(pdMS_TO_TICKS(CLEAR_RETRY_MS));
        }
        flashCounter_ = 0;
        stableMarked_ = true;
        logCleared();
        vTaskDelete(nullptr);
    }

    // At run time, from the loop or the clear task: one write (SerialLine), so another
    // task's output can't land inside the line.
    static void logCleared() {
        char line[64];
        snprintf(line, sizeof(line), "[BOOT] RebootFrequencyCounter cleared (%lumin stable uptime)",
                 static_cast<unsigned long>(STABLE_UPTIME_MS / 60000UL));
        SerialLine::write(BLINKY_SERIAL, line);
    }

    static OnThresholdHook hook_;
    static volatile bool stableMarked_;  // set by the clear task, read by loop()
    static bool clearStarted_;
    static uint8_t bootCount_;
    // What this boot left in storage. tickStable() skips the clear when it's 0.
    static volatile uint8_t flashCounter_;
    static uint32_t lastResetReason_;
    static uint32_t nextSyncAttemptMs_;  // the on-loop fallback's next try
};

template <class C, class R, class V>
typename CrashLoopDetector<C, R, V>::OnThresholdHook CrashLoopDetector<C, R, V>::hook_ = nullptr;
template <class C, class R, class V>
volatile bool CrashLoopDetector<C, R, V>::stableMarked_ = false;
template <class C, class R, class V>
bool CrashLoopDetector<C, R, V>::clearStarted_ = false;
template <class C, class R, class V>
uint8_t CrashLoopDetector<C, R, V>::bootCount_ = 0;
template <class C, class R, class V>
volatile uint8_t CrashLoopDetector<C, R, V>::flashCounter_ = 0;
template <class C, class R, class V>
uint32_t CrashLoopDetector<C, R, V>::lastResetReason_ = 0;
template <class C, class R, class V>
uint32_t CrashLoopDetector<C, R, V>::nextSyncAttemptMs_ = 0;
