#pragma once
/**
 * SafeBootWatchdog — boot counter + hardware watchdog + automatic recovery: the shared
 * policy core/boot/BootGuard.h over this platform's boot register and watchdog
 * (hal/nrf52840/BootHal.h, hal/esp32s3/BootHal.h).
 *
 *   nRF52840: the count in GPREGRET2, the hardware WDT, recovery into the UF2 bootloader
 *             (USB attached) or BLE DFU (sealed devices); clears the bootloader's
 *             app-handshake counter (GPREGRET 0x1N, OPEN_ISSUES §3.1).
 *   ESP32-S3: the count in RTC no-init memory, the task watchdog on the loop task,
 *             recovery into the ROM's USB download mode.
 *
 * Both counts survive watchdog, soft and fault resets and are cleared by a power-on
 * reset, so a USB power cycle always gives the device a fresh start.
 *
 * Usage:
 *   void setup() {
 *     SafeBootWatchdog::begin();     // MUST be first — before any allocations
 *     // ... rest of setup ...
 *   }
 *   void loop() {
 *     SafeBootWatchdog::feed();       // Feed WDT every iteration
 *     // at 60 s of uptime: SafeBootWatchdog::markStable(), then
 *     // SafeBootWatchdog::clearBootAttemptCounter()
 *   }
 */

#include "BootHal.h"
#include "../core/boot/BootGuard.h"

using SafeBootWatchdog = BootGuard<platform::BootRegs, platform::Watchdog>;
