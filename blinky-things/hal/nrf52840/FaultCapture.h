#pragma once
#include "../Platform.h"

#ifdef BLINKY_PLATFORM_NRF52840

#include "../../core/boot/FaultRecord.h"

/**
 * The nRF52840's HardFault capture (FaultCapture.cpp; core/boot/FaultRecord.h).
 *
 * HardFault_Handler replaces the core's (Seeed nRF52 1.1.10 cores/nRF5/debug.cpp, which only
 * resets): it saves the stacked PC, LR and xPSR, the fault status and address registers, the
 * stack pointer and the running task into a FaultRecord in RAM that a soft reset keeps, then
 * resets the chip exactly as the core's did (NVIC_SystemReset: RESETREAS SREQ, 0x4). So
 * BootGuard and CrashLoopDetector see the same resets as before.
 *
 * The record's RAM: 4 KB below __HeapLimit (the top of newlib's heap, under the 2 KB MSP
 * stack). Nothing between the fault and the next setup() writes there:
 *   - the core's Reset_Handler copies .data, zeroes .bss and paints only the MSP stack
 *     (__StackLimit up, 0xADADADAD), so the heap region keeps its contents;
 *   - our bootloader's RAM is 0x20008000 up with its stack at the top of RAM (0x20040000):
 *     the record is 6 KB below that, past its stack's depth;
 *   - the heap grows up from __HeapBase and reaches its top only near the LED ceiling, long
 *     after setup() has taken the record (blinky-firmware docs: ~71 B/LED).
 * At run time the slot may hold live heap data: the handler overwrites it only on the way to a
 * reset, and the next boot accepts it only with its magic and CRC.
 *
 * The core's debug.cpp also defines HardFault_Handler (strong): nothing may pull that object
 * into the link. The sketch's one reference to it was dbgHeapTotal (now InfoHal's own
 * __HeapLimit - __HeapBase). Should a dbg* call come back, the link fails with "multiple
 * definition of HardFault_Handler": loud, never a silent second handler.
 */
namespace nrf52840 {

struct FaultCapture {
    // Once, early in setup() (after SafeBootWatchdog::begin(): a boot that goes to recovery
    // leaves the record for the boot after it): a valid record is copied out and the RAM copy
    // cleared. True if there was one.
    static bool takeAtBoot();
    // The record taken this boot, or nullptr.
    static const FaultRecord* last();
};

}  // namespace nrf52840

#endif  // BLINKY_PLATFORM_NRF52840
