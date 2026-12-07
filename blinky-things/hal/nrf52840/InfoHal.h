#pragma once
#include "../Platform.h"

#ifdef BLINKY_PLATFORM_NRF52840

/**
 * The nRF52840's facts for core/diag/ (MemTelemetry, DeviceInfo: `json info`):
 *   name()              "platform": "nrf52840"
 *   serialNumber()      "sn": FICR DEVICEID, high word first (the USB serial number)
 *   heapTotal() / readHeap()   newlib's heap: __HeapLimit - __HeapBase, bytes in use, and
 *                       bytes ever claimed from sbrk (newlib-nano never returns them)
 *   kHeapLoopTaskOnly   true: mallinfo() walks the heap, so it runs on the loop task only
 *   mallocIsr()         heap calls from interrupt context (hal/MallocLock.cpp); must stay 0
 *   micDma*()           0: the PDM driver hands every buffer to the mic ring
 *   ledTx*()            the PWM strip's transmit task; its errors aren't reported here
 * The fields, their order and the logs are core/diag/'s.
 */

#include <Arduino.h>
#include <stdio.h>
#include <malloc.h>
#include "../MallocLock.h"
#include "../hardware/Nrf52PwmLedStrip.h"

// The linker script's heap bounds (cores/nRF5/linker/nrf52_common.ld). Not the core's dbgHeapTotal(),
// which is the same difference: it would link debug.cpp, whose HardFault_Handler is ours to
// define (hal/nrf52840/FaultCapture.h).
extern "C" uint32_t __HeapBase[];
extern "C" uint32_t __HeapLimit[];

namespace nrf52840 {

struct Info {
    static const __FlashStringHelper* name() { return F("nrf52840"); }

    static void serialNumber(char (&out)[17]) {
        snprintf(out, sizeof(out), "%08lX%08lX",
                 (unsigned long)NRF_FICR->DEVICEID[1],
                 (unsigned long)NRF_FICR->DEVICEID[0]);
    }

    static constexpr bool kHeapLoopTaskOnly = true;
    static uint32_t heapTotal() {
        return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(__HeapLimit) - reinterpret_cast<uintptr_t>(__HeapBase));
    }
    // The core wraps malloc/free into FreeRTOS heap_3; MallocLock adds the newlib lock that
    // mallinfo takes (#223). Held against other tasks while it walks.
    static void readHeap(uint32_t& used, uint32_t& peak) {
        vTaskSuspendAll();
        struct mallinfo mi = mallinfo();
        xTaskResumeAll();
        used = static_cast<uint32_t>(mi.uordblks);
        peak = static_cast<uint32_t>(mi.arena);
    }

    static uint32_t mallocIsr() { return MallocLock_isrAllocCount; }

    // No "cpuLoad" / "taskCpu" / PSRAM fields: the core's FreeRTOS keeps no run-time stats,
    // and there is no PSRAM.
    static void sampleCpu() {}
    template <class P> static void printCpuAndPsram(P&) {}

    static uint32_t micDmaOverflows() { return 0; }
    static uint32_t micDmaSamplesLost() { return 0; }

    static uint32_t ledTxStackFree() { return Nrf52PwmLedStrip::txStackFreeBytes(); }
    static constexpr bool kLedTxErrors = false;
    static uint32_t ledTxErrors() { return Nrf52PwmLedStrip::txErrors(); }
};

}  // namespace nrf52840

#endif  // BLINKY_PLATFORM_NRF52840
