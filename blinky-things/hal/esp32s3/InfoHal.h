#pragma once
#include "../Platform.h"

#ifdef BLINKY_PLATFORM_ESP32S3

/**
 * The ESP32-S3's facts for core/diag/ (MemTelemetry, DeviceInfo: `json info`), the
 * counterparts of hal/nrf52840/InfoHal.h:
 *   name()              "platform": "esp32s3"
 *   serialNumber()      "sn": the eFuse MAC, high word first
 *   heapTotal() / readHeap()   the internal-RAM heap: its size, bytes in use now, and the
 *                       most ever in use (from the minimum free ever)
 *   sampleCpu() / printCpuAndPsram()   "cpuLoad" and "taskCpu" (CpuLoad.h, sampled ~1 Hz from
 *                       loop()), the sampler's own cost ("cpuSampleMaxUs", "cpuSampleSkips"),
 *                       and the PSRAM heap ("psramTotal", "psramUsed")
 *   kHeapLoopTaskOnly   false: ESP-IDF's heap is locked for every task
 *   mallocIsr()         0: ESP-IDF's allocator refuses allocations from interrupt context
 *                       outright (it asserts), so none can be attempted and survive to be
 *                       counted
 *   micDma*()           whole I2S DMA buffers the driver dropped when the loop fell behind
 *   ledTx*()            the RMT strip's transmit task, and frames the RMT refused (must
 *                       stay 0: `ledTxErrors`)
 * The fields, their order and the logs are core/diag/'s.
 */

#include <Arduino.h>
#include <stdio.h>
#include <esp_heap_caps.h>
#include "../DefaultHal.h"  // the PDM mic's DMA counters
#include "../hardware/Esp32RmtLedStrip.h"
#include "CpuLoad.h"

namespace esp32s3 {

struct Info {
    static const __FlashStringHelper* name() { return F("esp32s3"); }

    static void serialNumber(char (&out)[17]) {
        const uint64_t mac = ESP.getEfuseMac();
        snprintf(out, sizeof(out), "%08lX%08lX",
                 (unsigned long)(mac >> 32),
                 (unsigned long)(mac & 0xFFFFFFFF));
    }

    static constexpr bool kHeapLoopTaskOnly = false;
    static uint32_t heapTotal() {
        return static_cast<uint32_t>(heap_caps_get_total_size(MALLOC_CAP_INTERNAL));
    }
    static void readHeap(uint32_t& used, uint32_t& peak) {
        const uint32_t total = heapTotal();
        used = total - static_cast<uint32_t>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
        peak = total - static_cast<uint32_t>(heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL));
    }

    static uint32_t mallocIsr() { return 0; }

    static void sampleCpu() { CpuLoad::sample(); }

    // Percentages with one decimal, from permille.
    template <class P>
    static void printPermille(P& out, uint16_t pm) {
        out.print(pm / 10);
        out.print('.');
        out.print(pm % 10);
    }

    // "cpuLoad": [core 0, core 1] in percent; "taskCpu": {task: percent of one core}, the
    // busiest tasks; both over the last closed CpuLoad window (null until one closes).
    // "psramTotal" / "psramUsed": the PSRAM heap, bytes (0 / 0 without PSRAM).
    template <class P>
    static void printCpuAndPsram(P& out) {
        const CpuLoad::Window w = CpuLoad::last();
        if (w.valid) {
            out.print(F(",\"cpuLoad\":["));
            printPermille(out, w.corePermille[0]);
            out.print(',');
            printPermille(out, w.corePermille[1]);
            out.print(F("],\"taskCpu\":{"));
            for (int i = 0; i < w.taskCount; i++) {
                if (i) out.print(',');
                out.print('"');
                out.print(w.tasks[i].name);  // FreeRTOS task names: no quotes or escapes
                out.print(F("\":"));
                printPermille(out, w.tasks[i].permille);
            }
            out.print('}');
            // How long the once-a-second task walk held the kernel lock (worst in the window),
            // and samples skipped because more tasks ran than CpuLoad tracks.
            out.print(F(",\"cpuSampleMaxUs\":"));
            out.print(w.sampleMaxUs);
            out.print(F(",\"cpuSampleSkips\":"));
            out.print(w.sampleSkips);
        } else {
            out.print(F(",\"cpuLoad\":null,\"taskCpu\":null,\"cpuSampleMaxUs\":null,\"cpuSampleSkips\":null"));
        }
        const size_t psTotal = heap_caps_get_total_size(MALLOC_CAP_SPIRAM);
        out.print(F(",\"psramTotal\":"));
        out.print(static_cast<uint32_t>(psTotal));
        out.print(F(",\"psramUsed\":"));
        out.print(static_cast<uint32_t>(psTotal - heap_caps_get_free_size(MALLOC_CAP_SPIRAM)));
    }

    static uint32_t micDmaOverflows() { return DefaultHal::pdm().dmaOverflows(); }
    static uint32_t micDmaSamplesLost() { return DefaultHal::pdm().dmaSamplesLost(); }

    static uint32_t ledTxStackFree() { return Esp32RmtLedStrip::txStackFreeBytes(); }
    static constexpr bool kLedTxErrors = true;
    static uint32_t ledTxErrors() { return Esp32RmtLedStrip::txErrors(); }
};

}  // namespace esp32s3

#endif  // BLINKY_PLATFORM_ESP32S3
