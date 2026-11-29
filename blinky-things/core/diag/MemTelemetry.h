#pragma once

#include <Arduino.h>
#include "../../inputs/SerialOut.h"  // BLINKY_SERIAL: run-time logs (#23)

namespace diag {

/**
 * MemTelemetry — stack and heap headroom for `json info` (#186, #187), written once for
 * both platforms (hal/MemTelemetry.h instantiates it over platform::Info).
 *
 * Stack: FreeRTOS fills each task stack with a known pattern at creation;
 * uxTaskGetStackHighWaterMark() reports the smallest headroom ever seen. The loop task's
 * handle is private to the core's main.cpp, so setup() (which the core runs inside that
 * task) captures it: a command doesn't always run on the loop task, so "current task"
 * could measure the wrong stack. ESP-IDF counts stacks in bytes (StackType_t is uint8_t),
 * the nRF52840 port in words, so stackFreeBytes() reads the same on both.
 *
 * Heap: the platform's numbers (Info::heapTotal(), readHeap()), sampled ~1 Hz by loop()
 * and cached, so `json info` from any task prints the cache and never walks the heap. Where
 * the walk is the loop task's alone (Info::kHeapLoopTaskOnly: newlib's mallinfo on the
 * nRF52840), sampleHeap() refuses, loudly, on any other task. The cache is written and
 * read with the scheduler held, so no task sees a torn update.
 */
template <class Info>
class MemTelemetry {
public:
    struct HeapInfo {
        uint32_t total;  // heap region size
        uint32_t used;   // bytes currently allocated
        uint32_t peak;   // nRF52840: bytes ever claimed from sbrk; ESP32-S3: the most ever in use
        bool valid;      // false until the loop task has sampled once
    };

    static TaskHandle_t& loopTaskSlot() {
        static TaskHandle_t handle = nullptr;  // POD, constant-initialized: no guard
        return handle;
    }

    // Call once from setup(); records the core's "loop" task.
    static void captureLoopTask() { loopTaskSlot() = xTaskGetCurrentTaskHandle(); }

    // Minimum free stack ever, in bytes. nullptr = the calling task.
    static uint32_t stackFreeBytes(TaskHandle_t task) {
        return static_cast<uint32_t>(uxTaskGetStackHighWaterMark(task)) * sizeof(StackType_t);
    }

    static void sampleHeap() {
        if (Info::kHeapLoopTaskOnly) {
            TaskHandle_t loopTask = loopTaskSlot();
            if (!loopTask || xTaskGetCurrentTaskHandle() != loopTask) {
                static bool logged = false;
                if (!logged) {
                    logged = true;
                    BLINKY_SERIAL.println(F("[ERROR] MemTelemetry::sampleHeap called off the loop task; heap stats not sampled"));
                }
                return;
            }
        }
        const uint32_t total = Info::heapTotal();
        uint32_t used = 0;
        uint32_t peak = 0;
        Info::readHeap(used, peak);
        vTaskSuspendAll();
        HeapInfo& cache = heapCache();
        cache.total = total;
        cache.used = used;
        cache.peak = peak;
        cache.valid = true;
        xTaskResumeAll();
    }

    // Last loop-task sample; safe from any task.
    static HeapInfo heap() {
        vTaskSuspendAll();
        HeapInfo h = heapCache();
        xTaskResumeAll();
        return h;
    }

private:
    static HeapInfo& heapCache() {
        static HeapInfo cache = {0, 0, 0, false};  // POD, constant-initialized
        return cache;
    }
};

}  // namespace diag
