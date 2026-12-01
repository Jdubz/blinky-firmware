#pragma once
#include "../Platform.h"

#ifdef BLINKY_PLATFORM_ESP32S3

/**
 * CpuLoad — how busy each core is, and which tasks make it busy, for `json info`
 * ("cpuLoad", "taskCpu"; docs/ESP32_REFACTOR_PLAN.md, "Task table").
 *
 * FreeRTOS run-time stats (CONFIG_FREERTOS_GENERATE_RUN_TIME_STATS, on in arduino-esp32's
 * build) count each task's running time in esp_timer microseconds. sample() reads every
 * task's counter (~1 Hz, from loop()); each closed window (kWindowMs) turns the deltas into
 * percentages:
 *   cpuLoad[c]  100 - IDLE<c>'s share of core c: everything else that ran there, ISRs
 *               included (they run on the interrupted task's time)
 *   taskCpu     each task's share of one core over the window, the busiest kMaxTasks of
 *               them (IDLE excluded), so a task that moves between cores (CoreRole::Any)
 *               still reads as one number
 * The counters are 32-bit microseconds (wrap after ~71 min); deltas over a 1 s sample are
 * wrap-safe. A delta larger than the sample's elapsed time is dropped: it means the handle
 * now belongs to a different task (one deleted, another created at the same TCB address
 * between two samples), and its counter isn't comparable.
 * uxTaskGetSystemState walks every task under the kernel lock (with each task's unused-stack
 * scan), once a second on the loop task. How long it holds the lock is measured, the worst
 * over the window: `json info` "cpuSampleMaxUs". It fills the array only if the array holds
 * every task (it returns 0 otherwise), so the array is sized well above today's ~20 tasks and
 * a skipped sample is counted ("cpuSampleSkips").
 */

#include <Arduino.h>
#include <string.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <esp_timer.h>

namespace esp32s3 {

class CpuLoad {
public:
    static constexpr uint32_t kWindowMs = 5000;
    static constexpr int kMaxTasks = 8;     // reported in taskCpu
    static constexpr int kMaxTracked = 48;  // tasks followed between samples (~20 today)

    struct TaskShare {
        char name[configMAX_TASK_NAME_LEN];
        uint16_t permille;  // of one core over the window
    };
    struct Window {
        uint16_t corePermille[2];
        TaskShare tasks[kMaxTasks];
        uint8_t taskCount;
        bool valid;  // false until the first window closes
        uint32_t sampleMaxUs;   // the longest uxTaskGetSystemState walk in the window
        uint32_t sampleSkips;   // samples skipped since boot (more tasks than kMaxTracked)
    };

    // ~1 Hz, from loop().
    static void sample() {
        State& s = state();
        uint32_t total = 0;
        const int64_t t0 = esp_timer_get_time();
        const UBaseType_t n = uxTaskGetSystemState(s.status, kMaxTracked, &total);
        const uint32_t walkUs = static_cast<uint32_t>(esp_timer_get_time() - t0);
        if (walkUs > s.sampleMaxUs) s.sampleMaxUs = walkUs;
        if (n == 0) {  // more tasks than kMaxTracked: the call fills nothing
            s.sampleSkips++;
            return;
        }

        if (s.started) {
            const uint32_t elapsed = total - s.lastTotal;
            s.windowUs += elapsed;
            for (UBaseType_t i = 0; i < n; i++) {
                const TaskStatus_t& t = s.status[i];
                const uint32_t prev = prevCounter(s, t.xHandle);
                if (prev == kUnknown) continue;  // new since the last sample
                const uint32_t delta = t.ulRunTimeCounter - prev;
                if (delta > elapsed) continue;  // the handle is a new task's: not comparable
                const bool idle = strncmp(t.pcTaskName, "IDLE", 4) == 0;
                if (idle && t.xCoreID >= 0 && t.xCoreID < 2) {
                    s.idleUs[t.xCoreID] += delta;
                } else if (!idle) {
                    addTaskTime(s, t.pcTaskName, delta);
                }
            }
        }
        for (UBaseType_t i = 0; i < n; i++) {
            s.prevHandle[i] = s.status[i].xHandle;
            s.prevCounter[i] = s.status[i].ulRunTimeCounter;
        }
        s.prevCount = n;
        s.lastTotal = total;
        s.started = true;

        const uint32_t now = millis();
        if (s.windowStartMs == 0) s.windowStartMs = now ? now : 1;
        if (now - s.windowStartMs >= kWindowMs && s.windowUs > 0) closeWindow(s, now);
    }

    // The last closed window; safe from any task.
    static Window last() {
        Window w;
        portENTER_CRITICAL(&lock());
        w = closed();
        portEXIT_CRITICAL(&lock());
        return w;
    }

private:
    static constexpr uint32_t kUnknown = 0xFFFFFFFFu;

    struct Accum {
        char name[configMAX_TASK_NAME_LEN];
        uint32_t us;
    };
    struct State {
        TaskStatus_t status[kMaxTracked];
        TaskHandle_t prevHandle[kMaxTracked];
        uint32_t prevCounter[kMaxTracked];
        UBaseType_t prevCount;
        uint32_t lastTotal;
        bool started;
        uint32_t windowStartMs;
        uint64_t windowUs;
        uint64_t idleUs[2];
        Accum accum[kMaxTracked];
        int accumCount;
        uint32_t sampleMaxUs;
        uint32_t sampleSkips;
    };

    static State& state() {
        static State s;  // zero-initialized (static storage), touched only by sample()
        return s;
    }
    static Window& closed() {
        static Window w;
        return w;
    }
    static portMUX_TYPE& lock() {
        static portMUX_TYPE mux = portMUX_INITIALIZER_UNLOCKED;
        return mux;
    }

    static uint32_t prevCounter(const State& s, TaskHandle_t h) {
        for (UBaseType_t i = 0; i < s.prevCount; i++) {
            if (s.prevHandle[i] == h) return s.prevCounter[i];
        }
        return kUnknown;
    }

    // Accumulated by name, so a task that was deleted and recreated stays one entry.
    static void addTaskTime(State& s, const char* name, uint32_t us) {
        for (int i = 0; i < s.accumCount; i++) {
            if (strncmp(s.accum[i].name, name, configMAX_TASK_NAME_LEN) == 0) {
                s.accum[i].us += us;
                return;
            }
        }
        if (s.accumCount == kMaxTracked) return;
        Accum& a = s.accum[s.accumCount++];
        strncpy(a.name, name, configMAX_TASK_NAME_LEN - 1);
        a.name[configMAX_TASK_NAME_LEN - 1] = '\0';
        a.us = us;
    }

    static uint16_t permille(uint64_t part, uint64_t whole) {
        if (whole == 0) return 0;
        const uint64_t p = (part * 1000 + whole / 2) / whole;
        return static_cast<uint16_t>(p > 1000 ? 1000 : p);
    }

    static void closeWindow(State& s, uint32_t now) {
        Window w = {};
        for (int c = 0; c < 2; c++) {
            const uint64_t idle = s.idleUs[c] > s.windowUs ? s.windowUs : s.idleUs[c];
            w.corePermille[c] = static_cast<uint16_t>(1000 - permille(idle, s.windowUs));
        }
        // The busiest kMaxTasks, by selection (accumCount is small).
        bool taken[kMaxTracked] = {};
        for (int k = 0; k < kMaxTasks; k++) {
            int best = -1;
            for (int i = 0; i < s.accumCount; i++) {
                if (!taken[i] && (best < 0 || s.accum[i].us > s.accum[best].us)) best = i;
            }
            if (best < 0 || s.accum[best].us == 0) break;
            taken[best] = true;
            memcpy(w.tasks[k].name, s.accum[best].name, configMAX_TASK_NAME_LEN);
            w.tasks[k].permille = permille(s.accum[best].us, s.windowUs);
            w.taskCount = static_cast<uint8_t>(k + 1);
        }
        w.valid = true;
        w.sampleMaxUs = s.sampleMaxUs;
        w.sampleSkips = s.sampleSkips;
        portENTER_CRITICAL(&lock());
        closed() = w;
        portEXIT_CRITICAL(&lock());

        s.windowStartMs = now ? now : 1;
        s.windowUs = 0;
        s.sampleMaxUs = 0;
        s.idleUs[0] = s.idleUs[1] = 0;
        s.accumCount = 0;
    }
};

}  // namespace esp32s3

#endif  // BLINKY_PLATFORM_ESP32S3
