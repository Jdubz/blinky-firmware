#pragma once
#include "../Platform.h"

#ifdef BLINKY_PLATFORM_ESP32S3

#ifndef BLINKY_RT_TASKS_TYPES
#error "include core/rt/Tasks.h, not TaskHal.h"
#endif

/**
 * The ESP32-S3's task mapping for core/rt/Tasks.h (ESP-IDF's SMP FreeRTOS, two cores):
 *   prio(level)        0 (tskIDLE_PRIORITY) for Background and BelowLoop, 1 (arduino-esp32's
 *                      loop task) for Loop, 2 for AboveLoop, 5 for Listener: above every
 *                      application task, so nothing of ours delays the audio clock on its
 *                      core, and below what ESP-IDF runs there (arduino-esp32 3.3.12's
 *                      sdkconfig and NimBLE-Arduino 2.5.2: the NimBLE host task at
 *                      configMAX_PRIORITIES - 4 = 21 and the BT controller, both pinned to
 *                      core 0; esp_timer 22, core 0; the IPC tasks 24), so BLE always
 *                      preempts it. The listener blocks between steps (vTaskDelay), so its
 *                      core's idle task runs (the task watchdog watches both idle tasks).
 *   coreFor(role)      Render: BLINKY_CORE_RENDER, Audio: BLINKY_CORE_AUDIO (the target
 *                      file's defines, tools/targets/esp32s3.json); Any: tskNO_AFFINITY
 *   stackBytes(s)      the ESP32-S3 column; ESP-IDF takes the stack in bytes
 *   kAudioMode         BLINKY_AUDIO_MODE: InlineInLoop (single-core profile) or Task
 *   Spinlock           a cross-core critical section (portMUX), for state two cores share
 * loop() runs on the core the board option LoopCore picks (ARDUINO_RUNNING_CORE), and the
 * renderer is loop(), so BLINKY_CORE_RENDER must name that core.
 */

#include <Arduino.h>

#if !defined(BLINKY_CORE_RENDER) || !defined(BLINKY_CORE_AUDIO) || !defined(BLINKY_AUDIO_MODE)
#error "BLINKY_CORE_RENDER / BLINKY_CORE_AUDIO / BLINKY_AUDIO_MODE undefined: build with scripts/build.sh --target esp32s3 (tools/targets/esp32s3.json defines them)"
#endif
static_assert((BLINKY_CORE_RENDER == 0 || BLINKY_CORE_RENDER == 1) &&
              (BLINKY_CORE_AUDIO == 0 || BLINKY_CORE_AUDIO == 1),
              "BLINKY_CORE_RENDER / BLINKY_CORE_AUDIO must be core 0 or 1");
static_assert(BLINKY_CORE_RENDER == ARDUINO_RUNNING_CORE,
              "BLINKY_CORE_RENDER must be the loop's core (board option LoopCore): the renderer is loop()");

namespace esp32s3 {

struct TaskHal {
    // As a task the listener has core 0 to itself: its step's wall time is its CPU time.
    static constexpr bool kListenerOwnsCore = true;
    static constexpr rt::Mode kAudioMode = rt::Mode::BLINKY_AUDIO_MODE;
    static_assert(rt::kPrioCount == 5, "map the new rt::Prio level here");
    static constexpr UBaseType_t prio(rt::Prio p) {
        return (p == rt::Prio::Background || p == rt::Prio::BelowLoop) ? tskIDLE_PRIORITY
             : p == rt::Prio::Loop                                      ? 1
             : p == rt::Prio::AboveLoop                                 ? 2
             : /* rt::Prio::Listener */                                   5;
    }
    static constexpr BaseType_t coreFor(rt::CoreRole r) {
        return r == rt::CoreRole::Render ? BLINKY_CORE_RENDER
             : r == rt::CoreRole::Audio  ? BLINKY_CORE_AUDIO
             : /* rt::CoreRole::Any */     tskNO_AFFINITY;
    }
    static constexpr uint16_t stackBytes(rt::StackBytes s) { return s.esp32s3; }

    static bool create(const char* name, TaskFunction_t entry, uint16_t bytes, void* arg,
                       UBaseType_t prio, BaseType_t core, TaskHandle_t* out) {
        return xTaskCreatePinnedToCore(entry, name, bytes, arg, prio, out, core) == pdPASS;
    }

    // A short critical section shared by tasks on both cores (ESP-IDF's portMUX: interrupts
    // off on this core, spinning while the other core holds it). Hold it for a few loads and
    // stores, never across a call that can block.
    class Spinlock {
    public:
        Spinlock() : mux_(portMUX_INITIALIZER_UNLOCKED) {}
        void lock() { portENTER_CRITICAL(&mux_); }
        void unlock() { portEXIT_CRITICAL(&mux_); }

    private:
        portMUX_TYPE mux_;
    };
};

}  // namespace esp32s3

#endif  // BLINKY_PLATFORM_ESP32S3
