#pragma once
#include "../Platform.h"

#ifdef BLINKY_PLATFORM_NRF52840

#ifndef BLINKY_RT_TASKS_TYPES
#error "include core/rt/Tasks.h, not TaskHal.h"
#endif

/**
 * The nRF52840's task mapping for core/rt/Tasks.h (the Adafruit core's FreeRTOS, one core):
 *   prio(level)        TASK_PRIO_LOWEST for Background, BelowLoop and Listener, TASK_PRIO_LOW
 *                      (the loop task) for Loop, TASK_PRIO_NORMAL (the core's callback task;
 *                      below Bluefruit's) for AboveLoop. Time slicing is off, so tasks at the
 *                      idle level share it by blocking.
 *   coreFor(role)      one core: the role is ignored
 *   stackBytes(s)      the nRF52840 column; create() hands FreeRTOS words (StackType_t)
 *   Spinlock           a short critical section (one core: interrupts masked to the syscall
 *                      ceiling), for the listener's latency sums against the console
 *
 * The audio listener is a task here (kAudioMode), BELOW the loop: on one core the renderer (the
 * loop, woken by the 60 fps frame clock, hal/nrf52840/PresentClock.h) must preempt the audio
 * work, or a 7 ms ACF decision would make a frame late (docs/LED_FRAME_PACING_RESEARCH_2026_11.md,
 * §3). The loop blocks on the clock for most of each slot and the listener gets that time; the
 * AudioBus seqlock carries the result across, as between the ESP32-S3's two cores. On the
 * ESP32-S3 the listener has a core of its own, so there Listener sits above every app task.
 */

#include <Arduino.h>

#ifdef BLINKY_AUDIO_MODE
#error "BLINKY_AUDIO_MODE is an ESP32-S3 target option: the nRF52840 has one core, audio runs inline"
#endif

namespace nrf52840 {

struct TaskHal {
    static constexpr rt::Mode kAudioMode = rt::Mode::Task;
    // The listener shares the one core with the renderer above it: its step's wall time isn't
    // its own CPU time (the load governor sheds on the backlog alone, core/audio/AudioListener).
    static constexpr bool kListenerOwnsCore = false;
    static_assert(rt::kPrioCount == 5, "map the new rt::Prio level here");
    static constexpr UBaseType_t prio(rt::Prio p) {
        return (p == rt::Prio::Background || p == rt::Prio::BelowLoop ||
                p == rt::Prio::Listener)                                 ? TASK_PRIO_LOWEST
             : p == rt::Prio::Loop                                      ? TASK_PRIO_LOW
             : /* rt::Prio::AboveLoop */                                  TASK_PRIO_NORMAL;
    }
    static constexpr BaseType_t coreFor(rt::CoreRole) { return 0; }
    static constexpr uint16_t stackBytes(rt::StackBytes s) { return s.nrf52840; }

    static bool create(const char* name, TaskFunction_t entry, uint16_t bytes, void* arg,
                       UBaseType_t prio, BaseType_t /*core*/, TaskHandle_t* out) {
        return xTaskCreate(entry, name, bytes / sizeof(StackType_t), arg, prio, out) == pdPASS;
    }

    // A short critical section (one core: taskENTER_CRITICAL masks interrupts up to the syscall
    // ceiling, so neither another task nor a FreeRTOS-aware ISR runs inside). Hold it for a few
    // loads and stores, never across a call that can block.
    class Spinlock {
    public:
        void lock() { taskENTER_CRITICAL(); }
        void unlock() { taskEXIT_CRITICAL(); }
    };
};

}  // namespace nrf52840

#endif  // BLINKY_PLATFORM_NRF52840
