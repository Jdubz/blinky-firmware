#pragma once
#include "../Platform.h"

#ifdef BLINKY_PLATFORM_NRF52840

#ifndef BLINKY_RT_TASKS_TYPES
#error "include core/rt/Tasks.h, not TaskHal.h"
#endif

/**
 * The nRF52840's task mapping for core/rt/Tasks.h (the Adafruit core's FreeRTOS, one core):
 *   prio(level)        TASK_PRIO_LOWEST for Background and BelowLoop, TASK_PRIO_LOW (the
 *                      loop task) for Loop, TASK_PRIO_NORMAL (the core's callback task; below
 *                      Bluefruit's) for AboveLoop and Listener. Time slicing is off, so tasks
 *                      at the idle level share it by blocking.
 *   coreFor(role)      one core: the role is ignored
 *   stackBytes(s)      the nRF52840 column; create() hands FreeRTOS words (StackType_t)
 * The audio listener runs inline in loop() here (kAudioMode), so no Listener task exists.
 */

#include <Arduino.h>

#ifdef BLINKY_AUDIO_MODE
#error "BLINKY_AUDIO_MODE is an ESP32-S3 target option: the nRF52840 has one core, audio runs inline"
#endif

namespace nrf52840 {

struct TaskHal {
    static constexpr rt::Mode kAudioMode = rt::Mode::InlineInLoop;
    static_assert(rt::kPrioCount == 5, "map the new rt::Prio level here");
    static constexpr UBaseType_t prio(rt::Prio p) {
        return (p == rt::Prio::Background || p == rt::Prio::BelowLoop) ? TASK_PRIO_LOWEST
             : p == rt::Prio::Loop                                      ? TASK_PRIO_LOW
             : /* rt::Prio::AboveLoop, rt::Prio::Listener */              TASK_PRIO_NORMAL;
    }
    static constexpr BaseType_t coreFor(rt::CoreRole) { return 0; }
    static constexpr uint16_t stackBytes(rt::StackBytes s) { return s.nrf52840; }

    static bool create(const char* name, TaskFunction_t entry, uint16_t bytes, void* arg,
                       UBaseType_t prio, BaseType_t /*core*/, TaskHandle_t* out) {
        return xTaskCreate(entry, name, bytes / sizeof(StackType_t), arg, prio, out) == pdPASS;
    }
};

}  // namespace nrf52840

#endif  // BLINKY_PLATFORM_NRF52840
