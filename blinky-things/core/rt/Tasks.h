#pragma once

#include <Arduino.h>
#include <stddef.h>
#include <stdint.h>

/**
 * Tasks — the one way firmware starts a FreeRTOS task (docs/ESP32_REFACTOR_PLAN.md, "Task
 * table"). Every task the firmware creates is a row of rt::kTasks (core/rt/TaskTable.h):
 * its name, stack, priority, logical core and mode. The platform maps those
 * (hal/<platform>/TaskHal.h): the priority level onto its numbers, the logical core onto a
 * core (the target defines BLINKY_CORE_RENDER / BLINKY_CORE_AUDIO on the ESP32-S3; the
 * nRF52840 has one core), the stack onto its unit.
 *
 *   rt::start<rt::TaskId::LedTx>(txTaskMain, nullptr, &txTask_);
 *
 * The entry function and its argument come from the module that owns the task (several are
 * template members, and each module starts its task when it needs it), so they are not in
 * the table. start() logs nothing: each caller already logs a failure with what it costs.
 */

namespace rt {

// Logical priority levels, mapped per platform (hal/<platform>/TaskHal.h).
//   Background  below the loop, at idle level: runs only while the loop is blocked
//   BelowLoop   below the loop (today the same number as Background on both platforms)
//   Loop        the loop task's own level
//   AboveLoop   above the loop: preempts it the moment it wakes (the LED transmit task)
//   Listener    the audio listener, when it runs as a task (refactor PR 13)
enum class Prio : uint8_t { Background, BelowLoop, Loop, AboveLoop, Listener };
constexpr int kPrioCount = 5;  // every TaskHal maps each level; a new one fails their static_asserts

// Logical cores. Render is the core loop() runs on; Audio is the listener's. Any: not
// pinned (the scheduler picks). The nRF52840 ignores all three.
enum class CoreRole : uint8_t { Render, Audio, Any };

// Task: a FreeRTOS task. InlineInLoop: the work is a step() that loop() calls; no task.
enum class Mode : uint8_t { Task, InlineInLoop };

// Stack sizes in bytes, per platform: their stacks differ (ESP-IDF's libc and NVS paths need
// more), so each platform has its own column. 0: the task doesn't exist on that platform,
// and start() refuses to compile it there.
struct StackBytes {
    uint16_t nrf52840;
    uint16_t esp32s3;
};

enum class TaskId : uint8_t;  // core/rt/TaskTable.h

struct TaskSpec {
    TaskId id;          // the row's own id: the table is checked to be in TaskId order
    const char* name;   // the FreeRTOS task name (`json info` and crash dumps show it)
    StackBytes stack;
    Prio prio;
    CoreRole core;
    Mode mode;
};

}  // namespace rt

#define BLINKY_RT_TASKS_TYPES 1
#include "../../hal/TaskHal.h"  // first: the table reads platform::TaskHal::kAudioMode
#include "TaskTable.h"

namespace rt {

// Start the task in row Id with this entry and argument; *out (when not null) gets its
// handle. False when FreeRTOS refused it (out of heap); the caller logs what that costs.
template <TaskId Id>
inline bool start(TaskFunction_t entry, void* arg, TaskHandle_t* out) {
    static_assert(static_cast<size_t>(Id) < kTaskCount, "no such task");
    static_assert(kTasks[static_cast<size_t>(Id)].mode == Mode::Task,
                  "an InlineInLoop row has no task: loop() calls its step()");
    static_assert(platform::TaskHal::stackBytes(kTasks[static_cast<size_t>(Id)].stack) > 0,
                  "this task has no stack size for this platform (0 in its row: it doesn't exist here)");
    return platform::TaskHal::create(kTasks[static_cast<size_t>(Id)].name, entry,
                                     platform::TaskHal::stackBytes(kTasks[static_cast<size_t>(Id)].stack),
                                     arg, platform::TaskHal::prio(kTasks[static_cast<size_t>(Id)].prio),
                                     platform::TaskHal::coreFor(kTasks[static_cast<size_t>(Id)].core), out);
}

}  // namespace rt
