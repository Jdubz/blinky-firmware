#pragma once

#ifndef BLINKY_RT_TASKS_TYPES
#error "include core/rt/Tasks.h, not TaskTable.h"
#endif

/**
 * TaskTable — every task the firmware starts, in one place (docs/ESP32_REFACTOR_PLAN.md).
 * Rows are in TaskId order (checked below). What each column means: core/rt/Tasks.h.
 *
 * The priorities are today's, level for level: on the nRF52840 Background and BelowLoop are
 * TASK_PRIO_LOWEST (0), Loop TASK_PRIO_LOW (1), AboveLoop TASK_PRIO_NORMAL (2); on the
 * ESP32-S3 0, 1 (the loop task's) and 2. The ESP32-S3 pins the LED transmit task and SerialOut's
 * drain to the loop's core (Render); the rest run on either core (Any), as before the table.
 *
 *   ledtx  the LED transmit task (core/led/StagedFrameStrip): starts a staged frame the
 *          moment the wire frees, so above the loop. nRF52840 ~0.5 ms a frame at 1024 LEDs.
 *   sout   SerialOut's drain task (inputs/SerialOut): moves the output ring into the USB FIFO
 *          while the loop waits (#23). On the loop's core: the HWCDC ISR runs there (the loop's
 *          Serial.begin() allocates it), and the drain's WR_DONE writes (HWCDC::isConnected()
 *          with the latch down) are safe only from that core (inputs/UsbLinkGate.h). The loop's
 *          core is the S3's lightly loaded one (5-12 %, the listener has core 0), and the drain
 *          runs below the loop, only while it waits, so it never delays a frame.
 *   cfgw   the config writer (core/storage/ConfigStore): flash writes off the loop (#191).
 *          The stack covers LittleFS + the SoftDevice flash path (nRF52840) or NVS (S3).
 *   rfcc   the crash counter's one-shot clear (core/boot/CrashLoopDetector), as cfgw.
 *   rec    phone record mode's BLE sender (comms/RecordStream; nRF52840 only), at the loop's
 *          level: it spends its life blocked on a notification or the HVN semaphore.
 *   audio  the audio listener (core/audio/AudioListener). Its mode is the platform's
 *          kAudioMode: a task on the nRF52840, below the loop (the renderer, on the 60 fps frame
 *          clock, preempts it: hal/nrf52840/TaskHal.h), and the target's BLINKY_AUDIO_MODE on the
 *          ESP32-S3. The S3's 8 KB is its loop task's stack (CONFIG_ARDUINO_LOOP_STACK_SIZE),
 *          where the tracker ran. The nRF52840's 4 KB: the listener used 2.9 KB of a first 5 KB on the
 *          box (json listener stackFree 2180, 2026-12-01), and every KB of heap is ~14 LEDs of
 *          the LED budget (~71 B/LED); `json listener` reports the high-water mark. CI checks the
 *          listener's deepest path against this row (tools/check_stack_depth.py on the ELF): it read
 *          stackFree 0 when that path reached 5.2 KB (2026-12, #375's HardFaults).
 */

namespace rt {

enum class TaskId : uint8_t { LedTx, SerialOut, ConfigWriter, CrashClear, Record, Audio };

constexpr TaskSpec kTasks[] = {
    // id                  name     stack {nRF, S3}  prio              core              mode
    {TaskId::LedTx,        "ledtx", {1024, 3072},    Prio::AboveLoop,  CoreRole::Render, Mode::Task},
    {TaskId::SerialOut,    "sout",  {1536, 3072},    Prio::BelowLoop,  CoreRole::Render, Mode::Task},
    {TaskId::ConfigWriter, "cfgw",  {4096, 4096},    Prio::Background, CoreRole::Any,    Mode::Task},
    {TaskId::CrashClear,   "rfcc",  {4096, 4096},    Prio::Background, CoreRole::Any,    Mode::Task},
    {TaskId::Record,       "rec",   {3072, 0},       Prio::Loop,       CoreRole::Any,    Mode::Task},
    {TaskId::Audio,        "audio", {4096, 8192},    Prio::Listener,   CoreRole::Audio,  platform::TaskHal::kAudioMode},
};

constexpr size_t kTaskCount = sizeof(kTasks) / sizeof(kTasks[0]);
static_assert(kTaskCount == static_cast<size_t>(TaskId::Audio) + 1,
              "a TaskId without a row in kTasks, or a row without a TaskId");

// C++11 constexpr (the nRF52840 core builds with -std=gnu++11): one return statement.
constexpr bool tableInOrder(size_t i) {
    return i == kTaskCount ? true
                           : (kTasks[i].id == static_cast<TaskId>(i) && tableInOrder(i + 1));
}
static_assert(tableInOrder(0), "kTasks rows must be in TaskId order");

// The audio listener runs as a task (core/audio/AudioListener: AudioBus<true>) or inline in
// loop() (AudioBus<false>, a direct reference).
constexpr bool kAudioTask = kTasks[static_cast<size_t>(TaskId::Audio)].mode == Mode::Task;

}  // namespace rt
