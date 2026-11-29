#pragma once
#include "../Platform.h"

#ifdef BLINKY_PLATFORM_ESP32S3

#include <Arduino.h>

/**
 * LoopTick — the render loop's sleep between frames on the ESP32-S3: until the next tick of
 * the loop's own core. The nRF52840 sleeps with vTaskDelay(1), as the S3 did before.
 *
 * Why not vTaskDelay(1) here. In ESP-IDF's FreeRTOS only core 0's tick interrupt advances
 * the tick count and wakes delayed tasks. When the task it wakes is pinned to core 1, it
 * doesn't interrupt core 1: it only sets a pending yield (xYieldPending[1] in
 * xTaskIncrementTick, tasks.c), which core 1 acts on at its own tick. ESP-IDF starts core 1's
 * tick half a period after core 0's (port_systick.c). So a loop on core 1 that sleeps with
 * vTaskDelay(1) wakes half a tick after core 0's tick, and has only half a tick (0.5 ms at
 * 1 kHz) of work before core 0's next tick. A frame with more work than that sleeps until the
 * tick after, so it takes 2 ms instead of 1 ms. Rendering audio-reactive visuals costs a
 * little more than organic mode, so with the listener running about half the frames took
 * 2 ms. That cut render fps by a third and doubled the jitter: the cost that looked like
 * core 0 slowing core 1 (docs/ESP32_REFACTOR_PLAN.md, "Dual-core split: render isolation").
 *
 * Here a tick hook on the loop's core notifies the loop task, from that core's own tick
 * interrupt. wait() first clears the notifications that ticks left while the frame worked,
 * then waits for the next one. Like vTaskDelay(1), it blocks every frame for at most one tick,
 * so the core's idle task still runs, as the task watchdog requires. Unlike vTaskDelay(1), a
 * frame now gets the whole tick for its work.
 *
 *   setup():  LoopTick::begin()   (on the loop task; false: no hook slot, logged by the caller)
 *   loop():   LoopTick::wait()
 *
 * Compiled through BlinkyImplementations.h (LoopTick.cpp).
 */
namespace esp32s3 {

class LoopTick {
public:
    // Once, from the loop task (setup() runs there). False if ESP-IDF had no free tick-hook
    // slot on this core. wait() then sleeps with vTaskDelay(1), as before.
    static bool begin();

    // Until this core's next tick: at most one tick (near zero if a tick lands just before
    // the wait, as with vTaskDelay(1) called just before a tick).
    static void wait();

private:
    // The loop core's tick interrupt. Runs while the flash cache is off, so it lives in IRAM
    // (defined out of line in LoopTick.cpp: an inline IRAM_ATTR function breaks the link).
    static void onTick();

    static TaskHandle_t volatile task_;
};

}  // namespace esp32s3

#endif  // BLINKY_PLATFORM_ESP32S3
