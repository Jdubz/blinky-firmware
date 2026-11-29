#include "LoopTick.h"

#ifdef BLINKY_PLATFORM_ESP32S3

#include <esp_attr.h>
#include <esp_freertos_hooks.h>

namespace esp32s3 {

TaskHandle_t volatile LoopTick::task_ = nullptr;

bool LoopTick::begin() {
    task_ = xTaskGetCurrentTaskHandle();
    if (esp_register_freertos_tick_hook_for_cpu(&LoopTick::onTick, xPortGetCoreID()) != ESP_OK) {
        task_ = nullptr;
        return false;
    }
    return true;
}

void LoopTick::wait() {
    if (task_ == nullptr) {
        vTaskDelay(1);
        return;
    }
    ulTaskNotifyValueClear(nullptr, 0xFFFFFFFFu);  // ticks during this frame's work
    // The hook gives one notification per tick. The 2-tick timeout only bounds the wait if no
    // tick arrived; the hook doesn't stop once registered.
    ulTaskNotifyTake(pdTRUE, 2);
}

void IRAM_ATTR LoopTick::onTick() {
    TaskHandle_t t = task_;
    if (t == nullptr) return;
    BaseType_t woken = pdFALSE;
    vTaskNotifyGiveFromISR(t, &woken);
    if (woken == pdTRUE) portYIELD_FROM_ISR();
}

}  // namespace esp32s3

#endif  // BLINKY_PLATFORM_ESP32S3
