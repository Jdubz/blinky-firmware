#include "hal/hardware/Nrf52PdmMic.h"

#ifdef BLINKY_PLATFORM_NRF52840

#include <PDM.h>

bool Nrf52PdmMic::begin(int channels, long sampleRate) {
    return PDM.begin(channels, sampleRate);
}

void Nrf52PdmMic::end() {
    PDM.end();
}

void Nrf52PdmMic::setGain(int gain) {
    PDM.setGain(gain);
}

Nrf52PdmMic::ReceiveCallback Nrf52PdmMic::userCallback_ = nullptr;
volatile TaskHandle_t Nrf52PdmMic::waiter_ = nullptr;

void Nrf52PdmMic::onReceive(ReceiveCallback callback) {
    userCallback_ = callback;
    PDM.onReceive(&Nrf52PdmMic::onPdmBlock);
}

// In the PDM interrupt (priority 7, under the FreeRTOS syscall ceiling): the mic's own callback
// takes the block first, then the listener is woken to step on it.
void Nrf52PdmMic::onPdmBlock() {
    if (userCallback_) userCallback_();
    TaskHandle_t t = waiter_;
    if (!t) return;
    BaseType_t woken = pdFALSE;
    vTaskNotifyGiveFromISR(t, &woken);
    portYIELD_FROM_ISR(woken);
}

bool Nrf52PdmMic::waitForData(uint32_t timeoutMs) {
    if (!waiter_) waiter_ = xTaskGetCurrentTaskHandle();  // one reader: the listener task
    return ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(timeoutMs)) > 0;
}

int Nrf52PdmMic::available() {
    return PDM.available();
}

int Nrf52PdmMic::read(int16_t* buffer, int maxBytes) {
    return PDM.read(buffer, maxBytes);
}

#endif // BLINKY_PLATFORM_NRF52840
