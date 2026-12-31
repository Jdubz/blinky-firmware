#include "hal/hardware/Nrf52PdmMic.h"

#ifdef BLINKY_PLATFORM_NRF52840

#include <hal/nrf_pdm.h>
#include <nrf_sdm.h>
#include <nrf_soc.h>
#include <string.h>

#include "hal/hardware/PdmBlocks.h"
#include "types/BlinkyAssert.h"

// The peripheral is driven here, not through the core's PDM library, which delivers the wrong buffer (PdmBlocks.h).
// One mode: mono, 16 kHz (PDM_CLK 1.280 MHz, ratio 80).
namespace {
constexpr int BLOCK_SAMPLES = 256;
constexpr uint8_t IRQ_PRIORITY = 7;                              // under the FreeRTOS syscall ceiling (onPdmBlock)
const nrf_pdm_freq_t CLOCK_1280K = (nrf_pdm_freq_t)0x0A000000UL;  // 32 MHz / 25

PdmBlocks<BLOCK_SAMPLES> blocks;
const int16_t* volatile block = nullptr;   // the finished block, during its interrupt's callback only
int blockRead = 0;                         // samples of it already read
void (*volatile blockCallback)() = nullptr;

void waitForHfClock() {
    uint8_t softdevice = 0;
    sd_softdevice_is_enabled(&softdevice);
    if (softdevice) {
        uint32_t running = 0;
        sd_clock_hfclk_is_running(&running);
        if (!running) sd_clock_hfclk_request();
        while (!running) {
            yield();
            sd_clock_hfclk_is_running(&running);
        }
    } else if (NRF_CLOCK->EVENTS_HFCLKSTARTED == 0) {
        NRF_CLOCK->TASKS_HFCLKSTART = 1;
        while (NRF_CLOCK->EVENTS_HFCLKSTARTED == 0) yield();
    }
}
}  // namespace

extern "C" void PDM_IRQHandler(void) {
    if (!nrf_pdm_event_check(NRF_PDM, NRF_PDM_EVENT_STARTED)) return;
    nrf_pdm_event_clear(NRF_PDM, NRF_PDM_EVENT_STARTED);
    int16_t* next = nullptr;
    const int16_t* done = blocks.started(next);
    nrf_pdm_buffer_set(NRF_PDM, reinterpret_cast<uint32_t*>(next), BLOCK_SAMPLES);
    if (!done) return;
    block = done;
    blockRead = 0;
    if (blockCallback) blockCallback();
    block = nullptr;
}

bool Nrf52PdmMic::begin(int channels, long sampleRate) {
    BLINKY_ASSERT(channels == 1 && sampleRate == 16000, "Nrf52PdmMic: only mono at 16 kHz");
    if (channels != 1 || sampleRate != 16000) return false;
    waitForHfClock();
    NRF_PDM->RATIO = (PDM_RATIO_RATIO_Ratio80 << PDM_RATIO_RATIO_Pos) & PDM_RATIO_RATIO_Msk;
    nrf_pdm_clock_set(NRF_PDM, CLOCK_1280K);
    nrf_pdm_mode_set(NRF_PDM, NRF_PDM_MODE_MONO, NRF_PDM_EDGE_LEFTFALLING);

    pinMode(PIN_PDM_CLK, OUTPUT);
    digitalWrite(PIN_PDM_CLK, LOW);
    pinMode(PIN_PDM_DIN, INPUT);
    nrf_pdm_psel_connect(NRF_PDM, digitalPinToPinName(PIN_PDM_CLK), digitalPinToPinName(PIN_PDM_DIN));
    pinMode(PIN_PDM_PWR, OUTPUT);
    digitalWrite(PIN_PDM_PWR, HIGH);

    nrf_pdm_event_clear(NRF_PDM, NRF_PDM_EVENT_STARTED);
    nrf_pdm_event_clear(NRF_PDM, NRF_PDM_EVENT_END);
    nrf_pdm_event_clear(NRF_PDM, NRF_PDM_EVENT_STOPPED);
    nrf_pdm_int_enable(NRF_PDM, NRF_PDM_INT_STARTED);
    NVIC_SetPriority(PDM_IRQn, IRQ_PRIORITY);
    NVIC_ClearPendingIRQ(PDM_IRQn);
    NVIC_EnableIRQ(PDM_IRQn);

    nrf_pdm_buffer_set(NRF_PDM, reinterpret_cast<uint32_t*>(blocks.first()), BLOCK_SAMPLES);
    nrf_pdm_enable(NRF_PDM);
    nrf_pdm_task_trigger(NRF_PDM, NRF_PDM_TASK_START);
    return true;
}

void Nrf52PdmMic::end() {
    NVIC_DisableIRQ(PDM_IRQn);
    nrf_pdm_disable(NRF_PDM);
    digitalWrite(PIN_PDM_PWR, LOW);
    pinMode(PIN_PDM_PWR, INPUT);
    nrf_pdm_psel_disconnect(NRF_PDM);
    pinMode(PIN_PDM_CLK, INPUT);
}

void Nrf52PdmMic::setGain(int gain) {
    nrf_pdm_gain_set(NRF_PDM, gain, gain);
}

Nrf52PdmMic::ReceiveCallback Nrf52PdmMic::userCallback_ = nullptr;
volatile TaskHandle_t Nrf52PdmMic::waiter_ = nullptr;

void Nrf52PdmMic::onReceive(ReceiveCallback callback) {
    userCallback_ = callback;
    blockCallback = &Nrf52PdmMic::onPdmBlock;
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
    return block ? (BLOCK_SAMPLES - blockRead) * (int)sizeof(int16_t) : 0;
}

int Nrf52PdmMic::read(int16_t* buffer, int maxBytes) {
    int n = maxBytes / (int)sizeof(int16_t);
    const int left = available() / (int)sizeof(int16_t);
    if (n > left) n = left;
    if (n <= 0) return 0;
    memcpy(buffer, block + blockRead, n * sizeof(int16_t));
    blockRead += n;
    return n * (int)sizeof(int16_t);
}

#endif // BLINKY_PLATFORM_NRF52840
