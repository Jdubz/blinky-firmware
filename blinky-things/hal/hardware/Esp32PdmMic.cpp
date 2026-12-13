#include "Esp32PdmMic.h"

#ifdef BLINKY_PLATFORM_ESP32S3

#include <driver/i2s_pdm.h>
#include <driver/gpio.h>
#include <math.h>
#include <string.h>

static i2s_chan_handle_t rx_handle = nullptr;

bool Esp32PdmMic::begin(int channels, long sampleRate) {
    (void)channels;  // always mono

    // CRITICAL: Release PDM pins from JTAG before I2S init.
    //
    // On XIAO ESP32-S3 Sense, the PDM microphone is wired to GPIO42 (CLK) and
    // GPIO41 (DATA). These are also the JTAG strap pins (MTMS and MTDI).
    // When compiled with USBMode=hwcdc (usb_mode=1, required for serial on this
    // board with ESP32 core 3.3.7+), the USB_SERIAL_JTAG peripheral may claim
    // these pins via IO_MUX during boot. The I2S driver's gpio_set_direction()
    // silently fails to override the JTAG mux, so i2s_channel_read() returns
    // zero bytes forever — the mic appears dead while begin() returns true.
    //
    // gpio_reset_pin() disconnects the pin from any peripheral (including JTAG),
    // resets it to GPIO function, and sets it as input. The I2S PDM init that
    // follows will then successfully claim the pins for PDM CLK/DATA.
    gpio_reset_pin((gpio_num_t)PDM_CLK_PIN);
    gpio_reset_pin((gpio_num_t)PDM_DATA_PIN);
    // gpio_reset_pin() also enables the pin's internal pull-up ("for powersave reasons",
    // gpio.c), and the I2S setup never turns it off. DATA is driven by the mic for only
    // half of each clock period and is high-impedance for the other half, so a pull-up
    // there can bias the bit stream toward 1. Seeed's XIAO ESP32S3 Sense example
    // (ESP_I2S) and espp's xiao-esp32s3-sense board support leave DATA without a pull.
    gpio_pullup_dis((gpio_num_t)PDM_DATA_PIN);

    i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_AUTO, I2S_ROLE_MASTER);
    // One DMA buffer = one analysis frame (DMA_FRAME_SAMPLES, the spectral FFT size): the
    // default 240 left a frame's last sample waiting in an unfinished buffer for 0-14 ms
    // (gcd(256, 240) = 16 samples), ~7 ms on average (the onset latency budget, `json
    // listener`). The nRF52840's PDM library hands over 256-sample buffers the same way.
    chan_cfg.dma_frame_num = DMA_FRAME_SAMPLES;
    chan_cfg.dma_desc_num = DMA_BUFFERS;
    if (i2s_new_channel(&chan_cfg, NULL, &rx_handle) != ESP_OK) return false;

    i2s_pdm_rx_config_t pdm_cfg = {
        .clk_cfg  = I2S_PDM_RX_CLK_DEFAULT_CONFIG((uint32_t)sampleRate),
        .slot_cfg = I2S_PDM_RX_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_16BIT,
                                                    I2S_SLOT_MODE_MONO),
        .gpio_cfg = {
            .clk          = (gpio_num_t)PDM_CLK_PIN,
            .din          = (gpio_num_t)PDM_DATA_PIN,
            .invert_flags = { .clk_inv = false },
        },
    };

    if (i2s_channel_init_pdm_rx_mode(rx_handle, &pdm_cfg) != ESP_OK) {
        i2s_del_channel(rx_handle);
        rx_handle = nullptr;
        return false;
    }
    // Count DMA buffers the driver drops when poll() falls behind (registered before
    // enable, as the driver requires).
    i2s_event_callbacks_t cbs = {};
    cbs.on_recv_q_ovf = &Esp32PdmMic::onRecvQueueOverflow;
    cbs.on_recv = &Esp32PdmMic::onRecv;  // wakes the reader waiting in waitForData()
    if (i2s_channel_register_event_callback(rx_handle, &cbs, this) != ESP_OK) {
        i2s_del_channel(rx_handle);
        rx_handle = nullptr;
        return false;
    }
    // DC blocker coefficient for this sample rate (see poll()).
    dcR_ = 1.0f - 2.0f * (float)M_PI * DC_BLOCK_HZ / (float)sampleRate;
    dcPrimed_ = false;
    countDrops_ = false;  // armed by the first poll() (see onRecvQueueOverflow)

    if (i2s_channel_enable(rx_handle) != ESP_OK) {
        i2s_del_channel(rx_handle);
        rx_handle = nullptr;
        return false;
    }

    // Verify data is actually flowing. The DMA fills one buffer every 16 ms
    // (DMA_FRAME_SAMPLES at 16 kHz). If no data arrives within 500ms, the pin
    // release above didn't work or the mic hardware is absent. It reads one whole DMA
    // buffer: a partial read would leave every later analysis frame straddling two DMA
    // buffers, so each frame's end would wait for the next buffer (up to 16 ms).
    static int16_t verifyBuf[DMA_FRAME_SAMPLES];  // static: 512 B off the setup stack
    size_t bytesRead = 0;
    // Return value intentionally ignored — ESP-IDF returns ESP_ERR_TIMEOUT
    // for partial reads even when bytesRead > 0. Only bytesRead matters.
    (void)i2s_channel_read(rx_handle, verifyBuf, sizeof(verifyBuf),
                           &bytesRead, 500);
    if (bytesRead == 0) {
        i2s_channel_disable(rx_handle);
        i2s_del_channel(rx_handle);
        rx_handle = nullptr;
        return false;
    }

    return true;
}

// i2s_isr_callback_t fixes the signature (non-const event).
// cppcheck-suppress constParameterCallback
bool IRAM_ATTR Esp32PdmMic::onRecvQueueOverflow(i2s_chan_handle_t, i2s_event_data_t* event, void* ctx) {
    // I2S ISR: the receive queue was full, so the driver dropped its oldest DMA buffer
    // ("the buffer size that dropped when queue overflow", i2s_types.h).
    auto* self = static_cast<Esp32PdmMic*>(ctx);
    // Before the first poll() the loop isn't reading yet: the DMA queue fills while setup()
    // finishes (~3 s, 197 buffers on the box's chip). That is the pre-start backlog, not
    // the loop falling behind, so it isn't counted (as AdaptiveMic::discardBacklog, #275).
    if (!self->countDrops_) return false;
    self->dmaOverflows_ = self->dmaOverflows_ + 1;
    self->dmaBytesLost_ = self->dmaBytesLost_ + (uint32_t)event->size;
    return false;  // no task woken
}

Esp32PdmMic::RawStats Esp32PdmMic::takeRawStats() {
    RawStats s = {};
    s.samples = rawCount_;
    if (rawCount_ > 0) {
        const double n = (double)rawCount_;
        const double mean = (double)rawSum_ / n;
        const double meanSq = (double)rawSumSq_ / n;
        const double var = meanSq - mean * mean;
        s.mean = (float)mean;
        s.rms = (float)sqrt(meanSq);
        s.acRms = (float)sqrt(var > 0.0 ? var : 0.0);  // rounding can make var -0
        s.min = rawMin_;
        s.max = rawMax_;
    }
    rawCount_ = 0;
    rawSum_ = 0;
    rawSumSq_ = 0;
    rawMin_ = 32767;
    rawMax_ = -32768;
    return s;
}

void Esp32PdmMic::end() {
    if (rx_handle) {
        i2s_channel_disable(rx_handle);
        i2s_del_channel(rx_handle);
        rx_handle = nullptr;
    }
}

void Esp32PdmMic::setGain(int gainDb) {
    // ESP32-S3 has no hardware PDM gain register — full range is software only.
    // gainDb == 0  →  1.0x linear (no scaling needed, poll() skips the multiply).
    // gainDb > 0   →  amplify post-decimation (does not improve SNR).
    // Negative dB would attenuate; AGC never goes below getGainMinDb()=0 so
    // this branch is unreachable in normal use.
    softwareGain_ = (gainDb > 0) ? powf(10.0f, gainDb / 20.0f) : 1.0f;
}

void Esp32PdmMic::onReceive(ReceiveCallback callback) {
    callback_ = callback;
}

int Esp32PdmMic::available() {
    // Return bytes (not samples) to match the IPdmMic contract used by onPDMdata()
    return stagingCount_ * (int)sizeof(int16_t);
}

int Esp32PdmMic::read(int16_t* buffer, int maxBytes) {
    int availableBytes = stagingCount_ * (int)sizeof(int16_t);
    int toCopy = (maxBytes < availableBytes) ? maxBytes : availableBytes;
    memcpy(buffer, staging_, toCopy);

    // Only consume the samples that were actually copied.
    // If maxBytes was smaller than available, shift the remainder.
    int samplesCopied = toCopy / (int)sizeof(int16_t);
    int remaining = stagingCount_ - samplesCopied;
    if (remaining > 0) {
        memmove(staging_, staging_ + samplesCopied, remaining * sizeof(int16_t));
    }
    stagingCount_ = remaining;
    return toCopy;
}

// I2S ISR: a DMA buffer is complete (one analysis frame of samples). Wakes the task
// waiting in waitForData(), so the listener steps the moment a frame is whole.
// cppcheck-suppress constParameterCallback
bool IRAM_ATTR Esp32PdmMic::onRecv(i2s_chan_handle_t, i2s_event_data_t*, void* ctx) {
    auto* self = static_cast<Esp32PdmMic*>(ctx);
    TaskHandle_t t = self->waiter_;
    if (!t) return false;
    BaseType_t woken = pdFALSE;
    vTaskNotifyGiveFromISR(t, &woken);
    return woken == pdTRUE;  // the driver yields to the woken task on return
}

bool Esp32PdmMic::waitForData(uint32_t timeoutMs) {
    if (!rx_handle) {
        // No channel: begin() failed (no data from the mic) or end() ran, so no buffer will
        // ever wake the reader. Block for the whole timeout anyway: returning at once would
        // make the listener (pinned above every application task) spin, starve its core's
        // idle task and trip the task watchdog, a reboot every boot. The listener counts the
        // timeout and steps on silence, as it did inline before it became a task.
        const TickType_t t = pdMS_TO_TICKS(timeoutMs);
        vTaskDelay(t ? t : 1);
        return false;
    }
    if (!waiter_) waiter_ = xTaskGetCurrentTaskHandle();  // one reader: the listener task
    // Data already queued (the reader was busy when the buffer completed) is a pending
    // notification, so this returns at once.
    return ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(timeoutMs)) > 0;
}

void Esp32PdmMic::poll() {
    if (!rx_handle) return;
    countDrops_ = true;  // the loop reads from here on: a dropped DMA buffer is a loss

    // One DMA buffer per read, and every buffer the driver has queued, oldest first, so a
    // frame never waits behind another and a backlog (after a stall) drains in one poll.
    // The first read may wait one tick (pdMS_TO_TICKS(1)): the driver calls on_recv, which
    // wakes the listener, before it queues the buffer (ESP-IDF v5.5 i2s_dma_rx_callback),
    // and the I2S interrupt runs on the other core, so the listener can get here first. The
    // others take only what is already queued (timeout 0): a buffer still filling is the
    // next wake's. At most DMA_BUFFERS reads: the driver's queue holds DMA_BUFFERS - 1.
    // Return value intentionally ignored: ESP-IDF returns ESP_ERR_TIMEOUT when it read less
    // than asked; bytesRead says what arrived.
    for (uint32_t i = 0; i < DMA_BUFFERS; i++) {
        size_t bytesRead = 0;
        (void)i2s_channel_read(rx_handle, staging_, sizeof(staging_), &bytesRead, i == 0 ? 1 : 0);
        if (bytesRead == 0) return;
        deliver((int)bytesRead / (int)sizeof(int16_t));
    }
}

// One DMA buffer, read into staging_: statistics, overload repair, DC blocker, gain, then the callback.
void Esp32PdmMic::deliver(int samples) {
    stagingCount_ = samples;

    // Raw statistics, before the gain (`mic raw`). A window nobody reads restarts
    // after 10 minutes, well before the sums or the count could overflow.
    if (rawCount_ >= RAW_WINDOW_MAX_SAMPLES) takeRawStats();
    for (int i = 0; i < stagingCount_; i++) {
        const int32_t v = staging_[i];
        rawSum_ += v;
        rawSumSq_ += (uint64_t)(v * v);
        if (v < rawMin_) rawMin_ = (int16_t)v;
        if (v > rawMax_) rawMax_ = (int16_t)v;
    }
    rawCount_ += (uint32_t)stagingCount_;

    // DC blocker, then the software gain (#108). The S3's PDM-to-PCM filter has no
    // high-pass (SOC_I2S_SUPPORTS_PDM_RX_HP_FILTER is unset for the ESP32-S3; the chips
    // that have one enable it by default, hp_en = true at 35.5 Hz), so the PCM carries
    // the front end's DC offset: +1260 counts on the box's XIAO ESP32-S3 Sense against
    // ~40 counts RMS of room noise (`mic raw`). The then 30 dB software gain made that DC
    // ~39,800, past full scale, so 99.96% of samples clipped in silence and the level
    // read 1.0. The blocker is the standard first-order one, y[n] = x[n] - x[n-1] +
    // R*y[n-1] (J. O. Smith, "Introduction to Digital Filters", DC blocker), with
    // R = 1 - 2*pi*fc/fs. Its corner is 20 Hz rather than Espressif's 35.5 Hz default:
    // only DC has to go, kick fundamentals start around 40-50 Hz, and the nRF52840
    // chain has no high-pass at all (at 50 Hz this one costs 0.6 dB, 35.5 Hz would 1.8).
    const float gain = (softwareGain_ > 1.01f) ? softwareGain_ : 1.0f;
    // A dropped DMA buffer is a splice: the samples either side of it aren't neighbours.
    const uint32_t overflows = dmaOverflows_;
    if (overflows != overloadOverflows_) {
        overloadOverflows_ = overflows;
        overload_.reset();
    }
    if (!dcPrimed_) {
        dcPrevIn_ = staging_[0];  // start settled: no step from 0 to the offset
        dcPrevOut_ = 0.0f;
        dcPrimed_ = true;
    }
    for (int i = 0; i < stagingCount_; i++) {
        const float x = overload_.next(staging_[i]);
        const float y = x - dcPrevIn_ + dcR_ * dcPrevOut_;
        dcPrevIn_ = x;
        dcPrevOut_ = y;
        const float s = y * gain;
        if      (s >  32767.0f) staging_[i] =  32767;
        else if (s < -32768.0f) staging_[i] = -32768;
        else                    staging_[i]  = (int16_t)s;
    }

    if (callback_) callback_();
}

#endif // BLINKY_PLATFORM_ESP32S3
