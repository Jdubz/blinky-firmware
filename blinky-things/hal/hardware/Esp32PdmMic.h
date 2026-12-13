#pragma once
#include "../Platform.h"

#ifdef BLINKY_PLATFORM_ESP32S3

#include "../interfaces/IPdmMic.h"
#include <driver/i2s_common.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include "../../audio/PcmUnwrap.h"
#include "../../audio/SharedSpectralAnalysis.h"  // SpectralConstants::FFT_SIZE

/**
 * Esp32PdmMic - IPdmMic implementation for XIAO ESP32-S3 Sense
 *
 * Uses the raw ESP-IDF I2S PDM-RX driver (not the Arduino ESP_I2S wrapper).
 *
 * IMPORTANT — two ESP32-S3-specific issues handled in this driver:
 *
 *   1. JTAG pin conflict: GPIO42 (PDM CLK) = MTMS, GPIO41 (PDM DATA) = MTDI.
 *      When compiled with USBMode=hwcdc (required for serial on ESP32 core
 *      3.3.7+), the USB_SERIAL_JTAG peripheral may claim these pins at boot.
 *      begin() calls gpio_reset_pin() to release them before I2S init.
 *
 *   2. Partial DMA reads: ESP-IDF i2s_channel_read() returns ESP_ERR_TIMEOUT
 *      when the full requested size isn't read before timeout, but bytesRead
 *      can be >0 (partial DMA buffer). poll() checks only bytesRead, not err.
 *
 * Overload: the S3's PDM-to-PCM converter wraps round past full scale instead of saturating,
 * so poll() unwraps the samples first (audio/PcmUnwrap.h) and the end of the chain saturates,
 * as the nRF52840's PDM does. `mic raw` counts the excursions.
 *
 * DC: the S3's PDM-to-PCM filter has no high-pass, so poll() removes the front end's
 * DC offset (a first-order DC blocker, 20 Hz corner) before the gain (#108).
 *
 * Gain: No hardware PDM gain register on ESP32-S3. setGain() applies a software
 * linear multiplier to PCM samples in poll(). Does NOT improve SNR. The platform
 * default is unity (Platform::Microphone::DEFAULT_GAIN = 0): at unity the S3's level
 * matches the nRF52840's for the same sound (PlatformConstants.h has the measurement).
 *
 * Polling model (vs nRF52 interrupt model):
 *   poll() is called once per frame from AdaptiveMic::update(). It drains the I2S DMA
 *   ring buffer (every queued buffer, one read each) and fires the stored callback per
 *   buffer. A DMA buffer is exactly one analysis frame (DMA_FRAME_SAMPLES =
 *   SpectralConstants::FFT_SIZE), so a frame is whole the moment its buffer completes, and
 *   the buffer's interrupt (on_recv) wakes the listener task blocked in waitForData()
 *   (core/audio/AudioListener.h, as a task). With no I2S channel (the mic failed to start)
 *   waitForData() still blocks for its timeout, so the listener never spins (that would
 *   starve its core's idle task: a task watchdog reset). Frames stay aligned with DMA
 *   buffers because every read takes whole buffers (begin()'s check too); a ring overrun
 *   (counted, `audioOverruns`) is the one thing that can shift them.
 *
 * Nothing is lost silently: when the loop falls behind by more than the DMA ring
 * (6 x 256 samples, 96 ms at 16 kHz), the driver drops the oldest DMA buffer and
 * calls on_recv_q_ovf; those buffers are counted (dmaOverflows / dmaSamplesLost) and
 * json info adds them to audioOverruns / audioSamplesLost. Counting starts at the first
 * poll(): the queue that fills while setup() finishes is not a loss of the loop's.
 *
 * Raw statistics (`mic raw`): mean, RMS, min and max of the samples as read, before
 * the unwrapping, the DC blocker and the software gain, since the last call. They show the front end itself (DC offset,
 * level in silence) with no gain or analysis in the way.
 *
 * Hardware: MSM381ACT PDM mic, CLK=GPIO42, DATA=GPIO41
 */
class Esp32PdmMic : public IPdmMic {
public:
    static constexpr int PDM_CLK_PIN  = 42;
    static constexpr int PDM_DATA_PIN = 41;

    bool begin(int channels, long sampleRate) override;
    void end() override;
    void setGain(int gainDb) override;
    void onReceive(ReceiveCallback callback) override;
    int  available() override;
    int  read(int16_t* buffer, int maxBytes) override;
    void poll() override;
    bool supportsWaitForData() const override { return true; }
    bool waitForData(uint32_t timeoutMs) override;

    // Hardware capability: ESP32-S3 has no PDM gain register — software gain only.
    // All four capability queries (hasHardwareGain=false, min=0, max=80, step=1.0)
    // match the IPdmMic defaults, so no overrides are needed here.

    // I2S DMA buffers dropped since boot (the loop didn't read in time), and their samples.
    uint32_t dmaOverflows() const { return dmaOverflows_; }
    uint32_t dmaSamplesLost() const { return dmaBytesLost_ / (uint32_t)sizeof(int16_t); }

    struct RawStats {
        uint32_t samples;
        float mean;     // DC offset, in raw counts
        float rms;      // including DC
        float acRms;    // DC removed
        int16_t min;
        int16_t max;
    };
    // Statistics of the raw samples (before the DC blocker and the gain) since the
    // previous call (at most the last 10 minutes),
    // then reset. The polling task only (the audio listener: SerialConsole takes them through
    // its settings mailbox, at its frame boundary).
    RawStats takeRawStats();
    float softwareGain() const { return softwareGain_; }
    // Times the converter wrapped past full scale since boot, and those given up (PcmUnwrap).
    uint32_t wraps() const { return unwrap_.excursions(); }
    uint32_t wrapResyncs() const { return unwrap_.resyncs(); }

private:
    // One DMA buffer per analysis frame (see the class comment), six of them (96 ms).
    static constexpr uint32_t DMA_FRAME_SAMPLES = SpectralConstants::FFT_SIZE;
    static constexpr uint32_t DMA_BUFFERS = 6;
    // poll() reads one whole DMA buffer at a time (every one queued) into staging_.
    static constexpr int STAGING_SIZE = (int)DMA_FRAME_SAMPLES;
    void deliver(int samples);  // one buffer in staging_: stats, DC blocker, gain, callback
    // The task blocked in waitForData() (the listener), woken by onRecv() from the I2S ISR.
    volatile TaskHandle_t waiter_ = nullptr;
    static bool onRecv(i2s_chan_handle_t, i2s_event_data_t* event, void* ctx);
    ReceiveCallback callback_     = nullptr;
    int16_t         staging_[STAGING_SIZE];
    int             stagingCount_ = 0;
    float           softwareGain_ = 1.0f;      // linear; set by setGain()

    // Written by the I2S ISR (on_recv_q_ovf), read by the loop.
    volatile uint32_t dmaOverflows_ = 0;
    volatile uint32_t dmaBytesLost_ = 0;
    volatile bool countDrops_ = false;         // set by the first poll()
    static bool onRecvQueueOverflow(i2s_chan_handle_t, i2s_event_data_t* event, void* ctx);

    PcmUnwrap unwrap_;                         // the audio listener's, as the DC blocker
    uint32_t  unwrapOverflows_ = 0;            // dmaOverflows_ at the last buffer

    // DC blocker state (poll(), on the audio listener: the loop task, or its own task).
    static constexpr float DC_BLOCK_HZ = 20.0f;
    float dcR_ = 0.0f;
    float dcPrevIn_ = 0.0f;
    float dcPrevOut_ = 0.0f;
    bool  dcPrimed_ = false;

    // Raw statistics accumulated by poll() (the audio listener).
    static constexpr uint32_t RAW_WINDOW_MAX_SAMPLES = 16000u * 600u;
    uint32_t rawCount_ = 0;
    int64_t  rawSum_   = 0;
    uint64_t rawSumSq_ = 0;
    int16_t  rawMin_   = 32767;
    int16_t  rawMax_   = -32768;
};

#endif // BLINKY_PLATFORM_ESP32S3
