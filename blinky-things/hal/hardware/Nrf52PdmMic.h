#pragma once
#include "../Platform.h"

#ifdef BLINKY_PLATFORM_NRF52840

#include "../interfaces/IPdmMic.h"
#include <Arduino.h>  // FreeRTOS (TaskHandle_t): the listener task's wait

/**
 * Nrf52PdmMic - IPdmMic implementation for the nRF52840's PDM peripheral (Nrf52PdmMic.cpp, PdmBlocks.h)
 *
 * nRF52840 PDM hardware provides true pre-decimation gain via GAINL/GAINR
 * registers (range 0–80 in 0.5 dB steps), which improves SNR.
 */
class Nrf52PdmMic : public IPdmMic {
public:
    // available() and read() serve the block of the interrupt whose callback is running, and nothing outside it.
    bool begin(int channels, long sampleRate) override;
    void end() override;
    void setGain(int gain) override;
    void onReceive(ReceiveCallback callback) override;
    int available() override;
    int read(int16_t* buffer, int maxBytes) override;

    // Hardware capability: nRF52840 has real PDM gain registers (GAINL/GAINR),
    // 0–80 dB range at 0.5 dB steps. Min/max match IPdmMic defaults so only the
    // differentiating properties are overridden here.
    bool  hasHardwareGain() const override { return true; }
    float getGainStepDb()   const override { return 0.5f; }

    // The listener task's wait (core/audio/AudioListener, a task below the loop on this chip):
    // 256-sample blocks (16 ms at 16 kHz), one analysis frame, are delivered from the PDM
    // interrupt; the callback onReceive() was given runs first, then the waiting task is woken.
    bool supportsWaitForData() const override { return true; }
    bool waitForData(uint32_t timeoutMs) override;

private:
    static void onPdmBlock();              // called in the PDM interrupt, once a block
    static ReceiveCallback userCallback_;  // the one onReceive() was given (AdaptiveMic's)
    static volatile TaskHandle_t waiter_;  // the task blocked in waitForData() (the listener)
};

#endif // BLINKY_PLATFORM_NRF52840
