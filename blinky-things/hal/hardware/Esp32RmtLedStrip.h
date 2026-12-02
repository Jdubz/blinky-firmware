#pragma once
#include "../Platform.h"

#ifdef BLINKY_PLATFORM_ESP32S3

#include "../../core/led/StagedFrameStrip.h"
#include <Arduino.h>
#include <driver/rmt_tx.h>
#include <esp_heap_caps.h>
#include <string.h>

/**
 * Esp32RmtLedStrip — the ESP32-S3's wire back end for StagedFrameStrip (core/led/): WS2812B on
 * the RMT peripheral. show() never waits on the wire; the frames, latest-wins, the transmit
 * task and the counters are StagedFrameStrip's, as on the nRF52840 (#14).
 *
 * The wire time is the same 30 us per LED (1.25 us per bit). The RMT encodes the frame from
 * a byte buffer in hardware time; a bytes encoder turns each bit into a high/low symbol pair
 * and a copy encoder appends the 300 us latch, so the transaction-done interrupt marks a
 * latched frame (as SEQEND does on the nRF52840).
 *
 * Buffers (3 B/LED each, internal RAM, allocated once):
 *   pixels_, staged_  StagedFrameStrip's
 *   wire_             the frame the RMT is reading (a transaction reads its buffer until done)
 *
 * Locks: one spinlock per strip guards the frame state against the transmit task (above the
 * loop, on the loop's core) and the done interrupt. With the DMA back end (one RMT TX channel
 * on the S3 has it) the encoder refills the RMT memory in larger blocks, so a late interrupt
 * is less likely to stretch a bit; the second strand of a two-strand config runs without DMA.
 *
 * `pin` is a GPIO number (on the XIAO ESP32-S3, D0 = GPIO1), unlike the nRF52840's
 * Arduino pin numbers. `ledType` is Adafruit_NeoPixel's NEO_* color order, RGB only.
 *
 * WS2812B timing at a 10 MHz RMT resolution: T0H 0.4 us / T0L 0.8 us, T1H 0.8 us /
 * T1L 0.4 us (datasheet: +-150 ns), latch 300 us (WS2812B-V5 / SK6812 worst case).
 */
class Esp32RmtLedStrip : public StagedFrameStrip<Esp32RmtLedStrip, 4> {  // 4 RMT TX channels
    using Base = StagedFrameStrip<Esp32RmtLedStrip, 4>;
    friend Base;

public:
    Esp32RmtLedStrip(uint16_t numPixels, int16_t pin, uint32_t ledType = 82);
    ~Esp32RmtLedStrip() override;

    Esp32RmtLedStrip(const Esp32RmtLedStrip&) = delete;
    Esp32RmtLedStrip& operator=(const Esp32RmtLedStrip&) = delete;

    void begin() override;

    static const __FlashStringHelper* name() { return F("Esp32RmtLedStrip"); }
    static const __FlashStringHelper* pinLabel() { return F("GPIO"); }

private:
    static constexpr uint32_t RMT_RESOLUTION_HZ = 10000000;  // 0.1 us ticks
    static constexpr uint32_t RESET_US = 300;

    // StagedFrameStrip back end
    static uint8_t* allocFrame(uint32_t bytes) {
        auto* p = static_cast<uint8_t*>(heap_caps_malloc(bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
        if (p) memset(p, 0, bytes);
        return p;
    }
    static void freeFrame(uint8_t* p) { heap_caps_free(p); }
    bool wireBufferReady() const { return wire_ != nullptr; }
    void frameLock() const { portENTER_CRITICAL(&lock_); }
    void frameUnlock() const { portEXIT_CRITICAL(&lock_); }
    void serviceLock() { portENTER_CRITICAL(&lock_); }
    void serviceUnlock() { portEXIT_CRITICAL(&lock_); }
    void isrLock() { portENTER_CRITICAL_ISR(&lock_); }
    void isrUnlock() { portEXIT_CRITICAL_ISR(&lock_); }
    void captureStaged() { memcpy(wire_, staged_, (uint32_t)numPixels_ * 3); }  // the RMT finished reading wire_
    int startWire();
    // StagedFrameStrip's hardware start: the S3 has no event-task matrix (ETM is on the
    // C6/H2/P4), so a peripheral can't start the RMT: never set up, nothing to arm.
    static bool setupHardwareStart(volatile uint32_t*) { return false; }
    static bool armAll() { return false; }
    static void disarmAll() {}
    bool startedFromIsr() { return false; }

    static bool onTransDone(rmt_channel_handle_t, const rmt_tx_done_event_data_t*, void* ctx);

    uint8_t* wire_;
    rmt_channel_handle_t chan_;
    rmt_encoder_handle_t encoder_;
    int8_t slot_;
    bool dma_;
    mutable portMUX_TYPE lock_;
};

#endif // BLINKY_PLATFORM_ESP32S3
