#pragma once
#include "../Platform.h"

#ifdef BLINKY_PLATFORM_NRF52840

#include "../../core/led/StagedFrameStrip.h"
#include <Arduino.h>
#include <new>
#include <string.h>

/**
 * Nrf52PwmLedStrip — the nRF52840's wire back end for StagedFrameStrip (core/led/): WS2812B on
 * the PWM + EasyDMA. show() never waits on the wire; the frames, latest-wins, the transmit
 * task and the counters are StagedFrameStrip's.
 *
 * One 16-bit PWM duty value per LED bit, 1.25 us each, so a frame occupies the wire for
 * 30 us per LED (1.92 ms at 64 LEDs, 30.7 ms at 1024). A single pin can't go faster; the loop
 * must not wait on it (#14).
 *
 * Buffers (all pre-allocated, no per-frame malloc):
 *   pixels_, staged_  3 B/LED each (StagedFrameStrip)
 *   pwmBuffer_       48 B/LED  the duty pattern EasyDMA reads, plus a 300 us reset tail
 *
 * The transmit task owns pwmBuffer_: when the wire is idle it encodes staged_ and starts the
 * sequence at once, so with an idle wire the frame is on the wire before show() returns (or,
 * on the frame clock's hardware start, arms the PPI and the compare starts it).
 * The PWM's SEQEND interrupt marks the wire free and wakes the task. Locks: show() holds the
 * scheduler (not interrupts) while it copies, so the task can't read a half-copied frame;
 * the task and the PWM ISR need none on this single core (the task outranks the loop, the only
 * show() caller, and that ISR writes one flag). With the hardware start the frame clock's ISR
 * also records the started frame, under StagedFrameStrip's generation count.
 *
 * Why not a second pattern buffer (render-ahead double buffering): +48 B/LED, which the heap
 * doesn't have (1024 LEDs don't fit even one, see docs), and it buys nothing a 3 B/LED staged
 * copy doesn't: the encode is ~0.5 ms at 1024 LEDs. Why not stream small chunks from an
 * interrupt: one late refill (SoftDevice radio event, flash write) corrupts the frame on the
 * LEDs; a whole-frame DMA buffer can't underrun.
 *
 * Reset (latch): the pattern ends with RESET_PERIODS low periods (300 us, the WS2812B-V5 /
 * SK6812 worst case, Adafruit_NeoPixel's canShow() and Zephyr's ws2812 default), so SEQEND
 * marks a latched frame and back-to-back frames can start immediately.
 *
 * WS2812B timing (800 kHz): PWM at 16 MHz, counter top 20 (1.25 us period),
 *   T0H = 6/20 = 375 ns (spec 250-550 ns), T1H = 13/20 = 812 ns (spec 650-950 ns).
 *
 * `pin` is an Arduino pin number (D0..D10). Each strip claims a free PWM peripheral
 * (four on the nRF52840), so a two-strand config's DMAs run concurrently.
 */
class Nrf52PwmLedStrip : public StagedFrameStrip<Nrf52PwmLedStrip, PWM_COUNT> {
    using Base = StagedFrameStrip<Nrf52PwmLedStrip, PWM_COUNT>;
    friend Base;

public:
    Nrf52PwmLedStrip(uint16_t numPixels, int16_t pin, uint32_t ledType = 82);
    ~Nrf52PwmLedStrip() override;

    Nrf52PwmLedStrip(const Nrf52PwmLedStrip&) = delete;
    Nrf52PwmLedStrip& operator=(const Nrf52PwmLedStrip&) = delete;

    void begin() override;

    static const __FlashStringHelper* name() { return F("Nrf52PwmLedStrip"); }
    static const __FlashStringHelper* pinLabel() { return F("pin D"); }

    // PWM interrupt entry (PWMn_IRQHandler); not for callers.
    static void onPwmIrq(uint8_t instance);

private:
    // WS2812B timing constants (800 KHz, 16 MHz PWM clock)
    static constexpr uint16_t CTOP = 20;               // Counter top: 1.25 µs
    static constexpr uint16_t T0H  = 6  | 0x8000;      // 375 ns high, bit15 = start high
    static constexpr uint16_t T1H  = 13 | 0x8000;      // 812 ns high
    static constexpr uint16_t DUTY_LOW = 0x8000;         // whole period low
    static constexpr uint32_t RESET_PERIODS = 240;     // 240 x 1.25 us = 300 us latch
    static constexpr uint8_t  PWM_IRQ_PRIORITY = 7;    // lowest app level, like the PDM; ISR only notifies

    // StagedFrameStrip back end
    static uint8_t* allocFrame(uint32_t bytes) {
        uint8_t* p = new(std::nothrow) uint8_t[bytes];
        if (p) memset(p, 0, bytes);
        return p;
    }
    static void freeFrame(uint8_t* p) { delete[] p; }
    bool wireBufferReady() const { return pwmBuffer_ != nullptr; }
    void frameLock() const { vTaskSuspendAll(); }
    void frameUnlock() const { xTaskResumeAll(); }
    void serviceLock() {}    // the task outranks the loop on one core: staged_ can't change
    void serviceUnlock() {}
    void isrLock() {}        // the ISR clears one flag
    void isrUnlock() {}
    void captureStaged();    // encode staged_ into pwmBuffer_
    int startWire() {
        pwm_->SEQ[0].PTR = (uint32_t)pwmBuffer_;
        pwm_->SEQ[0].CNT = pwmBufferLen_;
        pwm_->TASKS_SEQSTART[0] = 1;
        return 0;
    }

    // StagedFrameStrip's hardware start (docs/LED_FRAME_PACING_RESEARCH_2026_11.md, §2): the frame
    // clock's present compare starts every strip's PWM through the PPI, with no CPU in between.
    //   - one channel per PWM instance (kPpiFirstChannel + instance): event -> TASKS_SEQSTART[0],
    //     all in group kPpiGroup;
    //   - one more channel on the same event -> that group's DISABLE, always on: each arm fires
    //     exactly once, so a buffer being re-encoded is never started;
    //   - armAll(): the group's ENABLE, so every strand is armed at once (no torn frame).
    // Channels 0-16 and groups 0-3 are the application's with the SoftDevice on (S140 nrf_soc.h);
    // these are taken from the top, and refused (the transmit task starts the wire instead) if
    // anything else already uses them. Through the SoftDevice's PPI API when it's enabled.
    static constexpr uint8_t kPpiFirstChannel = 12;   // PWM0..3 -> channels 12..15
    static constexpr uint8_t kPpiDisableChannel = 16;
    static constexpr uint8_t kPpiGroup = 3;
    static bool setupHardwareStart(volatile uint32_t* presentEvent);
    static bool armAll();
    static void disarmAll();
    bool startedFromIsr() {
        if (!pwm_->EVENTS_SEQSTARTED[0]) return false;
        pwm_->EVENTS_SEQSTARTED[0] = 0;
        (void)pwm_->EVENTS_SEQSTARTED[0];
        return true;
    }

    static int8_t findFreePwm();

    uint16_t* pwmBuffer_;       // PWM duty pattern: numPixels_ * 24 + RESET_PERIODS
    uint32_t pwmBufferLen_;     // Length of pwmBuffer_ in uint16_t elements

    NRF_PWM_Type* pwm_;         // Claimed PWM peripheral (persistent)
    int8_t pwmIndex_;           // its instance number (= its strip slot), -1 before begin()
};

#endif // BLINKY_PLATFORM_NRF52840
