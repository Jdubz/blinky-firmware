#pragma once

/**
 * The nRF52840 core surface that hal/hardware/ArduinoHal.h and hal/nrf52840/CostClock.h use, for
 * tests/unit/test_cost_clock.cpp only (first on its include path, ahead of any real core).
 *
 * One simulated chip on one clock (sim::t16, 16 MHz ticks since boot). time advances when the
 * test says so and by a few ticks on every TIMER task write (a register access takes time), so a
 * spin loop on the timer ends. What it models, from the pinned core (Seeeduino nrf52 1.1.10) and
 * the nRF52840 / ARMv7-M reference manuals:
 *  - millis() and micros() exactly as cores/nRF5/delay.c / delay.h: millis() is tick2ms(the
 *    FreeRTOS tick), micros() is `dwt_enabled() ? DWT->CYCCNT / 64 : tick2us(tick)`, where
 *    dwt_enabled() is DEMCR.TRCENA && DWT_CTRL.CYCCNTENA. The tick is 1024 Hz (RTC1).
 *  - DWT CYCCNT: +64 per microsecond while TRCENA && CYCCNTENA, from an arbitrary reset value.
 *  - DWT EXCCNT: 8 bits, +24 (entry and exit) per FreeRTOS tick interrupt, while TRCENA &&
 *    EXCEVTENA and interrupts are enabled; independent of CYCCNTENA.
 *  - TIMER4: TASKS_START/STOP/CLEAR/CAPTURE[n], PRESCALER, BITMODE (16/8/24/32 bits).
 * sim::timerBroken / sim::exccntBroken make a counter that doesn't count, for the failure paths.
 */
#include <stdint.h>

namespace sim {
constexpr uint64_t kTickT16 = 15625;  // 16 MHz / 1024 Hz
inline uint64_t t16 = 0;
inline bool irqEnabled = true;
inline bool timerBroken = false;
inline bool exccntBroken = false;
inline uint64_t timerFrac = 0;  // t16 ticks not yet counted at the prescaler
}  // namespace sim

struct CoreDebug_Type {
    uint32_t DEMCR;
};
struct DWT_Type {
    uint32_t CTRL;
    uint32_t CYCCNT;
    uint32_t EXCCNT;
};
inline CoreDebug_Type g_coreDebug = {0};
inline DWT_Type g_dwt = {0, 0xF0000000u, 0};
#define CoreDebug (&g_coreDebug)
#define DWT (&g_dwt)
#define CoreDebug_DEMCR_TRCENA_Msk (1UL << 24)
#define DWT_CTRL_CYCCNTENA_Msk (1UL << 0)
#define DWT_CTRL_EXCEVTENA_Msk (1UL << 18)

struct FakeTimer;
struct TimerTask {
    FakeTimer* t = nullptr;
    int kind = 0;  // 0 start, 1 stop, 2 clear, 3 capture
    int idx = 0;
    TimerTask& operator=(uint32_t v);
};
struct FakeTimer {
    TimerTask TASKS_START, TASKS_STOP, TASKS_CLEAR, TASKS_CAPTURE[6];
    uint32_t SHORTS = 0, INTENSET = 0, INTENCLR = 0, MODE = 0, BITMODE = 0, PRESCALER = 4, CC[6] = {0};
    bool running = false;
    uint32_t counter = 0;
    uint32_t mask() const {
        switch (BITMODE & 3u) {
            case 0: return 0xFFFFu;
            case 1: return 0xFFu;
            case 2: return 0xFFFFFFu;
            default: return 0xFFFFFFFFu;
        }
    }
    FakeTimer() {
        TASKS_START = TimerTask{this, 0, 0};
        TASKS_STOP = TimerTask{this, 1, 0};
        TASKS_CLEAR = TimerTask{this, 2, 0};
        for (int i = 0; i < 6; i++) TASKS_CAPTURE[i] = TimerTask{this, 3, i};
    }
};
inline FakeTimer g_timer4;
#define NRF_TIMER4 (&g_timer4)
#define TIMER_MODE_MODE_Timer (0UL)
#define TIMER_BITMODE_BITMODE_32Bit (3UL)

namespace sim {
// Advance the chip by dt 16 MHz ticks: every counter moves as its enables say.
inline void advance(uint64_t dt) {
    const uint64_t before = t16;
    t16 += dt;
    const bool trc = (g_coreDebug.DEMCR & CoreDebug_DEMCR_TRCENA_Msk) != 0;
    if (trc && (g_dwt.CTRL & DWT_CTRL_CYCCNTENA_Msk)) g_dwt.CYCCNT += static_cast<uint32_t>(dt * 4u);
    if (trc && (g_dwt.CTRL & DWT_CTRL_EXCEVTENA_Msk) && irqEnabled && !exccntBroken) {
        const uint64_t irqs = t16 / kTickT16 - before / kTickT16;
        g_dwt.EXCCNT = static_cast<uint32_t>((g_dwt.EXCCNT + irqs * 24u) & 0xFFu);
    }
    if (g_timer4.running && !timerBroken) {
        const uint64_t div = 1ULL << (g_timer4.PRESCALER & 0xFu);
        timerFrac += dt;
        g_timer4.counter = static_cast<uint32_t>((g_timer4.counter + timerFrac / div) & g_timer4.mask());
        timerFrac %= div;
    }
}
inline void advanceUs(uint64_t us) { advance(us * 16u); }
// Power-on state, between the test's cases.
inline void reset() {
    t16 = 0;
    irqEnabled = true;
    timerBroken = false;
    exccntBroken = false;
    timerFrac = 0;
    g_coreDebug = CoreDebug_Type{0};
    g_dwt = DWT_Type{0, 0xF0000000u, 0};
    g_timer4.SHORTS = g_timer4.INTENSET = g_timer4.INTENCLR = g_timer4.MODE = g_timer4.BITMODE = 0;
    g_timer4.PRESCALER = 4;
    for (uint32_t& c : g_timer4.CC) c = 0;
    g_timer4.running = false;
    g_timer4.counter = 0;
}
}  // namespace sim

inline TimerTask& TimerTask::operator=(uint32_t v) {
    if (!v || !t) return *this;
    sim::advance(2);  // a peripheral write takes a few cycles
    switch (kind) {
        case 0: t->running = true; break;
        case 1: t->running = false; break;
        case 2: t->counter = 0; sim::timerFrac = 0; break;
        default: t->CC[idx] = t->counter; break;
    }
    return *this;
}

// The core (Seeeduino nrf52 1.1.10): rtos.h, delay.h, delay.c.
#define configTICK_RATE_HZ 1024
#define tick2ms(tck) ((((uint64_t)(tck)) * 1000) / configTICK_RATE_HZ)
#define tick2us(tck) ((((uint64_t)(tck)) * 1000000) / configTICK_RATE_HZ)
inline uint32_t xTaskGetTickCount() { return static_cast<uint32_t>(sim::t16 / sim::kTickT16); }
inline bool dwt_enabled() {
    return (CoreDebug->DEMCR & CoreDebug_DEMCR_TRCENA_Msk) && (DWT->CTRL & DWT_CTRL_CYCCNTENA_Msk);
}
inline uint32_t millis() { return static_cast<uint32_t>(tick2ms(xTaskGetTickCount())); }
inline uint32_t micros() {
    return dwt_enabled() ? (DWT->CYCCNT / 64) : static_cast<uint32_t>(tick2us(xTaskGetTickCount()));
}
inline void delay(uint32_t ms) { sim::advanceUs(static_cast<uint64_t>(ms) * 1000u); }
inline void delayMicroseconds(uint32_t us) { sim::advanceUs(us); }
#define noInterrupts() (sim::irqEnabled = false)
#define interrupts() (sim::irqEnabled = true)

// What ArduinoGpio / ArduinoAdc call; not exercised.
#define INPUT 0
#define OUTPUT 1
#define INPUT_PULLUP 2
#define LOW 0
#define HIGH 1
enum eAnalogReference { AR_DEFAULT, AR_INTERNAL };
inline void pinMode(int, int) {}
inline void digitalWrite(int, int) {}
inline int digitalRead(int) { return 0; }
inline void analogReadResolution(int) {}
inline void analogReference(eAnalogReference) {}
inline int analogRead(int) { return 0; }
