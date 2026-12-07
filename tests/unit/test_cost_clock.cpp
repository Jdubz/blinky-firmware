/**
 * The nRF52840's fine cost clock (hal/nrf52840/CostClock.h, through ArduinoSystemTime) leaves the
 * firmware's time base alone.
 *
 * The pinned core's micros() is DWT->CYCCNT / 64 whenever the DWT cycle counter runs, and the
 * FreeRTOS tick otherwise (Seeeduino nrf52 1.1.10, cores/nRF5/delay.h). #320 timed its cost spans
 * on the cycle counter, which moved every micros() in the firmware onto a count that wraps every
 * 67.1 s and isn't millis()'s base: render peaks of 2^32 - 2^26 us on the box, a pinned frame-clock
 * lead, HitClock comparing a CYCCNT onset time with RenderClock's millis() * 1000. Here, on a
 * simulated chip that models the core's micros() and the counters' enables
 * (nrf_hal_host/Arduino.h):
 *  - after the cost clock starts and is used, micros() is still the tick on millis()'s base, past
 *    the 67.1 s wrap, and a span timed with micros() across it stays short;
 *  - a cycle counter left on through the reset (the DWT survives all but a power-on reset; an
 *    earlier firmware or a debugger) is turned off by begin();
 *  - the cost clock measures spans in 16 MHz ticks, across its own 32-bit wrap;
 *  - the preemption counter moves for a span an interrupt landed in and not otherwise;
 *  - a timer that doesn't count, or an EXCCNT that doesn't move, is reported, never silent;
 *  - the oracle catches #320's cost clock (the check is not vacuous).
 *
 * Build and run (as CI, pr-validation.yml "Cost clock keeps micros() on the tick"):
 *   g++ -std=c++17 -Wall -Wextra -Werror -O1 -g -fsanitize=undefined,address -fno-sanitize-recover=all \
 *     -DARDUINO_ARCH_NRF52 -DBLINKY_PLATFORM_NRF52840 -DBLINKY_HOST_TEST \
 *     -Itests/unit/nrf_hal_host -Iblinky-things tests/unit/test_cost_clock.cpp -o build/test_cost_clock
 *   build/test_cost_clock
 */
#include <Arduino.h>

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

#include "hal/hardware/ArduinoHal.h"

static int g_total = 0;
static int g_failed = 0;
#define CHECK(cond)                                                     \
    do {                                                                \
        g_total++;                                                      \
        if (!(cond)) {                                                  \
            g_failed++;                                                 \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                               \
    } while (0)

using nrf52840::CostClock;

static void powerOn() {
    sim::reset();
    CostClock::resetForTest();
}

// The core's own answer: micros() is the FreeRTOS tick, on millis()'s base.
static bool microsOnTick(const ISystemTime& t) {
    if (dwt_enabled()) return false;
    const uint32_t us = t.micros();
    if (us != static_cast<uint32_t>(tick2us(xTaskGetTickCount()))) return false;
    const uint32_t ms = t.millis();
    const uint32_t usMs = us / 1000u;
    return (usMs >= ms ? usMs - ms : ms - usMs) <= 1u;
}

// A rhythm frame's cost spans, as AudioTracker times them, then the rest of the 16 ms frame.
static void costFrame(const ISystemTime& t, uint32_t workUs) {
    const uint32_t x0 = t.costExceptions();
    const uint32_t t0 = t.costTicks();
    sim::advanceUs(workUs);
    const uint32_t dt = t.costTicks() - t0;
    (void)t.costExceptions();
    (void)x0;
    (void)dt;
    sim::advanceUs(16000u - workUs);
}

static void testMicrosStaysOnTick() {
    powerOn();
    ArduinoSystemTime t;
    CHECK(microsOnTick(t));
    CHECK(t.beginCostClock());
    CHECK(t.costExceptionsKnown());
    CHECK(microsOnTick(t));
    // 200 s of frames: well past CYCCNT / 64's 2^26 us wrap (67.1 s).
    uint32_t lastUs = t.micros();
    bool onTick = true, monotonic = true;
    for (int f = 0; f < 200 * 60; f++) {
        costFrame(t, 150);
        onTick = onTick && microsOnTick(t);
        const uint32_t us = t.micros();
        monotonic = monotonic && us >= lastUs;
        lastUs = us;
    }
    CHECK(onTick);
    CHECK(monotonic);
    CHECK(!dwt_enabled());
    // A 6 ms render timed with micros() (PresentStats::noteRender) across the 67.1 s mark reads
    // ~6 ms, not 2^32 - 2^26 us.
    powerOn();
    CHECK(t.beginCostClock());
    sim::advanceUs((1ULL << 26) - 3000u);
    (void)t.costTicks();
    const uint32_t r0 = t.micros();
    sim::advanceUs(6000);
    (void)t.costTicks();
    const uint32_t render = t.micros() - r0;
    CHECK(render >= 5000u && render <= 8000u);
}

static void testCostSpans() {
    powerOn();
    ArduinoSystemTime t;
    CHECK(t.beginCostClock());
    CHECK(t.costTicksPerUs() == 16u);
    // Each read is a capture task (2 simulated ticks): a span reads its length to within 1 us.
    for (uint32_t us : {1u, 37u, 150u, 999u, 4321u}) {
        const uint32_t t0 = t.costTicks();
        sim::advanceUs(us);
        const uint32_t d = (t.costTicks() - t0) / t.costTicksPerUs();
        CHECK(d >= us && d <= us + 1u);
    }
    // Across the timer's 32-bit wrap (268 s at 16 MHz): BITMODE must be 32 bits.
    sim::advance(0xFFFFFFFFu - 16u * 2000u - g_timer4.counter);  // prescaler 0: one count per tick
    const uint32_t t0 = t.costTicks();
    sim::advanceUs(5000);
    const uint32_t t1 = t.costTicks();
    CHECK(t1 < t0);  // wrapped
    CHECK((t1 - t0) / 16u >= 5000u && (t1 - t0) / 16u <= 5001u);
    CHECK(microsOnTick(t));
}

static void testExceptions() {
    powerOn();
    ArduinoSystemTime t;
    CHECK(t.beginCostClock());
    // Just after a tick interrupt: a 100 us span sees none; a 2 ms span sees at least one.
    sim::advance(sim::kTickT16 - (sim::t16 % sim::kTickT16) + 16u);
    uint32_t x0 = t.costExceptions();
    sim::advanceUs(100);
    CHECK(t.costExceptions() == x0);
    x0 = t.costExceptions();
    sim::advanceUs(2000);
    CHECK(t.costExceptions() != x0);
    CHECK(microsOnTick(t));
}

static void testFailuresAreReported() {
    // TIMER4 doesn't count: begin() says so, within its bound.
    powerOn();
    sim::timerBroken = true;
    {
        ArduinoSystemTime t;
        CHECK(!t.beginCostClock());
        CHECK(CostClock::status() == CostClock::Status::TimerDead);
        CHECK(!t.costExceptionsKnown());
        CHECK(microsOnTick(t));
    }
    // EXCCNT doesn't move: the clock runs, preemption is unknown (rsIntPct null), never "all clean".
    powerOn();
    sim::exccntBroken = true;
    {
        ArduinoSystemTime t;
        const uint64_t start = sim::t16;
        CHECK(t.beginCostClock());
        CHECK(CostClock::status() == CostClock::Status::NoExceptionCount);
        CHECK(!t.costExceptionsKnown());
        // The check gave up after kCheckTicks (5 ms), not the spin bound.
        CHECK(sim::t16 - start >= CostClock::kCheckTicks && sim::t16 - start < 2u * CostClock::kCheckTicks);
        CHECK(microsOnTick(t));
    }
    // Interrupts off during begin() (no tick lands): reported the same way.
    powerOn();
    sim::irqEnabled = false;
    {
        ArduinoSystemTime t;
        CHECK(t.beginCostClock());
        CHECK(!t.costExceptionsKnown());
    }
    // begin() runs once: a second call returns the first answer without restarting the timer.
    powerOn();
    {
        ArduinoSystemTime t;
        CHECK(t.beginCostClock());
        sim::advanceUs(1000);
        const uint32_t c = t.costTicks();
        CHECK(t.beginCostClock());
        CHECK(t.costTicks() >= c);
    }
}

// The DWT keeps its state through every reset but a power-on one: a chip that ran b271-b275 (or had
// a debugger attached) boots this firmware with TRCENA and CYCCNTENA already set, and micros() on
// CYCCNT / 64. begin() must turn the cycle counter off (the box's test chip: the first build of this
// clock still read 2^32 - 2^26 us render peaks).
static void testCycleCounterLeftOnIsTurnedOff() {
    powerOn();
    g_coreDebug.DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    g_dwt.CTRL |= DWT_CTRL_CYCCNTENA_Msk | DWT_CTRL_EXCEVTENA_Msk;
    ArduinoSystemTime t;
    CHECK(!microsOnTick(t));  // as the chip boots
    CHECK(t.beginCostClock());
    CHECK(CostClock::cycleCounterWasOn());
    CHECK(t.costExceptionsKnown());
    CHECK(microsOnTick(t));
    for (int f = 0; f < 90 * 60; f++) costFrame(t, 150);
    CHECK(microsOnTick(t));
    // A power-on boot: nothing was on, nothing to report.
    powerOn();
    CHECK(t.beginCostClock());
    CHECK(!CostClock::cycleCounterWasOn());
}

// #320's cost clock, verbatim: the oracle above must catch it.
class Pr320SystemTime : public ArduinoSystemTime {
public:
    uint32_t costTicks() const override {
        if ((DWT->CTRL & (DWT_CTRL_CYCCNTENA_Msk | DWT_CTRL_EXCEVTENA_Msk)) !=
            (DWT_CTRL_CYCCNTENA_Msk | DWT_CTRL_EXCEVTENA_Msk)) {
            CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
            DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk | DWT_CTRL_EXCEVTENA_Msk;
        }
        return DWT->CYCCNT;
    }
};

static void testOracleCatchesCycleCounter() {
    powerOn();
    Pr320SystemTime t;
    sim::advanceUs(500000);
    CHECK(microsOnTick(t));
    costFrame(t, 150);
    CHECK(!microsOnTick(t));
    // And its render span across CYCCNT / 64's wrap reads 2^32 - 2^26 us + the render, as on the box.
    while ((g_dwt.CYCCNT / 64u) < (1u << 26) - 3000u) sim::advanceUs(1000);
    const uint32_t r0 = t.micros();
    sim::advanceUs(6000);
    const uint32_t render = t.micros() - r0;
    CHECK(render > 4000000000u);
}

int main() {
    testMicrosStaysOnTick();
    testCostSpans();
    testExceptions();
    testFailuresAreReported();
    testCycleCounterLeftOnIsTurnedOff();
    testOracleCatchesCycleCounter();
    std::printf("%d/%d checks passed\n", g_total - g_failed, g_total);
    return g_failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
