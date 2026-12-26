#pragma once
#include "../Platform.h"

#ifdef BLINKY_PLATFORM_NRF52840

#include <Arduino.h>
#include <stdint.h>

namespace nrf52840 {

/**
 * CostClock - the nRF52840's fine cost clock (ISystemTime::costTicks / costExceptions: every audio
 * cost json info reports, audio/CostWindow.h, and rsCleanUs, rsIntPct). ArduinoSystemTime forwards to it.
 *
 * Time: TIMER4, free running at 16 MHz, 32 bits (it wraps every 268 s; costs are uint32
 * differences of a few ms). A read captures the counter into CC[kCaptureCc] and reads it back,
 * as nrfx_timer_capture() does (the write and the read go to one peripheral, in order). A task
 * that preempts between the two captures again, so the value read is still a time inside this
 * call: no critical section is needed.
 *
 * Not the DWT cycle counter. The pinned core's micros() (Seeeduino nrf52 1.1.10,
 * cores/nRF5/delay.h) is `dwt_enabled() ? DWT->CYCCNT / 64 : tick2us(xTaskGetTickCount())`,
 * where dwt_enabled() is DEMCR.TRCENA && DWT_CTRL.CYCCNTENA. Turning the cycle counter on (#320)
 * therefore moved every micros() in the firmware onto CYCCNT / 64: a count that wraps every 67.1 s
 * (2^26 us), stops while the CPU sleeps, and is not millis()'s base. Render peaks read
 * 2^32 - 2^26 us, the frame clock's lead pinned at its maximum, and HitClock compared a CYCCNT
 * onsetUs with RenderClock's millis() * 1000. So this never sets CYCCNTENA, and micros() stays the
 * FreeRTOS tick (1024 Hz), on millis()'s base; and begin() turns it off if it finds it on, since
 * the DWT keeps its state through every reset but a power-on one. tests/unit/test_cost_clock.cpp
 * holds both.
 *
 * Why TIMER4: TIMER0 is the SoftDevice's (S140); TIMER2's CC[0] is where the bootloader hands
 * the core its version (wiring.c, BOOTLOADER_VERSION_REGISTER); FreeRTOS's tick is RTC1, the frame
 * clock RTC2 (hal/nrf52840/PresentClock.cpp), the LED strips PWM0-3 and PPI, the microphone the
 * PDM's EasyDMA. Neither the core nor any library this build links uses TIMER1, 3 or 4. Its only
 * other cost is the 16 MHz clock request, which the PDM already holds.
 *
 * Preemption: the DWT's EXCCNT (8 bits; cycles of exception entry and exit), which counts with
 * DEMCR.TRCENA and DWT_CTRL.EXCEVTENA alone (ARMv7-M; its enables are those two, not CYCCNTENA),
 * so turning it on leaves micros() alone. begin() checks on the chip that it moves when the tick
 * interrupt lands; if it doesn't, costExceptionsKnown() is false and the preemption fields are
 * reported null rather than every frame counting as clean.
 */
class CostClock {
public:
    static constexpr uint32_t kTicksPerUs = 16;

    enum class Status : uint8_t {
        NotStarted,        // begin() hasn't run
        Ok,                // TIMER4 counts and EXCCNT moved when an interrupt landed
        NoExceptionCount,  // TIMER4 counts; EXCCNT didn't move in kCheckTicks (preemption unknown)
        TimerDead,         // TIMER4 didn't count: costs would read 0
    };

    // Once, from setup() (interrupts enabled), before anything times a cost. Spins at most
    // kCheckTicks (5 ms) on the check.
    static Status begin() {
        State& s = state();
        if (s.status != Status::NotStarted) return s.status;
        NRF_TIMER4->TASKS_STOP = 1;
        NRF_TIMER4->TASKS_CLEAR = 1;
        NRF_TIMER4->INTENCLR = 0xFFFFFFFFu;
        NRF_TIMER4->SHORTS = 0;
        NRF_TIMER4->MODE = TIMER_MODE_MODE_Timer;
        NRF_TIMER4->BITMODE = TIMER_BITMODE_BITMODE_32Bit;
        NRF_TIMER4->PRESCALER = 0;  // 16 MHz / 2^0
        NRF_TIMER4->TASKS_START = 1;
        // EXCCNT on, the cycle counter off. Off, not merely left alone: DEMCR and the DWT are in the
        // debug domain, reset only by a power-on reset, not by the soft and watchdog resets a flash
        // ends in. A chip that ran b271-b275 (#320) or had a debugger attached keeps CYCCNTENA through
        // every later flash, and with it micros() on CYCCNT / 64 (the box's test chip did: render
        // peaks of 2^32 - 2^26 us on the first build with this clock).
        CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
        s.cycleCounterWasOn = (DWT->CTRL & DWT_CTRL_CYCCNTENA_Msk) != 0;
        DWT->CTRL = (DWT->CTRL & ~DWT_CTRL_CYCCNTENA_Msk) | DWT_CTRL_EXCEVTENA_Msk;

        const uint32_t t0 = now();
        const uint32_t x0 = exceptions();
        bool moved = false;
        for (uint32_t i = 0; i < kSpinLimit; i++) {
            if (exceptions() != x0) {
                moved = true;
                break;
            }
            if (now() - t0 >= kCheckTicks) break;
        }
        if (now() == t0) {
            s.status = Status::TimerDead;
        } else {
            s.status = moved ? Status::Ok : Status::NoExceptionCount;
        }
        return s.status;
    }

    static Status status() { return state().status; }
    // begin() found the DWT cycle counter on (left by an earlier firmware or a debugger) and
    // turned it off: until then micros() was CYCCNT / 64. setup() says so.
    static bool cycleCounterWasOn() { return state().cycleCounterWasOn; }

    static inline uint32_t now() {
        NRF_TIMER4->TASKS_CAPTURE[kCaptureCc] = 1;
        return NRF_TIMER4->CC[kCaptureCc];
    }

    static inline uint32_t exceptions() { return DWT->EXCCNT & 0xFFu; }

    static bool exceptionsKnown() { return state().status == Status::Ok; }

    static constexpr uint32_t kCheckTicks = 5u * 1000u * kTicksPerUs;  // 5 ms: about 5 tick interrupts
    // A bound on the check's loop should TIMER4 not count (~40 cycles a pass at 64 MHz: ~0.1 s).
    static constexpr uint32_t kSpinLimit = 200000u;

#ifdef BLINKY_HOST_TEST
    static void resetForTest() { state() = State{Status::NotStarted, false}; }  // tests/unit/test_cost_clock.cpp
#endif

private:
    static constexpr uint8_t kCaptureCc = 0;

    struct State {
        Status status;
        bool cycleCounterWasOn;
    };
    static State& state() {
        static State s = {Status::NotStarted, false};
        return s;
    }
};

}  // namespace nrf52840

#endif  // BLINKY_PLATFORM_NRF52840
