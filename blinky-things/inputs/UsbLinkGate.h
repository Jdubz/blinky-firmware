#pragma once

#include <stdint.h>

/**
 * UsbLinkGate - SerialOut's answer to "is a USB host still there?", debounced
 * (inputs/SerialOut).
 *
 * Why: on the ESP32-S3 the raw answer, HWCDC::isConnected(), reads "disconnected" for a few
 * milliseconds at a time while the host is attached and reading. arduino-esp32 3.3.12's
 * HWCDC::isCDC_Connected() returns false whenever ESP-IDF's usb_serial_jtag_is_connected()
 * does, and latches false until the host next takes an IN packet. In IDF v5.5.x that flag
 * comes from a FreeRTOS tick hook (usb_serial_jtag_connection_monitor.c) that reads the SOF
 * interrupt bit and clears it in a separate write: a SOF landing between the two is lost.
 * The tick and the host's 1 ms frames are independent clocks, so their phase drifts through
 * that window every 1000/ppm seconds (minutes at a few ppm, seconds on some hosts), and the
 * hook's allowance of 3 missed ticks (USJ_DISCONNECT_CONFIRM_PERIOD_MS) is refilled only on
 * a reconnect, so isolated misses add up over the whole uptime. IDF fixed it on master in
 * 3c68628dcb (2026-11-10; backported to release/v6.0 and v6.1, not to v5.5). Each false
 * reading lasts about one tick plus the latch's next IN packet; SerialOut used to discard
 * all output on it, whole replies and the rest of a stream line (the box's S3, 1 run in 7).
 *
 * How: a "no host" reading starts a suspicion, not a disconnect. While Suspect, SerialOut
 * keeps its output (writers append without waiting; the drain holds the ring), and a host
 * that is still there clears the suspicion: its next "connected" reading, or bytes leaving
 * HWCDC's ring (moved: its ISR sends whatever HWCDC already holds). The port counts as Gone only
 * after the flag has read false, with nothing moving, for HoldMs of watching; then output
 * is discarded and counted, never waited on. Only the drain task's readings, which see the
 * ring, can expire a suspicion; a gap in its watching (it sleeps while there is nothing to
 * send) restarts the clock, so a single stale reading never counts as HoldMs of absence.
 *
 * HoldMs: the IDF monitor itself declares a disconnect after 4 SOF-less ticks (4 ms at
 * arduino-esp32's 1 kHz tick) and a false run ends at the next SOF it sees, so 250 ms is
 * over 60 times the longest false run, short enough that an unplugged port stops holding
 * output quickly, and far under the host's 2 s reply timeout. HoldMs 0 (the nRF52840: DTR
 * is exact) makes a "no host" reading final at once: Up -> Gone, as SerialOut always did.
 *
 * Counters (`json info`): flaps(), false readings absorbed; disconnects(), Up -> Gone after
 * a host had been seen. Never: no host seen since boot (output discarded and not counted,
 * as before: there was no one to lose it).
 *
 * Not thread-safe: SerialOut calls it under a spinlock. Pure (no Arduino): host-tested by
 * tests/unit/test_serial_out.cpp.
 */
template <uint32_t HoldMs>
class UsbLinkGate {
public:
    enum class State : uint8_t { Never, Up, Suspect, Gone };

    static constexpr uint32_t HOLD_MS = HoldMs;
    // A pause in the drain's readings longer than this restarts a suspicion's clock.
    static constexpr uint32_t WATCH_GAP_MS = 50;

    // A writer's reading: can raise or clear a suspicion, never expire one.
    State observe(bool connected, uint32_t now) {
        reading(connected, now);
        return state_;
    }

    // The drain task's reading. moved: bytes left HWCDC's ring since its last write (the
    // host is taking them).
    State watch(bool connected, bool moved, uint32_t now) {
        reading(connected, now);
        if (state_ == State::Suspect) {
            if (moved || now - lastWatch_ > WATCH_GAP_MS) {
                since_ = now;
            } else if (now - since_ >= HoldMs) {
                state_ = State::Gone;
                disconnects_++;
            }
        }
        lastWatch_ = now;
        return state_;
    }

    State state() const { return state_; }
    uint32_t flaps() const { return flaps_; }
    uint32_t disconnects() const { return disconnects_; }

private:
    void reading(bool connected, uint32_t now) {
        if (connected) {
            if (state_ == State::Suspect) flaps_++;
            state_ = State::Up;
        } else if (state_ == State::Up) {
            if (HoldMs == 0) {
                state_ = State::Gone;
                disconnects_++;
            } else {
                state_ = State::Suspect;
                since_ = now;
            }
        }
    }

    State state_ = State::Never;
    uint32_t since_ = 0;      // Suspect: when the watching started (or the host last took bytes)
    uint32_t lastWatch_ = 0;  // the drain's previous reading
    uint32_t flaps_ = 0;
    uint32_t disconnects_ = 0;
};
