#pragma once

#include <Arduino.h>
#include "../hal/Platform.h"

// The native nRF52840 core with TinyUSB, and the ESP32-S3 with its console on the
// USB Serial/JTAG peripheral (HWCDC; not host builds).
#if defined(BLINKY_PLATFORM_NRF52840) && defined(USE_TINYUSB)
#define BLINKY_SERIAL_OUT 1
#elif defined(BLINKY_PLATFORM_ESP32S3) && defined(ARDUINO_USB_MODE) && defined(ARDUINO_USB_CDC_ON_BOOT) && \
    ARDUINO_USB_MODE == 1 && ARDUINO_USB_CDC_ON_BOOT == 1
#define BLINKY_SERIAL_OUT 1
#else
#define BLINKY_SERIAL_OUT 0
#endif

// Where run-time log lines go: SerialOut on the nRF52840 (so they can't
// land inside a stream line it is sending), Serial elsewhere.
#if BLINKY_SERIAL_OUT
#define BLINKY_SERIAL SerialOut::instance()
#else
#define BLINKY_SERIAL Serial
#endif

#if BLINKY_SERIAL_OUT

#include "UsbLinkGate.h"
#include "../core/rt/Tasks.h"  // platform::TaskHal::Spinlock (the gate's lock)

/**
 * SerialOut - USB serial output that never blocks the render loop
 * (blinky-firmware#23).
 *
 * Why: Adafruit_USBD_CDC::write() loops until every byte is in TinyUSB's
 * TX FIFO, calling yield() while it is full. The FIFO is 256 bytes
 * (CFG_TUD_CDC_TX_BUFSIZE, tusb_config_nrf.h) and a 50-band NN stream line
 * is ~530, so every line held the loop task until the host had taken a few
 * 64-byte packets; and yield() is taskYIELD(), which hands the CPU only to
 * tasks of the loop's priority or higher, so the loop just spins.
 *
 * How: writers copy into a RAM ring (whole write calls, under a mutex) and
 * return. A drain task below the loop's priority moves the ring into the
 * FIFO, never more than tud_cdc_write_available() reports, so its writes
 * don't spin either, and sleeps on tud_cdc_tx_complete_cb() ("invoked when
 * space becomes available in TX buffer", TinyUSB cdc_device.h) while the
 * FIFO is full. Bytes and order are unchanged: one ring, one consumer.
 *
 * Nothing is lost silently:
 *   - stream lines ask roomForLine() before formatting; with no room the
 *     line is skipped and counted (streamLinesDropped(), `json info`
 *     streamDropped; NN lines also show it in their "skip" field);
 *   - any other write waits for room, as the old blocking write did, so
 *     command replies and logs are never cut, but for at most STALL_MS: a
 *     host that keeps the port open but stops reading would otherwise hold
 *     the loop until the watchdog resets the chip (#120). Past that, output
 *     is dropped and counted (stallDroppedBytes()) until the ring drains, and
 *     a [FALLBACK] line then says how much was lost;
 *   - with no host attached output is discarded without waiting (as
 *     Adafruit_USBD_CDC::write() does with DTR low), and once a host has been
 *     seen it is counted: droppedBytes() / droppedLines() (`json info`
 *     serialDropped, serialDroppedLines), with disconnects() (serialDisconnects).
 *     "No host" goes through UsbLinkGate: DTR on the nRF52840 is final at once;
 *     the ESP32-S3's HWCDC::isConnected() reads false for milliseconds at a time
 *     while the host reads (an ESP-IDF v5.5 bug, UsbLinkGate.h), so there a "no
 *     host" reading must last UsbLinkGate's 250 ms, with nothing leaving HWCDC's
 *     ring, before output is discarded; until then it is kept (the drain holds
 *     it; a write that starts on a suspicion doesn't wait for room, and one already
 *     waiting for room keeps waiting, still bounded by STALL_MS), and the readings
 *     absorbed are counted (flaps(), serialFlaps).
 *
 * begin() runs right after Serial.begin(), first thing in setup(), so setup()'s lines go
 * through the ring too (a direct write before it goes straight to Serial). Boot code writes
 * through BLINKY_SERIAL, never Serial: on the ESP32-S3 a direct HWCDC write waits up to 2 s
 * while a host keeps the port without reading, and a few dozen of them in setup() tripped
 * the 15 s task watchdog after every flash (the box's S3, "loopTask (CPU 1)").
 *
 * ESP32-S3 (HWCDC, the USB Serial/JTAG console): the same ring and drain task.
 * HWCDC::write() waits up to 100 ms per chunk, and up to ~2 s in all, while the
 * host isn't reading; the drain task writes only what availableForWrite() says
 * fits, so it doesn't wait either. "Host attached" is HWCDC::isConnected().
 * Nothing here calls HWCDC::flush() at run time: from a task it races HWCDC's ISR
 * for the FIFO and drops bytes (drainOnce(), SerialOut.cpp).
 */
class SerialOut : public Print {
public:
    static SerialOut& instance();

    // Start the drain task. Call once, right after Serial.begin().
    bool begin();  // false: no memory for it (logged); the caller halts

    size_t write(uint8_t c) override { return write(&c, 1); }
    size_t write(const uint8_t* data, size_t size) override;
    int availableForWrite() override;
    void flush();  // wait (bounded) until the ring is in the FIFO (Print has no virtual flush here)

    // Room for a line of `len` bytes right now. False: the host isn't
    // draining, and the caller skips the line and calls lineDropped().
    bool roomForLine(size_t len) const;
    // From any task (the loop's stream and the audio listener's lines): an atomic add.
    void lineDropped() { __atomic_fetch_add(&linesDropped_, 1u, __ATOMIC_RELAXED); }
    uint32_t streamLinesDropped() const { return linesDropped_; }
    uint32_t highWater() const { return highWater_; }
    uint32_t stallDroppedBytes() const { return stallDropped_; }
    uint32_t stalls() const { return stalls_; }
    // Writes that had to wait for ring room (the host behind), and the longest such wait (ms):
    // a wait under STALL_MS blocks the writer (the loop task, for command replies and logs)
    // without counting as a stall.
    uint32_t waits() const { return waits_; }
    uint32_t waitMaxMs() const { return waitMaxMs_; }
    // Output discarded because the host had gone (after one had been seen since boot), and
    // the line ends ('\n') in it; the gate's absorbed false "no host" readings and its
    // disconnects (UsbLinkGate.h).
    uint32_t droppedBytes() const { return droppedBytes_; }
    uint32_t droppedLines() const { return droppedLines_; }
    uint32_t flaps() const { return gate_.flaps(); }
    uint32_t disconnects() const { return gate_.disconnects(); }

    // Longest a write waits for a host that has stopped reading (HWCDC::write()'s own
    // backpressure deadline is 20 x 100 ms). Far under the 15 s watchdogs.
    static const uint32_t STALL_MS = 2000;

    static const size_t RING_SIZE = 8192;
#ifdef BLINKY_PLATFORM_ESP32S3
    // HWCDC's TX ring, set before Serial.begin() (the core's default size). flush()
    // knows that ring is empty when availableForWrite() reports all of it free.
    static const size_t HWCDC_TX_BUFFER = 256;
#endif

    // TinyUSB's tx-complete callback lands here (usbd task).
    void onTxComplete();

#ifdef BLINKY_PLATFORM_ESP32S3
    using LinkGate = UsbLinkGate<250>;  // HWCDC::isConnected() flaps (UsbLinkGate.h)
#else
    using LinkGate = UsbLinkGate<0>;    // DTR is exact: "no host" is final at once, as before
#endif
    using Link = LinkGate::State;
    // A host is there, or may be (a reading the gate hasn't confirmed): output is kept.
    static bool linkHeld(Link l) { return l == Link::Up || l == Link::Suspect; }

private:
    friend struct SerialOutTest;  // tests/unit/test_serial_out.cpp
    SerialOut() = default;
    static void drainMain(void* self);
    void drainOnce();  // one pass of the drain task's loop
    Link observeLink();             // a writer's reading of the host flag
    Link watchLink(int hwcdcFree);  // the drain's, with HWCDC's free room now
    void countDropped(const uint8_t* data, size_t size);
    size_t used() const { return head_ - tail_; }  // free-running indices
    void appendLocked(const uint8_t* data, size_t size);

    uint8_t ring_[RING_SIZE];
    volatile uint32_t head_ = 0;  // producers (under mutex_)
    volatile uint32_t tail_ = 0;  // drain task only
    void* mutex_ = nullptr;       // SemaphoreHandle_t
    void* drainTask_ = nullptr;   // TaskHandle_t
    void* space_ = nullptr;       // SemaphoreHandle_t (binary): room freed
    volatile bool waiting_ = false;  // a writer waits on space_
    uint32_t linesDropped_ = 0;
    uint32_t highWater_ = 0;
    uint32_t waits_ = 0;
    uint32_t waitMaxMs_ = 0;
    // Writers only, under mutex_.
    bool stalled_ = false;          // a wait hit STALL_MS; drop until the ring drains
    uint32_t stalls_ = 0;
    uint32_t stallDropped_ = 0;     // bytes dropped while stalled, since boot
    uint32_t stallReported_ = 0;    // of those, already reported in a [FALLBACK] line
    // The host flag, debounced; under gateLock_ (writers on both cores and the drain task).
    LinkGate gate_;
    platform::TaskHal::Spinlock gateLock_;
    int hwFreeAfterWrite_ = 0;      // drain only: HWCDC's free room left by its last write
    uint32_t droppedBytes_ = 0;     // atomic adds (writers and the drain)
    uint32_t droppedLines_ = 0;
};
#endif  // BLINKY_SERIAL_OUT
