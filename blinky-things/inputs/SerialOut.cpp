#include "SerialOut.h"

#if BLINKY_SERIAL_OUT

#include <string.h>
#include "../core/rt/Tasks.h"  // the drain task's row: rt::TaskId::SerialOut

#ifdef BLINKY_PLATFORM_NRF52840
#include <class/cdc/cdc_device.h>

// The host has the port open (DTR). Not `Serial`: its operator bool yields
// when false.
static inline bool hostAttached() { return tud_cdc_connected(); }
static inline bool inIsr() { return __get_IPSR() != 0; }
#elif defined(BLINKY_PLATFORM_ESP32S3)
// The host is reading the USB Serial/JTAG port (SOF seen and data taken). Raw: it reads false
// for milliseconds at a time while the host reads (UsbLinkGate.h); SerialOut acts on the gate.
static inline bool hostAttached() { return HWCDC::isConnected(); }
static inline bool inIsr() { return xPortInIsrContext(); }
#else
#error "SerialOut: BLINKY_SERIAL_OUT set for an unhandled platform"
#endif

SerialOut& SerialOut::instance() {
    static SerialOut out;  // constructed on first use (no static-init order issue)
    return out;
}

void SerialOut::begin() {
    if (drainTask_ != nullptr) return;
    SemaphoreHandle_t m = xSemaphoreCreateMutex();
    SemaphoreHandle_t sp = xSemaphoreCreateBinary();
    if (m == nullptr || sp == nullptr) {
        Serial.println(F("[FALLBACK] SerialOut: no semaphores; USB serial writes stay blocking (#23)"));
        return;
    }
    mutex_ = m;
    space_ = sp;
    TaskHandle_t h = nullptr;
    // `sout` (core/rt/TaskTable.h), below the loop: it runs only while the loop waits
    // (vTaskDelay each iteration), and the loop preempts it the moment it
    // wakes. It blocks on task notifications, so it costs nothing idle.
    if (!rt::start<rt::TaskId::SerialOut>(drainMain, this, &h)) {
        Serial.println(F("[FALLBACK] SerialOut: drain task not started; USB serial writes stay blocking (#23)"));
        return;
    }
    drainTask_ = h;  // last: writers switch to the ring from here on
}

size_t SerialOut::write(const uint8_t* data, size_t size) {
    // Before begin(), from an ISR, or with the scheduler stopped: no mutex
    // to take, so straight to Serial as before.
    if (drainTask_ == nullptr || inIsr() ||
        xTaskGetSchedulerState() != taskSCHEDULER_RUNNING) {
        return Serial.write(data, size);
    }
    if (size == 0) return 0;
    const Link link = observeLink();
    // No host: discarded, as Adafruit_USBD_CDC::write() does with DTR low; counted once a host
    // has been seen (before that there was no one to lose it).
    if (link == Link::Never) return 0;
    if (link == Link::Gone) {
        countDropped(data, size);
        return 0;
    }
    auto m = static_cast<SemaphoreHandle_t>(mutex_);
    // The whole call under the mutex, waits included, so one write's bytes
    // stay together however full the ring is.
    xSemaphoreTake(m, portMAX_DELAY);
    if (stalled_ && used() <= RING_SIZE / 2) {
        // The host reads again: say what was lost, ahead of this write.
        stalled_ = false;
        char note[128];
        const int n = snprintf(note, sizeof(note),
                               "[FALLBACK] SerialOut: the USB host stopped reading for over %lu ms; "
                               "%lu byte(s) of output dropped (#120)\r\n",
                               static_cast<unsigned long>(STALL_MS),
                               static_cast<unsigned long>(stallDropped_ - stallReported_));
        stallReported_ = stallDropped_;
        if (n > 0) appendLocked(reinterpret_cast<const uint8_t*>(note), static_cast<size_t>(n));
    }
    if (link == Link::Suspect) {
        // The flag says "no host", but not for long: most likely a false reading (ESP32-S3,
        // UsbLinkGate.h). Keep the bytes (the drain holds them until the flag is back), but never
        // wait for room on this suspicion: a write that doesn't fit is dropped whole, and counted.
        size_t done = 0;
        if (RING_SIZE - used() >= size) {
            appendLocked(data, size);
            if (used() > highWater_) highWater_ = used();
            done = size;
        } else {
            countDropped(data, size);
        }
        xSemaphoreGive(m);
        xTaskNotifyGive(static_cast<TaskHandle_t>(drainTask_));
        return done;
    }
    size_t done = 0;
    uint32_t waitedFrom = 0;
    bool waited = false;
    while (done < size) {
        const size_t free = RING_SIZE - used();
        if (free == 0) {
            // The host isn't draining: wait for room, as the old blocking write did, but not
            // forever. A host that keeps the port but stops reading (USB still up, so
            // HWCDC::isConnected() stays true on the ESP32-S3; DTR stays high on the
            // nRF52840) held the loop here until the task watchdog reset the chip (#120: the
            // S3's core dump, "loopTask (CPU 1)" with core 1 idle). After STALL_MS the rest is
            // dropped and counted, and so is every write that doesn't fit until the ring has
            // drained, so the loop loses at most STALL_MS once. Stream lines never get here
            // (roomForLine()).
            const Link seen = observeLink();
            if (seen == Link::Gone || seen == Link::Never) {
                // The host is gone (the gate confirmed it, UsbLinkGate.h): don't wait on it.
                // Dropped, counted.
                countDropped(data + done, size - done);
                break;
            }
            // Suspect: most likely a false "no host" reading (ESP32-S3). Keep waiting for room,
            // still bounded by STALL_MS: the drain holds the ring until the flag is back, or the
            // gate confirms a disconnect and the drain discards it (counted).
            if (!waited) {
                waited = true;
                waitedFrom = millis();
            }
            if (stalled_ || millis() - waitedFrom >= STALL_MS) {
                if (!stalled_) stalls_++;
                stalled_ = true;
                stallDropped_ += static_cast<uint32_t>(size - done);
                done = size;  // reported as written: the caller has nothing to retry
                break;
            }
            waiting_ = true;
            xTaskNotifyGive(static_cast<TaskHandle_t>(drainTask_));
            xSemaphoreTake(static_cast<SemaphoreHandle_t>(space_), pdMS_TO_TICKS(10));
            waiting_ = false;
            continue;
        }
        size_t k = size - done;
        if (k > free) k = free;
        const uint32_t at = head_ % RING_SIZE;
        const size_t first = (k < RING_SIZE - at) ? k : RING_SIZE - at;
        memcpy(&ring_[at], data + done, first);
        memcpy(&ring_[0], data + done + first, k - first);
        head_ = head_ + k;  // publish after the copy (single consumer reads head_)
        done += k;
        if (used() > highWater_) highWater_ = used();
    }
    if (waited) {
        waits_++;
        const uint32_t w = millis() - waitedFrom;
        if (w > waitMaxMs_) waitMaxMs_ = w;
    }
    xSemaphoreGive(m);
    xTaskNotifyGive(static_cast<TaskHandle_t>(drainTask_));
    return done;
}

SerialOut::Link SerialOut::observeLink() {
#ifdef BLINKY_PLATFORM_ESP32S3
    // A writer on the other core takes no reading: with the latch down, HWCDC::isConnected()
    // itself sets WR_DONE (usb_serial_jtag_ll_txfifo_flush(), arduino-esp32 3.3.12
    // HWCDC::isCDC_Connected()), and from the core the HWCDC ISR doesn't run on that write can
    // land inside the ISR's FIFO write and lose a byte (drainOnce()). It acts on the gate as the
    // loop's core and the drain (pinned there, core/rt/TaskTable.h) last saw it.
    if (xPortGetCoreID() != BLINKY_CORE_RENDER) {
        gateLock_.lock();
        const Link l = gate_.state();
        gateLock_.unlock();
        return l;
    }
#endif
    const bool raw = hostAttached();  // outside the lock: HWCDC takes its own
    gateLock_.lock();
    // The time inside the lock: readings reach the gate in time order, so a reading can't carry
    // a time from before the one another task just stamped (UsbLinkGate::watch()).
    const Link l = gate_.observe(raw, millis());
    gateLock_.unlock();
    return l;
}

SerialOut::Link SerialOut::watchLink(int hwcdcFree) {
    const bool raw = hostAttached();
    // HWCDC's ring has more room than the drain's last write left: its ISR handed bytes to the
    // host since, so a host is there whatever the flag says.
    const bool moved = hwcdcFree > hwFreeAfterWrite_;
    hwFreeAfterWrite_ = hwcdcFree;
    gateLock_.lock();
    const Link l = gate_.watch(raw, moved, millis());  // the time inside the lock, as observeLink()
    gateLock_.unlock();
    return l;
}

void SerialOut::countDropped(const uint8_t* data, size_t size) {
    uint32_t lines = 0;
    for (const uint8_t* p = data; (p = static_cast<const uint8_t*>(memchr(p, '\n', size - (p - data)))) != nullptr;
         ++p) {
        lines++;
    }
    __atomic_fetch_add(&droppedBytes_, static_cast<uint32_t>(size), __ATOMIC_RELAXED);
    __atomic_fetch_add(&droppedLines_, lines, __ATOMIC_RELAXED);
}

void SerialOut::appendLocked(const uint8_t* data, size_t size) {
    // Under mutex_. Whatever fits now; the caller made room (the ring is at most half full).
    const size_t free = RING_SIZE - used();
    const size_t k = size < free ? size : free;
    const uint32_t at = head_ % RING_SIZE;
    const size_t first = (k < RING_SIZE - at) ? k : RING_SIZE - at;
    memcpy(&ring_[at], data, first);
    memcpy(&ring_[0], data + first, k - first);
    head_ = head_ + k;
}

int SerialOut::availableForWrite() {
    if (drainTask_ == nullptr) return Serial.availableForWrite();
    return static_cast<int>(RING_SIZE - used());
}

bool SerialOut::roomForLine(size_t len) const {
    if (drainTask_ == nullptr) return true;  // blocking path: always "room"
    return RING_SIZE - used() >= len;
}

void SerialOut::flush() {
    if (drainTask_ != nullptr) {
        // Bounded: before a reset the reply should reach the FIFO, but a
        // host that stopped reading must not hold the reset forever.
        const uint32_t t0 = millis();
        while (used() != 0 && linkHeld(observeLink()) && millis() - t0 < 200) {
            xTaskNotifyGive(static_cast<TaskHandle_t>(drainTask_));
            vTaskDelay(1);
        }
#ifdef BLINKY_PLATFORM_ESP32S3
        // Not HWCDC::flush() (see drainOnce()): wait, bounded, until HWCDC's TX ring is empty,
        // then a tick for the last packet (stash and FIFO, at most 128 bytes) to go out.
        while (Serial.availableForWrite() < static_cast<int>(HWCDC_TX_BUFFER) &&
               linkHeld(observeLink()) && millis() - t0 < 300) {
            vTaskDelay(1);
        }
        vTaskDelay(2);
        return;
#endif
    }
    Serial.flush();
}

void SerialOut::onTxComplete() {
    if (drainTask_ != nullptr) xTaskNotifyGive(static_cast<TaskHandle_t>(drainTask_));
}

void SerialOut::drainMain(void* self) {
    for (;;) static_cast<SerialOut*>(self)->drainOnce();
}

void SerialOut::drainOnce() {
    if (used() == 0) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        return;
    }
    const int avail = Serial.availableForWrite();
    const Link link = watchLink(avail);
    if (link == Link::Never || link == Link::Gone) {
        // Host gone: discard, as the blocking write did; counted once a host had been seen.
        const uint32_t h = head_;
        if (link == Link::Gone) {
            const uint32_t at = tail_ % RING_SIZE;
            const size_t n = h - tail_;
            const size_t first = (n < RING_SIZE - at) ? n : RING_SIZE - at;
            countDropped(&ring_[at], first);
            countDropped(&ring_[0], n - first);
        }
        tail_ = h;
    } else if (link == Link::Suspect || avail <= 0) {
        // Suspect (ESP32-S3): a "no host" reading the gate hasn't confirmed, most likely false
        // (UsbLinkGate.h). Hold the output until the flag comes back or the gate gives up; don't
        // hand it to HWCDC meanwhile: with the flag down HWCDC::write() takes its not-connected
        // path, which pops the ring's oldest bytes to make room (lost) and sets WR_DONE from this
        // task. Bytes HWCDC already holds still go out, and their leaving its ring tells the gate
        // the host is there.
        // FIFO full: tud_cdc_tx_complete_cb wakes us (nRF52840); the timeout is only a
        // backstop (and the ESP32-S3's wake-up).
        ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(2));
        return;
    } else {
        const uint32_t at = tail_ % RING_SIZE;
        size_t n = used();
        if (n > RING_SIZE - at) n = RING_SIZE - at;
        if (n > static_cast<size_t>(avail)) n = static_cast<size_t>(avail);
        const size_t w = Serial.write(&ring_[at], n);  // fits: no spin
        tail_ = tail_ + w;
        hwFreeAfterWrite_ = avail - static_cast<int>(w);
#ifdef BLINKY_PLATFORM_NRF52840
        // TinyUSB holds a short tail in its FIFO until a flush.
        if (used() == 0) Serial.flush();
#endif
        // ESP32-S3: no HWCDC::flush(). HWCDC's ISR already sends every packet it puts in
        // the FIFO (it sets WR_DONE after each write, and sends the zero-length packet when
        // the ring runs dry), and HWCDC::write() arms that ISR after each chunk, so a flush
        // adds nothing to delivery. What it does add (arduino-esp32 3.3.12, HWCDC.cpp):
        //   - it sets WR_DONE from this task. From the other core than the ISR's, that write
        //     can land between the ISR's "FIFO free" check and its write of a byte. The FIFO is
        //     then busy and drops the byte, but usb_serial_jtag_ll_write_txfifo() has already
        //     counted it: exactly one byte lost (`heapsed`, `rm`, `connecte`). This task is
        //     pinned to the ISR's core (the loop's: Serial.begin() there allocates it;
        //     core/rt/TaskTable.h), where the ISR runs to completion over it, so the race is
        //     closed for the drain; but a flush adds nothing, so it stays out. The same WR_DONE
        //     write comes from HWCDC::isConnected() whenever the latch is down (its re-arm), which
        //     is why only this core takes readings (observeLink(), UsbLinkGate.h);
        //   - it waits up to 100 ms holding HWCDC's TX lock, and when the ring doesn't move
        //     for that long it marks the port disconnected and discards the ring.
    }
    if (waiting_) xSemaphoreGive(static_cast<SemaphoreHandle_t>(space_));
}

#ifdef BLINKY_PLATFORM_NRF52840
// TinyUSB: "Invoked when space becomes available in TX buffer" (cdc_device.h,
// TU_ATTR_WEAK; the core doesn't define it). Runs on the usbd task.
extern "C" {
void tud_cdc_tx_complete_cb(uint8_t itf) {
    (void)itf;
    SerialOut::instance().onTxComplete();
}
}
#endif
#endif  // BLINKY_SERIAL_OUT
