#pragma once

#include <Arduino.h>
#include <string.h>
#include "../../inputs/SerialOut.h"  // BLINKY_SERIAL (#23)

/**
 * NusLink — the platform-neutral half of the Nordic UART Service (serial over BLE), written
 * once for both platforms: hal/nrf52840/BluefruitNus (Bluefruit, SoftDevice) and
 * hal/esp32s3/NimbleNus (NimBLE) are thin transports over it (CRTP: no virtual call between
 * the two halves). comms/BleNus.h names the selected platform's as BleNus.
 *
 * Written once here:
 *   - RX line assembly, on the BLE stack's task: bytes up to '\n' or '\r', at most
 *     LINE_BUF_SIZE - 1 per line; the rest of a longer line is cut and counted
 *     (rx_truncated_bytes).
 *   - The command queue, BLE task -> loop task (#173): complete lines wait in a 4-deep
 *     single-producer single-consumer queue and run in update(), on the loop task. A long
 *     reply on the BLE task's small stack is what reset the nRF52840 hat (2026-10-21), and
 *     the console isn't thread-safe. A full queue keeps order and drops the newest line
 *     (cmd_dropped).
 *   - The 4 KB TX ring, filled by Print writes on the loop task and drained by update()
 *     a notification at a time. Output while no central is connected is discarded (nobody to
 *     deliver it to: not a loss). A full ring drops the rest of the write and counts it
 *     (tx_dropped). A chunk is consumed only once the transport has queued its notification,
 *     so a refused one (notify_failed) is retried on the next update(), never lost. A
 *     connect or disconnect clears the ring; a generation count keeps a chunk sent across a
 *     clear from being committed against the new contents.
 *   - Connection events and losses are logged from update(), on the loop task, through
 *     SerialOut: nothing prints from the BLE task.
 *
 * The transport (class T) supplies:
 *   static constexpr int kChunksPerUpdate;          notifications per update() at most
 *   void txLock() / txUnlock();                    the TX ring vs the BLE task's clears
 *   bool txReady(uint16_t conn);                   a notification may be sent now (subscribed)
 *   uint16_t txPayload(uint16_t conn);             bytes per notification (<= MAX_CHUNK)
 *   bool txNotify(uint16_t conn, const uint8_t*, uint16_t);   queued, or false at once
 *   void printDiagnostics(Print&) const;           its `ble` lines (the box parses them)
 * and calls, from its BLE task: linkUp(conn), linkDown(reason), rxBytes(data, len).
 */
template <class T>
class NusLink : public Print {
public:
    using LineCallback = void (*)(const char* line);

    static const size_t LINE_BUF_SIZE = 768;     // a `device upload` config is ~550 B
    static const uint8_t CMD_QUEUE_DEPTH = 4;
    static const size_t TX_BUF_SIZE = 4096;
    static const uint16_t MAX_CHUNK = 244;       // ATT MTU 247 - 3: the largest notification
    static const uint16_t NO_CONN = 0xFFFF;      // BLE_CONN_HANDLE_INVALID / BLE_HS_CONN_HANDLE_NONE

    /// Register the callback that runs each complete line received (on the loop task).
    void setLineCallback(LineCallback cb) { lineCallback_ = cb; }

    /// From loop(): log the BLE task's events, run queued lines, send queued output.
    void update() {
        reportEvents();
        runQueuedCommands();
        drainTx();
    }

    bool isConnected() const { return connected_; }

    /// Send what the TX ring holds now, for up to timeoutMs, before the caller resets the
    /// chip (`ota commit`): the ring is otherwise drained only by update(), which a reset
    /// never reaches. Bounded, so a central that stops reading can't hold the reset.
    void flushTx(uint32_t timeoutMs) {
        const uint32_t t0 = millis();
        while (connected_ && txHead_ != txTail_ && millis() - t0 < timeoutMs) {
            drainTx();
            delay(2);
        }
    }

    // --- Print: into the TX ring (loop task) ---
    size_t write(uint8_t c) override { return write(&c, 1); }

    size_t write(const uint8_t* data, size_t size) override {
        // Not connected: no central to deliver to, so discarding is correct, not a loss.
        if (!connected_) return size;
        size_t i = 0;
        self().txLock();
        for (; i < size; i++) {
            const size_t nextHead = (txHead_ + 1) % TX_BUF_SIZE;
            if (nextHead == txTail_) break;  // full
            txBuf_[txHead_] = data[i];
            txHead_ = nextHead;
        }
        self().txUnlock();
        if (i < size) {
            // Ring full: the central isn't draining fast enough. The rest of this write is
            // lost (mid-line), so count it and say so once; a truncated line downstream must
            // be attributable.
            txBytesDropped_ += static_cast<uint32_t>(size - i);
            if (!txDropLogged_) {
                txDropLogged_ = true;
                BLINKY_SERIAL.println(F("[FALLBACK] NUS TX ring full: dropping output (see 'ble' tx_dropped)"));
            }
        }
        // Report the full size: Print callers don't handle short writes, and the loss is
        // accounted for above.
        return size;
    }

protected:
    // --- From the transport's BLE task ---

    void linkUp(uint16_t conn) {
        self().txLock();
        connHandle_ = conn;
        txHead_ = txTail_ = 0;
        txGen_ = txGen_ + 1;
        connected_ = true;
        self().txUnlock();
        lineLen_ = 0;
        linkUpMs_ = millis();
        connects_ = connects_ + 1;
    }

    void linkDown(int reason) {
        self().txLock();
        connected_ = false;
        connHandle_ = NO_CONN;
        txHead_ = txTail_ = 0;
        txGen_ = txGen_ + 1;
        self().txUnlock();
        lineLen_ = 0;  // a partial line from this central is meaningless to the next
        lastDisconnectReason_ = reason;
        disconnects_ = disconnects_ + 1;
    }

    // One producer: the BLE stack delivers writes from a single task, so lineBuf_ needs
    // no lock.
    void rxBytes(const uint8_t* data, size_t len) {
        for (size_t i = 0; i < len; i++) {
            const char c = static_cast<char>(data[i]);
            if (c == '\n' || c == '\r') {
                if (lineLen_ > 0) {
                    lineBuf_[lineLen_] = '\0';
                    enqueueLine();
                    linesRx_++;
                    lineLen_ = 0;
                }
            } else if (lineLen_ < LINE_BUF_SIZE - 1) {
                lineBuf_[lineLen_++] = c;
            } else {
                rxTruncated_ = rxTruncated_ + 1;  // counted; update() logs it
            }
        }
    }

    // --- For the transport's diagnostics ---
    uint16_t connHandle() const { return connHandle_; }
    uint32_t linkUpMs() const { return linkUpMs_; }
    uint32_t linesRx() const { return linesRx_; }
    uint32_t linesTx() const { return linesTx_; }
    uint32_t cmdDropped() const { return cmdDropped_; }
    uint32_t txDropped() const { return txBytesDropped_; }
    uint32_t notifyFailed() const { return notifyFailed_; }
    uint32_t rxTruncated() const { return rxTruncated_; }
    size_t txPending() const {
        const size_t head = txHead_;
        const size_t tail = txTail_;
        return head >= tail ? head - tail : TX_BUF_SIZE - tail + head;
    }

private:
    T& self() { return static_cast<T&>(*this); }

    void enqueueLine() {
        const uint8_t head = cmdHead_;
        const uint8_t next = static_cast<uint8_t>((head + 1) % CMD_QUEUE_DEPTH);
        if (next == cmdTail_) {
            cmdDropped_ = cmdDropped_ + 1;  // full: keep order, drop the newest
            return;
        }
        // No interrupts-off copy: a line is up to 767 bytes, and the SoftDevice tolerates
        // ~100 us. The barrier publishes the slot only once its contents are visible.
        memcpy(cmdQueue_[head], lineBuf_, lineLen_ + 1);
        __sync_synchronize();
        cmdHead_ = next;
    }

    void runQueuedCommands() {
        // Bounded: lines queued while these run wait for the next loop tick.
        for (uint8_t n = 0; n < CMD_QUEUE_DEPTH; n++) {
            const uint8_t tail = cmdTail_;
            if (tail == cmdHead_) break;  // empty
            __sync_synchronize();         // read the slot only after seeing it published
            if (lineCallback_) lineCallback_(cmdQueue_[tail]);
            __sync_synchronize();         // finish with the slot before freeing it
            cmdTail_ = static_cast<uint8_t>((tail + 1) % CMD_QUEUE_DEPTH);
        }
        const uint32_t dropped = cmdDropped_;
        if (dropped != cmdDroppedReported_) {
            BLINKY_SERIAL.print(F("[BLE] NUS command queue full: "));
            BLINKY_SERIAL.print(dropped - cmdDroppedReported_);
            BLINKY_SERIAL.println(F(" line(s) dropped"));
            cmdDroppedReported_ = dropped;
        }
    }

    void reportEvents() {
        const uint32_t c = connects_;
        if (c != connectsReported_) {
            connectsReported_ = c;
            BLINKY_SERIAL.println(F("[BLE] NUS client connected"));
        }
        const uint32_t d = disconnects_;
        if (d != disconnectsReported_) {
            disconnectsReported_ = d;
            BLINKY_SERIAL.print(F("[BLE] NUS client disconnected, reason=0x"));
            BLINKY_SERIAL.println(lastDisconnectReason_, HEX);
        }
        const uint32_t t = rxTruncated_;
        if (t != rxTruncatedReported_) {
            BLINKY_SERIAL.print(F("[BLE] NUS RX line truncated (longer than "));
            BLINKY_SERIAL.print(LINE_BUF_SIZE - 1);
            BLINKY_SERIAL.print(F(" bytes): "));
            BLINKY_SERIAL.print(t - rxTruncatedReported_);
            BLINKY_SERIAL.println(F(" byte(s) cut"));
            rxTruncatedReported_ = t;
        }
    }

    // Up to kChunksPerUpdate notifications. Each chunk is copied without consuming it and
    // committed only once the transport queued it: a refused notification ends this update
    // and the bytes wait in the ring, so the loop never waits on BLE (#189).
    void drainTx() {
        for (int n = 0; n < T::kChunksPerUpdate; n++) {
            if (!connected_) return;
            uint8_t chunk[MAX_CHUNK];
            size_t count = 0;
            size_t tail;
            uint32_t gen;
            uint16_t conn;
            self().txLock();
            conn = connHandle_;
            gen = txGen_;
            tail = txTail_;
            const size_t head = txHead_;
            self().txUnlock();
            if (tail == head || conn == NO_CONN || !self().txReady(conn)) return;

            uint16_t payload = self().txPayload(conn);
            if (payload > MAX_CHUNK) payload = MAX_CHUNK;
            self().txLock();
            if (txGen_ == gen) {
                while (count < payload && tail != txHead_) {
                    chunk[count++] = txBuf_[tail];
                    tail = (tail + 1) % TX_BUF_SIZE;
                }
            }
            self().txUnlock();
            if (count == 0) return;

            if (!self().txNotify(conn, chunk, static_cast<uint16_t>(count))) {
                notifyFailed_++;  // retried on the next update()
                return;
            }

            self().txLock();
            if (txGen_ == gen) txTail_ = tail;  // not cleared by a connect or disconnect meanwhile
            self().txUnlock();
            for (size_t j = 0; j < count; j++) {
                if (chunk[j] == '\n') linesTx_++;
            }
        }
    }

    LineCallback lineCallback_ = nullptr;

    // RX line assembly (BLE task)
    char lineBuf_[LINE_BUF_SIZE];
    size_t lineLen_ = 0;

    // Command queue: BLE task -> loop task
    char cmdQueue_[CMD_QUEUE_DEPTH][LINE_BUF_SIZE];
    volatile uint8_t cmdHead_ = 0;      // next slot the producer fills
    volatile uint8_t cmdTail_ = 0;      // next slot the consumer runs
    volatile uint32_t cmdDropped_ = 0;  // lines dropped: queue full
    uint32_t cmdDroppedReported_ = 0;

    // TX ring: write() (loop task) produces, drainTx() (loop task) consumes, linkUp() and
    // linkDown() (BLE task) clear it; all under txLock().
    uint8_t txBuf_[TX_BUF_SIZE];
    volatile size_t txHead_ = 0;
    volatile size_t txTail_ = 0;
    volatile uint32_t txGen_ = 0;

    volatile bool connected_ = false;
    volatile uint16_t connHandle_ = NO_CONN;
    volatile uint32_t linkUpMs_ = 0;
    uint32_t linesRx_ = 0;
    uint32_t linesTx_ = 0;

    // Losses, monotonic from boot (`ble`):
    uint32_t txBytesDropped_ = 0;        // write() found the ring full: bytes lost
    bool txDropLogged_ = false;
    uint32_t notifyFailed_ = 0;          // a notification refused; retried, not lost
    volatile uint32_t rxTruncated_ = 0;  // RX bytes cut: a line longer than LINE_BUF_SIZE - 1
    uint32_t rxTruncatedReported_ = 0;

    // BLE-task events, logged by update() on the loop task.
    volatile uint32_t connects_ = 0;
    volatile uint32_t disconnects_ = 0;
    volatile int lastDisconnectReason_ = 0;
    uint32_t connectsReported_ = 0;
    uint32_t disconnectsReported_ = 0;
};
