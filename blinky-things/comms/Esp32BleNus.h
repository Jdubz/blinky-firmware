#pragma once

/**
 * Esp32BleNus.h - Nordic UART Service (NUS) for ESP32-S3 using NimBLE
 *
 * Same protocol as the nRF52840 BleNus, but using NimBLE-Arduino 2.x API.
 * Provides bidirectional serial-over-BLE for fleet server communication.
 *
 * NUS UUIDs:
 *   Service: 6E400001-B5A3-F393-E0A9-E50E24DCCA9E
 *   RX:      6E400002 (central writes commands here)
 *   TX:      6E400003 (device notifies responses here)
 */

#include <Arduino.h>
#include <NimBLEDevice.h>

class Esp32BleNus : public Print {
public:
    using LineCallback = void(*)(const char* line);

    /// Initialize NUS server and start advertising under `name` (the nRF52840's
    /// "Blinky-<deviceId>-<sn2>" / "Blinky-<sn4>" scheme, built by the sketch).
    void begin(const char* name);

    /// Drain TX buffer (call from loop).
    void update();

    /// Register callback for received lines.
    void setLineCallback(LineCallback cb) { lineCallback_ = cb; }

    // Print interface (buffered, drained in update(); discarded while no central is connected)
    size_t write(uint8_t c) override;
    size_t write(const uint8_t* data, size_t size) override;

    bool isConnected() const { return connected_; }
    void printDiagnostics(Print& out) const;

private:
    friend class NusServerCallbacks;
    friend class NusRxCallbacks;
    friend class NusTxCallbacks;

    // NimBLE host task: these only update state and counters. Nothing prints from that
    // task (a write into SerialOut can wait for ring room and stall the BLE host);
    // update() reports the changes from the loop task.
    void onConnect(uint16_t connHandle);
    void onDisconnect(int reason);
    void onSubscribe(uint16_t subValue);
    void onRxData(const uint8_t* data, size_t len);

    void drainTxBuffer();
    void runQueuedCommands();
    void reportEvents();

    NimBLEServer* server_ = nullptr;
    NimBLECharacteristic* txChar_ = nullptr;  // Notify (device → central)
    NimBLECharacteristic* rxChar_ = nullptr;  // Write (central → device)

    LineCallback lineCallback_ = nullptr;

    // RX line assembly
    static const size_t LINE_BUF_SIZE = 768;
    char lineBuf_[LINE_BUF_SIZE];
    size_t lineLen_ = 0;

    // Command queue: NimBLE host task -> loop task, as BleNus on the nRF52840 (#173).
    // Lines run in update() on the loop task: the console isn't thread-safe, and a long
    // reply on the host task's stack is what reset the nRF52840 hat. One producer, one
    // consumer; the indices are published with memory barriers.
    static const uint8_t CMD_QUEUE_DEPTH = 4;
    char cmdQueue_[CMD_QUEUE_DEPTH][LINE_BUF_SIZE];
    volatile uint8_t cmdHead_ = 0;
    volatile uint8_t cmdTail_ = 0;
    volatile uint32_t cmdDropped_ = 0;
    uint32_t cmdDroppedReported_ = 0;

    // TX ring buffer: write() (loop task) produces, drainTxBuffer() (loop task) consumes,
    // onDisconnect() (host task) clears it; all under s_txMux. txGen_ counts clears, so a
    // chunk sent while the ring was cleared isn't committed against the new contents.
    static const size_t TX_BUF_SIZE = 4096;
    uint8_t txBuf_[TX_BUF_SIZE];
    volatile size_t txHead_ = 0;
    volatile size_t txTail_ = 0;
    volatile uint32_t txGen_ = 0;

    volatile bool connected_ = false;
    volatile bool subscribed_ = false;        // central enabled TX notifications
    volatile uint16_t connHandle_ = 0xFFFF;   // BLE_HS_CONN_HANDLE_NONE
    volatile uint16_t mtu_ = 20;
    uint32_t linesRx_ = 0;
    uint32_t linesTx_ = 0;

    // Losses, monotonic from boot (`ble` diagnostics):
    uint32_t txBytesDropped_ = 0;             // write() found the ring full: bytes lost
    bool txDropLogged_ = false;
    uint32_t notifyFailed_ = 0;               // notify() refused (e.g. no mbufs); retried, not lost
    volatile uint32_t rxTruncated_ = 0;       // RX bytes cut: line longer than LINE_BUF_SIZE - 1
    uint32_t rxTruncatedReported_ = 0;

    // Host-task events, reported by update() on the loop task.
    volatile uint32_t connects_ = 0;
    volatile uint32_t disconnects_ = 0;
    volatile int lastDisconnectReason_ = 0;
    uint32_t connectsReported_ = 0;
    uint32_t disconnectsReported_ = 0;
};
