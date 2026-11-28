#include "Esp32BleNus.h"
#include "../inputs/SerialOut.h"  // BLINKY_SERIAL (#23)

// NUS UUIDs (same as nRF52840 BleNus)
#define NUS_SERVICE_UUID "6E400001-B5A3-F393-E0A9-E50E24DCCA9E"
#define NUS_RX_UUID      "6E400002-B5A3-F393-E0A9-E50E24DCCA9E"
#define NUS_TX_UUID      "6E400003-B5A3-F393-E0A9-E50E24DCCA9E"

// Static instance pointer for callbacks
static Esp32BleNus* s_instance = nullptr;

class NusServerCallbacks : public NimBLEServerCallbacks {
    void onConnect(NimBLEServer* server, NimBLEConnInfo& connInfo) override {
        if (s_instance) s_instance->onConnect(connInfo.getConnHandle());
    }
    void onDisconnect(NimBLEServer* server, NimBLEConnInfo& connInfo, int reason) override {
        if (s_instance) s_instance->onDisconnect(reason);
        // Restart advertising after disconnect
        NimBLEDevice::startAdvertising();
    }
    void onMTUChange(uint16_t mtu, NimBLEConnInfo& connInfo) override {
        if (s_instance) s_instance->mtu_ = mtu - 3;  // ATT overhead
    }
};

class NusRxCallbacks : public NimBLECharacteristicCallbacks {
    void onWrite(NimBLECharacteristic* chr, NimBLEConnInfo& connInfo) override {
        if (s_instance) {
            NimBLEAttValue val = chr->getValue();
            s_instance->onRxData(val.data(), val.size());
        }
    }
};

class NusTxCallbacks : public NimBLECharacteristicCallbacks {
    // The central wrote the TX CCCD: bit 0 = notifications on.
    void onSubscribe(NimBLECharacteristic* chr, NimBLEConnInfo& connInfo, uint16_t subValue) override {
        if (s_instance) s_instance->onSubscribe(subValue);
    }
};

static NusServerCallbacks serverCb;
static NusRxCallbacks rxCb;
static NusTxCallbacks txCb;
static portMUX_TYPE s_txMux = portMUX_INITIALIZER_UNLOCKED;

void Esp32BleNus::begin(const char* name) {
    s_instance = this;

    if (!NimBLEDevice::isInitialized()) {
        NimBLEDevice::init(name);
    }
    NimBLEDevice::setDeviceName(name);  // GAP name, as the nRF52840's Bluefruit.setName()
    server_ = NimBLEDevice::createServer();
    server_->setCallbacks(&serverCb);

    // Create NUS service
    NimBLEService* service = server_->createService(NUS_SERVICE_UUID);

    // TX characteristic (device → central, notify)
    txChar_ = service->createCharacteristic(
        NUS_TX_UUID,
        NIMBLE_PROPERTY::NOTIFY
    );
    txChar_->setCallbacks(&txCb);

    // RX characteristic (central → device, write)
    rxChar_ = service->createCharacteristic(
        NUS_RX_UUID,
        NIMBLE_PROPERTY::WRITE | NIMBLE_PROPERTY::WRITE_NR
    );
    rxChar_->setCallbacks(&rxCb);

    service->start();

    // Add NUS service UUID to advertising
    NimBLEAdvertising* adv = NimBLEDevice::getAdvertising();
    adv->addServiceUUID(NUS_SERVICE_UUID);
    adv->setName(name);
    adv->start();

    BLINKY_SERIAL.print(F("BLE name: "));
    BLINKY_SERIAL.println(name);
    BLINKY_SERIAL.println(F("[BLE] NUS service started"));
}

void Esp32BleNus::update() {
    reportEvents();
    runQueuedCommands();
    drainTxBuffer();
}

void Esp32BleNus::reportEvents() {
    // Connection changes and RX truncations happen on the NimBLE host task; they are
    // logged here, on the loop task, through SerialOut (#23).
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

void Esp32BleNus::runQueuedCommands() {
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

void Esp32BleNus::onConnect(uint16_t connHandle) {
    portENTER_CRITICAL(&s_txMux);
    connHandle_ = connHandle;
    subscribed_ = false;  // the central subscribes after connecting
    connected_ = true;
    portEXIT_CRITICAL(&s_txMux);
    connects_ = connects_ + 1;
}

void Esp32BleNus::onDisconnect(int reason) {
    portENTER_CRITICAL(&s_txMux);
    connected_ = false;
    subscribed_ = false;
    connHandle_ = 0xFFFF;
    txHead_ = txTail_ = 0;  // Clear TX buffer
    txGen_ = txGen_ + 1;
    portEXIT_CRITICAL(&s_txMux);
    lineLen_ = 0;           // a partial line from this central is meaningless to the next
    lastDisconnectReason_ = reason;
    disconnects_ = disconnects_ + 1;
}

void Esp32BleNus::onSubscribe(uint16_t subValue) {
    subscribed_ = (subValue & 0x0001) != 0;
}

void Esp32BleNus::onRxData(const uint8_t* data, size_t len) {
    // lineBuf_/lineLen_ are only accessed from NimBLE's BLE task via the
    // NusRxCallbacks::onWrite() callback. NimBLE serialises all GATT write
    // events through a single task, so concurrent writes to lineBuf_ from
    // two BLE packets cannot overlap — no additional lock is needed here.
    for (size_t i = 0; i < len; i++) {
        char c = (char)data[i];
        if (c == '\n' || c == '\r') {
            if (lineLen_ > 0) {
                lineBuf_[lineLen_] = '\0';
                const uint8_t head = cmdHead_;
                const uint8_t next = static_cast<uint8_t>((head + 1) % CMD_QUEUE_DEPTH);
                if (next == cmdTail_) {
                    cmdDropped_ = cmdDropped_ + 1;  // full: keep order, drop the newest
                } else {
                    memcpy(cmdQueue_[head], lineBuf_, lineLen_ + 1);
                    __sync_synchronize();  // slot contents visible before it's published
                    cmdHead_ = next;
                }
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

size_t Esp32BleNus::write(uint8_t c) {
    return write(&c, 1);
}

size_t Esp32BleNus::write(const uint8_t* data, size_t size) {
    // Not connected: no central to deliver to, so discarding is correct, not a loss
    // (as BleNus on the nRF52840; before, the ring filled with output for nobody and a
    // new central got up to 4 KB of it).
    if (!connected_) return size;
    size_t i = 0;
    portENTER_CRITICAL(&s_txMux);
    for (; i < size; i++) {
        const size_t nextHead = (txHead_ + 1) % TX_BUF_SIZE;
        if (nextHead == txTail_) break;  // full
        txBuf_[txHead_] = data[i];
        txHead_ = nextHead;
    }
    portEXIT_CRITICAL(&s_txMux);
    if (i < size) {
        // Ring full: the central isn't draining fast enough. The rest of this write is
        // lost (mid-line), so count it and say so once; a truncated line downstream must
        // be attributable (`ble` tx_dropped).
        txBytesDropped_ += (uint32_t)(size - i);
        if (!txDropLogged_) {
            txDropLogged_ = true;
            BLINKY_SERIAL.println(F("[FALLBACK] Esp32BleNus TX ring full: dropping output (see 'ble' tx_dropped)"));
        }
    }
    // Report the full size: Print callers don't handle short writes, and the loss is
    // accounted for above.
    return size;
}

void Esp32BleNus::drainTxBuffer() {
    if (!connected_ || !subscribed_ || !txChar_) return;

    // Copy one MTU-sized chunk without consuming it; consume only once notify() has
    // queued it, so a refused notification is retried on the next update() rather than
    // lost (as BleNus::drainTxBuffer on the nRF52840).
    uint8_t chunk[244];  // Max BLE ATT payload
    size_t chunkSize = 0;
    size_t tail;
    uint32_t gen;
    uint16_t conn;
    portENTER_CRITICAL(&s_txMux);
    const size_t avail = (txHead_ >= txTail_)
        ? (txHead_ - txTail_)
        : (TX_BUF_SIZE - txTail_ + txHead_);
    size_t want = min(avail, (size_t)mtu_);
    want = min(want, sizeof(chunk));
    tail = txTail_;
    for (; chunkSize < want; chunkSize++) {
        chunk[chunkSize] = txBuf_[tail];
        tail = (tail + 1) % TX_BUF_SIZE;
    }
    gen = txGen_;
    conn = connHandle_;
    portEXIT_CRITICAL(&s_txMux);
    if (chunkSize == 0) return;

    // With a connection handle and a value, NimBLE returns ble_gattc_notify_custom()'s
    // result; notify() with neither goes through ble_gatts_chr_updated(), which returns
    // nothing, so a failed send looked like success.
    if (!txChar_->notify(chunk, chunkSize, conn)) {
        notifyFailed_++;
        return;
    }

    portENTER_CRITICAL(&s_txMux);
    if (txGen_ == gen) txTail_ = tail;  // not cleared by a disconnect meanwhile
    portEXIT_CRITICAL(&s_txMux);
    for (size_t j = 0; j < chunkSize; j++) {
        if (chunk[j] == '\n') linesTx_++;
    }
}

void Esp32BleNus::printDiagnostics(Print& out) const {
    out.print(F("[BLE] NUS connected="));
    out.print(connected_ ? F("yes") : F("no"));
    out.print(F(" mtu="));
    out.print(mtu_);
    out.print(F(" rx="));
    out.print(linesRx_);
    out.print(F(" tx_pending="));
    size_t pending = (txHead_ >= txTail_)
        ? (txHead_ - txTail_)
        : (TX_BUF_SIZE - txTail_ + txHead_);
    out.print(pending);
    out.print(F(" cmd_dropped="));
    out.println(cmdDropped_);
    out.print(F("[BLE] subscribed="));
    out.print(subscribed_ ? F("yes") : F("no"));
    out.print(F(" lines_tx="));
    out.print(linesTx_);
    out.print(F(" tx_dropped="));
    out.print(txBytesDropped_);
    out.print(F(" notify_failed="));
    out.print(notifyFailed_);
    out.print(F(" rx_truncated_bytes="));
    out.println(rxTruncated_);
}
