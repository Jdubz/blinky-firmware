#include "NimbleNus.h"

#ifdef BLINKY_PLATFORM_ESP32S3

#include "../../inputs/SerialOut.h"  // BLINKY_SERIAL (#23)

namespace esp32s3 {

// NUS UUIDs (as the nRF52840's BLEUart)
#define NUS_SERVICE_UUID "6E400001-B5A3-F393-E0A9-E50E24DCCA9E"
#define NUS_RX_UUID      "6E400002-B5A3-F393-E0A9-E50E24DCCA9E"
#define NUS_TX_UUID      "6E400003-B5A3-F393-E0A9-E50E24DCCA9E"

namespace {
NimbleNus* s_instance = nullptr;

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
        if (s_instance) s_instance->onMtu(mtu);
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

NusServerCallbacks serverCb;
NusRxCallbacks rxCb;
NusTxCallbacks txCb;
}  // namespace

void NimbleNus::begin(const char* name) {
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

void NimbleNus::onConnect(uint16_t connHandle) {
    subscribed_ = false;  // the central subscribes after connecting
    linkUp(connHandle);
}

void NimbleNus::onDisconnect(int reason) {
    subscribed_ = false;
    linkDown(reason);
}

// With a connection handle and a value, NimBLE returns ble_gattc_notify_custom()'s result;
// notify() with neither goes through ble_gatts_chr_updated(), which returns nothing, so a
// failed send looked like success.
bool NimbleNus::txNotify(uint16_t conn, const uint8_t* data, uint16_t len) {
    return txChar_->notify(data, len, conn);
}

void NimbleNus::printDiagnostics(Print& out) const {
    out.print(F("[BLE] NUS connected="));
    out.print(isConnected() ? F("yes") : F("no"));
    out.print(F(" mtu="));
    out.print(mtu_);
    out.print(F(" rx="));
    out.print(linesRx());
    out.print(F(" tx_pending="));
    out.print(txPending());
    out.print(F(" cmd_dropped="));
    out.println(cmdDropped());
    out.print(F("[BLE] subscribed="));
    out.print(subscribed_ ? F("yes") : F("no"));
    out.print(F(" lines_tx="));
    out.print(linesTx());
    out.print(F(" tx_dropped="));
    out.print(txDropped());
    out.print(F(" notify_failed="));
    out.print(notifyFailed());
    out.print(F(" rx_truncated_bytes="));
    out.println(rxTruncated());
}

}  // namespace esp32s3

#endif  // BLINKY_PLATFORM_ESP32S3
