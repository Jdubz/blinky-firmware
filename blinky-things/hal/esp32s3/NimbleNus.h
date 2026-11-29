#pragma once
#include "../Platform.h"

#ifdef BLINKY_PLATFORM_ESP32S3

/**
 * NimbleNus — the ESP32-S3's NUS transport (NimBLE-Arduino 2.x) under core/comms/NusLink
 * (line assembly, command queue, TX ring, drop counters, event logs), the counterpart of
 * hal/nrf52840/BluefruitNus.
 *
 * Here: the NUS GATT service and advertising under the sketch's name, the MTU and the
 * central's TX subscription, the notification, and the `ble` NUS lines. The NimBLE host
 * task only sets state and counters (NusLink logs from the loop task).
 *
 * NUS UUIDs:
 *   Service: 6E400001-B5A3-F393-E0A9-E50E24DCCA9E
 *   RX:      6E400002 (central writes commands here)
 *   TX:      6E400003 (device notifies responses here)
 */

#include <Arduino.h>
#include <NimBLEDevice.h>
#include "../../core/comms/NusLink.h"

namespace esp32s3 {

class NimbleNus : public NusLink<NimbleNus> {
public:
    // NusLink's buffers are written before they are read (a global, so zeroed anyway).
    // cppcheck-suppress uninitDerivedMemberVar
    NimbleNus() : txMux_(portMUX_INITIALIZER_UNLOCKED) {}

    /// Initialize NUS server and start advertising under `name` (the nRF52840's
    /// "Blinky-<deviceId>-<sn2>" / "Blinky-<sn4>" scheme, built by the sketch).
    void begin(const char* name);

    /// The link's ATT MTU, or 0 with no central connected (`ota status`).
    uint16_t currentMtu() const { return isConnected() ? static_cast<uint16_t>(mtu_ + 3) : 0; }

    void printDiagnostics(Print& out) const;

    /// The BLE address, as NimBLE formats it (`json info` "ble").
    void printAddress(Print& out) const { out.print(NimBLEDevice::getAddress().toString().c_str()); }

    // --- NusLink transport ---
    static constexpr int kChunksPerUpdate = 1;
    // The loop task (write, drain) vs the NimBLE host task (connect, disconnect), which
    // runs on the other core: a spinlock.
    void txLock() { portENTER_CRITICAL(&txMux_); }
    void txUnlock() { portEXIT_CRITICAL(&txMux_); }
    bool txReady(uint16_t conn) const { (void)conn; return subscribed_ && txChar_ != nullptr; }
    uint16_t txPayload(uint16_t conn) const { (void)conn; return mtu_; }
    bool txNotify(uint16_t conn, const uint8_t* data, uint16_t len);

    // --- NimBLE callbacks (host task) ---
    void onConnect(uint16_t connHandle);
    void onDisconnect(int reason);
    void onMtu(uint16_t mtu) { mtu_ = static_cast<uint16_t>(mtu - 3); }  // ATT overhead
    void onSubscribe(uint16_t subValue) { subscribed_ = (subValue & 0x0001) != 0; }
    void onRxData(const uint8_t* data, size_t len) { rxBytes(data, len); }

private:
    NimBLEServer* server_ = nullptr;
    NimBLECharacteristic* txChar_ = nullptr;  // Notify (device → central)
    NimBLECharacteristic* rxChar_ = nullptr;  // Write (central → device)
    portMUX_TYPE txMux_;

    volatile bool subscribed_ = false;        // central enabled TX notifications
    volatile uint16_t mtu_ = 20;              // notification payload: ATT MTU - 3
};

using Nus = NimbleNus;

}  // namespace esp32s3

#endif  // BLINKY_PLATFORM_ESP32S3
