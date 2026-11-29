#pragma once
#include "../Platform.h"

#ifdef BLINKY_PLATFORM_NRF52840

/**
 * BluefruitNus — the nRF52840's NUS transport (Bluefruit on the S140 SoftDevice) under
 * core/comms/NusLink (line assembly, command queue, TX ring, drop counters, event logs).
 *
 * Here: the DIS + NUS GATT services, advertising with the gossip-ACK scan response, the
 * MTU exchange, the non-blocking notification (#189), and the `ble` NUS lines.
 * Coexists with BleScanner and RecordStream on the shared SoftDevice. The sketch calls
 * Bluefruit.begin(1, 0) (after configPrphBandwidth(BANDWIDTH_MAX)) before begin().
 */

#include <Arduino.h>
#include <bluefruit.h>
#include "../../core/comms/NusLink.h"

namespace nrf52840 {

class BluefruitNus : public NusLink<BluefruitNus> {
public:
    /// Register DIS + NUS services. Does NOT start advertising — call
    /// startAdvertising() after every other GATT service is registered, so
    /// the attribute table is complete before any central can connect.
    void begin();

    /// Start advertising (NUS UUID, name, gossip-ACK scan response).
    void startAdvertising();

    /// Re-encode the advertising payload with a new last-applied
    /// command_id (per BLE_FLEET_RELIABILITY_PLAN.md item #5 gossip
    /// ACK). The mfg-data block carries [company=0xFFFF][marker=0xA0
    /// ACK][cmd_id LE] and is embedded in the SCAN RESPONSE (not
    /// primary adv) to avoid disrupting NUS service discovery.
    ///
    /// Caller is expected to invoke this when ``BleScanner::
    /// getLastAcceptedCommandId()`` reports a value newer than the
    /// last advertised one. No-op if ``newId == lastAdvertisedCmdId_``.
    void setLastAckedCommandId(uint16_t newId);

    /// The link's usable ATT MTU, or 0 with no central connected: what the central
    /// negotiated, capped at the SoftDevice's configured ceiling (MAX_ATT_MTU).
    /// BLEConnection::getMtu() can report more than the SoftDevice uses: a Windows central
    /// asks for 527 and getMtu() said 527 (hat_v1, 2026-10-21). Reported in `ota status`
    /// so a web updater can size its BLE writes.
    uint16_t currentMtu() const;
    // configPrphBandwidth(BANDWIDTH_MAX) in setup(): the largest ATT MTU the
    // SoftDevice is configured for. Every notification is sized from this.
    static constexpr uint16_t MAX_ATT_MTU = 247;
    static_assert(MAX_ATT_MTU - 3 == MAX_CHUNK, "NusLink's chunk is the SoftDevice's largest notification");

    void printDiagnostics(Print& out) const;

    /// The BLE address, "AA:BB:CC:DD:EE:FF" (`json info` "ble").
    void printAddress(Print& out) const;

    // --- NusLink transport ---
    // 4 x 244 B per update at MTU 247 (4 x 20 B at the minimum): ~64 KB/s at a 66 Hz loop.
    static constexpr int kChunksPerUpdate = 4;
    // The loop task (write, drain) vs Bluefruit's callback task (connect, disconnect), on
    // one core: a scheduler hold, never interrupts off (the SoftDevice's timing).
    void txLock() { vTaskSuspendAll(); }
    void txUnlock() { xTaskResumeAll(); }
    bool txReady(uint16_t conn);
    uint16_t txPayload(uint16_t conn) const;
    bool txNotify(uint16_t conn, const uint8_t* data, uint16_t len);

private:
    static void onConnect(uint16_t conn_hdl);
    static void onDisconnect(uint16_t conn_hdl, uint8_t reason);
    static void onRxData(uint16_t conn_hdl);

    static BluefruitNus* instance_;

    // RX FIFO sized for MTU-247 writes. The SoftDevice ceiling is now MTU
    // 247 (configPrphBandwidth), so the fleet server writes commands in
    // 244-byte chunks (it chunks at MTU-3). A `device upload` config is ~550
    // bytes = 3 chunks; the default 256-byte FIFO overflows (bytes dropped,
    // JSON corrupted) if the deferred RX callback falls one chunk behind.
    static const uint16_t RX_FIFO_DEPTH = 1024;
    // BLEUart with its TX characteristic's value handle exposed (protected in BLEUart),
    // for txNotify.
    class Uart : public BLEUart {
    public:
        using BLEUart::BLEUart;
        uint16_t txValueHandle() { return _txd.handles().value_handle; }
    };
    Uart uart_{RX_FIFO_DEPTH};
    BLEDis dis_;

    // Last command_id we've encoded into the scan response. setLastAcked
    // CommandId() is a no-op when the new id matches this — saves the
    // (relatively expensive) Bluefruit ScanResponse.setData round-trip
    // when the main loop polls the scanner more often than commands
    // actually arrive.
    uint16_t lastAdvertisedCmdId_ = 0;
};

using Nus = BluefruitNus;

}  // namespace nrf52840

#endif  // BLINKY_PLATFORM_NRF52840
