#include "BluefruitNus.h"

#ifdef BLINKY_PLATFORM_NRF52840

#include <stdio.h>
#include "../../inputs/SerialOut.h"  // BLINKY_SERIAL: run-time logs (#23)

namespace nrf52840 {

BluefruitNus* BluefruitNus::instance_ = nullptr;

void BluefruitNus::begin() {
    instance_ = this;

    // Bluefruit.begin(1, 0) must already have been called by main sketch.
    // Bluefruit.setName() and setTxPower() are also set by main sketch.

    // Device Information Service
    dis_.setManufacturer("Blinky Time");
    dis_.setModel("nRF52840");
    dis_.begin();

    // Nordic UART Service
    uart_.begin();
    uart_.setRxCallback(onRxData);

    // Peripheral connection callbacks
    Bluefruit.Periph.setConnectCallback(onConnect);
    Bluefruit.Periph.setDisconnectCallback(onDisconnect);

    // Advertising is started separately (startAdvertising) once the sketch
    // has registered all services.
    BLINKY_SERIAL.println(F("[BLE] NUS peripheral started"));
}

void BluefruitNus::startAdvertising() {
    Bluefruit.Advertising.addFlags(BLE_GAP_ADV_FLAGS_LE_ONLY_GENERAL_DISC_MODE);
    Bluefruit.Advertising.addTxPower();
    Bluefruit.Advertising.addService(uart_);
    Bluefruit.ScanResponse.addName();

    // Initial gossip-ACK manufacturer data block in the scan response
    // (BLE_FLEET_RELIABILITY_PLAN.md item #5). Encodes the last accepted
    // COMMAND_V2 command_id so a scanning server can detect lagged
    // devices and re-broadcast the missed command. Format (5 bytes):
    //   [company_id LE = 0xFFFF (2B)] [marker = 0xA0 ACK (1B)]
    //   [command_id LE (2B)]
    //
    // Placed in scan response (not primary adv) because the primary
    // adv is near-full with flags + tx-power + NUS UUID; the scan
    // response has the 24-char device name (~26 bytes) plus comfortable
    // headroom. Server-side scanner must use active scanning to read
    // it (already the case for fleet discovery).
    //
    // Initial command_id = 0 (no command yet applied; matches the
    // broadcaster's starting state). setLastAckedCommandId() updates
    // this block when a new COMMAND_V2 is dispatched.
    uint8_t ackData[5] = {0xFF, 0xFF, 0xA0, 0x00, 0x00};
    Bluefruit.ScanResponse.addManufacturerData(ackData, sizeof(ackData));

    // Auto-restart advertising when disconnected
    Bluefruit.Advertising.restartOnDisconnect(true);
    // Fast: 20ms (32 * 0.625), Slow: 152.5ms (244 * 0.625)
    Bluefruit.Advertising.setInterval(32, 244);
    Bluefruit.Advertising.setFastTimeout(30);  // 30s in fast mode
    Bluefruit.Advertising.start(0);            // Advertise forever
}

void BluefruitNus::setLastAckedCommandId(uint16_t newId) {
    if (newId == lastAdvertisedCmdId_) {
        return;  // No change — skip the expensive scan-response rebuild.
    }
    lastAdvertisedCmdId_ = newId;

    // Rebuild the scan response payload. Bluefruit's ScanResponse data
    // is mutable: clearData() drops the cached AD blob, addName() +
    // addManufacturerData() rebuild it, and the next advertising
    // emission picks up the new bytes. We do NOT stop/restart the
    // primary adv — only the scan response is rebuilt, so connected
    // NUS clients are unaffected.
    //
    // IMPORTANT: the rebuild list below MUST stay in sync with
    // startAdvertising()'s ScanResponse contents. clearData() drops
    // EVERY AD structure in the scan response; anything added in
    // startAdvertising() that isn't re-added here will be silently
    // missing from subsequent ad cycles. Today the scan response has
    // just two entries (Name + ACK manufacturer data); if more are
    // added in startAdvertising(), mirror them here.
    uint8_t ackData[5] = {0xFF, 0xFF, 0xA0,
                          static_cast<uint8_t>(newId & 0xFF),
                          static_cast<uint8_t>((newId >> 8) & 0xFF)};
    Bluefruit.ScanResponse.clearData();
    Bluefruit.ScanResponse.addName();
    Bluefruit.ScanResponse.addManufacturerData(ackData, sizeof(ackData));
}

uint16_t BluefruitNus::currentMtu() const {
    if (!isConnected()) return 0;
    BLEConnection* conn = Bluefruit.Connection(connHandle());
    if (!conn) return 0;
    const uint16_t mtu = conn->getMtu();
    return mtu < MAX_ATT_MTU ? mtu : MAX_ATT_MTU;
}

// --- NusLink transport ---

bool BluefruitNus::txReady(uint16_t conn) {
    return Bluefruit.Connection(conn) != nullptr && uart_.notifyEnabled(conn);
}

// Capped at the SoftDevice's ceiling (#173): getMtu() reported 527 for a Windows central,
// and copying 524 bytes into a 244-byte chunk smashed the stack and reset the device on any
// reply longer than ~244 B.
uint16_t BluefruitNus::txPayload(uint16_t conn) const {
    (void)conn;
    const uint16_t mtu = currentMtu();
    return mtu >= 23 ? static_cast<uint16_t>(mtu - 3) : 20;
}

// --- Non-blocking notify (#189) ---
//
// BLEConnection keeps its HVN-buffer semaphore private and offers only getHvnPacket(),
// which waits up to BLE_GENERIC_TIMEOUT (100 ms). Called from the loop task while the
// record sender (another task) fills the same HVN queue, that wait stalled the loop. The
// explicit-instantiation rule (access is not checked on the template arguments of an
// explicit instantiation, C++11 [temp.explicit]/12) yields a pointer to that member, so the
// loop can take a buffer without waiting and send exactly as notify() does. If Bluefruit
// renames the member this fails to compile rather than misbehave.
namespace {
struct HvnSem {
    typedef SemaphoreHandle_t BLEConnection::*type;
    friend type hvnSemMember(HvnSem);
};
template <typename Tag, typename Tag::type Member>
struct ExposeMember {
    friend typename Tag::type hvnSemMember(Tag) { return Member; }
};
template struct ExposeMember<HvnSem, &BLEConnection::_hvn_sem>;
}  // namespace

// One notification on the NUS TX characteristic, or false at once when no HVN buffer is
// free: NusLink keeps the bytes and the next update() retries (counted as notify_failed,
// which this platform's `ble` lines don't print: a full HVN queue is its normal pacing).
bool BluefruitNus::txNotify(uint16_t conn, const uint8_t* data, uint16_t len) {
    BLEConnection* c = Bluefruit.Connection(conn);
    if (!c) return false;
    SemaphoreHandle_t sem = c->*hvnSemMember(HvnSem());
    if (xSemaphoreTake(sem, 0) != pdTRUE) return false;  // queue full: next update() retries
    uint16_t sent = len;
    ble_gatts_hvx_params_t hvx = {};
    hvx.handle = uart_.txValueHandle();
    hvx.type = BLE_GATT_HVX_NOTIFICATION;
    hvx.offset = 0;
    hvx.p_len = &sent;
    hvx.p_data = data;
    if (sd_ble_gatts_hvx(conn, &hvx) != NRF_SUCCESS) {
        xSemaphoreGive(sem);  // nothing queued: the buffer's completion will never come
        return false;
    }
    // Queued: Bluefruit gives the buffer back on BLE_GATTS_EVT_HVN_TX_COMPLETE, as for
    // notify(). A notification is sent whole or not at all at len <= MTU - 3.
    return sent == len;
}

// --- Bluefruit callbacks (its callback task) ---

void BluefruitNus::onConnect(uint16_t conn_hdl) {
    if (!instance_) return;
    instance_->linkUp(conn_hdl);

    // Request maximum MTU for better throughput (default is 23, max is 247).
    // Only effective because setup() calls configPrphBandwidth(BANDWIDTH_MAX)
    // before Bluefruit.begin() — otherwise the SoftDevice ceiling is 23.
    // (2M PHY + Data Length Extension are requested only when a record
    // session starts — RecordStream::start — so the fleet server's link
    // keeps its existing PHY/data-length behaviour.)
    BLEConnection* conn = Bluefruit.Connection(conn_hdl);
    if (conn) {
        conn->requestMtuExchange(MAX_ATT_MTU);
    }
}

void BluefruitNus::onDisconnect(uint16_t conn_hdl, uint8_t reason) {
    (void)conn_hdl;
    if (!instance_) return;
    instance_->linkDown(reason);
}

void BluefruitNus::onRxData(uint16_t conn_hdl) {
    (void)conn_hdl;
    if (!instance_) return;
    while (instance_->uart_.available()) {
        const uint8_t c = static_cast<uint8_t>(instance_->uart_.read());
        instance_->rxBytes(&c, 1);
    }
}

void BluefruitNus::printAddress(Print& out) const {
    uint8_t mac[6];
    Bluefruit.getAddr(mac);
    char bleBuf[18];
    snprintf(bleBuf, sizeof(bleBuf), "%02X:%02X:%02X:%02X:%02X:%02X",
             mac[5], mac[4], mac[3], mac[2], mac[1], mac[0]);
    out.print(bleBuf);
}

void BluefruitNus::printDiagnostics(Print& out) const {
    // Connection state
    out.print(F("[BLE] NUS: "));
    if (isConnected()) {
        out.println(F("connected"));
        BLEConnection* conn = Bluefruit.Connection(connHandle());
        if (conn) {
            out.print(F("[BLE]   MTU="));
            out.print(conn->getMtu());
            out.print(F(" PHY="));
            out.print(conn->getPHY());
            out.print(F(" DLE="));
            out.print(conn->getDataLength());
            out.print(F(" interval="));
            out.print(conn->getConnectionInterval() * 1.25f, 2);
            out.print(F("ms RSSI="));
            out.print(conn->getRssi());
            out.println(F("dBm"));
        }
        out.print(F("[BLE]   tx_dropped="));
        out.println(txDropped());
        out.print(F("[BLE]   conn_uptime="));
        out.print((millis() - linkUpMs()) / 1000);
        out.println(F("s"));
    } else {
        out.println(F("disconnected"));
    }

    // Advertising state
    out.print(F("[BLE] advertising="));
    out.println(Bluefruit.Advertising.isRunning() ? F("yes") : F("no"));

    // BLE address (for direct connection from ble_dfu.py)
    out.print(F("[BLE] addr="));
    uint8_t mac[6];
    Bluefruit.getAddr(mac);
    for (int i = 5; i >= 0; i--) {
        if (mac[i] < 0x10) out.print('0');
        out.print(mac[i], HEX);
        if (i > 0) out.print(':');
    }
    out.println();

    // TX power
    out.print(F("[BLE] tx_power="));
    out.print(Bluefruit.getTxPower());
    out.println(F("dBm"));

    // Peer count
    out.print(F("[BLE] connections="));
    out.println(Bluefruit.connected());

    // DFU service status
    out.println(F("[BLE] services: NUS DFU DIS"));

    // TX buffer utilization
    out.print(F("[BLE] tx_buf="));
    out.print(txPending());
    out.print(F("/"));
    out.println(TX_BUF_SIZE);

    out.print(F("[BLE] lines_rx="));
    out.print(linesRx());
    out.print(F(" lines_tx="));
    out.print(linesTx());
    out.print(F(" cmd_dropped="));
    out.println(cmdDropped());
}

}  // namespace nrf52840

#endif  // BLINKY_PLATFORM_NRF52840
