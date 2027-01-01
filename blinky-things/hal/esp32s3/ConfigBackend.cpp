#include "ConfigBackend.h"

#ifdef BLINKY_PLATFORM_ESP32S3

#include <Preferences.h>
#include <nvs.h>
#include "BlobPrefix.h"
#include "../../config/ConfigStorage.h"
#include "../../inputs/SerialConsole.h"

namespace esp32s3 {

namespace {
Preferences prefs;
bool flashOk = false;
const char* NVS_NAMESPACE = "blinky";
const char* NVS_KEY       = "cfg";

// The Wi-Fi credentials the removed command server stored (#106, WifiManager's NVS
// namespace). Nothing reads them since; erase them so no SSID or password stays in flash.
// One look per boot, read-only: a chip without them (every one after the first boot of
// this firmware) writes nothing and logs nothing.
const char* STALE_WIFI_NAMESPACE = "blinky_wifi";

void eraseStaleWifiCredentials() {
    nvs_iterator_t it = nullptr;
    if (nvs_entry_find(NVS_DEFAULT_PART_NAME, STALE_WIFI_NAMESPACE, NVS_TYPE_ANY, &it) != ESP_OK) {
        return;  // ESP_ERR_NVS_NOT_FOUND: nothing stored
    }
    unsigned keys = 0;
    esp_err_t next = ESP_OK;
    while (next == ESP_OK) {
        keys++;
        next = nvs_entry_next(&it);
    }
    nvs_release_iterator(it);
    nvs_handle_t h;
    esp_err_t err = nvs_open(STALE_WIFI_NAMESPACE, NVS_READWRITE, &h);
    if (err == ESP_OK) {
        err = nvs_erase_all(h);
        if (err == ESP_OK) err = nvs_commit(h);
        nvs_close(h);
    }
    if (err == ESP_OK) {
        BLINKY_SERIAL.print(F("[NVS] erased "));
        BLINKY_SERIAL.print(keys);
        BLINKY_SERIAL.println(F(" stale Wi-Fi credential key(s) (blinky_wifi, unused since #106)"));
    } else {
        BLINKY_SERIAL.print(F("[FALLBACK] NVS: stale Wi-Fi credentials (blinky_wifi) not erased, err="));
        BLINKY_SERIAL.println(static_cast<int>(err));
    }
}
}  // namespace

void ConfigBackend::begin() {
    eraseStaleWifiCredentials();
    bool nvsOk = prefs.begin(NVS_NAMESPACE, /*readOnly=*/false);
    flashOk = nvsOk;

    // Always print NVS diagnostics on ESP32 (not gated on log level)
    // to help diagnose persistence issues during early bring-up
    BLINKY_SERIAL.print(F("[NVS] begin="));
    BLINKY_SERIAL.print(nvsOk ? F("ok") : F("FAIL"));
    BLINKY_SERIAL.print(F(" storedBytes="));
    BLINKY_SERIAL.print(nvsOk ? (uint32_t)prefs.getBytesLength(NVS_KEY) : 0);
    BLINKY_SERIAL.print(F(" sizeof(ConfigData)="));
    BLINKY_SERIAL.println(sizeof(ConfigStorage::ConfigData));
}

bool ConfigBackend::ready() { return flashOk; }

size_t ConfigBackend::load(uint8_t* buf, size_t n) {
    if (!flashOk) return 0;
    const size_t len = prefs.getBytesLength(NVS_KEY);
    const size_t got = readBlobPrefix(prefs, NVS_KEY, buf, n);
    if (len > 0 && got == 0) {
        BLINKY_SERIAL.print(F("[ERROR] NVS: the stored config can't be read, bytes="));
        BLINKY_SERIAL.println(static_cast<uint32_t>(len));
    }
    return got;
}

void ConfigBackend::reportLoaded(const char* deviceName, bool deviceValid) {
    BLINKY_SERIAL.print(F("[NVS] Loaded: magic=ok dev="));
    BLINKY_SERIAL.print(deviceName);
    BLINKY_SERIAL.print(F(" isValid="));
    BLINKY_SERIAL.println(deviceValid ? F("true") : F("false"));
}

void ConfigBackend::reportDefaults() {
    BLINKY_SERIAL.println(F("[NVS] loadFromFlash failed - using defaults"));
}

bool ConfigBackend::write(const uint8_t* d, size_t n) {
    const size_t bytesWritten = prefs.putBytes(NVS_KEY, d, n);
    if (bytesWritten != n) {
        SerialConsole::logError(F("Config write failed"));
        return false;
    }
    SerialConsole::logDebug(F("Config saved to NVS"));
    return true;
}

int ConfigBackend::readCopy(int i, uint8_t* buf, size_t n) {
    (void)i;
    memset(buf, 0, n);
    return static_cast<int>(readBlobPrefix(prefs, NVS_KEY, buf, n));
}

void ConfigBackend::printStatus(Print& out) {
    out.println(F("storage: this platform's default (no settings journal)"));
}

void ConfigBackend::end() {
    // Closes the NVS Preferences handle. Only `reboot` calls this, after flushPendingSave():
    // watchdog resets, faults and other uncontrolled restarts skip it, and lose a write the
    // writer task hadn't reached yet.
    prefs.end();
    flashOk = false;
}

}  // namespace esp32s3

#endif  // BLINKY_PLATFORM_ESP32S3
