#include "ConfigBackend.h"

#ifdef BLINKY_PLATFORM_ESP32S3

#include <Preferences.h>
#include "../../config/ConfigStorage.h"
#include "../../inputs/SerialConsole.h"

namespace esp32s3 {

namespace {
Preferences prefs;
bool flashOk = false;
const char* NVS_NAMESPACE = "blinky";
const char* NVS_KEY       = "cfg";
}  // namespace

void ConfigBackend::begin() {
    bool nvsOk = prefs.begin(NVS_NAMESPACE, /*readOnly=*/false);
    flashOk = nvsOk;

    // Always print NVS diagnostics on ESP32 (not gated on log level)
    // to help diagnose persistence issues during early bring-up
    Serial.print(F("[NVS] begin="));
    Serial.print(nvsOk ? F("ok") : F("FAIL"));
    Serial.print(F(" storedBytes="));
    Serial.print(nvsOk ? (uint32_t)prefs.getBytesLength(NVS_KEY) : 0);
    Serial.print(F(" sizeof(ConfigData)="));
    Serial.println(sizeof(ConfigStorage::ConfigData));
}

bool ConfigBackend::ready() { return flashOk; }

size_t ConfigBackend::load(uint8_t* buf, size_t n) {
    if (!flashOk) return 0;
    if (prefs.getBytesLength(NVS_KEY) == 0) return 0;
    return prefs.getBytes(NVS_KEY, buf, n);
}

void ConfigBackend::reportLoaded(const char* deviceName, bool deviceValid) {
    Serial.print(F("[NVS] Loaded: magic=ok dev="));
    Serial.print(deviceName);
    Serial.print(F(" isValid="));
    Serial.println(deviceValid ? F("true") : F("false"));
}

void ConfigBackend::reportDefaults() {
    Serial.println(F("[NVS] loadFromFlash failed - using defaults"));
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
    return static_cast<int>(prefs.getBytes(NVS_KEY, buf, n));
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
