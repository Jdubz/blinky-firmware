/**
 * Device config JSON unit tests (config/DeviceConfigJson.h) - native C++ against the
 * pinned ArduinoJson, no Arduino.
 *
 * The generator button is gone, but older tools and stored registry JSON still carry
 * `buttonPin`: such a config must still upload, byte for byte as if the key weren't there
 * (so DeviceConfigLoader::validate sees the same record), whatever the pin, colliding
 * with ledPin included. StoredDeviceConfig's flash layout is unchanged: its size and
 * offsets are static_asserts in config/StoredDeviceConfig.h, so this file only compiles
 * while they hold; the old buttonPin byte (offset 123) is now reserved and written 0.
 */
#include <ArduinoJson.h>

#include <cstdio>
#include <cstring>
#include <string>

#include "config/DeviceConfigJson.h"

static int g_total = 0;
static int g_failed = 0;
#define CHECK(cond)                                                     \
    do {                                                                \
        g_total++;                                                      \
        if (!(cond)) {                                                  \
            g_failed++;                                                 \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                               \
    } while (0)

// A registry-style config (big_bucket's shape: 14x8 matrix on D0, native RGB) with
// `extra` spliced in before the closing brace.
static std::string configJson(const char* extra) {
    std::string s =
        "{\"deviceId\":\"big_bucket\",\"deviceName\":\"Big Bucket\","
        "\"ledWidth\":14,\"ledHeight\":8,\"ledPin\":0,\"brightness\":120,\"ledType\":6,"
        "\"orientation\":0,\"layoutType\":0,\"battery\":true,"
        "\"upVectorX\":0.0,\"upVectorY\":0.0,\"upVectorZ\":1.0,\"rotationDegrees\":0.0,"
        "\"invertZ\":true,\"swapXY\":false,\"invertX\":false,\"invertY\":false,"
        "\"baudRate\":115200,\"initTimeoutMs\":3000,\"sampleRate\":16000,\"bufferSize\":32";
    s += extra;
    s += "}";
    return s;
}

static bool parse(const std::string& json, StoredDeviceConfig& out) {
    JsonDocument doc;
    if (deserializeJson(doc, json)) return false;
    out = DeviceConfigJson::parse(doc.as<JsonVariantConst>());
    return true;
}

static uint8_t byteAt(const StoredDeviceConfig& c, size_t offset) {
    return reinterpret_cast<const uint8_t*>(&c)[offset];
}

static void testFieldsParse() {
    StoredDeviceConfig c;
    CHECK(parse(configJson(""), c));
    CHECK(std::strcmp(c.deviceId, "big_bucket") == 0);
    CHECK(std::strcmp(c.deviceName, "Big Bucket") == 0);
    CHECK(c.ledWidth == 14 && c.ledHeight == 8);
    CHECK(c.ledPin == 0 && c.ledPin2 == 0);
    CHECK(c.brightness == 120);
    CHECK(c.ledType == 6);
    CHECK(c.battery);
    CHECK(c.invertZ && !c.swapXY);
    CHECK(c.initTimeoutMs == 3000);
    CHECK(c.isValid);
    CHECK(c._reserved_button == 0);
}

static void testButtonPinIgnored() {
    StoredDeviceConfig without;
    CHECK(parse(configJson(""), without));
    // 1 = big_bucket's old D1 button; 0 = "no button"; 47/48 = the old upper bounds;
    // 255 = out of range (the old validator refused it); null.
    const char* extras[] = {
        ",\"buttonPin\":1",  ",\"buttonPin\":0",   ",\"buttonPin\":47",
        ",\"buttonPin\":48", ",\"buttonPin\":255", ",\"buttonPin\":null",
    };
    for (const char* extra : extras) {
        StoredDeviceConfig with;
        CHECK(parse(configJson(extra), with));
        CHECK(std::memcmp(&with, &without, sizeof(StoredDeviceConfig)) == 0);
        CHECK(byteAt(with, offsetof(StoredDeviceConfig, _reserved_button)) == 0);
    }
    // Key first rather than last: order doesn't matter either.
    StoredDeviceConfig first;
    CHECK(parse("{\"buttonPin\":1," + configJson("").substr(1), first));
    CHECK(std::memcmp(&first, &without, sizeof(StoredDeviceConfig)) == 0);
    // A pin equal to ledPin (the old validator refused the collision).
    StoredDeviceConfig led5, led5Button5;
    CHECK(parse("{\"deviceId\":\"t\",\"ledWidth\":8,\"ledPin\":5}", led5));
    CHECK(parse("{\"deviceId\":\"t\",\"ledWidth\":8,\"ledPin\":5,\"buttonPin\":5}", led5Button5));
    CHECK(led5.ledPin == 5);
    CHECK(std::memcmp(&led5, &led5Button5, sizeof(StoredDeviceConfig)) == 0);
}

static void testLayout() {
    // The same numbers as the header's static_asserts, here so a failure names them.
    CHECK(sizeof(StoredDeviceConfig) == 132);
    CHECK(offsetof(StoredDeviceConfig, ledPin2) == 122);
    CHECK(offsetof(StoredDeviceConfig, _reserved_button) == 123);
    CHECK(offsetof(StoredDeviceConfig, battery) == 124);
    CHECK(offsetof(StoredDeviceConfig, reserved) == 125);
    // Every reserved byte is written 0 by an upload.
    StoredDeviceConfig c;
    CHECK(parse(configJson(",\"buttonPin\":1"), c));
    for (size_t i = 0; i < sizeof(c.reserved); i++) CHECK(c.reserved[i] == 0);
}

int main() {
    testFieldsParse();
    testButtonPinIgnored();
    testLayout();
    std::printf("%d/%d checks passed\n", g_total - g_failed, g_total);
    return g_failed == 0 ? 0 : 1;
}
