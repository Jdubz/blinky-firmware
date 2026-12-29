// config/SettingsRegistry: `set` stores a value in range, bounds included, and refuses everything else, keeping the old
// value. It never moves a value to the nearest bound.
#include <cstdio>
#include <cstring>

#include "config/SettingsRegistry.h"

static int g_bad = 0;
#define CHECK(c, what) do { if (!(c)) { std::printf("FAIL %s\n", what); g_bad++; } } while (0)

static bool g_changed = false;
static void changed() { g_changed = true; }

int main() {
    static SettingsRegistry r;
    uint8_t u8 = 5;
    uint16_t u16 = 300;
    float f = 0.5f;
    bool b = false;
    r.registerUint8("u8", &u8, "t", "", 1, 16, changed);
    r.registerUint16("u16", &u16, "t", "", 100, 1000);
    r.registerFloat("f", &f, "t", "", -1.0f, 2.0f);
    r.registerBool("b", &b, "t", "");

    r.handleCommand("set u8 16");
    CHECK(u8 == 16 && g_changed, "the upper bound is in range");
    r.handleCommand("set u8 1");
    CHECK(u8 == 1, "the lower bound is in range");
    g_changed = false;
    for (const char* v : {"set u8 17", "set u8 0", "set u8 -1", "set u8 257", "set u8 99999999", "set u8 x"}) {
        r.handleCommand(v);
        CHECK(u8 == 1 && !g_changed, v);
    }
    r.handleCommand("set u16 1000");
    CHECK(u16 == 1000, "a two-byte value");
    r.handleCommand("set u16 65637");   // 101 in its low 16 bits
    CHECK(u16 == 1000, "a value past 16 bits is refused, not truncated");

    r.handleCommand("set f 2.0");
    CHECK(f == 2.0f, "a float's upper bound");
    for (const char* v : {"set f 2.01", "set f -1.5", "set f nan", "set f inf", "set f 1e30", "set f x"}) {
        r.handleCommand(v);
        CHECK(f == 2.0f, v);
    }
    Serial.text.clear();
    r.handleCommand("set u8 17");
    CHECK(Serial.text.find("[ERROR] out of range, not applied") != std::string::npos, "the refusal is said");
    r.handleCommand("set b on");
    CHECK(b, "a bool");
    r.handleCommand("set b 2");
    CHECK(b, "not a bool: refused");

    if (g_bad) return 1;
    std::printf("PASS SettingsRegistry\n");
    return 0;
}
