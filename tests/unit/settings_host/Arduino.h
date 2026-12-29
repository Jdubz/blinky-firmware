#pragma once

/**
 * The Arduino surface that config/SettingsRegistry.cpp uses, for tests/unit/test_settings_registry.cpp only (first on
 * its include path). Print collects what was printed, so the test can read the replies.
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <strings.h>

#include <string>

class __FlashStringHelper;
#define F(s) reinterpret_cast<const __FlashStringHelper*>(s)

class Print {
public:
    std::string text;
    void print(const char* s) { text += s; }
    void print(const __FlashStringHelper* s) { text += reinterpret_cast<const char*>(s); }
    void print(char c) { text += c; }
    void print(double v, int digits = 2) {
        char b[64];
        snprintf(b, sizeof b, "%.*f", digits, v);
        text += b;
    }
    void print(int v) { text += std::to_string(v); }
    void print(unsigned v) { text += std::to_string(v); }
    void print(long v) { text += std::to_string(v); }
    void print(unsigned long v) { text += std::to_string(v); }
    explicit operator bool() const { return true; }
    void println() { text += '\n'; }
    template <typename T> void println(T v) { print(v); println(); }
    template <typename T> void println(T v, int digits) { print(v, digits); println(); }
};

inline Print Serial;
inline uint32_t millis() { return 0; }
