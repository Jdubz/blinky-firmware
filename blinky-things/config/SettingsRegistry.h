#pragma once

#include <Arduino.h>
#include <string.h>

/**
 * SettingsRegistry - Unified settings management for serial console
 *
 * Provides a registration-based system for exposing tunable parameters.
 * Register a setting once, and it automatically gets:
 * - Serial command handling (set <name> <value>)
 * - Value display (get <name>, show, show <category>)
 * - Help text generation
 * - Optional bounds checking
 * - Optional change callbacks
 *
 * Usage:
 *   SettingsRegistry settings;
 *   settings.begin();
 *   settings.registerFloat("cooling", &fireParams.baseCooling, "fire", "Base cooling rate", 0, 255);
 *   settings.registerFloat("sparkchance", &fireParams.sparkChance, "fire", "Spark probability", 0, 1);
 *
 *   // In loop:
 *   if (settings.handleCommand(cmd)) { ... }
 */

// Maximum number of settings (adjust based on needs)
// Current usage: ~120 settings (fire, water, lightning, effect, audio, agc, rhythm, cbss, bayesian, spectral)
// v64 removed ~35 params (PF, forward filter, HMM, multi-agent, template/subbeat)
// v67 removed ~24 params (BandFlux, ensemble fusion, band weights, ODF modes)
#define MAX_SETTINGS 192
static_assert(MAX_SETTINGS <= 255, "MAX_SETTINGS exceeds uint8_t range of numSettings_");

// Setting value types
enum class SettingType : uint8_t {
    UINT8,
    INT8,
    UINT16,
    UINT32,
    FLOAT,
    BOOL
};

// Callback type for when a setting changes
typedef void (*SettingCallback)();

// Setting definition
struct Setting {
    const char* name;           // Command name (e.g., "cooling")
    const char* category;       // Category for grouping (e.g., "fire", "audio")
    const char* description;    // Help text
    SettingType type;
    void* valuePtr;             // Pointer to the actual value
    float minVal;               // Minimum allowed value
    float maxVal;               // Maximum allowed value
    SettingCallback onChange;   // Optional callback when value changes
    bool persistent;            // Whether to include in save/load
    bool listenerOwned;         // The audio listener owns the value (set by registerSetting)
};

// How the registry reaches values the audio listener owns (core/audio/SettingsMailbox): a
// write is applied at the listener's frame boundary, and a display shows a write still
// waiting there. bytes is the value's size (1, 2 or 4); bits holds it in its low bytes.
struct ListenerSettingsPort {
    bool (*write)(void* ptr, uint8_t bytes, uint32_t bits);  // false: not accepted (mailbox full)
    bool (*peek)(const void* ptr, uint8_t bytes, uint32_t& bits);
};

class SettingsRegistry {
public:
    SettingsRegistry();

    void begin();

    // Registration methods - return true if successful
    bool registerUint8(const char* name, uint8_t* value, const char* category,
                       const char* desc, uint8_t minVal = 0, uint8_t maxVal = 255,
                       SettingCallback onChange = nullptr, bool persistent = true);

    bool registerInt8(const char* name, int8_t* value, const char* category,
                      const char* desc, int8_t minVal = -128, int8_t maxVal = 127,
                      SettingCallback onChange = nullptr, bool persistent = true);

    bool registerUint16(const char* name, uint16_t* value, const char* category,
                        const char* desc, uint16_t minVal = 0, uint16_t maxVal = 65535,
                        SettingCallback onChange = nullptr, bool persistent = true);

    bool registerUint32(const char* name, uint32_t* value, const char* category,
                        const char* desc, uint32_t minVal = 0, uint32_t maxVal = 0xFFFFFFFF,
                        SettingCallback onChange = nullptr, bool persistent = true);

    bool registerFloat(const char* name, float* value, const char* category,
                       const char* desc, float minVal = 0.0f, float maxVal = 1.0f,
                       SettingCallback onChange = nullptr, bool persistent = true);

    bool registerBool(const char* name, bool* value, const char* category,
                      const char* desc, SettingCallback onChange = nullptr,
                      bool persistent = true);

    // Command handling - returns true if command was handled
    bool handleCommand(const char* cmd);

    // Display methods
    void printAll();                           // Print all settings
    void printCategory(const char* category);  // Print settings in category
    void printHelp();                          // Print help with all commands
    void printValue(const char* name);         // Print single value
    void printSettingsJson();                  // Print all settings as JSON (for UI)
    void printSettingsCategoryJson(const char* category);  // Print category settings as JSON

    // Type name helper (for JSON output)
    static const char* typeString(SettingType t);

    // Output stream (defaults to Serial, can be set to tee for BLE NUS)
    void setOutput(Print* out) { out_ = out ? out : &Serial; }

    // Settings registered between these two are the audio listener's: their writes go through
    // the port (set first; registering one without it is an error).
    void setListenerPort(const ListenerSettingsPort* port) { listenerPort_ = port; }
    void beginListenerOwned();
    void endListenerOwned() { listenerOwnedNext_ = false; }

    // Utility
    Setting* findSetting(const char* name);
    uint8_t getSettingCount() const { return numSettings_; }
    const Setting* getSetting(uint8_t index) const;

    // Category enumeration
    void printCategories();

private:
    Setting settings_[MAX_SETTINGS];
    uint8_t numSettings_;
    Print* out_ = &Serial;
    const ListenerSettingsPort* listenerPort_ = nullptr;
    bool listenerOwnedNext_ = false;

    bool registerSetting(const Setting& setting);
    enum class SetResult : uint8_t { Ok, Invalid, Refused };
    SetResult setValue(Setting* s, const char* valueStr);
    // The value's size, its current bits (a listener-owned setting's pending write first), and
    // storing new bits (through the listener's mailbox when it owns the value).
    static uint8_t valueBytes(SettingType t);
    uint32_t currentBits(const Setting& s) const;
    template <typename T> T current(const Setting& s) const {
        const uint32_t bits = currentBits(s);
        T v;
        memcpy(&v, &bits, sizeof(T));
        return v;
    }
    bool storeBits(const Setting& s, uint32_t bits);
    void printSettingValue(const Setting& s);
    void printSettingHelp(const Setting& s);
    void printSettingJson(const Setting& s);  // Helper for JSON output (DRY)

    // Parse helpers
    static bool parseFloat(const char* str, float& out);
    static bool parseInt(const char* str, int32_t& out);
    static bool parseUint32(const char* str, uint32_t& out);
    static bool parseBool(const char* str, bool& out);
};
