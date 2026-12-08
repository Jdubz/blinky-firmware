#pragma once
#include "Platform.h"

// The selected platform's fault capture, as platform::FaultCapture (takeAtBoot(), last():
// core/boot/FaultRecord.h). The nRF52840 captures its HardFaults (hal/nrf52840/FaultCapture.h);
// the ESP32-S3's panics are kept by ESP-IDF's core dump instead (the `crash` command,
// inputs/SerialConsole.cpp), so json info lastFault is always null there.
#ifdef BLINKY_PLATFORM_NRF52840
#include "nrf52840/FaultCapture.h"
#elif defined(BLINKY_PLATFORM_ESP32S3)
#include "../core/boot/FaultRecord.h"
namespace esp32s3 {
struct FaultCapture {
    static bool takeAtBoot() { return false; }
    static const FaultRecord* last() { return nullptr; }
};
}  // namespace esp32s3
#else
#error "hal/FaultCapture.h: no platform selected (hal/Platform.h)"
#endif
