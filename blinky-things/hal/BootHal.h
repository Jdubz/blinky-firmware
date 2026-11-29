#pragma once
#include "Platform.h"

// The selected platform's boot hardware, as platform::BootRegs, Watchdog, ResetReason,
// CrashCounter and CrashRecovery (core/boot/ documents what each provides).
#ifdef BLINKY_PLATFORM_NRF52840
#include "nrf52840/BootHal.h"
#elif defined(BLINKY_PLATFORM_ESP32S3)
#include "esp32s3/BootHal.h"
#endif
