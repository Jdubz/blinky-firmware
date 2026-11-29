#pragma once
#include "Platform.h"

// The selected platform's facts for core/diag/ (MemTelemetry, DeviceInfo), as
// platform::Info (hal/<platform>/InfoHal.h documents what it provides).
#ifdef BLINKY_PLATFORM_NRF52840
#include "nrf52840/InfoHal.h"
#elif defined(BLINKY_PLATFORM_ESP32S3)
#include "esp32s3/InfoHal.h"
#endif
