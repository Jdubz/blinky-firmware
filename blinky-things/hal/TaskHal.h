#pragma once
#include "Platform.h"

// The selected platform's task mapping for core/rt/Tasks.h, as platform::TaskHal
// (hal/<platform>/TaskHal.h documents what it provides). Included only through Tasks.h.
#ifdef BLINKY_PLATFORM_NRF52840
#include "nrf52840/TaskHal.h"
#elif defined(BLINKY_PLATFORM_ESP32S3)
#include "esp32s3/TaskHal.h"
#endif
