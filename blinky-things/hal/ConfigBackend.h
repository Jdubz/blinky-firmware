#pragma once
#include "Platform.h"

// The selected platform's settings storage, as platform::ConfigBackend (nRF52840: the
// settings journal + /config.bin; ESP32-S3: NVS). hal/<platform>/ConfigBackend.h documents
// what it provides; core/storage/ConfigStore.h and ConfigStorage use it.
#ifdef BLINKY_PLATFORM_NRF52840
#include "nrf52840/ConfigBackend.h"
#elif defined(BLINKY_PLATFORM_ESP32S3)
#include "esp32s3/ConfigBackend.h"
#endif
