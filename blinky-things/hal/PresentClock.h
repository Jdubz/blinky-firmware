#pragma once
#include "Platform.h"

// The selected platform's 60 fps hardware frame clock, as platform::PresentClock: the ESP32-S3's
// on a GPTimer, the nRF52840's on RTC2 (hal/<platform>/PresentClock.h). Both take the LED
// driver's present hook (StagedFrameStrip::presentFromIsr) and wake the loop to render each slot.
#ifdef BLINKY_PLATFORM_NRF52840
#include "nrf52840/PresentClock.h"
#elif defined(BLINKY_PLATFORM_ESP32S3)
#include "esp32s3/PresentClock.h"
#endif
