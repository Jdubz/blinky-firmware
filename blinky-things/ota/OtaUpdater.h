#pragma once
/**
 * OtaUpdater — the platform's signed-OTA receiver, one protocol on both chips
 * (`ota status|manifest|chunk|commit|abort|selftest`, ota/OtaManifest.h, ota/OtaWire.h):
 *   nRF52840: ota/QspiOtaStaging.h  (stage in QSPI, the bootloader installs it)
 *   ESP32-S3: hal/esp32s3/EspOtaUpdater.h  (the other OTA app slot, ESP-IDF rollback)
 * A forward declaration for SerialConsole.h; SerialConsole.cpp includes both definitions
 * (each compiles only on its platform).
 */

#include "../hal/Platform.h"

#ifdef BLINKY_PLATFORM_NRF52840
class QspiOtaStaging;
using OtaUpdater = QspiOtaStaging;
#elif defined(BLINKY_PLATFORM_ESP32S3)
class EspOtaUpdater;
using OtaUpdater = EspOtaUpdater;
#endif
