#include "../Platform.h"

#ifdef BLINKY_PLATFORM_ESP32S3

/**
 * ESP-IDF app rollback for signed OTA (docs/ESP32S3_OTA.md). Arduino-ESP32's initArduino()
 * confirms a pending-verify image before setup() unless this weak hook returns true; then a
 * crash, hang or power loss in the new image's first minute would not roll it back. Return
 * true: hal/esp32s3/BootHal.h BootRegs::confirmApp() confirms it at markStable() (60 s).
 *
 * Compiled through BlinkyImplementations.h (the Arduino build skips subfolders otherwise).
 * initArduino() calls it on every boot when the core is built with app rollback, so
 * rollbackDeferred says both that this override is linked and that the core's rollback path
 * is on; `ota status` reports it as "rollback".
 */
namespace esp32s3 {
bool rollbackDeferred = false;
}

extern "C" bool verifyRollbackLater() {
    esp32s3::rollbackDeferred = true;
    return true;
}

#endif  // BLINKY_PLATFORM_ESP32S3
