#pragma once
/**
 * DeviceInfo — the `json info` reply: the shared core/diag/DeviceInfo.h over this
 * platform's facts (hal/nrf52840/InfoHal.h, hal/esp32s3/InfoHal.h). SerialConsole fills
 * DeviceInfo::Sources and calls DeviceInfo::printJson().
 */

#include "InfoHal.h"
#include "../core/diag/DeviceInfo.h"

using DeviceInfo = diag::DeviceInfo<platform::Info>;
