#pragma once
/**
 * MemTelemetry — stack and heap headroom for `json info` (#186, #187): the shared policy
 * core/diag/MemTelemetry.h over this platform's heap (hal/nrf52840/InfoHal.h: newlib's
 * mallinfo, on the loop task only; hal/esp32s3/InfoHal.h: the internal-RAM heap).
 *
 * Usage:
 *   setup():  MemTelemetry::captureLoopTask();   // first thing on the loop task
 *   loop():   MemTelemetry::sampleHeap();         // ~1 Hz
 *   json info: MemTelemetry::stackFreeBytes(task), MemTelemetry::heap()
 */

#include "InfoHal.h"
#include "../core/diag/MemTelemetry.h"

using MemTelemetry = diag::MemTelemetry<platform::Info>;
