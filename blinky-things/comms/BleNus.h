#pragma once
/**
 * BleNus — the Nordic UART Service (serial over BLE; the fleet server and the console
 * exchange the same line protocol as USB serial): the shared core core/comms/NusLink.h
 * (line assembly, the command queue to the loop task, the paced TX ring, drop counters and
 * event logs) over this platform's transport.
 *
 *   nRF52840: hal/nrf52840/BluefruitNus (Bluefruit on the SoftDevice; with DIS, the
 *             gossip-ACK scan response, and BleScanner / RecordStream beside it)
 *   ESP32-S3: hal/esp32s3/NimbleNus (NimBLE)
 *
 * A Print: SerialConsole tees its output into it (TeeStream's secondary). Lines received
 * run in update(), on the loop task, through setLineCallback().
 */

#include "../hal/Platform.h"
#ifdef BLINKY_PLATFORM_NRF52840
#include "../hal/nrf52840/BluefruitNus.h"
#elif defined(BLINKY_PLATFORM_ESP32S3)
#include "../hal/esp32s3/NimbleNus.h"
#endif

using BleNus = platform::Nus;
