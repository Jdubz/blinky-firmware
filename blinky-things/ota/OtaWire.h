#pragma once
/**
 * OtaWire: the signed-OTA line protocol's encodings, shared by every platform's receiver
 * (ota/QspiOtaStaging.h on the nRF52840, hal/esp32s3/EspOtaUpdater.h on the ESP32-S3):
 *   ota chunk <offset> <crc16 hex> <base64>
 * Pure C++ with no Arduino dependencies. The hosts (blinky-console's otaManifest.ts /
 * otaClient.ts, blinky-server) compute the same CRC.
 */

#include <stddef.h>
#include <stdint.h>

namespace ota {

/**
 * CRC-16/CCITT, initial value 0xFFFF (polynomial embedded in the byte-swap algorithm). On
 * the nRF52840 it must also match the bootloader's crc16_compute() exactly: the staging
 * header carries it.
 */
inline uint16_t crc16(const uint8_t* data, uint32_t size, uint16_t initial = 0xFFFF) {
    uint16_t crc = initial;
    for (uint32_t i = 0; i < size; i++) {
        crc = (uint8_t)(crc >> 8) | (crc << 8);
        crc ^= data[i];
        crc ^= (uint8_t)(crc & 0xFF) >> 4;
        crc ^= (crc << 8) << 4;
        crc ^= ((crc & 0xFF) << 4) << 1;
    }
    return crc;
}

/**
 * Minimal base64 decoder. Returns decoded length, or -1 on error.
 */
inline int base64Decode(const char* in, size_t inLen, uint8_t* out, size_t outMax) {
    size_t o = 0;
    uint32_t accum = 0;
    int bits = 0;

    for (size_t i = 0; i < inLen; i++) {
        char c = in[i];
        uint8_t val;
        if (c >= 'A' && c <= 'Z')      val = c - 'A';
        else if (c >= 'a' && c <= 'z')  val = c - 'a' + 26;
        else if (c >= '0' && c <= '9')  val = c - '0' + 52;
        else if (c == '+')              val = 62;
        else if (c == '/')              val = 63;
        else if (c == '=')              break;  // Padding
        else                            continue;  // Skip whitespace/invalid

        accum = (accum << 6) | val;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (o >= outMax) return -1;
            out[o++] = (uint8_t)(accum >> bits);
            accum &= (1 << bits) - 1;
        }
    }
    return (int)o;
}

}  // namespace ota
