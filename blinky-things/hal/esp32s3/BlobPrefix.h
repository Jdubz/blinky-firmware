#pragma once
// The first bytes of a blob in NVS, whatever its length. Preferences::getBytes() returns nothing when the blob is longer
// than the buffer, and a firmware whose settings record got shorter reads one like that: until 2026-12-31 the S3 then lost
// the whole record, the device's LED layout included, although ConfigStorage keeps that part across versions. So the blob
// is read whole and its first `n` bytes kept.
//
// Prefs: Arduino-ESP32's Preferences, or a fake with its rule (tests/unit/test_blob_prefix.cpp).

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifndef BLOB_PREFIX_MUTANT
#define BLOB_PREFIX_MUTANT 0   // 1 (the test's): getBytes() straight into the short buffer
#endif

namespace esp32s3 {

static constexpr size_t BLOB_MAX = 1024;   // the longest record read (the largest so far: about 450 bytes)

// The bytes copied to buf: the blob's length or n, the shorter; 0 with no blob, one past BLOB_MAX, or a failed read.
template <class Prefs>
size_t readBlobPrefix(Prefs& prefs, const char* key, uint8_t* buf, size_t n) {
    const size_t len = prefs.getBytesLength(key);
    if (len == 0 || len > BLOB_MAX) return 0;
    if (len <= n || BLOB_PREFIX_MUTANT == 1) return prefs.getBytes(key, buf, n);
    uint8_t whole[BLOB_MAX];
    if (prefs.getBytes(key, whole, sizeof(whole)) != len) return 0;
    memcpy(buf, whole, n);
    return n;
}

}  // namespace esp32s3
