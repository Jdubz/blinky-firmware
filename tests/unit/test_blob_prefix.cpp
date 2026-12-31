// The S3's settings record read by a firmware with a longer, equal or shorter one (hal/esp32s3/BlobPrefix.h).
//   g++ -std=c++17 -O1 -Iblinky-things tests/unit/test_blob_prefix.cpp -o build/test_blob_prefix && build/test_blob_prefix
// BLOB_PREFIX_MUTANT 1 (the read before 2026-12-31) must fail.
#include <cstdio>
#include <vector>

#include "hal/esp32s3/BlobPrefix.h"

static int failures = 0;
#define CHECK(c, ...) do { if (!(c)) { failures++; std::printf("FAIL " __VA_ARGS__); std::printf("\n"); } } while (0)

struct FakePrefs {   // Preferences' rule: a blob longer than the buffer reads as nothing
    std::vector<uint8_t> blob;
    size_t getBytesLength(const char*) const { return blob.size(); }
    size_t getBytes(const char*, void* buf, size_t max) const {
        if (blob.empty() || blob.size() > max) return 0;
        memcpy(buf, blob.data(), blob.size());
        return blob.size();
    }
};

static void reads(size_t stored, size_t asked, size_t want) {
    FakePrefs p;
    for (size_t i = 0; i < stored; i++) p.blob.push_back(static_cast<uint8_t>(i * 7 + 1));
    std::vector<uint8_t> buf(asked + 4, 0xEE);
    const size_t got = esp32s3::readBlobPrefix(p, "cfg", buf.data(), asked);
    CHECK(got == want, "stored %zu, asked %zu: read %zu, want %zu", stored, asked, got, want);
    for (size_t i = 0; i < buf.size(); i++) {
        const uint8_t w = i < want ? static_cast<uint8_t>(i * 7 + 1) : 0xEE;
        if (buf[i] != w) { CHECK(false, "stored %zu, asked %zu: byte %zu is %u, want %u", stored, asked, i, buf[i], w); break; }
    }
}

int main() {
    reads(428, 388, 388);     // the record got shorter: its first bytes, the device config among them
    reads(388, 388, 388);
    reads(388, 428, 388);     // it grew: what there is
    reads(0, 388, 0);
    reads(esp32s3::BLOB_MAX, 388, 388);
    reads(esp32s3::BLOB_MAX + 1, 388, 0);
    std::printf(failures ? "blob_prefix: %d failure(s)\n" : "blob_prefix: all checks passed\n", failures);
    return failures ? 1 : 0;
}
