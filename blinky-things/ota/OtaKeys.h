#pragma once
/**
 * Public keys the app trusts for signed QSPI OTA (ota/OtaManifest.h).
 *
 * RELEASE key: the private half is the secret BLINKY_RELEASE_SIGNING_KEY of
 * the GitHub environment `release-signing` (master only), plus the
 * maintainer's offline backup. sign-release.yml signs a release with it only
 * after its bench gate passes (tools/release_promote.py); candidates are never
 * signed.
 * Rotating it means shipping, signed with the OLD key, a firmware that
 * carries the new public key here.
 *
 * BENCH key: for testing the update path on a test device with a local
 * `scripts/build.sh --dev --ota-bench-key` build, without ever signing a
 * dev build with the release key. The private half lives only on the
 * bench machine, the test box (~/.blinky/ota-bench-key.pem; regenerated
 * 2026-11-29, the old private half was lost). A build with the bench key
 * must carry a `-dev-` version, so it can never be released.
 */

#include <stdint.h>

#include "../types/Version.h"

namespace ota {

#ifdef BLINKY_OTA_BENCH_KEY
namespace detail {
constexpr bool hasDevTag(const char* s) {
    return *s != '\0' &&
           ((s[0] == '-' && s[1] == 'd' && s[2] == 'e' && s[3] == 'v' && s[4] == '-') ||
            hasDevTag(s + 1));
}
}  // namespace detail
static_assert(detail::hasDevTag(FIRMWARE_VERSION),
              "BLINKY_OTA_BENCH_KEY is only allowed in -dev- builds (scripts/build.sh --dev)");

// 00e74a43c45f21b1665769c9bfe0d18b4107d88fd8c99dbe3b42919cfe6dc31f
static const uint8_t TRUSTED_PUBKEY[32] = {
    0x00, 0xe7, 0x4a, 0x43, 0xc4, 0x5f, 0x21, 0xb1, 0x66, 0x57, 0x69, 0xc9, 0xbf, 0xe0, 0xd1, 0x8b,
    0x41, 0x07, 0xd8, 0x8f, 0xd8, 0xc9, 0x9d, 0xbe, 0x3b, 0x42, 0x91, 0x9c, 0xfe, 0x6d, 0xc3, 0x1f,
};
static const char* const TRUSTED_KEY_NAME = "bench";
#else
// fd0e5a17fdd37cd7baaf7cddef5201679e07183bb4480625164b8d6cbc8301ab
static const uint8_t TRUSTED_PUBKEY[32] = {
    0xfd, 0x0e, 0x5a, 0x17, 0xfd, 0xd3, 0x7c, 0xd7, 0xba, 0xaf, 0x7c, 0xdd, 0xef, 0x52, 0x01, 0x67,
    0x9e, 0x07, 0x18, 0x3b, 0xb4, 0x48, 0x06, 0x25, 0x16, 0x4b, 0x8d, 0x6c, 0xbc, 0x83, 0x01, 0xab,
};
static const char* const TRUSTED_KEY_NAME = "release";
#endif

}  // namespace ota
