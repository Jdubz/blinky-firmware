#pragma once
#include <stdint.h>
#include <string.h>

/**
 * finiteBits(x): false for NaN and +-Inf, read from the bits.
 *
 * Never isfinite() / isnan() in firmware: the nRF52840 core builds with -Ofast, whose -ffinite-math-only turns
 * isfinite(x) into `return true` (seen in the core's compiler output, 2026-12-28), so a check written with it works on
 * the host and isn't there on the chip. tests/unit/test_finite_bits.cpp runs this at -O1 and -Ofast;
 * tools/check_isfinite.sh refuses the others.
 */
inline bool finiteBits(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return (bits & 0x7F800000u) != 0x7F800000u;
}
