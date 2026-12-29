// types/FiniteBits.h at the firmware core's flags too: built at -O1 and -Ofast (whose -ffinite-math-only folds isfinite()
// to true). The values come through a volatile, so the compiler can't work them out.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>

#include "types/FiniteBits.h"

static float fromBits(uint32_t b) {
    volatile uint32_t v = b;
    const uint32_t u = v;
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

int main() {
    struct Case { uint32_t bits; bool finite; const char* what; };
    const Case cases[] = {
        {0x00000000u, true, "0"},          {0x80000000u, true, "-0"},        {0x00000001u, true, "the smallest denormal"},
        {0x3F800000u, true, "1"},          {0x7F7FFFFFu, true, "FLT_MAX"},   {0xFF7FFFFFu, true, "-FLT_MAX"},
        {0x7F800000u, false, "+Inf"},      {0xFF800000u, false, "-Inf"},     {0x7FC00000u, false, "a quiet NaN"},
        {0x7F800001u, false, "a signalling NaN"}, {0xFFFFFFFFu, false, "a negative NaN"},
    };
    int bad = 0;
    for (const Case& c : cases) {
        if (finiteBits(fromBits(c.bits)) != c.finite) {
            std::printf("FAIL %s\n", c.what);
            bad++;
        }
    }
    // a NaN or Inf anywhere reaches a sum of magnitudes: what the spectral checks rely on
    for (uint32_t b : {0x7F800000u, 0x7FC00000u}) {
        float sum = 0.0f;
        for (int i = 0; i < 128; i++) sum += i == 40 ? fromBits(b) : fromBits(0x3F800000u);
        if (finiteBits(sum)) {
            std::printf("FAIL a sum over %08x is finite\n", b);
            bad++;
        }
    }
    if (bad) return 1;
    std::printf("PASS finiteBits\n");
    return 0;
}
