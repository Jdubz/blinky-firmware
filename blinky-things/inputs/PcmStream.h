#pragma once
// `stream pcm`: the microphone's raw samples over USB, so the host harness can hear what the chip hears
// (docs/COUPLED_RHYTHM_PLAN_2026_12.md section 7, item 7d).
//
// A second reader on AdaptiveMic's sample ring: no memory of its own beyond an index, and the analysis's reader isn't
// touched. Whole blocks of BLOCK samples go out, one line each:
//   {"type":"PCM","i":<absolute index of the first sample>,"s":"<base64 of BLOCK little-endian int16>"}
// Nothing is lost silently: "i" counts samples since the mic started, so a gap in it is exactly what was lost. A line that
// doesn't fit the USB ring waits in the sample ring (128 ms); past that the oldest samples are skipped and counted.
//
// Host-testable: no Arduino types. The ring's writer is an ISR (or a higher-priority task), so a block is checked after the
// copy: if the writer reached it meanwhile, it is dropped, never sent torn.

#include <stddef.h>
#include <stdint.h>

class PcmStream {
public:
    static constexpr uint32_t BLOCK = 256;                                  // 16 ms at 16 kHz
    static constexpr size_t B64_LEN = ((BLOCK * 2 + 2) / 3) * 4;            // 684
    static constexpr size_t MAX_LINE = 34 + B64_LEN + 4;                    // with a 10-digit index and "}\r\n

    // Start (or restart) at the writer's position: nothing from before the command.
    void start(uint32_t writeIdx) { idx_ = writeIdx; }

    // Copy the next whole block into out. ring: RING samples (a power of two), slot = index & (RING - 1). writeIdx():
    // the writer's index, one past the newest sample. False: less than a block waiting. first: the block's index.
    template <uint32_t RING, typename WriteIdx>
    bool next(const volatile int16_t (&ring)[RING], WriteIdx writeIdx, int16_t out[BLOCK], uint32_t& first) {
        static_assert((RING & (RING - 1)) == 0 && RING >= 4 * BLOCK, "a power of two, with room to catch up");
        for (int attempt = 0; attempt < 2; attempt++) {
            const uint32_t behind = writeIdx() - idx_;
            if (behind > RING) skipTo(idx_ + behind - RING / 2);            // lapped: half a ring of margin
            if (writeIdx() - idx_ < BLOCK) return false;
            for (uint32_t k = 0; k < BLOCK; k++) out[k] = ring[(idx_ + k) & (RING - 1)];
            if (writeIdx() - idx_ <= RING) {
                first = idx_;
                idx_ += BLOCK;
                return true;
            }
        }
        return false;
    }

    uint32_t samplesLost() const { return lost_; }

    // Standard base64 (RFC 4648) of n bytes into out, which holds ((n + 2) / 3) * 4 characters and no terminator.
    static void base64(const uint8_t* in, size_t n, char* out) {
        for (size_t i = 0; i < n; i += 3) {
            const uint32_t have = n - i < 3 ? static_cast<uint32_t>(n - i) : 3u;
            const uint32_t v = (static_cast<uint32_t>(in[i]) << 16) | (have > 1 ? static_cast<uint32_t>(in[i + 1]) << 8 : 0u) |
                               (have > 2 ? in[i + 2] : 0u);
            *out++ = digit(v >> 18);
            *out++ = digit(v >> 12);
            *out++ = have > 1 ? digit(v >> 6) : '=';
            *out++ = have > 2 ? digit(v) : '=';
        }
    }

private:
    static char digit(uint32_t v) {
        v &= 63u;
        if (v < 26) return static_cast<char>('A' + v);
        if (v < 52) return static_cast<char>('a' + (v - 26));
        if (v < 62) return static_cast<char>('0' + (v - 52));
        return v == 62 ? '+' : '/';
    }
    void skipTo(uint32_t idx) {
        lost_ += idx - idx_;
        idx_ = idx;
    }

    uint32_t idx_ = 0;
    uint32_t lost_ = 0;
};
