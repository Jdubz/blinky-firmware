// `stream pcm` (blinky-things/inputs/PcmStream.h): the mic's raw samples leave whole, in order, and every loss shows in
// the index. The ring's writer is simulated; a torn block is provoked by advancing it from inside the reader's own reads.
//   g++ -std=c++17 -Wall -Wextra -Werror -O1 -fsanitize=undefined,address -Iblinky-things tests/unit/test_pcm_stream.cpp
#include "inputs/PcmStream.h"

#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

static constexpr uint32_t RING = 2048, B = PcmStream::BLOCK;
static int16_t sampleAt(uint32_t i) { return static_cast<int16_t>((i * 2654435761u) >> 16); }

struct Mic {
    volatile int16_t ring[RING] = {};
    uint32_t w;
    explicit Mic(uint32_t start) : w(start) {}
    void write(uint32_t n) { for (uint32_t k = 0; k < n; k++, w++) ring[w & (RING - 1)] = sampleAt(w); }
};

static std::string b64(const std::string& s) {
    std::string o((s.size() + 2) / 3 * 4, '?');
    PcmStream::base64(reinterpret_cast<const uint8_t*>(s.data()), s.size(), &o[0]);
    return o;
}

int main() {
    // RFC 4648 section 10, and the two characters past the digits
    CHECK(b64("") == "" && b64("f") == "Zg==" && b64("fo") == "Zm8=" && b64("foo") == "Zm9v");
    CHECK(b64("foob") == "Zm9vYg==" && b64("fooba") == "Zm9vYmE=" && b64("foobar") == "Zm9vYmFy");
    CHECK(b64("\xfb\xff\xbf") == "+/+/");
    CHECK(PcmStream::B64_LEN == 684 && PcmStream::MAX_LINE <= 768);
    CHECK(std::strlen("{\"type\":\"PCM\",\"i\":4294967295,\"b\":\"") + PcmStream::B64_LEN + std::strlen("\"}\r\n") <=
          PcmStream::MAX_LINE);

    // Random block sizes, across the index's wrap at 2^32: every sample once, in order, nothing from before the start
    for (uint32_t start : {0u, 12345u, 0xFFFFF000u}) {
        Mic m(start);
        m.write(700);
        PcmStream s;
        s.start(m.w);
        const uint32_t from = m.w;
        std::mt19937 rng(start + 1);
        uint32_t expect = from, first = 0;
        int16_t out[B];
        for (int step = 0; step < 4000; step++) {
            m.write(rng() % 600);
            while (s.next(m.ring, [&] { return m.w; }, out, first)) {
                CHECK(first == expect);
                for (uint32_t k = 0; k < B; k++) if (out[k] != sampleAt(first + k)) { CHECK(!"sample"); break; }
                expect = first + B;
            }
            CHECK(m.w - expect < B);
        }
        CHECK(s.samplesLost() == 0);
    }

    // A full ring waiting is still whole; one sample more and the oldest are skipped, counted, and the index shows it
    for (uint32_t extra : {0u, 1u, 5000u}) {
        Mic m(0);
        PcmStream s;
        s.start(0);
        m.write(RING + extra);
        int16_t out[B];
        uint32_t first = 99;
        CHECK(s.next(m.ring, [&] { return m.w; }, out, first));
        CHECK(first == (extra ? RING + extra - RING / 2 : 0u) && s.samplesLost() == first);
        for (uint32_t k = 0; k < B; k++) if (out[k] != sampleAt(first + k)) { CHECK(!"sample"); break; }
    }

    // The writer laps the reader in the middle of the copy: the block is never sent torn
    {
        Mic m(0);
        PcmStream s;
        s.start(0);
        m.write(RING);
        int calls = 0;
        int16_t out[B];
        uint32_t first = 0;
        CHECK(s.next(m.ring, [&] { if (++calls == 3) m.write(100); return m.w; }, out, first));
        for (uint32_t k = 0; k < B; k++) if (out[k] != sampleAt(first + k)) { CHECK(!"torn"); break; }
        CHECK(s.samplesLost() == first && first > 0);
    }
    std::printf(fails ? "%d FAILED\n" : "all PcmStream checks passed\n", fails);
    return fails ? 1 : 0;
}
