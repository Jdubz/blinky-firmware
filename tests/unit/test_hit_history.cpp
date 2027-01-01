// The recent hits' one list (blinky-things/audio/HitHistory.h): known answers. Each must-fail mutant (HH_MUTANT 1-5) must fail
// them. Built for both chips' sizes: .github/workflows/pr-validation.yml.
#include <cmath>
#include <cstdio>
#include <initializer_list>

#include "../../blinky-things/audio/HitHistory.h"

static int failures = 0;
#define CHECK(c, ...) do { if (!(c)) { failures++; std::printf("FAIL %d: ", __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static void push(HitHistory& h, uint32_t f, float p, float low = 0.0f) {
#ifdef BLINKY_PLATFORM_ESP32S3
    h.push(f, p, low, -1.0f);
#else
    (void)low, h.push(f, p);
#endif
}

int main() {
    const uint32_t KEEP = HitHistory::KEEP, CAP = HitHistory::CAP;
    for (uint32_t start : {0u, 4294967200u}) {   // and across the frame clock's wrap
        HitHistory h;
        push(h, start, 0.5f);
        CHECK(h.size() == 0, "no frame heard yet: nothing to place");
        for (uint32_t f = 0; f <= 100; f++) h.onFrame(start + f);
        push(h, start + 98, 0.5f);
        push(h, start + 97, 0.9f);    // before the newest: ignored
        push(h, start + 98, 0.9f);    // at it: ignored
        push(h, start + 101, 0.9f);   // not heard yet
        push(h, start + 99, 1.5f);
        push(h, start + 100, -0.2f);
        CHECK(h.size() == 3 && h.frameOf(0) == start + 98 && h.frameOf(2) == start + 100 && h.age(0) == 2, "frame order: %d held", h.size());
        CHECK(h.p8(0) == 128 && h.p8(1) == 255 && h.p8(2) == 0, "p in 1/255, rounded and clamped: %d %d %d", h.p8(0), h.p8(1), h.p8(2));
        CHECK(std::fabs(h.p(0) - 0.5f) < 1e-5f && h.p(1) == 1.0f && h.p(2) == 0.0f, "p: %g %g %g", h.p(0), h.p(1), h.p(2));
    }
    // every step of 1/255 comes back as itself
    HitHistory steps;
    bool same = true;
    for (uint32_t k = 0; k < 256; k++) {
        steps.onFrame(k);
        push(steps, k, static_cast<float>(k) / 255.0f);
        same = same && steps.p8(steps.size() - 1) == k;
    }
    CHECK(same, "1/255 steps kept");
    // full: the oldest leaves, counted
    HitHistory full;
    for (uint32_t f = 0; f < CAP + 40; f++) full.onFrame(f), push(full, f, 0.5f, static_cast<float>(f));
    CHECK(full.size() == static_cast<int>(CAP) && full.dropped() == 40 && full.frameOf(0) == 40 && full.frameOf(full.size() - 1) == CAP + 39,
          "full: %d held, %u dropped, oldest %u", full.size(), full.dropped(), full.frameOf(0));
    CHECK(full.total() == CAP + 40 && full.knownAt(full.total()) == full.size() && full.knownAt(50) == 10 && full.knownAt(39) == 0, "known at an earlier count: %d", full.knownAt(50));
#ifdef BLINKY_PLATFORM_ESP32S3
    CHECK(full.low(0) == 40.0f && full.strength(0) == -1.0f, "the nudge's two");
#endif
    // gone KEEP frames after its own, and after a jump past it (also one whose low 16 bits look recent)
    HitHistory aged;
    for (uint32_t f = 0; f < 10; f++) aged.onFrame(f), push(aged, f, 0.5f);
    for (uint32_t f = 10; f < 9 + KEEP; f++) aged.onFrame(f);
    const int before = aged.size();
    aged.onFrame(9 + KEEP);
    CHECK(before == 1 && aged.size() == 0, "aged out: %d then %d", before, aged.size());
    HitHistory jump;
    jump.onFrame(0), push(jump, 0, 0.5f), jump.onFrame(65546);
    CHECK(jump.size() == 0, "a jump: %d held", jump.size());
    if (failures) return std::printf("%d failed\n", failures), 1;
    std::printf("hit_history: all checks passed (%d hits, %d frames, %zu B)\n", HitHistory::CAP, HitHistory::KEEP, sizeof(HitHistory));
    return 0;
}
