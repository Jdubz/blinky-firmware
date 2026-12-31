// The one log of drum events (blinky-things/audio/DrumEvents.h) against a plain list of the same events: random kicks,
// rejections, high-band and snare events, single frames and jumps, every reader's every question, over the ring's
// wraps and the 32-bit clock's. Then known answers at its edges.
#include <cstdio>
#include <random>
#include <vector>

#include "audio/DrumEvents.h"

static int failures = 0;
#define CHECK(cond, ...)                                      \
    do {                                                      \
        if (!(cond)) {                                        \
            failures++;                                       \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);  \
            std::printf(__VA_ARGS__);                         \
            std::printf("\n");                                \
        }                                                     \
    } while (0)

struct Ev { uint32_t f; DrumEvents::Kind k; };

static bool held(const std::vector<Ev>& all, DrumEvents::Kind k, uint32_t f, uint32_t last) {
    if ((int32_t)(last - f) < 0 || last - f >= (uint32_t)DrumEvents::SPAN) return false;
    for (const Ev& e : all) if (e.f == f && e.k == k) return true;
    return false;
}

static void testAgainstAList() {
    std::mt19937 rng(3);
    int asked = 0, wrong = 0;
    for (uint32_t start : {0u, 777u, 0xFFFFFC00u}) {
        for (int density : {1, 6, 40}) {   // events per 100 frames, a kind
            DrumEvents d;
            std::vector<Ev> all;
            uint32_t f = start;
            for (int step = 0; step < 4000; step++) {
                d.onFrame(f);
                for (int k = 0; k < DrumEvents::KINDS; k++) {
                    if ((int)(rng() % 100) >= density) continue;
                    const uint32_t at = f - rng() % 5;   // decided up to 4 frames late
                    if ((int32_t)(at - start) < 0) continue;
                    d.add((DrumEvents::Kind)k, at);
                    all.push_back({at, (DrumEvents::Kind)k});
                }
                if (step % 97 == 0) {
                    const uint32_t from = f - rng() % (step % 2 ? 300 : 4000);   // up to four spans back: a cycle read late
                    const DrumEvents::Reader r(d, from);
                    for (int i = 0; i < 60; i++) {
                        const int32_t rel = (int32_t)(f - from) + (int32_t)(rng() % 1500) - 1200, last = rel + (int32_t)(rng() % 400);
                        const uint32_t x = from + (uint32_t)rel;
                        const auto kick = [&](uint32_t q) { return held(all, DrumEvents::KICK, q, f); };
                        const auto rej = [&](uint32_t q) { return held(all, DrumEvents::REJECTED, q, f); };
                        const auto high = [&](uint32_t q) { return held(all, DrumEvents::HIGH_BAND, q, f); };
                        int32_t want[3] = {DrumEvents::NONE, DrumEvents::NONE, DrumEvents::NONE};
                        for (int32_t q = last; q >= rel; q--) {
                            const uint32_t y = from + (uint32_t)q;
                            if (kick(y)) want[0] = q;
                            if (kick(y) && !rej(y)) want[1] = q;
                            if (kick(y) || high(y)) want[2] = q;
                        }
                        asked++;
                        bool ok = r.kept(rel) == (kick(x) && !rej(x)) &&
                                  r.has(DrumEvents::SNARE, rel) == held(all, DrumEvents::SNARE, x, f);
                        for (int w = 0; w < 3; w++) ok = ok && r.next((DrumEvents::Want)w, rel, last) == want[w];
                        wrong += !ok;
                    }
                    std::vector<Ev> keep;
                    for (const Ev& e : all) if (f - e.f < 2u * DrumEvents::SPAN) keep.push_back(e);
                    all.swap(keep);
                }
                f += rng() % 400 == 0 ? (step % 2 ? 40u : 5000u) : 1u;
            }
        }
    }
    CHECK(asked > 20000 && wrong == 0, "%d of %d answers differ from the list's", wrong, asked);
}

static void testEdges() {
    DrumEvents d;
    CHECK(!d.heard() && DrumEvents::Reader(d, 0).next(DrumEvents::KICKS, -2000, 2000) == DrumEvents::NONE, "nothing heard");
    d.add(DrumEvents::KICK, 0);
    d.onFrame(10);
    CHECK(d.first() == 10 && !DrumEvents::Reader(d, 10).has(DrumEvents::KICK, -10), "an event before the first frame is dropped");
    d.add(DrumEvents::KICK, 10);
    d.add(DrumEvents::KICK, 11);   // not heard yet: dropped, so it can't appear a span later
    for (uint32_t f = 11; f <= 10 + DrumEvents::SPAN - 1; f++) d.onFrame(f);
    CHECK(DrumEvents::Reader(d, d.last()).next(DrumEvents::KICKS, -5000, 0) == 1 - DrumEvents::SPAN, "held for SPAN frames");
    d.onFrame(10 + DrumEvents::SPAN);
    CHECK(DrumEvents::Reader(d, d.last()).next(DrumEvents::KICKS, -5000, 0) == DrumEvents::NONE, "and gone after");
    DrumEvents j;
    j.onFrame(5), j.add(DrumEvents::KICK, 5), j.onFrame(5 + 3 * DrumEvents::SPAN);
    CHECK(!DrumEvents::Reader(j, j.last()).has(DrumEvents::KICK, 0) && j.first() == 5, "a jump of whole spans leaves nothing");
    DrumEvents a;   // a frame past the log, in range of its bytes
    a.onFrame(100), a.add(DrumEvents::HIGH_BAND, 101);
    a.onFrame(100 + 1);
    CHECK(!DrumEvents::Reader(a, 101).has(DrumEvents::HIGH_BAND, 0), "an event ahead of the clock isn't taken");
    DrumEvents o;
    for (uint32_t f = 0; f < 2000; f++) o.onFrame(f);
    o.add(DrumEvents::KICK, 1999 - DrumEvents::SPAN);   // its slot is the newest frame's
    CHECK(!DrumEvents::Reader(o, 1999).has(DrumEvents::KICK, 0), "an event older than the log isn't taken");
}

int main() {
    testAgainstAList();
    testEdges();
    CHECK(sizeof(DrumEvents) <= 556, "DrumEvents %zu B", sizeof(DrumEvents));
    if (failures) return 1;
    std::printf("test_drum_events: all passed (%zu B)\n", sizeof(DrumEvents));
    return 0;
}
