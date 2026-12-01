/**
 * AudioBus and SettingsMailbox unit tests (blinky-things/core/audio/) — native C++.
 *
 * The listener/renderer handoff of the dual-core ESP32-S3 (docs/NEXTGEN_ESP32S3_PLAN.md,
 * "Architecture"; bench gate 4) on the host, deterministic cases first, then two threads:
 *
 *   AudioBus<false>   a direct reference to the source AudioControl.
 *   AudioBus<true>    organic mode before the first frame and past 200 ms; one onset per
 *                     draw, never doubled; skipped sequence numbers merged at the maximum
 *                     strength (also past the 8-entry ring, and across the 32-bit wrap); a
 *                     writer stalled mid-publish leaves the last frame, then organic mode;
 *                     phase and pulse carried forward between frames; and, threaded, a
 *                     writer and a reader on different clocks: every read consistent (no torn
 *                     frame), every onset accounted for exactly once.
 *   SettingsMailbox   inline writes and calls at once; concurrent writes applied by drain(),
 *                     peek() showing a pending write, a full ring refused, calls run at the
 *                     consumer in order behind earlier writes, and a call that times out is
 *                     withdrawn and never runs late.
 *
 * Compile and run (CI: pr-validation.yml, "Tracker Harness"):
 *   g++ -std=c++17 -O1 -g -fsanitize=undefined,address -pthread -DBLINKY_HOST_HARNESS \
 *     -DARDUINO_ARCH_NRF52 -DBLINKY_PLATFORM_NRF52840 -Iblinky-simulator/include -Iblinky-things \
 *     tests/unit/test_audio_bus.cpp -o build/test_audio_bus && build/test_audio_bus
 *   Not under ThreadSanitizer: it doesn't model std::atomic_thread_fence (GCC refuses it);
 *   every shared access is atomic, so there is no data race for it to find.
 */
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "core/audio/AudioBus.h"
#include "core/audio/SettingsMailbox.h"

static int g_failed = 0;
#define EXPECT(cond, ...) do { if (!(cond)) { g_failed++; std::printf("  FAIL %s:%d ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

using Bus = AudioBus<true>;

static AudioFrame frame(uint32_t publishMs, uint32_t seq, const std::vector<float>& ring = {}) {
    AudioFrame f = {};
    f.control.energy = 0.5f;
    f.control.level = 0.4f;
    f.control.pulse = 0.8f;
    f.control.phase = 0.25f;
    f.control.beatCount = 7;
    f.control.plpPulse = 0.6f;
    f.control.rhythmStrength = 0.9f;
    f.control.onsetDensity = 3.0f;
    f.publishMs = publishMs;
    f.onsetSeq = seq;
    for (size_t i = 0; i < ring.size() && i < (size_t)AudioFrame::kOnsetRing; i++) f.onsetStrength[i] = ring[i];
    f.periodFrames = 31.0f;
    f.pulseDecayMs = 150.0f;
    return f;
}

static void testInline() {
    std::printf("inline bus\n");
    AudioControl c;
    c.energy = 0.3f;
    AudioBus<false> bus;
    bus.attach(c);
    EXPECT(&bus.read(123) == &c, "inline read must be the source itself");
}

static void testOrganicBeforeFirstFrame() {
    std::printf("organic before the first frame\n");
    Bus bus;
    const AudioControl& a = bus.read(1000);
    EXPECT(bus.stats().stale, "no frame yet: stale");
    EXPECT(a.onset == 0.0f && a.pulse == 0.0f && a.rhythmStrength == 0.0f && a.plpPulse == 0.0f, "organic: no audio");
    EXPECT(a.energy >= 0.12f && a.energy <= 0.20f, "organic energy is the smolder floor, got %f", a.energy);
    EXPECT(bus.stats().readsKept == 0, "nothing published is not a failed read");
    EXPECT(bus.stats().staleEpisodes == 0, "the boot wait is not a stale episode");
}

static void testOneOnsetPerDraw() {
    std::printf("one onset per draw\n");
    Bus bus;
    bus.publish(frame(1000, 0));
    EXPECT(bus.read(1000).onset == 0.0f, "no onset yet");
    // onset 1, strength 0.7 at ring[1]
    std::vector<float> ring(8, 0.0f);
    ring[1] = 0.7f;
    bus.publish(frame(1016, 1, ring));
    EXPECT(std::fabs(bus.read(1017).onset - 0.7f) < 1e-6f, "onset delivered");
    EXPECT(bus.read(1018).onset == 0.0f, "same frame read again: not doubled");
    EXPECT(bus.read(1019).onset == 0.0f, "and again");
    bus.publish(frame(1032, 1, ring));  // a newer frame, no new onset
    EXPECT(bus.read(1033).onset == 0.0f, "new frame without onset: none");
    EXPECT(bus.stats().onsetsDelivered == 1 && bus.stats().onsetsMerged == 0, "1 delivered, 0 merged");
}

static void testMergedAtMax() {
    std::printf("skipped onsets merged at the maximum\n");
    Bus bus;
    bus.publish(frame(1000, 0));
    bus.read(1000);
    std::vector<float> ring(8, 0.0f);
    ring[1] = 0.3f;
    ring[2] = 0.9f;
    ring[3] = 0.5f;
    bus.publish(frame(1050, 3, ring));
    EXPECT(std::fabs(bus.read(1051).onset - 0.9f) < 1e-6f, "max of 3");
    EXPECT(bus.stats().onsetsDelivered == 1 && bus.stats().onsetsMerged == 2, "1 delivered, 2 merged");
    // 10 more (seq 4..13): only the last 8 strengths are in the ring.
    std::vector<float> r2(8, 0.1f);
    r2[13 % 8] = 0.95f;  // the newest
    bus.publish(frame(1200, 13, r2));
    EXPECT(std::fabs(bus.read(1201).onset - 0.95f) < 1e-6f, "max over the ring");
    EXPECT(bus.stats().onsetsMerged == 2 + 9, "merged counts all skipped");
    EXPECT(bus.stats().onsetsPastRing == 2, "2 beyond the ring, got %u", bus.stats().onsetsPastRing);
    EXPECT(bus.stats().consumedSeq == 13, "consumed up to 13");
}

static void testWrap() {
    std::printf("sequence wrap\n");
    Bus bus;
    const uint32_t start = 0xFFFFFFFEu;
    bus.publish(frame(1000, start));
    bus.read(1000);  // syncs to start
    std::vector<float> ring(8, 0.0f);
    ring[(start + 1) % 8] = 0.2f;
    ring[(start + 2) % 8] = 0.6f;  // 0
    ring[(start + 3) % 8] = 0.4f;  // 1
    bus.publish(frame(1016, start + 3, ring));
    EXPECT(std::fabs(bus.read(1017).onset - 0.6f) < 1e-6f, "max across the wrap");
    EXPECT(bus.stats().onsetsMerged == 2, "3 pending across the wrap, got merged %u", bus.stats().onsetsMerged);
}

static void testStale() {
    std::printf("stale audio -> organic, then back\n");
    Bus bus;
    bus.publish(frame(1000, 0));
    EXPECT(!bus.stats().stale && bus.read(1100).rhythmStrength > 0.0f, "fresh");
    bus.takeStaleChange();
    const AudioControl& a = bus.read(1201);
    EXPECT(bus.stats().stale && bus.takeStaleChange(), "past 200 ms: stale, reported once");
    EXPECT(!bus.takeStaleChange(), "reported once");
    EXPECT(a.rhythmStrength == 0.0f && a.pulse == 0.0f && a.onset == 0.0f, "organic");
    EXPECT(a.phase == 0.25f && a.beatCount == 7, "phase and beatCount held");
    EXPECT(bus.stats().staleEpisodes == 1, "one episode");
    // onsets that the listener made meanwhile come back as one
    std::vector<float> ring(8, 0.0f);
    ring[1] = 0.4f;
    ring[2] = 0.8f;
    bus.publish(frame(5000, 2, ring));
    EXPECT(std::fabs(bus.read(5001).onset - 0.8f) < 1e-6f, "recovered, merged onset");
    EXPECT(!bus.stats().stale && bus.takeStaleChange(), "back: reported");
}

// On the frame clock the renderer reads for the time its frame will appear (RenderClock),
// which can be earlier than the newest publish (a render for a slot the loop reached late).
// That frame is fresh: age 0, never a wrapped ~49-day age read as stale (fw#187 review).
static void testReadBeforePublish() {
    std::printf("read for a time before the newest publish\n");
    Bus bus;
    bus.publish(frame(1020, 0));
    const AudioControl& a = bus.read(1017);
    EXPECT(!bus.stats().stale, "3 ms before the publish: not stale");
    EXPECT(bus.stats().ageMs == 0, "age 0, not wrapped (%u)", static_cast<unsigned>(bus.stats().ageMs));
    EXPECT(a.rhythmStrength > 0.0f, "the real frame, not organic mode");
    EXPECT(bus.stats().staleEpisodes == 0, "no stale episode");
}

static void testMidPublishStall() {
    std::printf("writer stalled mid-publish\n");
    Bus bus;
    bus.publish(frame(1000, 0));
    bus.read(1000);
    bus.beginPublish();  // the writer stops here: sequence odd
    const AudioControl& a = bus.read(1050);
    EXPECT(bus.stats().readsKept == 1, "no consistent copy: last frame kept");
    EXPECT(a.rhythmStrength == 0.9f, "the last frame still drives the visuals");
    const AudioControl& b = bus.read(1300);
    EXPECT(bus.stats().stale && b.rhythmStrength == 0.0f, "past 200 ms: organic");
    bus.finishPublish(frame(1310, 0));
    const AudioControl& c = bus.read(1311);
    EXPECT(!bus.stats().stale && c.rhythmStrength == 0.9f, "writer finished: fresh again");
}

static void testCarryForward() {
    std::printf("phase and pulse carried forward\n");
    Bus bus;
    bus.publish(frame(1000, 0));
    const float p0 = bus.read(1000).phase;
    const float p1 = bus.read(1010).phase;
    // 10 ms = 160 samples = 0.625 frames; period 31 frames -> +0.02016
    EXPECT(std::fabs((p1 - p0) - 0.625f / 31.0f) < 1e-4f, "phase advanced %f", p1 - p0);
    const float pulse = bus.read(1150).pulse;
    EXPECT(std::fabs(pulse - 0.8f * std::exp(-1.0f)) < 1e-3f, "pulse decayed one tau, got %f", pulse);
}

// Two threads on different clocks. The writer's frames are self-consistent (every field from
// one counter), so a torn read shows; every onset carries its sequence number as strength
// (scaled), so the reader can account for each one.
static void testThreaded(int writerHz, int readerHz, int seconds) {
    std::printf("threaded: writer %d Hz, reader %d Hz\n", writerHz, readerHz);
    Bus bus;
    std::atomic<bool> stop{false};
    std::atomic<uint32_t> totalOnsets{0};
    auto t0 = std::chrono::steady_clock::now();
    auto ms = [&]() {
        return (uint32_t)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count() + 1000;
    };
    std::thread writer([&]() {
        std::mt19937 rng(42);
        uint32_t n = 0, seq = 0;
        float ring[8] = {0};
        while (!stop.load()) {
            n++;
            const int onsets = (rng() % 4 == 0) ? 1 + (int)(rng() % 3) : 0;  // sometimes several
            for (int i = 0; i < onsets; i++) {
                seq++;
                ring[seq % 8] = (float)(seq % 1000) / 1000.0f + 0.0005f;
            }
            AudioFrame f = {};
            const float v = (float)(n % 100000);
            f.control.energy = v;
            f.control.level = v;
            f.control.pulse = 0.0f;
            f.control.phase = 0.0f;
            f.control.rhythmStrength = v;
            f.control.onsetDensity = v;
            f.publishMs = ms();
            f.onsetSeq = seq;
            for (int i = 0; i < 8; i++) f.onsetStrength[i] = ring[i];
            f.periodFrames = 0.0f;  // no phase carry
            f.pulseDecayMs = 0.0f;  // no pulse carry
            bus.publish(f);
            totalOnsets.store(seq);
            std::this_thread::sleep_for(std::chrono::microseconds(1000000 / writerHz));
        }
    });
    uint32_t torn = 0, draws = 0, onsetDraws = 0;
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
    while (std::chrono::steady_clock::now() < end) {
        const AudioControl& a = bus.read(ms());
        draws++;
        if (!bus.stats().stale) {
            if (!(a.energy == a.level && a.level == a.rhythmStrength && a.rhythmStrength == a.onsetDensity)) torn++;
        }
        if (a.onset > 0.0f) onsetDraws++;
        std::this_thread::sleep_for(std::chrono::microseconds(1000000 / readerHz));
    }
    stop.store(true);
    writer.join();
    // Drain: the last frame accounts for everything published. This draw counts like any
    // other: when the writer published onsets after the loop's last draw, it delivers them
    // (merged into one), and leaving it out of onsetDraws made delivered exceed the draws by
    // one, intermittently (staging CI, 6a554e6: "delivered 108 vs onset draws 107").
    if (bus.read(ms()).onset > 0.0f) onsetDraws++;
    const auto& st = bus.stats();
    EXPECT(torn == 0, "%u torn reads", torn);
    EXPECT(st.onsetsDelivered == onsetDraws, "delivered %u vs onset draws %u", st.onsetsDelivered, onsetDraws);
    // The first frame syncs the renderer (onsets before it aren't its); from there every onset
    // is delivered or merged, none twice.
    const uint32_t accounted = st.onsetsDelivered + st.onsetsMerged;
    EXPECT(accounted <= totalOnsets.load(), "accounted %u > produced %u (doubled)", accounted, totalOnsets.load());
    EXPECT(st.consumedSeq == st.onsetSeq, "all consumed");
    EXPECT(totalOnsets.load() - accounted < 4, "lost: produced %u, accounted %u", totalOnsets.load(), accounted);
    std::printf("  draws %u, onsets produced %u, delivered %u, merged %u, kept reads %u\n", draws,
                totalOnsets.load(), st.onsetsDelivered, st.onsetsMerged, st.readsKept);
}

// --- SettingsMailbox ---
struct TestWait {
    static void sleepMs(uint32_t ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }
    static uint32_t nowMs() {
        static const auto t0 = std::chrono::steady_clock::now();
        return (uint32_t)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    }
};

static void testMailboxInline() {
    std::printf("mailbox inline\n");
    SettingsMailbox<false, TestWait> mb;
    float f = 1.0f;
    float v = 2.5f;
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    EXPECT(mb.write(&f, 4, bits) && f == 2.5f, "inline write is immediate");
    int calls = 0;
    EXPECT(mb.call([](void* p) { (*static_cast<int*>(p))++; }, &calls, 10) && calls == 1, "inline call is immediate");
}

static void testMailboxConcurrent() {
    std::printf("mailbox concurrent\n");
    using MB = SettingsMailbox<true, TestWait>;
    MB mb;
    float f = 1.0f;
    uint8_t u = 3;
    float v = 0.25f;
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    EXPECT(mb.write(&f, 4, bits), "accepted");
    EXPECT(f == 1.0f, "not applied before the frame boundary");
    uint32_t seen = 0;
    EXPECT(mb.peek(&f, 4, seen) && seen == bits, "peek shows the pending write");
    v = 0.5f;
    std::memcpy(&bits, &v, 4);
    mb.write(&f, 4, bits);
    EXPECT(mb.peek(&f, 4, seen) && seen == bits, "peek shows the newest");
    mb.write(&u, 1, 9);
    mb.drain();
    EXPECT(f == 0.5f && u == 9, "applied in order");
    EXPECT(!mb.peek(&f, 4, seen) && mb.idle(), "nothing pending");
    for (uint32_t i = 0; i < MB::kSlots; i++) mb.write(&u, 1, i);
    EXPECT(!mb.write(&u, 1, 99) && mb.refused() == 1, "full ring refused and counted");
    mb.drain();
    EXPECT(u == MB::kSlots - 1, "last write wins");

    // A call runs at the consumer, after the writes before it.
    std::atomic<bool> stop{false};
    std::thread listener([&]() {
        while (!stop.load()) {
            mb.drain();
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    });
    struct Ctx { float* f; float seen; } ctx = {&f, 0.0f};
    v = 0.75f;
    std::memcpy(&bits, &v, 4);
    mb.write(&f, 4, bits);
    EXPECT(mb.call([](void* p) { auto* c = static_cast<Ctx*>(p); c->seen = *c->f; }, &ctx, 500), "call ran");
    EXPECT(ctx.seen == 0.75f, "the call saw the write queued before it");
    stop.store(true);
    listener.join();

    // No consumer: the call times out, is withdrawn, and never runs later.
    int ran = 0;
    EXPECT(!mb.call([](void* p) { (*static_cast<int*>(p))++; }, &ran, 20), "timed out");
    mb.drain();
    EXPECT(ran == 0, "a withdrawn call never runs");
}

// The hit layer's inputs (render/HitLayer.h): an onset's time travels with its strength, the
// strongest's time reaches the renderer, and a peek from another task sees a hit the renderer's
// frames haven't consumed yet (bodySeq) until the next read takes it.
static void testOnsetTimeAndLateHit() {
    std::printf("onset time and late hit\n");
    Bus bus;
    bus.publish(frame(1000, 0));
    EXPECT(bus.read(1000).onset == 0.0f && bus.read(1000).onsetUs == 0, "no onset, no time");
    std::vector<float> ring(8, 0.0f);
    ring[1] = 0.4f;
    ring[2] = 0.9f;
    AudioFrame f = frame(1016, 2, ring);
    f.onsetUs[1] = 1005000;
    f.onsetUs[2] = 1012000;
    bus.publish(f);
    uint32_t seq = 0, us = 0;
    float strength = 0.0f;
    EXPECT(bus.peekNewestOnset(seq, strength, us), "peek reads");
    EXPECT(seq == 2 && std::fabs(strength - 0.9f) < 1e-6f && us == 1012000, "newest onset 2, 0.9 at 1012000");
    EXPECT((int32_t)(seq - bus.bodySeq()) > 0, "not yet drawn: a late hit");
    const AudioControl& a = bus.read(1017);
    EXPECT(std::fabs(a.onset - 0.9f) < 1e-6f && a.onsetUs == 1012000, "the strongest and its time");
    EXPECT(bus.bodySeq() == 2, "drawn: no late hit now");
}

int main() {
    testOnsetTimeAndLateHit();
    testInline();
    testOrganicBeforeFirstFrame();
    testOneOnsetPerDraw();
    testMergedAtMax();
    testWrap();
    testStale();
    testReadBeforePublish();
    testMidPublishStall();
    testCarryForward();
    testThreaded(62, 240, 2);   // renderer faster than audio (the S3: ~250 fps vs 62.5 Hz)
    testThreaded(62, 30, 2);    // renderer slower than audio (onsets merge)
    testThreaded(500, 500, 1);  // contention: torn-read check
    testMailboxInline();
    testMailboxConcurrent();
    if (g_failed) {
        std::printf("%d check(s) FAILED\n", g_failed);
        return 1;
    }
    std::printf("all AudioBus / SettingsMailbox checks passed\n");
    return 0;
}
