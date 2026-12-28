/**
 * An onset's time is when its audio arrived, however late update() ran (AudioTracker::getUpdateOnsetHeardAgeMs, the
 * TRANSIENT line's stamp, and getUpdateOnsetUs, audio.onsetUs).
 *
 * The same hits through the real tracker twice: each update right behind its block of samples, then up to 16 ms late and
 * each frame's work taking up to 24 ms more while the mic goes on, as on the nRF52840 behind the tempo job (frames up to 39 ms late at p99 after #537, which made the hits of a repeated bar
 * match worse: repS -0.033 on the chip, nothing on the host). The truth is the mic's: the time the block that ends the
 * onset's frame was delivered. Both stamps must be it to within the millisecond clock's rounding, in both runs, held
 * onsets (the vote) included; and the stamp from when update() ran must not be (the check isn't vacuous).
 *
 * Build and run (as CI, pr-validation.yml "Onset heard time"):
 *   g++ -std=c++17 -O1 -g -fsanitize=undefined -fno-sanitize-recover=all -DBLINKY_HOST_HARNESS \
 *     -DARDUINO_ARCH_NRF52 -DBLINKY_PLATFORM_NRF52840 -Iblinky-simulator/include -Iblinky-things \
 *     tests/unit/test_onset_heard_time.cpp blinky-things/audio/AudioTracker.cpp \
 *     blinky-things/audio/SharedSpectralAnalysis.cpp blinky-things/inputs/AdaptiveMic.cpp \
 *     blinky-things/types/BlinkyAssert.cpp -o build/test_onset_heard_time
 */
#include <Arduino.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <vector>

#include "audio/AudioTracker.h"

namespace HostCost { void (*onWork)(int) = nullptr; }

static int g_failed = 0;
#define CHECK(cond, ...)                                     \
    do {                                                     \
        if (!(cond)) {                                       \
            g_failed++;                                      \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                        \
            std::printf("\n");                               \
        }                                                    \
    } while (0)

constexpr uint32_t BLOCK = 256, FS = 16000;   // the nRF52840's PDM block: one spectral frame, 16 ms

struct Clock : ISystemTime {
    uint64_t us = 0;
    uint32_t millis() const override { return static_cast<uint32_t>(us / 1000); }
    uint32_t micros() const override { return static_cast<uint32_t>(us); }
    void delay(uint32_t) override {}
    void delayMicroseconds(uint32_t) override {}
    void disableInterrupts() override {}
    void enableInterrupts() override {}
};
struct Pdm : IPdmMic {
    const std::vector<int16_t>* pcm = nullptr;
    size_t pos = 0, blockEnd = 0;
    ReceiveCallback cb = nullptr;
    bool begin(int, long) override { return true; }
    void end() override {}
    void setGain(int) override {}
    void onReceive(ReceiveCallback c) override { cb = c; }
    int available() override { return static_cast<int>((blockEnd - pos) * 2); }
    int read(int16_t* b, int n) override {
        const size_t k = std::min<size_t>(blockEnd - pos, static_cast<size_t>(n / 2));
        std::memcpy(b, pcm->data() + pos, k * 2);
        pos += k;
        return static_cast<int>(k * 2);
    }
    void deliver() {
        blockEnd = pos + BLOCK;
        if (cb) cb();
        pos = blockEnd;
    }
};

struct Hit {
    double line, us, late;   // ms: each stamp less the truth, and the stamp from when update() ran
    bool held;
};

static Clock g_clk;
static Pdm g_pdm;
static size_t g_delivered = 0;
static double (*g_workMs)() = nullptr;

static uint64_t blockUs(size_t k) { return static_cast<uint64_t>(k + 1) * BLOCK * 1000000u / FS; }   // block k is there
// The clock to `us`, each block due on the way delivered by its interrupt on time.
static void advance(uint64_t us) {
    for (; (g_delivered + 1) * BLOCK <= g_pdm.pcm->size() && blockUs(g_delivered) <= us; g_delivered++) {
        g_clk.us = std::max(g_clk.us, blockUs(g_delivered));
        g_pdm.deliver();
    }
    g_clk.us = us;
}
static void onWork(int) { advance(g_clk.us + static_cast<uint64_t>(g_workMs() * 1000.0)); }

// Every hit by the mic sample its frame ends at: updates up to lateMs() behind their block, each frame costing workMs().
static std::map<uint32_t, Hit> run(const std::vector<int16_t>& pcm, double (*lateMs)(), double (*workMs)()) {
    g_clk.us = 0;
    g_pdm = Pdm();
    g_pdm.pcm = &pcm;
    g_delivered = 0;
    g_workMs = workMs;
    HostCost::onWork = onWork;
    auto tracker = std::make_unique<AudioTracker>(g_pdm, g_clk);
    tracker->begin(FS);
    std::map<uint32_t, Hit> hits;
    uint64_t last = 0;
    while ((g_delivered + 1) * BLOCK <= pcm.size()) {
        advance(std::max(g_clk.us, blockUs(g_delivered)) + static_cast<uint64_t>(lateMs() * 1000.0) + 200);
        const uint64_t at = g_clk.us;
        tracker->update(static_cast<float>(at - last) * 1e-6f);
        last = at;
        const uint32_t now = g_clk.millis();   // the line goes out after the update's work
        for (int i = 0; i < tracker->getOnsetsThisUpdate(); i++) {
            const uint32_t age = tracker->getUpdateOnsetAgeMs(i);
            const uint32_t sample = tracker->getLastFrameEndSampleIdx() - age * (FS / 1000);
            const double truth = static_cast<double>(sample) * 1000.0 / FS;   // when its last sample arrived, ms
            hits[sample] = {static_cast<double>(now - tracker->getUpdateOnsetHeardAgeMs(i, now)) - truth,
                            tracker->getUpdateOnsetUs(i) / 1000.0 - truth, static_cast<double>(now - age) - truth, age > 0};
        }
    }
    CHECK(AdaptiveMic::getOverrunCount() == 0, "the mic's ring overran: the scene is slower than the chip");
    return hits;
}

static uint32_t g_rng = 7;
static double upTo(double ms) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return (g_rng >> 16) * ms / 65536.0;
}

int main() {
    // 30 s: a kick-like burst every 500 ms and a noise burst between, over a quiet noise floor
    std::vector<int16_t> pcm(30 * FS);
    uint32_t r = 1;
    const auto noise = [&] { r = r * 1664525u + 1013904223u; return static_cast<double>(static_cast<int32_t>(r)) / 2147483648.0; };
    for (size_t i = 0; i < pcm.size(); i++) {
        const double t = static_cast<double>(i) / FS, k = std::fmod(t, 0.5), h = std::fmod(t + 0.25, 0.5);
        const double x = 0.4 * std::exp(-k * 25) * std::sin(2 * M_PI * 70 * k) + 0.2 * std::exp(-h * 40) * noise() + 0.003 * noise();
        pcm[i] = static_cast<int16_t>(x * 32767);
    }
    const auto onTime = run(pcm, [] { return 0.0; }, [] { return 0.0; });
    const auto late = run(pcm, [] { return upTo(16); }, [] { return upTo(4) < 3.0 ? 1.0 : upTo(24); });   // one in four heavy
    size_t common = 0, held = 0;
    double worstOld = 0;
    for (const auto* h : {&onTime, &late})
        for (const auto& [s, x] : *h) {
            CHECK(std::fabs(x.line) <= 1.5, "%s: the line's stamp at sample %u is %.2f ms off", h == &late ? "late" : "on time", s, x.line);
            CHECK(std::fabs(x.us) <= 1.5, "%s: onsetUs at sample %u is %.2f ms off", h == &late ? "late" : "on time", s, x.us);
            held += x.held;
        }
    for (const auto& [s, x] : late) common += onTime.count(s), worstOld = std::max(worstOld, x.late);
    CHECK(onTime.size() >= 60 && late.size() >= 60, "too few hits: %zu on time, %zu late", onTime.size(), late.size());
    CHECK(common * 10 >= late.size() * 9, "the late run hears other hits: %zu of %zu are the same", common, late.size());
    CHECK(worstOld >= 20.0, "the stamp from when update() ran is at most %.1f ms late: this test proves nothing", worstOld);
    std::printf("%zu hits on time, %zu late, %zu the same, %zu held; stamped by update() they were up to %.1f ms late\n",
                onTime.size(), late.size(), common, held, worstOld);
    if (g_failed) return std::printf("%d failed\n", g_failed), 1;
    std::printf("OK\n");
    return 0;
}
