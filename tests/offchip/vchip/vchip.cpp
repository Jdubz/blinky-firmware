// The virtual chip: the firmware's audio and render code, compiled for the host from the chip's own
// sources, run on a WAV file as the chip's main loop would run it. It catches bugs and crashes
// before anything is flashed. It measures nothing about how well the algorithms work: only a real
// chip does (tests/offchip/README.md).
//
// Path (the real code, nothing re-implemented):
//   WAV -> the PDM "DMA" (256-sample blocks at 16 kHz, on their own clock)
//       -> AudioTracker::update() (AdaptiveMic, SharedSpectralAnalysis, the onset picker, the rhythm
//          tracker and RhythmSignals), once per 60 fps slot, as the listener steps on the chip
//       -> RenderPipeline::render() (the generators, the effect, the LED mapper) at the slot's time
//          (RenderClock, as the 60 fps frame clock sets it) -> MockLedStrip::show()
// Outputs (in --out DIR): frames.bin (every frame's LEDs), preview.gif (30 fps), stream.jsonl (the
// stream's "a", "m" and "v" objects at its 20 Hz, from the getters SerialConsole::streamTick reads;
// the chip's own formatter runs in the emulators), summary.json.
//
// Invariants (any one fails the run, exit 3): a firmware assert after begin(); a rhythm cycle that
// starts at or before the previous cycle's start; beatCount going backwards; a non-finite or
// out-of-range AudioControl, stream or frame-metric value; the spectral frames stalling while the
// mic delivers; a heap allocation by firmware code inside the main loop (the chip allocates
// only in setup); a render step over --render-budget-us of host CPU time (a runaway loop: host
// time is no measure of the chip's). Build it under ASan + UBSan too (tests/offchip/vchip/build.sh).

#include "audio/AudioTracker.h"
#include "types/BlinkyAssert.h"
#include "audio/HostCostHook.h"

#include "Arduino.h"
#include "ArduinoCompat.h"
#include "GifEncoder.h"
#include "LEDImageRenderer.h"

#include "devices/DeviceConfig.h"
#include "hal/mock/MockLedStrip.h"
#include "render/LEDMapper.h"
#include "render/RenderClock.h"
#include "render/RenderPipeline.h"
#include "effects/HueRotationEffect.h"
#include "config/Constants.h"

#include "wav.h"

#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <new>
#include <string>
#include <vector>

namespace HostCost { void (*onWork)(int) = nullptr; }

// ---- Heap use by firmware code inside the main loop ----
// Every operator new is counted while g_inFirmware is set (the loop's firmware calls). The chip
// allocates in setup() only: an allocation per frame, or per switch, is heap churn the chip can't
// afford (fragmentation, then a failed allocation and a fallback or a halt).
static std::atomic<bool> g_inFirmware{false};
static std::atomic<uint64_t> g_loopAllocs{0};
static std::atomic<uint64_t> g_loopAllocBytes{0};

void* operator new(std::size_t n) {
    if (g_inFirmware.load(std::memory_order_relaxed)) {
        g_loopAllocs.fetch_add(1, std::memory_order_relaxed);
        g_loopAllocBytes.fetch_add(n, std::memory_order_relaxed);
    }
    void* p = std::malloc(n ? n : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t n) { return operator new(n); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
    if (g_inFirmware.load(std::memory_order_relaxed)) {
        g_loopAllocs.fetch_add(1, std::memory_order_relaxed);
        g_loopAllocBytes.fetch_add(n, std::memory_order_relaxed);
    }
    return std::malloc(n ? n : 1);
}
void* operator new[](std::size_t n, const std::nothrow_t& t) noexcept { return operator new(n, t); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace {

constexpr int SAMPLE_RATE = 16000;
constexpr int PDM_BLOCK = 256;               // samples per PDM DMA buffer, as on the nRF52840
constexpr double SLOT_US = 1e6 / 60.0;       // the 60 fps frame clock (hal/PresentClock.h)
constexpr uint32_t STREAM_PERIOD_MS = 50;    // SerialConsole::STREAM_PERIOD_MS
constexpr float EPS = 1e-4f;

// The chip's clock for the audio code (ISystemTime), driven by the loop.
class HostTime : public ISystemTime {
public:
    uint64_t us = 0;
    uint32_t millis() const override { return static_cast<uint32_t>(us / 1000); }
    uint32_t micros() const override { return static_cast<uint32_t>(us); }
    void delay(uint32_t) override {}
    void delayMicroseconds(uint32_t) override {}
    void disableInterrupts() override {}
    void enableInterrupts() override {}
};

// The PDM microphone: one 256-sample block through the ISR callback each time its DMA completes.
class HostPdm : public IPdmMic {
public:
    const std::vector<int16_t>* pcm = nullptr;
    size_t pos = 0;
    size_t blockEnd = 0;
    ReceiveCallback cb = nullptr;
    bool begin(int, long) override { return true; }
    void end() override {}
    void setGain(int) override {}
    void onReceive(ReceiveCallback c) override { cb = c; }
    int available() override { return static_cast<int>((blockEnd - pos) * 2); }
    int read(int16_t* buf, int maxBytes) override {
        const size_t n = std::min<size_t>(blockEnd - pos, static_cast<size_t>(maxBytes / 2));
        std::memcpy(buf, pcm->data() + pos, n * 2);
        pos += n;
        return static_cast<int>(n * 2);
    }
    bool deliverBlock() {
        if (pos + PDM_BLOCK > pcm->size()) return false;
        blockEnd = pos + PDM_BLOCK;
        if (cb) cb();
        pos = blockEnd;
        return true;
    }
};

// ---- Invariant failures ----
struct Failures {
    int count = 0;
    int printed = 0;
    std::vector<std::string> kinds;
    void fail(const char* kind, double tMs, const char* fmt, ...) __attribute__((format(printf, 4, 5)));
};

void Failures::fail(const char* kind, double tMs, const char* fmt, ...) {
    count++;
    if (std::find(kinds.begin(), kinds.end(), kind) == kinds.end()) kinds.push_back(kind);
    if (printed >= 20) return;  // the first ones say why; the count says how often
    printed++;
    char msg[512];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    std::fprintf(stderr, "[VCHIP] FAIL %s at t=%.3f s: %s\n", kind, tMs / 1000.0, msg);
}

Failures g_fail;
double g_tMs = 0.0;

// ---- Rhythm cycles (RhythmSignals::onCycle, through the host-only signals trace hook) ----
// A cycle began `back` frames before `frame`: each cycle must start after the one before it.
struct Cycles {
    bool have = false;
    double lastStart = 0.0;
    uint64_t n = 0;
} g_cycles;

void signalsHook(void*, char kind, const float* in, int n, const RhythmSignals&) {
    if (kind != 'C' || n < 3) return;
    const double frame = in[0], back = in[1], period = in[2];
    if (!std::isfinite(back) || !std::isfinite(period) || back < -EPS || period <= 0.0f) {
        g_fail.fail("cycle_args", g_tMs, "onCycle(frame=%.0f, back=%.4f, period=%.4f)", frame, back, period);
        return;
    }
    const double start = frame - back;
    if (g_cycles.have && !(start > g_cycles.lastStart)) {
        g_fail.fail("cycle_start_backwards", g_tMs, "cycle %llu starts at frame %.3f, the previous one at %.3f",
                    static_cast<unsigned long long>(g_cycles.n), start, g_cycles.lastStart);
    }
    g_cycles.have = true;
    g_cycles.lastStart = start;
    g_cycles.n++;
}

bool finite(float v) { return std::isfinite(v); }

void checkUnit(const char* what, float v, bool halfOpen = false) {
    if (!finite(v) || v < -EPS || (halfOpen ? v >= 1.0f + EPS : v > 1.0f + EPS))
        g_fail.fail("audio_range", g_tMs, "%s = %g (expected %s)", what, static_cast<double>(v),
                    halfOpen ? "[0, 1)" : "[0, 1]");
}

void checkControl(const AudioControl& c) {
    checkUnit("energy", c.energy);
    checkUnit("level", c.level);
    checkUnit("pulse", c.pulse);
    checkUnit("onset", c.onset);
    checkUnit("phase", c.phase, true);
    checkUnit("plpPulse", c.plpPulse);
    checkUnit("rhythmStrength", c.rhythmStrength);
    checkUnit("beatTrust", c.beatTrust);
    checkUnit("beatGate", c.beatGate);
    if (!finite(c.onsetDensity) || c.onsetDensity < 0.0f)
        g_fail.fail("audio_range", g_tMs, "onsetDensity = %g", static_cast<double>(c.onsetDensity));
}

// ---- Device presets (LED geometry only: the box's chips take their config at run time) ----
struct Preset {
    const char* name;
    uint8_t w, h;
    uint8_t orientation;
    uint8_t layout;
};
const Preset PRESETS[] = {
    {"bucket", 16, 8, HORIZONTAL, MATRIX_LAYOUT},   // 16x8 matrix
    {"tube", 4, 15, VERTICAL, MATRIX_LAYOUT},       // 4x15 zigzag
    {"longtube", 4, 60, VERTICAL, MATRIX_LAYOUT},   // 4x60
    {"hat", 89, 1, HORIZONTAL, LINEAR_LAYOUT},      // 89-LED string
    {"display", 32, 32, HORIZONTAL, MATRIX_LAYOUT}, // 32x32
    {"chip", 1, 1, HORIZONTAL, LINEAR_LAYOUT},      // the bare test chip's 1-LED strip (TEST_CHIP_CONFIG)
};

const GeneratorType GENS[] = {GeneratorType::FIRE, GeneratorType::WATER, GeneratorType::LIGHTNING, GeneratorType::AUDIO};
const char* GEN_NAMES[] = {"fire", "water", "lightning", "audio"};

// The render step's cost in this thread's CPU time: wall time counts the scheduler too, and the gate
// runs this beside both emulators and a compile.
double threadCpuUs() {
    timespec ts{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return static_cast<double>(ts.tv_sec) * 1e6 + static_cast<double>(ts.tv_nsec) * 1e-3;
}

int usage() {
    std::fprintf(stderr,
                 "Usage: vchip <in.wav> --out DIR [options]\n"
                 "  --device NAME        bucket | tube | longtube | hat | display | chip (default bucket)\n"
                 "  --generator NAME     fire | water | lightning | audio | cycle (default cycle: each in turn)\n"
                 "  --switch-s S         cycle: seconds per generator (default 4); the hue effect toggles each lap\n"
                 "  --start-s S          skip this much of the WAV first (default 0)\n"
                 "  --seconds S          play at most this much (default: all)\n"
                 "  --seed N             the generators' random seed (default 1)\n"
                 "  --render-budget-us N fail a render step over N us of host CPU time (0 = off; default 16667)\n"
                 "  --no-gif             skip preview.gif\n");
    return 2;
}

void jsonNum(FILE* f, const char* key, float v, int decimals, bool comma = true) {
    std::fprintf(f, "%s\"%s\":", comma ? "," : "", key);
    if (!finite(v)) std::fputs("null", f);
    else std::fprintf(f, "%.*f", decimals, static_cast<double>(v));
}

}  // namespace

int main(int argc, char** argv) {
    std::string in, outDir, device = "bucket", generator = "cycle";
    double switchS = 4.0, startS = 0.0, maxS = 0.0, renderBudgetUs = 16667.0;
    unsigned seed = 1;
    bool gif = true;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&](void) -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        const char* v = nullptr;
        if (a == "--out" && (v = next())) outDir = v;
        else if (a == "--device" && (v = next())) device = v;
        else if (a == "--generator" && (v = next())) generator = v;
        else if (a == "--switch-s" && (v = next())) switchS = std::atof(v);
        else if (a == "--start-s" && (v = next())) startS = std::atof(v);
        else if (a == "--seconds" && (v = next())) maxS = std::atof(v);
        else if (a == "--seed" && (v = next())) seed = static_cast<unsigned>(std::atoi(v));
        else if (a == "--render-budget-us" && (v = next())) renderBudgetUs = std::atof(v);
        else if (a == "--no-gif") gif = false;
        else if (a.rfind("--", 0) == 0) return usage();
        else if (in.empty()) in = a;
        else return usage();
    }
    if (in.empty() || outDir.empty() || switchS <= 0) return usage();
    const Preset* preset = nullptr;
    for (const Preset& p : PRESETS)
        if (device == p.name) preset = &p;
    int fixedGen = -1;
    for (int g = 0; g < 4; g++)
        if (generator == GEN_NAMES[g]) fixedGen = g;
    if (!preset || (fixedGen < 0 && generator != "cycle")) return usage();

    std::vector<int16_t> pcm;
    std::string err;
    if (!Wav::load(in, SAMPLE_RATE, startS, maxS, pcm, err)) {
        std::fprintf(stderr, "[VCHIP] %s\n", err.c_str());
        return 1;
    }
    if (pcm.size() < static_cast<size_t>(SAMPLE_RATE)) {
        std::fprintf(stderr, "[VCHIP] %s: under a second of audio\n", in.c_str());
        return 1;
    }
    std::string mk = "mkdir -p '" + outDir + "'";
    if (std::system(mk.c_str()) != 0) {
        std::fprintf(stderr, "[VCHIP] cannot create %s\n", outDir.c_str());
        return 1;
    }

    // ---- setup(), in the firmware's order: the audio side, then the LED system ----
    randomSeed(seed);
    SimulatorTime::setSimulatedTimeUs(0);
    HostTime time;
    HostPdm pdm;
    pdm.pcm = &pcm;
    AudioTracker tracker(pdm, time);
    if (!tracker.begin(SAMPLE_RATE)) {
        std::fprintf(stderr, "[VCHIP] AudioTracker::begin() failed\n");
        return 3;
    }
    const uint16_t assertsAfterBegin = BlinkyAssert::failCount;
    tracker.setSignalsTraceHook(signalsHook, nullptr);

    DeviceConfig config;
    config.deviceName = preset->name;
    config.matrix.width = preset->w;
    config.matrix.height = preset->h;
    config.matrix.ledPin = 0;
    config.matrix.brightness = 255;
    config.matrix.ledType = 0;
    config.matrix.orientation = static_cast<decltype(config.matrix.orientation)>(preset->orientation);
    config.matrix.layoutType = static_cast<decltype(config.matrix.layoutType)>(preset->layout);
    const uint16_t numLeds = static_cast<uint16_t>(preset->w * preset->h);
    MockLedStrip leds(numLeds);
    leds.begin();
    leds.setBrightness(255);
    LEDMapper mapper;
    if (!mapper.begin(config)) {
        std::fprintf(stderr, "[VCHIP] LEDMapper::begin() failed for %s\n", preset->name);
        return 3;
    }
    RenderPipeline pipeline;
    if (!pipeline.begin(config, leds, mapper)) {
        std::fprintf(stderr, "[VCHIP] RenderPipeline::begin() failed for %s\n", preset->name);
        return 3;
    }
    pipeline.setGenerator(GENS[fixedGen >= 0 ? fixedGen : 0]);
    pipeline.setEffect(EffectType::NONE);

    // ---- outputs ----
    FILE* frames = std::fopen((outDir + "/frames.bin").c_str(), "wb");
    FILE* stream = std::fopen((outDir + "/stream.jsonl").c_str(), "w");
    if (!frames || !stream) {
        std::fprintf(stderr, "[VCHIP] cannot write to %s\n", outDir.c_str());
        return 1;
    }
    // frames.bin: "BLKF", u16 LED count, u16 fps, then each frame's LEDs as R,G,B bytes.
    const uint8_t hdr[8] = {'B', 'L', 'K', 'F', static_cast<uint8_t>(numLeds & 0xFF), static_cast<uint8_t>(numLeds >> 8), 60, 0};
    std::fwrite(hdr, 1, sizeof hdr, frames);
    LEDRenderConfig rc;
    rc.ledWidth = preset->w;
    rc.ledHeight = preset->h;
    rc.ledSize = preset->w * preset->h <= 128 ? 4 : 2;
    rc.ledSpacing = 1;
    rc.padding = 2;
    rc.drawGlow = false;
    rc.style = preset->layout == LINEAR_LAYOUT ? LEDLayoutStyle::STRIP : LEDLayoutStyle::GRID;
    LEDImageRenderer image;
    image.configure(rc);
    GifEncoder gifOut;
    if (gif && !gifOut.begin(outDir + "/preview.gif", image.getWidth(), image.getHeight(), 30)) {
        std::fprintf(stderr, "[VCHIP] cannot write %s/preview.gif\n", outDir.c_str());
        return 1;
    }

    // ---- loop() ----
    std::vector<uint8_t> rgb(numLeds * 3u);
    std::vector<double> renderUs;
    uint64_t nextBlockUs = static_cast<uint64_t>(PDM_BLOCK * 1e6 / SAMPLE_RATE);
    bool more = true;
    uint32_t lastMs = 0, streamLastMs = 0;
    uint16_t lastBeat = 0;
    float lastStreamPhase = 0.0f;
    uint64_t slot = 0, lastFrameAdvanceSlot = 0;
    uint32_t lastFrames = 0;
    int genIdx = fixedGen >= 0 ? fixedGen : 0;
    int lap = 0;
    uint64_t switches = 0;
    const uint64_t slotsPerSwitch = static_cast<uint64_t>(switchS * 60.0 + 0.5);
    const auto wall0 = std::chrono::steady_clock::now();
    for (;; slot++) {
        const uint64_t nowUs = static_cast<uint64_t>(slot * SLOT_US);
        time.us = nowUs;
        while (more && nextBlockUs <= nowUs) {  // the PDM DMA completes on its own clock
            if (!pdm.deliverBlock()) {
                more = false;
                break;
            }
            nextBlockUs += static_cast<uint64_t>(PDM_BLOCK * 1e6 / SAMPLE_RATE);
        }
        if (!more && tracker.getMicForTuning().getPendingSamples() == 0) break;
        g_tMs = nowUs / 1000.0;
        SimulatorTime::setSimulatedTimeUs(nowUs);
        RenderClock::setSlot(nowUs);

        // The generator schedule (--generator cycle): every generator in turn, the hue effect
        // toggled on each lap, through the console's own calls (RenderPipeline::setGenerator/setEffect).
        if (fixedGen < 0 && slot > 0 && slot % slotsPerSwitch == 0) {
            genIdx = (genIdx + 1) % 4;
            if (genIdx == 0) lap++;
            g_inFirmware = true;
            pipeline.setGenerator(GENS[genIdx]);
            pipeline.setEffect(lap % 2 ? EffectType::HUE_ROTATION : EffectType::NONE);
            if (lap % 2 && pipeline.getHueRotationEffect()) pipeline.getHueRotationEffect()->setHueShift(0.37f * lap);
            g_inFirmware = false;
            switches++;
        }

        // The loop's dt, as loop() computes it (whole milliseconds, floored at MIN_FRAME_TIME).
        const uint32_t nowMs = millis();
        float dt = lastMs == 0 ? Constants::DEFAULT_FRAME_TIME : (nowMs - lastMs) * 0.001f;
        if (dt < Constants::MIN_FRAME_TIME) dt = Constants::MIN_FRAME_TIME;
        lastMs = nowMs;

        g_inFirmware = true;
        const AudioControl& audio = tracker.update(dt);  // the listener's step
        g_inFirmware = false;
        checkControl(audio);
        if (static_cast<uint16_t>(audio.beatCount - lastBeat) >= 0x8000u)
            g_fail.fail("beat_count_backwards", g_tMs, "beatCount %u after %u", audio.beatCount, lastBeat);
        lastBeat = audio.beatCount;

        // renderFrame()
        const double r0 = threadCpuUs();
        g_inFirmware = true;
        pipeline.testPattern().update(millis());
        pipeline.render(audio);
        leds.setMockNowMs(millis());
        leds.show();
        g_inFirmware = false;
        const double rus = threadCpuUs() - r0;
        renderUs.push_back(rus);
        if (renderBudgetUs > 0 && rus > renderBudgetUs)
            g_fail.fail("render_budget", g_tMs, "render step took %.0f us of host CPU time (budget %.0f)", rus, renderBudgetUs);

        for (uint16_t i = 0; i < numLeds; i++) {
            const uint32_t c = leds.getPixelColor(i);
            rgb[i * 3u] = (c >> 16) & 0xFF;
            rgb[i * 3u + 1] = (c >> 8) & 0xFF;
            rgb[i * 3u + 2] = c & 0xFF;
        }
        std::fwrite(rgb.data(), 1, rgb.size(), frames);
        if (gif && slot % 2 == 0) {
            image.render(leds);
            gifOut.addFrame(image.getBuffer());
        }
        const FrameMetrics& fm = pipeline.getFrameMetrics();
        const float fmv[7] = {fm.getAvgL(), fm.getMaxL(), fm.getRmsContrast(), fm.getActivity(),
                              fm.getCentroidX(), fm.getCentroidY(), fm.getSatMean()};
        const float fmMax[7] = {255.0f, 255.0f, 255.0f, 1.0f, static_cast<float>(preset->w), static_cast<float>(preset->h), 1.0f};
        for (int k = 0; k < 7; k++)
            if (!finite(fmv[k]) || fmv[k] < -EPS || fmv[k] > fmMax[k] + EPS)
                g_fail.fail("frame_metrics", g_tMs, "frame metric %d = %g", k, static_cast<double>(fmv[k]));

        // The spectral frames keep up with the mic (a stalled audio pipeline is a hang on the chip).
        const uint32_t sf = tracker.getSpectral().getFrameCount();
        if (sf != lastFrames) {
            lastFrames = sf;
            lastFrameAdvanceSlot = slot;
        } else if (more && slot - lastFrameAdvanceSlot > 60) {
            g_fail.fail("audio_stall", g_tMs, "no spectral frame for %llu slots while the mic delivers",
                        static_cast<unsigned long long>(slot - lastFrameAdvanceSlot));
            lastFrameAdvanceSlot = slot;
        }

        // The stream line (SerialConsole::streamTick's "a", "m" and debug fields, and "v") at 20 Hz.
        if (nowMs - streamLastMs >= STREAM_PERIOD_MS) {
            streamLastMs = nowMs;
            const AdaptiveMic& mic = tracker.getMicForTuning();
            const RhythmSignals& rs = tracker.getRhythmSignals();
            const bool active = audio.rhythmStrength > tracker.activationThreshold;
            const int q = (lastStreamPhase > 0.8f && audio.phase < 0.2f && active) ? 1 : 0;
            lastStreamPhase = audio.phase;
            std::fprintf(stream, "{\"a\":{");
            jsonNum(stream, "l", mic.getLevel(), 2, false);
            jsonNum(stream, "t", tracker.getLastPulseStrength(), 2);
            jsonNum(stream, "pk", mic.getPeakLevel(), 5);
            jsonNum(stream, "vl", mic.getValleyLevel(), 5);
            jsonNum(stream, "raw", mic.getRawLevel(), 5);
            std::fprintf(stream, ",\"h\":%d,\"alive\":%d},\"m\":{\"ts\":%u,\"a\":%d", mic.getHwGain(),
                         mic.isPdmAlive() ? 1 : 0, nowMs, active ? 1 : 0);
            jsonNum(stream, "bpm", tracker.getCurrentBpm(), 1);
            jsonNum(stream, "ph", audio.phase, 2);
            jsonNum(stream, "pp", audio.plpPulse, 3);
            jsonNum(stream, "str", audio.rhythmStrength, 2);
            std::fprintf(stream, ",\"q\":%d", q);
            jsonNum(stream, "e", audio.energy, 2);
            jsonNum(stream, "p", audio.pulse, 2);
            jsonNum(stream, "od", tracker.getOnsetDensity(), 1);
            jsonNum(stream, "nn", tracker.getOnsetActivation(), 3);
            std::fprintf(stream, ",\"per\":%d", tracker.getPlpPeriod());
            jsonNum(stream, "conf", tracker.getPeriodicityStrength(), 3);
            jsonNum(stream, "plpc", tracker.getPlpConfidence(), 3);
            jsonNum(stream, "aph", tracker.getPlpAccentPhase(), 3);
            std::fprintf(stream, ",\"src\":%d", tracker.getPlpBestSource());
            jsonNum(stream, "rel", tracker.getPlpReliability(), 3);
            const float vals[8] = {rs.lockPeriod(), rs.lockSupport(), rs.agree(), rs.agreeLock(),
                                   rs.repPred(), rs.repN(), rs.peakiness(), rs.trust()};
            const bool have[8] = {rs.lockPeriod() > 0.0f, rs.hasLockSupport(), rs.hasAgree(), rs.hasAgreeLock(),
                                  rs.hasRepPred(), rs.hasRepN(), rs.hasPeakiness(), rs.hasTrust()};
            static const char* const keys[8] = {"lp", "lsup", "agr", "agl", "rp", "rn", "fpk", "tq"};
            for (int k = 0; k < 8; k++) {
                if (have[k] && !finite(vals[k]))
                    g_fail.fail("stream_nonfinite", g_tMs, "%s = %g while measured", keys[k], static_cast<double>(vals[k]));
                if (have[k]) jsonNum(stream, keys[k], vals[k], 3);
                else std::fprintf(stream, ",\"%s\":null", keys[k]);
            }
            const KickEvidence& ke = rs.kickEvidence();
            const SnareScore& sn = rs.snare();
            if (ke.hasConf() && !(ke.conf() >= -EPS && ke.conf() <= 1.0f + EPS))
                g_fail.fail("stream_range", g_tMs, "kcf = %g", static_cast<double>(ke.conf()));
            if (sn.hasP() && !(sn.p() >= -EPS && sn.p() <= 1.0f + EPS))
                g_fail.fail("stream_range", g_tMs, "snp = %g", static_cast<double>(sn.p()));
            std::fprintf(stream, ",\"s3x\":%u", static_cast<unsigned>(rs.s3SkippedLong()));
            if (ke.hasConf()) jsonNum(stream, "kcf", ke.conf(), 3); else std::fputs(",\"kcf\":null", stream);
            if (ke.hasLast()) jsonNum(stream, "kpd", ke.lastPDb(), 2); else std::fputs(",\"kpd\":null", stream);
            if (sn.hasP()) jsonNum(stream, "snp", sn.p(), 3); else std::fputs(",\"snp\":null", stream);
            std::fprintf(stream, ",\"sne\":%u,\"snc\":%u", static_cast<unsigned>(sn.events()),
                         static_cast<unsigned>(sn.decided()));
            // The picker's margin (plan 7a; reported only): the frame's largest ODF step and the mean at it. SuperFlux
            // is half-wave rectified, so both are finite and never negative.
            const float pko = tracker.getPickerOdf(), pkm = tracker.getPickerMean();
            if (!finite(pko) || !finite(pkm) || pko < -EPS || pkm < -EPS)
                g_fail.fail("stream_range", g_tMs, "pkf = [%g, %g]", static_cast<double>(pko), static_cast<double>(pkm));
            std::fprintf(stream, ",\"pkf\":[%.1f,%.1f]},\"v\":{", static_cast<double>(pko), static_cast<double>(pkm));
            jsonNum(stream, "l", fm.getAvgL(), 1, false);
            jsonNum(stream, "mx", fm.getMaxL(), 0);
            jsonNum(stream, "ct", fm.getRmsContrast(), 1);
            jsonNum(stream, "act", fm.getActivity(), 3);
            jsonNum(stream, "cx", fm.getCentroidX(), 2);
            jsonNum(stream, "cy", fm.getCentroidY(), 2);
            jsonNum(stream, "sat", fm.getSatMean(), 2);
            std::fprintf(stream, "},\"gen\":\"%s\"}\n", GEN_NAMES[genIdx]);
        }
    }
    const double wallS = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
    std::fclose(frames);
    std::fclose(stream);
    if (gif) gifOut.close();

    const unsigned asserts = static_cast<unsigned>(BlinkyAssert::failCount - assertsAfterBegin);
    if (asserts) g_fail.fail("assert", g_tMs, "%u firmware assert(s) fired after begin() (the [ASSERT] lines above)", asserts);
    if (g_loopAllocs)
        g_fail.fail("heap_in_loop", g_tMs, "firmware code allocated %llu times (%llu bytes) inside the main loop",
                    static_cast<unsigned long long>(g_loopAllocs.load()), static_cast<unsigned long long>(g_loopAllocBytes.load()));
    const double audioS = static_cast<double>(pcm.size()) / SAMPLE_RATE;
    const uint32_t expectFrames = static_cast<uint32_t>(pcm.size() / PDM_BLOCK);
    if (lastFrames + 4 < expectFrames)
        g_fail.fail("audio_frames", g_tMs, "%u spectral frames for %u blocks of audio", lastFrames, expectFrames);
    if (g_cycles.n == 0 && audioS >= 20.0)
        std::fprintf(stderr, "[VCHIP] note: no rhythm cycle began in %.1f s (not a failure)\n", audioS);

    std::vector<double> sorted = renderUs;
    std::sort(sorted.begin(), sorted.end());
    const double p50 = sorted.empty() ? 0 : sorted[sorted.size() / 2];
    const double p99 = sorted.empty() ? 0 : sorted[std::min(sorted.size() - 1, sorted.size() * 99 / 100)];
    const double mx = sorted.empty() ? 0 : sorted.back();

    FILE* sum = std::fopen((outDir + "/summary.json").c_str(), "w");
    if (sum) {
        std::fprintf(sum, "{\n  \"input\": \"%s\",\n  \"device\": \"%s\",\n  \"leds\": %u,\n  \"audio_s\": %.2f,\n"
                     "  \"frames\": %llu,\n  \"spectral_frames\": %u,\n  \"cycles\": %llu,\n  \"beat_count\": %u,\n"
                     "  \"generator_switches\": %llu,\n  \"render_host_us\": {\"p50\": %.1f, \"p99\": %.1f, \"max\": %.1f},\n"
                     "  \"loop_heap_allocs\": %llu,\n  \"wall_s\": %.2f,\n  \"failures\": %d,\n  \"failure_kinds\": [",
                     in.c_str(), preset->name, numLeds, audioS, static_cast<unsigned long long>(slot), lastFrames,
                     static_cast<unsigned long long>(g_cycles.n), lastBeat, static_cast<unsigned long long>(switches),
                     p50, p99, mx, static_cast<unsigned long long>(g_loopAllocs.load()), wallS, g_fail.count);
        for (size_t k = 0; k < g_fail.kinds.size(); k++) std::fprintf(sum, "%s\"%s\"", k ? ", " : "", g_fail.kinds[k].c_str());
        std::fprintf(sum, "]\n}\n");
        std::fclose(sum);
    }
    std::fprintf(stderr, "[VCHIP] %s: %.1f s of audio, %llu frames on %s (%u LEDs), %llu cycles, beat %u, render p99 %.0f us, "
                 "%.2f s wall: %s\n", in.c_str(), audioS, static_cast<unsigned long long>(slot), preset->name, numLeds,
                 static_cast<unsigned long long>(g_cycles.n), lastBeat, p99, wallS,
                 g_fail.count ? "FAILED" : "ok");
    return g_fail.count ? 3 : 0;
}
