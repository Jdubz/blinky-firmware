// The chip's microphone path (mic_path.h): make the test signal, measure a recording of it, apply it to a song.
//
//   mic_path signal OUT.wav                     the signal to play, 48 kHz mono 16 bit
//   mic_path measure REC.wav OUT.path           a capture-pcm recording of it: the report, and the path file
//   mic_path apply SONG.pcm IN.path OUT.pcm N V  a song (raw 16 kHz mono 16 bit) as the chip hears it; N seeds the noise,
//                                               V another room of the same kind (mic_path.h, vary; 0: as measured)
//
// Recording it on the test box: a private directory holding sweep-a.wav and sweep-b.wav (the same signal, played twice)
// with an empty sweep-?.onsets_consensus.json each, then POST /api/test/capture-pcm with that directory. The recordings
// are room audio: they stay on the box and the build host's scratch, and go once the paths are measured.
//
// What a path must do before a training song goes through it (written 2026-12-30, before the first recording):
//   1. measure: no sample at full scale; the equal sweeps within -20 dB of their mean, jitter under 0.5 sample; the two
//      plays' responses within 1 dB in every third of an octave from 63 Hz to 5 kHz.
//   2. against the 18 reviewed tracks' recordings on the ESP32-S3 (2026-12-26), as the first study judged a filter made
//      from those recordings themselves (hit agreement 0.889, pattern lock -0.004): mean hit agreement at least 0.87, and
//      the mean pattern lock within 0.03 of the recording's. The tracks only judge it; nothing is tuned on them.
//      Result (2026-12-30): both plays pass 1 on both chips. ESP32-S3: hits 0.882, lock +0.017: passes, so training songs
//      go through its path. nRF52840: hits 0.871, lock +0.056: fails (its 12-26 recordings had the driver's wrong
//      samples), and the model isn't for it. Loud bass moves the rest by 0.2 dB: not why dubstep matches badly. It was
//      the box playing stereo. It plays mono since blinky_time#666, and the path from both speakers at full level
//      against mono recordings (2026-12-31) passes on both chips: ESP32-S3 hits 0.921, lock -0.009; nRF52840 0.922,
//      -0.010; dubstep 0.92 on both. Recordings from before that aren't comparable.
//   3. a miss is traced (the room moved since, distortion, level), never tuned away.
// The distortion, level and bass rows are reported, not judged: they say what a linear path can't copy (the first
// study's filter failed on dubstep, and loud bass is the suspect: a real effect if the bass row moves by over 1 dB).
#include <cstdlib>
#include <cstring>

#include "mic_path.h"
#include "pcm_replay.h"

namespace {
void writeWav48(const std::string& path) {
    constexpr uint32_t R = 48000;
    const micp::V x = micp::render(R);
    std::vector<unsigned char> b;
    auto put = [&](uint32_t v, int n) { for (int i = 0; i < n; i++) b.push_back(static_cast<unsigned char>(v >> (8 * i))); };
    auto text = [&](const char* s) { b.insert(b.end(), s, s + 4); };
    const auto bytes = static_cast<uint32_t>(2 * x.size());
    text("RIFF"), put(36 + bytes, 4), text("WAVE"), text("fmt "), put(16, 4), put(1, 2), put(1, 2), put(R, 4), put(2 * R, 4), put(2, 2), put(16, 2);
    text("data"), put(bytes, 4);
    for (double v : x) {
        if (std::fabs(v) > 1) throw std::runtime_error("the signal is over full scale");
        put(static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(std::lround(v * 32767)))), 2);
    }
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f || std::fwrite(b.data(), 1, b.size(), f) != b.size() || std::fclose(f)) throw std::runtime_error("can't write " + path);
}
micp::V unit(const std::vector<int16_t>& q) {
    micp::V x(q.size());
    for (size_t i = 0; i < x.size(); i++) x[i] = q[i] / 32768.0;
    return x;
}
void row(const char* name, const micp::V& v) {
    std::printf("%-22s", name);
    for (double d : v) std::isfinite(d) ? std::printf(" %6.1f", d) : std::printf("      -");
    std::printf("\n");
}
int measure(const std::string& wav, const std::string& out) {
    const micp::Measured m = micp::measure(unit(pcmr::readWav(wav)));
    std::printf("delay %.4f s, drift %.1f ppm, jitter %.3f samples, equal sweeps within %.1f dB, largest sample %.3f\n", m.delayS, m.ppm, m.jitter,
                m.repeatDb, m.peak);
    std::printf("noise rms %.2g, room decay %.2f s (60 dB), above 8 kHz %.1f dB\n", micp::noiseRms(m.path), m.decay60, m.highDb);
    row("Hz", micp::thirds());
    row("response dB", m.respDb);
    for (size_t i = 0; i < m.levels.size(); i++) row(("  at " + std::to_string(std::lround(m.levels[i])) + " dBFS, change").c_str(), m.levelDb[i]);
    row("  over loud bass", m.bassDb);
    for (size_t i = 0; i < m.harmonicAt.size(); i++) {
        row(("harmonics at " + std::to_string(std::lround(m.harmonicAt[i])) + " dBFS").c_str(), m.harmonicDb[i]);
        row("  (their noise)", m.harmonicFloor[i]);
    }
    const bool ok = m.peak < 0.999 && m.repeatDb < -20 && m.jitter < 0.5;
    std::printf("rule 1, this play: %s\n", ok ? "passes" : "FAILS");
    if (!ok) return 1;   // a path that fails isn't written
    micp::save(m.path, out);
    return 0;
}
uint64_t seed(const char* s) {
    char* end = nullptr;
    const unsigned long long n = std::strtoull(s, &end, 10);
    if (end == s || *end) throw std::runtime_error(std::string("not a seed: ") + s);
    return n;
}
int apply(const std::string& song, const std::string& path, const std::string& out, uint64_t noise, uint64_t room) {
    const std::string raw = gate::slurp(song);
    if (raw.empty() || raw.size() % 2) throw std::runtime_error(song + ": not 16-bit samples");
    std::vector<int16_t> q(raw.size() / 2);
    for (size_t i = 0; i < q.size(); i++)
        q[i] = static_cast<int16_t>(static_cast<uint16_t>(static_cast<unsigned char>(raw[2 * i]) | (static_cast<unsigned char>(raw[2 * i + 1]) << 8)));
    const micp::V y = micp::apply(unit(q), micp::vary(micp::load(path), room), noise);
    size_t clipped = 0;
    for (size_t i = 0; i < y.size(); i++) {
        const double v = std::nearbyint(y[i] * 32768);
        clipped += v > 32767 || v < -32768;
        q[i] = static_cast<int16_t>(std::clamp(v, -32768.0, 32767.0));   // as the microphone's own converter; counted, and said
    }
    if (clipped) std::fprintf(stderr, "%s: %zu samples clipped\n", song.c_str(), clipped);
    pcmr::writePcm(out, q);
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string what = argc > 1 ? argv[1] : "";
        if (what == "signal" && argc == 3) return writeWav48(argv[2]), 0;
        if (what == "measure" && argc == 4) return measure(argv[2], argv[3]);
        if (what == "apply" && argc == 7) return apply(argv[2], argv[3], argv[4], seed(argv[5]), seed(argv[6]));
        std::fprintf(stderr, "usage: mic_path signal OUT.wav | measure REC.wav OUT.path | apply SONG.pcm IN.path OUT.pcm SEED ROOM\n");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "mic_path: %s\n", e.what());
    }
    return 2;
}
