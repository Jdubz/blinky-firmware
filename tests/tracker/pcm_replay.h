#pragma once
// The chips' mic recordings replayed through the host harness (docs/COUPLED_RHYTHM_PLAN_2026_12.md, "Part C, Design
// 2"; the 2026-12-13 rule: kick and snare changes are screened on the recordings, the chips decide). A recording is the
// test box's capture-pcm job's (blinky_time blinky-server testing/pcm_capture.py): per track and chip a 16 kHz mono
// 16-bit WAV and a JSON beside it (seek_s, duration_ms, samples, lost, gaps, error). The recordings are room audio:
// never published, never committed, kept only on the test box and the build host's scratch directory.
//
// The clocks. The capture starts before the track plays, so the recording's sample n is the track's sample
// seek + n - d, d the delay from the capture's start to the sound. Per recording, the normalised cross-correlation of
// the onset envelopes (10 ms frames: the positive part of the log energy's first difference, zero-mean) of the
// recording and of the clean track from its seek, over lags 0 to MAX_DELAY_S (1 s), on the first XCORR_S of the
// recording. Its largest peak is clear when it beats the runner-up outside +-50 ms by MIN_MARGIN.
// d is the rig's, not the track's (the capture's start to the player's sound, about 0.2 s on the box), while music
// repeats: a beat's or a bar's twin of the true peak can be as high (a loop-based track a bar later, a trance track a
// beat later). So the delays of one chip are resolved together (resolveRig): their median over the clear ones (at
// least half must be clear), then each recording's largest peak within RIG_SPREAD_S of it; a recording without a peak
// there is refused, never guessed. A harness time t on the recording is then t + shift on the track clock,
// shift = seek - d (to 10 ms; the drum score's lag search takes the rest). The capture's own losses are its JSON's: a
// recording with an error is refused, and lost samples (filled with silence by the capture) are reported.
//
// Tested by tests/tracker/test_hit_refit.cpp (a synthetic recording delayed by a known d, the rig's resolution;
// HRF_MUTANT 9: the shift's sign, 10: the rig's delay the largest clear one, not the median).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "blinky_scoring/json.h"
#include "gate_io.h"

#ifndef HRF_MUTANT
#define HRF_MUTANT 0
#endif

namespace pcmr {

constexpr int RATE = 16000;
constexpr int HOP = 160;                 // 10 ms
constexpr double MAX_DELAY_S = 1.0;   // the rig's capture-to-sound delay is ~0.2 s; a bar later would be a loop's twin
constexpr double RIG_SPREAD_S = 0.1;  // a recording's delay within this of its chip's median (resolveRig)
constexpr double XCORR_S = 90.0;
constexpr double MARGIN_EXCLUDE_S = 0.05;
constexpr double MIN_MARGIN = 0.1;       // a delay whose peak doesn't clear the runner-up by this is refused

// A 16-bit mono PCM WAV at RATE: its samples (the data chunk, any other chunk skipped). Anything else is refused.
inline std::vector<int16_t> readWav(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("can't read " + path);
    std::vector<unsigned char> b;
    unsigned char buf[65536];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) b.insert(b.end(), buf, buf + n);
    std::fclose(f);
    auto u32 = [&](size_t i) { return static_cast<uint32_t>(b[i] | (b[i + 1] << 8) | (b[i + 2] << 16) | (static_cast<uint32_t>(b[i + 3]) << 24)); };
    auto u16 = [&](size_t i) { return static_cast<uint16_t>(b[i] | (b[i + 1] << 8)); };
    if (b.size() < 12 || std::string(b.begin(), b.begin() + 4) != "RIFF" || std::string(b.begin() + 8, b.begin() + 12) != "WAVE")
        throw std::runtime_error(path + ": not a RIFF WAVE file");
    bool fmt = false;
    for (size_t i = 12; i + 8 <= b.size();) {
        const std::string id(b.begin() + static_cast<long>(i), b.begin() + static_cast<long>(i) + 4);
        const uint32_t len = u32(i + 4);
        const size_t body = i + 8;
        if (body + len > b.size()) throw std::runtime_error(path + ": a chunk runs past the file's end");
        if (id == "fmt ") {
            if (len < 16 || u16(body) != 1 || u16(body + 2) != 1 || u32(body + 4) != RATE || u16(body + 14) != 16)
                throw std::runtime_error(path + ": not 16-bit mono PCM at 16 kHz");
            fmt = true;
        } else if (id == "data") {
            if (!fmt) throw std::runtime_error(path + ": data before fmt");
            std::vector<int16_t> out(len / 2);
            for (size_t k = 0; k < out.size(); k++) out[k] = static_cast<int16_t>(u16(body + 2 * k));
            return out;
        }
        i = body + len + (len & 1);
    }
    throw std::runtime_error(path + ": no data chunk");
}

inline void writePcm(const std::string& path, const std::vector<int16_t>& x) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("can't write " + path);
    std::vector<unsigned char> b(2 * x.size());
    for (size_t i = 0; i < x.size(); i++) {
        const auto u = static_cast<uint16_t>(x[i]);
        b[2 * i] = static_cast<unsigned char>(u & 0xFF);
        b[2 * i + 1] = static_cast<unsigned char>(u >> 8);
    }
    const size_t n = std::fwrite(b.data(), 1, b.size(), f);
    std::fclose(f);
    if (n != b.size()) throw std::runtime_error("short write to " + path);
}

// The onset envelope of x (samples at RATE, any scale) from sample `from`, at most `frames` frames.
inline std::vector<double> envelope(const std::vector<double>& x, size_t from, size_t frames) {
    std::vector<double> e;
    double prev = 0.0;
    bool have = false;
    for (size_t k = 0; k < frames && from + (k + 1) * HOP <= x.size(); k++) {
        double s = 0.0;
        for (size_t i = 0; i < static_cast<size_t>(HOP); i++) {
            const double v = x[from + k * HOP + i];
            s += v * v;
        }
        const double l = std::log(s / HOP + 1e-12);
        e.push_back(have && l > prev ? l - prev : 0.0);
        prev = l;
        have = true;
    }
    double m = 0.0;
    for (double v : e) m += v;
    if (!e.empty()) m /= static_cast<double>(e.size());
    for (double& v : e) v -= m;
    return e;
}

struct Delay {
    double d = 0;        // s, the sound's delay into the recording
    double peak = 0;     // the normalised correlation at d
    double second = 0;   // the largest outside +-MARGIN_EXCLUDE_S of d
    bool byRig = false;  // d is the peak within the rig's window, not the largest (resolveRig)
    std::vector<double> c;   // the correlation per lag (HOP each, from 0)
    bool clear() const { return peak - second >= MIN_MARGIN; }
};
// The delay of `rec` against `clean` from its sample seekSample (both at RATE).
inline Delay estimateDelay(const std::vector<double>& rec, const std::vector<double>& clean, size_t seekSample) {
    const size_t frames = static_cast<size_t>(XCORR_S * RATE / HOP);
    const int maxLag = static_cast<int>(MAX_DELAY_S * RATE / HOP);
    const std::vector<double> er = envelope(rec, 0, frames + static_cast<size_t>(maxLag));
    const std::vector<double> ec = envelope(clean, seekSample, frames);
    if (ec.size() < 100 || er.size() < ec.size()) throw std::runtime_error("estimateDelay: too little audio");
    std::vector<double> c(static_cast<size_t>(maxLag) + 1, 0.0);
    double nc = 0.0;
    for (double v : ec) nc += v * v;
    for (int L = 0; L <= maxLag; L++) {
        double s = 0.0, nr = 0.0;
        for (size_t k = 0; k < ec.size() && k + static_cast<size_t>(L) < er.size(); k++) {
            const double r = er[k + static_cast<size_t>(L)];
            s += r * ec[k];
            nr += r * r;
        }
        c[static_cast<size_t>(L)] = nr > 0 && nc > 0 ? s / std::sqrt(nr * nc) : 0.0;
    }
    Delay out;
    out.c = c;
    int best = 0;
    for (int L = 1; L <= maxLag; L++)
        if (c[static_cast<size_t>(L)] > c[static_cast<size_t>(best)]) best = L;
    out.d = static_cast<double>(best) * HOP / RATE;
    out.peak = c[static_cast<size_t>(best)];
    const int ex = static_cast<int>(MARGIN_EXCLUDE_S * RATE / HOP);
    for (int L = 0; L <= maxLag; L++)
        if (std::abs(L - best) > ex) out.second = std::max(out.second, c[static_cast<size_t>(L)]);
    return out;
}
// The track clock of a harness time on the recording: t + shift.
inline double shiftOf(double seekS, const Delay& d) { return HRF_MUTANT == 9 ? seekS + d.d : seekS - d.d; }   // mutant 9


// One recording made ready for the harness: <base>.wav and <base>.json (the capture's) to raw PCM at dir/in.pcm, its
// delay curve against the clean track (`mp3`, decoded to dir/clean.pcm and removed) and the capture's own losses. A
// capture with an error, or one not at RATE, is refused. The delay and the shift are set by resolveRig over the chip.
struct Recording {
    std::string pcm;
    double shift = 0, durationS = 0, trackS = 0, seekS = 0;
    Delay delay;
    long long lost = 0;
};
inline Recording prepareRecording(const std::string& ffmpeg, const std::string& mp3, const std::string& base,
                                  const std::string& dir) {
    namespace bj = blinky_scoring::json;
    const bj::Value meta = bj::parse_file(base + ".json");
    if (const bj::Value* e = meta.find("error"); e && !e->is_null())
        throw std::runtime_error(base + ": the capture has an error: " + (e->is_string() ? e->as_string() : bj::dump(*e)));
    if (const bj::Value* r = meta.find("rate"); !r || r->as_py_number() != RATE)
        throw std::runtime_error(base + ": the capture isn't at 16 kHz");
    Recording out;
    out.lost = static_cast<long long>(meta.at("lost").as_py_number());
    out.seekS = meta.at("seek_s").as_py_number();
    const std::vector<int16_t> rec = readWav(base + ".wav");
    out.pcm = dir + "/in.pcm";
    writePcm(out.pcm, rec);
    out.durationS = static_cast<double>(rec.size()) / RATE;
    const std::string cleanPcm = dir + "/clean.pcm";
    const std::vector<double> clean = gate::decodeTrackClean(ffmpeg, mp3, cleanPcm, 0.0);
    std::remove(cleanPcm.c_str());
    out.trackS = static_cast<double>(clean.size()) / RATE;
    std::vector<double> r(rec.size());
    for (size_t i = 0; i < rec.size(); i++) r[i] = rec[i] / 32768.0;
    out.delay = estimateDelay(r, clean, static_cast<size_t>(std::llround(out.seekS * RATE)));
    return out;
}

// One chip's delays resolved together (the header's rule): the median of the clear ones' (at least half clear), then
// each recording's largest local peak within RIG_SPREAD_S of it (byRig when that isn't its largest peak overall).
// Throws naming the recordings without one. Returns the median.
inline double resolveRig(const std::vector<std::string>& names, std::vector<Delay>& ds) {
    if (names.size() != ds.size() || ds.empty()) throw std::runtime_error("resolveRig: no delays");
    std::vector<double> clear;
    for (const auto& d : ds)
        if (d.clear()) clear.push_back(d.d);
    if (2 * clear.size() < ds.size())
        throw std::runtime_error("resolveRig: only " + std::to_string(clear.size()) + " of " + std::to_string(ds.size()) +
                                 " recordings have a clear delay");
    std::sort(clear.begin(), clear.end());
    const size_t n = clear.size();
    const double med = HRF_MUTANT == 10 ? clear.back() : (n % 2 ? clear[n / 2] : 0.5 * (clear[n / 2 - 1] + clear[n / 2]));
    const int lo = static_cast<int>(std::ceil((med - RIG_SPREAD_S) * RATE / HOP - 1e-9));
    const int hi = static_cast<int>(std::floor((med + RIG_SPREAD_S) * RATE / HOP + 1e-9));
    std::string bad;
    for (size_t i = 0; i < ds.size(); i++) {
        Delay& d = ds[i];
        int best = -1;
        for (int L = std::max(1, lo); L <= hi && L + 1 < static_cast<int>(d.c.size()); L++) {
            const double v = d.c[static_cast<size_t>(L)];
            if (v >= d.c[static_cast<size_t>(L - 1)] && v >= d.c[static_cast<size_t>(L + 1)] && v > 0 &&
                (best < 0 || v > d.c[static_cast<size_t>(best)]))
                best = L;
        }
        if (best < 0) {
            bad += " " + names[i];
            continue;
        }
        const double nd = static_cast<double>(best) * HOP / RATE;
        d.byRig = std::fabs(nd - d.d) > 1e-9;
        d.d = nd;
        d.peak = d.c[static_cast<size_t>(best)];
    }
    if (!bad.empty())
        throw std::runtime_error("no correlation peak within " + std::to_string(RIG_SPREAD_S) + " s of the rig's delay " +
                                 std::to_string(med) + " s:" + bad);
    return med;
}

}  // namespace pcmr
