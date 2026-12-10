#pragma once
// A WAV file as the chip's microphone would deliver it: mono int16 at 16 kHz.
//
// Input conditioning only (no chip logic): reads RIFF/WAVE with PCM 8/16/24/32-bit or IEEE float
// 32/64-bit samples (WAVE_FORMAT_EXTENSIBLE too), averages the channels and resamples linearly to
// the target rate.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace Wav {

inline uint32_t le32(const uint8_t* p) { return p[0] | (p[1] << 8) | (p[2] << 16) | (uint32_t(p[3]) << 24); }
inline uint16_t le16(const uint8_t* p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }

// Reads `path` into `out` (mono int16 at `rate` Hz). `startS` skips that much audio first and
// `maxS` > 0 keeps at most that much. False with `err` set on anything unreadable.
inline bool load(const std::string& path, int rate, double startS, double maxS, std::vector<int16_t>& out,
                 std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    std::vector<uint8_t> b;
    uint8_t buf[65536];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) b.insert(b.end(), buf, buf + n);
    std::fclose(f);
    if (b.size() < 12 || std::memcmp(b.data(), "RIFF", 4) != 0 || std::memcmp(b.data() + 8, "WAVE", 4) != 0) {
        err = path + ": not a RIFF/WAVE file";
        return false;
    }
    int fmt = 0, channels = 0, bits = 0;
    uint32_t srcRate = 0;
    const uint8_t* data = nullptr;
    size_t dataLen = 0;
    for (size_t off = 12; off + 8 <= b.size();) {
        const uint32_t len = le32(b.data() + off + 4);
        const uint8_t* body = b.data() + off + 8;
        const size_t avail = b.size() - (off + 8);
        if (std::memcmp(b.data() + off, "fmt ", 4) == 0 && len >= 16 && avail >= 16) {
            fmt = le16(body);
            channels = le16(body + 2);
            srcRate = le32(body + 4);
            bits = le16(body + 14);
            if (fmt == 0xFFFE && len >= 26 && avail >= 26) fmt = le16(body + 24);  // the subformat GUID's first word
        } else if (std::memcmp(b.data() + off, "data", 4) == 0) {
            data = body;
            dataLen = len <= avail ? len : avail;  // a streamed WAV's length field may overstate
        }
        off += 8 + len + (len & 1u);
    }
    if (!data || channels <= 0 || srcRate == 0 || !(fmt == 1 || fmt == 3)) {
        err = path + ": no PCM or float data chunk (fmt " + std::to_string(fmt) + ")";
        return false;
    }
    const int bytes = bits / 8;
    if (!((fmt == 1 && (bits == 8 || bits == 16 || bits == 24 || bits == 32)) || (fmt == 3 && (bits == 32 || bits == 64)))) {
        err = path + ": unsupported sample format (" + std::to_string(bits) + " bits)";
        return false;
    }
    const size_t frames = dataLen / (static_cast<size_t>(bytes) * channels);
    std::vector<float> mono(frames);
    for (size_t i = 0; i < frames; i++) {
        double acc = 0.0;
        for (int c = 0; c < channels; c++) {
            const uint8_t* p = data + (i * channels + c) * bytes;
            double v = 0.0;
            if (fmt == 3) {
                if (bits == 32) {
                    float x;
                    std::memcpy(&x, p, 4);
                    v = x;
                } else {
                    double x;
                    std::memcpy(&x, p, 8);
                    v = x;
                }
            } else if (bits == 8) {
                v = (p[0] - 128) / 128.0;
            } else if (bits == 16) {
                v = static_cast<int16_t>(le16(p)) / 32768.0;
            } else if (bits == 24) {
                int32_t x = p[0] | (p[1] << 8) | (p[2] << 16);
                if (x & 0x800000) x -= 0x1000000;
                v = x / 8388608.0;
            } else {
                v = static_cast<int32_t>(le32(p)) / 2147483648.0;
            }
            acc += std::isfinite(v) ? v : 0.0;
        }
        mono[i] = static_cast<float>(acc / channels);
    }
    const double step = static_cast<double>(srcRate) / rate;  // source samples per output sample
    const double first = startS * srcRate;
    size_t outN = frames > first ? static_cast<size_t>((frames - first - 1) / step) : 0;
    if (maxS > 0) outN = std::min(outN, static_cast<size_t>(maxS * rate));
    out.resize(outN);
    for (size_t i = 0; i < outN; i++) {
        const double x = first + i * step;
        const size_t k = static_cast<size_t>(x);
        const double fr = x - k;
        const double v = mono[k] * (1.0 - fr) + (k + 1 < frames ? mono[k + 1] : 0.0f) * fr;
        const double s = std::round(v * 32767.0);
        out[i] = static_cast<int16_t>(s > 32767.0 ? 32767 : (s < -32768.0 ? -32768 : s));
    }
    return true;
}

}  // namespace Wav
