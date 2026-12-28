#pragma once
// Shared I/O for the C++ CI gates (CLAUDE.md, "C++ Only for Audio Logic and Studies"): run a harness binary, read
// its CSV output, write 16 kHz PCM, a deterministic noise source, and np.interp's linear interpolation. Host only
// (POSIX); no firmware code depends on it.
//
// A gate runs the harness binary it is given (the plain, UBSan, ASan or NN build a CI job made) rather than linking
// the harness, so it tests exactly that build.

#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

extern char** environ;

namespace gate {

// Little-endian signed 16-bit PCM, the harness's input: each sample clipped to [-1, 1], scaled by 32767 and
// truncated toward zero (numpy's astype("<i2") on the scaled float).
inline void writePcm(const std::string& path, const std::vector<double>& x) {
    std::vector<unsigned char> buf(x.size() * 2);
    for (size_t i = 0; i < x.size(); i++) {
        const double c = x[i] < -1.0 ? -1.0 : (x[i] > 1.0 ? 1.0 : x[i]);
        const int16_t v = static_cast<int16_t>(c * 32767.0);
        const uint16_t u = static_cast<uint16_t>(v);
        buf[2 * i] = static_cast<unsigned char>(u & 0xFF);
        buf[2 * i + 1] = static_cast<unsigned char>(u >> 8);
    }
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("can't write " + path);
    const size_t n = std::fwrite(buf.data(), 1, buf.size(), f);
    std::fclose(f);
    if (n != buf.size()) throw std::runtime_error("short write to " + path);
}

struct Run {
    int exitCode = -1;    // the program's exit status, or 128 + the signal that ended it
    std::string out, err; // its stdout and stderr
};

inline std::string slurp(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + path);   // two missing files would compare equal
    std::stringstream s;
    if (f.peek() != std::ifstream::traits_type::eof()) s << f.rdbuf();
    if (f.bad()) throw std::runtime_error("cannot read " + path);
    return s.str();
}

// Runs argv[0] with argv, stdout and stderr into files beside `tmpPrefix`, and waits for it. Never a shell.
inline Run run(const std::vector<std::string>& argv, const std::string& tmpPrefix) {
    const std::string outPath = tmpPrefix + ".stdout", errPath = tmpPrefix + ".stderr";
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_addopen(&fa, 1, outPath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    posix_spawn_file_actions_addopen(&fa, 2, errPath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    std::vector<char*> args;
    for (const auto& a : argv) args.push_back(const_cast<char*>(a.c_str()));
    args.push_back(nullptr);
    pid_t pid;
    const int rc = posix_spawn(&pid, args[0], &fa, nullptr, args.data(), environ);
    posix_spawn_file_actions_destroy(&fa);
    if (rc != 0) throw std::runtime_error("can't start " + argv[0] + ": " + std::strerror(rc));
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) throw std::runtime_error("waitpid failed for " + argv[0]);
    Run r;
    r.exitCode = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
    r.out = slurp(outPath);
    r.err = slurp(errPath);
    return r;
}

// The ffmpeg binary: `explicitPath` if given, else the first `ffmpeg` on PATH. Missing is an error (never a skip).
inline std::string findFfmpeg(const std::string& explicitPath) {
    if (!explicitPath.empty()) return explicitPath;
    const char* path = std::getenv("PATH");
    std::stringstream dirs(path ? path : "");
    std::string d;
    while (std::getline(dirs, d, ':')) {
        const std::string exe = (d.empty() ? "." : d) + "/ffmpeg";
        if (access(exe.c_str(), X_OK) == 0) return exe;
    }
    throw std::runtime_error("ffmpeg not found (put it on PATH or pass --ffmpeg)");
}

// Decodes `src` to the harness's PCM at `dst` (mono, 16 kHz, int16 LE) at `levelDb` re the file's level: the
// samples are scaled, rounded half to even (np.round) and clipped back to int16, as the mic quantizes them. Returns
// the clean file-level samples (-1..1, sample / 32768, before the level change): the corpus gate's repetition
// consistency reads the clean audio, not the device-level copy (consistency.h).
inline std::vector<double> decodeTrackClean(const std::string& ffmpeg, const std::string& src,
                                            const std::string& dst, double levelDb) {
    const Run r = run({ffmpeg, "-v", "error", "-y", "-i", src, "-ac", "1", "-ar", "16000", "-f", "s16le", dst},
                      dst + ".ffmpeg");
    if (r.exitCode != 0) throw std::runtime_error("ffmpeg failed on " + src + ": " + r.err);
    const std::string raw = slurp(dst);
    std::vector<double> clean(raw.size() / 2);
    for (size_t i = 0; i < clean.size(); i++)
        clean[i] = static_cast<int16_t>(static_cast<uint16_t>(static_cast<unsigned char>(raw[2 * i]) |
                                                              (static_cast<unsigned char>(raw[2 * i + 1]) << 8))) /
                   32768.0;
    if (levelDb == 0.0) return clean;
    const double g = std::pow(10.0, levelDb / 20.0);
    std::vector<unsigned char> buf(raw.size() & ~size_t(1));
    for (size_t i = 0; i + 1 < raw.size(); i += 2) {
        const auto u = static_cast<uint16_t>(static_cast<unsigned char>(raw[i]) |
                                             (static_cast<unsigned char>(raw[i + 1]) << 8));
        double x = std::nearbyint(static_cast<int16_t>(u) * g);
        x = x < -32768.0 ? -32768.0 : (x > 32767.0 ? 32767.0 : x);
        const auto v = static_cast<uint16_t>(static_cast<int16_t>(x));
        buf[i] = static_cast<unsigned char>(v & 0xFF);
        buf[i + 1] = static_cast<unsigned char>(v >> 8);
    }
    FILE* f = std::fopen(dst.c_str(), "wb");
    if (!f) throw std::runtime_error("can't write " + dst);
    const size_t n = std::fwrite(buf.data(), 1, buf.size(), f);
    std::fclose(f);
    if (n != buf.size()) throw std::runtime_error("short write to " + dst);
    return clean;
}

// As decodeTrackClean, without the clean samples.
inline void decodeTrack(const std::string& ffmpeg, const std::string& src, const std::string& dst, double levelDb) {
    decodeTrackClean(ffmpeg, src, dst, levelDb);
}

// A CSV with a header row, every column read as numbers. A cell that isn't a number (or is "nan") reads NaN: the
// gates check finiteness where it matters. A row with the wrong number of cells fails.
struct Csv {
    std::vector<std::string> names;
    std::map<std::string, std::vector<double>> col;
    std::vector<std::string> onsets;   // the harness's `onsets` cells as text (tracker_metrics.h parses them)
    size_t rows = 0;
    bool has(const std::string& c) const { return col.count(c) != 0; }
    const std::vector<double>& operator[](const std::string& c) const {
        auto it = col.find(c);
        if (it == col.end()) throw std::runtime_error("no column " + c);
        return it->second;
    }
};

inline std::vector<std::string> splitComma(const std::string& line) {
    std::vector<std::string> out;
    std::string cell;
    std::stringstream s(line);
    while (std::getline(s, cell, ',')) out.push_back(cell);
    if (!line.empty() && line.back() == ',') out.push_back("");
    return out;
}

inline Csv readCsv(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("can't read " + path);
    Csv c;
    std::string line;
    if (!std::getline(f, line)) return c;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    c.names = splitComma(line);
    for (const auto& n : c.names) c.col[n];
    size_t lineNo = 1;
    while (std::getline(f, line)) {
        lineNo++;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        const auto cells = splitComma(line);
        if (cells.size() != c.names.size())
            throw std::runtime_error(path + ":" + std::to_string(lineNo) + ": " + std::to_string(cells.size()) +
                                     " cells, header has " + std::to_string(c.names.size()));
        for (size_t i = 0; i < cells.size(); i++) {
            if (c.names[i] == "onsets") c.onsets.push_back(cells[i]);
            char* end = nullptr;
            const double v = std::strtod(cells[i].c_str(), &end);
            c.col[c.names[i]].push_back(end != cells[i].c_str() && *end == '\0' ? v : NAN);
        }
        c.rows++;
    }
    return c;
}

// A deterministic uniform source on [-1, 1): SplitMix64, the same numbers on every compiler and library (the
// standard distributions are implementation-defined).
struct Noise {
    uint64_t s;
    explicit Noise(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53 * 2.0 - 1.0; }
};

// np.interp: x ascending; held at the ends.
inline double interp(double q, const std::vector<double>& x, const std::vector<double>& y) {
    if (x.empty()) throw std::runtime_error("interp on no points");
    if (q <= x.front()) return y.front();
    if (q >= x.back()) return y.back();
    size_t lo = 0, hi = x.size() - 1;
    while (hi - lo > 1) {
        const size_t mid = (lo + hi) / 2;
        (x[mid] <= q ? lo : hi) = mid;
    }
    const double w = (q - x[lo]) / (x[hi] - x[lo]);
    return y[lo] + w * (y[hi] - y[lo]);
}

}  // namespace gate
