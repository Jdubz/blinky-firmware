#pragma once
// The pattern lock signal's cycles from the host harness, on the labels' clock (docs/COUPLED_RHYTHM_PLAN_2026_12.md
// 4.27; read by chip_pl.h, tested by tests/tracker/test_pl_cycles.cpp).
//
// The harness's --pl-record writes, after each cycle call, the cycle record the chips stream as "plr"
// (blinky-things/audio/PatternLockSignal.h, writeRecord): [cycle, variant, frame, backQ, pQ, lock, len, "mask"].
// The cycle in force began backQ / 65536 frames before the report frame and lasts
// pQ / 65536 frames; its predicted bins are the mask's set bits (byte i's bit k is bin 8 i + k), bin j at j / len of the
// period from the start.
//
// Placement (as the scorers placed the harness's cycles, confidence_study.report_start and pattern_lock_study's
// lock_cycles before the Python was retired): the frame clock is RhythmSignals' spectral frames, 62.5 a second (frame
// f ends at sample 256 f at 16 kHz), so a cycle starts at (frame - back) / 62.5 s on the harness's clock; the label
// clock is that less the stream's known lag (the lock signal's predictions are learned from the kick events, so the
// kick events' lag, harness_lag.KICK_EVENT_S; plan 4.27); its bins are placed by the scorer's own
// `place` (start + j / len x period). A record with no set bin abstains (no times).
//
// Every malformed input throws (CLAUDE.md, "No Silent Fallbacks"): a record of the wrong shape, a mask of the wrong
// length or with a bin past its length, cycle numbers that skip or repeat, a record on another variant, an empty
// record file.
//
// Must-fail mutants (PLS_MUTANT, built by tests/tracker/test_pl_cycles.sh; 0 in every real build): 1 the lag's sign
// flipped, 2 bins at j P / (len + 1), 5 the frame clock at the loop's 60 fps, 6 the start at the report frame (back
// ignored), 8 repeats past the next start, 14 repeats folded in the chance level. Mutants 3, 4, 7 and 13 are in study_stats.h.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "blinky_scoring/json.h"
#include "blinky_scoring/pattern_lock.h"

#ifndef PLS_MUTANT
#define PLS_MUTANT 0
#endif

namespace plc {

constexpr double FRAMES_PER_S = PLS_MUTANT == 5 ? 60.0 : 62.5;   // RhythmSignals' spectral frame clock
constexpr double Q16 = 65536.0;                                   // PatternLockSignal::Q
constexpr double KICK_EVENT_S = 0.0217;   // tests/tracker/harness_lag.py KICK_EVENT_S: the kick events' known lag
constexpr int SEAM = 3;                   // PatternLockSignal::SEAM: a cycle's bins start this many frames after its accent
constexpr int MAX_BINS = 264;             // PatternLockSignal::MAX_BINS
constexpr int SAMPLES_PER_FRAME = 256;    // a spectral frame at 16 kHz

// One cycle record (PatternLockSignal::Record as writeRecord prints it).
struct Record {
    long long cycle = 0;
    int variant = 0;
    long long frame = 0;
    long long backQ = 0, pQ = 0;
    bool lock = false;
    int len = 0;
    std::vector<long long> bins;   // the predicted bins, ascending

    // The cycle's start and period, frames on the frame clock (frame f ends at f).
    double startFrames() const { return static_cast<double>(frame) - (PLS_MUTANT == 6 ? 0.0 : backQ / Q16); }
    double periodFrames() const { return pQ / Q16; }
    // The accent, which the lock's estimate and the nudge's places start from, and a bin's place among them.
    double accentFrames() const { return startFrames() - SEAM; }
    int placeOf(long long bin, int places, bool wrap = true) const {
        const int j = static_cast<int>(std::lround((static_cast<double>(bin) / len * periodFrames() + SEAM) / periodFrames() * places));
        return wrap ? j % places : j;
    }
};

// A mask's bins: ceil(n / 8) bytes of lowercase or uppercase hex, byte i's bit k bin 8 i + k; an empty string for
// n = 0. Throws on odd length, a non-hex digit, the wrong byte count, or a set bin at or past n.
inline std::vector<long long> maskBins(const std::string& hex, int n) {
    if (n < 0) throw std::runtime_error("a mask of " + std::to_string(n) + " bins");
    if (hex.size() % 2 != 0) throw std::runtime_error("a mask of odd length '" + hex + "'");
    const size_t bytes = hex.size() / 2;
    if (bytes != static_cast<size_t>((n + 7) / 8))
        throw std::runtime_error("a mask of " + std::to_string(bytes) + " bytes for " + std::to_string(n) + " bins");
    auto nib = [&](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        throw std::runtime_error("a mask with a non-hex digit '" + hex + "'");
    };
    std::vector<long long> out;
    for (size_t i = 0; i < bytes; i++) {
        const int b = nib(hex[2 * i]) * 16 + nib(hex[2 * i + 1]);
        for (int k = 0; k < 8; k++)
            if ((b >> k) & 1) {
                const long long j = static_cast<long long>(8 * i + k);
                if (j >= n) throw std::runtime_error("bin " + std::to_string(j) + " in a mask of " + std::to_string(n) +
                                                     " bins");
                out.push_back(j);
            }
    }
    return out;
}

// One record, parsed (the harness's line, or a chip stream's "plr" value). `where` names it in errors, `line` is its
// text there.
inline Record parseRecordValue(const blinky_scoring::json::Value& v, const std::string& where,
                               const std::string& line) {
    if (!v.is_array() || v.size() != 8)
        throw std::runtime_error(where + ": a cycle record must be an array of 8 fields: " + line);
    const auto& a = v.as_array();
    for (int i : {0, 1, 2, 3, 4, 5, 6})
        if (!a[i].is_int()) throw std::runtime_error(where + ": field " + std::to_string(i) + " not an integer: " + line);
    if (!a[7].is_string()) throw std::runtime_error(where + ": the mask must be a string: " + line);
    auto i64 = [&](int i) { return static_cast<long long>(a[i].as_number()); };
    Record r;
    r.cycle = i64(0);
    r.variant = static_cast<int>(i64(1));
    r.frame = i64(2);
    r.backQ = i64(3);
    r.pQ = i64(4);
    const long long lock = i64(5), len = i64(6);
    if (r.cycle < 1 || r.frame < 0 || r.pQ <= 0 || lock < 0 || lock > 1 || len < 1 ||
        len > MAX_BINS)
        throw std::runtime_error(where + ": a malformed cycle record: " + line);
    r.lock = lock != 0;
    r.len = static_cast<int>(len);
    try {
        r.bins = maskBins(a[7].as_string(), r.len);
    } catch (const std::exception& e) {
        throw std::runtime_error(where + ": " + e.what() + ": " + line);
    }
    return r;
}

// One record line. `where` names it in errors (file:line).
inline Record parseRecord(const std::string& line, const std::string& where) {
    namespace json = blinky_scoring::json;
    json::Value v;
    try {
        v = json::parse(line);
    } catch (const std::exception& e) {
        throw std::runtime_error(where + ": not a cycle record (" + e.what() + "): " + line);
    }
    return parseRecordValue(v, where, line);
}

inline std::vector<std::string> readLines(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("can't read " + path);
    std::vector<std::string> out;
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) throw std::runtime_error(path + ":" + std::to_string(out.size() + 1) + ": an empty line");
        out.push_back(line);
    }
    return out;
}

// A run's records (one per cycle call): at least one, numbered 1, 2, 3, ... with frames that never go back, every
// one on `variant`.
inline std::vector<Record> parseRecords(const std::vector<std::string>& lines, int variant, const std::string& name) {
    if (lines.empty()) throw std::runtime_error(name + ": no cycle records");
    std::vector<Record> out;
    for (size_t i = 0; i < lines.size(); i++) {
        const std::string where = name + ":" + std::to_string(i + 1);
        Record r = parseRecord(lines[i], where);
        if (r.cycle != static_cast<long long>(i + 1))
            throw std::runtime_error(where + ": cycle " + std::to_string(r.cycle) + " where " + std::to_string(i + 1) +
                                     " was due (a record lost or repeated)");
        if (r.variant != variant)
            throw std::runtime_error(where + ": a record on variant " + std::to_string(r.variant) + ", not " +
                                     std::to_string(variant));
        if (!out.empty() && r.frame < out.back().frame)
            throw std::runtime_error(where + ": report frame " + std::to_string(r.frame) + " before the last (" +
                                     std::to_string(out.back().frame) + ")");
        out.push_back(std::move(r));
    }
    return out;
}

inline std::vector<Record> readRecords(const std::string& path, int variant) {
    return parseRecords(readLines(path), variant, path);
}

// A record's cycle on the labels' clock: start (frame - back) / 62.5 - lag, period pQ / 65536 / 62.5 s, the mask's
// bins placed by the scorer (start + j / len x period).
inline blinky_scoring::Cycle placeCycle(const Record& r, double lagS) {
    const double s = r.startFrames() / FRAMES_PER_S + (PLS_MUTANT == 1 ? lagS : -lagS);
    const double p = r.periodFrames() / FRAMES_PER_S;
    const long long nb = PLS_MUTANT == 2 ? r.len + 1 : r.len;
    return {s, p, blinky_scoring::place(s, p, r.bins, nb), r.len};
}

inline std::vector<blinky_scoring::Cycle> placeCycles(const std::vector<Record>& recs, double lagS) {
    std::vector<blinky_scoring::Cycle> out;
    out.reserve(recs.size());
    for (const auto& r : recs) out.push_back(placeCycle(r, lagS));
    return out;
}

// The pattern goes on, period after period, until the next cycle starts (PatternLockSignal::Train, plan 5.3y): each
// cycle's times with its repeats before the next cycle's start. recs: the cycles' records. A repeat is before that start on
// the records' own clock, in whole Q16 frames as the chip compares them: in seconds, rounding can put the first hit of the
// next cycle just before it. A record lost after a cycle, and the last one, whose end isn't known: one period.
inline void carryOn(std::vector<blinky_scoring::Cycle>& cycles, const std::vector<Record>& recs) {
    if (recs.size() != cycles.size()) throw std::runtime_error("carryOn: a record for each cycle");
    for (size_t i = 0; i + 1 < cycles.size(); i++) {
        const std::vector<double> own = cycles[i].times;
        if (own.empty() || recs[i + 1].cycle != recs[i].cycle + 1) continue;
        const long long pQ = recs[i].pQ;
        if (!(cycles[i].period > 0) || pQ <= 0) throw std::runtime_error("carryOn: a cycle without a period");
        const long long span = (recs[i + 1].frame - recs[i].frame) * 65536 - recs[i + 1].backQ + recs[i].backQ;
        for (long long rep = 1; rep * pQ < span; rep++)
            for (double t : own) {
                // the time's place in the cycle, back to the chip's whole units (PatternLockSignal::offsetQ rounds down)
                const long long off = static_cast<long long>(
                    std::floor((t - cycles[i].start) / cycles[i].period * static_cast<double>(pQ) + 1e-3));
                if (off + rep * pQ < span || PLS_MUTANT == 8)   // mutant 8: past it
                    cycles[i].times.push_back(t + static_cast<double>(rep) * cycles[i].period);
            }
    }
}

// The cycles as the per-cycle chance level reads them: a cycle whose pattern goes on becomes one cycle a period, each with
// its own hits. The chance level turns a cycle's hits within one period (blinky_scoring::expected_lock_windows), so the
// repeats of one long cycle would all land on its first period: no chance hits where the repeats are, and a chance level
// too low. Cycles of one period are unchanged. (The bar chance level groups the hits by the music's bars and needs none
// of this.)
inline std::vector<blinky_scoring::Cycle> byPeriod(const std::vector<blinky_scoring::Cycle>& cycles) {
    if (PLS_MUTANT == 14) return cycles;   // mutant 14: the repeats folded onto the first period
    std::vector<blinky_scoring::Cycle> out;
    for (const auto& c : cycles) {
        out.push_back({c.start, c.period, {}, c.nb});
        int rep = 0;
        for (double t : c.times) {   // in time order
            for (; t >= c.start + (rep + 1) * c.period - 1e-9; rep++) out.push_back({c.start + (rep + 1) * c.period, c.period, {}, c.nb});
            out.back().times.push_back(t);
        }
    }
    return out;
}

// The run's length on the frame clock (s): its whole spectral frames (the PCM's samples / 256) / 62.5, the end of
// what the harness heard (the frame dump's last row ends there).
inline double runSeconds(long long pcmBytes) {
    if (pcmBytes <= 0 || pcmBytes % 2 != 0) throw std::runtime_error("a PCM of " + std::to_string(pcmBytes) + " bytes");
    return static_cast<double>(pcmBytes / 2 / SAMPLES_PER_FRAME) / FRAMES_PER_S;
}

}  // namespace plc
