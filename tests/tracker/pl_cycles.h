#pragma once
// The pattern lock signal's cycles from the host harness, on the labels' clock (docs/COUPLED_RHYTHM_PLAN_2026_12.md
// 4.27 and 5.3; read by tests/tracker/pl_study.cpp, tested by tests/tracker/test_pl_cycles.cpp).
//
// The harness's --pl-record writes, after each cycle call, the cycle record the chips stream as "plr"
// (blinky-things/audio/PatternLockSignal.h, writeRecord): [cycle, variant, frame, backQ, pQ, lock, len, "mask",
// foldLen, "fold", foldLock]. The cycle in force began backQ / 65536 frames before the report frame and lasts
// pQ / 65536 frames; its predicted bins are the mask's set bits (byte i's bit k is bin 8 i + k), bin j at j / len of the
// period from the start. --pl-mem-dump writes, after the same calls, frame,memories,w_F,w_S3,w_T,template,s3_period,
// s3_bins|F|S3|T (K_mem's memories present, bits PatternLockSignal::MEM_F | MEM_S3 | MEM_T, their normalised weights
// in 1/255, S3's view, and each memory's own reading as bins of the cycle; tracker_harness.cpp). --pl-gate-dump writes,
// after the same calls, frame,rate,gate_soft,has_q,q,q_soft,has_rep,rep_map,has_peak,peak_map (the switch rate per
// minute and K_gate's choice, the trust Q and K_q's choice under the run's gate, and Q's two map values; plan 5.3b).
//
// Placement (as the scorers placed the harness's cycles, confidence_study.report_start and pattern_lock_study's
// lock_cycles before the Python was retired): the frame clock is RhythmSignals' spectral frames, 62.5 a second (frame
// f ends at sample 256 f at 16 kHz), so a cycle starts at (frame - back) / 62.5 s on the harness's clock; the label
// clock is that less the stream's known lag (the lock signal's predictions are learned from the kick events, so the
// kick events' lag, harness_lag.KICK_EVENT_S: K_snare's precedent, plan 4.27); its bins are placed by the scorer's own
// `place` (start + j / len x period). A record with no set bin abstains (no times).
//
// Every malformed input throws (CLAUDE.md, "No Silent Fallbacks"): a record of the wrong shape, a mask of the wrong
// length or with a bin past its length, cycle numbers that skip or repeat, a record on another variant, an empty
// record file, a memory dump whose lines don't pair with the records.
//
// Must-fail mutants (PLS_MUTANT, built by tests/tracker/test_pl_cycles.sh; 0 in every real build): 1 the lag's sign
// flipped, 2 bins at j P / (len + 1), 5 the frame clock at the loop's 60 fps, 6 the start at the report frame (back
// ignored), 8 the memory majority read as w > 127 of 255 (two rounded halves each counted), 9 K_q's share of cycles on
// K_soft read from K_gate's choice. Mutants 3, 4 and 7 are in study_stats.h.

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
constexpr int MAX_BINS = 264;             // PatternLockSignal::MAX_BINS
constexpr int SAMPLES_PER_FRAME = 256;    // a spectral frame at 16 kHz
constexpr double AFTER_BREAK_S = 15.0;    // plan 5.3's relock row: PL in the 15 s after each label break

// One cycle record (PatternLockSignal::Record as writeRecord prints it).
struct Record {
    long long cycle = 0;
    int variant = 0;
    long long frame = 0;
    long long backQ = 0, pQ = 0;
    bool lock = false;
    int len = 0;
    std::vector<long long> bins;   // the signal's predicted bins, ascending
    int foldLen = 0;
    std::vector<long long> foldBins;
    bool foldLock = false;

    // The cycle's start and period, frames on the frame clock (frame f ends at f).
    double startFrames() const { return static_cast<double>(frame) - (PLS_MUTANT == 6 ? 0.0 : backQ / Q16); }
    double periodFrames() const { return pQ / Q16; }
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
    if (!v.is_array() || v.size() != 11)
        throw std::runtime_error(where + ": a cycle record must be an array of 11 fields: " + line);
    const auto& a = v.as_array();
    for (int i : {0, 1, 2, 3, 4, 5, 6, 8, 10})
        if (!a[i].is_int()) throw std::runtime_error(where + ": field " + std::to_string(i) + " not an integer: " + line);
    if (!a[7].is_string() || !a[9].is_string())
        throw std::runtime_error(where + ": the masks must be strings: " + line);
    auto i64 = [&](int i) { return static_cast<long long>(a[i].as_number()); };
    Record r;
    r.cycle = i64(0);
    r.variant = static_cast<int>(i64(1));
    r.frame = i64(2);
    r.backQ = i64(3);
    r.pQ = i64(4);
    const long long lock = i64(5), len = i64(6), flen = i64(8), flock = i64(10);
    if (r.cycle < 1 || r.frame < 0 || r.pQ <= 0 || lock < 0 || lock > 1 || flock < 0 || flock > 1 || len < 1 ||
        len > MAX_BINS || flen < 0 || flen > MAX_BINS)
        throw std::runtime_error(where + ": a malformed cycle record: " + line);
    r.lock = lock != 0;
    r.foldLock = flock != 0;
    r.len = static_cast<int>(len);
    r.foldLen = static_cast<int>(flen);
    try {
        r.bins = maskBins(a[7].as_string(), r.len);
        r.foldBins = maskBins(a[9].as_string(), r.foldLen);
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

// One --pl-mem-dump line: frame,memories,w_F,w_S3,w_T,template,s3_period,s3_bins|F|S3|T.
struct MemLine {
    long long frame = 0;
    int memories = 0;       // MEM_F 1 | MEM_S3 2 | MEM_T 4
    int w[3] = {0, 0, 0};   // F, S3, T: normalised weights, 1/255
    int templ = -1;
    double s3PeriodF = 0;   // S3's view as RhythmSignals passed it: the cycle its bins span (frames), 0 without one
    int s3Nb = 0;           // and its bins
    std::vector<long long> peaks[3];   // each memory's own reading (bins of the record's cycle); empty when absent
};

// A comma-separated list of bins, ascending, each below n ("" for none).
inline std::vector<long long> binList(const std::string& s, int n, const std::string& where) {
    std::vector<long long> out;
    if (s.empty()) return out;
    size_t at = 0;
    for (;;) {
        const size_t comma = s.find(',', at);
        const std::string tok = s.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
        if (tok.empty() || tok.find_first_not_of("0123456789") != std::string::npos)
            throw std::runtime_error(where + ": not a list of bins '" + s + "'");
        const long long j = std::stoll(tok);
        if (j >= n || (!out.empty() && j <= out.back()))
            throw std::runtime_error(where + ": bins '" + s + "' not ascending below " + std::to_string(n));
        out.push_back(j);
        if (comma == std::string::npos) return out;
        at = comma + 1;
    }
}

// The memory dump, one line per record (the same cycle calls, frame for frame). Each memory's reading is on the
// record's cycle (its len bins), present exactly when the memory is, and the record's own bins when it is alone.
inline std::vector<MemLine> parseMemDump(const std::vector<std::string>& lines, const std::vector<Record>& recs,
                                         const std::string& name) {
    if (lines.size() != recs.size())
        throw std::runtime_error(name + ": " + std::to_string(lines.size()) + " memory lines for " +
                                 std::to_string(recs.size()) + " cycle records");
    std::vector<MemLine> out;
    for (size_t i = 0; i < lines.size(); i++) {
        const std::string where = name + ":" + std::to_string(i + 1);
        const std::string& line = lines[i];
        std::vector<std::string> parts;
        for (size_t at = 0;;) {
            const size_t bar = line.find('|', at);
            parts.push_back(line.substr(at, bar == std::string::npos ? std::string::npos : bar - at));
            if (bar == std::string::npos) break;
            at = bar + 1;
        }
        long long f = 0;
        int m = 0, a = 0, b = 0, c = 0, t = 0, nb = 0, used = 0;
        double sp = 0;
        if (parts.size() != 4 ||
            std::sscanf(parts[0].c_str(), "%lld,%d,%d,%d,%d,%d,%lf,%d%n", &f, &m, &a, &b, &c, &t, &sp, &nb, &used) != 8 ||
            used != static_cast<int>(parts[0].size()))
            throw std::runtime_error(where + ": not frame,memories,w_F,w_S3,w_T,template,s3_period,s3_bins|F|S3|T: " +
                                     line);
        if (f != recs[i].frame)
            throw std::runtime_error(where + ": frame " + std::to_string(f) + " against the record's " +
                                     std::to_string(recs[i].frame));
        if (m < 0 || m > 7 || a < 0 || a > 255 || b < 0 || b > 255 || c < 0 || c > 255 || t < -1 || t > 7 ||
            ((m & 4) == 0) != (t == -1) || !(sp >= 0) || nb < 0 || (nb == 0) != (sp == 0) || ((m & 2) && nb == 0))
            throw std::runtime_error(where + ": a malformed memory line: " + line);
        const int w[3] = {a, b, c};
        MemLine ml;
        ml.frame = f;
        ml.memories = m;
        ml.templ = t;
        ml.s3PeriodF = sp;
        ml.s3Nb = nb;
        for (int k = 0; k < 3; k++) {
            ml.w[k] = w[k];
            ml.peaks[k] = binList(parts[1 + k], recs[i].len, where);
            if (!((m >> k) & 1) && (w[k] != 0 || !ml.peaks[k].empty()))
                throw std::runtime_error(where + ": a weight or a reading for a memory that isn't present: " + line);
        }
        for (int k = 0; k < 3; k++)
            if (m == (1 << k) && ml.peaks[k] != recs[i].bins)
                throw std::runtime_error(where + ": memory " + std::to_string(k) +
                                         " alone reads other bins than the record's: " + line);
        out.push_back(std::move(ml));
    }
    return out;
}

inline std::vector<MemLine> readMemDump(const std::string& path, const std::vector<Record>& recs) {
    return parseMemDump(readLines(path), recs, path);
}

// Memory k carried more than half the weight: w_k above the others' sum (w_k > 1 - w_k, read on the dump's 1/255
// steps, so two equal halves, each rounded up to 128, carry neither).
inline bool carried(const MemLine& m, int k) {
    int others = 0;
    for (int j = 0; j < 3; j++) others += j == k ? 0 : m.w[j];
    return PLS_MUTANT == 8 ? 2 * m.w[k] > 255 : m.w[k] > others;
}

// One --pl-gate-dump line: frame,rate,gate_soft,has_q,q,q_soft,has_rep,rep_map,has_peak,peak_map (plan 5.3b).
struct GateLine {
    long long frame = 0;
    double rate = 0;          // the switch rate, per minute (K_gate's)
    bool gateSoft = false;    // K_gate read K_soft
    bool hasQ = false;
    double q = 0;             // RhythmSignals' trust Q at the report
    bool qSoft = false;       // K_q read K_soft (under the run's --pl-q-gate)
    bool hasRep = false, hasPeak = false;
    double rep = 0, peak = 0;   // Q's two map values
};

// The gate dump, one line per record (the same cycle calls, frame for frame). Flags are 0 or 1, the rate >= 0, Q and
// the maps in [0, 1].
inline std::vector<GateLine> parseGateDump(const std::vector<std::string>& lines, const std::vector<Record>& recs,
                                           const std::string& name) {
    if (lines.size() != recs.size())
        throw std::runtime_error(name + ": " + std::to_string(lines.size()) + " gate lines for " +
                                 std::to_string(recs.size()) + " cycle records");
    std::vector<GateLine> out;
    for (size_t i = 0; i < lines.size(); i++) {
        const std::string where = name + ":" + std::to_string(i + 1);
        const std::string& line = lines[i];
        long long f = 0;
        int gs = 0, hq = 0, qs = 0, hr = 0, hp = 0, used = 0;
        double rate = 0, q = 0, rp = 0, pk = 0;
        if (std::sscanf(line.c_str(), "%lld,%lf,%d,%d,%lf,%d,%d,%lf,%d,%lf%n", &f, &rate, &gs, &hq, &q, &qs, &hr, &rp, &hp,
                        &pk, &used) != 10 ||
            used != static_cast<int>(line.size()))
            throw std::runtime_error(where + ": not frame,rate,gate_soft,has_q,q,q_soft,has_rep,rep_map,has_peak,"
                                     "peak_map: " + line);
        if (f != recs[i].frame)
            throw std::runtime_error(where + ": frame " + std::to_string(f) + " against the record's " +
                                     std::to_string(recs[i].frame));
        auto flag = [](int x) { return x == 0 || x == 1; };
        auto unit = [](double x) { return x >= 0.0 && x <= 1.0; };
        if (!flag(gs) || !flag(hq) || !flag(qs) || !flag(hr) || !flag(hp) || !(rate >= 0.0) || !unit(q) || !unit(rp) ||
            !unit(pk))
            throw std::runtime_error(where + ": a malformed gate line: " + line);
        GateLine g;
        g.frame = f;
        g.rate = rate;
        g.gateSoft = gs != 0;
        g.hasQ = hq != 0;
        g.q = q;
        g.qSoft = qs != 0;
        g.hasRep = hr != 0;
        g.rep = rp;
        g.hasPeak = hp != 0;
        g.peak = pk;
        out.push_back(g);
    }
    return out;
}

inline std::vector<GateLine> readGateDump(const std::string& path, const std::vector<Record>& recs) {
    return parseGateDump(readLines(path), recs, path);
}

// Which choice a row's share of cycles on K_soft reads: K_gate's or K_q's.
enum class Soft { NONE, GATE, Q };
inline bool readSoft(const GateLine& g, Soft s) {
    if (s == Soft::NONE) throw std::runtime_error("a share of K_soft for a row without a gate");
    return s == Soft::GATE || PLS_MUTANT == 9 ? g.gateSoft : g.qSoft;
}

// The windows [s, s + WIN_S] that lie in [t, t + span] (plan 4b's after_mask, 15 s after a boundary).
inline std::vector<bool> afterMask(const std::vector<double>& starts, double t, double span = AFTER_BREAK_S) {
    std::vector<bool> m(starts.size(), false);
    for (size_t i = 0; i < starts.size(); i++)
        m[i] = starts[i] >= t - 1e-9 && starts[i] + blinky_scoring::WIN_S <= t + span + 1e-9;
    return m;
}

// The run's length on the frame clock (s): its whole spectral frames (the PCM's samples / 256) / 62.5, the end of
// what the harness heard (the frame dump's last row ends there).
inline double runSeconds(long long pcmBytes) {
    if (pcmBytes <= 0 || pcmBytes % 2 != 0) throw std::runtime_error("a PCM of " + std::to_string(pcmBytes) + " bytes");
    return static_cast<double>(pcmBytes / 2 / SAMPLES_PER_FRAME) / FRAMES_PER_S;
}

}  // namespace plc
