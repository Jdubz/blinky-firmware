#pragma once
// The hit nudge's reports as an ESP32-S3 streamed them ("nud", blinky-things/audio/HitNudge.h write()), read, checked and
// applied to the same run's lock cycles. Used by nudge_chip.cpp; known answers and must-fail mutants (NC_MUTANT 1-9, 0 in
// every real build): test_nudge_chip.cpp. Malformed input throws.
//   1 an added prediction at the place itself, 2 the lock's kept answers dropped where the say drops nothing,
//   3 the bins of a place not wrapped, 4 a place the chip didn't finish taken as empty,
//   5 a moved addition on a place the lock predicts, 6 the additions not moved,
//   7 a correction in force before its place was computed, 8 a withdrawn hit kept, 9 a hit said on two lines counted twice.
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../blinky-things/audio/HitNudge.h"
#include "blinky_scoring/json.h"
#include "pl_cycles.h"

#ifndef NC_MUTANT
#define NC_MUTANT 0
#endif

namespace nchip {
using blinky_scoring::json::Value;

struct Report {
    long long cycle = 0, frame = 0;
    double startFrames = 0, width = 0, evidence = 0;
    int places = 0, done = 0;
    unsigned own = 0, say = 0;
    std::vector<double> chance, offset;   // of each place done; frames from the place
    double stepUs = 0;
};

inline int hexAt(const std::string& s, size_t i, int digits, const std::string& where) {
    int v = 0;
    for (int k = 0; k < digits; k++) {
        const char c = s.at(i + static_cast<size_t>(k));
        const int d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
        if (d < 0) throw std::runtime_error(where + ": not hex: " + s);
        v = 16 * v + d;
    }
    return v;
}
inline Report parse(const Value& v, const std::string& where) {
    if (!v.is_array() || v.size() != 12) throw std::runtime_error(where + ": not a nudge report");
    const auto& a = v.as_array();
    for (size_t i : {0, 1, 2, 3, 4, 5, 6, 7, 8, 11}) if (!a[i].is_int()) throw std::runtime_error(where + ": not an integer in a nudge report");
    if (!a[9].is_string() || !a[10].is_string()) throw std::runtime_error(where + ": no places in a nudge report");
    Report r;
    const auto n = [&](size_t i) { return a[i].as_number(); };
    r.cycle = static_cast<long long>(n(0)), r.frame = static_cast<long long>(n(1));
    r.startFrames = n(1) + n(2) / plc::Q16, r.width = n(3) / plc::Q16, r.evidence = n(4) / 8192.0;
    r.places = static_cast<int>(n(5)), r.done = static_cast<int>(n(6));
    r.own = static_cast<unsigned>(n(7)), r.say = static_cast<unsigned>(n(8)), r.stepUs = n(11);
    const std::string c = a[9].as_string(), o = a[10].as_string();
    const size_t d = static_cast<size_t>(r.done);
    if (r.places < 1 || r.places > 32 || r.done < 0 || r.done > r.places || c.size() != 4 * d || o.size() != 2 * d) throw std::runtime_error(where + ": a nudge report of another length");
    for (size_t j = 0; j < d; j++) {
        r.chance.push_back(hexAt(c, 4 * j, 4, where) / 65535.0);
        const int b = hexAt(o, 2 * j, 2, where);
        r.offset.push_back((b > 127 ? b - 256 : b) / 16.0);
    }
    return r;
}
// By cycle number. A report sent again (the stream re-armed) must be the same one.
inline std::map<long long, Report> reports(const std::vector<Value>& column, const std::string& where) {
    std::map<long long, Report> out;
    std::map<long long, std::string> text;
    for (const Value& v : column) {
        if (v.is_null()) continue;
        const Report r = parse(v, where);
        const std::string t = blinky_scoring::json::dump(v);
        if (!out.emplace(r.cycle, r).second && text[r.cycle] != t) throw std::runtime_error(where + ": cycle " + std::to_string(r.cycle) + " reported twice, differently");
        text[r.cycle] = t;
    }
    return out;
}

inline int placeOf(long long bin, int len, int places) {
    const int j = static_cast<int>(std::lround(static_cast<double>(bin) / len * places));
    return NC_MUTANT == 3 ? j : j % places;
}
// The lock's own answers at each place, from its record. The chip's must be the same.
inline unsigned ownOf(const plc::Record& r, int places) {
    unsigned m = 0;
    for (long long b : r.bins) m |= 1u << (placeOf(b, r.len, places) & 31);
    return m;
}
// Is the say the rule's on what the chip reports? Its chance and evidence are rounded: right if either side of them is.
inline bool sayHolds(const Report& r, const hitnudge::Say& rule) {
    for (int j = 0; j < r.done; j++) {
        const bool own = (r.own >> j) & 1u, says = (r.say >> j) & 1u;
        const double p = r.chance[static_cast<size_t>(j)], e = 1.0 / 65535, v = 1.0 / 8192;
        bool any = false;
        for (double dp : {-e, 0.0, e}) for (double dv : {-v, 0.0, v}) any = any || rule.predicts(own, std::min(1.0, std::max(0.0, p + dp)), std::max(0.0, r.evidence + dv)) == says;
        if (!any) return false;
    }
    return true;
}
// The cycle's predictions with the say, frames from its start, ascending: a kept one keeps the lock's time, an added one
// goes where its hits were heard. A place the chip didn't finish keeps the lock's answer.
inline std::vector<double> predictions(const plc::Record& r, const Report& n) {
    std::vector<double> out;
    for (long long b : r.bins) {
        const int j = placeOf(b, r.len, n.places);
        if ((j >= n.done && NC_MUTANT != 4) || (j < n.done && ((n.say >> j) & 1u) && NC_MUTANT != 2)) out.push_back(static_cast<double>(b) / r.len * r.periodFrames());
    }
    for (int j = 0; j < n.done; j++)
        if (((n.say >> j) & 1u) && !((n.own >> j) & 1u)) out.push_back(j * n.width + (NC_MUTANT == 1 ? 0.0 : n.offset[static_cast<size_t>(j)]));
    std::sort(out.begin(), out.end());
    return out;
}
// The control for the additions: as many, each at a place drawn from all the done ones the lock leaves empty. What it gains
// is what predicting more gains, wherever it is.
template <class Rng>
Report moved(Report n, Rng& rng) {
    std::vector<int> open;
    int added = 0;
    for (int j = 0; j < n.done; j++) {
        const bool own = (n.own >> j) & 1u, says = (n.say >> j) & 1u;
        if (!own || NC_MUTANT == 5) open.push_back(j);
        if (!own && says && NC_MUTANT != 6) added++, n.say &= ~(1u << j);
    }
    for (int k = 0; k < added; k++) {
        const auto i = static_cast<size_t>(rng.integers(0, static_cast<long long>(open.size())));
        n.say |= 1u << open[i];
        open.erase(open.begin() + static_cast<long>(i));
    }
    return n;
}

// ---- what was announced in time ----
// A stream line: the frame it was read at, and the frame of the next hit it names (sf + pln).
struct Line { long long frame = 0; double at = 0; bool has = false; };

// The hits that came as announced, frames: a line's next hit counts once its time has passed with no line withdrawing it.
inline std::vector<double> came(const std::vector<Line>& lines) {
    std::vector<double> out;
    for (size_t i = 0; i + 1 < lines.size(); i++) {
        const Line &l = lines[i], &n = lines[i + 1];
        if (!l.has) continue;
        const bool due = static_cast<double>(n.frame) >= l.at - 0.06;   // pln has one decimal
        if (!due && !(NC_MUTANT == 8 && (!n.has || std::fabs(n.at - l.at) > 0.5))) continue;
        if (!out.empty() && l.at - out.back() < 0.6 && NC_MUTANT != 9) continue;   // bins are a frame apart
        out.push_back(l.at);
    }
    return out;
}
inline PatternLockSignal::Record chipRecord(const plc::Record& r) {
    PatternLockSignal::Record o = {};
    o.cycle = static_cast<uint32_t>(r.cycle), o.frame = static_cast<uint32_t>(r.frame);
    o.backQ = static_cast<int32_t>(r.backQ), o.pQ = static_cast<int32_t>(r.pQ), o.len = static_cast<int16_t>(r.len);
    for (long long b : r.bins) o.mask[b >> 3] = static_cast<uint8_t>(o.mask[b >> 3] | (1u << (b & 7)));
    return o;
}
// The lines the firmware's rule (hitnudge::Announced) gives at the same frames: place j is corrected from frame report + j
// on, one a frame. says: the reports to correct with; none: the lock's own hits. cycles in order.
inline std::vector<Line> announced(const std::vector<plc::Record>& cycles, const std::map<long long, Report>& says, const std::vector<Line>& at) {
    std::vector<Line> out;
    hitnudge::Announced a;
    size_t c = 0;           // cycles begun
    int done = 0;
    const Report* r = nullptr;
    for (const Line& l : at) {
        Line x;
        x.frame = l.frame;
        auto correct = [&](long long until) {
            for (; r && done < r->done && (cycles[c - 1].frame + done <= until || NC_MUTANT == 7); done++)
                a.correct(done, r->places, r->width, (r->own >> done) & 1u, (r->say >> done) & 1u, r->offset[static_cast<size_t>(done)]);
        };
        while (c < cycles.size() && cycles[c].frame <= l.frame) {
            a.start(chipRecord(cycles[c]));
            const auto it = says.find(cycles[c].cycle);
            r = it != says.end() && it->second.frame == cycles[c].frame ? &it->second : nullptr;
            c++, done = 0;
        }
        correct(l.frame);
        float next = 0;
        x.has = c > 0 && a.next(static_cast<uint32_t>(l.frame), next);
        x.at = static_cast<double>(l.frame) + static_cast<double>(next);
        out.push_back(x);
    }
    return out;
}
// The share of two lists' hits that pair within 0.2 frame: 2 x pairs / all.
inline double alike(const std::vector<double>& a, const std::vector<double>& b) {
    size_t i = 0, j = 0, n = 0;
    while (i < a.size() && j < b.size()) {
        const double d = a[i] - b[j];
        if (std::fabs(d) <= 0.2) n++, i++, j++;
        else (d < 0 ? i : j)++;
    }
    return a.empty() && b.empty() ? 1 : 2.0 * static_cast<double>(n) / static_cast<double>(a.size() + b.size());
}
}  // namespace nchip
