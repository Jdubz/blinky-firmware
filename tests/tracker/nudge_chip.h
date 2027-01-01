#pragma once
// The hit nudge's reports as an ESP32-S3 streamed them ("nud", blinky-things/audio/HitNudge.h write()), read, checked and
// applied to the same run's lock cycles. Used by nudge_chip.cpp; known answers and must-fail mutants (NC_MUTANT 1-7, 0 in
// every real build): test_nudge_chip.cpp. Malformed input throws.
//   1 an added prediction at the place itself, 2 the lock's kept answers dropped where the say drops nothing,
//   3 the bins of a place not wrapped, 4 a place the chip didn't finish taken as empty,
//   5 a moved addition on a place the lock predicts, 6 the additions not moved,
//   7 an addition before the seam left ahead of the cycle.
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../blinky-things/audio/HitNudgeRule.h"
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

// The lock's own answers at each place, from its record. The chip's must be the same.
inline unsigned ownOf(const plc::Record& r, int places) {
    unsigned m = 0;
    for (long long b : r.bins) m |= 1u << (r.placeOf(b, places, NC_MUTANT != 3) & 31);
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
        const int j = r.placeOf(b, n.places, NC_MUTANT != 3);
        if ((j >= n.done && NC_MUTANT != 4) || (j < n.done && ((n.say >> j) & 1u) && NC_MUTANT != 2)) out.push_back(static_cast<double>(b) / r.len * r.periodFrames());
    }
    for (int j = 0; j < n.done; j++)
        if (((n.say >> j) & 1u) && !((n.own >> j) & 1u)) {
            double at = j * n.width - plc::SEAM + (NC_MUTANT == 1 ? 0.0 : n.offset[static_cast<size_t>(j)]);
            if (at < 0.0 && NC_MUTANT != 7) at += r.periodFrames();   // before the seam: the cycle's end, as the lock's bins
            out.push_back(at);
        }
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
}  // namespace nchip
