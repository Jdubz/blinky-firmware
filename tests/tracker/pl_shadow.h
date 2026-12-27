#pragma once
// The pattern lock's shadow record replayed (docs/COUPLED_RHYTHM_PLAN_2026_12.md Part C, "The shadow stream"): each
// cycle report's "pls" (blinky-things/audio/PatternLockSignal.h, Shadow and writeShadow; the host harness's
// --pl-shadow) read, checked against the cycle record ("plr") it was sent with, and each expert of the lock rebuilt as
// cycle records, so the corpus's C++ scorer scores any of them on the chips' own inputs. Read by tests/tracker/chip_pl.cpp
// (--shadow) and tests/tracker/pl_study.cpp (--screen shadow); tested by tests/tracker/test_pl_shadow_replay.cpp.
//
// **The text** (writeShadow): [cycle, frame, backQ, pQ, memBias, gate, 6 x (len, "mask"), from, to, dropped,
// [back, kind, vp, ...]]: the six experts SNARE, SOFT, MEM, F, S3, C (K_snare's, K_soft's and K_mem's predictions, and
// K_mem's memories each alone, length 0 when absent), gate bit 0 K_gate's choice (K_soft) and bit 1 K_q's, the events
// at frames in (from, to] (to = frame - LATE; from a uint32_t frame, so a first report's may wrap below 0), each `back`
// frames before the report, kind 1 a gated kick event, 2 a stage D event, vp the hit score's p of the candidate at its
// frame in 1/255 or -1 without one; `dropped` past 32.
//
// **The experts** (EXPERTS): the six as sent, then K_gate and K_q, each SOFT's or SNARE's by its gate bit. An expert's
// cycles are the records' with its bins and length: the same start and period, so the scorer places them as the
// record's (a memory absent: no times, it abstains).
//
// **The checks** (each throws, CLAUDE.md "No Silent Fallbacks"): a shadow of the wrong shape (field count, types,
// lengths 1..264 for the predictions and 0..264 for the memories, masks, the events' kinds, vp, order and window); a
// shadow of another cycle than its record (cycle, frame, backQ, pQ); the record's variant, when it is an expert
// (K_snare, K_soft, K_mem, K_gate, K_q), with other bins or length than the record's own (the shadow is the record's
// own computation: PatternLockSignal::onCycle); consecutive reports whose event windows don't tile (each from the
// last one's to, unless it reached EV_REACH back).
//
// Must-fail mutants (SHD_MUTANT, built by tests/tracker/test_chip_pl.sh; 0 in every real build): 1 K_gate's choice read
// from K_q's bit, 2 an event's frame from `to` instead of the report frame, 3 the shadows paired with the records in
// order (not by line), 4 the record's own variant not checked against its expert, 5 the windows' tiling not checked.

#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "audio/PatternLockSignal.h"
#include "blinky_scoring/json.h"
#include "blinky_scoring/pattern_lock_score.h"
#include "chip_pl.h"
#include "pl_cycles.h"

#ifndef SHD_MUTANT
#define SHD_MUTANT 0
#endif

namespace shd {

namespace bs = blinky_scoring;
using bs::json::Value;
typedef PatternLockSignal PL;

enum Expert { SNARE = 0, SOFT = 1, MEM = 2, F = 3, S3 = 4, C = 5, GATE = 6, Q = 7, EXPERTS = 8 };
constexpr int SENT = PL::Shadow::EXPERTS;   // the experts the text carries (SNARE..C)
static_assert(SENT == 6 && (int)PL::Shadow::SNARE == (int)SNARE && (int)PL::Shadow::C == (int)C, "the firmware's experts in order");
constexpr int FIELDS = 6 + 2 * SENT + 4;

inline const char* expertName(int e) {
    static const char* const names[EXPERTS] = {"K_snare", "K_soft", "K_mem", "F", "S3", "C", "K_gate", "K_q"};
    if (e < 0 || e >= EXPERTS) throw std::runtime_error("no expert " + std::to_string(e));
    return names[e];
}

// The expert a variant's prediction is (-1: K, K_freeze and K_hold, which the shadow doesn't carry).
inline int expertOf(int variant) {
    switch (variant) {
        case PL::K_SNARE: return SNARE;
        case PL::K_SOFT: return SOFT;
        case PL::K_MEM: return MEM;
        case PL::K_GATE: return GATE;
        case PL::K_Q: return Q;
        default: return -1;
    }
}

struct Event {
    long long frame = 0;   // the event's frame (the report frame less its back)
    int kind = 0;          // PL::Shadow::EV_KICK | EV_SNARE
    int vp = -1;           // the candidate's p at its frame, 1/255; -1 without one
};

struct Shadow {
    long long cycle = 0, frame = 0, backQ = 0, pQ = 0;
    int memBias = 0, gate = 0;
    std::array<int, SENT> len{};
    std::array<std::vector<long long>, SENT> bins;
    long long from = 0, to = 0, dropped = 0;
    std::vector<Event> events;
};

// One "pls" value. `where` names it in errors, `line` is its text there.
inline Shadow parseShadowValue(const Value& v, const std::string& where, const std::string& line) {
    auto bad = [&](const std::string& why) { return std::runtime_error(where + ": a shadow record " + why + ": " + line); };
    if (!v.is_array() || v.size() != static_cast<size_t>(FIELDS))
        throw bad("must be an array of " + std::to_string(FIELDS) + " fields");
    const auto& a = v.as_array();
    auto i64 = [&](int i) {
        if (!a[i].is_int()) throw bad("has field " + std::to_string(i) + " not an integer");
        return static_cast<long long>(a[i].as_number());
    };
    Shadow s;
    s.cycle = i64(0);
    s.frame = i64(1);
    s.backQ = i64(2);
    s.pQ = i64(3);
    const long long bias = i64(4), gate = i64(5);
    if (s.cycle < 1 || s.frame < 0 || s.pQ <= 0 || bias < 0 || bias > PL::MEM_BIAS_MAX || gate < 0 || gate > 3)
        throw bad("is malformed");
    s.memBias = static_cast<int>(bias);
    s.gate = static_cast<int>(gate);
    for (int e = 0; e < SENT; e++) {
        const long long n = i64(6 + 2 * e);
        if (n < (e < F ? 1 : 0) || n > plc::MAX_BINS) throw bad(std::string("has ") + expertName(e) + "'s length " + std::to_string(n));
        if (!a[7 + 2 * e].is_string()) throw bad("has a mask that isn't a string");
        s.len[e] = static_cast<int>(n);
        try {
            s.bins[e] = plc::maskBins(a[7 + 2 * e].as_string(), s.len[e]);
        } catch (const std::exception& x) {
            throw bad(std::string(expertName(e)) + "'s " + x.what());
        }
    }
    // the firmware's frames are uint32_t: a first report's from, EV_REACH before an early `to`, wraps below 0
    const long long from = i64(6 + 2 * SENT);
    s.to = i64(7 + 2 * SENT);
    s.dropped = i64(8 + 2 * SENT);
    if (from < 0 || from > 0xFFFFFFFFLL) throw bad("has its events' from out of range");
    const long long width = (s.to - from) & 0xFFFFFFFFLL;
    s.from = s.to - width;
    if (s.to != s.frame - PL::LATE || width > PL::EV_REACH || s.dropped < 0)
        throw bad("has its events' window (" + std::to_string(from) + ", " + std::to_string(s.to) + "] wrong");
    const Value& ev = a[9 + 2 * SENT];
    if (!ev.is_array() || ev.size() % 3 != 0 || ev.size() / 3 > static_cast<size_t>(PL::Shadow::EVENTS))
        throw bad("has its events not triples (at most " + std::to_string(PL::Shadow::EVENTS) + ")");
    if (s.dropped && ev.size() / 3 != static_cast<size_t>(PL::Shadow::EVENTS)) throw bad("dropped events below 32");
    const auto& e = ev.as_array();
    for (size_t k = 0; k < e.size(); k += 3) {
        for (size_t j = k; j < k + 3; j++)
            if (!e[j].is_int()) throw bad("has an event field that isn't an integer");
        Event x;
        const long long back = static_cast<long long>(e[k].as_number());
        x.frame = (SHD_MUTANT == 2 ? s.to : s.frame) - back;
        x.kind = static_cast<int>(e[k + 1].as_number());
        x.vp = static_cast<int>(e[k + 2].as_number());
        if (back < 0 || x.kind < 1 || x.kind > 3 || x.vp < -1 || x.vp > PL::P_UNIT)
            throw bad("has an event out of range");
        if (x.frame <= s.from || x.frame > s.to) throw bad("has an event outside its window");
        if (!s.events.empty() && x.frame <= s.events.back().frame) throw bad("has its events out of order");
        s.events.push_back(x);
    }
    return s;
}

inline Shadow parseShadow(const std::string& line, const std::string& where) {
    Value v;
    try {
        v = bs::json::parse(line);
    } catch (const std::exception& e) {
        throw std::runtime_error(where + ": a shadow record that isn't JSON (" + e.what() + "): " + line);
    }
    return parseShadowValue(v, where, line);
}

// The harness's --pl-shadow file: one shadow per line, a line per record. Throws on an empty file.
inline std::vector<Shadow> readShadows(const std::string& path) {
    const std::vector<std::string> lines = plc::readLines(path);
    if (lines.empty()) throw std::runtime_error(path + ": no shadow records");
    std::vector<Shadow> out;
    for (size_t i = 0; i < lines.size(); i++) out.push_back(parseShadow(lines[i], path + ":" + std::to_string(i + 1)));
    return out;
}

// Expert e's bins and length in a shadow (K_gate's and K_q's by their gate bits).
inline int sentExpert(const Shadow& s, int e) {
    if (e == GATE) return (s.gate & (SHD_MUTANT == 1 ? PL::Shadow::Q_SOFT : PL::Shadow::GATE_SOFT)) ? SOFT : SNARE;
    if (e == Q) return (s.gate & PL::Shadow::Q_SOFT) ? SOFT : SNARE;
    if (e < 0 || e >= SENT) throw std::runtime_error("no expert " + std::to_string(e));
    return e;
}

// A shadow against the record it was sent with: the same cycle, and the record's own prediction its expert's.
inline void checkPair(const plc::Record& r, const Shadow& s, const std::string& where) {
    if (r.cycle != s.cycle || r.frame != s.frame || r.backQ != s.backQ || r.pQ != s.pQ)
        throw std::runtime_error(where + ": the shadow of cycle " + std::to_string(s.cycle) + " at frame " +
                                 std::to_string(s.frame) + " sent with the record of cycle " + std::to_string(r.cycle) +
                                 " at frame " + std::to_string(r.frame));
    const int e = expertOf(r.variant);
    if (e < 0 || SHD_MUTANT == 4) return;
    const int k = sentExpert(s, e);
    if (s.len[k] != r.len || s.bins[k] != r.bins)
        throw std::runtime_error(where + ": cycle " + std::to_string(r.cycle) + ": the shadow's " + expertName(e) +
                                 " isn't the record's own prediction (variant " + std::to_string(r.variant) + ")");
}

// The record with expert e's bins and length (len 0: an absent memory, which abstains).
inline plc::Record expertRecord(const plc::Record& r, const Shadow& s, int e) {
    plc::Record x = r;
    const int k = sentExpert(s, e);
    x.len = s.len[k];
    x.bins = s.bins[k];
    return x;
}

// Consecutive reports (cycle numbers one apart) whose event windows don't tile: each from the last one's to, unless it
// reached EV_REACH back (a longer gap). 0 under mutant 5.
inline long long untiled(const std::vector<const Shadow*>& s) {
    long long n = 0;
    for (size_t i = 1; i < s.size(); i++)
        if (s[i]->cycle == s[i - 1]->cycle + 1 && s[i]->from != s[i - 1]->to && s[i]->to - s[i]->from != PL::EV_REACH)
            n++;
    return SHD_MUTANT == 5 ? 0 : n;
}

// ---- a chip's capture (chip_pl --shadow) ----

// The capture's records (cpl::records: a record sent again read once) and each one's shadow, the "pls" on its own line
// (none: the shadow wasn't on yet, or this report came before its store). Throws on a pls without its record, or one of
// another cycle than its record's.
struct ChipShadows {
    std::vector<cpl::ChipRecord> recs;
    std::vector<std::optional<Shadow>> sh;   // per record
};
inline ChipShadows chipShadows(const std::vector<Value>* plr, const std::vector<Value>* pls, const std::string& where) {
    ChipShadows out;
    out.recs = cpl::records(plr, where);
    if (!pls) throw std::runtime_error(where + ": no shadow records (\"pls\"): the run had plshadow off");
    for (size_t i = 0; i < pls->size(); i++)
        if (!(*pls)[i].is_null() && (!plr || (*plr)[i].is_null()))
            throw std::runtime_error(where + " line " + std::to_string(i) + ": a shadow record without its cycle record");
    size_t next = 0;   // mutant 3: the shadows in order, whatever their line
    for (const auto& r : out.recs) {
        size_t line = r.line;
        if (SHD_MUTANT == 3) {
            while (next < pls->size() && (*pls)[next].is_null()) next++;
            line = next++;
        }
        const Value* v = line < pls->size() ? &(*pls)[line] : nullptr;
        if (!v || v->is_null()) {
            out.sh.push_back(std::nullopt);
            continue;
        }
        const std::string w = where + " line " + std::to_string(line);
        Shadow s = parseShadowValue(*v, w, bs::json::dump(*v));
        checkPair(r.r, s, w);
        out.sh.push_back(std::move(s));
    }
    return out;
}

struct ExpertScore {
    long long cycles = 0, present = 0;   // the shadowed records, and those where the expert was present (len > 0)
    bs::RunScore rs;
};

struct ShadowScore {
    std::string chip;
    std::optional<std::string> error;
    cpl::ChipScore plr;   // chip_pl's own score of the records
    long long shadowed = 0, unshadowed = 0, events = 0, dropped = 0, untiledN = 0;
    int memBias = -1;
    int own = -1;            // the unit's variant's expert (-1: none)
    bool ownExact = false;   // its replayed score is the record's, exactly
    std::array<ExpertScore, EXPERTS> ex;
};

// Every expert of one chip's run, on chip_pl's clock, span and lost spans (cpl::scoreChip's): the records without a
// shadow may only lead (the first REC_SWITCH: plshadow took effect at the chip's next report); there the record's own
// variant's expert reads the record's bins (its shadow's, by checkPair) and every other expert abstains (the cycle, no
// bins: the scorer's lock state starts from the first cycle, so a cycle left out would move it). The unit's variant's
// expert must score exactly what the records score (chip_pl's sig).
inline ShadowScore scoreShadowChip(const cpl::Unit& u, const std::string& chip, const Value& entry, const bs::Truth& truth) {
    ShadowScore out;
    out.chip = chip;
    out.plr = cpl::scoreChip(u, chip, entry, truth);
    if (out.plr.error) {
        out.error = *out.plr.error;
        return out;
    }
    const std::string where = u.file + " " + chip;
    const Value& cap = cpl::member(entry, "capture", where);
    const ChipShadows cs = chipShadows(cpl::column(cap, "plr", where), cpl::column(cap, "pls", where), where);
    auto fail = [&](const std::string& e) {
        out.error = "shadow record: " + e;
        return out;
    };
    std::vector<const Shadow*> shs;
    for (size_t i = 0; i < cs.recs.size(); i++) {
        if (!cs.sh[i]) {
            out.unshadowed++;
            if (!shs.empty() || i >= static_cast<size_t>(cpl::REC_SWITCH))
                return fail("cycle " + std::to_string(cs.recs[i].r.cycle) + " without its shadow after the run's first " +
                            std::to_string(cpl::REC_SWITCH));
            continue;
        }
        const Shadow& s = *cs.sh[i];
        if (out.memBias >= 0 && s.memBias != out.memBias) return fail("plmembias changed mid-run");
        out.memBias = s.memBias;
        out.events += static_cast<long long>(s.events.size());
        out.dropped += s.dropped;
        shs.push_back(&s);
    }
    out.shadowed = static_cast<long long>(shs.size());
    if (shs.size() < 2) return fail(std::to_string(shs.size()) + " shadowed records");
    out.untiledN = untiled(shs);
    if (out.untiledN) return fail(std::to_string(out.untiledN) + " consecutive reports whose event windows don't tile");
    long long skipped = 0;
    const bs::Truth t = cpl::withoutSpans(truth, cpl::lostSpans(cs.recs, out.plr.clock), skipped);
    for (int e = 0; e < EXPERTS; e++) {
        // a leading record without its shadow: the record's own bins for its variant's expert (what its shadow would
        // carry, checkPair), else it abstains (its cycle, no bins): every expert on the records' cycles
        std::vector<cpl::ChipRecord> recs = cs.recs;
        for (size_t i = 0; i < recs.size(); i++) {
            if (cs.sh[i]) {
                recs[i].r = expertRecord(cs.recs[i].r, *cs.sh[i], e);
                out.ex[e].present += recs[i].r.len > 0 ? 1 : 0;
            } else if (expertOf(recs[i].r.variant) != e) {
                recs[i].r.len = 0;
                recs[i].r.bins.clear();
            }
        }
        out.ex[e].cycles = static_cast<long long>(recs.size());
        out.ex[e].rs = bs::score_cycles(cpl::recordCycles(recs, out.plr.clock).sig, t, out.plr.tFrom, out.plr.end);
    }
    out.own = expertOf(u.row.variant);
    if (out.own >= 0) {
        out.ownExact = bs::json::dump(out.ex[out.own].rs.as_dict(false)) == bs::json::dump(out.plr.sig.as_dict(false));
        if (!out.ownExact)
            return fail(std::string("the replayed ") + expertName(out.own) + " doesn't score the records' own PL exactly");
    }
    return out;
}

}  // namespace shd
