#pragma once
// The pattern lock signal as the box's chips ran it (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.27 and 5.3; the owner,
// 2026-12-09: "only the real chip" measures success): one box unit's bundle read, each chip's cycle records ("plr")
// placed on the labels' clock and scored by the corpus's C++ scorer (blinky_scoring::score_cycles), and the rows
// grouped for a paired comparison. Read by tests/tracker/chip_pl.cpp; tested by tests/tracker/test_chip_pl.cpp.
//
// A port of the record rows of the retired tests/tracker/chip_pattern_lock.py (deleted in 18bf6d9b, #561): its
// load_captures, column, run_lag_s, track_clock/to_track, records, frame_clock, record_cycles, lost_spans, in_spans,
// record_rows and score_run's span, rule for rule. Not ported (diagnostics that decide nothing): the pln rebuild and
// its phase-wrap cycles, h = 2 and 4, the bar null, the lock flips, the per-run diagnostics, the picker's margin and
// the lag search.
//
// **The bundle** (blinky_time blinky-server testing/pattern_lock.py, `bundle`/`write_bundle`, schema
// chip-pattern-lock/1): one unit (a track, a row and a run: unit {track, variant, run, mem_bias for K_mem}) with what
// ran (job, sha, version, variant_name, seek_s, duration_ms, track_s) and per chip, by its platform's public name, its
// raw capture (the music stream's columns `music.t` and `music.fields`, the measured audio start, the host clock's
// drift) and the box's drum score. A row is a variant and, for K_mem, its bias b (`set plmembias`, plan 5.3). A job of
// configs has unit {track, config, settings, run} instead: the row is the config's name.
//
// **The clocks.** A line's time on the track clock is t - lag + seek, the firmware clock's drift across the run (the
// capture's clock.drift_ms) spread linearly over it; the lag is the run's measured audio start for the chip's
// platform (audio_start.lag_ms), else the box scorer's searched lag (said so: lagSource), else the run fails. Each
// line's `sf` is the frame its `pln` counts from, so each line gives the chip's frame clock against the track clock,
// late by its print delay: the clock is the lower envelope of (line time - sf x FRAME_S), its minimum over
// CLOCK_CHUNK_S chunks (of at least CLOCK_MIN_LINES lines) fitted by a least-squares line (the chip's crystal against
// the host's); an envelope chunk further than CLOCK_TOL_S from the line fails the run.
//
// **The cycles.** Each record (PatternLockSignal::writeRecord: [cycle, variant, frame, backQ, pQ, lock, len, "mask",
// foldLen, "fold", foldLock]; a record sent again on the next line read once) is a cycle on the track clock, start
// c0 + (frame - backQ / 65536) (1 + c1) FRAME_S, period pQ / 65536 (1 + c1) FRAME_S, bin j of len at j / len of the
// period (the scorer's `place`): the variant's signal ("sig") and the chip's fold ("fold", the reference; a fold with
// no pattern abstains), on the same cycles.
//
// **The checks** (each fails the run, never the job): at least 2 records; cycle numbers and report frames rising; at
// most RECORD_LOSS_MAX of the cycles lost (the box's hardware check's limit); every record after the first REC_SWITCH
// on the unit's variant (the switch takes effect at the chip's next report); the frame clock. Lost cycles below the
// limit skip their span (from the end of the cycle before the gap to the start of the one after it): the anchors
// there are neither hits nor misses (don't-care), for both predictors alike.
//
// **The score**, score_cycles' (chip_pattern_lock.score_run's composition): from WARMUP_S after the run's start
// (seek + WARMUP_S) to the end of what the chip heard (seek + duration - lag), at h = 1, against the exact rot-16ths
// chance level, both readings.
//
// Every malformed input throws (CLAUDE.md, "No Silent Fallbacks"): another schema, a missing or mistyped field, a
// unit whose meta disagree (the variant's name, K_mem without its bias or a bias on another variant, the meta's bias
// against the unit's, the asset's name against the unit), columns of another length than the lines', a record of the
// wrong shape or a duplicate that differs.
//
// Must-fail mutants (CPL_MUTANT, built by tests/tracker/test_chip_pl.sh; 0 in every real build): 1 the lag's sign
// flipped, 2 the seek ignored, 3 the frame clock from every line's offset (the mean delay, not the earliest), 4 the
// drift ignored, 5 the lost cycles' span not skipped, 6 a record sent again read twice, 7 the variant checked from the
// first record (no switch allowance), 8 the scored span to seek + duration (the lag left out of its end), 9 no limit
// on lost records, 10 a track's runs pooled in the comparison (each run its own unit), 11 gzip's exit status ignored (a
// truncated bundle read as its prefix), 12 a config row's own variant ignored, 13 the latency check without the lag
// taken off, 14 the bar null left out.

#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "audio/PatternLockSignal.h"
#include "blinky_scoring/json.h"
#include "blinky_scoring/pattern_lock_score.h"
#include "pl_cycles.h"
#include "study_stats.h"

#ifndef CPL_MUTANT
#define CPL_MUTANT 0
#endif

extern char** environ;

namespace cpl {

namespace bs = blinky_scoring;
using bs::json::Value;

constexpr const char* SCHEMA = "chip-pattern-lock/1";
constexpr double FRAME_S = 0.016;          // a spectral frame: 256 samples at 16 kHz (sf's and pln's unit)
constexpr double WARMUP_S = 10.0;          // run_tracker_eval.WARMUP_S, from the run's own start
constexpr double CLOCK_CHUNK_S = 5.0;      // the frame clock's envelope: the earliest line in each chunk
constexpr int CLOCK_MIN_LINES = 20;        // a chunk counts with at least this many lines
constexpr double CLOCK_TOL_S = 0.008;      // half a frame: a chunk further than this from the line fails the run
constexpr double RECORD_LOSS_MAX = 0.05;   // blinky_time's hardware check (PLR_LOST_MAX)
constexpr int REC_SWITCH = 2;              // records before the variant switch takes effect

// PatternLockSignal::Variant's names (the harness's --pl-variant names, the box's VARIANTS)
inline const char* variantName(int v) {
    static const char* const names[] = {"K", "K_freeze", "K_hold", "K_snare", "K_soft", "K_gate", "K_mem", "K_q"};
    static_assert(sizeof names / sizeof names[0] == PatternLockSignal::VARIANTS, "a name per variant");
    if (v < 0 || v >= PatternLockSignal::VARIANTS) throw std::runtime_error("no variant " + std::to_string(v));
    return names[v];
}

// ---- a row: a variant and, for K_mem, its bias ----

struct Row {
    int variant = 0;
    int bias = -1;   // K_mem's b; -1 for every other variant
    std::string config = {};   // a config row's name: the whole row then (its variant is its bundles')
    bool operator<(const Row& o) const {
        if (config != o.config) return config < o.config;
        if (!config.empty()) return false;
        return variant != o.variant ? variant < o.variant : bias < o.bias;
    }
    bool operator==(const Row& o) const { return !(*this < o) && !(o < *this); }
    std::string name() const {
        if (!config.empty()) return "config:" + config;
        return std::string(variantName(variant)) + (bias >= 0 ? ":b" + std::to_string(bias) : "");
    }
};

// "K_gate", "K_mem:b7": K_mem needs its bias (0..16), every other variant takes none.
// "config:full": the job's config of that name.
inline Row parseRow(const std::string& s) {
    if (s.rfind("config:", 0) == 0) {
        Row c;
        c.config = s.substr(7);
        if (c.config.empty()) throw std::runtime_error("a row '" + s + "': no config name");
        return c;
    }
    const size_t colon = s.find(':');
    const std::string v = s.substr(0, colon);
    Row r;
    r.variant = -1;
    for (int k = 0; k < PatternLockSignal::VARIANTS; k++)
        if (v == variantName(k)) r.variant = k;
    if (r.variant < 0) throw std::runtime_error("a row '" + s + "': no variant '" + v + "'");
    if (colon == std::string::npos) {
        if (r.variant == PatternLockSignal::K_MEM) throw std::runtime_error("a row '" + s + "': K_mem needs its bias (K_mem:b7)");
        return r;
    }
    const std::string b = s.substr(colon + 1);
    if (r.variant != PatternLockSignal::K_MEM) throw std::runtime_error("a row '" + s + "': only K_mem takes a bias");
    if (b.size() < 2 || b[0] != 'b' || b.find_first_not_of("0123456789", 1) != std::string::npos || b.size() > 3)
        throw std::runtime_error("a row '" + s + "': the bias is b0..b16");
    r.bias = std::stoi(b.substr(1));
    if (r.bias > PatternLockSignal::MEM_BIAS_MAX) throw std::runtime_error("a row '" + s + "': the bias is b0..b16");
    return r;
}

// ---- reading a bundle ----

// A program's result: its exit code (-1 when a signal ended it), the signal (0 when it exited), its stdout and stderr.
struct Captured {
    int exitCode = -1, signal = 0;
    std::string out, err;
};

// Runs argv[0] (looked up on PATH) with argv, stdin from /dev/null, its stdout and stderr read through pipes, and waits
// for it. Never a shell (no quoting, nothing in a path is interpreted). The pipes are close-on-exec, so a program
// spawned meanwhile by another thread holds no end of them (each read ends at its own program's exit).
inline Captured capture(const std::vector<std::string>& argv) {
    if (argv.empty()) throw std::runtime_error("capture: no program");
    int o[2], e[2];
    if (pipe2(o, O_CLOEXEC) != 0) throw std::runtime_error("capture: pipe: " + std::string(std::strerror(errno)));
    if (pipe2(e, O_CLOEXEC) != 0) {
        const int err = errno;
        close(o[0]);
        close(o[1]);
        throw std::runtime_error("capture: pipe: " + std::string(std::strerror(err)));
    }
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_addopen(&fa, 0, "/dev/null", O_RDONLY, 0);
    posix_spawn_file_actions_adddup2(&fa, o[1], 1);
    posix_spawn_file_actions_adddup2(&fa, e[1], 2);
    std::vector<char*> args;
    for (const auto& a : argv) args.push_back(const_cast<char*>(a.c_str()));
    args.push_back(nullptr);
    pid_t pid = 0;
    const int rc = posix_spawnp(&pid, args[0], &fa, nullptr, args.data(), environ);
    posix_spawn_file_actions_destroy(&fa);
    close(o[1]);
    close(e[1]);
    if (rc != 0) {
        close(o[0]);
        close(e[0]);
        throw std::runtime_error("can't start " + argv[0] + ": " + std::strerror(rc));
    }
    Captured c;
    pollfd fds[2] = {{o[0], POLLIN, 0}, {e[0], POLLIN, 0}};
    std::string* sinks[2] = {&c.out, &c.err};
    int open = 2;
    std::string readErr;
    char buf[1 << 16];
    while (open > 0) {
        if (poll(fds, 2, -1) < 0) {
            if (errno == EINTR) continue;
            readErr = std::string("poll: ") + std::strerror(errno);
            break;
        }
        for (int k = 0; k < 2; k++) {
            if (fds[k].fd < 0 || fds[k].revents == 0) continue;
            const ssize_t n = read(fds[k].fd, buf, sizeof buf);
            if (n > 0) {
                sinks[k]->append(buf, static_cast<size_t>(n));
            } else if (n == 0 || errno != EINTR) {
                if (n < 0) readErr = std::string("read: ") + std::strerror(errno);
                close(fds[k].fd);
                fds[k].fd = -1;
                open--;
            }
        }
    }
    for (const pollfd& f : fds)
        if (f.fd >= 0) close(f.fd);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) throw std::runtime_error("waitpid failed for " + argv[0] + ": " + std::strerror(errno));
    }
    if (!readErr.empty()) throw std::runtime_error(argv[0] + "'s output: " + readErr);
    if (WIFEXITED(status)) c.exitCode = WEXITSTATUS(status);
    else if (WIFSIGNALED(status)) c.signal = WTERMSIG(status);
    return c;
}

// A .json.gz bundle's text: `gzip -dc -- PATH` (gzip on PATH; no zlib headers needed). A non-zero exit or a signal
// throws with gzip's own message: a truncated or corrupt stream is never read as its prefix.
inline std::string gunzip(const std::string& path) {
    const Captured c = capture({"gzip", "-dc", "--", path});
    if ((c.exitCode != 0 || c.signal != 0) && CPL_MUTANT != 11) {
        std::string why = c.signal ? "ended by signal " + std::to_string(c.signal)
                                   : "exited " + std::to_string(c.exitCode);
        std::string msg = c.err;
        while (!msg.empty() && (msg.back() == '\n' || msg.back() == '\r')) msg.pop_back();
        throw std::runtime_error(path + ": gzip -dc " + why + (msg.empty() ? "" : " (" + msg + ")"));
    }
    return c.out;
}

// ---- the bundle's unit ----

struct Unit {
    std::string file, job, sha, version, track;
    Row row;
    int run = 0;
    std::string settings;   // a config row's settings, as the bundle has them ("" on a variant row)
    double seek = 0, durationS = 0, trackS = 0;
    bool failed = false;
    std::string failedWhy;
};

inline const Value& member(const Value& o, const char* key, const std::string& where) {
    if (!o.is_object()) throw std::runtime_error(where + ": not an object");
    const Value* v = o.find(key);
    if (!v) throw std::runtime_error(where + ": no '" + key + "'");
    return *v;
}
inline double number(const Value& o, const char* key, const std::string& where) {
    const Value& v = member(o, key, where);
    if (!v.is_number() || !std::isfinite(v.as_number()))
        throw std::runtime_error(where + ": '" + key + "' is not a finite number");
    return v.as_number();
}
inline long long integer(const Value& o, const char* key, const std::string& where) {
    const Value& v = member(o, key, where);
    if (!v.is_int()) throw std::runtime_error(where + ": '" + key + "' is not an integer");
    return static_cast<long long>(v.as_number());
}
inline std::string text(const Value& o, const char* key, const std::string& where) {
    const Value& v = member(o, key, where);
    if (!v.is_string()) throw std::runtime_error(where + ": '" + key + "' is not a string");
    return v.as_string();
}

// The asset's name (pattern_lock.asset_name): NNN-<track, unsafe characters as _>-v<variant>[b<bias>]-r<run>.json[.gz],
// or -<config>- for a config row
inline std::string assetSuffix(const Unit& u) {
    std::string safe;
    for (char c : u.track) safe += (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.' || c == '-') ? c : '_';
    if (!u.row.config.empty()) return "-" + safe + "-" + u.row.config + "-r" + std::to_string(u.run);
    return "-" + safe + "-v" + std::to_string(u.row.variant) + (u.row.bias >= 0 ? "b" + std::to_string(u.row.bias) : "") +
           "-r" + std::to_string(u.run);
}

// The unit and its meta, checked against each other. `file` is the bundle's base name.
inline Unit parseUnit(const Value& b, const std::string& file) {
    if (!b.is_object()) throw std::runtime_error(file + ": not a JSON object");
    const Value* schema = b.find("schema");
    if (!schema || !schema->is_string() || schema->as_string() != SCHEMA)
        throw std::runtime_error(file + ": schema " + (schema ? bs::json::dump(*schema) : std::string("missing")) +
                                 ", not " + SCHEMA);
    Unit u;
    u.file = file;
    u.job = text(b, "job", file);
    u.sha = text(b, "sha", file);
    const Value& ver = member(b, "version", file);
    if (!ver.is_string() && !ver.is_null()) throw std::runtime_error(file + ": 'version' is neither a string nor null");
    u.version = ver.is_string() ? ver.as_string() : "null";
    const Value& unit = member(b, "unit", file);
    const std::string uw = file + " unit";
    u.track = text(unit, "track", uw);
    const long long run = integer(unit, "run", uw);
    long long v = 0;
    if (unit.find("config")) {   // a config row: its settings are its meta's; the variant they set, else the default
        if (unit.find("variant") || unit.find("mem_bias")) throw std::runtime_error(uw + ": a config and a variant");
        u.row.config = text(unit, "config", uw);
        const Value& st = member(unit, "settings", uw);
        if (u.row.config.empty() || !st.is_object()) throw std::runtime_error(uw + ": a config without a name or settings");
        u.settings = bs::json::dump(st);
        if (text(b, "config", file) != u.row.config || bs::json::dump(member(b, "settings", file)) != u.settings)
            throw std::runtime_error(file + ": the meta's config isn't the unit's");
        v = st.find("plvariant") && CPL_MUTANT != 12 ? integer(st, "plvariant", uw + " settings")
                                                      : static_cast<long long>(PatternLockSignal::DEFAULT_VARIANT);
    } else {
        v = integer(unit, "variant", uw);
    }
    if (v < 0 || v >= PatternLockSignal::VARIANTS) throw std::runtime_error(uw + ": variant " + std::to_string(v));
    if (run < 1) throw std::runtime_error(uw + ": run " + std::to_string(run));
    u.row.variant = static_cast<int>(v);
    u.run = static_cast<int>(run);
    const bool cfg = !u.row.config.empty();
    if (const Value* mb = unit.find("mem_bias")) {
        if (!mb->is_int()) throw std::runtime_error(uw + ": 'mem_bias' is not an integer");
        u.row.bias = static_cast<int>(mb->as_number());
        if (u.row.variant != PatternLockSignal::K_MEM)
            throw std::runtime_error(uw + ": a mem_bias on " + variantName(u.row.variant) + " (only K_mem reads it)");
        if (u.row.bias < 0 || u.row.bias > PatternLockSignal::MEM_BIAS_MAX)
            throw std::runtime_error(uw + ": mem_bias " + std::to_string(u.row.bias) + " outside 0..16");
    } else if (u.row.variant == PatternLockSignal::K_MEM && !cfg) {
        throw std::runtime_error(uw + ": K_mem without its mem_bias");
    }
    if (const Value* mb = b.find("mem_bias")) {
        if (!mb->is_int() || static_cast<int>(mb->as_number()) != u.row.bias)
            throw std::runtime_error(file + ": the meta's mem_bias " + bs::json::dump(*mb) + " against the unit's " +
                                     std::to_string(u.row.bias));
    } else if (u.row.bias >= 0) {
        throw std::runtime_error(file + ": the unit's mem_bias without the meta's");
    }
    if (!cfg) {
        const Value& vn = member(b, "variant_name", file);
        if (!vn.is_string() || vn.as_string() != variantName(u.row.variant))
            throw std::runtime_error(file + ": variant_name " + bs::json::dump(vn) + " for variant " +
                                     std::to_string(u.row.variant) + " (" + variantName(u.row.variant) + ")");
    }
    u.seek = number(b, "seek_s", file);
    u.durationS = number(b, "duration_ms", file) / 1000.0;
    u.trackS = number(b, "track_s", file);
    if (u.seek < 0 || !(u.durationS > 0) || !(u.trackS > 0))
        throw std::runtime_error(file + ": seek_s, duration_ms or track_s out of range");
    // the asset's name says the same unit
    std::string stem = file;
    for (const char* ext : {".json.gz", ".json"})
        if (stem.size() > std::string(ext).size() && stem.compare(stem.size() - std::string(ext).size(), std::string::npos, ext) == 0) {
            stem.resize(stem.size() - std::string(ext).size());
            break;
        }
    const std::string want = assetSuffix(u);
    if (stem.size() < want.size() || stem.compare(stem.size() - want.size(), std::string::npos, want) != 0)
        throw std::runtime_error(file + ": the name doesn't end in '" + want + "', the unit's");
    if (const Value* f = b.find("failed"); f && f->truthy()) {
        u.failed = true;
        u.failedWhy = f->is_string() ? f->as_string() : bs::json::dump(*f);
        return u;
    }
    const Value& chips = member(b, "chips", file);
    if (!chips.is_object() || chips.size() == 0) throw std::runtime_error(file + ": no chips");
    return u;
}

// ---- one chip's capture ----

// The capture's column `key` against its lines (music.t): its values, or nullptr when the stream has no such key
// (chip_pattern_lock.column: every line None). A column of another length throws.
inline const std::vector<Value>* column(const Value& cap, const char* key, const std::string& where) {
    const std::string mw = where + " music";
    const Value& music = member(cap, "music", where);
    const Value& t = member(music, "t", mw);
    const Value& fields = member(music, "fields", mw);
    if (!t.is_array()) throw std::runtime_error(where + ": music.t is not a list");
    const Value* col = fields.find(key);
    if (!col || col->is_null()) return nullptr;
    if (!col->is_array() || col->size() != t.size())
        throw std::runtime_error(where + ": music column '" + key + "' of " +
                                 (col->is_array() ? std::to_string(col->size()) : std::string("no list")) +
                                 " values for " + std::to_string(t.size()) + " lines");
    return &col->as_array();
}

inline std::vector<double> lineTimes(const Value& cap, const std::string& where) {
    const std::string mw = where + " music";
    const Value& music = member(cap, "music", where);
    const Value& t = member(music, "t", mw);
    if (!t.is_array()) throw std::runtime_error(where + ": music.t is not a list");
    std::vector<double> out;
    out.reserve(t.size());
    for (const auto& x : t.as_array()) {
        if (!x.is_number() || !std::isfinite(x.as_number()))
            throw std::runtime_error(where + ": a line time that isn't a finite number");
        out.push_back(x.as_number());
    }
    return out;
}

struct Lag {
    double s = 0;
    std::string source;   // "measured", "searched (no measured audio start)"
};

// chip_pattern_lock.run_lag_s: the measured audio start for the chip's platform, else the scorer's searched lag (said
// so), else none.
inline std::optional<Lag> runLag(const Value& cap, const Value* score, const std::string& where) {
    if (const Value* a = cap.find("audio_start"); a && a->truthy()) {
        if (!a->is_object()) throw std::runtime_error(where + ": audio_start is not an object");
        if (const Value* l = a->find("lag_ms"); l && !l->is_null()) {
            if (!l->is_number() || !std::isfinite(l->as_number()))
                throw std::runtime_error(where + ": audio_start.lag_ms is not a finite number");
            return Lag{l->as_number() / 1000.0, "measured"};
        }
    }
    if (score && score->truthy()) {
        if (const Value* d = score->find("drums"); d && d->truthy())
            if (const Value* l = d->find("lagMs"); l && !l->is_null()) {
                if (!l->is_number() || !std::isfinite(l->as_number()))
                    throw std::runtime_error(where + ": score.drums.lagMs is not a finite number");
                return Lag{l->as_number() / 1000.0, "searched (no measured audio start)"};
            }
    }
    return std::nullopt;
}

// The firmware clock's drift across the run (s; capture clock.drift_ms, 0 when absent).
inline double driftS(const Value& cap, const std::string& where) {
    const Value* c = cap.find("clock");
    if (!c || !c->truthy()) return 0.0;
    const Value* d = c->find("drift_ms");
    if (!d || !d->truthy()) return 0.0;
    if (!d->is_number() || !std::isfinite(d->as_number()))
        throw std::runtime_error(where + ": clock.drift_ms is not a finite number");
    return d->as_number() / 1000.0;
}

// chip_pattern_lock.to_track: times in s from the audio start on the track clock (t - lag + seek, the drift spread
// linearly over the run's duration).
inline std::vector<double> toTrack(std::vector<double> t, double drift, double seek, double lag, double duration) {
    for (double& x : t) {
        if (duration > 0 && drift != 0.0 && CPL_MUTANT != 4) {
            const double f = std::min(1.0, std::max(0.0, x / duration));
            x = x + bs::detail::mul(drift, f);
        }
        if (CPL_MUTANT == 1) x = x + lag + seek;
        else if (CPL_MUTANT == 2) x = x - lag;
        else x = x - lag + seek;
    }
    return t;
}

// ---- the cycle records ----

struct ChipRecord {
    plc::Record r;
    size_t line;   // its line in the capture
    double start() const { return r.startFrames(); }
    double period() const { return r.periodFrames(); }
};

// chip_pattern_lock.records: the capture's records in line order, a record sent again (the stream re-armed on the
// same cycle: the same cycle and frame as the last one kept) once; a repeat that differs throws.
inline std::vector<ChipRecord> records(const std::vector<Value>* plr, const std::string& where) {
    std::vector<ChipRecord> out;
    if (!plr) return out;
    std::string last;
    for (size_t i = 0; i < plr->size(); i++) {
        const Value& v = (*plr)[i];
        if (v.is_null()) continue;
        const std::string txt = bs::json::dump(v);
        ChipRecord c{plc::parseRecordValue(v, where + " line " + std::to_string(i), txt), i};
        if (!out.empty() && c.r.cycle == out.back().r.cycle && c.r.frame == out.back().r.frame && CPL_MUTANT != 6) {
            if (txt != last) throw std::runtime_error(where + " line " + std::to_string(i) + ": cycle " +
                                                      std::to_string(c.r.cycle) + " sent again with other fields: " +
                                                      txt + " after " + last);
            continue;
        }
        last = txt;
        out.push_back(std::move(c));
    }
    return out;
}

struct FrameClock {
    double c0 = 0, c1 = 0, res = 0;   // T(f) = c0 + (1 + c1) f FRAME_S; res: the largest chunk's distance (s)
    double scale() const { return bs::detail::mul(1.0 + c1, FRAME_S); }
    double at(double frames) const { return c0 + bs::detail::mul(frames, scale()); }
};

// chip_pattern_lock.frame_clock: the lower envelope of the lines' tau - sf FRAME_S, its minimum per CLOCK_CHUNK_S chunk
// (from the first line with sf), fitted by least squares. Throws when the lines can't fix it.
inline FrameClock frameClock(const std::vector<double>& tau, const std::vector<Value>* sf, const std::string& where) {
    std::vector<double> t, x;
    if (sf) {
        if (sf->size() != tau.size()) throw std::runtime_error(where + ": sf against the lines");
        for (size_t i = 0; i < tau.size(); i++) {
            const Value& v = (*sf)[i];
            if (v.is_null()) continue;
            if (!v.is_int() || v.as_number() < 0) throw std::runtime_error(where + ": an sf that isn't a frame");
            t.push_back(tau[i]);
            x.push_back(bs::detail::mul(v.as_number(), FRAME_S));
        }
    }
    if (t.size() < static_cast<size_t>(2 * CLOCK_MIN_LINES))
        throw std::runtime_error(std::to_string(t.size()) + " lines with sf: too few for the frame clock");
    std::vector<double> xs, ds;
    if (CPL_MUTANT == 3) {
        for (size_t i = 0; i < t.size(); i++) {
            xs.push_back(x[i]);
            ds.push_back(t[i] - x[i]);
        }
    } else {
        struct Best {
            long long n = 0;
            double d = 0, x = 0;
        };
        std::map<long long, Best> chunk;   // by chunk number, ascending (numpy.unique's order)
        for (size_t i = 0; i < t.size(); i++) {
            const long long k = static_cast<long long>(std::floor((t[i] - t[0]) / CLOCK_CHUNK_S));
            const double d = t[i] - x[i];
            Best& b = chunk[k];
            if (b.n == 0 || d < b.d) {   // argmin: the first of equal minima
                b.d = d;
                b.x = x[i];
            }
            b.n++;
        }
        for (const auto& [k, b] : chunk)
            if (b.n >= CLOCK_MIN_LINES) {
                xs.push_back(b.x);
                ds.push_back(b.d);
            }
    }
    if (xs.size() < 2)
        throw std::runtime_error(std::to_string(xs.size()) + " frame-clock chunks of " +
                                 std::to_string(CLOCK_MIN_LINES) + "+ lines: too few");
    // the least-squares line (numpy.polyfit, degree 1), centred
    const double n = static_cast<double>(xs.size());
    double mx = 0, my = 0;
    for (size_t i = 0; i < xs.size(); i++) {
        mx += xs[i];
        my += ds[i];
    }
    mx /= n;
    my /= n;
    double sxx = 0, sxy = 0;
    for (size_t i = 0; i < xs.size(); i++) {
        sxx += bs::detail::mul(xs[i] - mx, xs[i] - mx);
        sxy += bs::detail::mul(xs[i] - mx, ds[i] - my);
    }
    if (!(sxx > 0)) throw std::runtime_error("the frame-clock chunks all at one frame");
    FrameClock c;
    c.c1 = sxy / sxx;
    c.c0 = my - bs::detail::mul(c.c1, mx);
    for (size_t i = 0; i < xs.size(); i++)
        c.res = std::max(c.res, std::fabs(ds[i] - (c.c0 + bs::detail::mul(c.c1, xs[i]))));
    if (CPL_MUTANT == 3) c.res = 0;
    if (c.res > CLOCK_TOL_S) {
        char b[200];
        std::snprintf(b, sizeof b,
                      "the frame clock's envelope strays %.1f ms from its line (limit %.0f ms): the chip's frames and "
                      "the host's lines disagree",
                      1000 * c.res, 1000 * CLOCK_TOL_S);
        throw std::runtime_error(b);
    }
    return c;
}

struct Cycles {
    std::vector<bs::Cycle> sig, fold;
};

// chip_pattern_lock.record_cycles: per predictor one cycle per record on the track clock (the scorer's place); a fold
// with no pattern abstains.
inline Cycles recordCycles(const std::vector<ChipRecord>& recs, const FrameClock& c) {
    Cycles out;
    const double scale = c.scale();
    for (const auto& x : recs) {
        const double s = c.c0 + bs::detail::mul(x.start(), scale);
        const double p = bs::detail::mul(x.period(), scale);
        out.sig.push_back({s, p, bs::place(s, p, x.r.bins, x.r.len), x.r.len});
        out.fold.push_back({s, p, x.r.foldLen ? bs::place(s, p, x.r.foldBins, x.r.foldLen) : std::vector<double>{},
                            x.r.foldLen});
    }
    return out;
}

// chip_pattern_lock.lost_spans: where cycle records were lost, on the track clock, from the end of the cycle before
// each gap in the cycle numbers to the start of the cycle after it.
inline std::vector<std::pair<double, double>> lostSpans(const std::vector<ChipRecord>& recs, const FrameClock& c) {
    std::vector<std::pair<double, double>> out;
    const double scale = c.scale();
    for (size_t i = 1; i < recs.size(); i++) {
        const auto& a = recs[i - 1];
        const auto& b = recs[i];
        if (b.r.cycle - a.r.cycle > 1 && b.start() > a.start() + a.period())
            out.push_back({c.c0 + bs::detail::mul(a.start() + a.period(), scale), c.c0 + bs::detail::mul(b.start(), scale)});
    }
    return out;
}

inline bool inSpans(double t, const std::vector<std::pair<double, double>>& spans) {
    if (CPL_MUTANT == 5) return false;
    for (const auto& [lo, hi] : spans)
        if (t >= lo && t < hi) return true;
    return false;
}

// ---- one run on one chip ----

// The box's own drum scores of the run, at the lag it measured on the audio path (score.drums): an onset emitted later
// pays for it. NaN where the box has none (a track without snares). checkMs: the music check's offset less that lag, as
// blinky-server's detection_latency reads it, on the runs it counts (kickR50 at least 0.5, an unambiguous check at most
// 40 ms wide), else NaN.
struct Drums {
    double f = NAN, onDrum = NAN, kickR50 = NAN, snareR50 = NAN, checkMs = NAN;
};
inline Drums drumScores(const Value* score, const std::string& where) {
    Drums d;
    const Value* s = score && score->is_object() ? score->find("drums") : nullptr;
    if (!s || !s->is_object()) return d;
    auto get = [&](const char* k) {
        const Value* v = s->find(k);
        return v && !v->is_null() ? number(*s, k, where + " drums") : NAN;
    };
    d.f = get("drumF");
    d.onDrum = get("onDrum");
    d.kickR50 = get("kickR50");
    d.snareR50 = get("snareR50");
    const Value* amb = s->find("lagCheckAmbiguous");
    const bool counts = d.kickR50 >= 0.5 && amb && amb->is_bool() && !amb->as_bool() && get("lagCheckWidthMs") <= 40.0;
    if (counts) d.checkMs = CPL_MUTANT == 13 ? get("lagCheckMs") : get("lagCheckMs") - get("lagMs");
    return d;
}

struct ChipScore {
    std::string chip;
    std::optional<std::string> error;
    Lag lag;
    double tFrom = 0, end = 0;
    long long lines = 0, records = 0, lost = 0, anchorsSkipped = 0;
    double lostS = 0;
    FrameClock clock;
    bs::RunScore sig, fold;
    double bar = NAN;   // the signal's PL_f on the bar null (plan 5.3j's), reading f
    Drums drums;
};

// The truth with the anchors in `spans` moved to the don't-care set (chip_pattern_lock.record_rows' skip).
inline bs::Truth withoutSpans(const bs::Truth& t, const std::vector<std::pair<double, double>>& spans, long long& skipped) {
    bs::Truth out = t;
    out.anchors = {};
    skipped = 0;
    for (size_t i = 0; i < t.anchors.t.size(); i++) {
        if (inSpans(t.anchors.t[i], spans)) {
            out.minor.push_back(t.anchors.t[i]);
            skipped++;
            continue;
        }
        out.anchors.t.push_back(t.anchors.t[i]);
        out.anchors.kick.push_back(t.anchors.kick[i]);
        out.anchors.snare.push_back(t.anchors.snare[i]);
    }
    std::sort(out.minor.begin(), out.minor.end());
    return out;
}

// chip_pattern_lock.score_run and record_rows on one chip of one unit: the record rows, or the run's error.
inline ChipScore scoreChip(const Unit& u, const std::string& chip, const Value& entry, const bs::Truth& truth) {
    ChipScore out;
    out.chip = chip;
    const std::string where = u.file + " " + chip;
    const Value& cap = member(entry, "capture", where);
    if (!cap.is_object()) throw std::runtime_error(where + ": the capture is not an object");
    const Value* score = entry.find("score");
    const auto lag = runLag(cap, score, where);
    if (!lag) {
        out.error = "no lag: neither a measured audio start nor a searched lag";
        return out;
    }
    out.lag = *lag;
    const std::vector<double> tau = toTrack(lineTimes(cap, where), driftS(cap, where), u.seek, lag->s, u.durationS);
    out.lines = static_cast<long long>(tau.size());
    out.tFrom = u.seek + WARMUP_S;
    out.end = CPL_MUTANT == 8 ? u.seek + u.durationS : u.seek + u.durationS - lag->s;
    const auto* plr = column(cap, "plr", where);
    const auto* sf = column(cap, "sf", where);
    const std::vector<ChipRecord> recs = records(plr, where);
    auto fail = [&](const std::string& e) {
        out.error = "cycle record: " + e;
        return out;
    };
    out.records = static_cast<long long>(recs.size());
    if (recs.size() < 2) return fail(std::to_string(recs.size()) + " cycle records");
    for (size_t i = 1; i < recs.size(); i++) {
        out.lost += std::max(0LL, recs[i].r.cycle - recs[i - 1].r.cycle - 1);
        if (recs[i].r.cycle <= recs[i - 1].r.cycle || recs[i].r.frame <= recs[i - 1].r.frame)
            return fail("cycle records out of order");
    }
    const long long span = recs.back().r.cycle - recs.front().r.cycle + 1;
    if (static_cast<double>(out.lost) > RECORD_LOSS_MAX * static_cast<double>(span) && CPL_MUTANT != 9)
        return fail(std::to_string(out.lost) + " of " + std::to_string(span) + " cycle records lost");
    long long wrong = 0, first = 0;
    for (size_t i = CPL_MUTANT == 7 ? 0 : REC_SWITCH; i < recs.size(); i++)
        if (recs[i].r.variant != u.row.variant && wrong++ == 0) first = recs[i].r.cycle;
    if (wrong)
        return fail(std::to_string(wrong) + " cycle records on another variant than " + std::to_string(u.row.variant) +
                    " (first cycle " + std::to_string(first) + ")");
    try {
        out.clock = frameClock(tau, sf, where);
    } catch (const std::runtime_error& e) {
        return fail(e.what());
    }
    const Cycles cyc = recordCycles(recs, out.clock);
    const auto gaps = lostSpans(recs, out.clock);
    for (const auto& [lo, hi] : gaps) out.lostS += hi - lo;
    const bs::Truth t = withoutSpans(truth, gaps, out.anchorsSkipped);
    out.sig = bs::score_cycles(cyc.sig, t, out.tFrom, out.end);
    out.fold = bs::score_cycles(cyc.fold, t, out.tFrom, out.end);
    if (out.sig.error) {
        out.error = *out.sig.error;
        return out;
    }
    std::vector<double> starts, bt;
    for (double w : bs::span_window_starts(out.end))
        if (w >= out.tFrom) starts.push_back(w);
    for (const auto& b : t.bnd)
        if (b.t >= out.tFrom) bt.push_back(b.t);
    const std::vector<bs::Cycle> barNull = bs::bar_cycles(cyc.sig, 1, t.grid.origin_s, t.grid.beat_s);
    out.bar = bs::pattern_lock(cyc.sig, t.anchors.t, bt, starts, out.end, 1, {}, nullptr, std::nullopt, bs::TAU_CAP_S,
                               t.minor.empty() ? nullptr : &t.minor, CPL_MUTANT == 14 ? nullptr : &barNull, t.q)
                  .micro[0].PL;
    out.drums = drumScores(score, where);
    return out;
}

// ---- the paired comparison ----

// One scored run on one chip: its row's PL (h = 1, the exact rot-16ths chance level) for the signal, both readings.
struct Scored {
    std::string chip, track;
    Row row;
    int run = 0;
    double plf = NAN, plu = NAN;
    double bar = NAN;
    Drums drums = {};
};

// What a comparison reads of a run. A drum recall is absent on a track without that drum: those runs are left out.
struct Metric {
    const char* name;
    std::function<double(const Scored&)> of;
    bool mayMiss;
};
inline const std::vector<Metric>& metrics() {
    static const std::vector<Metric> m = {
        {"PL_f", [](const Scored& s) { return s.plf; }, false},
        {"PL_f (bar null)", [](const Scored& s) { return s.bar; }, false},
        {"drum F", [](const Scored& s) { return s.drums.f; }, false},
        {"on drum", [](const Scored& s) { return s.drums.onDrum; }, false},
        {"kickR50", [](const Scored& s) { return s.drums.kickR50; }, true},
        {"snareR50", [](const Scored& s) { return s.drums.snareR50; }, true},
        {"latency (ms)", [](const Scored& s) { return s.drums.checkMs; }, true},
    };
    return m;
}

struct Comparison {
    std::string chip;
    std::vector<std::string> tracks;              // in both rows, sorted
    std::vector<double> a, b;                     // per track: the mean over its runs of PL_f
    std::vector<int> runsA, runsB;
    std::vector<std::string> onlyA, onlyB;        // tracks one row lacks (an error: the comparison is unpaired there)
    pls::Summary f;
};

// Row A minus row B on one chip: per track the mean over its runs of one metric (the signal's PL_f unless named), the
// tracks both rows scored (`without`: one left out), then pl_study's summary (the mean, the paired bootstrap 95% CI, won and lost, the exact sign-flip p).
inline Comparison compare(const std::vector<Scored>& runs, const std::string& chip, const Row& A, const Row& B,
                          const Metric& metric = metrics()[0], const std::string& without = "") {
    Comparison c;
    c.chip = chip;
    std::map<std::string, std::vector<double>> ra, rb;
    for (const auto& s : runs) {
        if (s.chip != chip || (!without.empty() && s.track == without) || !(s.row == A || s.row == B)) continue;
        const double v = metric.of(s);
        if (!std::isfinite(v)) {
            if (metric.mayMiss) continue;
            throw std::runtime_error(s.track + " " + s.row.name() + " run " + std::to_string(s.run) + " on " + chip + ": " +
                                     metric.name + " isn't finite");
        }
        (s.row == A ? ra : rb)[s.track].push_back(v);
    }
    for (const auto& [t, v] : ra)
        if (!rb.count(t)) c.onlyA.push_back(t);
    for (const auto& [t, v] : rb)
        if (!ra.count(t)) c.onlyB.push_back(t);
    for (const auto& [t, va] : ra) {
        const auto it = rb.find(t);
        if (it == rb.end()) continue;
        if (CPL_MUTANT == 10) {
            for (size_t i = 0; i < std::min(va.size(), it->second.size()); i++) {
                c.tracks.push_back(t);
                c.a.push_back(va[i]);
                c.b.push_back(it->second[i]);
                c.runsA.push_back(1);
                c.runsB.push_back(1);
            }
            continue;
        }
        c.tracks.push_back(t);
        c.a.push_back(pls::mean(va));
        c.b.push_back(pls::mean(it->second));
        c.runsA.push_back(static_cast<int>(va.size()));
        c.runsB.push_back(static_cast<int>(it->second.size()));
    }
    c.f = pls::summarize(c.a, c.b);
    return c;
}

}  // namespace cpl
