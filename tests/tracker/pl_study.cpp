// The pattern lock signal's host screens (docs/COUPLED_RHYTHM_PLAN_2026_12.md, each decision rule set before any
// number), against the chips' rule, K_gate, on every complete review of corpus/edm, scored by the corpus's C++ pattern
// lock score (blinky-corpus cpp/blinky_scoring/pattern_lock_score.h: load_truth, score_cycles; plan 4.26). A study,
// not a CI gate (CLAUDE.md, "C++ Only for Audio Logic and Studies"). --screen picks one:
//
//   kmem (the default; plan 5.3, "§5.3 as designed"): the memory combination, K_mem.
//     K_gate          the reference, the chips' rule (--pl-variant=K_gate)
//     K_mem b=7       the primary: F + S3, IDyOM's bias (--pl-variant=K_mem --pl-mem-bias=7)
//     K_mem b=0, b=2, b=16, and b=7 +T (--pl-mem-templates=1): the secondary rows, each against K_gate, and the
//                     relock row
//   kq (plan 5.3b, "Q -> lock"): the trust Q choosing the lock's predictor, K_q.
//     K_gate          the reference
//     K_q             the primary: K_soft while Q < 0.5, else K_snare (--pl-variant=K_q --pl-q-gate=q)
//     K_snare         for the secondary K_q - K_snare
//     K_q rep, K_q peak, K_q q_or_rate, K_q q_and_rate: the secondary gates (--pl-q-gate=...), each against K_gate
//     beside them, not tested: the share of cycles on K_soft per track (K_gate's, each K_q row's) and where K_q's
//     and K_gate's choices disagree (--pl-gate-dump)
//   s1cycle (plan 5.3c, "4c: S1's lock as the cycle"): the period in force chosen from S1's lock's family
//     (--s1-cycle=1; S1Cycle.h, the chip's own one-pass decision path), under K_q and K_gate and for the fold.
//     K_gate          the reference (today's period)
//     K_q             without 4c
//     K_q +4c         the primary: K_q +4c - K_q
//     K_gate +4c      secondary: K_gate +4c - K_gate
//                     secondary: K_q +4c - K_gate (the combination against today)
//     fold, fold +4c  the chip's fold (each record's reference bins, placeFoldCycles) without and with 4c; secondary:
//                     fold +4c - fold
//     K_q +4c own     S1's own multiple, then its family (--s1-cycle=2); secondary: K_q +4c own - K_q
//     beside them, not tested: family flips and period jumps a minute per track for each period (today's, 4c's,
//     4c own's; plc::stability), and the shares of cycles on K_soft (K_q's with and without 4c among them)
//   slot (plan 5.3d, "4b: the slot cache of S3's posteriors"): earlier sections' S3 posteriors recalled by prediction
//     (--slot-cache=add|replace|mem; SlotCache.h, RhythmSignals' own behind a host switch). 4b reaches the lock only
//     through S3 (K_mem's memory S3, K_q's Q from repPred), so it is screened under K_mem and K_q; K_gate reads no S3.
//     K_gate          the reference (the chips' rule)
//     K_mem b=7       without 4b
//     K_mem b=7 +4b add      the primary: +4b add - K_mem b=7 (the 2026-12-09 what-if's variant to carry)
//     K_mem b=7 +4b replace, +4b mem (K_mem's fourth memory C, no seed), +4b add clear (rule 3's literal reset at
//                     S1's switches): secondary, each against K_mem b=7
//     K_mem b=0, K_mem b=0 +4b add   secondary: +4b add - b=0 (the best host row, plan 5.3's +0.068 over K_gate)
//     K_q, K_q +4b add               secondary: +4b add - K_q
//                     secondary: K_mem b=7 +4b add - K_gate, K_mem b=0 +4b add - K_gate (against the chips' rule)
//     the break rows (pre-registered 2026-12-09, plan phase 4's 4b): add, replace and mem against K_mem b=7, PL15_f in
//     the 15 s after each label break and the re-lock time tau, Holm over the three; a variant passes with a PL15 gain
//     (mean > 0, Holm p <= 0.05), tau not slower (not mean > 0 at Holm p <= 0.05) and no whole-track loss (not mean < 0
//     at BH q <= 0.05 over the three). Beside them, not tested: the cache's actions per track (--slot-dump) and PL_f in
//     the 15 s after each seed (MEM: each recall) against the row without 4b, the unit the seed.
//   tatum (plan 5.3h, "H2: the hi-hat grid as period evidence"): the period in force chosen from the candidates the tatum
//     supports (--tatum-period=beat; TatumPeriod.h, the chip's own decision path and its setting tatumperiod) wherever
//     the tatum is present, today's choice elsewhere, under K_gate, K_q and K_mem b=0 and for the fold.
//     K_gate          the reference (today's period)
//     K_gate +H2      the primary: K_gate +H2 - K_gate
//     K_q, K_q +H2    secondary: K_q +H2 - K_q
//     K_mem b=0, +H2  secondary: K_mem b=0 +H2 - K_mem b=0
//     fold, fold +H2  the chip's fold (placeFoldCycles); secondary: fold +H2 - fold
//     K_gate +H2 period   the what-if's whole-period test (--tatum-period=period); secondary: - K_gate
//     T2 (phase_metrics.h: the human kicks' phase lock at the rows' phase, less the random-row null, over 4 s
//                     windows) and family flips a minute (plc::stability), each K_gate +H2 - K_gate: secondary
//     beside them, not tested: H2's actions per track (the harness's [TATUM-PERIOD] line: the shares of decisions
//     with the tatum absent, abstaining and kept, and those whose period H2 moved), family flips and period jumps a
//     minute per period
//   shadow (plan Part C, "The shadow stream": the replay's exactness on the host, no verdict): K_gate run with the
//     shadow record on (--pl-shadow), and K_snare, K_soft, K_mem b=7 and K_q run alone. Each of those variants rebuilt
//     from K_gate's records and shadows (tests/tracker/pl_shadow.h) must be its own run's records, bin for bin, and
//     score its own run's PL exactly (the whole score_cycles result), K_gate's its own too; K_mem's memories F and S3
//     alone must be K_mem b=7's own readings (--pl-mem-dump). Printed per track: every expert's PL_f (F, S3 and C
//     alone beside the variants'). Exit 1 on any difference.
//   The rows with 4c (or H2) run on other cycles than K_gate's: every row's cycle calls must be the first row's of its period
//   (today's: K_gate; 4c: K_q +4c; 4c own: K_q +4c own), and pairs on different cycles are compared on the windows both
//   score (pair_micro), as any pair.
//
// Per track: the audio decoded once at -50 dB (the device's level, run_tracker_eval's), the harness (60 fps, loop
// jitter 0.25, seed 1: the corpus gate's) run once per row with --pl-record (and --pl-mem-dump for K_mem,
// --pl-gate-dump for K_gate and K_q).
// Each record becomes a cycle on the labels' clock (tests/tracker/pl_cycles.h: start (frame - back) / 62.5 s less the
// kick events' known lag 0.0217 s, bin j at j / len of the period; K_snare's precedent, plan 4.27), scored from the
// warm-up (10 s) to the run's end on the labels' clock (its spectral frames / 62.5 s less the lag), at h = 1 against the
// exact rot-16ths chance level: chip_pattern_lock.score_run's span with no seek. Every row's cycle calls must be
// those of the first row on its period (K_gate's for today's period; frame, start, period and the fold's bins: the
// variant changes only its own outputs, plan 4.27's L4).
//
// Reported per track and row: PL (reading f, u beside it), F, F0, the lock share; for kmem the re-lock time after each
// boundary and PL in the 15 s after it, and the share of cycles each memory carried more than half the weight; for kq
// the shares of cycles on K_soft.
// The decision rule, exactly as plans 5.3 and 5.3b state it (tests/tracker/study_stats.h):
//   PRIMARY    the primary pair (kmem, kq: the primary row - K_gate; s1cycle: K_q +4c - K_q), PL_f per track on the windows both score (pair_micro): the mean, a paired
//              bootstrap 95% CI (10 000 resamples, seeded), the tracks won and lost, the exact sign-flip p. The bar
//              (K_soft's): mean >= +0.03 and the CI's lower end > 0. A mean inside the noise is not a shelve by itself.
//   SECONDARY  Benjamini-Hochberg over the screen's secondary rows (kmem: b=0, b=2, b=16, +T and the relock row, K_mem
//              b=7 - K_gate, PL_f in the 15 s after each label break, the unit the break, as plan 4b's; kq: K_q - K_snare
//              and the four gates against K_gate): each a paired two-sided sign-flip p, exact up to 22 units, else
//              100 000 seeded draws (the method is printed); the shares are reported beside. None decides.
// Fails (exit 1, no verdict) on a harness crash or violation, an empty or malformed record, a track whose truth fails
// to load, a row whose cycles aren't K_gate's, or a primary PL that isn't finite.
//
//   g++ -std=c++17 -O2 -pthread -I<corpus>/cpp -Iblinky-things -Itests/tracker tests/tracker/pl_study.cpp
//     -o build/pl_study
//   build/pl_study --harness build/tracker_harness [--screen kmem|kq|s1cycle|slot|tatum] [--corpus corpus/edm] [--tracks a b ...]
//     [--jobs N] [--ffmpeg PATH] [--json out.json]
//
// (track, row) runs go --jobs at a time (default: the CPU count); output in track order.
//
// Diagnostics (plans 5.3 and 5.3b: a near miss is judged on its mechanism per track):
//   build/pl_study --harness build/tracker_harness [--screen S] --diag STEM [--diag-rows K_gate,K_mem_b7,K_mem_b0]
// runs that track's chosen rows only (names as above, case, spaces, '=' and '_' ignored; the screen's rows; default
// kmem K_gate,K_mem_b7,K_mem_b0, kq K_gate,K_q,K_snare, s1cycle K_q+4c,K_gate+4c,fold+4c, slot K_gate,K_mem_b7,
// K_mem_b7+4badd; the rows must share one
// period) and prints one line per
// scorer window (score_cycles' windows: [w, w + 4 s) at 1 s hops from the warm-up, labels' clock): each row's F_f, the
// window's exact chance F0, matched / predicted / anchor counts, and the labelled kicks and snares (ms from the window's
// start); and one line per cycle (under the window in whose first second it starts): its start, period and report
// frame, each row's predicted bins (ms in the cycle) and, for K_mem, the memories present, their weights, each one's
// own reading (--pl-mem-dump's, the lock's reading of that memory's p alone) and S3's view (its cycle and bins); for
// K_gate and K_q, the predictor read (soft or snare), the switch rate and Q.

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <fstream>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "audio/PatternLockSignal.h"
#include "audio/SlotCache.h"
#include "blinky_scoring/pattern_lock_score.h"
#include "gate_io.h"
#include "phase_metrics.h"
#include "pl_cycles.h"
#include "pl_shadow.h"
#include "study_stats.h"
#include "tracker_metrics.h"

namespace {

namespace fs = std::filesystem;
namespace bs = blinky_scoring;
using bs::json::Value;
using pls::f3;
using pls::num;
using pls::Summary;
using pls::summarize;
using pls::summaryJson;
using pls::summaryLine;
using pls::u3;

constexpr double DEVICE_LEVEL_DB = -50.0;   // run_tracker_eval.DEVICE_LEVEL_DB
constexpr const char* JITTER = "0.25";      // run_tracker_eval's --jitter default
constexpr const char* LOOP_SEED = "1";      // and --seed
constexpr double BAR_MEAN = 0.03;           // plan 5.3 (K_soft's bar, plan 9, 2026-12-14)
constexpr double ALPHA = 0.05;

struct RowDef {
    const char* name;
    int variant;
    std::vector<std::string> args;
    bool mem;                     // --pl-mem-dump (K_mem)
    plc::Soft soft = plc::Soft::NONE;   // --pl-gate-dump: which choice its K_soft share reads
    int period = 0;               // the period in force: 0 today's, 1 4c (--s1-cycle=1), 2 4c own (--s1-cycle=2),
                                  // 3 H2 (--tatum-period=beat), 4 H2 period (--tatum-period=period)
    bool fold = false;            // score the chip's fold (the records' reference bins), not the signal
    bool slot = false;            // --slot-dump (4b: the cache's actions)
    int base = -1;                // 4b: the row without the cache (PL_f in the 15 s after each seed against it)
    bool shadow = false;          // --pl-shadow (plan Part C: the shadow screen's K_gate)
};

// A compared pair of rows: a - b, per track.
struct Pair {
    size_t a, b;
};

// A screen: its rows (row 0 the reference, K_gate: every row's cycles must be those of the first row on its period),
// the primary pair, the secondary pairs (BH over them, with the relock row when `relock`), and the default diagnostic
// rows.
struct Screen {
    const char* key;
    const char* title;
    const char* bar;   // what clearing the bar starts
    std::vector<RowDef> rows;
    Pair primary;
    std::vector<Pair> secondary;
    bool relock;
    const char* diagRows;
    // 4b's pre-registered break rows (plan phase 4, 4b): PL15_f and tau per pair, Holm over the pairs, and the bar
    std::vector<Pair> breakPairs = {};
    // H2's scalar secondaries (plan 5.3h), each a - b per track, in the BH family with the PL rows: T2, family flips a
    // minute
    std::vector<Pair> t2Pairs = {}, flipPairs = {};
};

const std::vector<Screen>& screens() {
    using S = plc::Soft;
    static const std::vector<Screen> s = {
        {"kmem", "PLAN 5.3 HOST SCREEN: K_mem against K_gate (the chips' rule)",
         "K_mem goes to both chips, which decide",
         {
             {"K_gate", PatternLockSignal::K_GATE, {"--pl-variant=K_gate"}, false},
             {"K_mem b=7", PatternLockSignal::K_MEM, {"--pl-variant=K_mem", "--pl-mem-bias=7"}, true},
             {"K_mem b=0", PatternLockSignal::K_MEM, {"--pl-variant=K_mem", "--pl-mem-bias=0"}, true},
             {"K_mem b=2", PatternLockSignal::K_MEM, {"--pl-variant=K_mem", "--pl-mem-bias=2"}, true},
             {"K_mem b=16", PatternLockSignal::K_MEM, {"--pl-variant=K_mem", "--pl-mem-bias=16"}, true},
             {"K_mem b=7 +T", PatternLockSignal::K_MEM,
              {"--pl-variant=K_mem", "--pl-mem-bias=7", "--pl-mem-templates=1"}, true},
         },
         {1, 0},
         {{2, 0}, {3, 0}, {4, 0}, {5, 0}},
         true,
         "K_gate,K_mem_b7,K_mem_b0"},
        {"kq", "PLAN 5.3b HOST SCREEN: K_q (the trust Q chooses the lock's predictor) against K_gate (the chips' rule)",
         "a chip job against K_gate on both chips, which decides",
         {
             {"K_gate", PatternLockSignal::K_GATE, {"--pl-variant=K_gate"}, false, S::GATE},
             {"K_q", PatternLockSignal::K_Q, {"--pl-variant=K_q", "--pl-q-gate=q"}, false, S::Q},
             {"K_snare", PatternLockSignal::K_SNARE, {"--pl-variant=K_snare"}, false},
             {"K_q rep", PatternLockSignal::K_Q, {"--pl-variant=K_q", "--pl-q-gate=rep"}, false, S::Q},
             {"K_q peak", PatternLockSignal::K_Q, {"--pl-variant=K_q", "--pl-q-gate=peak"}, false, S::Q},
             {"K_q q_or_rate", PatternLockSignal::K_Q, {"--pl-variant=K_q", "--pl-q-gate=q_or_rate"}, false, S::Q},
             {"K_q q_and_rate", PatternLockSignal::K_Q, {"--pl-variant=K_q", "--pl-q-gate=q_and_rate"}, false, S::Q},
         },
         {1, 0},
         {{1, 2}, {3, 0}, {4, 0}, {5, 0}, {6, 0}},
         false,
         "K_gate,K_q,K_snare"},
        {"s1cycle", "PLAN 5.3c HOST SCREEN: 4c (S1's lock as the cycle) under K_q, against K_q without it",
         "the chip setting is built and a chip job decides (both chips)",
         {
             {"K_gate", PatternLockSignal::K_GATE, {"--pl-variant=K_gate"}, false, S::GATE},
             {"K_q", PatternLockSignal::K_Q, {"--pl-variant=K_q", "--pl-q-gate=q"}, false, S::Q},
             {"K_q +4c", PatternLockSignal::K_Q, {"--pl-variant=K_q", "--pl-q-gate=q", "--s1-cycle=1"}, false, S::Q, 1},
             {"K_gate +4c", PatternLockSignal::K_GATE, {"--pl-variant=K_gate", "--s1-cycle=1"}, false, S::GATE, 1},
             {"fold", PatternLockSignal::K_GATE, {"--pl-variant=K_gate"}, false, S::NONE, 0, true},
             {"fold +4c", PatternLockSignal::K_GATE, {"--pl-variant=K_gate", "--s1-cycle=1"}, false, S::NONE, 1, true},
             {"K_q +4c own", PatternLockSignal::K_Q, {"--pl-variant=K_q", "--pl-q-gate=q", "--s1-cycle=2"}, false, S::Q,
              2},
         },
         {2, 1},
         {{3, 0}, {2, 0}, {5, 4}, {6, 1}},
         false,
         "K_q+4c,K_gate+4c,fold+4c"},
        {"shadow", "PART C SHADOW REPLAY: every variant rebuilt from K_gate's shadow record against its own run",
         "nothing: a check of the replay, no verdict",
         {
             {"K_gate", PatternLockSignal::K_GATE, {"--pl-variant=K_gate"}, false, S::NONE, 0, false, false, -1, true},
             {"K_snare", PatternLockSignal::K_SNARE, {"--pl-variant=K_snare"}, false},
             {"K_soft", PatternLockSignal::K_SOFT, {"--pl-variant=K_soft"}, false},
             {"K_mem b=7", PatternLockSignal::K_MEM, {"--pl-variant=K_mem", "--pl-mem-bias=7"}, true},
             {"K_q", PatternLockSignal::K_Q, {"--pl-variant=K_q", "--pl-q-gate=q"}, false},
         },
         {1, 0},
         {},
         false,
         "K_gate,K_snare,K_soft"},
        {"slot", "PLAN 5.3d HOST SCREEN: 4b (the slot cache of S3's posteriors) under K_mem and K_q, against each without it",
         "a chip job (both chips) decides",
         {
             {"K_gate", PatternLockSignal::K_GATE, {"--pl-variant=K_gate"}, false},
             {"K_mem b=7", PatternLockSignal::K_MEM, {"--pl-variant=K_mem", "--pl-mem-bias=7"}, true},
             {"K_mem b=7 +4b add", PatternLockSignal::K_MEM,
              {"--pl-variant=K_mem", "--pl-mem-bias=7", "--slot-cache=add"}, true, S::NONE, 0, false, true, 1},
             {"K_mem b=7 +4b replace", PatternLockSignal::K_MEM,
              {"--pl-variant=K_mem", "--pl-mem-bias=7", "--slot-cache=replace"}, true, S::NONE, 0, false, true, 1},
             {"K_mem b=7 +4b mem", PatternLockSignal::K_MEM,
              {"--pl-variant=K_mem", "--pl-mem-bias=7", "--slot-cache=mem"}, false, S::NONE, 0, false, true, 1},
             {"K_mem b=7 +4b add clear", PatternLockSignal::K_MEM,
              {"--pl-variant=K_mem", "--pl-mem-bias=7", "--slot-cache=add", "--slot-clear-on-switch=1"}, true, S::NONE,
              0, false, true, 1},
             {"K_mem b=0", PatternLockSignal::K_MEM, {"--pl-variant=K_mem", "--pl-mem-bias=0"}, true},
             {"K_mem b=0 +4b add", PatternLockSignal::K_MEM,
              {"--pl-variant=K_mem", "--pl-mem-bias=0", "--slot-cache=add"}, true, S::NONE, 0, false, true, 6},
             {"K_q", PatternLockSignal::K_Q, {"--pl-variant=K_q", "--pl-q-gate=q"}, false, S::Q},
             {"K_q +4b add", PatternLockSignal::K_Q, {"--pl-variant=K_q", "--pl-q-gate=q", "--slot-cache=add"}, false,
              S::Q, 0, false, true, 8},
         },
         {2, 1},
         {{3, 1}, {4, 1}, {5, 1}, {7, 6}, {9, 8}, {2, 0}, {7, 0}},
         true,
         "K_gate,K_mem_b7,K_mem_b7+4badd",
         {{2, 1}, {3, 1}, {4, 1}}},
        {"tatum", "PLAN 5.3h HOST SCREEN: H2 (the hi-hat grid as period evidence) under K_gate, against K_gate without it",
         "a chip job (both chips) decides; whatever the screen, H2 enters part C",
         {
             {"K_gate", PatternLockSignal::K_GATE, {"--pl-variant=K_gate"}, false, S::GATE},
             {"K_gate +H2", PatternLockSignal::K_GATE, {"--pl-variant=K_gate", "--tatum-period=beat"}, false, S::GATE, 3},
             {"K_q", PatternLockSignal::K_Q, {"--pl-variant=K_q", "--pl-q-gate=q"}, false, S::Q},
             {"K_q +H2", PatternLockSignal::K_Q, {"--pl-variant=K_q", "--pl-q-gate=q", "--tatum-period=beat"}, false,
              S::Q, 3},
             {"K_mem b=0", PatternLockSignal::K_MEM, {"--pl-variant=K_mem", "--pl-mem-bias=0"}, true},
             {"K_mem b=0 +H2", PatternLockSignal::K_MEM,
              {"--pl-variant=K_mem", "--pl-mem-bias=0", "--tatum-period=beat"}, true, S::NONE, 3},
             {"fold", PatternLockSignal::K_GATE, {"--pl-variant=K_gate"}, false, S::NONE, 0, true},
             {"fold +H2", PatternLockSignal::K_GATE, {"--pl-variant=K_gate", "--tatum-period=beat"}, false, S::NONE, 3,
              true},
             {"K_gate +H2 period", PatternLockSignal::K_GATE, {"--pl-variant=K_gate", "--tatum-period=period"}, false,
              S::GATE, 4},
         },
         {1, 0},
         {{3, 2}, {5, 4}, {7, 6}, {8, 0}},
         false,
         "K_gate,fold,K_q",
         {},
         {{1, 0}},
         {{1, 0}}},
    };
    return s;
}

const Screen* g_screen = nullptr;   // the screen run (main sets it before any row)
const std::vector<RowDef>& rows() { return g_screen->rows; }
constexpr size_t GATE = 0;
const char* const MEM_NAMES[3] = {"F", "S3", "T"};
const char* const PERIOD_NAMES[5] = {"today", "4c", "4c own", "H2", "H2 period"};

std::string pairName(const Pair& p) { return std::string(rows()[p.a].name) + " - " + rows()[p.b].name; }

struct Args {
    std::string harness, ffmpeg, corpus = "corpus/edm", json, diag;
    std::vector<std::string> tracks;
    std::string diagRows, screen = "kmem";
    double fps = 60.0, levelDb = DEVICE_LEVEL_DB;
    unsigned jobs = std::max(1u, std::thread::hardware_concurrency());
};

struct Track {
    std::string stem, pcm;
    double endA = 0;   // the run's length, frame clock (s)
    std::optional<bs::Truth> truth;
    double decodeS = 0;
};

struct Row {
    std::vector<plc::Record> recs;
    std::vector<plc::MemLine> mem;
    std::vector<plc::GateLine> gate;
    std::vector<shd::Shadow> shadows;   // --pl-shadow (the shadow screen's K_gate), one per record
    bs::RunScore rs;
    bs::PatternLock pl;
    std::vector<double> starts, bt;
    double end = 0;
    long long memCycles = 0, memNone = 0, memCarried[3] = {0, 0, 0};
    // from the warm-up: cycles, those on K_soft (the row's own choice), and where K_q's and K_gate's choices disagree
    // (K_q soft and K_gate snare, and the reverse; one run's dump holds both: each is kept for every variant)
    long long gateCycles = 0, softCycles = 0, qOnlySoft = 0, gateOnlySoft = 0;
    plc::Stability stab;   // the period's family flips and jumps from the warm-up (plan 5.3c)
    // H2 (plan 5.3h): T2 at the row's phase (NaN when no window scored), and the harness's [TATUM-PERIOD] counts
    // (decisions, absent, abstain, kept, moved; -1 when the row runs no H2)
    double t2 = NAN;
    long long tp[5] = {-1, -1, -1, -1, -1};
    // 4b (--slot-dump): the cache's actions over the run (SlotCache's A_* bits), and the label-clock times of its seeds
    // (MEM: its recalls), from the warm-up
    long long slotCalls = 0, slotAct[7] = {0, 0, 0, 0, 0, 0, 0};
    std::vector<double> slotActs;
    double harnessS = 0, scoreS = 0;
};

double seconds(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// Runs fn(i) for i in [0, n) on `jobs` threads; every failure is kept (item, message), none stops the others.
std::vector<std::string> parallelFor(size_t n, unsigned jobs, const std::function<void(size_t)>& fn,
                                     const std::function<std::string(size_t)>& name) {
    std::vector<std::string> errors;
    std::mutex mu;
    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < std::min<size_t>(jobs, n); t++)
        pool.emplace_back([&] {
            for (size_t i; (i = next++) < n;) {
                try {
                    fn(i);
                } catch (const std::exception& e) {
                    std::lock_guard<std::mutex> g(mu);
                    errors.push_back(name(i) + ": " + e.what());
                }
            }
        });
    for (auto& t : pool) t.join();
    std::sort(errors.begin(), errors.end());
    return errors;
}

std::vector<std::string> completeReviews(const std::string& corpus) {
    const fs::path dir = fs::path(corpus) / bs::HUMAN_DIR;
    if (!fs::is_directory(dir)) throw std::runtime_error("no human reviews at " + dir.string());
    const std::string suffix = ".drums.json";
    std::vector<std::string> out;
    for (const auto& e : fs::directory_iterator(dir)) {
        const std::string n = e.path().filename().string();
        if (n.size() <= suffix.size() || n.compare(n.size() - suffix.size(), std::string::npos, suffix) != 0) continue;
        const Value v = bs::json::parse_file(e.path());
        const Value* c = v.is_object() ? v.find("complete") : nullptr;
        if (c && c->is_bool() && c->as_bool()) out.push_back(n.substr(0, n.size() - suffix.size()));
    }
    std::sort(out.begin(), out.end());
    return out;
}

void prepareTrack(Track& t, const Args& a, const std::string& ffmpeg, const std::string& tmp) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::string mp3 = a.corpus + "/" + t.stem + ".mp3";
    if (!fs::exists(mp3)) throw std::runtime_error("no audio " + mp3);
    fs::create_directories(tmp + "/" + t.stem);
    t.pcm = tmp + "/" + t.stem + "/in.pcm";
    gate::decodeTrack(ffmpeg, mp3, t.pcm, a.levelDb);
    t.endA = plc::runSeconds(static_cast<long long>(fs::file_size(t.pcm)));
    t.truth = bs::load_truth(a.corpus, t.stem, t.endA);   // throws unless a complete review
    if (t.truth->anchors.t.empty()) throw std::runtime_error("a complete review with no anchors");
    t.decodeS = seconds(t0);
}

// 4b's --slot-dump: one line per cycle call, "frame,action,active,recalled,s3_nb,s3_cycle,ic_s3" then 4 fields per slot
// (tracker_harness.cpp, SignalsTrace::slotDump). The actions counted from the warm-up (the report's frame on the labels'
// clock less the kick events' lag), and the times of the seeds (MEM: the recalls).
void readSlotDump(const std::string& path, const RowDef& def, Row& out) {
    const std::vector<std::string> lines = plc::readLines(path);
    if (lines.size() != out.recs.size())
        throw std::runtime_error(std::string(def.name) + ": " + std::to_string(lines.size()) + " slot dump lines against " +
                                 std::to_string(out.recs.size()) + " records");
    const bool mem = std::find(def.args.begin(), def.args.end(), "--slot-cache=mem") != def.args.end();
    for (size_t i = 0; i < lines.size(); i++) {
        std::vector<std::string> f;
        std::string cur;
        for (char c : lines[i] + ",") {
            if (c == ',') {
                f.push_back(cur);
                cur.clear();
            } else {
                cur += c;
            }
        }
        if (f.size() != 7 + 4 * SlotCache::SLOTS)
            throw std::runtime_error(std::string(def.name) + ": slot dump line " + std::to_string(i + 1) + " has " +
                                     std::to_string(f.size()) + " fields");
        const long long frame = std::stoll(f[0]);
        const int act = std::stoi(f[1]);
        if (frame != out.recs[i].frame || act < 0 || act > 127)
            throw std::runtime_error(std::string(def.name) + ": slot dump line " + std::to_string(i + 1) +
                                     " isn't record " + std::to_string(i + 1) + "'s call");
        const double t = static_cast<double>(frame) / plc::FRAMES_PER_S - plc::KICK_EVENT_S;
        if (t < bs::PL_WARMUP_S) continue;
        out.slotCalls++;
        for (int b = 0; b < 7; b++) out.slotAct[b] += (act >> b) & 1;
        if (act & (mem ? SlotCache::A_RECALL : SlotCache::A_SEED)) out.slotActs.push_back(t);
    }
}

void runRow(const Track& t, size_t ri, Row& out, const Args& a, const std::string& tmp) {
    const RowDef& def = rows()[ri];
    const std::string base = tmp + "/" + t.stem + "/row" + std::to_string(ri);
    const std::string rec = base + ".plr", mem = base + ".mem", gdump = base + ".gate", csv = base + ".csv",
                      sdump = base + ".slot", shdump = base + ".pls";
    char fps[32];
    std::snprintf(fps, sizeof fps, "%g", a.fps);
    std::vector<std::string> argv = {a.harness, t.pcm, csv, fps, JITTER, LOOP_SEED};
    argv.insert(argv.end(), def.args.begin(), def.args.end());
    argv.push_back("--pl-record=" + rec);
    if (def.mem) argv.push_back("--pl-mem-dump=" + mem);
    if (def.soft != plc::Soft::NONE) argv.push_back("--pl-gate-dump=" + gdump);
    if (def.slot) argv.push_back("--slot-dump=" + sdump);
    if (def.shadow) argv.push_back("--pl-shadow=" + shdump);
    auto t0 = std::chrono::steady_clock::now();
    const gate::Run h = gate::run(argv, base + ".harness");
    out.harnessS = seconds(t0);
    if (h.exitCode != 0)
        throw std::runtime_error(std::string(def.name) + ": harness exit " + std::to_string(h.exitCode) + ": " +
                                 h.err.substr(0, 2000));
    t0 = std::chrono::steady_clock::now();
    out.recs = plc::readRecords(rec, def.variant);
    const long long frames = std::llround(t.endA * plc::FRAMES_PER_S);
    if (out.recs.back().frame > frames)
        throw std::runtime_error(std::string(def.name) + ": a report at frame " + std::to_string(out.recs.back().frame) +
                                 " after the run's " + std::to_string(frames) + " frames");
    if (def.mem) out.mem = plc::readMemDump(mem, out.recs);
    if (def.soft != plc::Soft::NONE) out.gate = plc::readGateDump(gdump, out.recs);
    if (def.slot) readSlotDump(sdump, def, out);
    if (def.shadow) {
        out.shadows = shd::readShadows(shdump);
        if (out.shadows.size() != out.recs.size())
            throw std::runtime_error(std::string(def.name) + ": " + std::to_string(out.shadows.size()) +
                                     " shadow records against " + std::to_string(out.recs.size()) + " records");
        for (size_t i = 0; i < out.recs.size(); i++)
            shd::checkPair(out.recs[i], out.shadows[i], std::string(def.name) + " record " + std::to_string(i + 1));
    }

    // score_cycles' composition, as chip_pattern_lock.score_run (no seek): from the warm-up to the run's end
    const bs::Truth& tr = *t.truth;
    const auto cyc = def.fold ? plc::placeFoldCycles(out.recs, plc::KICK_EVENT_S)
                              : plc::placeCycles(out.recs, plc::KICK_EVENT_S);
    const double tFrom = bs::PL_WARMUP_S;
    out.end = t.endA - plc::KICK_EVENT_S;
    out.stab = plc::stability(out.recs, plc::KICK_EVENT_S, tFrom, out.end);
    out.rs = bs::score_cycles(cyc, tr, tFrom, out.end);
    if (out.rs.error) throw std::runtime_error(std::string(def.name) + ": " + *out.rs.error);
    // the same call kept whole, for the pairings (pair_micro) and the windows after each boundary
    for (double w : bs::span_window_starts(out.end))
        if (w >= tFrom) out.starts.push_back(w);
    for (const auto& b : tr.bnd)
        if (b.t >= tFrom) out.bt.push_back(b.t);
    std::sort(out.bt.begin(), out.bt.end());
    const std::vector<double>* dc = tr.minor.empty() ? nullptr : &tr.minor;
    out.pl = bs::pattern_lock(cyc, tr.anchors.t, out.bt, out.starts, out.end, 1, {}, nullptr, std::nullopt,
                              bs::TAU_CAP_S, dc, nullptr, tr.q);
    for (int r = 0; r < 2; r++) {
        const double x = out.pl.micro[r].PL, y = out.rs.PL[r];
        if (!(x == y || (std::isnan(x) && std::isnan(y))))
            throw std::runtime_error(std::string(def.name) + ": the kept score's PL " + std::to_string(x) +
                                     " isn't score_cycles' " + std::to_string(y));
    }
    if (def.mem)
        for (size_t i = 0; i < out.recs.size(); i++) {
            if (cyc[i].start < tFrom || cyc[i].start >= out.end) continue;
            out.memCycles++;
            out.memNone += out.mem[i].memories == 0 ? 1 : 0;
            for (int k = 0; k < 3; k++) out.memCarried[k] += plc::carried(out.mem[i], k) ? 1 : 0;
        }
    if (def.soft != plc::Soft::NONE)
        for (size_t i = 0; i < out.recs.size(); i++) {
            if (cyc[i].start < tFrom || cyc[i].start >= out.end) continue;
            const auto& g = out.gate[i];
            out.gateCycles++;
            out.softCycles += plc::readSoft(g, def.soft) ? 1 : 0;
            out.qOnlySoft += g.qSoft && !g.gateSoft ? 1 : 0;
            out.gateOnlySoft += g.gateSoft && !g.qSoft ? 1 : 0;
        }
    // H2 (plan 5.3h): its actions, and T2 at the row's phase (the harness's rows: their phase column)
    if (std::any_of(def.args.begin(), def.args.end(),
                    [](const std::string& x) { return x.rfind("--tatum-period=", 0) == 0; })) {
        const size_t at = h.err.find("[TATUM-PERIOD] ");
        if (at == std::string::npos) throw std::runtime_error(std::string(def.name) + ": no [TATUM-PERIOD] line");
        const std::string line = h.err.substr(at, h.err.find('\n', at) - at);
        static const char* const KEYS[5] = {"decisions", "absent", "abstain", "kept", "moved"};
        for (int k = 0; k < 5; k++) {
            const std::string key = std::string(" ") + KEYS[k] + "=";
            const size_t q = line.find(key);
            if (q == std::string::npos) throw std::runtime_error(std::string(def.name) + ": [TATUM-PERIOD] has no " + KEYS[k]);
            out.tp[k] = std::stoll(line.substr(q + key.size()));
        }
    }
    if (!g_screen->t2Pairs.empty()) {
        const tracker_metrics::Run r = tracker_metrics::fromCsv(gate::readCsv(csv));
        if (r.t.empty()) throw std::runtime_error(std::string(def.name) + ": no rows");
        std::vector<double> tl;
        for (double x : r.t) tl.push_back(x - plc::KICK_EVENT_S);
        out.t2 = phm::t2(tl, r.phase, tr.kicks).mean;
    }
    out.scoreS = seconds(t0);
    fs::remove(csv);
}

// Every row's cycle calls are those of the first row on its period (K_gate's for today's): the variant changes only the
// signal's bins and lock (plan 4.27, L4). which: the rows' indices into rows().
void checkSameCycles(const std::vector<Row>& r, const std::vector<size_t>& which) {
    for (size_t ri = 1; ri < r.size(); ri++) {
        size_t first = 0;
        while (rows()[which[first]].period != rows()[which[ri]].period) first++;
        if (first == ri) continue;
        const auto& g = r[first].recs;
        const std::string ref = rows()[which[first]].name;
        const auto& x = r[ri].recs;
        const std::string name = rows()[which[ri]].name;
        if (x.size() != g.size())
            throw std::runtime_error(name + ": " + std::to_string(x.size()) + " cycle records against " + ref + "'s " +
                                     std::to_string(g.size()));
        for (size_t i = 0; i < g.size(); i++)
            if (x[i].frame != g[i].frame || x[i].backQ != g[i].backQ || x[i].pQ != g[i].pQ ||
                x[i].foldLen != g[i].foldLen || x[i].foldBins != g[i].foldBins || x[i].foldLock != g[i].foldLock)
                throw std::runtime_error(name + ": cycle " + std::to_string(i + 1) + " isn't " + ref +
                                         "'s (the variant moved a cycle call or the fold)");
    }
}

double share(long long a, long long b) { return b > 0 ? static_cast<double>(a) / static_cast<double>(b) : NAN; }

int usage(const char* argv0) {
    std::fprintf(stderr,
                 "usage: %s --harness PATH [--screen kmem|kq|s1cycle|slot|tatum|shadow] [--corpus DIR] [--tracks STEM ...] [--jobs N] "
                 "[--ffmpeg PATH] [--json PATH] [--fps F] [--level-db DB] [--diag STEM [--diag-rows K_gate,...]]\n",
                 argv0);
    return 2;
}

// A row's key for --diag-rows: lower case without spaces, '=' or '_' ("K_mem b=7 +T" and "K_mem_b7+T": kmemb7+t).
std::string rowKey(const std::string& s) {
    std::string o;
    for (char c : s)
        if (c != ' ' && c != '=' && c != '_') o += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return o;
}

// Bins of a cycle as times in it (ms): j / len x the period.
std::string binsMs(const std::vector<long long>& bins, int len, double periodS) {
    if (bins.empty()) return "-";
    std::string o;
    for (long long j : bins) {
        char b[24];
        std::snprintf(b, sizeof b, "%s%.0f", o.empty() ? "" : ",", 1000.0 * periodS * static_cast<double>(j) / len);
        o += b;
    }
    return o;
}

// Hits in [w0, w1) as ms from w0.
std::string hitsMs(const std::vector<double>& t, double w0, double w1) {
    std::string o;
    for (double x : t)
        if (x >= w0 && x < w1) {
            char b[24];
            std::snprintf(b, sizeof b, "%s%.0f", o.empty() ? "" : ",", 1000.0 * (x - w0));
            o += b;
        }
    return o.empty() ? "-" : o;
}

// --diag STEM: one track, the chosen rows, per scorer window and per cycle (pl_study's header).
int runDiag(const Args& a, const std::string& ffmpeg, const std::string& tmp) {
    std::vector<size_t> which;
    for (size_t at = 0;;) {
        const size_t comma = a.diagRows.find(',', at);
        const std::string want = rowKey(a.diagRows.substr(at, comma == std::string::npos ? std::string::npos : comma - at));
        size_t found = rows().size();
        for (size_t ri = 0; ri < rows().size(); ri++)
            if (rowKey(rows()[ri].name) == want) found = ri;
        if (found == rows().size()) {
            std::string names;
            for (const auto& r : rows()) names += std::string(names.empty() ? "" : ", ") + r.name;
            std::fprintf(stderr, "ERROR: --diag-rows: no row '%s' (rows: %s)\n", want.c_str(), names.c_str());
            return 2;
        }
        if (std::find(which.begin(), which.end(), found) != which.end()) {
            std::fprintf(stderr, "ERROR: --diag-rows: %s twice\n", rows()[found].name);
            return 2;
        }
        if (!which.empty() && rows()[found].period != rows()[which[0]].period) {
            std::fprintf(stderr, "ERROR: --diag-rows: %s runs on another period than %s (one period a diagnostic)\n",
                         rows()[found].name, rows()[which[0]].name);
            return 2;
        }
        which.push_back(found);
        if (comma == std::string::npos) break;
        at = comma + 1;
    }
    Track t;
    t.stem = a.diag;
    std::vector<Row> res(which.size());
    std::vector<std::string> errors;
    try {
        prepareTrack(t, a, ffmpeg, tmp);
    } catch (const std::exception& e) {
        errors.push_back(t.stem + ": " + e.what());
    }
    if (errors.empty())
        errors = parallelFor(
            which.size(), a.jobs, [&](size_t k) { runRow(t, which[k], res[k], a, tmp); },
            [&](size_t k) { return t.stem + " " + rows()[which[k]].name; });
    if (errors.empty()) {
        try {
            checkSameCycles(res, which);
        } catch (const std::exception& e) {
            errors.push_back(t.stem + ": " + e.what());
        }
    }
    fs::remove_all(tmp);
    if (!errors.empty()) {
        for (const auto& e : errors) std::fprintf(stderr, "ERROR %s\n", e.c_str());
        std::fprintf(stderr, "[DIAG FAIL] %zu error(s)\n", errors.size());
        return 1;
    }
    const bs::Truth& tr = *t.truth;
    const Row& r0 = res[0];
    const auto cyc = plc::placeCycles(r0.recs, plc::KICK_EVENT_S);
    std::printf("DIAG %s: %.1f s, %zu cycles, rows", t.stem.c_str(), t.endA, r0.recs.size());
    for (size_t k = 0; k < which.size(); k++)
        std::printf(" %s (PL_f %s, F_f %s)", rows()[which[k]].name, f3(res[k].rs.PL[0]).c_str(),
                    u3(res[k].rs.F[0]).c_str());
    std::printf("\nWindows: score_cycles' [w, w + %.0f s) at %.0f s hops from %.0f s, on the labels' clock. Per window "
                "and row: F_f, F0 (the window's exact chance F_f), m matched / p predicted / l anchors (labels "
                "less don't-care), '-' unscored; then the labelled kicks K and snares S as ms from the window's "
                "start. Per cycle (listed under the window in whose first %.0f s it starts; the last window takes the "
                "rest): its number, start (s, and ms from the window's start), period (frames), report frame, each "
                "row's predicted bins (ms in the cycle); for K_gate and K_q the predictor read, the switch rate (a "
                "minute), Q and its two map values; for K_mem, the memories present with their weights "
                "(1/255), each memory's own reading (ms in the cycle) and S3's view (its cycle in frames / its bins; "
                "'no view' without one; S3 is absent outside 4%% of the cycle in force).\n",
                bs::WIN_S, bs::HOP_S, bs::PL_WARMUP_S, bs::HOP_S);
    const auto& starts = r0.starts;
    size_t c = 0;
    while (c < cyc.size() && cyc[c].start < (starts.empty() ? 0.0 : starts[0])) c++;
    for (size_t w = 0; w < starts.size(); w++) {
        const double w0 = starts[w], w1 = w0 + bs::WIN_S;
        std::printf("w %6.1f", w0);
        for (size_t k = 0; k < which.size(); k++) {
            const auto& pl = res[k].pl;
            if (!pl.real.scored[w]) {
                std::printf(" | %s -", rows()[which[k]].name);
                continue;
            }
            std::printf(" | %s F %s F0 %s m %.0f p %.0f l %.0f", rows()[which[k]].name, u3(pl.real.F_f[w]).c_str(),
                        u3(pl.F0_f[w]).c_str(), pl.real.m[w], pl.real.m[w] + pl.real.up[w],
                        pl.real.m[w] + pl.real.ua[w]);
        }
        std::printf(" | K %s S %s\n", hitsMs(tr.kicks, w0, w1).c_str(), hitsMs(tr.snares, w0, w1).c_str());
        const double until = w + 1 < starts.size() ? w0 + bs::HOP_S : std::numeric_limits<double>::infinity();
        for (; c < cyc.size() && cyc[c].start < until; c++) {
            const auto& rec = r0.recs[c];
            std::printf("  c %4lld %8.3f (%+5.0f) P %6.2f f%-6lld", rec.cycle, cyc[c].start, 1000.0 * (cyc[c].start - w0),
                        rec.periodFrames(), rec.frame);
            for (size_t k = 0; k < which.size(); k++) {
                const auto& x = res[k].recs[c];
                const bool fold = rows()[which[k]].fold;
                std::printf(" | %s %s", rows()[which[k]].name,
                            (fold ? binsMs(x.foldBins, x.foldLen, cyc[c].period) : binsMs(x.bins, x.len, cyc[c].period))
                                .c_str());
                if (rows()[which[k]].soft != plc::Soft::NONE) {
                    const auto& g = res[k].gate[c];
                    char q[32];
                    if (g.hasQ) std::snprintf(q, sizeof q, "%.3f", g.q);
                    else std::snprintf(q, sizeof q, "none");
                    std::printf(" [%s; rate %.1f Q %s rep %s peak %s]",
                                plc::readSoft(g, rows()[which[k]].soft) ? "soft" : "snare", g.rate, q,
                                g.hasRep ? u3(g.rep).c_str() : "none", g.hasPeak ? u3(g.peak).c_str() : "none");
                }
                if (!rows()[which[k]].mem) continue;
                const auto& m = res[k].mem[c];
                std::string mem;
                for (int j = 0; j < 3; j++)
                    if ((m.memories >> j) & 1)
                        mem += std::string(mem.empty() ? "" : " ") + MEM_NAMES[j] + " " + std::to_string(m.w[j]) + " (" +
                               binsMs(m.peaks[j], x.len, cyc[c].period) + ")";
                char view[64];
                if (m.s3Nb > 0)
                    std::snprintf(view, sizeof view, "S3 view %.2f/%d", m.s3PeriodF, m.s3Nb);
                else
                    std::snprintf(view, sizeof view, "S3 no view");
                std::printf(" [%s; %s]", mem.empty() ? "no memory" : mem.c_str(), view);
            }
            std::printf("\n");
        }
    }
    return 0;
}

}  // namespace

// --screen shadow (plan Part C): each variant rebuilt from K_gate's records and shadows against its own run, record by
// record and score by score, and K_mem's memories alone against K_mem b=7's own readings. Exit 1 on any difference.
int shadowReplay(const std::vector<Track>& tracks, const std::vector<std::vector<Row>>& res) {
    const size_t nR = rows().size();
    std::printf("%s\n%zu tracks (complete reviews); PL_f at h = 1 per expert, from K_gate's shadow; exact: each variant's "
                "rebuilt records and score against its own run\n\n",
                g_screen->title, tracks.size());
    std::printf("%-30s %5s", "track", "recs");
    for (int e = 0; e < shd::EXPERTS; e++) std::printf(" %7s", shd::expertName(e));
    std::printf("  %s\n", "exact");
    long long diffs = 0, memChecked = 0;
    for (size_t i = 0; i < tracks.size(); i++) {
        const Row& g = res[i][GATE];
        const bs::Truth& tr = *tracks[i].truth;
        std::string why;
        double pl[shd::EXPERTS];
        for (int e = 0; e < shd::EXPERTS; e++) {
            std::vector<plc::Record> recs;
            for (size_t k = 0; k < g.recs.size(); k++) recs.push_back(shd::expertRecord(g.recs[k], g.shadows[k], e));
            const bs::RunScore rs = bs::score_cycles(plc::placeCycles(recs, plc::KICK_EVENT_S), tr, bs::PL_WARMUP_S, g.end);
            pl[e] = rs.PL[0];
            // the variants' own runs
            for (size_t ri = 0; ri < nR; ri++) {
                if (shd::expertOf(rows()[ri].variant) != e) continue;
                const Row& o = res[i][ri];
                bool same = o.recs.size() == recs.size();
                for (size_t k = 0; same && k < recs.size(); k++)
                    same = recs[k].bins == o.recs[k].bins && recs[k].len == o.recs[k].len &&
                           recs[k].cycle == o.recs[k].cycle && recs[k].frame == o.recs[k].frame &&
                           recs[k].backQ == o.recs[k].backQ && recs[k].pQ == o.recs[k].pQ;
                if (!same) why += std::string(" ") + rows()[ri].name + "'s records;";
                if (bs::json::dump(rs.as_dict(false)) != bs::json::dump(o.rs.as_dict(false)))
                    why += std::string(" ") + rows()[ri].name + "'s PL;";
                if (rows()[ri].mem)   // K_mem b=7's memories alone (its dump) against the shadow's F and S3
                    for (size_t k = 0; k < g.recs.size(); k++)
                        for (int m = 0; m < 2; m++) {
                            const int ex = m == 0 ? shd::F : shd::S3;
                            const bool present = (o.mem[k].memories >> m) & 1;
                            if (present != (g.shadows[k].len[ex] > 0) || o.mem[k].peaks[m] != g.shadows[k].bins[ex]) {
                                if (why.find("alone") == std::string::npos)
                                    why += std::string(" ") + shd::expertName(ex) + " alone (record " +
                                           std::to_string(k + 1) + ");";
                            }
                            memChecked++;
                        }
            }
        }
        std::printf("%-30s %5zu", tracks[i].stem.c_str(), g.recs.size());
        for (int e = 0; e < shd::EXPERTS; e++) std::printf(" %7s", f3(pl[e]).c_str());
        std::printf("  %s\n", why.empty() ? "yes" : ("NO:" + why).c_str());
        diffs += why.empty() ? 0 : 1;
    }
    std::printf("\n%lld memory readings checked against K_mem b=7's own\n", memChecked);
    if (diffs) {
        std::printf("[SHADOW FAIL] %lld track(s) where the replay isn't a variant's own run\n", diffs);
        return 1;
    }
    std::printf("SHADOW REPLAY EXACT: every variant rebuilt from K_gate's shadow is its own run, records and PL, on %zu "
                "tracks\n", tracks.size());
    return 0;
}

int main(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; i++) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(k + " needs a value");
            return argv[++i];
        };
        try {
            if (k == "--harness") a.harness = val();
            else if (k == "--ffmpeg") a.ffmpeg = val();
            else if (k == "--corpus") a.corpus = val();
            else if (k == "--json") a.json = val();
            else if (k == "--fps") a.fps = std::stod(val());
            else if (k == "--level-db") a.levelDb = std::stod(val());
            else if (k == "--diag") a.diag = val();
            else if (k == "--diag-rows") a.diagRows = val();
            else if (k == "--screen") a.screen = val();
            else if (k == "--jobs") a.jobs = static_cast<unsigned>(std::max(1, std::stoi(val())));
            else if (k == "--tracks") {
                while (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) a.tracks.push_back(argv[++i]);
            } else return usage(argv[0]);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
            return usage(argv[0]);
        }
    }
    if (a.harness.empty()) return usage(argv[0]);
    for (const auto& sc : screens())
        if (a.screen == sc.key) g_screen = &sc;
    if (!g_screen) {
        std::fprintf(stderr, "--screen: no screen '%s' (kmem, kq, s1cycle, slot, tatum, shadow)\n", a.screen.c_str());
        return usage(argv[0]);
    }
    if (a.diagRows.empty()) a.diagRows = g_screen->diagRows;
    if (!a.diag.empty() && (!a.json.empty() || !a.tracks.empty())) {
        std::fprintf(stderr, "--diag runs one track and writes no JSON: not with --tracks or --json\n");
        return usage(argv[0]);
    }
    const auto tStart = std::chrono::steady_clock::now();

    std::string ffmpeg;
    std::vector<std::string> stems;
    try {
        ffmpeg = gate::findFfmpeg(a.ffmpeg);
        stems = a.tracks.empty() ? completeReviews(a.corpus) : a.tracks;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
    if (stems.empty()) {
        std::fprintf(stderr, "ERROR: no complete review in %s\n", a.corpus.c_str());
        return 1;
    }
    const char* tmpEnv = std::getenv("TMPDIR");
    std::string tmpl = std::string(tmpEnv && *tmpEnv ? tmpEnv : "/tmp") + "/pl_study.XXXXXX";
    if (!mkdtemp(tmpl.data())) {
        std::perror("mkdtemp");
        return 1;
    }
    const std::string tmp = tmpl;
    if (!a.diag.empty()) return runDiag(a, ffmpeg, tmp);
    const size_t nR = rows().size();

    std::vector<Track> tracks(stems.size());
    for (size_t i = 0; i < stems.size(); i++) tracks[i].stem = stems[i];
    std::vector<std::string> errors = parallelFor(
        tracks.size(), a.jobs, [&](size_t i) { prepareTrack(tracks[i], a, ffmpeg, tmp); },
        [&](size_t i) { return tracks[i].stem; });
    std::vector<std::vector<Row>> res(tracks.size(), std::vector<Row>(nR));
    if (errors.empty()) {
        errors = parallelFor(
            tracks.size() * nR, a.jobs, [&](size_t k) { runRow(tracks[k / nR], k % nR, res[k / nR][k % nR], a, tmp); },
            [&](size_t k) { return tracks[k / nR].stem; });
    }
    if (errors.empty())
        for (size_t i = 0; i < tracks.size(); i++) {
            try {
                std::vector<size_t> all(nR);
                for (size_t ri = 0; ri < nR; ri++) all[ri] = ri;
                checkSameCycles(res[i], all);
            } catch (const std::exception& e) {
                errors.push_back(tracks[i].stem + ": " + e.what());
            }
        }
    fs::remove_all(tmp);
    if (!errors.empty()) {
        for (const auto& e : errors) std::fprintf(stderr, "ERROR %s\n", e.c_str());
        std::fprintf(stderr, "[STUDY FAIL] %zu error(s): no verdict\n", errors.size());
        return 1;
    }

    if (std::string(g_screen->key) == "shadow") return shadowReplay(tracks, res);

    // ---- the pairs: the primary (against K_gate) first, then the secondary rows ----
    const Screen& sc = *g_screen;
    std::vector<Pair> pairs = {sc.primary};
    pairs.insert(pairs.end(), sc.secondary.begin(), sc.secondary.end());
    const size_t nP = pairs.size();
    const size_t PRIMARY = sc.primary.a, BASE = sc.primary.b;   // kmem and kq: BASE is K_gate (GATE)

    // ---- per track: each pair on the windows both score, and (kmem) the 15 s after each boundary ----
    struct Break {
        size_t track;
        double t;
        int windows;
        std::vector<double> pl15f, pl15u;   // per row (K_gate's own at GATE)
        std::vector<std::optional<bs::RelockRow>> relock;
        std::vector<std::string> sources;
    };
    std::vector<std::vector<bs::PairMicro>> pm(tracks.size(), std::vector<bs::PairMicro>(nP));
    std::vector<Break> breaks;
    for (size_t i = 0; i < tracks.size(); i++) {
        const auto& g = res[i][GATE];
        for (size_t pi = 0; pi < nP; pi++) {
            pm[i][pi] = bs::pair_micro(res[i][pairs[pi].a].pl, res[i][pairs[pi].b].pl);
            if (pi != 0) continue;
            if (!std::isfinite(pm[i][pi].a_f) || !std::isfinite(pm[i][pi].b_f)) {
                std::fprintf(stderr, "ERROR %s: the primary PL isn't finite (%s %g, %s %g)\n",
                             tracks[i].stem.c_str(), rows()[PRIMARY].name, pm[i][pi].a_f, rows()[BASE].name,
                             pm[i][pi].b_f);
                return 1;
            }
        }
        if (!sc.relock) continue;
        std::vector<std::pair<double, std::vector<std::string>>> src;
        for (const auto& b : tracks[i].truth->bnd)
            if (b.t >= bs::PL_WARMUP_S) src.push_back({b.t, b.sources});
        std::sort(src.begin(), src.end());
        if (src.size() != g.bt.size()) {
            std::fprintf(stderr, "ERROR %s: %zu boundaries against the score's %zu\n", tracks[i].stem.c_str(),
                         src.size(), g.bt.size());
            return 1;
        }
        for (size_t k = 0; k < g.bt.size(); k++) {
            Break br;
            br.track = i;
            br.t = g.bt[k];
            br.sources = src[k].second;
            const auto mask = plc::afterMask(g.starts, br.t);
            br.windows = 0;
            for (size_t w = 0; w < mask.size(); w++) br.windows += mask[w] && g.pl.real.scored[w] ? 1 : 0;
            for (size_t ri = 0; ri < nR; ri++) {
                const auto m = bs::pair_micro(res[i][ri].pl, g.pl, &mask);
                br.pl15f.push_back(m.a_f);
                br.pl15u.push_back(m.a_u);
                const auto& rl = res[i][ri].rs.relock;
                br.relock.push_back(k < rl.size() ? rl[k] : std::nullopt);
            }
            breaks.push_back(br);
        }
    }

    // ---- the decision rule ----
    std::vector<Summary> rowF(nP), rowU(nP);
    for (size_t pi = 0; pi < nP; pi++) {
        std::vector<double> af, bf, au, bu;
        for (size_t i = 0; i < tracks.size(); i++) {
            const auto& m = pm[i][pi];
            if (!std::isfinite(m.a_f) || !std::isfinite(m.b_f)) {
                std::fprintf(stderr, "ERROR %s: %s's PL_f isn't finite\n", tracks[i].stem.c_str(),
                             pairName(pairs[pi]).c_str());
                return 1;
            }
            af.push_back(m.a_f);
            bf.push_back(m.b_f);
            if (std::isfinite(m.a_u) && std::isfinite(m.b_u)) {
                au.push_back(m.a_u);
                bu.push_back(m.b_u);
            }
        }
        rowF[pi] = summarize(af, bf);
        rowU[pi] = summarize(au, bu);
    }
    std::vector<double> ra, rb;
    int breaksUnscored = 0;
    for (const auto& br : breaks) {
        if (std::isfinite(br.pl15f[PRIMARY]) && std::isfinite(br.pl15f[GATE])) {
            ra.push_back(br.pl15f[PRIMARY]);
            rb.push_back(br.pl15f[GATE]);
        } else {
            breaksUnscored++;
        }
    }
    Summary relock = sc.relock ? summarize(ra, rb) : Summary();
    // H2's scalar secondaries (plan 5.3h): T2 and family flips a minute, per track a - b (a track with T2 NaN in either
    // row is left out of that pair only)
    auto scalarPair = [&](const Pair& p, bool t2) {
        std::vector<double> xa, xb;
        for (size_t i = 0; i < tracks.size(); i++) {
            const Row &ra2 = res[i][p.a], &rb2 = res[i][p.b];
            const double va = t2 ? ra2.t2 : ra2.stab.flipsPerMin(), vb = t2 ? rb2.t2 : rb2.stab.flipsPerMin();
            if (std::isfinite(va) && std::isfinite(vb)) xa.push_back(va), xb.push_back(vb);
        }
        return summarize(xa, xb);
    };
    std::vector<Summary> t2S, flipS;
    for (const Pair& p : sc.t2Pairs) t2S.push_back(scalarPair(p, true));
    for (const Pair& p : sc.flipPairs) flipS.push_back(scalarPair(p, false));
    // BH over the secondary rows (and the relock row, and H2's scalar rows)
    std::vector<double> ps;
    for (size_t pi = 1; pi < nP; pi++) ps.push_back(rowF[pi].p);
    if (sc.relock) ps.push_back(relock.n ? relock.p : NAN);
    for (const auto& x : t2S) ps.push_back(x.n ? x.p : NAN);
    for (const auto& x : flipS) ps.push_back(x.n ? x.p : NAN);
    const auto qs = pls::bh(ps);
    for (size_t pi = 1; pi < nP; pi++) rowF[pi].q = qs[pi - 1];
    size_t qi = nP - 1;
    if (sc.relock) relock.q = qs[qi++];
    for (auto& x : t2S) x.q = qs[qi++];
    for (auto& x : flipS) x.q = qs[qi++];

    // ---- 4b's break rows (plan phase 4, 4b, pre-registered 2026-12-09): PL15_f and tau per pair, Holm over the pairs;
    // the whole track per pair, BH over the pairs; the bar ----
    struct BreakRow {
        Summary pl15, tau, whole;
        double pl15Holm = NAN, tauHolm = NAN, wholeQ = NAN;
        int unscored = 0;
        bool pass = false;
    };
    std::vector<BreakRow> brs(sc.breakPairs.size());
    {
        std::vector<double> pp, tp, wp;
        for (size_t k = 0; k < brs.size(); k++) {
            const Pair& bp = sc.breakPairs[k];
            std::vector<double> a15, b15, ta, tb, wa, wb;
            for (const auto& br : breaks) {
                if (std::isfinite(br.pl15f[bp.a]) && std::isfinite(br.pl15f[bp.b])) {
                    a15.push_back(br.pl15f[bp.a]);
                    b15.push_back(br.pl15f[bp.b]);
                } else {
                    brs[k].unscored++;
                }
                if (br.relock[bp.a] && br.relock[bp.b]) {
                    ta.push_back(br.relock[bp.a]->tau);
                    tb.push_back(br.relock[bp.b]->tau);
                }
            }
            for (size_t i = 0; i < tracks.size(); i++) {
                const auto m = bs::pair_micro(res[i][bp.a].pl, res[i][bp.b].pl);
                if (!std::isfinite(m.a_f) || !std::isfinite(m.b_f)) {
                    std::fprintf(stderr, "ERROR %s: %s's PL_f isn't finite\n", tracks[i].stem.c_str(),
                                 pairName(bp).c_str());
                    return 1;
                }
                wa.push_back(m.a_f);
                wb.push_back(m.b_f);
            }
            brs[k].pl15 = summarize(a15, b15);
            brs[k].tau = summarize(ta, tb);
            brs[k].whole = summarize(wa, wb);
            pp.push_back(brs[k].pl15.n ? brs[k].pl15.p : NAN);
            tp.push_back(brs[k].tau.n ? brs[k].tau.p : NAN);
            wp.push_back(brs[k].whole.p);
        }
        const auto ph = pls::holm(pp), th = pls::holm(tp), wq = pls::bh(wp);
        for (size_t k = 0; k < brs.size(); k++) {
            BreakRow& b = brs[k];
            b.pl15Holm = ph[k];
            b.tauHolm = th[k];
            b.wholeQ = wq[k];
            const bool gain = b.pl15.n && b.pl15.mean > 0 && b.pl15Holm <= ALPHA;
            const bool slower = b.tau.n && b.tau.mean > 0 && b.tauHolm <= ALPHA;
            const bool loss = b.whole.mean < 0 && b.wholeQ <= ALPHA;
            b.pass = gain && !slower && !loss;
        }
    }

    // ---- print ----
    std::printf("%s, %zu complete reviews, %g fps, %g dB, the lock signal at the kick events' known lag %.4f s, scored "
                "from %.0f s to the run's end at h = 1 on the exact rot-16ths chance level\n\n",
                sc.title, tracks.size(), a.fps, a.levelDb, plc::KICK_EVENT_S, bs::PL_WARMUP_S);
    std::printf("PER TRACK: PL_f (PL_u) of %s and %s, and each pair's difference (PL_f, the windows both score)\n",
                rows()[BASE].name, rows()[PRIMARY].name);
    std::printf("%-30s %15s %15s", "track", rows()[BASE].name, rows()[PRIMARY].name);
    for (size_t pi = 0; pi < nP; pi++) std::printf(" %16s", pairName(pairs[pi]).c_str());
    std::printf("\n");
    for (size_t i = 0; i < tracks.size(); i++) {
        const auto& g = res[i][BASE].rs;
        const auto& p = res[i][PRIMARY].rs;
        std::printf("%-30s %7s (%s) %7s (%s)", tracks[i].stem.c_str(), f3(g.PL[0]).c_str(), u3(g.PL[1]).c_str(),
                    f3(p.PL[0]).c_str(), u3(p.PL[1]).c_str());
        for (size_t pi = 0; pi < nP; pi++) std::printf(" %16s", f3(pm[i][pi].a_f - pm[i][pi].b_f).c_str());
        std::printf("\n");
    }
    std::printf("\nPER TRACK: F_f and F0_f (%s / %s), lock share (%s / %s), cycles, boundaries", rows()[BASE].name,
                rows()[PRIMARY].name, rows()[BASE].name, rows()[PRIMARY].name);
    const bool anyMem = std::any_of(rows().begin(), rows().end(), [](const RowDef& r) { return r.mem; });
    std::vector<size_t> softRows;
    for (size_t ri = 0; ri < nR; ri++)
        if (rows()[ri].soft != plc::Soft::NONE) softRows.push_back(ri);
    if (anyMem)
        std::printf(", and the share of %s's cycles each memory carried more than half the weight (none: no memory)",
                    rows()[PRIMARY].name);
    if (!softRows.empty())
        std::printf(", the share of cycles from the warm-up on K_soft per row, and where K_q's and K_gate's choices "
                    "disagree (q>g: K_q soft, K_gate snare; g>q: the reverse; the primary's run)");
    std::printf("\n%-30s %13s %13s %13s %6s %4s", "track", "F_f", "F0_f", "lock share", "cycles", "bnd");
    if (anyMem) std::printf(" %6s %6s %6s %6s", ">F", ">S3", ">T", "none");
    for (size_t ri : softRows) std::printf(" %14s", (std::string("soft ") + rows()[ri].name).c_str());
    if (!softRows.empty()) std::printf(" %6s %6s", "q>g", "g>q");
    std::printf("\n");
    for (size_t i = 0; i < tracks.size(); i++) {
        const auto& g = res[i][BASE];
        const auto& p = res[i][PRIMARY];
        std::printf("%-30s %6s/%6s %6s/%6s %6s/%6s %6lld %4zu", tracks[i].stem.c_str(), u3(g.rs.F[0]).c_str(),
                    u3(p.rs.F[0]).c_str(), u3(g.rs.F0[0]).c_str(), u3(p.rs.F0[0]).c_str(),
                    u3(share(g.rs.lock_share.first, g.rs.lock_share.second)).c_str(),
                    u3(share(p.rs.lock_share.first, p.rs.lock_share.second)).c_str(), p.rs.cycles,
                    g.bt.size());
        if (anyMem)
            std::printf(" %6s %6s %6s %6s", u3(share(p.memCarried[0], p.memCycles)).c_str(),
                        u3(share(p.memCarried[1], p.memCycles)).c_str(), u3(share(p.memCarried[2], p.memCycles)).c_str(),
                        u3(share(p.memNone, p.memCycles)).c_str());
        for (size_t ri : softRows)
            std::printf(" %14s", u3(share(res[i][ri].softCycles, res[i][ri].gateCycles)).c_str());
        if (!softRows.empty())
            std::printf(" %6s %6s", u3(share(p.qOnlySoft, p.gateCycles)).c_str(),
                        u3(share(p.gateOnlySoft, p.gateCycles)).c_str());
        std::printf("\n");
    }
    // the period's stability (plan 5.3c): per period in force, the first row on it (every row on it has its cycles)
    std::vector<size_t> periodRows;
    for (size_t ri = 0; ri < nR; ri++) {
        bool seen = false;
        for (size_t pr : periodRows) seen = seen || rows()[pr].period == rows()[ri].period;
        if (!seen) periodRows.push_back(ri);
    }
    std::vector<std::array<double, 2>> stabMean(periodRows.size(), {0.0, 0.0});
    if (periodRows.size() > 1) {
        std::printf("\nPER TRACK: the period in force, family flips / period jumps a minute (consecutive cycles not in "
                    "one x1/x2/x4 family / more than 4%% apart; cycles starting from the warm-up)\n%-30s", "track");
        for (size_t pr : periodRows) std::printf(" %15s", PERIOD_NAMES[rows()[pr].period]);
        std::printf("\n");
        for (size_t i = 0; i < tracks.size(); i++) {
            std::printf("%-30s", tracks[i].stem.c_str());
            for (size_t k = 0; k < periodRows.size(); k++) {
                const auto& st = res[i][periodRows[k]].stab;
                std::printf("     %5.1f/%5.1f", st.flipsPerMin(), st.jumpsPerMin());
                stabMean[k][0] += st.flipsPerMin() / static_cast<double>(tracks.size());
                stabMean[k][1] += st.jumpsPerMin() / static_cast<double>(tracks.size());
            }
            std::printf("\n");
        }
        std::printf("%-30s", "mean");
        for (const auto& m : stabMean) std::printf("     %5.1f/%5.1f", m[0], m[1]);
        std::printf("\n");
    }
    // H2's actions per track (plan 5.3h; reported): the shares of decisions with the tatum absent, abstaining and kept,
    // and of those whose period H2 moved, for each row running H2 on its own period (the first such row), and T2
    std::vector<size_t> tpRows;
    for (size_t ri = 0; ri < nR; ri++)
        if (res.front()[ri].tp[0] >= 0 &&
            std::none_of(tpRows.begin(), tpRows.end(), [&](size_t x) { return rows()[x].period == rows()[ri].period; }))
            tpRows.push_back(ri);
    if (!tpRows.empty()) {
        std::printf("\nPER TRACK: H2's actions, shares of decisions (absent / abstain / kept / moved)");
        if (!sc.t2Pairs.empty()) std::printf(", and T2 (%s / %s)", rows()[sc.t2Pairs[0].b].name, rows()[sc.t2Pairs[0].a].name);
        std::printf("\n%-30s", "track");
        for (size_t ri : tpRows) std::printf(" %27s", rows()[ri].name);
        std::printf("\n");
        std::vector<std::array<double, 4>> mean(tpRows.size(), {0, 0, 0, 0});
        for (size_t i = 0; i < tracks.size(); i++) {
            std::printf("%-30s", tracks[i].stem.c_str());
            for (size_t k = 0; k < tpRows.size(); k++) {
                const auto& r = res[i][tpRows[k]];
                double sh[4];
                for (int j = 0; j < 4; j++) sh[j] = share(r.tp[j + 1], r.tp[0]);
                for (int j = 0; j < 4; j++) mean[k][j] += sh[j] / static_cast<double>(tracks.size());
                std::printf("     %s/%s/%s/%s", u3(sh[0]).c_str(), u3(sh[1]).c_str(), u3(sh[2]).c_str(), u3(sh[3]).c_str());
            }
            if (!sc.t2Pairs.empty())
                std::printf("   T2 %s / %s", f3(res[i][sc.t2Pairs[0].b].t2).c_str(), f3(res[i][sc.t2Pairs[0].a].t2).c_str());
            std::printf("\n");
        }
        std::printf("%-30s", "mean");
        for (const auto& m : mean) std::printf("     %s/%s/%s/%s", u3(m[0]).c_str(), u3(m[1]).c_str(), u3(m[2]).c_str(), u3(m[3]).c_str());
        std::printf("\n");
    }
    if (sc.relock) {
        std::printf("\nPER BOUNDARY: PL_f in the 15 s after it (K_gate, %s, their difference) and the re-lock time "
                    "tau (s; * capped, not locked)\n",
                    rows()[PRIMARY].name);
        for (const auto& br : breaks) {
            auto tau = [&](size_t ri) {
                const auto& r = br.relock[ri];
                if (!r) return std::string("   -  ");
                char b[32];
                std::snprintf(b, sizeof b, "%5.1f%s", r->tau, r->locked ? " " : "*");
                return std::string(b);
            };
            std::string src;
            for (const auto& s : br.sources) src += (src.empty() ? "" : "+") + s;
            std::printf("  %-30s t %7.2f (%s) windows %2d  PL15 %s %s d %s  tau %s %s", tracks[br.track].stem.c_str(),
                        br.t, src.c_str(), br.windows, f3(br.pl15f[GATE]).c_str(), f3(br.pl15f[PRIMARY]).c_str(),
                        f3(br.pl15f[PRIMARY] - br.pl15f[GATE]).c_str(), tau(GATE).c_str(), tau(PRIMARY).c_str());
            // 4b: each break pair's PL15 difference and tau (a, b)
            for (const Pair& bp : sc.breakPairs)
                std::printf("  | %s: d %s tau %s %s", rows()[bp.a].name, f3(br.pl15f[bp.a] - br.pl15f[bp.b]).c_str(),
                            tau(bp.a).c_str(), tau(bp.b).c_str());
            std::printf("\n");
        }
        if (breaks.empty()) std::printf("  (no boundary after the warm-up)\n");
    }

    const Summary& pr = rowF[0];
    std::printf("\nPRIMARY  %s, PL_f: %s\n", pairName(pairs[0]).c_str(), summaryLine(pr).c_str());
    std::printf("         (PL_u beside it: %s)\n", summaryLine(rowU[0]).c_str());
    const bool clears = pr.mean >= BAR_MEAN && pr.lo > 0;
    std::printf("BAR      mean >= +%.2f and the CI's lower end > 0: ", BAR_MEAN);
    if (clears) {
        std::printf("CLEARS (mean %s, lower %s): %s\n", f3(pr.mean).c_str(), f3(pr.lo).c_str(), sc.bar);
    } else {
        std::printf("NOT MET (mean %s, lower %s)", f3(pr.mean).c_str(), f3(pr.lo).c_str());
        if (pr.lo <= 0 && pr.hi >= 0)
            std::printf(": the CI spans 0, inside the noise; not a shelve by itself: judge the mechanism per track "
                        "before any call");
        std::printf("\n");
    }
    std::printf("SECONDARY (Benjamini-Hochberg over the %zu rows; reported, none decides)\n", ps.size());
    for (size_t pi = 1; pi < nP; pi++)
        std::printf("  %-28s %s, BH q %.4f%s\n", pairName(pairs[pi]).c_str(), summaryLine(rowF[pi]).c_str(), rowF[pi].q,
                    rowF[pi].q <= ALPHA ? " (q <= 0.05)" : "");
    for (size_t k = 0; k < t2S.size(); k++)
        std::printf("  %-28s %s, BH q %.4f%s\n", ("T2 " + pairName(sc.t2Pairs[k])).c_str(), summaryLine(t2S[k]).c_str(),
                    t2S[k].q, t2S[k].q <= ALPHA ? " (q <= 0.05)" : "");
    for (size_t k = 0; k < flipS.size(); k++)
        std::printf("  %-28s %s, BH q %.4f%s (below 0: fewer flips; won = more)\n",
                    ("flips/min " + pairName(sc.flipPairs[k])).c_str(), summaryLine(flipS[k]).c_str(), flipS[k].q,
                    flipS[k].q <= ALPHA ? " (q <= 0.05)" : "");
    if (sc.relock) {
        if (relock.n)
            std::printf("  %-28s %s, BH q %.4f%s (unit: the boundary; %d without a scored window left out)\n",
                        ("relock PL15 " + pairName({PRIMARY, GATE})).c_str(), summaryLine(relock).c_str(), relock.q,
                        relock.q <= ALPHA ? " (q <= 0.05)" : "", breaksUnscored);
        else
            std::printf("  %-28s no boundary scored (%d without a scored window)\n",
                        ("relock PL15 " + pairName({PRIMARY, GATE})).c_str(), breaksUnscored);
    }
    // 4b: the break rows and their bar (pre-registered), then the cache's actions and PL after each seed (reported)
    std::vector<Summary> afterAct(nR);
    if (!brs.empty()) {
        std::printf("\n4b BREAK ROWS (plan phase 4, 4b, pre-registered 2026-12-09; the unit the label break, Holm over the "
                    "%zu variants; the whole track BH over them)\n", brs.size());
        for (size_t k = 0; k < brs.size(); k++) {
            const BreakRow& b = brs[k];
            const std::string n = pairName(sc.breakPairs[k]);
            std::printf("  %s\n    PL15_f  %s, Holm p %.4f (%d breaks without a scored window)\n", n.c_str(),
                        summaryLine(b.pl15).c_str(), b.pl15Holm, b.unscored);
            std::printf("    tau     %s, Holm p %.4f\n", summaryLine(b.tau).c_str(), b.tauHolm);
            std::printf("    whole   %s, BH q %.4f\n", summaryLine(b.whole).c_str(), b.wholeQ);
            std::printf("    BAR (a PL15 gain at Holm p <= 0.05, tau not slower, no whole-track loss at BH q <= 0.05): %s\n",
                        b.pass ? "PASSES" : "NOT MET");
        }
    }
    bool anySlot = false;
    for (size_t ri = 0; ri < nR; ri++) anySlot = anySlot || rows()[ri].slot;
    if (anySlot) {
        static const char* const ACT[7] = {"save", "open", "recall", "seed", "release", "clear", "long"};
        std::printf("\n4b ACTIONS per track and row, from the warm-up (cycle calls: save open recall seed release clear "
                    "long)\n");
        for (size_t i = 0; i < tracks.size(); i++) {
            std::printf("  %-30s", tracks[i].stem.c_str());
            for (size_t ri = 0; ri < nR; ri++) {
                if (!rows()[ri].slot) continue;
                const Row& r = res[i][ri];
                std::printf(" | %lld:", r.slotCalls);
                for (int b = 0; b < 7; b++) std::printf(" %lld", r.slotAct[b]);
            }
            std::printf("\n");
        }
        std::printf("  rows:");
        for (size_t ri = 0; ri < nR; ri++)
            if (rows()[ri].slot) std::printf(" | %s", rows()[ri].name);
        std::printf("\n  totals:");
        for (size_t ri = 0; ri < nR; ri++) {
            if (!rows()[ri].slot) continue;
            long long t[7] = {0, 0, 0, 0, 0, 0, 0};
            for (size_t i = 0; i < tracks.size(); i++)
                for (int b = 0; b < 7; b++) t[b] += res[i][ri].slotAct[b];
            std::printf(" |");
            for (int b = 0; b < 7; b++) std::printf(" %s %lld", ACT[b], t[b]);
        }
        std::printf("\n  PL_f in the %.0f s after each seed (mem: each recall), the row - its row without 4b (the unit "
                    "the seed; reported):\n", plc::AFTER_BREAK_S);
        for (size_t ri = 0; ri < nR; ri++) {
            const RowDef& d = rows()[ri];
            if (!d.slot || d.base < 0) continue;
            std::vector<double> xa, xb;
            for (size_t i = 0; i < tracks.size(); i++)
                for (double t : res[i][ri].slotActs) {
                    const auto mask = plc::afterMask(res[i][d.base].starts, t);
                    const auto m = bs::pair_micro(res[i][ri].pl, res[i][d.base].pl, &mask);
                    if (std::isfinite(m.a_f) && std::isfinite(m.b_f)) {
                        xa.push_back(m.a_f);
                        xb.push_back(m.b_f);
                    }
                }
            afterAct[ri] = summarize(xa, xb);
            std::printf("    %-26s %s\n", (std::string(d.name) + " - " + rows()[d.base].name).c_str(),
                        summaryLine(afterAct[ri]).c_str());
        }
    }
    std::vector<std::array<double, 4>> memMean(nR, {NAN, NAN, NAN, NAN});
    if (anyMem) {
        std::printf("  memory shares (mean over tracks of the share of cycles from the warm-up each memory carried more "
                    "than half the weight):\n");
        for (size_t ri = 0; ri < nR; ri++) {
            if (!rows()[ri].mem) continue;
            std::array<double, 4> s{0, 0, 0, 0};
            int n = 0;
            for (size_t i = 0; i < tracks.size(); i++) {
                const auto& r = res[i][ri];
                if (r.memCycles == 0) continue;
                for (int k = 0; k < 3; k++) s[k] += share(r.memCarried[k], r.memCycles);
                s[3] += share(r.memNone, r.memCycles);
                n++;
            }
            for (auto& v : s) v = n ? v / n : NAN;
            memMean[ri] = s;
            std::printf("    %-14s F %s  S3 %s  T %s  none %s\n", rows()[ri].name, u3(s[0]).c_str(), u3(s[1]).c_str(),
                        u3(s[2]).c_str(), u3(s[3]).c_str());
        }
    }
    // the shares of cycles on K_soft: the mean over tracks per row, and the primary's against K_gate's (reported)
    std::vector<double> softMean(nR, NAN);
    Summary softPair;
    size_t softA = PRIMARY, softB = GATE;
    if (!softRows.empty()) {
        std::printf("  shares of cycles on K_soft (mean over tracks, from the warm-up):");
        for (size_t ri : softRows) {
            double s = 0;
            for (size_t i = 0; i < tracks.size(); i++) s += share(res[i][ri].softCycles, res[i][ri].gateCycles);
            softMean[ri] = s / static_cast<double>(tracks.size());
            std::printf(" %s %s", rows()[ri].name, u3(softMean[ri]).c_str());
        }
        // the primary's share against its base's (kq: K_gate's; s1cycle: K_q's without 4c); slot, whose primary reads
        // no Q: K_q +4b add's against K_q's
        softA = PRIMARY;
        softB = rows()[BASE].soft != plc::Soft::NONE ? BASE : GATE;
        if (rows()[softA].soft == plc::Soft::NONE)
            for (size_t ri : softRows)
                if (rows()[ri].base >= 0) {
                    softA = ri;
                    softB = static_cast<size_t>(rows()[ri].base);
                }
        if (rows()[softA].soft != plc::Soft::NONE && rows()[softB].soft != plc::Soft::NONE) {
            std::vector<double> sa, sb;
            for (size_t i = 0; i < tracks.size(); i++) {
                sa.push_back(share(res[i][softA].softCycles, res[i][softA].gateCycles));
                sb.push_back(share(res[i][softB].softCycles, res[i][softB].gateCycles));
            }
            softPair = summarize(sa, sb);
            std::printf("\n  %s's share - %s's (per track): %s\n", rows()[softA].name, rows()[softB].name,
                        summaryLine(softPair).c_str());
        } else {
            std::printf("\n");
        }
    }

    double harnessS = 0, scoreS = 0;
    std::printf("\nTIMING (s): per track, decode + the %zu rows' harness runs + scoring (summed over threads)\n", nR);
    for (size_t i = 0; i < tracks.size(); i++) {
        double h = 0, s = 0;
        for (const auto& r : res[i]) {
            h += r.harnessS;
            s += r.scoreS;
        }
        harnessS += h;
        scoreS += s;
        std::printf("  %-30s %5.1f s audio: decode %.1f, harness %.1f, scoring %.1f\n", tracks[i].stem.c_str(),
                    tracks[i].endA, tracks[i].decodeS, h, s);
    }
    std::printf("  total: harness %.1f, scoring %.1f; wall %.1f with %u jobs\n", harnessS, scoreS, seconds(tStart),
                a.jobs);

    if (!a.json.empty()) {
        Value o = Value::object();
        Value cfg = Value::object();
        cfg.set("screen", Value(sc.key));
        cfg.set("corpus", Value(a.corpus));
        cfg.set("harness", Value(a.harness));
        cfg.set("fps", Value::number(a.fps));
        cfg.set("jitter", Value(JITTER));
        cfg.set("loop_seed", Value(LOOP_SEED));
        cfg.set("level_db", Value::number(a.levelDb));
        cfg.set("lag_s", Value::number(plc::KICK_EVENT_S));
        cfg.set("t_from_s", Value::number(bs::PL_WARMUP_S));
        if (sc.relock) cfg.set("after_break_s", Value::number(plc::AFTER_BREAK_S));
        cfg.set("bootstrap", Value("paired percentile, 10000 resamples, SplitMix64 seed 0"));
        cfg.set("bar", Value("mean >= +0.03 and the CI's lower end > 0"));
        Value rl = Value::array();
        for (const auto& r : rows()) {
            Value d = Value::object();
            d.set("name", Value(r.name));
            Value args = Value::array();
            for (const auto& x : r.args) args.push_back(Value(x));
            d.set("args", args);
            d.set("period", Value(PERIOD_NAMES[r.period]));
            if (r.fold) d.set("scores", Value("the chip's fold"));
            rl.push_back(d);
        }
        cfg.set("rows", rl);
        o.set("config", cfg);
        Value tj = Value::array();
        for (size_t i = 0; i < tracks.size(); i++) {
            Value t = Value::object();
            t.set("track", Value(tracks[i].stem));
            t.set("run_s", Value::number(tracks[i].endA));
            t.set("anchors", Value::integer(static_cast<long long>(tracks[i].truth->anchors.t.size())));
            t.set("dontcare_source", Value(tracks[i].truth->minor_src));
            Value rr = Value::object();
            for (size_t ri = 0; ri < nR; ri++) {
                const auto& r = res[i][ri];
                Value x = r.rs.as_dict(false);
                x.set("records", Value::integer(static_cast<long long>(r.recs.size())));
                if (rows()[ri].mem) {
                    Value m = Value::object();
                    m.set("cycles", Value::integer(r.memCycles));
                    for (int k = 0; k < 3; k++) m.set(MEM_NAMES[k], num(share(r.memCarried[k], r.memCycles)));
                    m.set("none", num(share(r.memNone, r.memCycles)));
                    x.set("carried_over_half", m);
                }
                if (rows()[ri].soft != plc::Soft::NONE) {
                    Value m = Value::object();
                    m.set("cycles", Value::integer(r.gateCycles));
                    m.set("soft", num(share(r.softCycles, r.gateCycles)));
                    m.set("q_soft_gate_snare", num(share(r.qOnlySoft, r.gateCycles)));
                    m.set("gate_soft_q_snare", num(share(r.gateOnlySoft, r.gateCycles)));
                    x.set("k_soft_share", m);
                }
                Value st = Value::object();
                st.set("pairs", Value::integer(r.stab.pairs));
                st.set("family_flips_per_min", num(r.stab.flipsPerMin()));
                st.set("period_jumps_per_min", num(r.stab.jumpsPerMin()));
                x.set("stability", st);
                if (std::isfinite(r.t2)) x.set("T2", num(r.t2));
                if (r.tp[0] >= 0) {
                    static const char* const KEYS[5] = {"decisions", "absent", "abstain", "kept", "moved"};
                    Value tj2 = Value::object();
                    for (int k = 0; k < 5; k++) tj2.set(KEYS[k], Value::integer(r.tp[k]));
                    x.set("tatum_period", tj2);
                }
                if (rows()[ri].slot) {
                    static const char* const ACT[7] = {"save", "open", "recall", "seed", "release", "clear", "long"};
                    Value sj = Value::object();
                    sj.set("calls", Value::integer(r.slotCalls));
                    for (int b = 0; b < 7; b++) sj.set(ACT[b], Value::integer(r.slotAct[b]));
                    x.set("slot_cache", sj);
                }
                x.set("harness_s", num(r.harnessS, 2));
                x.set("score_s", num(r.scoreS, 2));
                rr.set(rows()[ri].name, x);
            }
            t.set("rows", rr);
            Value dj = Value::object();
            for (size_t pi = 0; pi < nP; pi++) {
                Value d = Value::object();
                d.set("f", num(pm[i][pi].a_f - pm[i][pi].b_f));
                d.set("u", num(pm[i][pi].a_u - pm[i][pi].b_u));
                dj.set(pairName(pairs[pi]), d);
            }
            t.set("pairs", dj);
            if (sc.relock) {
                Value bj = Value::array();
                for (const auto& br : breaks) {
                    if (br.track != i) continue;
                    Value b = Value::object();
                    b.set("t", Value::number(br.t));
                    Value s = Value::array();
                    for (const auto& x : br.sources) s.push_back(Value(x));
                    b.set("sources", s);
                    b.set("windows", Value::integer(br.windows));
                    Value per = Value::object();
                    for (size_t ri = 0; ri < nR; ri++) {
                        Value x = Value::object();
                        x.set("PL15_f", num(br.pl15f[ri]));
                        x.set("PL15_u", num(br.pl15u[ri]));
                        if (br.relock[ri]) {
                            x.set("tau", Value::number(br.relock[ri]->tau));
                            x.set("locked", Value(br.relock[ri]->locked));
                        }
                        per.set(rows()[ri].name, x);
                    }
                    b.set("rows", per);
                    bj.push_back(b);
                }
                t.set("boundaries", bj);
            }
            tj.push_back(t);
        }
        o.set("tracks", tj);
        Value v = Value::object();
        Value prim = summaryJson(pr);
        prim.set("pair", Value(pairName(pairs[0])));
        prim.set("clears_bar", Value(clears));
        prim.set("u", summaryJson(rowU[0]));
        v.set("primary", prim);
        Value sec = Value::object();
        for (size_t pi = 1; pi < nP; pi++) {
            Value s = summaryJson(rowF[pi]);
            s.set("u", summaryJson(rowU[pi]));
            sec.set(pairName(pairs[pi]), s);
        }
        for (size_t k = 0; k < t2S.size(); k++) sec.set("T2 " + pairName(sc.t2Pairs[k]), summaryJson(t2S[k]));
        for (size_t k = 0; k < flipS.size(); k++)
            sec.set("family flips per min " + pairName(sc.flipPairs[k]), summaryJson(flipS[k]));
        if (sc.relock) {
            Value rlj = summaryJson(relock);
            rlj.set("boundaries_unscored", Value::integer(breaksUnscored));
            sec.set("relock PL15 K_mem b=7", rlj);
        }
        if (!brs.empty()) {
            Value bj = Value::object();
            for (size_t k = 0; k < brs.size(); k++) {
                Value b = Value::object();
                Value x = summaryJson(brs[k].pl15);
                x.set("holm_p", num(brs[k].pl15Holm));
                x.set("breaks_unscored", Value::integer(brs[k].unscored));
                b.set("PL15_f", x);
                Value tj2 = summaryJson(brs[k].tau);
                tj2.set("holm_p", num(brs[k].tauHolm));
                b.set("tau", tj2);
                Value w = summaryJson(brs[k].whole);
                w.set("bh_q_over_variants", num(brs[k].wholeQ));
                b.set("whole_track_PL_f", w);
                b.set("passes", Value(brs[k].pass));
                bj.set(pairName(sc.breakPairs[k]), b);
            }
            v.set("break_rows_4b", bj);
        }
        if (anySlot) {
            Value aj = Value::object();
            for (size_t ri = 0; ri < nR; ri++) {
                if (!rows()[ri].slot || rows()[ri].base < 0) continue;
                aj.set(rows()[ri].name + std::string(" - ") + rows()[rows()[ri].base].name, summaryJson(afterAct[ri]));
            }
            sec.set("PL15_after_each_seed_4b", aj);
        }
        if (anyMem) {
            Value mj = Value::object();
            for (size_t ri = 0; ri < nR; ri++) {
                if (!rows()[ri].mem) continue;
                Value m = Value::object();
                for (int k = 0; k < 3; k++) m.set(MEM_NAMES[k], num(memMean[ri][k]));
                m.set("none", num(memMean[ri][3]));
                mj.set(rows()[ri].name, m);
            }
            sec.set("memory_shares_mean", mj);
        }
        if (!softRows.empty()) {
            Value sj = Value::object();
            for (size_t ri : softRows) sj.set(rows()[ri].name, num(softMean[ri]));
            sec.set("k_soft_shares_mean", sj);
            if (softPair.n) {
                Value sp = summaryJson(softPair);
                sp.set("pair", Value(std::string(rows()[softA].name) + " - " + rows()[softB].name));
                sec.set(BASE == GATE ? "k_soft_share_primary_minus_K_gate" : "k_soft_share_primary_minus_base", sp);
            }
        }
        if (periodRows.size() > 1) {
            Value sj = Value::object();
            for (size_t k = 0; k < periodRows.size(); k++) {
                Value m = Value::object();
                m.set("family_flips_per_min", num(stabMean[k][0]));
                m.set("period_jumps_per_min", num(stabMean[k][1]));
                sj.set(PERIOD_NAMES[rows()[periodRows[k]].period], m);
            }
            sec.set("stability_mean", sj);
        }
        v.set("secondary", sec);
        o.set("verdict", v);
        std::ofstream f(a.json);
        f << bs::json::dump(o) << "\n";
        if (!f) {
            std::fprintf(stderr, "ERROR: can't write %s\n", a.json.c_str());
            return 1;
        }
        std::printf("\nJSON: %s\n", a.json.c_str());
    }
    return 0;
}
