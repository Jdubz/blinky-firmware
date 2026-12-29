// Part C's Design 1 host screen (docs/COUPLED_RHYTHM_PLAN_2026_12.md 5.3-D1, "The host screen", its rule set before any
// number; run on the owner's word, 2026-12-26, with the synthetic gate's A B A failing). A study, not a CI gate
// (CLAUDE.md, "C++ Only for Audio Logic and Studies").
//
// Rows (per track; the 18 complete reviews, the chips' pace): K_gate (the chips' rule), K_gate +D1
// (--bar-cycle=on), K_soft, K_soft +D1.
// Audio: clean (the mp3 at the device's level, -50 dB: this decides) or, with --pcm-dir, a chip's recording replayed
// (pcm_replay.h's clocks; reported beside, by the same rule).
// Scoring: each record a cycle on the labels' clock (pl_cycles.h), from the warm-up (10 s) to the run's end, at h = 1,
// PL_f against the bar null; each pair on the windows both score (pair_micro).
//   PRIMARY    K_gate +D1 - K_gate. To the chips: mean > 0 with at most MAX_DOWN tracks down by more than DOWN.
//   MECHANISM  (reported) the share of cycles whose cycle is in the true beat's family (the human grid's beat, canonical
//              levels within 4%): the tracker's period, and the chosen hypothesis.
//   SECONDARY  (none decides) K_soft +D1 - K_soft and K_gate +D1 - K_gate in the 15 s after each label break (unit the
//              break), BH over the two; four-on-the-floor non-inferiority: K_gate +D1 - K_gate over the tracks with a
//              labelled kick within 50 ms of at least 80% of the grid's beats from 10 s, CI low > -0.01.
//   BESIDE     family flips a minute, the chosen hypothesis's and the tracker's.
//   IDENTITY   D1 moves no pick and no cycle call: each +D1 row's onset columns and cycle calls are its base row's
//              (exit 1 otherwise).
// --screen system: Part C's full system (plan 5.3j, its rule set before any number). Rows, all K_gate unless named: today;
// full (D1, H2's beat filter, the early vote, today's pattern bias); full less each of D1, H2, the vote, the bias; full with
// K_gate's choice taken out (K_snare alone, K_soft alone). Each row: PL_f as above, and the drum scores at today's row's own
// lag (score_drums, as vote_study.cpp). IDENTITY: the vote and the bias move no record, D1 no pick and no cycle call (exit 1).
//
// --screen fill: the lock's gaps filled from repeated confident hits (plan 5.3m, its rule set before any number). Rows, all
// K_gate on the chips' defaults: today; fill (--pl-fill=on); both with D1. PL_f and the drum scores as above. IDENTITY: the
// fill moves no cycle call (exit 1).
//
// --screen long: each input's own long repeat as a tempo candidate, and K_soft always in K_gate's place (plan 5.3n, its
// rule set before any number). Rows: today; soft; long (--long-cycle=on); long+soft;
// long+soft+share (--pl-share=on). PL_f and the drum scores as above.
//
// --self-check runs the +D1 rows with the switch off: every difference must be exactly 0 (exit 1 otherwise).
//
//   g++ -std=c++17 -O2 -pthread -DARDUINO_ARCH_NRF52 -I<corpus>/cpp -Iblinky-things -Itests/tracker
//     tests/tracker/barcycle_study.cpp -o build/barcycle_study
//   build/barcycle_study --harness build/tracker_harness [--corpus corpus/edm] [--tracks a b ...] [--jobs N]
//     [--ffmpeg PATH] [--pcm-dir DIR --chip PLATFORM] [--self-check | --screen system|fill|long]
//     [--pace loop60 [--seed N]]   (beside the chips' pace)

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "audio/PatternLockSignal.h"
#include "blinky_scoring/drum_scoring.h"
#include "blinky_scoring/labels.h"
#include "blinky_scoring/pattern_lock_score.h"
#include "gate_io.h"
#include "pcm_replay.h"
#include "pl_cycles.h"
#include "study_run.h"
#include "study_stats.h"
#include "tracker_metrics.h"

namespace {

namespace fs = std::filesystem;
namespace bs = blinky_scoring;
using bs::json::Value;

constexpr double DEVICE_LEVEL_DB = -50.0;
// The tracker's loop. The chips' audio task steps once per mic block (AudioListener::run waits on waitForData): 256
// samples, 62.5 a second, no jitter, so the harness's seed changes nothing. loop60 is the pace the first screens ran at
// (2026-12-26: 60 a second with jitter 0.25, the render loop's), kept as a robustness check.
struct Pace {
    const char *name, *fps, *jitter;
};
constexpr Pace PACES[] = {{"chip", "62.5", "0"}, {"loop60", "60", "0.25"}};
constexpr double DOWN = 0.05;      // a track down by more than this counts against the rule
constexpr int MAX_DOWN = 3;
constexpr double NONINF = -0.01;   // four-on-the-floor

struct RowDef {
    const char* name;
    const char* variant;
    int variantId;
    bool d1;
    int base;   // the row its cycle calls must equal (d1 rows): the same tempo switches without D1
    std::vector<std::string> extra = {};
};
const std::vector<RowDef> D1_ROWS = {
    {"K_gate", "K_gate", PatternLockSignal::K_GATE, false, 0},
    {"K_gate +D1", "K_gate", PatternLockSignal::K_GATE, true, 0},
    {"K_soft", "K_soft", PatternLockSignal::K_SOFT, false, 2},
    {"K_soft +D1", "K_soft", PatternLockSignal::K_SOFT, true, 2},
};
const char* const H2_ON = "--tatum-period=beat";
const char* const VOTE_ON = "--verifier-vote=early";
const char* const VOTE_OFF = "--verifier-vote=off";   // stated: the default is early since 2026-12-27
const char* const BIAS_OFF = "--onset-pattern-bias=0";
enum SystemRow { TODAY, FULL, NO_D1, NO_H2, NO_VOTE, NO_BIAS, SNARE_ONLY, SOFT_ONLY };
const std::vector<RowDef> SYSTEM_ROWS = {
    {"today", "K_gate", PatternLockSignal::K_GATE, false, TODAY, {VOTE_OFF}},
    {"full", "K_gate", PatternLockSignal::K_GATE, true, NO_D1, {H2_ON, VOTE_ON}},
    {"full -D1", "K_gate", PatternLockSignal::K_GATE, false, NO_D1, {H2_ON, VOTE_ON}},
    {"full -H2", "K_gate", PatternLockSignal::K_GATE, true, TODAY, {VOTE_ON}},
    {"full -vote", "K_gate", PatternLockSignal::K_GATE, true, NO_D1, {H2_ON, VOTE_OFF}},
    {"full -bias", "K_gate", PatternLockSignal::K_GATE, true, NO_D1, {H2_ON, VOTE_ON, BIAS_OFF}},
    {"full K_snare", "K_snare", PatternLockSignal::K_SNARE, true, NO_D1, {H2_ON, VOTE_ON}},
    {"full K_soft", "K_soft", PatternLockSignal::K_SOFT, true, NO_D1, {H2_ON, VOTE_ON}},
};
const char* const FILL_ON = "--pl-fill=on";
enum FillRow { F_TODAY, F_FILL, F_D1, F_BOTH };
const std::vector<RowDef> FILL_ROWS = {
    {"today", "K_gate", PatternLockSignal::K_GATE, false, F_TODAY},
    {"fill", "K_gate", PatternLockSignal::K_GATE, false, F_TODAY, {FILL_ON}},
    {"today +D1", "K_gate", PatternLockSignal::K_GATE, true, F_TODAY},
    {"fill +D1", "K_gate", PatternLockSignal::K_GATE, true, F_TODAY, {FILL_ON}},
};
const char* const LONG_ON = "--long-cycle=on";
const char* const SHARE_ON = "--pl-share=on";
enum LongRow { L_TODAY, L_SOFT, L_LONG, L_BOTH, L_SHARE };
const std::vector<RowDef> LONG_ROWS = {
    {"today", "K_gate", PatternLockSignal::K_GATE, false, L_TODAY},
    {"soft", "K_soft", PatternLockSignal::K_SOFT, false, L_SOFT},
    {"long", "K_gate", PatternLockSignal::K_GATE, false, L_LONG, {LONG_ON}},
    {"long+soft", "K_soft", PatternLockSignal::K_SOFT, false, L_BOTH, {LONG_ON}},
    {"long+soft+share", "K_soft", PatternLockSignal::K_SOFT, false, L_SHARE, {LONG_ON, SHARE_ON}},
};
const char* const DRUM[] = {"drumF", "onDrum", "kickR50", "snareR50"};
constexpr size_t ND = 4;
const char* const ONSET_LABELS = ".onsets_consensus.json";

struct Args {
    std::string harness, corpus = "corpus/edm", ffmpeg, pcmDir, chip;
    Pace pace = PACES[0];
    std::string seed = "1";   // loop60's jitter
    bool selfCheck = false, system = false, fill = false, longCycle = false;
    bool scoresDrums() const { return system || fill || longCycle; }
    std::vector<std::string> tracks;
    unsigned jobs = std::max(1u, std::thread::hardware_concurrency());
};

struct Track {
    std::string stem, pcm;
    double endA = 0, shift = 0, trackS = 0, seek = 0;
    pcmr::Delay delay;
    long long lost = 0;
    std::optional<bs::Truth> truth;
    bool fourFloor = false;
    double kickBeats = 0;
};

struct Row {
    std::vector<plc::Record> recs;
    std::string onsets;    // the rows' onset columns
    std::string records;   // --pl-record, whole
    bs::PatternLock bar;
    std::vector<double> starts, breaks;
    // from the warm-up (+D1 rows): cycle calls, those in the true family (the tracker's, the chosen's), and flips
    long long calls = 0, trueToday = 0, trueD1 = 0, flipsToday = 0, flipsD1 = 0;
    double minutes = 0;
    std::vector<bs::Detection> hits;   // the system screen: the emitted onsets on the track clock, and their scores
    double hitFrom = 0, hitEnd = 0;
    std::array<double, ND> drum{};
};

// The rows' 4th and 5th columns (c.pulse, c.onset: the emitted onsets), every line.
std::string onsetColumns(const std::string& csv) {
    std::string out;
    int col = 0;
    for (char ch : csv) {
        if (ch == '\n') {
            out.push_back('\n');
            col = 0;
        } else if (ch == ',') {
            if (col == 3) out.push_back(',');
            col++;
        } else if (col == 3 || col == 4) {
            out.push_back(ch);
        }
    }
    return out;
}

// BarCycle's families: canonical levels (20 to 40 frames) within 4%.
double canonical(double b) {
    if (!(b > 0.5)) throw std::runtime_error("a period of " + std::to_string(b) + " frames");
    while (b < 20.0) b *= 2.0;
    while (b >= 40.0) b *= 0.5;
    return b;
}
bool famEq(double a, double b) {
    const double x = canonical(a), y = canonical(b), hi = std::max(x, y), lo = std::min(x, y);
    return hi - lo <= 0.04 * lo || std::fabs(hi - 2.0 * lo) <= 0.04 * 2.0 * lo;
}

// The +D1 row's --bar-dump against its records: one C line a cycle call, "C,frame,n,chosen,tracker,softbar,period|
// beat:beats:off16:w:h2;...".
void readBarDump(const std::string& path, const std::vector<bs::Cycle>& cyc, double from, double end, double beatF, Row& out) {
    size_t k = 0;
    double prevToday = 0, prevD1 = 0;
    for (const auto& line : plc::readLines(path)) {
        if (line.rfind("C,", 0) != 0) continue;
        const size_t bar = line.find('|');
        if (bar == std::string::npos) throw std::runtime_error("a malformed C line: " + line);
        const auto f = gate::splitComma(line.substr(0, bar));
        if (f.size() != 7 || k >= out.recs.size() || std::stoll(f[1]) != out.recs[k].frame)
            throw std::runtime_error("C line " + std::to_string(k + 1) + " isn't record " + std::to_string(k + 1) + "'s: " + line);
        const size_t at = k++;
        const int n = std::stoi(f[2]), chosen = std::stoi(f[3]);
        const double today = std::stod(f[6]);
        bool triple = false;   // a triple bar on the right beat is another fold (the 18 reviews are duple)
        double d1 = today;     // no hypothesis yet: today's cycle is the one folded on
        if (n > 0) {
            if (chosen < 0 || chosen >= n) throw std::runtime_error("no chosen hypothesis: " + line);
            size_t p = bar + 1;
            for (int h = 0; h < chosen; h++) p = line.find(';', p) + 1;
            size_t used = 0;
            const std::string hyp = line.substr(p);
            d1 = std::stod(hyp, &used);
            triple = std::stoi(hyp.substr(used + 1)) % 3 == 0;
        }
        if (cyc[at].start >= from && cyc[at].start < end) {
            out.calls++;
            out.trueToday += famEq(today, beatF) ? 1 : 0;
            out.trueD1 += famEq(d1, beatF) && !triple ? 1 : 0;
            if (prevToday > 0) {
                out.flipsToday += famEq(today, prevToday) ? 0 : 1;
                out.flipsD1 += famEq(d1, prevD1) ? 0 : 1;
            }
        }
        prevToday = today;
        prevD1 = d1;
    }
    if (k != out.recs.size() || out.calls == 0)
        throw std::runtime_error(std::to_string(k) + " C lines against " + std::to_string(out.recs.size()) + " records");
    out.minutes = (end - from) / 60.0;
}

void prepare(Track& t, const Args& a, const std::string& tmp) {
    const std::string dir = tmp + "/" + t.stem;
    fs::create_directories(dir);
    const std::string mp3 = a.corpus + "/" + t.stem + ".mp3";
    if (a.pcmDir.empty()) {
        t.pcm = dir + "/in.pcm";
        gate::decodeTrack(a.ffmpeg, mp3, t.pcm, DEVICE_LEVEL_DB);
        t.endA = plc::runSeconds(static_cast<long long>(fs::file_size(t.pcm)));
        t.trackS = t.endA;
    } else {
        const pcmr::Recording r = pcmr::prepareRecording(a.ffmpeg, mp3, a.pcmDir + "/" + t.stem + "-" + a.chip, dir);
        t.pcm = r.pcm;
        t.endA = plc::runSeconds(static_cast<long long>(fs::file_size(t.pcm)));
        t.trackS = r.trackS;
        t.seek = r.seekS;   // the shift once the chip's delays are resolved (resolveRig)
        t.delay = r.delay;
        t.lost = r.lost;
    }
    t.truth = bs::load_truth(a.corpus, t.stem, t.trackS);
    if (t.truth->anchors.t.empty()) throw std::runtime_error(t.stem + ": no anchors");
    const auto& g = t.truth->grid;
    int beats = 0, on = 0;
    for (double b = g.origin_s + std::ceil((bs::PL_WARMUP_S - g.origin_s) / g.beat_s) * g.beat_s; b < t.trackS; b += g.beat_s) {
        beats++;
        on += std::any_of(t.truth->kicks.begin(), t.truth->kicks.end(), [&](double k) { return std::fabs(k - b) <= 0.05; }) ? 1 : 0;
    }
    t.kickBeats = beats ? static_cast<double>(on) / beats : 0.0;
    t.fourFloor = t.kickBeats >= 0.8;
}

void runRow(const Track& t, const RowDef& d, size_t ri, Row& out, const Args& a, const std::string& tmp) {
    const std::string base = tmp + "/" + t.stem + "/row" + std::to_string(ri);
    std::vector<std::string> argv = {a.harness, t.pcm, base + ".csv", a.pace.fps, a.pace.jitter, a.seed,
                                     std::string("--pl-variant=") + d.variant, "--pl-record=" + base + ".plr"};
    if (d.d1) argv.push_back(a.selfCheck ? "--bar-cycle=off" : "--bar-cycle=on");
    if (d.d1 && !a.selfCheck) argv.push_back("--bar-dump=" + base + ".bar");
    argv.insert(argv.end(), d.extra.begin(), d.extra.end());
    const gate::Run h = gate::run(argv, base + ".harness");
    if (h.exitCode != 0)
        throw std::runtime_error(t.stem + " " + d.name + ": harness exit " + std::to_string(h.exitCode) + ": " +
                                 h.err.substr(0, 2000));
    out.onsets = onsetColumns(gate::slurp(base + ".csv"));
    if (a.scoresDrums()) {
        const tracker_metrics::Run run = tracker_metrics::fromCsv(gate::readCsv(base + ".csv"));
        if (run.t.empty()) throw std::runtime_error(t.stem + " " + d.name + ": no rows");
        out.hits = tracker_metrics::onsetEdges(run);
        for (auto& x : out.hits) x.first += t.shift;
        out.hitFrom = t.shift + tracker_metrics::WARMUP_S;
        out.hitEnd = std::min(t.shift + run.t.back(), t.trackS);
    }
    fs::remove(base + ".csv");
    out.records = gate::slurp(base + ".plr");
    out.recs = plc::readRecords(base + ".plr", d.variantId);
    if (out.recs.empty()) throw std::runtime_error(t.stem + " " + d.name + ": no records");
    // the cycles on the track clock (a recording's moved by its shift), scored from the warm-up to the run's end
    std::vector<bs::Cycle> cyc = plc::placeCycles(out.recs, plc::KICK_EVENT_S);
    for (auto& c : cyc) {
        c.start += t.shift;
        for (double& x : c.times) x += t.shift;
    }
    const bs::Truth& tr = *t.truth;
    const double from = t.shift + bs::PL_WARMUP_S, end = std::min(t.shift + t.endA - plc::KICK_EVENT_S, t.trackS);
    std::vector<double> starts, bt;
    for (double w : bs::span_window_starts(end))
        if (w >= from) starts.push_back(w);
    for (const auto& b : tr.bnd)
        if (b.t >= from && b.t < end) bt.push_back(b.t);
    std::sort(bt.begin(), bt.end());
    out.starts = starts;
    out.breaks = bt;
    const std::vector<double>* dc = tr.minor.empty() ? nullptr : &tr.minor;
    const std::vector<bs::Cycle> barNull = bs::bar_cycles(cyc, 1, tr.grid.origin_s, tr.grid.beat_s);
    out.bar = bs::pattern_lock(cyc, tr.anchors.t, bt, starts, end, 1, {}, nullptr, std::nullopt, bs::TAU_CAP_S, dc,
                               &barNull, tr.q);
    if (d.d1 && !a.selfCheck) readBarDump(base + ".bar", cyc, from, end, tr.grid.beat_s * plc::FRAMES_PER_S, out);
}

// Every row's drum scores at today's row's own lag, so a row that emits later pays for it.
void scoreDrums(const Track& t, std::vector<Row>& rows, const Args& a) {
    const fs::path corpus = a.corpus;
    const bs::DrumLabels labels = bs::load_drum_labels(bs::drum_label_path(corpus, t.stem), corpus / (t.stem + ONSET_LABELS));
    std::optional<double> lag;
    for (Row& r : rows) {
        std::vector<bs::Detection> in;
        for (const auto& x : r.hits)
            if (x.first <= r.hitEnd) in.push_back(x);
        const bs::DrumLabels w = labels.window(r.hitFrom, r.hitEnd);
        if (!lag) {
            lag = bs::score_drums(in, w, r.hitEnd - r.hitFrom).lag_ms;
            if (!lag || !std::isfinite(*lag)) throw std::runtime_error(t.stem + ": today's lag isn't measured");
        }
        const bs::DrumScore s = bs::score_drums(in, w, r.hitEnd - r.hitFrom, lag);
        r.drum = {s.drum_f, s.on_drum, s.kick_r50, s.snare_r50};
    }
}

// The system screen's report (plan 5.3j). x - y over the tracks: PL_f on the windows both score, a drum score where both are finite.
pls::Summary lockPair(const std::vector<std::vector<Row>>& res, size_t x, size_t y, std::vector<double>* diff = nullptr) {
    std::vector<double> A, B;
    for (const auto& r : res) {
        const bs::PairMicro m = bs::pair_micro(r[x].bar, r[y].bar);
        if (!std::isfinite(m.a_f) || !std::isfinite(m.b_f)) throw std::runtime_error("a PL_f that isn't finite");
        A.push_back(m.a_f);
        B.push_back(m.b_f);
        if (diff) diff->push_back(m.a_f - m.b_f);
    }
    return pls::summarize(A, B);
}
pls::Summary drumPair(const std::vector<std::vector<Row>>& res, size_t x, size_t y, size_t metric) {
    std::vector<double> A, B;   // a track without snares has no snare recall: n shows it. Its drum F must be there
    for (const auto& r : res)
        if (metric == 0 && !(std::isfinite(r[x].drum[0]) && std::isfinite(r[y].drum[0])))
            throw std::runtime_error("a drum F that isn't finite");
        else if (std::isfinite(r[x].drum[metric]) && std::isfinite(r[y].drum[metric]))
            A.push_back(r[x].drum[metric]), B.push_back(r[y].drum[metric]);
    return pls::summarize(A, B);
}

int systemReport(const std::vector<Track>& tracks, const std::vector<std::vector<Row>>& res, const std::string& src,
                 const char* fps, double runS) {
    int bad = 0;
    for (size_t t = 0; t < tracks.size(); t++)   // the vote and the bias move no record: only picks (whole lines compared)
        for (size_t k : {static_cast<size_t>(NO_VOTE), static_cast<size_t>(NO_BIAS)})
            if (res[t][FULL].records != res[t][k].records) {
                std::fprintf(stderr, "IDENTITY %s: %s's pattern lock record isn't the full system's\n", tracks[t].stem.c_str(),
                             SYSTEM_ROWS[k].name);
                bad++;
            }
    if (bad) return 1;
    std::printf("barcycle_study --screen system (plan 5.3j): %zu complete reviews, %s, %s steps a second; %.0f s\n\n", tracks.size(), src.c_str(), fps, runS);
    for (const char* what : {"PL_f (bar null)", "drumF at today's lag"}) {
        const bool lock = what[0] == 'P';
        std::printf("%s per track:", what);
        for (const auto& r : SYSTEM_ROWS) std::printf(" | %s", r.name);
        std::printf("\n");
        std::vector<double> sum(SYSTEM_ROWS.size(), 0.0);
        for (size_t t = 0; t < tracks.size(); t++) {
            std::printf("  %-28s", tracks[t].stem.c_str());
            for (size_t k = 0; k < SYSTEM_ROWS.size(); k++) {
                const double v = lock ? res[t][k].bar.micro[0].PL : res[t][k].drum[0];
                sum[k] += v;
                std::printf(" %s", pls::f3(v).c_str());
            }
            std::printf("\n");
        }
        std::printf("  %-28s", "mean");
        for (double v : sum) std::printf(" %s", pls::f3(v / static_cast<double>(tracks.size())).c_str());
        std::printf("\n\n");
    }
    std::vector<double> diff;
    const pls::Summary pl = lockPair(res, FULL, TODAY, &diff), df = drumPair(res, FULL, TODAY, 0);
    int down = 0;
    for (double d : diff) down += d < -DOWN ? 1 : 0;
    std::printf("PRIMARY full - today, PL_f:  %s; %d tracks down by more than %.2f\n", pls::summaryLine(pl).c_str(), down, DOWN);
    std::printf("PRIMARY full - today, drumF: %s\n", pls::summaryLine(df).c_str());
    std::printf("RULE    PL_f mean > 0, at most %d tracks down by more than %.2f; drumF's CI above 0: %s\n", MAX_DOWN, DOWN,
                pl.mean > 0 && down <= MAX_DOWN && df.lo > 0 ? "PASSES" : "NOT MET");
    std::printf("        the chips' bar read here: PL_f's CI low %.3f against %.2f\n\n", pl.lo, NONINF);
    struct Item {
        std::string name;
        pls::Summary s;
    };
    std::vector<Item> fam;
    const std::pair<const char*, size_t> ITEMS[] = {{"D1", NO_D1}, {"H2", NO_H2}, {"the vote", NO_VOTE}, {"the bias", NO_BIAS},
                                                     {"K_gate's choice, against K_snare", SNARE_ONLY},
                                                     {"K_gate's choice, against K_soft", SOFT_ONLY}};
    for (const auto& [n, k] : ITEMS)
        if (k != NO_VOTE && k != NO_BIAS) fam.push_back({std::string(n) + ", PL_f", lockPair(res, FULL, k)});
    for (const auto& [n, k] : ITEMS)
        if (k == NO_H2 || k == NO_VOTE || k == NO_BIAS) fam.push_back({std::string(n) + ", drumF", drumPair(res, FULL, k, 0)});
    std::vector<double> p;
    for (const auto& f : fam) p.push_back(f.s.p);
    const std::vector<double> q = pls::bh(p);
    std::printf("LEAVE-ONE-OUT, what the full system loses without the item (full - full without it; none decides):\n");
    for (size_t i = 0; i < fam.size(); i++)
        std::printf("  %-40s %s, BH q %.4f\n", fam[i].name.c_str(), pls::summaryLine(fam[i].s).c_str(), q[i]);
    std::printf("BESIDE  the 2x2 on PL_f: D1 alone (full -H2 - today) %s\n", pls::summaryLine(lockPair(res, NO_H2, TODAY)).c_str());
    std::printf("                         H2 alone (full -D1 - today) %s\n", pls::summaryLine(lockPair(res, NO_D1, TODAY)).c_str());
    for (size_t m = 1; m < ND; m++)
        std::printf("        full - today, %-8s %s\n", DRUM[m], pls::summaryLine(drumPair(res, FULL, TODAY, m)).c_str());
    std::printf("IDENTITY  the vote and the bias moved no record; D1 no pick and no cycle call (%zu tracks)\n", tracks.size());
    return 0;
}

using Pairs = std::vector<std::pair<size_t, size_t>>;
const Pairs FILL_PAIRS = {{F_FILL, F_TODAY}, {F_BOTH, F_D1}, {F_D1, F_TODAY}, {F_BOTH, F_TODAY}};
const Pairs LONG_PAIRS = {{L_SHARE, L_TODAY}, {L_SHARE, L_BOTH}, {L_BOTH, L_TODAY}, {L_SOFT, L_TODAY}, {L_LONG, L_TODAY}, {L_BOTH, L_SOFT}, {L_BOTH, L_LONG}};

// The fill and long screens' report (plan 5.3m, 5.3n): PL_f per track and row, then each pair's PL_f and drum scores.
int rowsReport(const char* title, const std::vector<RowDef>& rows, const Pairs& pairs, const std::vector<Track>& tracks, const std::vector<std::vector<Row>>& res, const std::string& src,
               const char* fps, double runS) {
    std::printf("barcycle_study --screen %s: %zu complete reviews, %s, %s steps a second; %.0f s\n\n", title, tracks.size(), src.c_str(), fps, runS);
    std::printf("PL_f (bar null) per track:");
    for (size_t k = 0; k < rows.size(); k++) std::printf("%s%s", k ? " | " : " ", rows[k].name);
    std::printf("\n");
    std::vector<double> sum(rows.size(), 0.0);
    for (size_t t = 0; t < tracks.size(); t++) {
        std::printf("  %-28s", tracks[t].stem.c_str());
        for (size_t k = 0; k < rows.size(); k++) {
            sum[k] += res[t][k].bar.micro[0].PL;
            std::printf(" %s", pls::f3(res[t][k].bar.micro[0].PL).c_str());
        }
        std::printf("\n");
    }
    std::printf("  %-28s", "mean");
    for (double v : sum) std::printf(" %s", pls::f3(v / static_cast<double>(tracks.size())).c_str());
    std::printf("\n\n");
    for (const auto& [x, y] : pairs) {
        std::vector<double> d;
        std::printf("%s - %s, PL_f:  %s\n", rows[x].name, rows[y].name, pls::summaryLine(lockPair(res, x, y, &d)).c_str());
        const size_t top = static_cast<size_t>(std::max_element(d.begin(), d.end()) - d.begin());
        std::vector<std::vector<Row>> rest(res);
        rest.erase(rest.begin() + static_cast<std::ptrdiff_t>(top));
        std::printf("    without its best (%s): %s\n", tracks[top].stem.c_str(), pls::summaryLine(lockPair(rest, x, y)).c_str());
        for (size_t m = 0; m < ND; m++)
            std::printf("    %-8s %s\n", DRUM[m], pls::summaryLine(drumPair(res, x, y, m)).c_str());
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Args a;
        for (int i = 1; i < argc; i++) {
            const std::string k = argv[i];
            auto val = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error(k + " needs a value");
                return argv[++i];
            };
            if (k == "--harness") a.harness = val();
            else if (k == "--corpus") a.corpus = val();
            else if (k == "--ffmpeg") a.ffmpeg = val();
            else if (k == "--pcm-dir") a.pcmDir = val();
            else if (k == "--chip") a.chip = val();
            else if (k == "--self-check") a.selfCheck = true;
            else if (k == "--pace") {
                const std::string v = val();
                const auto p = std::find_if(std::begin(PACES), std::end(PACES), [&](const Pace& x) { return v == x.name; });
                if (p == std::end(PACES)) throw std::runtime_error("--pace chip|loop60, not " + v);
                a.pace = *p;
            } else if (k == "--seed") a.seed = std::to_string(std::stoul(val()));
            else if (k == "--screen") {
                const std::string v = val();
                if (v != "d1" && v != "system" && v != "fill" && v != "long") throw std::runtime_error("--screen d1|system|fill|long, not " + v);
                a.system = v == "system";
                a.fill = v == "fill";
                a.longCycle = v == "long";
            } else if (k == "--jobs") a.jobs = static_cast<unsigned>(std::stoul(val()));
            else if (k == "--tracks") {
                while (i + 1 < argc && argv[i + 1][0] != '-') a.tracks.push_back(argv[++i]);
            } else {
                std::fprintf(stderr, "unknown option %s\n", k.c_str());
                return 2;
            }
        }
        if (a.harness.empty()) throw std::runtime_error("--harness is required");
        if (!a.pcmDir.empty() && a.chip.empty()) throw std::runtime_error("--pcm-dir needs --chip");
        if (a.scoresDrums() && a.selfCheck) throw std::runtime_error("--self-check is the d1 screen's");
        const std::vector<RowDef>& ROWS = a.system ? SYSTEM_ROWS : (a.fill ? FILL_ROWS : (a.longCycle ? LONG_ROWS : D1_ROWS));
        const size_t NR = ROWS.size();
        a.ffmpeg = gate::findFfmpeg(a.ffmpeg);
        const std::vector<std::string> stems = a.tracks.empty() ? study::completeReviews(a.corpus) : a.tracks;
        char tmpl[] = "/tmp/barcycle_study_XXXXXX";
        if (!mkdtemp(tmpl)) throw std::runtime_error("mkdtemp failed");
        const std::string tmp = tmpl;
        std::vector<Track> tracks(stems.size());
        for (size_t i = 0; i < stems.size(); i++) tracks[i].stem = stems[i];
        auto t0 = std::chrono::steady_clock::now();
        auto err = study::parallelFor(tracks.size(), a.jobs, [&](size_t i) { prepare(tracks[i], a, tmp); });
        if (err.empty() && !a.pcmDir.empty()) {   // one chip's delays resolved together (pcm_replay.h's resolveRig)
            std::vector<std::string> n;
            std::vector<pcmr::Delay> d;
            for (const auto& t : tracks) n.push_back(t.stem), d.push_back(t.delay);
            try {
                std::fprintf(stderr, "[barcycle_study] the rig's delay: %.2f s (median of the clear ones)\n",
                             pcmr::resolveRig(n, d));
            } catch (const std::exception& e) {
                err.push_back(e.what());
            }
            for (size_t i = 0; err.empty() && i < tracks.size(); i++) {
                tracks[i].delay = d[i];
                tracks[i].shift = pcmr::shiftOf(tracks[i].seek, d[i]);
            }
        }
        std::vector<std::vector<Row>> res(tracks.size(), std::vector<Row>(NR));
        if (err.empty())
            err = study::parallelFor(tracks.size() * NR, a.jobs,
                              [&](size_t k) { runRow(tracks[k / NR], ROWS[k % NR], k % NR, res[k / NR][k % NR], a, tmp); });
        if (err.empty() && a.scoresDrums())
            err = study::parallelFor(tracks.size(), a.jobs, [&](size_t t) { scoreDrums(tracks[t], res[t], a); });
        fs::remove_all(tmp);
        if (!err.empty()) {
            for (const auto& e : err) std::fprintf(stderr, "ERROR %s\n", e.c_str());
            return 1;
        }
        // identity: the picks and the cycle calls
        int bad = 0;
        for (size_t t = 0; t < tracks.size(); t++)
            for (size_t r = 0; r < NR; r++) {
                if (!ROWS[r].d1) continue;
                const Row& x = res[t][r];
                const Row& b = res[t][static_cast<size_t>(ROWS[r].base)];
                // the system screen's rows differ from their base in the vote or the bias too: picks compared on full only
                // (and with the vote's memory on, the lock and its bar reach the picks)
                const bool picks = a.fill ? false : !a.system || ROWS[r].extra == ROWS[static_cast<size_t>(ROWS[r].base)].extra;
                if (picks && x.onsets != b.onsets) {
                    std::fprintf(stderr, "IDENTITY %s %s: the onset columns differ from %s's\n", tracks[t].stem.c_str(),
                                 ROWS[r].name, ROWS[ROWS[r].base].name);
                    bad++;
                }
                bool same = x.recs.size() == b.recs.size();
                for (size_t i = 0; same && i < x.recs.size(); i++)
                    same = x.recs[i].frame == b.recs[i].frame && x.recs[i].backQ == b.recs[i].backQ &&
                           x.recs[i].pQ == b.recs[i].pQ;
                if (!same) {
                    std::fprintf(stderr, "IDENTITY %s %s: the cycle calls differ from %s's\n", tracks[t].stem.c_str(),
                                 ROWS[r].name, ROWS[ROWS[r].base].name);
                    bad++;
                }
            }
        if (bad) return 1;
        const double runS = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        if (a.selfCheck) {
            for (size_t t = 0; t < tracks.size(); t++)
                for (size_t r = 1; r < NR; r += 2) {
                    const bs::PairMicro m = bs::pair_micro(res[t][r].bar, res[t][r - 1].bar);
                    if (!(m.a_f == m.b_f)) throw std::runtime_error(tracks[t].stem + ": off isn't its base row");
                }
            std::printf("self-check: with the switch off every +D1 row scores exactly its base row (%zu tracks x 2)\n", tracks.size());
            return 0;
        }
        auto arms = [&](size_t x, size_t y, const std::function<bool(size_t)>& keep, std::vector<double>& A, std::vector<double>& B) {
            for (size_t t = 0; t < tracks.size(); t++) {
                if (!keep(t)) continue;
                const bs::PairMicro m = bs::pair_micro(res[t][x].bar, res[t][y].bar);
                if (!std::isfinite(m.a_f) || !std::isfinite(m.b_f)) throw std::runtime_error(tracks[t].stem + ": a PL_f that isn't finite");
                A.push_back(m.a_f);
                B.push_back(m.b_f);
            }
        };
        const std::string src = a.pcmDir.empty() ? "clean audio at -50 dB (decides)" : "the " + a.chip + " recordings (reported beside)";
        if (a.seed != "1" && a.pace.name == std::string("chip")) throw std::runtime_error("--seed is --pace loop60's");
        if (a.pace.name != std::string("chip")) std::printf("pace %s, seed %s: beside the chips' pace, decides nothing\n", a.pace.name, a.seed.c_str());
        const char* const fps = a.pace.fps;
        if (a.system) return systemReport(tracks, res, src, fps, runS);
        if (a.fill) return rowsReport("fill (plan 5.3m)", FILL_ROWS, FILL_PAIRS, tracks, res, src, fps, runS);
        if (a.longCycle) return rowsReport("long (plan 5.3n)", LONG_ROWS, LONG_PAIRS, tracks, res, src, fps, runS);
        const auto all = [](size_t) { return true; };
        std::vector<double> ga, gb, sa, sb, fa, fb, ba, bb, ma, mb, xa, xb;
        arms(1, 0, all, ga, gb);
        arms(3, 2, all, sa, sb);
        arms(1, 0, [&](size_t t) { return tracks[t].fourFloor; }, fa, fb);
        int unscored = 0;
        for (size_t t = 0; t < tracks.size(); t++)
            for (double b : res[t][0].breaks) {
                const auto mask = plc::afterMask(res[t][0].starts, b);
                const bs::PairMicro m = bs::pair_micro(res[t][1].bar, res[t][0].bar, &mask);
                if (std::isfinite(m.a_f) && std::isfinite(m.b_f)) ba.push_back(m.a_f), bb.push_back(m.b_f);
                else unscored++;
            }
        std::printf("barcycle_study (plan 5.3-D1): %zu complete reviews, %s, %s steps a second; %.0f s\n\n", tracks.size(), src.c_str(), fps, runS);
        std::printf("per track: PL_f (bar null) K_gate, +D1, K_soft, +D1 | +D1 - base on shared windows, K_gate, K_soft | true-family "
                    "share today, D1 | flips/min today, D1 | beats with a kick\n");
        int down = 0;
        for (size_t t = 0; t < tracks.size(); t++) {
            const Row& r = res[t][1];
            std::printf("  %-28s", tracks[t].stem.c_str());
            for (size_t k = 0; k < NR; k++) std::printf(" %s", pls::f3(res[t][k].bar.micro[0].PL).c_str());
            const double dg = ga[t] - gb[t], y = double(r.trueToday) / r.calls, x = double(r.trueD1) / r.calls;
            if (dg < -DOWN) down++;
            ma.push_back(x), mb.push_back(y);
            xa.push_back(r.flipsD1 / r.minutes), xb.push_back(r.flipsToday / r.minutes);
            std::printf(" | %s %s | %.3f %.3f | %4.1f %4.1f | %.2f%s", pls::f3(dg).c_str(), pls::f3(sa[t] - sb[t]).c_str(), y, x,
                        xb.back(), xa.back(), tracks[t].kickBeats, tracks[t].fourFloor ? " 4otf" : "");
            if (!a.pcmDir.empty())
                std::printf(" | shift %.2f (delay %.2f%s) lost %lld", tracks[t].shift, tracks[t].delay.d,
                            tracks[t].delay.byRig ? ", by the rig" : "", tracks[t].lost);
            std::printf("\n");
        }
        const pls::Summary g = pls::summarize(ga, gb), so = pls::summarize(sa, sb), br = pls::summarize(ba, bb),
                           ff = pls::summarize(fa, fb), mech = pls::summarize(ma, mb), fl = pls::summarize(xa, xb);
        const std::vector<double> q = pls::bh({so.p, br.p});
        std::printf("\nmeans: K_gate %.3f, +D1 %.3f; K_soft %.3f, +D1 %.3f\n", pls::mean(gb), pls::mean(ga), pls::mean(sb), pls::mean(sa));
        std::printf("PRIMARY   K_gate +D1 - K_gate: %s\n", pls::summaryLine(g).c_str());
        std::printf("RULE      mean > 0 and at most %d tracks down by more than %.2f (%d are): %s\n", MAX_DOWN, DOWN, down,
                    g.mean > 0 && down <= MAX_DOWN ? "PASSES" : "NOT MET");
        std::printf("MECHANISM true-family share, D1 %.3f - today %.3f: %s\n", pls::mean(ma), pls::mean(mb), pls::summaryLine(mech).c_str());
        std::printf("SECONDARY K_soft +D1 - K_soft: %s, BH q %.4f\n", pls::summaryLine(so).c_str(), q[0]);
        std::printf("          15 s after a break, K_gate +D1 - K_gate: %s, BH q %.4f (%d unscored)\n", pls::summaryLine(br).c_str(), q[1], unscored);
        std::printf("          four-on-the-floor, K_gate +D1 - K_gate: %s: %s\n", pls::summaryLine(ff).c_str(),
                    ff.n && ff.lo > NONINF ? "non-inferior" : "non-inferiority not shown");
        std::printf("BESIDE    flips a minute, D1 %.2f - today %.2f: %s\n", pls::mean(xa), pls::mean(xb), pls::summaryLine(fl).c_str());
        std::printf("IDENTITY  every +D1 row's onset columns and cycle calls are its base row's (%zu tracks x 2)\n", tracks.size());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR %s\n", e.what());
        return 1;
    }
}
