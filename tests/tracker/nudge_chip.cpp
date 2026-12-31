// The hit nudge correcting the pattern lock's announced hits on the ESP32-S3, live sound (docs/HIT_NUDGE_DESIGN_2026_12.md
// section 6): the hits the device announced in time, against those it would have without the nudge, in the same runs.
//
//   nudge_chip CORPUS/edm CAPTURES [rehearse]
//
// CAPTURES: a chip-pattern-lock job's bundles (*.gz) of one config, the firmware's defaults, on a build whose "pln" (the next
// hit) is corrected. The nudge changes nothing the lock, the vote or the hits read (the host harness's output is the same but
// for that field), so a run holds both sides: the lock's own hits are what its record announces at the same stream lines.
// A hit counts as announced when its time came with no line withdrawing it (nchip::came): a correction too late for its
// place changes nothing here. `rehearse`: bundles of a build before that, the corrected hits worked out from its reports.
//
// The rule, written before any chip ran the build (2026-12-31). All of:
//   1. It works: at most 1 cycle in 100 lacks its report, at least 99% of the others' places are answered, every report agrees with its cycle
//      (the lock's own answers) and with the rule (HitNudgeRule.h) on its own numbers, and of the hits announced at least 99%
//      are those the rule gives (nchip::announced, within 0.2 frame).
//   2. It fits: no place took longer than 7 ms (the frame is 16 ms; the budget is the S3's measured spare time), and the
//      pull request's hardware test passes: no audio lost, no LED frame late.
//   3. It helps: the pattern lock (PL_f, bar null) of the announced hits less that of the lock's own, paired over the 18
//      tracks, each the mean of its runs: at least +0.03, its 95% interval above 0.
//   4. Tracks that lock well aren't hurt: over the 9 with the best lock, the mean change is above -0.01.
//   5. It isn't just more predictions: the announced hits less the same with the additions moved to random places the lock
//      leaves empty (nchip::moved, the mean of 20 draws), its interval above 0.
// Repeating hi-hats count neither right nor wrong, for every side and the chance level (nudge_hats.h; the owner, 2026-12-31).
// All pass: the correcting build is kept. 1 or 2 fails: a fault to fix, then run again. 3, 4 or 5 fails: today's build is kept
// and the correction deleted. 3 to 5 are the reporting build's rule (its verdicts: the design, and this file's history),
// which scored each cycle as if all its answers had been there from its start. That score is printed beside, as is the one
// on kicks and snares alone; neither decides. The tracks and the model are those runs' too, so a pass is no fresh proof of the model,
// only that it holds live and in time.
//
// Build: g++ -std=c++17 -O2 -pthread -DBLINKY_HOST_HARNESS -DESP32 -DARDUINO_ARCH_ESP32 -DCONFIG_IDF_TARGET_ESP32S3=1 -Iblinky-simulator/include -Iblinky-things -Icorpus/cpp -Itests/tracker tests/tracker/nudge_chip.cpp -o build/nudge_chip
#include <cstdio>
#include <filesystem>
#include <map>

#include "../../blinky-things/audio/hit_nudge_model_data.h"
#include "blinky_scoring/labels.h"
#include "chip_pl.h"
#include "nudge_chip.h"
#include "nudge_hats.h"
#include "study_stats.h"

namespace {
namespace fs = std::filesystem;
namespace bs = blinky_scoring;
constexpr double DONE_MIN = 0.99, ALIKE_MIN = 0.99, PLACE_US_MAX = 7000, GAIN_MIN = 0.03, HARM_MAX = 0.01;
constexpr size_t TRACKS = 18, WELL_LOCKED = 9;

constexpr int DRAWS = 20;

// drum: kicks and snares alone; whole: each cycle as if all its answers were there from its start
struct Run { double lock = 0, nudged = 0, moved = 0, drumLock = 0, drumNudged = 0, wholeLock = 0, wholeNudged = 0; };
struct Total { size_t runs = 0, cycles = 0, without = 0, places = 0, done = 0, unlike = 0, wrong = 0, changed = 0; double us = 0, usSum = 0, alike = 0, least = 1; };

Run one(const std::string& path, const std::string& corpus, bool rehearse, Total& sum, std::string& track, std::string& build) {
    const auto b = bs::json::parse(cpl::gunzip(path));
    const auto u = cpl::parseUnit(b, fs::path(path).filename().string());
    if (u.failed) throw std::runtime_error(path + ": failed: " + u.failedWhy);
    if (build.empty()) build = u.sha + " " + u.settings;
    if (build != u.sha + " " + u.settings) throw std::runtime_error(path + ": another build or config");
    track = u.track;
    const std::string where = u.file + " esp32s3";
    const auto& entry = b.at("chips").at("esp32s3");
    const auto& cap = entry.at("capture");
    const bs::Truth drums = bs::load_truth(corpus, u.track, u.trackS), truth = hats::excused(drums, corpus, u.track);
    const auto checked = cpl::scoreChip(u, "esp32s3", entry, truth);
    if (checked.error) throw std::runtime_error(where + ": " + *checked.error);
    const auto* column = cpl::column(cap, "nud", where);
    if (!column) throw std::runtime_error(where + ": no nudge reports: a build without it?");
    const auto recs = cpl::records(cpl::column(cap, "plr", where), where);
    const auto reports = nchip::reports(*column, where);
    auto cyc = cpl::recordCycles(recs, checked.clock).sig;
    const auto own = cyc;
    const double scale = checked.clock.scale();
    sum.runs++;
    for (size_t c = 0; c < recs.size(); c++) {
        const auto it = reports.find(recs[c].r.cycle);
        // the run's first cycle was reported before the capture, its last isn't finished
        if (it == reports.end() || it->second.frame != recs[c].r.frame) { sum.without += c > 0 && c + 1 < recs.size(); continue; }
        const auto& n = it->second;
        sum.cycles++, sum.places += static_cast<size_t>(n.places), sum.done += static_cast<size_t>(n.done);
        sum.unlike += nchip::ownOf(recs[c].r, n.places) != n.own;
        sum.wrong += !nchip::sayHolds(n, HitNudgeModel::say());
        for (int j = 0; j < n.done; j++) sum.changed += ((n.own ^ n.say) >> j) & 1u;
        sum.us = std::max(sum.us, n.stepUs), sum.usSum += n.stepUs;
        cyc[c].times.clear();
        for (double x : nchip::predictions(recs[c].r, n)) cyc[c].times.push_back(cyc[c].start + x * scale);
    }
    // the hits announced: by the chip, by its rule on the reports, and by the lock alone
    const auto *sf = cpl::column(cap, "sf", where), *pln = cpl::column(cap, "pln", where);
    if (!sf || !pln) throw std::runtime_error(where + ": no announced hits");
    std::vector<nchip::Line> lines;
    for (size_t i = 0; i < sf->size(); i++) {
        if ((*sf)[i].is_null()) continue;
        nchip::Line l;
        l.frame = static_cast<long long>((*sf)[i].as_number()), l.has = !(*pln)[i].is_null();
        if (l.has) l.at = static_cast<double>(l.frame) + (*pln)[i].as_number();
        if (l.frame >= recs.front().r.frame) lines.push_back(l);
    }
    std::vector<plc::Record> cycles;
    for (const auto& r : recs) cycles.push_back(r.r);
    const auto rule = nchip::came(nchip::announced(cycles, reports, lines)), chip = rehearse ? rule : nchip::came(lines);
    const double same = nchip::alike(chip, rule);
    sum.alike += same, sum.least = std::min(sum.least, same);
    // each on the cycle it came in
    auto placed = [&](const std::vector<double>& hits) {
        auto to = own;
        for (auto& c : to) c.times.clear();
        size_t c = 0;
        for (double h : hits) {
            while (c + 1 < recs.size() && h >= recs[c + 1].start()) c++;
            if (h >= recs[c].start()) to[c].times.push_back(to[c].start + (h - recs[c].start()) * scale);
        }
        return to;
    };
    // scoreChip's bar null, on these cycles
    auto score = [&](const std::vector<bs::Cycle>& cycles, const bs::Truth& by) {
        long long skipped = 0;
        const bs::Truth t = cpl::withoutSpans(by, cpl::lostSpans(recs, checked.clock), skipped);
        std::vector<double> starts, bounds;
        for (double w : bs::span_window_starts(checked.end)) if (w >= checked.tFrom) starts.push_back(w);
        for (const auto& x : t.bnd) if (x.t >= checked.tFrom) bounds.push_back(x.t);
        const auto null = bs::bar_cycles(cycles, 1, t.grid.origin_s, t.grid.beat_s);
        return bs::pattern_lock(cycles, t.anchors.t, bounds, starts, checked.end, 1, {}, nullptr, std::nullopt, bs::TAU_CAP_S,
                                t.minor.empty() ? nullptr : &t.minor, &null, t.q).micro[0].PL;
    };
    const auto L = placed(nchip::came(nchip::announced(cycles, {}, lines))), N = placed(chip);
    Run r{score(L, truth), score(N, truth), 0, score(L, drums), score(N, drums), checked.bar, score(cyc, truth)};
    bs::SplitMix64 rng(pls::SEED);
    for (int d = 0; d < DRAWS; d++) {
        auto m = reports;
        for (auto& [cycle, n] : m) n = nchip::moved(n, rng);
        r.moved += score(placed(nchip::came(nchip::announced(cycles, m, lines))), truth) / DRAWS;
    }
    return r;
}

int run(char** a, bool rehearse) {
    std::map<std::string, std::vector<Run>> by;
    Total sum;
    std::string build;
    std::vector<std::string> files;
    for (const auto& e : fs::directory_iterator(a[2])) if (e.path().extension() == ".gz") files.push_back(e.path().string());
    std::sort(files.begin(), files.end());
    for (const auto& f : files) {
        std::string track;
        const Run r = one(f, a[1], rehearse, sum, track, build);
        by[track].push_back(r);
    }
    if (by.size() != TRACKS) throw std::runtime_error(std::to_string(by.size()) + " tracks, not 18");
    std::vector<std::pair<std::string, Run>> m;
    for (const auto& [t, runs] : by) {
        Run x;
        for (const Run& r : runs)
            for (double Run::*v : {&Run::lock, &Run::nudged, &Run::moved, &Run::drumLock, &Run::drumNudged, &Run::wholeLock, &Run::wholeNudged}) x.*v += r.*v / static_cast<double>(runs.size());
        m.emplace_back(t, x);
    }
    std::sort(m.begin(), m.end(), [](const auto& x, const auto& y) { return x.second.lock > y.second.lock; });
    std::printf("%s, %zu runs\n%-28s %6s %6s %7s %6s   %-22s %s\n", (build + (rehearse ? ", REHEARSAL" : "")).c_str(), sum.runs, "pattern lock, best first", "lock", "nudged", "change", "moved", "kicks and snares alone", "whole cycles");
    std::vector<double> L, N, C, DL, DN, WL, WN;
    for (const auto& [t, r] : m) {
        std::printf("%-28s %6.3f %6.3f %+7.3f %6.3f   %6.3f %6.3f %+7.3f  %+.3f\n", t.c_str(), r.lock, r.nudged, r.nudged - r.lock, r.moved, r.drumLock, r.drumNudged, r.drumNudged - r.drumLock, r.wholeNudged - r.wholeLock);
        L.push_back(r.lock), N.push_back(r.nudged), C.push_back(r.moved), DL.push_back(r.drumLock), DN.push_back(r.drumNudged), WL.push_back(r.wholeLock), WN.push_back(r.wholeNudged);
    }
    const double share = sum.places ? static_cast<double>(sum.done) / static_cast<double>(sum.places) : 0;
    std::printf("\n%zu cycles (%zu more without a report), %zu places, %.2f%% answered, %zu changed\n", sum.cycles, sum.without, sum.places, 100 * share, sum.changed);
    std::printf("unlike the lock's record: %zu; unlike the rule: %zu\n", sum.unlike, sum.wrong);
    std::printf("the longest place of a cycle: mean %.0f us, longest %.0f us\n", sum.usSum / static_cast<double>(sum.cycles), sum.us);
    const auto gain = pls::summarize(N, L);
    const auto over = pls::summarize(N, C), alone = pls::summarize(DN, DL), whole = pls::summarize(WN, WL);
    const auto well = pls::summarize({N.begin(), N.begin() + WELL_LOCKED}, {L.begin(), L.begin() + WELL_LOCKED});
    std::printf("lock %.3f, nudged %.3f: %+.3f [%+.3f, %+.3f], up %d, down %d; the 9 that lock best %+.3f [%+.3f, %+.3f]\n", pls::mean(L), pls::mean(N), gain.mean, gain.lo, gain.hi, gain.won, gain.lost, well.mean, well.lo, well.hi);
    std::printf("less its additions moved %+.3f [%+.3f, %+.3f]; moved less the lock %+.3f\n", over.mean, over.lo, over.hi, pls::mean(C) - pls::mean(L));
    std::printf("kicks and snares alone, decides nothing: %+.3f [%+.3f, %+.3f], up %d, down %d\n", alone.mean, alone.lo, alone.hi, alone.won, alone.lost);
    std::printf("whole cycles, decides nothing: %+.3f [%+.3f, %+.3f]\n", whole.mean, whole.lo, whole.hi);
    const double alike = sum.alike / static_cast<double>(sum.runs);
    std::printf("announced hits the rule gives: %.2f%%, the least of a run %.2f%%\n", 100 * alike, 100 * sum.least);
    const bool one = alike >= ALIKE_MIN && share >= DONE_MIN && !sum.unlike && !sum.wrong && sum.without * 100 <= sum.cycles, two = sum.us <= PLACE_US_MAX;
    const bool three = gain.mean >= GAIN_MIN && gain.lo > 0, four = well.mean > -HARM_MAX, five = over.lo > 0;
    std::printf("1 %s, 2 %s (and the hardware test), 3 %s, 4 %s, 5 %s: %s\n", one ? "passes" : "FAILS", two ? "passes" : "FAILS", three ? "passes" : "FAILS", four ? "passes" : "FAILS", five ? "passes" : "FAILS",
                one && two && three && four && five ? "PASS" : "FAIL");
    return one && two && three && four && five ? 0 : 3;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const bool rehearse = argc == 4 && std::string(argv[3]) == "rehearse";
        if (argc != 3 && !rehearse) throw std::runtime_error("CORPUS/edm CAPTURES [rehearse]");
        return run(argv, rehearse);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nudge_chip: %s\n", e.what());
        return 1;
    }
}
