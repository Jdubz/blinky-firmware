// The hit nudge on the ESP32-S3 itself, live sound (docs/HIT_NUDGE_DESIGN_2026_12.md section 6): what it would have
// predicted, against what the lock did, in the same runs.
//
//   nudge_chip CORPUS/edm CAPTURES
//
// CAPTURES: a chip-pattern-lock job's bundles (*.gz) of one config, the firmware's defaults, on a build with the nudge.
//
// The rule, written before any chip ran it. All of:
//   1. It works: at most 1 cycle in 100 lacks its report, at least 99% of the others' places are answered, and every report agrees with its cycle
//      (the lock's own answers) and with the rule (HitNudgeRule.h) on its own numbers.
//   2. It fits: no place took longer than 7 ms (the frame is 16 ms; the budget is the S3's measured spare time), and the
//      pull request's hardware test passes: no audio lost, no LED frame late.
//   3. It helps as it did on the host: the pattern lock (PL_f, bar null) with the nudge's predictions less the lock's own,
//      paired over the 18 tracks, each the mean of its runs: at least +0.03, its 95% interval above 0.
//   4. Tracks that lock well aren't hurt: over the 9 with the best lock, the mean change is above -0.01.
//   5. It isn't just more predictions (added 2026-12-31): the nudged lock less the same with its additions moved to random
//      places the lock leaves empty (nchip::moved, the mean of 20 draws), its interval above 0.
// Since 2026-12-31 (the owner: "stop penalising hi-hats") the lock is scored with the repeating hi-hats counted neither
// right nor wrong, for both sides and the chance level (nudge_hats.h). Written after the first two runs were seen with the kick
// and snare score alone, which the owner's decision followed from: so on those runs this is a second reading, not a fresh
// test. That excuse makes stray predictions cheaper on tracks full of hi-hats, which is what 5 is for. The kick and snare
// score is printed beside and decides nothing.
// 3 and 4 are nudge_sim.cpp's first two, word for word. All pass: the owner is asked whether it may correct the lock's
// predictions. 1 or 2 fails: a fault to fix, then run again. 3 or 4 fails: it stays off, and the difference to the host
// is traced. These tracks have been used before (nudge_sim.cpp says how), so a pass here is not a fresh proof.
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
constexpr double DONE_MIN = 0.99, PLACE_US_MAX = 7000, GAIN_MIN = 0.03, HARM_MAX = 0.01;
constexpr size_t TRACKS = 18, WELL_LOCKED = 9;

constexpr int DRAWS = 20;

struct Run { double lock = 0, nudged = 0, moved = 0, drumLock = 0, drumNudged = 0, excused = 0; };   // drum: kicks and snares alone
struct Total { size_t runs = 0, cycles = 0, without = 0, places = 0, done = 0, unlike = 0, wrong = 0, changed = 0; double us = 0, usSum = 0; };

Run one(const std::string& path, const std::string& corpus, Total& sum, std::string& track, std::string& build) {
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
    const auto checked = cpl::scoreChip(u, "esp32s3", entry, truth), plain = cpl::scoreChip(u, "esp32s3", entry, drums);
    if (checked.error) throw std::runtime_error(where + ": " + *checked.error);
    const auto* column = cpl::column(cap, "nud", where);
    if (!column) throw std::runtime_error(where + ": no nudge reports: a build without it?");
    const auto recs = cpl::records(cpl::column(cap, "plr", where), where);
    const auto reports = nchip::reports(*column, where);
    auto cyc = cpl::recordCycles(recs, checked.clock);
    std::vector<std::vector<bs::Cycle>> control(DRAWS, cyc);
    bs::SplitMix64 rng(pls::SEED);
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
        auto put = [&](bs::Cycle& to, const nchip::Report& report) {
            to.times.clear();
            for (double x : nchip::predictions(recs[c].r, report)) to.times.push_back(to.start + x * scale);
        };
        put(cyc[c], n);
        for (auto& d : control) put(d[c], nchip::moved(n, rng));
    }
    // scoreChip's bar null, on these cycles
    auto score = [&](std::vector<bs::Cycle> cycles, const bs::Truth& by) {
        cpl::carryOn(cycles, recs);
        long long skipped = 0;
        const bs::Truth t = cpl::withoutSpans(by, cpl::lostSpans(recs, checked.clock), skipped);
        std::vector<double> starts, bounds;
        for (double w : bs::span_window_starts(checked.end)) if (w >= checked.tFrom) starts.push_back(w);
        for (const auto& x : t.bnd) if (x.t >= checked.tFrom) bounds.push_back(x.t);
        const auto null = bs::bar_cycles(cycles, 1, t.grid.origin_s, t.grid.beat_s);
        return bs::pattern_lock(cycles, t.anchors.t, bounds, starts, checked.end, 1, {}, nullptr, std::nullopt, bs::TAU_CAP_S,
                                t.minor.empty() ? nullptr : &t.minor, &null, t.q).micro[0].PL;
    };
    Run r{checked.bar, score(cyc, truth), 0, plain.bar, score(cyc, drums), static_cast<double>(truth.minor.size() - drums.minor.size())};
    for (const auto& d : control) r.moved += score(d, truth) / DRAWS;
    return r;
}

int run(char** a) {
    std::map<std::string, std::vector<Run>> by;
    Total sum;
    std::string build;
    std::vector<std::string> files;
    for (const auto& e : fs::directory_iterator(a[2])) if (e.path().extension() == ".gz") files.push_back(e.path().string());
    std::sort(files.begin(), files.end());
    for (const auto& f : files) {
        std::string track;
        const Run r = one(f, a[1], sum, track, build);
        by[track].push_back(r);
    }
    if (by.size() != TRACKS) throw std::runtime_error(std::to_string(by.size()) + " tracks, not 18");
    std::vector<std::pair<std::string, Run>> m;
    for (const auto& [t, runs] : by) {
        Run x;
        for (const Run& r : runs) x.lock += r.lock / static_cast<double>(runs.size()), x.nudged += r.nudged / static_cast<double>(runs.size()),
                                 x.moved += r.moved / static_cast<double>(runs.size()), x.drumLock += r.drumLock / static_cast<double>(runs.size()),
                                 x.drumNudged += r.drumNudged / static_cast<double>(runs.size()), x.excused = r.excused;
        m.emplace_back(t, x);
    }
    std::sort(m.begin(), m.end(), [](const auto& x, const auto& y) { return x.second.lock > y.second.lock; });
    std::printf("%s, %zu runs\n%-28s %6s %6s %7s %6s   %-22s %s\n", build.c_str(), sum.runs, "pattern lock, best first", "lock", "nudged", "change", "moved", "kicks and snares alone", "hi-hats excused");
    std::vector<double> L, N, C, DL, DN;
    for (const auto& [t, r] : m) {
        std::printf("%-28s %6.3f %6.3f %+7.3f %6.3f   %6.3f %6.3f %+7.3f  %.0f\n", t.c_str(), r.lock, r.nudged, r.nudged - r.lock, r.moved, r.drumLock, r.drumNudged, r.drumNudged - r.drumLock, r.excused);
        L.push_back(r.lock), N.push_back(r.nudged), C.push_back(r.moved), DL.push_back(r.drumLock), DN.push_back(r.drumNudged);
    }
    const double share = sum.places ? static_cast<double>(sum.done) / static_cast<double>(sum.places) : 0;
    std::printf("\n%zu cycles (%zu more without a report), %zu places, %.2f%% answered, %zu changed\n", sum.cycles, sum.without, sum.places, 100 * share, sum.changed);
    std::printf("unlike the lock's record: %zu; unlike the rule: %zu\n", sum.unlike, sum.wrong);
    std::printf("the longest place of a cycle: mean %.0f us, longest %.0f us\n", sum.usSum / static_cast<double>(sum.cycles), sum.us);
    const auto gain = pls::summarize(N, L);
    const auto over = pls::summarize(N, C), alone = pls::summarize(DN, DL);
    const auto well = pls::summarize({N.begin(), N.begin() + WELL_LOCKED}, {L.begin(), L.begin() + WELL_LOCKED});
    std::printf("lock %.3f, nudged %.3f: %+.3f [%+.3f, %+.3f], up %d, down %d; the 9 that lock best %+.3f [%+.3f, %+.3f]\n", pls::mean(L), pls::mean(N), gain.mean, gain.lo, gain.hi, gain.won, gain.lost, well.mean, well.lo, well.hi);
    std::printf("less its additions moved %+.3f [%+.3f, %+.3f]; moved less the lock %+.3f\n", over.mean, over.lo, over.hi, pls::mean(C) - pls::mean(L));
    std::printf("kicks and snares alone, decides nothing: %+.3f [%+.3f, %+.3f], up %d, down %d\n", alone.mean, alone.lo, alone.hi, alone.won, alone.lost);
    const bool one = share >= DONE_MIN && !sum.unlike && !sum.wrong && sum.without * 100 <= sum.cycles, two = sum.us <= PLACE_US_MAX;
    const bool three = gain.mean >= GAIN_MIN && gain.lo > 0, four = well.mean > -HARM_MAX, five = over.lo > 0;
    std::printf("1 %s, 2 %s (and the hardware test), 3 %s, 4 %s, 5 %s: %s\n", one ? "passes" : "FAILS", two ? "passes" : "FAILS", three ? "passes" : "FAILS", four ? "passes" : "FAILS", five ? "passes" : "FAILS",
                one && two && three && four && five ? "PASS" : "FAIL");
    return one && two && three && four && five ? 0 : 3;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("CORPUS/edm CAPTURES");
        return run(argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nudge_chip: %s\n", e.what());
        return 1;
    }
}
