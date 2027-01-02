// The lock's rule on the chips (plan 5.3k, "The chips' run"): a job's captures of two configs, each run judged from its
// own cycle records (lock_rule.h; the lock holds from one report to the next), X against today per chip by the five
// points written before the job. A track's value is the mean of its runs.
//
//   lock_rule_chip <corpus/edm> <tmp> <captures> <today's config> <X's config>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "blinky_scoring/pattern_lock_score.h"
#include "chip_verifier.h"
#include "consistency.h"
#include "gate_io.h"
#include "lock_rule.h"
#include "study_stats.h"

namespace fs = std::filesystem;
namespace bs = blinky_scoring;

static const char* const CHIP[2] = {"nrf52840", "esp32s3"};
enum Col { U, WRONG_ON, LOCKED, RIGHT, ALWAYS, ON_RIGHT, ON_WRONG, DRUM_F, KICK50, REP, REPS, COLS };
static const char* const NAME[COLS] = {"U", "wrong and on", "locked", "right time", "U always on", "on when right",
                                       "on when wrong", "drum F", "kickR50", "rep", "repS"};
static const std::vector<std::string> NO_PATTERN = {"dnb-energetic-breakbeat", "dubstep-edm-halftime"};
constexpr double WRONG_MAX = 0.05, NO_PATTERN_MAX = 0.10;

struct Out {
    std::string track;
    int row = 0, chip = 0;
    std::array<double, COLS> v{};
};

int main(int argc, char** a) {
    if (argc != 6) {
        std::fprintf(stderr, "lock_rule_chip <corpus/edm> <tmp> <captures> <today's config> <X's config>\n");
        return 2;
    }
    const std::string corpus = a[1], tmp = a[2];
    std::vector<std::string> files;
    for (const auto& e : fs::directory_iterator(a[3]))
        if (e.path().extension() == ".gz") files.push_back(e.path().string());
    std::sort(files.begin(), files.end());
    std::atomic<bool> failed{false};
    const auto par = [&](size_t n, const std::function<void(size_t)>& fn) {
        std::atomic<size_t> nx{0};
        std::vector<std::thread> th;
        for (unsigned j = 0; j < std::max(1u, std::thread::hardware_concurrency()); j++)
            th.emplace_back([&] {
                for (size_t i; (i = nx++) < n;) try { fn(i); } catch (const std::exception& e) {
                        std::fprintf(stderr, "%s\n", e.what());
                        failed = true;
                    }
            });
        for (auto& t : th) t.join();
        if (failed) std::exit(1);
    };
    std::vector<bs::json::Value> bundle(files.size());
    par(files.size(), [&](size_t i) { bundle[i] = bs::json::parse(cpl::gunzip(files[i])); });
    std::map<std::string, consistency::Repetition> reps;
    for (size_t i = 0; i < files.size(); i++) reps[cpl::parseUnit(bundle[i], files[i]).track];
    std::vector<std::string> stems;
    for (const auto& [k, v] : reps) stems.push_back(k);
    fs::create_directories(tmp);
    par(stems.size(), [&](size_t i) {
        reps.at(stems[i]) = consistency::findRepetition(
            gate::decodeTrackClean("/usr/bin/ffmpeg", corpus + "/" + stems[i] + ".mp3", tmp + "/" + stems[i] + ".pcm", 0.0));
    });
    std::vector<std::vector<Out>> outs(files.size());
    par(files.size(), [&](size_t i) {
        const auto u = cpl::parseUnit(bundle[i], files[i]);
        const int row = u.row.config == a[4] ? 0 : u.row.config == a[5] ? 1 : -1;
        if (row < 0) throw std::runtime_error(files[i] + ": config " + u.row.config);
        const bs::DrumLabels seg = cpv::segmentLabels(corpus, u);
        const auto all = bs::load_drum_labels(bs::drum_label_path(corpus, u.track), fs::path(corpus) / (u.track + ".onsets_consensus.json"));
        std::vector<double> labels = all.kicks, minor = all.minor();
        labels.insert(labels.end(), all.snares.begin(), all.snares.end());
        std::sort(labels.begin(), labels.end());
        std::sort(minor.begin(), minor.end());
        for (int c = 0; c < 2; c++) {
            const std::string where = u.file + " " + CHIP[c];
            const auto& e = bundle[i].at("chips").at(CHIP[c]);
            const auto& cap = e.at("capture");
            const bs::Truth truth = bs::load_truth(corpus, u.track, bundle[i].at("track_s").as_number());
            const cpl::ChipScore checked = cpl::scoreChip(u, CHIP[c], e, truth);   // its checks: records, losses, clock
            if (checked.error) throw std::runtime_error(where + ": " + *checked.error);
            const auto recs = cpl::records(cpl::column(cap, "plr", where), where);
            // the predictions on the labels' clock: each cycle's cut at the next one's start; the kick events' known lag off
            std::vector<double> pred, at;
            std::vector<char> on;
            auto cyc = cpl::recordCycles(recs, checked.clock);
            cpl::carryOn(cyc, recs);
            for (size_t k = 0; k < cyc.size(); k++) {
                while (!pred.empty() && pred.back() >= cyc[k].start - plc::KICK_EVENT_S) pred.pop_back();
                for (double x : cyc[k].times) pred.push_back(x - plc::KICK_EVENT_S);
                at.push_back(checked.clock.at(static_cast<double>(recs[k].r.frame)));
                on.push_back(recs[k].r.lock);
            }
            const auto lockAt = [&](double t) {
                const auto it = std::upper_bound(at.begin(), at.end(), t);
                return it != at.begin() && on[static_cast<size_t>(it - at.begin()) - 1] != 0;
            };
            const lockrule::Judged j = lockrule::judge(pred, labels, minor, checked.tFrom, checked.end, lockAt);
            double locked = 0;
            int n = 0;
            for (double t = checked.tFrom; t < checked.end; t += 0.05) n++, locked += lockAt(t);
            std::vector<double> t, s;
            for (const auto& x : cap.at("transients").as_array())
                t.push_back(x.at("t").as_number()), s.push_back(x.at("strength").as_number());
            std::vector<bs::Detection> d;
            for (size_t k = 0; k < t.size(); k++) d.emplace_back(t[k], s[k]);
            std::sort(d.begin(), d.end());
            const auto q = bs::score_drums(d, seg, u.durationS, checked.lag.s * 1000);
            const auto tt = cpl::toTrack(t, cpl::driftS(cap, where), u.seek, checked.lag.s, u.durationS);
            std::vector<std::pair<double, double>> det;
            for (size_t k = 0; k < tt.size(); k++) det.emplace_back(tt[k], s[k]);
            std::sort(det.begin(), det.end());
            const auto r = consistency::score(det, reps.at(u.track), u.seek + 10, u.seek + u.durationS - 1);
            Out o;
            o.track = u.track, o.row = row, o.chip = c;
            o.v = {j.U, j.wrongAndOn, locked / n, j.right, j.alwaysOn, j.onRight, j.onWrong, q.drum_f, q.kick_r50, r.rep, r.repS};
            outs[i].push_back(o);
        }
    });
    int missed = 0;
    for (int c = 0; c < 2; c++) {
        std::map<std::string, std::array<std::array<std::vector<double>, COLS>, 2>> R;
        for (const auto& f : outs)
            for (const auto& o : f)
                if (o.chip == c)
                    for (int k = 0; k < COLS; k++)
                        if (std::isfinite(o.v[static_cast<size_t>(k)])) R[o.track][static_cast<size_t>(o.row)][static_cast<size_t>(k)].push_back(o.v[static_cast<size_t>(k)]);
        std::printf("\n== %s, %zu tracks\n%-26s   U today / X    locked       wrong and on   right time    drum F\n", CHIP[c], R.size(), "track");
        const auto m = [](const std::vector<double>& v) { return v.empty() ? NAN : pls::mean(v); };
        for (const auto& [t, r] : R) {
            std::printf("%-26s", t.c_str());
            for (int k : {U, LOCKED, WRONG_ON, RIGHT, DRUM_F}) std::printf("  %5.2f %5.2f", m(r[0][static_cast<size_t>(k)]), m(r[1][static_cast<size_t>(k)]));
            std::printf("\n");
        }
        std::array<pls::Summary, COLS> S;
        for (int k = 0; k < COLS; k++) {
            std::vector<double> x, y;
            for (const auto& [t, r] : R) {
                const double p = m(r[1][static_cast<size_t>(k)]), q = m(r[0][static_cast<size_t>(k)]);
                if (std::isfinite(p) && std::isfinite(q)) x.push_back(p), y.push_back(q);
            }
            if (x.empty()) continue;
            S[static_cast<size_t>(k)] = pls::summarize(x, y);
            std::printf("%-14s today %.3f  X %.3f   %s\n", NAME[k], pls::mean(y), pls::mean(x), pls::summaryLine(S[static_cast<size_t>(k)]).c_str());
        }
        const auto point = [&](const char* what, bool ok) {
            std::printf("  %s: %s\n", what, ok ? "met" : "NOT MET");
            missed += !ok;
        };
        point("1. U, interval above 0", S[U].lo > 0);
        point("2. wrong and on, up by at most 0.05", S[WRONG_ON].mean <= WRONG_MAX);
        bool quiet = true;
        for (const auto& t : NO_PATTERN) quiet = quiet && R.count(t) && m(R[t][1][LOCKED]) <= NO_PATTERN_MAX;
        point("3. the two tracks locked at most 10%", quiet);
        point("4. drum F, kickR50 above -0.01, rep above -0.02", S[DRUM_F].lo > -0.01 && S[KICK50].lo > -0.01 && S[REP].lo > -0.02);
    }
    std::printf("\n5. the chip keeps up: read from the job's result (frames late, audio lost)\n");
    return missed ? 3 : 0;
}
