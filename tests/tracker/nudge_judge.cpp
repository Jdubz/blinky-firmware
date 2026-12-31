// The hit nudge model's go or no-go (the rule: nudge_judge.h), from the training job's scores.
//
//   nudge_judge --songs=SONGS.csv --rows=DIR --scores=DIR --labels=DIR
//
// Since 2026-12-31 a place whose only label is a repeating hi-hat (nudge_hats.h) isn't judged: neither right nor wrong, for
// the lock and the model alike, in the threshold too. The rule and its limits stand. The kick and snare score, every place
// judged, is printed beside it and decides nothing. DIR of labels: <song>.labels.json, the corrected ones.
//
// SONGS.csv: song,artist,style,part,rank (part train, val or held; blinky_time ml-training/scripts/nudge_set.py). DIR of
// rows: <song>.csv, nudge_data's. DIR of scores: one file a training run, its first line "# model=M songs=N seed=S", then
// song,cycle,place,score for every row of every val and held song. The runs named "sum" and "net" on the most songs are
// judged; the others make the learning curve. Exit 0 go, 3 no-go, 1 on malformed input.
//
// Build: g++ -std=c++17 -O2 -pthread -Icorpus/cpp -Itests/tracker tests/tracker/nudge_judge.cpp -o build/nudge_judge
#include <cstdio>
#include <filesystem>
#include <iterator>
#include <set>

#include "blinky_scoring/json.h"
#include "blinky_scoring/track_grid.h"
#include "nudge_files.h"
#include "nudge_hats.h"
#include "pl_cycles.h"

namespace {
using namespace judge;

struct Shares { std::map<std::string, double> lockAhead, ahead, lockRight, right; };
struct PerSong { std::map<std::string, double> auc, ahead, right; Shares all, locked; double t = 0; };   // the runs' mean, song by song
void shares(Shares& out, const std::string& song, const Song& s, double t, double k) {
    const Count lock = count(s, [](const Place& p) { return p.predicted != 0; }), mine = count(s, [&](const Place& p) { return p.score >= t; });
    if (lock.drums < MIN_EACH) return;
    out.lockAhead[song] += k * lock.ahead(), out.ahead[song] += k * mine.ahead();
    if (lock.predicted && mine.predicted) out.lockRight[song] += k * lock.share(), out.right[song] += k * mine.share();
}
// Marks the places a repeating hi-hat is nearest to and no labelled drum is.
void markHats(Rows& r, const std::string& path) {
    const auto v = blinky_scoring::json::parse_file(path);
    std::vector<double> kicks, snares, hihats;
    for (const auto& o : v.at("onsets").as_array()) {
        const std::string kind = o.at("type").as_string();
        if (kind != "kick" && kind != "snare" && kind != "hihat") throw std::runtime_error(path + ": an onset of type " + kind);
        (kind == "kick" ? kicks : kind == "snare" ? snares : hihats).push_back(o.at("time").as_number());
    }
    if (hihats.empty()) return;
    std::vector<double> drums = kicks;
    drums.insert(drums.end(), snares.begin(), snares.end());
    double end = 0;
    for (const auto* x : {&kicks, &snares, &hihats}) for (double t : *x) end = std::max(end, t);
    std::sort(kicks.begin(), kicks.end()), std::sort(snares.begin(), snares.end());
    const auto hats = hats::repeating(hihats, drums, blinky_scoring::track_grid(kicks, snares, end).beat_s);
    for (Place& p : r.places) {
        const double at = p.at / plc::FRAMES_PER_S - plc::KICK_EVENT_S, half = p.width / plc::FRAMES_PER_S / 2;
        const auto i = std::lower_bound(hats.begin(), hats.end(), at - half);
        p.hat = !p.label && i != hats.end() && *i < at + half;
    }
}
PerSong score(const std::vector<const Run*>& runs, const std::map<std::string, Rows>& rows, const std::map<std::string, Info>& songs, bool leaveHats) {
    PerSong out;
    const double k = 1.0 / static_cast<double>(runs.size());
    for (const Run* r : runs) {
        std::vector<Song> val;
        std::map<std::string, Song> held;
        for (const auto& [song, x] : rows) {
            Song s = x.places;
            for (size_t i = 0; i < s.size(); i++) s[i].score = r->score.at(song)[i];
            if (leaveHats) s = counted(s);
            if (songs.at(song).part == "val") val.push_back(std::move(s));
            else held[song] = std::move(s);
        }
        const double t = threshold(val);
        out.t += k * t;
        for (const auto& [song, s] : held) {
            const double a = auc(s, [](const Place& p) { return p.score; });
            if (a >= 0) out.auc[song] += k * a;
            const Count lock = count(s, [](const Place& p) { return p.predicted != 0; }), mine = count(s, [&](const Place& p) { return p.score >= t; });
            if (lock.drums < MIN_EACH) continue;
            out.ahead[song] += k * (mine.ahead() - lock.ahead());
            if (lock.predicted && mine.predicted) out.right[song] += k * (mine.share() - lock.share());
            Song in;
            std::copy_if(s.begin(), s.end(), std::back_inserter(in), [](const Place& p) { return p.locked; });
            shares(out.all, song, s, t, k), shares(out.locked, song, in, t, k);
        }
    }
    return out;
}
Interval over(const std::map<std::string, double>& x, const std::map<std::string, Info>& songs, const std::string& style = "") {
    std::vector<std::pair<std::string, double>> v;
    for (const auto& [song, d] : x)
        if (style.empty() || songs.at(song).style == style) v.emplace_back(songs.at(song).artist, d);
    return byArtist(v);
}
void print(const std::string& name, const Interval& i) {
    std::printf("  %-34s %+.3f [%+.3f, %+.3f]  %zu songs, %zu artists\n", name.c_str(), i.mean, i.lo, i.hi, i.songs, i.artists);
}

using Groups = std::map<std::pair<std::string, int>, std::vector<const Run*>>;
bool verdictOf(const Groups& groups, const std::map<std::string, Rows>& rows, const std::map<std::string, Info>& songs, int most, bool leaveHats) {
    long long hat = 0, empty = 0;
    for (const auto& [song, x] : rows)
        if (songs.at(song).part == "held") for (const Place& p : x.places) hat += p.hat, empty += !p.label;
    if (leaveHats) std::printf("\nrepeating hi-hats not judged: %lld of the %lld places without a drum\n", hat, empty);
    else std::printf("\nkicks and snares alone, every place judged\n");
    std::map<std::string, double> own;
    for (const auto& [song, x] : rows) {
        const double d = songs.at(song).part == "held" ? auc(leaveHats ? counted(x.places) : x.places, [](const Place& p) { return p.estimate; }) : -1;
        if (d >= 0) own[song] = d;
    }
    print("AUC, the lock's own estimate", over(own, songs));
    std::printf("learning curve (AUC):\n");
    std::map<std::pair<std::string, int>, PerSong> scored;
    for (const auto& [key, g] : groups) {
        scored[key] = score(g, rows, songs, leaveHats);
        print(key.first + ", " + std::to_string(key.second) + " songs, " + std::to_string(g.size()) + " run(s)", over(scored[key].auc, songs));
    }
    const PerSong &S = scored[{"sum", most}], &N = scored[{"net", most}];
    std::map<std::string, double> d;
    for (const auto& [song, x] : N.auc) d[song] = x - S.auc.at(song);
    const Interval better = over(d, songs);
    print("AUC, network minus sum", better);
    const bool useNet = better.lo > 0;
    const PerSong& M = useNet ? N : S;
    std::printf("judged: %s\n", useNet ? "the network" : "the weighted sum (the network isn't clearly better)");
    const Interval A = over(M.auc, songs), H = over(M.ahead, songs), R = over(M.right, songs);
    print("1. AUC", A);
    print("2. drums predicted, minus the lock's", H);
    print("3. predictions right, minus the lock's", R);
    for (const auto& [name, x] : {std::pair<std::string, const Shares*>{"all cycles", &M.all}, {"locked cycles", &M.locked}}) {
        print(name + ": drums predicted, lock", over(x->lockAhead, songs));
        print(name + ": drums predicted, model", over(x->ahead, songs));
        print(name + ": predictions right, lock", over(x->lockRight, songs));
        print(name + ": predictions right, model", over(x->right, songs));
    }
    std::set<std::string> styles;
    for (const auto& [song, info] : songs) if (M.auc.count(song)) styles.insert(info.style);
    for (const auto& st : styles) print("AUC, " + st, over(M.auc, songs, st));
    const Verdict v = verdict(A.mean, H, R.mean);
    std::printf("1 %s (at least %.2f), 2 %s (at least +%.2f, interval above 0), 3 %s (at least %.2f): %s%s\n", v.predicts ? "passes" : "FAILS", AUC_MIN,
                v.adds ? "passes" : "FAILS", AHEAD_MIN, v.clean ? "passes" : "FAILS", -RIGHT_MARGIN, v.go() ? "GO" : "NO-GO", leaveHats ? "" : " (decides nothing)");
    return v.go();
}

int run(int argc, char** argv) {
    std::map<std::string, std::string> a;
    for (int i = 1; i < argc; i++) {
        const std::string s = argv[i];
        const size_t eq = s.find('=');
        if (eq == std::string::npos || (s.substr(0, eq) != "--songs" && s.substr(0, eq) != "--rows" && s.substr(0, eq) != "--scores" && s.substr(0, eq) != "--labels"))
            throw std::runtime_error("unknown argument " + s);
        a[s.substr(2, eq - 2)] = s.substr(eq + 1);
    }
    if (a.size() != 4) throw std::runtime_error("--songs, --rows, --scores and --labels are needed");
    const auto songs = readSongs(a["songs"]);
    std::map<std::string, Rows> rows;
    std::string made;
    for (const auto& [song, info] : songs)
        if (info.part != "train") {
            rows[song] = readRows(a["rows"] + "/" + song + ".csv", song, made);
            markHats(rows[song], a["labels"] + "/" + song + ".labels.json");
        }
    std::vector<Run> runs;
    for (const auto& e : std::filesystem::directory_iterator(a["scores"]))
        if (e.path().extension() == ".csv") runs.push_back(readRun(e.path().string(), rows));
    int most = 0;
    Groups groups;
    for (const Run& r : runs) most = std::max(most, r.songs), groups[{r.model, r.songs}].push_back(&r);
    const auto sum = groups.find({"sum", most}), net = groups.find({"net", most});
    if (sum == groups.end() || net == groups.end()) throw std::runtime_error("the sum and the net on the most songs are both needed");
    std::printf("rows: %s\nheld-out songs, mean [95%% interval, artists resampled]\n", made.c_str());

    verdictOf(groups, rows, songs, most, false);
    return verdictOf(groups, rows, songs, most, true) ? 0 : 3;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nudge_judge: %s\n", e.what());
        return 1;
    }
}
