#include <iterator>
// The hit nudge model's go or no-go (the rule: nudge_judge.h), from the training job's scores.
//
//   nudge_judge --songs=SONGS.csv --rows=DIR --scores=DIR
//
// SONGS.csv: song,artist,style,part,rank (part train, val or held; blinky_time ml-training/scripts/nudge_set.py). DIR of
// rows: <song>.csv, nudge_data's. DIR of scores: one file a training run, its first line "# model=M songs=N seed=S", then
// song,cycle,place,score for every row of every val and held song. The runs named "sum" and "net" on the most songs are
// judged; the others make the learning curve. Exit 0 go, 3 no-go, 1 on malformed input.
//
// Build: g++ -std=c++17 -O2 -pthread -Icorpus/cpp -Itests/tracker tests/tracker/nudge_judge.cpp -o build/nudge_judge
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>

#include "nudge_judge.h"

namespace {
using namespace judge;

std::vector<std::string> split(const std::string& s, char by = ',') {
    std::vector<std::string> out(1);
    for (char c : s) {
        if (c == by) out.emplace_back();
        else out.back() += c;
    }
    return out;
}
double number(const std::string& s, const std::string& where) {
    size_t used = 0;
    double v = 0;
    try { v = std::stod(s, &used); } catch (const std::exception&) { used = 0; }
    if (s.empty() || used != s.size() || !std::isfinite(v)) throw std::runtime_error(where + ": not a number: '" + s + "'");
    return v;
}
struct Info { std::string artist, style, part; };
struct Rows { Song places; std::map<std::string, size_t> at; };   // "cycle,place" -> its place
struct Run { std::string model; int songs = 0; std::map<std::string, std::vector<double>> score; };

std::map<std::string, Info> readSongs(const std::string& path) {
    std::ifstream f(path);
    std::string line;
    if (!std::getline(f, line) || line != "song,artist,style,part,rank") throw std::runtime_error(path + ": not a song list");
    std::map<std::string, Info> out;
    std::map<std::string, std::string> partOf;
    while (std::getline(f, line)) {
        const auto v = split(line);
        if (v.size() != 5 || (v[3] != "train" && v[3] != "val" && v[3] != "held")) throw std::runtime_error(path + ": " + line);
        if (!out.emplace(v[0], Info{v[1], v[2], v[3]}).second) throw std::runtime_error(path + ": twice: " + v[0]);
        if (partOf.emplace(v[1], v[3]).first->second != v[3]) throw std::runtime_error(path + ": artist " + v[1] + " is on both sides of the split");
    }
    return out;
}
// The rows' first line, less the song: every file must share it (the firmware commit and the settings).
Rows readRows(const std::string& path, const std::string& song, std::string& made) {
    std::ifstream f(path);
    std::string line;
    const std::string tag = "# song=" + song + " ";
    if (!std::getline(f, line) || line.compare(0, tag.size(), tag) != 0) throw std::runtime_error(path + ": not " + song + "'s rows");
    if (made.empty()) made = line.substr(tag.size());
    if (made != line.substr(tag.size())) throw std::runtime_error(path + ": made by another firmware or settings");
    if (!std::getline(f, line)) throw std::runtime_error(path + ": no header");
    const auto head = split(line);
    auto col = [&](const char* n) {
        const auto it = std::find(head.begin(), head.end(), n);
        if (it == head.end()) throw std::runtime_error(path + ": no column " + n);
        return static_cast<size_t>(it - head.begin());
    };
    const size_t cycle = col("cycle"), place = col("place"), answer = col("answer"), label = col("label"), pred = col("predicted"), est = col("estimate"), lock = col("lock");
    Rows r;
    while (std::getline(f, line)) {
        const auto v = split(line);
        if (v.size() != head.size()) throw std::runtime_error(path + ": cut short");
        Place p;
        p.answer = static_cast<int>(number(v[answer], path)), p.label = static_cast<int>(number(v[label], path));
        p.predicted = static_cast<int>(number(v[pred], path)), p.estimate = number(v[est], path);
        p.locked = number(v[lock], path) != 0;
        if (!r.at.emplace(v[cycle] + "," + v[place], r.places.size()).second) throw std::runtime_error(path + ": a place twice");
        r.places.push_back(p);
    }
    return r;
}
Run readRun(const std::string& path, const std::map<std::string, Rows>& rows) {
    std::ifstream f(path);
    std::string line, model;
    Run r;
    std::getline(f, line);
    std::istringstream h(line);
    std::string hash, m, n, s;
    h >> hash >> m >> n >> s;
    if (hash != "#" || m.compare(0, 6, "model=") || n.compare(0, 6, "songs=") || s.compare(0, 5, "seed=")) throw std::runtime_error(path + ": not a run's scores");
    r.model = m.substr(6), r.songs = static_cast<int>(number(n.substr(6), path));
    for (const auto& [song, x] : rows) r.score[song].assign(x.places.size(), std::nan(""));
    while (std::getline(f, line)) {
        const auto v = split(line);
        if (v.size() != 4) throw std::runtime_error(path + ": " + line);
        const auto it = rows.find(v[0]);
        if (it == rows.end()) throw std::runtime_error(path + ": " + v[0] + " isn't a val or held song");
        const auto at = it->second.at.find(v[1] + "," + v[2]);
        if (at == it->second.at.end()) throw std::runtime_error(path + ": no such place: " + line);
        double& d = r.score[v[0]][at->second];
        if (!std::isnan(d)) throw std::runtime_error(path + ": scored twice: " + line);
        d = number(v[3], path);
    }
    for (const auto& [song, x] : r.score)
        for (double d : x)
            if (std::isnan(d)) throw std::runtime_error(path + ": a place of " + song + " has no score");
    return r;
}

struct Shares { std::map<std::string, double> lockAhead, ahead, lockRight, right; };
struct PerSong { std::map<std::string, double> auc, ahead, right; Shares all, locked; double t = 0; };   // the runs' mean, song by song
void shares(Shares& out, const std::string& song, const Song& s, double t, double k) {
    const Count lock = count(s, [](const Place& p) { return p.predicted != 0; }), mine = count(s, [&](const Place& p) { return p.score >= t; });
    if (lock.drums < MIN_EACH) return;
    out.lockAhead[song] += k * lock.ahead(), out.ahead[song] += k * mine.ahead();
    if (lock.predicted && mine.predicted) out.lockRight[song] += k * lock.share(), out.right[song] += k * mine.share();
}
PerSong score(const std::vector<const Run*>& runs, const std::map<std::string, Rows>& rows, const std::map<std::string, Info>& songs) {
    PerSong out;
    const double k = 1.0 / static_cast<double>(runs.size());
    for (const Run* r : runs) {
        std::vector<Song> val;
        std::map<std::string, Song> held;
        for (const auto& [song, x] : rows) {
            Song s = x.places;
            for (size_t i = 0; i < s.size(); i++) s[i].score = r->score.at(song)[i];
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

int run(int argc, char** argv) {
    std::map<std::string, std::string> a;
    for (int i = 1; i < argc; i++) {
        const std::string s = argv[i];
        const size_t eq = s.find('=');
        if (eq == std::string::npos || (s.substr(0, eq) != "--songs" && s.substr(0, eq) != "--rows" && s.substr(0, eq) != "--scores"))
            throw std::runtime_error("unknown argument " + s);
        a[s.substr(2, eq - 2)] = s.substr(eq + 1);
    }
    if (a.size() != 3) throw std::runtime_error("--songs, --rows and --scores are needed");
    const auto songs = readSongs(a["songs"]);
    std::map<std::string, Rows> rows;
    std::string made;
    for (const auto& [song, info] : songs)
        if (info.part != "train") rows[song] = readRows(a["rows"] + "/" + song + ".csv", song, made);
    std::vector<Run> runs;
    for (const auto& e : std::filesystem::directory_iterator(a["scores"]))
        if (e.path().extension() == ".csv") runs.push_back(readRun(e.path().string(), rows));
    int most = 0;
    std::map<std::pair<std::string, int>, std::vector<const Run*>> groups;
    for (const Run& r : runs) most = std::max(most, r.songs), groups[{r.model, r.songs}].push_back(&r);
    const auto sum = groups.find({"sum", most}), net = groups.find({"net", most});
    if (sum == groups.end() || net == groups.end()) throw std::runtime_error("the sum and the net on the most songs are both needed");
    std::printf("rows: %s\nheld-out songs, mean [95%% interval, artists resampled]\n", made.c_str());

    std::map<std::string, double> own;
    for (const auto& [song, x] : rows) {
        const double d = songs.at(song).part == "held" ? auc(x.places, [](const Place& p) { return p.estimate; }) : -1;
        if (d >= 0) own[song] = d;
    }
    print("AUC, the lock's own estimate", over(own, songs));
    std::printf("learning curve (AUC):\n");
    std::map<std::pair<std::string, int>, PerSong> scored;
    for (const auto& [key, g] : groups) {
        scored[key] = score(g, rows, songs);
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
    std::printf("1 %s (at least %.2f), 2 %s (at least +%.2f, interval above 0), 3 %s (at least %.2f): %s\n", v.predicts ? "passes" : "FAILS", AUC_MIN,
                v.adds ? "passes" : "FAILS", AHEAD_MIN, v.clean ? "passes" : "FAILS", -RIGHT_MARGIN, v.go() ? "GO" : "NO-GO");
    return v.go() ? 0 : 3;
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
