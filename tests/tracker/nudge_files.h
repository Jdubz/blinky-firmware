#pragma once
// The hit nudge model's files, read: the song list (blinky_time ml-training/scripts/nudge_set.py), nudge_data's rows and
// a training run's scores. Used by nudge_judge.cpp and nudge_sim.cpp. Malformed input throws.
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "nudge_judge.h"

namespace judge {

inline std::vector<std::string> split(const std::string& s, char by = ',') {
    std::vector<std::string> out(1);
    for (char c : s) {
        if (c == by) out.emplace_back();
        else out.back() += c;
    }
    return out;
}
inline double number(const std::string& s, const std::string& where) {
    size_t used = 0;
    double v = 0;
    try { v = std::stod(s, &used); } catch (const std::exception&) { used = 0; }
    if (s.empty() || used != s.size() || !std::isfinite(v)) throw std::runtime_error(where + ": not a number: '" + s + "'");
    return v;
}
struct Info { std::string artist, style, part; };
struct Rows { Song places; std::map<std::string, size_t> at; };   // "cycle,place" -> its place
struct Run { std::string model; int songs = 0; std::map<std::string, std::vector<double>> score; };

inline std::map<std::string, Info> readSongs(const std::string& path) {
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
inline Rows readRows(const std::string& path, const std::string& song, std::string& made) {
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
    const size_t cycle = col("cycle"), place = col("place"), answer = col("answer"), label = col("label"), pred = col("predicted"), est = col("estimate"), lock = col("lock"), evidence = col("evidence"), at = col("at"), width = col("width");
    Rows r;
    while (std::getline(f, line)) {
        const auto v = split(line);
        if (v.size() != head.size()) throw std::runtime_error(path + ": cut short");
        Place p;
        p.answer = static_cast<int>(number(v[answer], path)), p.label = static_cast<int>(number(v[label], path));
        p.predicted = static_cast<int>(number(v[pred], path)), p.estimate = number(v[est], path);
        p.locked = number(v[lock], path) != 0, p.evidence = number(v[evidence], path);
        p.at = number(v[at], path), p.width = number(v[width], path);
        if (!r.at.emplace(v[cycle] + "," + v[place], r.places.size()).second) throw std::runtime_error(path + ": a place twice");
        r.places.push_back(p);
    }
    return r;
}
inline Run readRun(const std::string& path, const std::map<std::string, Rows>& rows) {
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

}  // namespace judge
