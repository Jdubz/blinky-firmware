// Is the chip's hit nudge (blinky-things/audio/HitNudge.h) the network that was trained and tested? Its chances, computed
// live in the harness as the chip computes them, against the trainer's own scores of the same places, and its say against
// the simulation's (nudge_apply.h) on them.
//
//   nudge_parity OUT SCORES.csv YES,NO,CUT,HALF
//
// OUT: nudge_sim rows' <name>.csv and .nud of an ESP32-S3 harness. SCORES.csv: the exported run's scores on those rows
// (blinky_time ml-training/scripts/nudge_set.py score). The fourth: what the header was exported with.
//
// The rule: every place of every cycle that has a row is answered (but for a cycle the next one cut short: at most 1 in
// 200 places), no chance is more than 0.002 from the trainer's (the rows are printed to 3 to 5 digits, the chip reads the
// values themselves), and no say differs unless the chance is that close to the cut. Not compared, and counted: the last
// places before a recording's end. The rows stop there, so the trainer's inputs lack the places after them, which the chip
// has (added after the first comparison: 147 of 43,689 places were off, all of them these).
//
// Build: g++ -std=c++17 -O2 -Icorpus/cpp -Itests/tracker tests/tracker/nudge_parity.cpp -o build/nudge_parity
#include <cstdio>
#include <filesystem>

#include "gate_io.h"
#include "nudge_apply.h"
#include "nudge_files.h"

namespace {
namespace fs = std::filesystem;
using judge::number;
using judge::split;
constexpr double NEAR_ENOUGH = 0.002, CUT_SHORT_MAX = 0.005;

struct Report { size_t places = 0; unsigned own = 0, say = 0; std::vector<double> chance; };

std::map<long long, Report> readReports(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error(path + ": cannot read");
    std::map<long long, Report> out;
    std::string line;
    while (std::getline(f, line)) {
        const auto part = split(line, '|');
        const auto h = split(part.at(0));
        if (part.size() != 3 || h.size() != 6) throw std::runtime_error(path + ": " + line);
        Report r;
        r.places = static_cast<size_t>(number(h[1], path));
        r.own = static_cast<unsigned>(number(h[3], path)), r.say = static_cast<unsigned>(number(h[4], path));
        if (!part[1].empty()) for (const auto& v : split(part[1])) r.chance.push_back(number(v, path));
        if (r.chance.size() != static_cast<size_t>(number(h[2], path)) || r.chance.size() > r.places) throw std::runtime_error(path + ": " + line);
        if (!out.emplace(static_cast<long long>(number(h[0], path)), r).second) throw std::runtime_error(path + ": a cycle twice");
    }
    return out;
}

int run(char** a) {
    const std::string out = a[1];
    std::string made;
    std::map<std::string, judge::Rows> rows;
    for (const auto& e : fs::directory_iterator(out))
        if (e.path().extension() == ".csv") {
            const std::string name = e.path().stem().string();
            rows[name] = judge::readRows(e.path().string(), name, made);
        }
    const judge::Run want = judge::readRun(a[2], rows);
    const auto k = split(a[3]);
    if (k.size() != 4) throw std::runtime_error("the constants are yes,no,cut,half");
    nudge::Say say;
    say.yes = number(k[0], "yes"), say.no = number(k[1], "no"), say.cut = number(k[2], "cut"), say.half = number(k[3], "half");

    size_t places = 0, unanswered = 0, cut = 0, own = 0, differ = 0, close = 0, changed = 0;
    double worst = 0, sum = 0;
    std::string where;
    for (const auto& [name, r] : rows) {
        const auto got = readReports(out + "/" + name + ".nud");
        for (const auto& [key, i] : r.at) {
            const auto id = split(key);
            const auto it = got.find(static_cast<long long>(number(id.at(0), key)));
            const size_t j = static_cast<size_t>(number(id.at(1), key));
            places++;
            if (it == got.end() || j >= it->second.chance.size()) { unanswered++; continue; }
            const size_t last = std::min(j + hitnudge::NEAR, it->second.places - 1);
            if (!r.at.count(id[0] + "," + std::to_string(last))) { cut++; continue; }
            const judge::Place& p = r.places[i];
            const double c = it->second.chance[j], w = want.score.at(name)[i], d = std::abs(c - w);
            sum += d;
            if (d > worst) worst = d, where = name + " " + key;
            const bool mine = (it->second.own >> j) & 1, says = (it->second.say >> j) & 1;
            own += mine != (p.predicted != 0);
            changed += says != mine;
            if (says != say.predicts(p.predicted != 0, w, p.evidence)) {
                const double lo = std::max(0.0, w - NEAR_ENOUGH), hi = std::min(1.0, w + NEAR_ENOUGH);
                (say.predicts(p.predicted != 0, lo, p.evidence) != say.predicts(p.predicted != 0, hi, p.evidence) ? close : differ)++;
            }
        }
    }
    if (!places) throw std::runtime_error(out + ": no rows");
    const double share = static_cast<double>(unanswered) / static_cast<double>(places);
    std::printf("%zu replays, %zu places; %zu unanswered (%.2f%%), %zu not compared (the recording's end)\n", rows.size(), places, unanswered, 100 * share, cut);
    std::printf("chance: mean difference %.2g, worst %.2g (%s)\n", sum / static_cast<double>(places - unanswered - cut), worst, where.c_str());
    std::printf("the lock's own answer differs at %zu places; the say changes %zu, differs at %zu, %zu more within %.3f of the cut\n", own, changed, differ, close, NEAR_ENOUGH);
    const bool ok = worst <= NEAR_ENOUGH && share <= CUT_SHORT_MAX && own == 0 && differ == 0 && changed > 0;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 3;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 4) throw std::runtime_error("OUT SCORES.csv YES,NO,CUT,HALF");
        return run(argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nudge_parity: %s\n", e.what());
        return 1;
    }
}
