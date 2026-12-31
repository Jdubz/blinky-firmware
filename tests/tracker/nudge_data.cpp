// Writes one song's training rows for the hit nudge model (nudge_rows.h; docs/HIT_NUDGE_DESIGN_2026_12.md section 4).
//
//   nudge_data --record=R.plr --variant=N --lock=L.txt --candidates=C.csv --labels=G.json --mix=M.json
//              --stem=S.json --seconds=T --song=ID --firmware=SHA --config=TEXT --out=ROWS.csv
//
// R, L and C are the harness's --pl-record, --nudge-dump and --snare-dump (or --snare-full-dump, the ESP32-S3's score) of
// one run over the song; G, M and S its labels: corrected, from the mix, and from the drum stem (kick_weighted JSON;
// hi-hats are ignored).
// --config is the harness's settings, in words. The first line of the output names the song, the firmware commit and the
// settings: rows from two firmware versions must never be mixed (design, section 5).
//
// Build: g++ -std=c++17 -O2 -DBLINKY_HOST_HARNESS -DARDUINO_ARCH_NRF52 -DBLINKY_PLATFORM_NRF52840 -Icorpus/cpp -Itests/tracker tests/tracker/nudge_data.cpp -o build/nudge_data

#include <algorithm>
#include <cstdio>
#include <map>

#include "nudge_rows.h"

#include "../../blinky-things/audio/SnareScore.h"

namespace {

// A hit's strength: its spectral flux against the track's own. The score standardises only the features it weights, and
// writes 0 for the rest.
constexpr SnareFeat::Id STRENGTH = SnareFeat::FLUX;
static_assert(SnareCfgS3::zIdx(STRENGTH) >= 0, "the ESP32-S3's score doesn't standardise this feature");

std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> out(1);
    for (char c : s) {
        if (c == ',') out.emplace_back();
        else out.back() += c;
    }
    return out;
}
double number(const std::string& s, const std::string& where) {
    size_t used = 0;
    double v = 0.0;
    try {
        v = std::stod(s, &used);
    } catch (const std::exception&) {
        used = 0;
    }
    if (s.empty() || used != s.size() || !std::isfinite(v)) throw std::runtime_error(where + ": not a number: '" + s + "'");
    return v;
}

std::vector<nudge::Candidate> readCandidates(const std::string& path) {
    const std::vector<std::string> lines = plc::readLines(path);
    if (lines.empty()) throw std::runtime_error(path + ": empty");
    const std::vector<std::string> head = split(lines[0]);
    auto col = [&](const std::string& name) {
        const auto it = std::find(head.begin(), head.end(), name);
        if (it == head.end()) throw std::runtime_error(path + ": no column " + name);
        return static_cast<size_t>(it - head.begin());
    };
    const size_t frame = col("frame"), at = col("dframe"), scored = col("scored"), p = col("phit"),
                 low = col("x" + std::to_string(static_cast<int>(SnareFeat::LOW_SHARE))),
                 strength = col("z" + std::to_string(static_cast<int>(STRENGTH)));
    std::vector<nudge::Candidate> out;
    for (size_t i = 1; i < lines.size(); i++) {
        const std::string where = path + ":" + std::to_string(i + 1);
        const std::vector<std::string> v = split(lines[i]);
        if (v.size() != head.size()) throw std::runtime_error(where + ": " + std::to_string(v.size()) + " fields");
        if (number(v[scored], where) == 0.0) continue;   // the score's warm-up: no pHit
        nudge::Candidate c;
        c.frame = static_cast<long long>(number(v[frame], where));
        c.decidedAt = static_cast<long long>(number(v[at], where));
        c.pHit = number(v[p], where);
        c.lowShare = number(v[low], where);
        c.strength = number(v[strength], where);
        out.push_back(c);
    }
    return out;
}

// "frame,bar,evidence,hits,checked,switches,s1..s6|e0,e1,..." a cycle (tracker_harness.cpp, nudgeDump).
std::vector<nudge::Lock> readLocks(const std::string& path) {
    std::vector<nudge::Lock> out;
    size_t n = 0;
    for (const std::string& line : plc::readLines(path)) {
        const std::string where = path + ":" + std::to_string(++n);
        const size_t bar = line.find('|');
        const std::vector<std::string> v = split(line.substr(0, bar));
        if (bar == std::string::npos || v.size() != 6 + nudge::SIGNALS) throw std::runtime_error(where + ": not a cycle: " + line);
        nudge::Lock l;
        l.frame = static_cast<long long>(number(v[0], where));
        l.bar = number(v[1], where);
        l.evidence = number(v[2], where);
        l.hits = static_cast<int>(number(v[3], where));
        l.checked = static_cast<int>(number(v[4], where));
        for (size_t i = 0; i < nudge::SIGNALS; i++)
            if (v[6 + i] != "nan" && v[6 + i] != "-nan") l.signals[i] = (number(v[6 + i], where), v[6 + i]);
        if (bar + 1 < line.size())
            for (const std::string& e : split(line.substr(bar + 1))) l.estimate.push_back(number(e, where));
        out.push_back(l);
    }
    return out;
}

std::vector<double> readDrums(const std::string& path) {
    const blinky_scoring::json::Value v = blinky_scoring::json::parse_file(path);
    const blinky_scoring::json::Value* o = v.is_object() ? v.find("onsets") : nullptr;
    if (!o || !o->is_array()) throw std::runtime_error(path + ": no onsets");
    std::vector<double> out;
    for (const auto& e : o->as_array()) {
        const auto *t = e.find("time"), *k = e.find("type");
        if (!t || !k) throw std::runtime_error(path + ": an onset without a time or a type");
        const std::string kind = k->as_string();
        if (kind == "kick" || kind == "snare") out.push_back(t->as_number());
        else if (kind != "hihat") throw std::runtime_error(path + ": an onset of type " + kind);
    }
    return out;
}

int run(int argc, char** argv) {
    std::map<std::string, std::string> a;
    const std::vector<std::string> names{"record", "variant", "lock", "candidates", "labels", "mix",
                                         "stem",   "seconds", "song", "firmware",   "config", "out"};
    for (int i = 1; i < argc; i++) {
        const std::string s = argv[i];
        const size_t eq = s.find('=');
        if (s.compare(0, 2, "--") != 0 || eq == std::string::npos ||
            std::find(names.begin(), names.end(), s.substr(2, eq - 2)) == names.end())
            throw std::runtime_error("unknown argument " + s);
        a[s.substr(2, eq - 2)] = s.substr(eq + 1);
    }
    for (const auto& n : names)
        if (a[n].empty()) throw std::runtime_error("--" + n + " is needed");
    const auto locks = readLocks(a["lock"]);
    const auto rows = nudge::rows(plc::readRecords(a["record"], static_cast<int>(number(a["variant"], "--variant"))), locks,
                                  readCandidates(a["candidates"]), readDrums(a["labels"]), readDrums(a["mix"]), readDrums(a["stem"]),
                                  plc::KICK_EVENT_S, number(a["seconds"], "--seconds") * plc::FRAMES_PER_S);
    if (rows.empty()) throw std::runtime_error("no rows");
    FILE* f = std::fopen(a["out"].c_str(), "w");
    if (!f) throw std::runtime_error("cannot write " + a["out"]);
    std::fprintf(f, "# song=%s firmware=%s config=%s\n", a["song"].c_str(), a["firmware"].c_str(), a["config"].c_str());
    std::fprintf(f, "cycle,report,place,places,at,width,period,lock,changed,steady,estimate,predicted,fold,"
                    "evidence,hits,checked,support,agree,agreelock,reppred,peakiness,trust,answer,label");
    for (int k = 1; k <= nudge::BACK; k++) std::fprintf(f, ",p%d,off%d,low%d,str%d", k, k, k, k);
    std::fputc('\n', f);
    long long yes = 0, no = 0, out = 0;
    size_t c = 0;
    for (const auto& r : rows) {
        while (locks[c].frame != r.report) c++;   // rows and locks are both in the cycles' order
        const nudge::Lock& l = locks[c];
        std::fprintf(f, "%lld,%lld,%d,%d,%.3f,%.4f,%.3f,%d,%d,%d,%.5g,%d,%d,%.5g,%d,%d", r.cycle, r.report, r.place, r.places,
                     r.at, r.width, r.period, r.lock, r.changed, r.steady, r.estimate, r.predicted, r.foldPredicted, l.evidence,
                     l.hits, l.checked);
        for (const auto& v : l.signals) std::fprintf(f, ",%s", v.c_str());
        std::fprintf(f, ",%d,%d", r.answer, r.label);
        for (const auto& b : r.back) std::fprintf(f, ",%.5g,%.3g,%.4g,%.4g", b.p, b.offset, b.low, b.strength);
        std::fputc('\n', f);
        (r.answer > 0 ? yes : r.answer == 0 ? no : out)++;
    }
    if (std::ferror(f) | std::fclose(f)) throw std::runtime_error("writing " + a["out"] + " failed");
    std::printf("%s: %zu rows, %lld with a drum, %lld without, %lld left out\n", a["song"].c_str(), rows.size(), yes, no, out);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nudge_data: %s\n", e.what());
        return 1;
    }
}
