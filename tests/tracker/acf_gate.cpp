// Tempo decisions: the incremental, spread ACF against the old batch ACF on edm/ (a CI gate, C++: CLAUDE.md, "C++
// Only for Audio Logic and Studies").
//
// The firmware computes each tempo decision from exact incremental ACF tables (blinky-things/audio/SlidingAcf.h)
// and spreads it over one acfPeriodMs cycle. The harness's --acf-trace recomputes every decision with the old batch
// code (tests/tracker/acf_reference.h) on the same snapshot and logs both. This runs it over the corpus at the
// device's level and reports, per track and overall:
//
//   decisions            decisions compared
//   identical            share whose valid/period/mult/src (the integer choices) are the same
//   dPeriodF             max |periodF difference|, frames
//   dPhase               max circular |phase target difference| at the snapshot
//   dAccent              max |accent bin difference|
//   dStrength            max |strength difference| (reported, not gated)
//   lag                  frames between the snapshot and the applied decision
//
// and lists every decision whose integer choice differs. Fails (exit 1) if any integer choice differs or a
// continuous value is off by more than --max-period-f / --max-phase: the decisions must be the old ones. Also fails
// if there is no track, or a track traces no valid decision (the trace hook unwired, or a tracker that never
// decides): nothing compared is not a pass.
//
//   g++ -std=c++17 -O2 -pthread tests/tracker/acf_gate.cpp -o build/acf_gate
//   build/acf_gate --harness build/tracker_harness [--tracks a b ...] [--jobs N] [--ffmpeg PATH]
//
// Tracks run --jobs at a time (default: the CPU count); output in corpus order.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "gate_io.h"

namespace {

namespace fs = std::filesystem;

constexpr double DEVICE_LEVEL_DB = -50.0;   // the device's mic level, as the corpus gate plays it (#280)
const char* const INTS[] = {"valid", "period", "mult", "src"};
const char* const SUFFIX = ".onsets_consensus.json";

struct Args {
    std::string harness, ffmpeg, corpus = "corpus/edm";
    std::vector<std::string> tracks;
    double fps = 60.0, levelDb = DEVICE_LEVEL_DB, maxPeriodF = 1e-3, maxPhase = 1e-4;
    bool longCycle = false;   // the harness with --long-cycle=on (plan 5.3n)
    unsigned jobs = std::max(1u, std::thread::hardware_concurrency());
};

struct Result {
    std::string error;    // the run failed (decode, harness or trace)
    bool traced = false;  // at least one valid decision
    size_t n = 0, same = 0;
    double dpf = 0, dph = 0, dacc = 0, dstr = 0;
    std::set<long> lag;
    std::vector<std::string> diffs;
};

Result traceTrack(const std::string& stem, const Args& a, const std::string& ffmpeg, const std::string& tmpRoot) {
    Result r;
    const std::string dir = tmpRoot + "/" + stem;
    fs::create_directories(dir);
    try {
        const std::string pcm = dir + "/in.pcm", trace = dir + "/acf.csv";
        gate::decodeTrack(ffmpeg, a.corpus + "/" + stem + ".mp3", pcm, a.levelDb);
        char fps[32];
        std::snprintf(fps, sizeof fps, "%g", a.fps);
        std::vector<std::string> argv{a.harness, pcm, dir + "/out.csv", fps, "0.25", "1", "--acf-trace=" + trace};
        if (a.longCycle) argv.push_back("--long-cycle=on");
        const gate::Run h = gate::run(argv, dir + "/harness");
        if (h.exitCode != 0) {
            r.error = "harness exit " + std::to_string(h.exitCode) + ": " + h.err.substr(0, 2000);
            return r;
        }
        const gate::Csv d = gate::readCsv(trace);
        const auto& nv = d["new_valid"];
        r.n = d.rows;
        if (std::count(nv.begin(), nv.end(), 1.0) == 0) return r;
        r.traced = true;
        for (size_t i = 0; i < d.rows; i++) {
            bool same = true;
            for (const char* k : INTS) same &= d[std::string("new_") + k][i] == d[std::string("ref_") + k][i];
            r.dstr = std::max(r.dstr, std::fabs(d["new_strength"][i] - d["ref_strength"][i]));
            r.lag.insert(std::lround(d["apply_frame"][i] - d["snap_frame"][i]));
            if (!same) {
                char b[300];
                std::snprintf(b, sizeof b,
                              "  %s frame %ld: new period %ld x%ld src %ld (strength %.6f) vs old %ld x%ld src %ld "
                              "(%.6f)",
                              stem.c_str(), std::lround(d["snap_frame"][i]), std::lround(d["new_period"][i]),
                              std::lround(d["new_mult"][i]), std::lround(d["new_src"][i]), d["new_strength"][i],
                              std::lround(d["ref_period"][i]), std::lround(d["ref_mult"][i]),
                              std::lround(d["ref_src"][i]), d["ref_strength"][i]);
                r.diffs.push_back(b);
                continue;
            }
            r.same++;
            if (nv[i] != 1.0) continue;
            const double ph = std::fabs(d["new_phase"][i] - d["ref_phase"][i]);
            r.dpf = std::max(r.dpf, std::fabs(d["new_period_f"][i] - d["ref_period_f"][i]));
            r.dph = std::max(r.dph, std::min(ph, 1.0 - ph));
            r.dacc = std::max(r.dacc, std::fabs(d["new_accent"][i] - d["ref_accent"][i]));
            // A NaN anywhere fails: std::max(x, NaN) keeps x, so check it explicitly.
            for (const char* k : {"period_f", "phase", "accent"})
                if (!std::isfinite(d[std::string("new_") + k][i]) || !std::isfinite(d[std::string("ref_") + k][i]))
                    r.diffs.push_back("  " + stem + " frame " + std::to_string(std::lround(d["snap_frame"][i])) +
                                      ": non-finite " + k);
        }
    } catch (const std::exception& e) {
        r.error = e.what();
    }
    fs::remove_all(dir);
    return r;
}

int usage(const char* argv0) {
    std::fprintf(stderr,
                 "usage: %s --harness PATH [--tracks STEM ...] [--fps F] [--ffmpeg PATH] [--level-db DB] "
                 "[--jobs N] [--max-period-f F] [--max-phase F] [--corpus DIR] [--long-cycle]\n",
                 argv0);
    return 2;
}

}  // namespace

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
            else if (k == "--long-cycle") a.longCycle = true;
            else if (k == "--fps") a.fps = std::stod(val());
            else if (k == "--level-db") a.levelDb = std::stod(val());
            else if (k == "--max-period-f") a.maxPeriodF = std::stod(val());
            else if (k == "--max-phase") a.maxPhase = std::stod(val());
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

    std::string ffmpeg;
    try {
        ffmpeg = gate::findFfmpeg(a.ffmpeg);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 2;
    }
    std::vector<std::string> stems = a.tracks;
    if (stems.empty() && fs::is_directory(a.corpus))
        for (const auto& e : fs::directory_iterator(a.corpus)) {
            const std::string n = e.path().filename().string();
            if (n.size() > std::strlen(SUFFIX) && n.compare(n.size() - std::strlen(SUFFIX), std::string::npos, SUFFIX) == 0)
                stems.push_back(n.substr(0, n.size() - std::strlen(SUFFIX)));
        }
    std::sort(stems.begin(), stems.end());

    char tmpl[] = "/tmp/acf_gate.XXXXXX";
    if (!mkdtemp(tmpl)) {
        std::perror("mkdtemp");
        return 2;
    }
    std::vector<Result> results(stems.size());
    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < std::min<size_t>(a.jobs, stems.size()); t++)
        pool.emplace_back([&] {
            for (size_t i; (i = next++) < stems.size();) results[i] = traceTrack(stems[i], a, ffmpeg, tmpl);
        });
    for (auto& t : pool) t.join();
    fs::remove_all(tmpl);

    std::printf("%-32s %9s %9s %9s %9s %9s %9s %5s\n", "track", "decisions", "identical", "dPeriodF", "dPhase",
                "dAccent", "dStrength", "lag");
    size_t n = 0, same = 0;
    double dpf = 0, dph = 0, dacc = 0, dstr = 0;
    std::set<long> lags;
    std::vector<std::string> diffs, empty, errors;
    auto join = [](const std::set<long>& s) {
        std::string o;
        for (long v : s) o += (o.empty() ? "" : "/") + std::to_string(v);
        return o;
    };
    for (size_t i = 0; i < stems.size(); i++) {
        const Result& r = results[i];
        if (!r.error.empty()) {
            errors.push_back(stems[i] + ": " + r.error);
            std::printf("%-32s ERROR %s\n", stems[i].c_str(), r.error.c_str());
            continue;
        }
        if (!r.traced) {
            empty.push_back(stems[i]);
            std::printf("%-32s no valid decision traced\n", stems[i].c_str());
            continue;
        }
        lags.insert(r.lag.begin(), r.lag.end());
        std::printf("%-32s %9zu %9.4f %9.2e %9.2e %9.2e %9.2e %5s\n", stems[i].c_str(), r.n,
                    static_cast<double>(r.same) / r.n, r.dpf, r.dph, r.dacc, r.dstr, join(r.lag).c_str());
        diffs.insert(diffs.end(), r.diffs.begin(), r.diffs.end());
        n += r.n;
        same += r.same;
        dpf = std::max(dpf, r.dpf);
        dph = std::max(dph, r.dph);
        dacc = std::max(dacc, r.dacc);
        dstr = std::max(dstr, r.dstr);
    }
    std::printf("\nALL: %zu decisions, %zu identical (%.5f); max dPeriodF %.2e frames, max dPhase %.2e, max dAccent "
                "%.2e, max dStrength %.2e; applied %s frames after the snapshot\n",
                n, same, static_cast<double>(same) / std::max<size_t>(n, 1), dpf, dph, dacc, dstr, join(lags).c_str());
    if (!diffs.empty()) {
        std::printf("Decisions whose integer choice differs (or that aren't finite):\n");
        for (const auto& d : diffs) std::printf("%s\n", d.c_str());
    }
    if (stems.empty()) std::printf("[GATE FAIL] no tracks in %s\n", a.corpus.c_str());
    if (!errors.empty()) std::printf("[GATE FAIL] %zu track(s) failed to run\n", errors.size());
    if (!empty.empty()) {
        std::string s;
        for (const auto& e : empty) s += (s.empty() ? "" : ", ") + e;
        std::printf("[GATE FAIL] no valid tempo decision traced on: %s (is the harness's --acf-trace hook wired?)\n",
                    s.c_str());
    }
    const bool failed = !diffs.empty() || stems.empty() || !errors.empty() || !empty.empty() ||
                        !(dpf <= a.maxPeriodF) || !(dph <= a.maxPhase);
    if (failed) std::printf("[GATE FAIL] the spread, table-driven decisions must equal the old batch decisions\n");
    return failed ? 1 : 0;
}
