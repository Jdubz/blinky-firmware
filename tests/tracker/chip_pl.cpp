// The pattern lock on the box's chips (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.27 and 5.3; "real chips measure success"):
// every downloaded unit bundle of one or more box jobs (blinky_time's chip-pl-<job> releases, *.json.gz, or *.json)
// scored per chip from its cycle records by the corpus's C++ scorer, then the paired comparison plan 5.3's rule reads.
// A study, not a CI gate. The rules (the clocks, the cycles, the checks, the span) are tests/tracker/chip_pl.h's.
//
// Per unit and chip: its row (the variant and, for K_mem, its bias), run, lag (measured, or * searched), the records,
// those lost and the anchors their span skipped, the frame clock's fit, and PL at h = 1 on the exact rot-16ths chance
// level for the signal (both readings) and the chip's fold (reading f), with F and the chance level's method.
//
// --compare A B (repeatable; a row is K_gate, K_mem:b7, ...): per chip, A minus B over the tracks both scored, each
// track the mean over its runs of the signal's PL_f; the mean, the paired bootstrap 95% CI (10 000 resamples, seeded),
// the tracks won and lost and the exact two-sided sign-flip p (tests/tracker/study_stats.h, pl_study's).
//
// Exit 2 (no table) on a malformed bundle, a unit seen twice, a track without a complete review, or bad arguments;
// exit 1 (the table and comparisons printed) when any run failed its checks, a playback failed, or a comparison is
// unpaired (a track scored for one row and not the other) or empty.
//
//   g++ -std=c++17 -O2 -pthread -I<corpus>/cpp -Iblinky-things -Itests/tracker tests/tracker/chip_pl.cpp -o build/chip_pl
//   build/chip_pl [--corpus corpus/edm] [--compare K_mem:b7 K_gate ...] [--jobs N] [--json out.json] DIR [DIR ...]

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "chip_pl.h"

namespace {

namespace fs = std::filesystem;
namespace bs = blinky_scoring;
using bs::json::Value;

bool endsWith(const std::string& s, const std::string& e) {
    return s.size() >= e.size() && s.compare(s.size() - e.size(), std::string::npos, e) == 0;
}

struct Result {
    cpl::Unit unit;
    std::vector<cpl::ChipScore> chips;
};

struct Args {
    std::string corpus = "corpus/edm", json;
    std::vector<std::string> dirs;
    std::vector<std::pair<cpl::Row, cpl::Row>> compare;
    unsigned jobs = 0;
};

int usage(const char* a0) {
    std::fprintf(stderr,
                 "usage: %s [--corpus DIR] [--compare ROW ROW ...] [--jobs N] [--json PATH] DIR [DIR ...]\n"
                 "  a ROW is a variant (K, K_freeze, K_hold, K_snare, K_soft, K_gate) or K_mem:bN (N 0..16)\n",
                 a0);
    return 2;
}

std::string lagCell(const cpl::ChipScore& c) {
    char b[32];
    std::snprintf(b, sizeof b, "%.1f%s", 1000 * c.lag.s, c.lag.source == "measured" ? "" : "*");
    return b;
}

Value scoreJson(const bs::RunScore& r) { return r.as_dict(false); }

}  // namespace

int main(int argc, char** argv) {
    Args a;
    try {
        for (int i = 1; i < argc; i++) {
            const std::string k = argv[i];
            auto val = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error(k + " needs a value");
                return argv[++i];
            };
            if (k == "--corpus") a.corpus = val();
            else if (k == "--json") a.json = val();
            else if (k == "--jobs") a.jobs = static_cast<unsigned>(std::max(1, std::stoi(val())));
            else if (k == "--compare") {
                const cpl::Row x = cpl::parseRow(val()), y = cpl::parseRow(val());
                if (x == y) throw std::runtime_error("--compare of a row against itself");
                a.compare.push_back({x, y});
            } else if (k.rfind("--", 0) == 0) return usage(argv[0]);
            else a.dirs.push_back(k);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return usage(argv[0]);
    }
    if (a.dirs.empty()) return usage(argv[0]);
    if (a.jobs == 0) a.jobs = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));

    std::vector<fs::path> files;
    for (const auto& d : a.dirs) {
        if (!fs::is_directory(d)) {
            std::fprintf(stderr, "%s: not a directory\n", d.c_str());
            return 2;
        }
        std::vector<fs::path> here;
        for (const auto& e : fs::directory_iterator(d)) {
            const std::string n = e.path().filename().string();
            if (e.is_regular_file() && (endsWith(n, ".json.gz") || endsWith(n, ".json"))) here.push_back(e.path());
        }
        std::sort(here.begin(), here.end());
        files.insert(files.end(), here.begin(), here.end());
    }
    if (files.empty()) {
        std::fprintf(stderr, "no bundles (*.json.gz, *.json) under %s\n", a.dirs.front().c_str());
        return 2;
    }

    // ---- score every bundle (--jobs at a time; the truth loaded once per track) ----
    std::vector<Result> results(files.size());
    std::map<std::string, std::pair<double, std::shared_ptr<bs::Truth>>> truths;
    std::mutex truthMu;
    std::atomic<size_t> next{0};
    std::string fatal;
    std::mutex fatalMu;
    auto work = [&]() {
        for (;;) {
            const size_t i = next++;
            if (i >= files.size()) return;
            {
                std::lock_guard<std::mutex> g(fatalMu);
                if (!fatal.empty()) return;
            }
            try {
                const std::string name = files[i].filename().string();
                const std::string raw =
                    endsWith(name, ".gz") ? cpl::gunzip(files[i].string()) : bs::json::read_file(files[i]);
                Value b;
                try {
                    b = bs::json::parse(raw);
                } catch (const std::exception& e) {
                    throw std::runtime_error(name + ": not JSON (" + e.what() + ")");
                }
                Result r;
                r.unit = cpl::parseUnit(b, name);
                if (!r.unit.failed) {
                    std::shared_ptr<bs::Truth> t;
                    {
                        std::lock_guard<std::mutex> g(truthMu);
                        auto it = truths.find(r.unit.track);
                        if (it == truths.end()) {
                            t = std::make_shared<bs::Truth>(bs::load_truth(a.corpus, r.unit.track, r.unit.trackS));
                            truths[r.unit.track] = {r.unit.trackS, t};
                        } else {
                            if (std::fabs(it->second.first - r.unit.trackS) > 1e-6)
                                throw std::runtime_error(name + ": track_s " + bs::json::repr(r.unit.trackS) +
                                                         " against another bundle's " +
                                                         bs::json::repr(it->second.first) + " for " + r.unit.track);
                            t = it->second.second;
                        }
                    }
                    const Value& chips = b.at("chips");
                    for (size_t k = 0; k < chips.size(); k++)
                        r.chips.push_back(cpl::scoreChip(r.unit, chips.keys()[k], chips.values()[k], *t));
                }
                results[i] = std::move(r);
            } catch (const std::exception& e) {
                std::lock_guard<std::mutex> g(fatalMu);
                if (fatal.empty()) fatal = e.what();
            }
        }
    };
    std::vector<std::thread> pool;
    for (unsigned j = 0; j < std::min<size_t>(a.jobs, files.size()); j++) pool.emplace_back(work);
    for (auto& t : pool) t.join();
    if (!fatal.empty()) {
        std::fprintf(stderr, "chip_pl: %s\n", fatal.c_str());
        return 2;
    }
    // a unit seen twice (the same file downloaded under two names, or two jobs' bundles mixed up)
    {
        std::set<std::tuple<std::string, std::string, cpl::Row, int>> seen;
        for (const auto& r : results)
            if (!seen.insert({r.unit.job, r.unit.track, r.unit.row, r.unit.run}).second) {
                std::fprintf(stderr, "chip_pl: %s: job %s %s %s run %d seen twice\n", r.unit.file.c_str(),
                             r.unit.job.c_str(), r.unit.track.c_str(), r.unit.row.name().c_str(), r.unit.run);
                return 2;
            }
    }

    // ---- the table ----
    int errors = 0;
    std::set<std::string> jobs, versions;
    for (const auto& r : results) {
        jobs.insert(r.unit.job);
        versions.insert(r.unit.version);
    }
    std::printf("CHIP PATTERN LOCK: %zu bundles, jobs", results.size());
    for (const auto& j : jobs) std::printf(" %s", j.c_str());
    std::printf(", firmware");
    for (const auto& v : versions) std::printf(" %s", v.c_str());
    std::printf("\nPL at h = 1 on the exact rot-16ths chance level, from %.0f s after each run's start to the end of what "
                "the chip heard; lag ms (* the box scorer's searched lag, no measured audio start)\n\n",
                cpl::WARMUP_S);
    std::printf("%-28s %-9s %-10s %3s %8s %5s %4s %4s %6s %7s %7s %7s %7s %7s %s\n", "track", "chip", "row", "run", "lag",
                "recs", "lost", "skip", "clk ms", "ppm", "PL_f", "PL_u", "fold f", "F_f", "null");
    std::vector<cpl::Scored> scored;
    for (const auto& r : results) {
        const auto& u = r.unit;
        if (u.failed) {
            errors++;
            std::printf("%-28s %-9s %-10s %3d FAILED PLAYBACK: %s (%s)\n", u.track.c_str(), "-", u.row.name().c_str(),
                        u.run, u.failedWhy.c_str(), u.file.c_str());
            continue;
        }
        for (const auto& c : r.chips) {
            if (c.error) {
                errors++;
                std::printf("%-28s %-9s %-10s %3d ERROR: %s (%s)\n", u.track.c_str(), c.chip.c_str(),
                            u.row.name().c_str(), u.run, c.error->c_str(), u.file.c_str());
                continue;
            }
            std::printf("%-28s %-9s %-10s %3d %8s %5lld %4lld %4lld %6.2f %7.1f %7s %7s %7s %7s %s\n", u.track.c_str(),
                        c.chip.c_str(), u.row.name().c_str(), u.run, lagCell(c).c_str(), c.records, c.lost,
                        c.anchorsSkipped, 1000 * c.clock.res, 1e6 * c.clock.c1, pls::f3(c.sig.PL[0]).c_str(),
                        pls::f3(c.sig.PL[1]).c_str(), pls::f3(c.fold.PL[0]).c_str(), pls::u3(c.sig.F[0]).c_str(),
                        c.sig.null.c_str());
            scored.push_back({c.chip, u.track, u.row, u.run, c.sig.PL[0], c.sig.PL[1]});
        }
    }

    // ---- the comparisons ----
    std::set<std::string> chips;
    for (const auto& s : scored) chips.insert(s.chip);
    Value cmpJson = Value::array();
    for (const auto& [A, B] : a.compare) {
        std::printf("\nCOMPARE  %s - %s, the signal's PL_f per track (the mean over its runs)\n", A.name().c_str(),
                    B.name().c_str());
        for (const cpl::Row& r : {A, B})
            if (std::none_of(scored.begin(), scored.end(), [&](const cpl::Scored& x) { return x.row == r; })) {
                errors++;
                std::printf("  NO RUN of %s scored in these bundles\n", r.name().c_str());
            }
        for (const auto& chip : chips) {
            const cpl::Comparison c = cpl::compare(scored, chip, A, B);
            std::printf("  %s\n", chip.c_str());
            for (size_t i = 0; i < c.tracks.size(); i++)
                std::printf("    %-30s %s (%d) %s (%d)  d %s\n", c.tracks[i].c_str(), pls::f3(c.a[i]).c_str(),
                            c.runsA[i], pls::f3(c.b[i]).c_str(), c.runsB[i], pls::f3(c.a[i] - c.b[i]).c_str());
            for (const auto& t : c.onlyA) std::printf("    %-30s UNPAIRED: only %s\n", t.c_str(), A.name().c_str());
            for (const auto& t : c.onlyB) std::printf("    %-30s UNPAIRED: only %s\n", t.c_str(), B.name().c_str());
            if (c.tracks.empty()) {
                errors++;
                std::printf("    NO TRACK scored for both rows\n");
            } else {
                std::printf("    %s %s - %s: %s\n", chip.c_str(), A.name().c_str(), B.name().c_str(),
                            pls::summaryLine(c.f).c_str());
            }
            errors += static_cast<int>(c.onlyA.size() + c.onlyB.size());
            Value o = Value::object();
            o.set("a", Value(A.name()));
            o.set("b", Value(B.name()));
            o.set("chip", Value(chip));
            o.set("pl_f", pls::summaryJson(c.f));
            Value per = Value::object();
            for (size_t i = 0; i < c.tracks.size(); i++)
                per.set(c.tracks[i], Value::array({pls::num(c.a[i]), pls::num(c.b[i]), Value::integer(c.runsA[i]),
                                                   Value::integer(c.runsB[i])}));
            o.set("per_track_a_b_runs", per);
            Value ua = Value::array(), ub = Value::array();
            for (const auto& t : c.onlyA) ua.push_back(Value(t));
            for (const auto& t : c.onlyB) ub.push_back(Value(t));
            o.set("only_a", ua);
            o.set("only_b", ub);
            cmpJson.push_back(o);
        }
    }

    if (!a.json.empty()) {
        Value out = Value::object();
        Value units = Value::array();
        for (const auto& r : results) {
            const auto& u = r.unit;
            Value o = Value::object();
            o.set("file", Value(u.file));
            o.set("job", Value(u.job));
            o.set("version", Value(u.version));
            o.set("track", Value(u.track));
            o.set("row", Value(u.row.name()));
            o.set("run", Value::integer(u.run));
            if (u.failed) o.set("failed", Value(u.failedWhy));
            Value cj = Value::object();
            for (const auto& c : r.chips) {
                Value x = Value::object();
                if (c.error) x.set("error", Value(*c.error));
                x.set("lag_s", pls::num(c.lag.s, 6));
                x.set("lag_source", Value(c.lag.source));
                x.set("records", Value::integer(c.records));
                x.set("records_lost", Value::integer(c.lost));
                x.set("lost_s", pls::num(c.lostS, 3));
                x.set("anchors_skipped", Value::integer(c.anchorsSkipped));
                x.set("clock_ms", pls::num(1000 * c.clock.res, 2));
                x.set("clock_ppm", pls::num(1e6 * c.clock.c1, 1));
                if (!c.error) {
                    x.set("sig_h1", scoreJson(c.sig));
                    x.set("fold_h1", scoreJson(c.fold));
                }
                cj.set(c.chip, x);
            }
            o.set("chips", cj);
            units.push_back(o);
        }
        out.set("units", units);
        out.set("compare", cmpJson);
        out.set("errors", Value::integer(errors));
        FILE* f = std::fopen(a.json.c_str(), "w");
        if (!f) {
            std::fprintf(stderr, "can't write %s\n", a.json.c_str());
            return 2;
        }
        const std::string s = bs::json::dump(out) + "\n";
        std::fwrite(s.data(), 1, s.size(), f);
        std::fclose(f);
    }
    if (errors) {
        std::printf("\n%d ERROR(S): failed runs, failed playbacks or unpaired tracks (listed above)\n", errors);
        return 1;
    }
    return 0;
}
