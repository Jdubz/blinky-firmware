// Part C's Design 2 (docs/COUPLED_RHYTHM_PLAN_2026_12.md, "Part C, Design 2"): the hit score's refit, nested and held
// out by track, and the generated header it writes (blinky-things/audio/SnareWeightsRefit.h). A study, not a CI gate
// (CLAUDE.md, "C++ Only for Audio Logic and Studies"); the rules are hit_refit.h's, tested by test_hit_refit.cpp.
//
// Fit (one chip configuration's audio):
//   build/hit_refit --harness build/tracker_harness --corpus corpus/edm --out DIR [--jobs N] [--ffmpeg PATH]
//     [--tracks a b ...] [--pcm-dir DIR --chip PLATFORM] [--level-db -50]
// Per complete review: the audio (clean: the mp3 at the device's level, -50 dB; --pcm-dir: the chip's recording,
// <stem>-<platform>.wav with its JSON (the capture's names), the clocks as pcm_replay.h's), then per floor of hit_refit.h's FLOORS one harness run
// (60 fps, loop jitter 0.25, seed 1) with --soft-recall=on and the shipped hit weights at that floor (--hit-refit), its
// --refit-dump read: every scored candidate's columns, pumping terms and shipped p. Truth as hit_refit.h's, at the lag
// score_drums measures on the floor-1 candidates. Then, as hit_refit.h states them:
//   A  floor 1, no pumping: the held-out refit against the shipped weights, on today's candidates
//   B  floor 1: with the pumping terms against without (held out both), and pumping's rule
//   C  the floors chosen inside (pumping as B decided): the held-out refit against the shipped weights on those
//      candidates; soft F per track, refit at its floor against shipped at floor 1 (today)
//   D  the final model: the same choice and fit over every track
// Writes DIR/report.json (every number above, the final model), DIR/folds/<stem>.txt (C's held-out models, the
// harness's --hit-refit files: each track's screen run reads the model fitted without it) and DIR/final.txt.
//
// The committed weights and the header:
//   build/hit_refit --merge NRF_REPORT S3_REPORT --source "TEXT" > tests/tracker/hit_refit_weights.json
//   (or --bootstrap: the shipped hit score at floor 1 without pumping, the refit before any fit: softrecall then equals off)
//   build/hit_refit --emit-header tests/tracker/hit_refit_weights.json > blinky-things/audio/SnareWeightsRefit.h
//   build/hit_refit --check-header tests/tracker/hit_refit_weights.json blinky-things/audio/SnareWeightsRefit.h
// (--check-header exits 1 unless the header is the one the JSON gives, byte for byte.)
//
//   g++ -std=c++17 -O2 -pthread -DARDUINO_ARCH_NRF52 -I<corpus>/cpp -Iblinky-things -Itests/tracker
//     tests/tracker/hit_refit.cpp -o build/hit_refit

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "audio/SnareScore.h"
#include "blinky_scoring/drum_scoring.h"
#include "blinky_scoring/labels.h"
#include "gate_io.h"
#include "hit_refit.h"
#include "pcm_replay.h"

namespace {

namespace fs = std::filesystem;
namespace bs = blinky_scoring;
using bs::json::Value;
using Cfg = SnareCfgNrf;   // the configuration both chips run (SnareWeights.h: the ESP32-S3's is the same variant)

constexpr const char* FPS = "60";
constexpr const char* JITTER = "0.25";
constexpr const char* LOOP_SEED = "1";
const char* const SUFFIX = ".onsets_consensus.json";

struct Args {
    std::string harness, corpus = "corpus/edm", out, ffmpeg, pcmDir, chip;
    std::vector<std::string> tracks;
    unsigned jobs = std::max(1u, std::thread::hardware_concurrency());
    double levelDb = -50.0;
};

std::vector<std::string> completeReviews(const std::string& corpus) {
    const fs::path dir = fs::path(corpus) / bs::HUMAN_DIR;
    if (!fs::is_directory(dir)) throw std::runtime_error("no human reviews at " + dir.string());
    const std::string suffix = ".drums.json";
    std::vector<std::string> out;
    for (const auto& e : fs::directory_iterator(dir)) {
        const std::string n = e.path().filename().string();
        if (n.size() <= suffix.size() || n.compare(n.size() - suffix.size(), std::string::npos, suffix) != 0) continue;
        const Value v = bs::json::parse_file(e.path());
        const Value* c = v.is_object() ? v.find("complete") : nullptr;
        if (c && c->is_bool() && c->as_bool()) out.push_back(n.substr(0, n.size() - suffix.size()));
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<std::string> parallelFor(size_t n, unsigned jobs, const std::function<void(size_t)>& fn) {
    std::vector<std::string> errors;
    std::mutex mu;
    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < std::min<size_t>(jobs, n); t++)
        pool.emplace_back([&] {
            for (size_t i; (i = next++) < n;) {
                try {
                    fn(i);
                } catch (const std::exception& e) {
                    std::lock_guard<std::mutex> g(mu);
                    errors.push_back(e.what());
                }
            }
        });
    for (auto& t : pool) t.join();
    std::sort(errors.begin(), errors.end());
    return errors;
}

// The shipped hit score as a model (SnareWeights.h's target configuration), at floor f: the harness's identity refit.
hrf::Model shipped(double f) {
    hrf::Model m;
    m.floor = f;
    m.bias = Cfg::HIT_BIAS;
    m.w.assign(hrf::NBASE, 0.0);
    for (int j = 0; j < hrf::NRAW; j++) m.w[static_cast<size_t>(j)] = Cfg::hitWRaw(j);
    for (int j = 0; j < hrf::NZ; j++) m.w[static_cast<size_t>(hrf::NRAW + j)] = Cfg::hitWZ(j);
    return m;
}

// The dump's column of each of the model's 50 columns, in SnareWeights.h's order (raw by RAW_IDX, then z by Z_IDX).
struct Cols {
    int raw[hrf::NRAW], z[hrf::NZ];
    Cols() {
        int nr = 0, nz = 0;
        for (int f = 0; f < SnareFeat::COUNT; f++) {
            if (Cfg::rawIdx(f) >= 0) raw[Cfg::rawIdx(f)] = f, nr++;
            if (Cfg::zIdx(f) >= 0) z[Cfg::zIdx(f)] = f, nz++;
        }
        if (nr != hrf::NRAW || nz != hrf::NZ) throw std::runtime_error("the configuration's columns aren't 44 + 6");
    }
};

struct TrackRun {
    std::string stem, pcm;
    double shift = 0.0, durationS = 0.0, lagMs = NAN, seek = 0.0;
    pcmr::Delay delay;
    long long lost = 0;
    std::vector<std::vector<double>> decidedT;   // per floor: every decided candidate's time (track clock)
    hrf::Track data;
    std::vector<long long> decided, scored;
};

void prepare(TrackRun& t, const Args& a, const std::string& tmp) {
    const std::string dir = tmp + "/" + t.stem;
    fs::create_directories(dir);
    t.pcm = dir + "/in.pcm";
    const std::string mp3 = a.corpus + "/" + t.stem + ".mp3";
    if (a.pcmDir.empty()) {
        gate::decodeTrack(a.ffmpeg, mp3, t.pcm, a.levelDb);
        t.durationS = static_cast<double>(fs::file_size(t.pcm) / 2) / pcmr::RATE;
        return;
    }
    const pcmr::Recording r = pcmr::prepareRecording(a.ffmpeg, mp3, a.pcmDir + "/" + t.stem + "-" + a.chip, dir);
    t.durationS = r.durationS;
    t.lost = r.lost;
    t.delay = r.delay;
    t.seek = r.seekS;   // the shift once the chip's delays are resolved (resolveRig)
}

void runFloors(TrackRun& t, const Args& a, const std::string& tmp, const Cols& cols) {
    const std::string dir = tmp + "/" + t.stem;
    const bs::DrumLabels labels =
        bs::load_drum_labels(bs::drum_label_path(a.corpus, t.stem), fs::path(a.corpus) / (t.stem + SUFFIX));
    t.data.stem = t.stem;
    std::vector<std::vector<hrf::Cand>> cands(hrf::FLOORS.size());
    t.decidedT.assign(hrf::FLOORS.size(), {});
    for (size_t fi = 0; fi < hrf::FLOORS.size(); fi++) {
        const std::string refit = dir + "/floor" + std::to_string(fi) + ".txt", dump = dir + "/dump" + std::to_string(fi) + ".csv";
        {
            std::ofstream o(refit);
            o << hrf::refitFile(shipped(hrf::FLOORS[fi]));
        }
        const gate::Run h = gate::run({a.harness, t.pcm, dir + "/rows.csv", FPS, JITTER, LOOP_SEED, "--soft-recall=on",
                                       "--hit-refit=" + refit, "--refit-dump=" + dump},
                                      dir + "/h" + std::to_string(fi));
        if (h.exitCode != 0) throw std::runtime_error(t.stem + ": harness exit " + std::to_string(h.exitCode) + ": " + h.err.substr(0, 1500));
        const gate::Csv c = gate::readCsv(dump);
        const auto& sc = c["scored"];
        const auto& ts = c["t_s"];
        const auto& ph = c["phit"];
        const auto& refitCol = c["refit"];
        long long nScored = 0;
        for (size_t i = 0; i < c.rows; i++) {
            if (refitCol[i] != 1.0) throw std::runtime_error(t.stem + ": a candidate not on the refit path");
            t.decidedT[fi].push_back(ts[i] + t.shift);
            if (sc[i] != 1.0) continue;
            nScored++;
            hrf::Cand k;
            for (int j = 0; j < hrf::NRAW; j++) k.x[j] = static_cast<float>(c["x" + std::to_string(cols.raw[j])][i]);
            for (int j = 0; j < hrf::NZ; j++) k.x[hrf::NRAW + j] = static_cast<float>(c["z" + std::to_string(cols.z[j])][i]);
            k.pump[0] = static_cast<float>(c["duck"][i]);
            k.pump[1] = static_cast<float>(c["inforce"][i]);
            k.phit = ph[i];
            k.t = ts[i] + t.shift;
            cands[fi].push_back(k);
            for (float v : k.x)
                if (!std::isfinite(v)) throw std::runtime_error(t.stem + ": a non-finite feature");
        }
        t.decided.push_back(static_cast<long long>(c.rows));
        t.scored.push_back(nScored);
        fs::remove(dump);
        fs::remove(dir + "/rows.csv");
    }
    // the lag: score_drums' search on the floor-1 candidates (every decided one, time and its strength)
    const double end = t.shift + t.durationS;
    const bs::DrumLabels win = labels.window(t.shift, end);
    std::vector<bs::Detection> det1;
    for (double x : t.decidedT[0]) det1.push_back({x, 1.0});
    const bs::DrumScore d = bs::score_drums(det1, labels.window(0.0, end + 1.0), end + 1.0);
    if (!d.lag_ms || !std::isfinite(*d.lag_ms)) throw std::runtime_error(t.stem + ": no lag");
    t.lagMs = *d.lag_ms;
    t.data.hits = static_cast<long long>(bs::drum_hits(win.kicks, win.snares).size());
    for (size_t fi = 0; fi < hrf::FLOORS.size(); fi++) {
        // truth over the scored candidates (a restart's warm-up can fall mid-track: by each one's own time)
        std::vector<bs::Detection> det;
        for (const auto& c : cands[fi]) det.push_back({c.t, 1.0});
        const std::vector<bs::PickTruth> tr = bs::drum_pick_truth(det, labels.window(0.0, end + 1.0), t.lagMs);
        size_t k = 0;
        hrf::FloorSet fs_;
        for (auto& c : cands[fi]) {
            c.truth = tr[k] == bs::PICK_DRUM ? 1 : (tr[k] == bs::PICK_MINOR ? -1 : 0);
            k++;
            fs_.c.push_back(c);
        }
        t.data.f.push_back(std::move(fs_));
    }
}

Value pooledJson(const hrf::Pooled& p) {
    Value o = Value::object();
    o.set("a", pls::num(p.a, 4));
    o.set("b", pls::num(p.b, 4));
    o.set("a_ci", Value::array({pls::num(p.aLo, 4), pls::num(p.aHi, 4)}));
    o.set("d", pls::num(p.a - p.b, 4));
    o.set("d_ci", Value::array({pls::num(p.dLo, 4), pls::num(p.dHi, 4)}));
    o.set("within", Value::integer(p.within));
    o.set("within_of", Value::integer(p.withinOf));
    return o;
}
Value modelJson(const hrf::Model& m) {
    Value o = Value::object();
    auto f9 = [](double x) { return Value::number(std::stod(hrf::g9(x))); };   // the float, as its 9 digits
    o.set("floor", f9(m.floor));
    o.set("lambda", Value::number(m.lambda));
    o.set("pump", Value(m.pump));
    o.set("bias", f9(m.bias));
    Value w = Value::array();
    for (double x : m.w) w.push_back(f9(x));
    o.set("w", w);
    return o;
}
hrf::Model modelOf(const Value& v) {
    hrf::Model m;
    m.floor = v.at("floor").as_py_number();
    m.lambda = v.at("lambda").as_py_number();
    m.pump = v.at("pump").as_bool();
    m.bias = v.at("bias").as_py_number();
    for (const Value& x : v.at("w").as_array()) m.w.push_back(x.as_py_number());
    if (m.w.size() != static_cast<size_t>(hrf::ncols(m.pump))) throw std::runtime_error("a model with the wrong weight count");
    return m;
}
std::string line(const char* name, const hrf::Pooled& p) {
    char b[300];
    std::snprintf(b, sizeof b, "%-44s %.4f [%.4f, %.4f] vs %.4f: %+.4f [%+.4f, %+.4f], within-track %d/%d\n", name, p.a,
                  p.aLo, p.aHi, p.b, p.a - p.b, p.dLo, p.dHi, p.within, p.withinOf);
    return b;
}

int fitMain(const Args& a) {
    if (a.harness.empty() || a.out.empty()) throw std::runtime_error("--harness and --out are required");
    if (!a.pcmDir.empty() && a.chip.empty()) throw std::runtime_error("--pcm-dir needs --chip (the capture's platform name)");
    Args b = a;
    b.ffmpeg = gate::findFfmpeg(a.ffmpeg);
    const std::vector<std::string> stems = a.tracks.empty() ? completeReviews(a.corpus) : a.tracks;
    if (stems.size() < 3) throw std::runtime_error("fewer than 3 tracks");
    fs::create_directories(a.out + "/folds");
    const std::string tmp = a.out + "/tmp";
    fs::create_directories(tmp);
    const Cols cols;
    std::vector<TrackRun> runs(stems.size());
    for (size_t i = 0; i < stems.size(); i++) runs[i].stem = stems[i];
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::string> err = parallelFor(runs.size(), b.jobs, [&](size_t i) { prepare(runs[i], b, tmp); });
    if (err.empty() && !a.pcmDir.empty()) {   // one chip's delays resolved together (pcm_replay.h's resolveRig)
        std::vector<std::string> n;
        std::vector<pcmr::Delay> d;
        for (const auto& r : runs) n.push_back(r.stem), d.push_back(runs[n.size() - 1].delay);
        try {
            std::fprintf(stderr, "[hit_refit] the rig's delay: %.2f s (median of the clear ones)\n", pcmr::resolveRig(n, d));
        } catch (const std::exception& e) {
            err.push_back(e.what());
        }
        for (size_t i = 0; err.empty() && i < runs.size(); i++) {
            runs[i].delay = d[i];
            runs[i].shift = pcmr::shiftOf(runs[i].seek, d[i]);
        }
    }
    if (err.empty()) err = parallelFor(runs.size(), b.jobs, [&](size_t i) { runFloors(runs[i], b, tmp, cols); });
    if (!err.empty()) {
        for (const auto& e : err) std::fprintf(stderr, "ERROR %s\n", e.c_str());
        return 1;
    }
    std::fprintf(stderr, "[hit_refit] %zu tracks x %zu floors in %.0f s\n", runs.size(), hrf::FLOORS.size(),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    std::vector<hrf::Track> tr;
    for (auto& r : runs) tr.push_back(r.data);
    const std::vector<int> f1 = {0};
    std::vector<int> allF;
    for (size_t i = 0; i < hrf::FLOORS.size(); i++) allF.push_back(static_cast<int>(i));
    auto nestedPar = [&](const std::vector<int>& floors, bool pump) {
        std::vector<hrf::Fold> f(tr.size());
        const auto e = parallelFor(tr.size(), b.jobs, [&](size_t t) { f[t] = hrf::nestedFold(tr, floors, pump, static_cast<int>(t)); });
        if (!e.empty()) throw std::runtime_error(e.front());
        return f;
    };
    t0 = std::chrono::steady_clock::now();
    const std::vector<hrf::Fold> A = nestedPar(f1, false);
    const std::vector<hrf::Fold> Bp = nestedPar(f1, true);
    const hrf::Pooled pa = hrf::pooled(hrf::refitVsShipped(A).a, hrf::refitVsShipped(A).b, hrf::refitVsShipped(A).y);
    const hrf::Arms bArms = hrf::foldsVsFolds(Bp, A);
    const hrf::Pooled pb = hrf::pooled(bArms.a, bArms.b, bArms.y);
    const bool pump = hrf::keepPump(pb);
    const std::vector<hrf::Fold> C = nestedPar(allF, pump);
    const hrf::Arms cArms = hrf::refitVsShipped(C);
    const hrf::Pooled pc = hrf::pooled(cArms.a, cArms.b, cArms.y);
    const hrf::Model fin = hrf::fitFinal(tr, allF, pump);
    std::fprintf(stderr, "[hit_refit] nested fits in %.0f s\n",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    // ---- report ----
    const std::string src = a.pcmDir.empty() ? "clean audio at " + pls::f3(a.levelDb) + " dB" : "the " + a.chip + " recordings";
    std::printf("hit_refit (plan, Part C, Design 2): %zu complete reviews, %s, 60 fps; floors", tr.size(), src.c_str());
    for (double f : hrf::FLOORS) std::printf(" %g", f);
    std::printf("; lambdas");
    for (double l : hrf::LAMBDAS) std::printf(" %g", l);
    std::printf("\n\nper track: lag ms, shift s, candidates decided per floor, labelled hits, A's lambda, C's floor, soft F (C refit; shipped at C's floor; shipped at floor 1)\n");
    // shipped at floor 1 per track (today's soft F)
    std::vector<double> sfToday, sfC, sfCShip;
    for (size_t t = 0; t < tr.size(); t++) {
        const hrf::Scored s1 = hrf::score(tr[t], 0, shipped(1.0));
        sfToday.push_back(hrf::softF(s1.ship, s1.truth, tr[t].hits));
        sfC.push_back(C[t].softF);
        sfCShip.push_back(C[t].softFShip);
        std::printf("  %-28s %6.1f %7.3f ", runs[t].stem.c_str(), runs[t].lagMs, runs[t].shift);
        for (long long n : runs[t].decided) std::printf(" %5lld", n);
        std::printf("  %5lld  %6g  %.2f  %.3f %.3f %.3f", tr[t].hits, A[t].model.lambda, C[t].model.floor, C[t].softF,
                    C[t].softFShip, sfToday.back());
        if (!a.pcmDir.empty())
            std::printf("  delay %.2f s (peak %.2f, next %.2f%s) lost %lld", runs[t].delay.d, runs[t].delay.peak,
                        runs[t].delay.second, runs[t].delay.byRig ? ", by the rig" : "", runs[t].lost);
        std::printf("\n");
    }
    std::printf("\nheld-out AUROC, pooled [95%% by-track] against the other arm, within-track wins\n");
    std::printf("%s", line("A floor 1: refit (no pumping) vs shipped", pa).c_str());
    std::printf("%s", line("B floor 1: refit +pumping vs refit", pb).c_str());
    std::printf("  pumping %s (kept iff B's gain has its interval above 0)\n", pump ? "KEPT" : "NOT KEPT");
    std::printf("%s", line("C nested floor: refit vs shipped", pc).c_str());
    const pls::Summary sfs = pls::summarize(sfC, sfToday);
    std::printf("soft F, C refit at its floor - shipped at floor 1: %s\n", pls::summaryLine(sfs).c_str());
    // the calibration beside the ranking: mean p on the true and the false candidates, held out (A, floor 1)
    double pt = 0, pf = 0, st = 0, sf = 0;
    long long nt = 0, nf = 0;
    for (const auto& f : A)
        for (size_t i = 0; i < f.held.p.size(); i++) {
            if (f.held.truth[i] == 1) pt += f.held.p[i], st += f.held.ship[i], nt++;
            else if (f.held.truth[i] == 0) pf += f.held.p[i], sf += f.held.ship[i], nf++;
        }
    std::printf("mean p, A held out (floor 1): true %.3f refit / %.3f shipped; false %.3f / %.3f (%lld true, %lld false)\n",
                pt / static_cast<double>(nt), st / static_cast<double>(nt), pf / static_cast<double>(nf),
                sf / static_cast<double>(nf), nt, nf);
    std::printf("\nfinal (every track): floor %g, lambda %g, pumping %s\n", fin.floor, fin.lambda, fin.pump ? "on" : "off");

    Value rep = Value::object();
    rep.set("source", Value(src));
    rep.set("chip", Value(a.chip.empty() ? "clean" : a.chip));
    Value fl = Value::array();
    for (double f : hrf::FLOORS) fl.push_back(Value::number(f));
    rep.set("floors", fl);
    Value lams = Value::array();
    for (double l : hrf::LAMBDAS) lams.push_back(Value::number(l));
    rep.set("lambdas", lams);
    rep.set("A_floor1_refit_vs_shipped", pooledJson(pa));
    rep.set("B_floor1_pump_vs_none", pooledJson(pb));
    rep.set("pump_kept", Value(pump));
    rep.set("C_nested_refit_vs_shipped", pooledJson(pc));
    rep.set("softF_C_vs_today", pls::summaryJson(sfs));
    Value per = Value::array();
    for (size_t t = 0; t < tr.size(); t++) {
        Value o = Value::object();
        o.set("stem", Value(runs[t].stem));
        o.set("lag_ms", pls::num(runs[t].lagMs, 2));
        o.set("shift_s", pls::num(runs[t].shift, 4));
        Value dec = Value::array();
        for (long long n : runs[t].decided) dec.push_back(Value::integer(n));
        o.set("decided", dec);
        o.set("hits", Value::integer(tr[t].hits));
        o.set("C_floor", Value::number(C[t].model.floor));
        o.set("softF_C", pls::num(C[t].softF, 4));
        o.set("softF_C_shipped", pls::num(C[t].softFShip, 4));
        o.set("softF_today", pls::num(sfToday[t], 4));
        o.set("auroc_A", pls::num(hrf::auroc(A[t].held.p, [&] { std::vector<int> y; for (int v : A[t].held.truth) y.push_back(v == 1); return y; }()), 4));
        per.push_back(o);
        std::ofstream ff(a.out + "/folds/" + runs[t].stem + ".txt");
        ff << hrf::refitFile(C[t].model);
    }
    rep.set("tracks", per);
    rep.set("final", modelJson(fin));
    {
        std::ofstream o(a.out + "/report.json");
        o << bs::json::dump(rep) << "\n";
        std::ofstream f(a.out + "/final.txt");
        f << hrf::refitFile(fin);
    }
    fs::remove_all(tmp);
    return 0;
}

// The committed JSON: {"source", "nrf": model, "s3": model}.
std::string mergeJson(const std::string& nrfReport, const std::string& s3Report, const std::string& source) {
    const Value n = bs::json::parse_file(nrfReport), s = bs::json::parse_file(s3Report);
    Value o = Value::object();
    o.set("source", Value(source));
    o.set("nrf", n.at("final"));
    o.set("s3", s.at("final"));
    return bs::json::dump(o) + "\n";
}

int usage() {
    std::fprintf(stderr,
                 "usage: hit_refit --harness H --out DIR [--corpus DIR] [--jobs N] [--ffmpeg PATH] [--tracks a b ...]\n"
                 "                 [--pcm-dir DIR --chip PLATFORM] [--level-db DB]\n"
                 "       hit_refit --merge NRF_REPORT S3_REPORT --source TEXT\n"
                 "       hit_refit --bootstrap   (the shipped hit score as the refit: floor 1, no pumping)\n"
                 "       hit_refit --emit-header WEIGHTS_JSON\n"
                 "       hit_refit --check-header WEIGHTS_JSON HEADER\n");
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 2 && std::strcmp(argv[1], "--emit-header") == 0) {
            if (argc != 3) return usage();
            const Value v = bs::json::parse_file(argv[2]);
            std::fputs(hrf::header(modelOf(v.at("nrf")), modelOf(v.at("s3")), v.at("source").as_string()).c_str(), stdout);
            return 0;
        }
        if (argc >= 2 && std::strcmp(argv[1], "--check-header") == 0) {
            if (argc != 4) return usage();
            const Value v = bs::json::parse_file(argv[2]);
            const bool ok = hrf::headerMatches(bs::json::read_file(argv[3]), modelOf(v.at("nrf")), modelOf(v.at("s3")),
                                               v.at("source").as_string());
            std::printf("%s: %s\n", argv[3], ok ? "matches the weights" : "DIFFERS from the weights' header");
            return ok ? 0 : 1;
        }
        if (argc >= 2 && std::strcmp(argv[1], "--bootstrap") == 0) {   // the shipped hit score, floor 1, no pumping
            if (argc != 2) return usage();
            Value o = Value::object();
            o.set("source", Value("bootstrap: the shipped hit score (SnareWeights.h), floor 1, no pumping: no fit yet"));
            o.set("nrf", modelJson(shipped(1.0)));
            o.set("s3", modelJson(shipped(1.0)));
            std::fputs((bs::json::dump(o) + "\n").c_str(), stdout);
            return 0;
        }
        if (argc >= 2 && std::strcmp(argv[1], "--merge") == 0) {
            if (argc != 6 || std::strcmp(argv[4], "--source") != 0) return usage();
            std::fputs(mergeJson(argv[2], argv[3], argv[5]).c_str(), stdout);
            return 0;
        }
        Args a;
        for (int i = 1; i < argc; i++) {
            const std::string k = argv[i];
            auto val = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error(k + " needs a value");
                return argv[++i];
            };
            if (k == "--harness") a.harness = val();
            else if (k == "--corpus") a.corpus = val();
            else if (k == "--out") a.out = val();
            else if (k == "--ffmpeg") a.ffmpeg = val();
            else if (k == "--pcm-dir") a.pcmDir = val();
            else if (k == "--chip") a.chip = val();
            else if (k == "--jobs") a.jobs = static_cast<unsigned>(std::stoul(val()));
            else if (k == "--level-db") a.levelDb = std::stod(val());
            else if (k == "--tracks") {
                while (i + 1 < argc && argv[i + 1][0] != '-') a.tracks.push_back(argv[++i]);
            } else return usage();
        }
        return fitMain(a);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR %s\n", e.what());
        return 1;
    }
}
