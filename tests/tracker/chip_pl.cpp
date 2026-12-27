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
// A job of configs (blinky_time's `configs`: named runtime settings) has rows "config:NAME". Comparing two of them also
// reads the signal's PL_f on the bar null (plan 5.3j's measure), the box's drum scores at the lag it measured and its
// latency check. --without TRACK (repeatable): each comparison's summary once more without that track.
//
// Exit 2 (no table) on a malformed bundle, a unit seen twice, a track without a complete review, or bad arguments;
// exit 1 (the table and comparisons printed) when any run failed its checks, a playback failed, or a comparison is
// unpaired (a track scored for one row and not the other) or empty.
//
// --verifier: the onset verifier's shadow numbers instead (docs/ONSET_VERIFIER_DESIGN_2026_12.md section 6, step 3; the
// rules are tests/tracker/chip_verifier.h's): per chip each pick's vp from the stream, its truth from the drum score,
// the pooled AUROC, drum F at the cut-offs, the repeats and the registered verdict. --verifier-diag: the vp recovery's
// counts only. --verifier-flips: why paired picks flip across the cut-off (chip_verifier.h's flip study). Exit 1 when a
// run fails its checks (drum F not the box's), 2 on a malformed bundle.
//
// --shadow: the pattern lock's shadow record too (plan Part C, "The shadow stream"; the rules are
// tests/tracker/pl_shadow.h's): per unit and chip every expert of the lock (K_snare, K_soft, K_mem at the chip's
// plmembias, F, S3 and C alone, K_gate and K_q) rebuilt from its "pls" and scored on the run's own clock, span and lost
// spans, PL_f each. The unit's own variant's expert must score exactly what its records score (exit 1 when not, or when a
// run's shadow fails its checks). Without it, chip_pl ignores "pls".
//
//   g++ -std=c++17 -O2 -pthread -I<corpus>/cpp -Iblinky-things -Itests/tracker tests/tracker/chip_pl.cpp -o build/chip_pl
//   build/chip_pl [--corpus corpus/edm] [--compare K_mem:b7 K_gate ... | --verifier] [--shadow] [--jobs N]
//     [--json out.json] DIR ...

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
#include "chip_verifier.h"
#include "pl_shadow.h"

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
    std::vector<shd::ShadowScore> shadows;   // --shadow: per chip, in chips' order
};

struct Args {
    std::string corpus = "corpus/edm", json;
    std::vector<std::string> dirs;
    std::vector<std::pair<cpl::Row, cpl::Row>> compare;
    std::vector<std::string> without;
    unsigned jobs = 0;
    int verifier = 0;   // 1: --verifier-diag (the vp counts), 2: --verifier (the step 3 study), 3: --verifier-flips
    bool shadow = false;   // --shadow: every expert from the shadow record (pl_shadow.h)
};

int usage(const char* a0) {
    std::fprintf(stderr,
                 "usage: %s [--corpus DIR] [--compare ROW ROW ...] [--without TRACK ...] [--verifier | --verifier-diag | --verifier-flips] [--shadow] [--jobs N] [--json PATH] DIR [DIR ...]\n"
                 "  a ROW is a variant (K, K_freeze, K_hold, K_snare, K_soft, K_gate) or K_mem:bN (N 0..16), or config:NAME\n",
                 a0);
    return 2;
}

std::string lagCell(const cpl::ChipScore& c) {
    char b[32];
    std::snprintf(b, sizeof b, "%.1f%s", 1000 * c.lag.s, c.lag.source == "measured" ? "" : "*");
    return b;
}

Value scoreJson(const bs::RunScore& r) { return r.as_dict(false); }

// ---- --verifier / --verifier-diag: the onset verifier's shadow numbers (tests/tracker/chip_verifier.h) ----

std::string pct(double x) {
    char b[32];
    std::snprintf(b, sizeof b, "%.1f%%", 100 * x);
    return b;
}

bool writeJson(const std::string& path, const Value& out) {
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) {
        std::fprintf(stderr, "can't write %s\n", path.c_str());
        return false;
    }
    const std::string s = bs::json::dump(out) + "\n";
    std::fwrite(s.data(), 1, s.size(), f);
    std::fclose(f);
    return true;
}

std::string rate(long long f, long long n) {
    char b[64];
    std::snprintf(b, sizeof b, "%lld/%lld (%s)", f, n, n ? pct(static_cast<double>(f) / static_cast<double>(n)).c_str() : "-");
    return b;
}

// --verifier-flips: why paired picks flip across the cut-off (chip_verifier.h, the flip study), per chip and both.
int runFlips(const Args& a, const std::vector<cpv::Run>& runs) {
    const std::vector<cpv::FlipSeq> seqs = cpv::flipSeqs(runs);
    std::map<std::string, std::vector<std::vector<const cpv::FlipSeq*>>> byChip;
    std::map<std::string, std::vector<const cpv::FlipSeq*>> byTrack;
    for (const auto& s : seqs) {
        byChip[s.chip].push_back({&s});
        byTrack[s.track].push_back(&s);
    }
    std::vector<std::pair<std::string, std::vector<std::vector<const cpv::FlipSeq*>>>> sets(byChip.begin(), byChip.end());
    std::vector<std::vector<const cpv::FlipSeq*>> both;
    for (auto& [t, g] : byTrack) both.push_back(g);
    sets.emplace_back("both chips", both);
    std::printf("WHY PAIRED PICKS FLIP at cut-off %.1f (chip_verifier.h's flip study): %zu track sequences\n",
                cpv::FLIP_CUT, seqs.size());
    Value out = Value::object();
    for (const auto& [name, groups] : sets) {
        const cpv::FlipReport r = cpv::flipReport(name, groups);
        const cpv::FlipStats& f = r.all;
        std::printf("\n== %s: %zu tracks, %lld pairs with a vp in both, %lld flip\n", name.c_str(), r.tracks.size(), f.pairs,
                    f.flips);
        std::printf("  agreement %.4f [95%% by track %.4f, %.4f]; 0.90 %s\n", f.agree, r.agreeLo, r.agreeHi,
                    r.agreeLo <= 0.90 && 0.90 <= r.agreeHi ? "inside" : "outside");
        std::printf("  boundary: |vp - %.1f| per pick, quartiles: flipping %.3f %.3f %.3f; stable %.3f %.3f %.3f; flips with "
                    "both vp in [%.2f, %.2f]: %s\n",
                    cpv::FLIP_CUT, r.distFlip[0], r.distFlip[1], r.distFlip[2], r.distStable[0], r.distStable[1],
                    r.distStable[2], cpv::NEAR_LO, cpv::NEAR_HI, rate(r.nearFlips, f.flips).c_str());
        std::printf("  noise model: sd(D) robust %.3f, plain %.3f; flip rate observed %.4f, predicted %.4f (robust), %.4f "
                    "(plain); observed - predicted (robust) %+.4f [%+.4f, %+.4f]\n",
                    f.sdRobust, f.sdPlain, 1.0 - f.agree, f.predRobust, f.predPlain, (1.0 - f.agree) - f.predRobust,
                    r.excessLo, r.excessHi);
        std::printf("  drift: D autocorrelation lag 1 %+.3f [%+.3f, %+.3f], lag %d %+.3f; P(flip) after a flip %.4f, after "
                    "a stable pair %.4f\n",
                    f.acf1, r.acf1Lo, r.acf1Hi, cpv::ACF_FAR, f.acfFar, f.afterFlip, f.afterStable);
        std::printf("  by time from the run's start: < %.0f s %s; %.0f-%.0f s %s; >= %.0f s %s\n", cpv::TIME_EDGES[0],
                    rate(r.timeF[0], r.timeN[0]).c_str(), cpv::TIME_EDGES[0], cpv::TIME_EDGES[1],
                    rate(r.timeF[1], r.timeN[1]).c_str(), cpv::TIME_EDGES[1], rate(r.timeF[2], r.timeN[2]).c_str());
        std::printf("  an unpartnered pick in the %.0f s before: none %s; one or more %s\n", cpv::BEFORE_S,
                    rate(r.unpF[0], r.unpN[0]).c_str(), rate(r.unpF[1], r.unpN[1]).c_str());
        std::printf("  by the pair's offset: <= %.0f ms %s; %.0f-%.0f ms %s; > %.0f ms %s\n", 1000 * cpv::DT_EDGES[0],
                    rate(r.dtF[0], r.dtN[0]).c_str(), 1000 * cpv::DT_EDGES[0], 1000 * cpv::DT_EDGES[1],
                    rate(r.dtF[1], r.dtN[1]).c_str(), 1000 * cpv::DT_EDGES[1], rate(r.dtF[2], r.dtN[2]).c_str());
        std::printf("  by truth (flip rate; share of the flips):");
        for (int c = 0; c < cpv::PC_N; c++)
            std::printf(" %s %s, %s;", cpv::PC_NAMES[c], rate(r.clsF[c], r.clsN[c]).c_str(),
                        pct(f.flips ? static_cast<double>(r.clsF[c]) / static_cast<double>(f.flips) : NAN).c_str());
        std::printf("\n  hits lost to flips %lld, false picks kept by them %lld\n", r.hitsLost, r.falseKept);
        std::printf("  cost: drum F at %.1f %.4f; flips decided by truth %s; by the pair's mean vp %s\n", cpv::FLIP_CUT,
                    pls::mean(r.fCut), pls::summaryLine(r.costOracle).c_str(), pls::summaryLine(r.costMean).c_str());
        std::printf("  baselines: Dice of the picks %.4f, of the true picks %.4f; after the cut-off: kept %.4f, kept true "
                    "%.4f; a strength cut-off matched per track: agreement %.4f (%lld flips)\n",
                    r.dicePicks(), r.diceTrue(), r.diceKept(), r.diceKeptTrue(),
                    1.0 - static_cast<double>(r.sFlips) / static_cast<double>(f.pairs), r.sFlips);
        std::printf("  per track agreement:");
        for (size_t i = 0; i < r.tracks.size(); i++) std::printf(" %s %.3f;", r.tracks[i].c_str(), r.trackAgree[i]);
        std::printf("\n");
        Value j = Value::object();
        j.set("pairs", Value::integer(f.pairs));
        j.set("flips", Value::integer(f.flips));
        j.set("agree", pls::num(f.agree));
        j.set("agree_ci95", Value::array({pls::num(r.agreeLo), pls::num(r.agreeHi)}));
        j.set("dist_flip_q", Value::array({pls::num(r.distFlip[0]), pls::num(r.distFlip[1]), pls::num(r.distFlip[2])}));
        j.set("dist_stable_q",
              Value::array({pls::num(r.distStable[0]), pls::num(r.distStable[1]), pls::num(r.distStable[2])}));
        j.set("near_flips", Value::integer(r.nearFlips));
        j.set("sd_robust", pls::num(f.sdRobust));
        j.set("sd_plain", pls::num(f.sdPlain));
        j.set("pred_robust", pls::num(f.predRobust));
        j.set("pred_plain", pls::num(f.predPlain));
        j.set("excess_ci95", Value::array({pls::num(r.excessLo), pls::num(r.excessHi)}));
        j.set("acf1", pls::num(f.acf1));
        j.set("acf1_ci95", Value::array({pls::num(r.acf1Lo), pls::num(r.acf1Hi)}));
        j.set("acf_far", pls::num(f.acfFar));
        j.set("after_flip", pls::num(f.afterFlip));
        j.set("after_stable", pls::num(f.afterStable));
        auto counts = [](const long long* fl, const long long* n, int k) {
            Value v = Value::array();
            for (int i = 0; i < k; i++) v.push_back(Value::array({Value::integer(fl[i]), Value::integer(n[i])}));
            return v;
        };
        j.set("time_flips_n", counts(r.timeF, r.timeN, 3));
        j.set("unpartnered_before_flips_n", counts(r.unpF, r.unpN, 2));
        j.set("offset_flips_n", counts(r.dtF, r.dtN, 3));
        j.set("truth_flips_n", counts(r.clsF, r.clsN, cpv::PC_N));
        j.set("hits_lost", Value::integer(r.hitsLost));
        j.set("false_kept", Value::integer(r.falseKept));
        j.set("cost_truth", pls::summaryJson(r.costOracle));
        j.set("cost_mean_vp", pls::summaryJson(r.costMean));
        j.set("dice_picks", pls::num(r.dicePicks()));
        j.set("dice_true", pls::num(r.diceTrue()));
        j.set("dice_kept", pls::num(r.diceKept()));
        j.set("dice_kept_true", pls::num(r.diceKeptTrue()));
        j.set("strength_flips", Value::integer(r.sFlips));
        Value per = Value::object();
        for (size_t i = 0; i < r.tracks.size(); i++) per.set(r.tracks[i], pls::num(r.trackAgree[i]));
        j.set("per_track_agree", per);
        out.set(name, j);
    }
    if (!a.json.empty() && !writeJson(a.json, out)) return 2;
    return 0;
}

int runVerifier(const Args& a, const std::vector<fs::path>& files) {
    std::vector<cpv::Run> runs;
    std::vector<std::vector<cpv::Run>> results(files.size());
    std::atomic<size_t> next{0};
    std::string fatal;
    std::mutex mu;
    auto work = [&]() {
        for (;;) {
            const size_t i = next++;
            if (i >= files.size()) return;
            try {
                const std::string name = files[i].filename().string();
                const std::string raw =
                    endsWith(name, ".gz") ? cpl::gunzip(files[i].string()) : bs::json::read_file(files[i]);
                const Value b = bs::json::parse(raw);
                const cpl::Unit u = cpl::parseUnit(b, name);
                if (u.failed) throw std::runtime_error(name + ": a failed playback (" + u.failedWhy + ")");
                const bs::DrumLabels labels = cpv::segmentLabels(a.corpus, u);
                const Value& chips = b.at("chips");
                for (size_t k = 0; k < chips.size(); k++)
                    results[i].push_back(cpv::scoreRun(u, chips.keys()[k], chips.values()[k], labels));
            } catch (const std::exception& e) {
                std::lock_guard<std::mutex> g(mu);
                if (fatal.empty()) fatal = e.what();
            }
        }
    };
    std::vector<std::thread> pool;
    for (unsigned j = 0; j < std::min<size_t>(a.jobs, files.size()); j++) pool.emplace_back(work);
    for (auto& t : pool) t.join();
    if (!fatal.empty()) {
        std::fprintf(stderr, "chip_pl --verifier: %s\n", fatal.c_str());
        return 2;
    }
    for (auto& r : results) runs.insert(runs.end(), r.begin(), r.end());
    std::set<std::tuple<std::string, std::string, int>> seen;
    std::set<std::string> chips;
    int errors = 0;
    for (const auto& r : runs) {
        if (!seen.insert({r.track, r.chip, r.run}).second) {
            std::fprintf(stderr, "chip_pl --verifier: %s run %d on %s seen twice\n", r.track.c_str(), r.run, r.chip.c_str());
            return 2;
        }
        chips.insert(r.chip);
        if (r.error) {
            errors++;
            std::printf("%-28s %-9s run %d ERROR: %s\n", r.track.c_str(), r.chip.c_str(), r.run, r.error->c_str());
        }
    }
    if (errors) {
        std::printf("%d run(s) failed: no study\n", errors);
        return 1;
    }
    if (a.verifier == 3) return runFlips(a, runs);

    std::printf("ONSET VERIFIER ON THE CHIPS: %zu runs; a pick's vp: the stream's first vp change %lld..%lld frames after "
                "its frame (chip_verifier.h)\n",
                runs.size(), cpv::VP_LO, cpv::VP_HI);
    {
        long long off = 0;
        for (const auto& r : runs) off += r.offByOne;
        std::printf("drum F today: the box's on every run, %lld of them only to within one true positive (capture times to 0.1 ms)\n", off);
    }
    Value out = Value::object();
    for (const auto& chip : chips) {
        const cpv::ChipStudy s = cpv::study(runs, chip);
        std::printf("\n== %s: %zu tracks, %lld picks\n", chip.c_str(), s.tracks.size(), s.picks);
        std::printf("  vp: %lld set (%s), %lld none (unscored, or the last pick's pHit again), %lld before the first line; "
                    "%lld on minor hits; %lld vp events, %lld orphans (%s)\n",
                    s.set, pct(s.share(s.set, s.picks)).c_str(), s.none, s.noLine, s.minor, s.events, s.orphans,
                    pct(s.share(s.orphans, s.events)).c_str());
        std::printf("  event delay (frames after the pick's):");
        for (const auto& [d, n] : s.delays) std::printf(" %lld:%lld", d, n);
        std::printf("\n");
        // the picks' gaps in frames (how close two picks come: the window's room)
        std::map<long long, long long> gaps;
        for (const auto& r : runs) {
            if (r.chip != chip) continue;
            for (size_t i = 1; i < r.picks.size(); i++)
                if (r.picks[i].frame >= 0 && r.picks[i - 1].frame >= 0) {
                    const long long g = r.picks[i].frame - r.picks[i - 1].frame;
                    if (g <= 2 * cpv::VP_HI) gaps[g]++;
                }
        }
        std::printf("  pick gaps up to %lld frames:", 2 * cpv::VP_HI);
        for (const auto& [g, n] : gaps) std::printf(" %lld:%lld", g, n);
        std::printf("\n");
        Value cj = Value::object();
        cj.set("picks", Value::integer(s.picks));
        cj.set("vp_set", Value::integer(s.set));
        cj.set("vp_none", Value::integer(s.none));
        cj.set("vp_before_first_line", Value::integer(s.noLine));
        cj.set("on_minor", Value::integer(s.minor));
        cj.set("events", Value::integer(s.events));
        cj.set("orphans", Value::integer(s.orphans));
        if (a.verifier == 1) {
            out.set(chip, cj);
            continue;
        }

        std::printf("  readable (>= 90%% of picks with a vp, <= 1%% orphan events): %s\n", s.readable() ? "yes" : "NO");
        std::printf("  AUROC true vs false, pooled [95%% by-track bootstrap]: vp %.3f [%.3f, %.3f], strength %.3f; vp - "
                    "strength [%+.3f, %+.3f]; within-track vp > 0.5 on %d/%d (strength %d/%d)\n",
                    s.pooled.vp, s.pooled.vpLo, s.pooled.vpHi, s.pooled.strength, s.pooled.dLo, s.pooled.dHi, s.withinVp,
                    s.withinN, s.withinStrength, s.withinN);
        for (int c = 0; c < 2; c++)
            std::printf("  drum F at cut-off %.1f: today %.3f -> %.3f; %s\n", cpv::CUTS[c], pls::mean(s.fToday),
                        pls::mean(s.fCut[c]), pls::summaryLine(s.gain[c]).c_str());
        std::printf("  per track (mean over runs): today, cut 0.1, cut 0.3, AUROC vp, strength\n");
        for (size_t i = 0; i < s.tracks.size(); i++)
            std::printf("    %-28s %.3f %s %s  %.3f %.3f\n", s.tracks[i].c_str(), s.fToday[i],
                        pls::f3(s.fCut[0][i] - s.fToday[i]).c_str(), pls::f3(s.fCut[1][i] - s.fToday[i]).c_str(),
                        s.aurocVp[i], s.aurocStrength[i]);
        std::printf("  repeats (%zu tracks, runs 1 and 2): %lld of run 1's %lld picks paired within %.0f ms, %lld with a vp "
                    "in both; vp r %.3f; kept or dropped alike at 0.1 %s, at 0.3 %s; per-track gain r at 0.1 %.3f, at 0.3 "
                    "%.3f; per-track AUROC r %.3f\n",
                    s.repTracks.size(), s.repPaired, s.repPicks, 1000 * cpv::REPEAT_TOL_S, s.repBoth, s.repVpR,
                    pct(s.agreeShare(0)).c_str(), pct(s.agreeShare(1)).c_str(), s.gainR(0), s.gainR(1),
                    cpv::pearson(s.auroc1, s.auroc2));
        for (size_t i = 0; i < s.repTracks.size(); i++)
            std::printf("    %-28s gain 0.1 run 1 %s run 2 %s; AUROC %.3f %.3f\n", s.repTracks[i].c_str(),
                        pls::f3(s.gain1[0][i]).c_str(), pls::f3(s.gain2[0][i]).c_str(), s.auroc1[i], s.auroc2[i]);
        std::printf("  VERDICT %s: separates %s, helps at 0.1 %s, consistent %s%s\n", chip.c_str(),
                    s.separates() ? "yes" : "no", s.helps() ? "yes" : "no", s.consistent() ? "yes" : "no",
                    s.readable() ? "" : " (NOT READABLE: the vp recovery failed its bar)");
        Value au = Value::object();
        au.set("vp", pls::num(s.pooled.vp));
        au.set("vp_ci95", Value::array({pls::num(s.pooled.vpLo), pls::num(s.pooled.vpHi)}));
        au.set("strength", pls::num(s.pooled.strength));
        au.set("vp_minus_strength_ci95", Value::array({pls::num(s.pooled.dLo), pls::num(s.pooled.dHi)}));
        au.set("within_vp", Value::integer(s.withinVp));
        au.set("within_strength", Value::integer(s.withinStrength));
        au.set("within_n", Value::integer(s.withinN));
        cj.set("auroc", au);
        cj.set("drum_f_today", pls::num(pls::mean(s.fToday)));
        for (int c = 0; c < 2; c++) {
            Value g = pls::summaryJson(s.gain[c]);
            g.set("drum_f", pls::num(pls::mean(s.fCut[c])));
            cj.set(c == 0 ? "cut_0_1" : "cut_0_3", g);
        }
        Value per = Value::object();
        for (size_t i = 0; i < s.tracks.size(); i++)
            per.set(s.tracks[i], Value::array({pls::num(s.fToday[i]), pls::num(s.fCut[0][i]), pls::num(s.fCut[1][i]),
                                               pls::num(s.aurocVp[i]), pls::num(s.aurocStrength[i])}));
        cj.set("per_track_today_cut01_cut03_aurocvp_aurocstrength", per);
        Value rep = Value::object();
        rep.set("paired", Value::integer(s.repPaired));
        rep.set("both_vp", Value::integer(s.repBoth));
        rep.set("vp_r", pls::num(s.repVpR));
        rep.set("agree_0_1", pls::num(s.agreeShare(0)));
        rep.set("agree_0_3", pls::num(s.agreeShare(1)));
        rep.set("gain_r_0_1", pls::num(s.gainR(0)));
        rep.set("gain_r_0_3", pls::num(s.gainR(1)));
        cj.set("repeats", rep);
        Value v = Value::object();
        v.set("readable", Value(s.readable()));
        v.set("separates", Value(s.separates()));
        v.set("helps", Value(s.helps()));
        v.set("consistent", Value(s.consistent()));
        cj.set("verdict", v);
        out.set(chip, cj);
    }
    if (!a.json.empty()) {
        FILE* f = std::fopen(a.json.c_str(), "w");
        if (!f) {
            std::fprintf(stderr, "can't write %s\n", a.json.c_str());
            return 2;
        }
        const std::string s = bs::json::dump(out) + "\n";
        std::fwrite(s.data(), 1, s.size(), f);
        std::fclose(f);
    }
    return 0;
}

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
            else if (k == "--verifier") a.verifier = 2;
            else if (k == "--verifier-diag") a.verifier = 1;
            else if (k == "--verifier-flips") a.verifier = 3;
            else if (k == "--shadow") a.shadow = true;
            else if (k == "--jobs") a.jobs = static_cast<unsigned>(std::max(1, std::stoi(val())));
            else if (k == "--compare") {
                const cpl::Row x = cpl::parseRow(val()), y = cpl::parseRow(val());
                if (x == y) throw std::runtime_error("--compare of a row against itself");
                a.compare.push_back({x, y});
            } else if (k == "--without") a.without.push_back(val());
            else if (k.rfind("--", 0) == 0) return usage(argv[0]);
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

    if (a.verifier && a.shadow) {
        std::fprintf(stderr, "--shadow scores the pattern lock's experts: not with the verifier's modes\n");
        return usage(argv[0]);
    }
    if (a.verifier) return runVerifier(a, files);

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
                    for (size_t k = 0; k < chips.size(); k++) {
                        r.chips.push_back(cpl::scoreChip(r.unit, chips.keys()[k], chips.values()[k], *t));
                        if (a.shadow)
                            r.shadows.push_back(shd::scoreShadowChip(r.unit, chips.keys()[k], chips.values()[k], *t));
                    }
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
        std::map<std::string, std::string> settings;   // a config's name means one set of settings
        for (const auto& r : results)
            if (!r.unit.row.config.empty() && settings.emplace(r.unit.row.config, r.unit.settings).first->second != r.unit.settings) {
                std::fprintf(stderr, "chip_pl: %s: config %s with other settings than another bundle's\n",
                             r.unit.file.c_str(), r.unit.row.config.c_str());
                return 2;
            }
        std::set<std::string> tracks;
        for (const auto& r : results) tracks.insert(r.unit.track);
        for (const auto& t : a.without)
            if (!tracks.count(t)) {
                std::fprintf(stderr, "chip_pl: --without %s: no bundle of that track\n", t.c_str());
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
            scored.push_back({c.chip, u.track, u.row, u.run, c.sig.PL[0], c.sig.PL[1], c.bar, c.drums});
        }
    }

    // ---- --shadow: every expert ----
    if (a.shadow) {
        std::printf("\nSHADOW (plan Part C): each expert's PL_f on the run's own clock and span (the records' cycles with "
                    "its bins; a memory absent abstains); own: the unit's variant's expert, its score the records' "
                    "exactly\n\n");
        std::printf("%-28s %-9s %-10s %3s %5s %4s %6s %4s", "track", "chip", "row", "run", "shad", "lead", "events",
                    "drop");
        for (int e = 0; e < shd::EXPERTS; e++) std::printf(" %7s", shd::expertName(e));
        std::printf(" %s\n", "own");
        for (const auto& r : results) {
            const auto& u = r.unit;
            if (u.failed) continue;
            for (const auto& s : r.shadows) {
                if (s.error) {
                    errors++;
                    std::printf("%-28s %-9s %-10s %3d SHADOW ERROR: %s (%s)\n", u.track.c_str(), s.chip.c_str(),
                                u.row.name().c_str(), u.run, s.error->c_str(), u.file.c_str());
                    continue;
                }
                std::printf("%-28s %-9s %-10s %3d %5lld %4lld %6lld %4lld", u.track.c_str(), s.chip.c_str(),
                            u.row.name().c_str(), u.run, s.shadowed, s.unshadowed, s.events, s.dropped);
                for (int e = 0; e < shd::EXPERTS; e++) std::printf(" %7s", pls::f3(s.ex[e].rs.PL[0]).c_str());
                std::printf(" %s\n", s.own < 0 ? "-" : (std::string(shd::expertName(s.own)) + " exact").c_str());
            }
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
            Value more = Value::object();
            auto also = [&](const cpl::Metric& m, const std::string& w) {
                const cpl::Comparison x = cpl::compare(scored, chip, A, B, m, w);
                if (x.tracks.empty()) return;
                std::printf("      %-16s%s %.3f - %.3f: %s\n", m.name, w.empty() ? "" : (" without " + w).c_str(),
                            pls::mean(x.a), pls::mean(x.b), pls::summaryLine(x.f).c_str());
                more.set(std::string(m.name) + (w.empty() ? "" : " without " + w), pls::summaryJson(x.f));
            };
            const bool cfg = !A.config.empty() && !B.config.empty();
            for (size_t m = 0; m < (cfg ? cpl::metrics().size() : 1); m++) {
                if (m) also(cpl::metrics()[m], "");
                if (m <= 2)   // the lock and drum F
                    for (const auto& w : a.without) also(cpl::metrics()[m], w);
            }
            Value o = Value::object();
            o.set("more", more);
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
                    x.set("pl_f_bar", pls::num(c.bar));
                    x.set("drum_f", pls::num(c.drums.f));
                    x.set("latency_ms", pls::num(c.drums.checkMs));
                }
                for (const auto& s : r.shadows) {
                    if (s.chip != c.chip) continue;
                    Value sj = Value::object();
                    if (s.error) sj.set("error", Value(*s.error));
                    sj.set("shadowed", Value::integer(s.shadowed));
                    sj.set("unshadowed_leading", Value::integer(s.unshadowed));
                    sj.set("events", Value::integer(s.events));
                    sj.set("events_dropped", Value::integer(s.dropped));
                    sj.set("mem_bias", Value::integer(s.memBias));
                    if (s.own >= 0) sj.set("own", Value(shd::expertName(s.own)));
                    if (!s.error) {
                        Value ex = Value::object();
                        for (int e = 0; e < shd::EXPERTS; e++) {
                            Value ej = scoreJson(s.ex[e].rs);
                            ej.set("present", Value::integer(s.ex[e].present));
                            ex.set(shd::expertName(e), ej);
                        }
                        sj.set("experts_h1", ex);
                    }
                    x.set("shadow", sj);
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
