#pragma once
// The onset verifier on the box's chips (docs/ONSET_VERIFIER_DESIGN_2026_12.md section 6, step 3: its shadow numbers):
// each picked onset's verifier score `vp` recovered from a chip's music stream, each pick's truth from the corpus's drum
// score, and the measurements that step 3 registered before its numbers (the design note's "Step 3" block). Read by
// tests/tracker/chip_pl.cpp (`--verifier`); tested by tests/tracker/test_chip_verifier.cpp. Reuses chip_pl.h's bundle
// reading.
//
// **A pick's vp.** The firmware's stream line carries `vp`, the last scored pick's pHit (RhythmSignals::verifyP), and
// `sf`, the chip's signal frame; a pick is a TRANSIENT line (AudioListener::transientLine), sent at the step of its
// frame. The verifier settles the pick at frame f when the snare score decides the candidate at f, 2 frames later
// (SnareScore::step); a scored pick then changes vp, an unscored one (warm-up, unmatched) leaves it. So:
//   - a pick's frame: the `sf` of the last stream line at or before the transient's time (both times are the chip's
//     own millis plus one offset, capture `t`);
//   - a vp event: a stream line whose vp differs from the line before's (the first line's value is the last pick's of
//     whatever played before: it's no event; a null after a value throws: the chip restarted);
//   - in line order, each event goes to the earliest pick still waiting whose frame is VP_LO..VP_HI frames before the
//     event's line's sf. A waiting pick more than VP_HI frames before it gets none (no visible vp); an event with no
//     waiting pick in its window is an orphan (counted: a transient line the stream dropped, or a pick far off).
//   A pick without a vp is one that was unscored (warm-up, unmatched), or scored with the same pHit to 3 decimals as
//   the pick before (the stream can't show it); both are counted, never dropped by a cut-off.
//
// **A pick's truth:** blinky_scoring::drum_pick_truth at the lag the box's own drum score used (score.drums.lagMs,
// measured): matched one-to-one to a human kick or snare at the drum tolerance (PICK_DRUM, true), on a minor hit
// (PICK_MINOR: left out of the AUROC, as drum F leaves it out), else false. Drum F today is score_drums on every pick,
// checked against the box's own drumF (4 decimals): a run that doesn't reproduce it fails. Drum F at a cut-off c is
// score_drums on the picks less those with a vp below c, at the same lag.
//
// Must-fail mutants (CPV_MUTANT, built by tests/tracker/test_chip_pl.sh; 0 in every real build): 1 a pick's frame from
// the first line after it, 2 the first line's vp counted as an event, 3 no expiry (an event goes to the earliest
// waiting pick however far back), 4 a cut-off drops the picks without a vp, 5 an AUROC tie counted as a win, 6 the
// AUROC's bootstrap resamples picks, not tracks, 7 the repeat matching on the run clock (lag and seek left out), 8 the
// box's drumF not checked. 9-16: the flip study's (its section, below).
//
// **Why paired picks flip** (`--verifier-flips`; step 3's follow-up, registered in the design note before its
// numbers): the flip study at the end of this file.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "blinky_scoring/drum_scoring.h"
#include "blinky_scoring/labels.h"
#include "chip_pl.h"
#include "study_stats.h"

#ifndef CPV_MUTANT
#define CPV_MUTANT 0
#endif

namespace cpv {

namespace bs = blinky_scoring;
using bs::json::Value;

constexpr long long VP_LO = 1, VP_HI = 5;   // an event's line VP_LO..VP_HI frames after its pick's frame
constexpr double CUTS[2] = {0.1, 0.3};       // the shipped cut-off and the host's held-out one
constexpr double REPEAT_TOL_S = 0.032;       // run 1's and run 2's picks paired within two frames (track clock)

enum VpState : int { VP_SET = 0, VP_NONE = 1, VP_NO_LINE = 2 };

struct Pick {
    double t = 0, strength = 0;   // capture time (s from the audio start), the pick's onset strength
    long long frame = -1;         // its sf (-1: before the first line)
    VpState state = VP_NONE;
    double vp = 0;                // when state == VP_SET
    long long delay = -1;         // its event's sf - frame (VP_SET)
    int truth = bs::PICK_FALSE;
};

struct Run {
    std::string track, chip;
    int run = 0;
    double lagS = 0, seek = 0;
    std::vector<Pick> picks;
    long long events = 0, orphans = 0;
    bool offByOne = false;   // drum F reproduced the box's only to within one true positive (scoreRun)
    double fToday = NAN, fBox = NAN, fCut[2] = {NAN, NAN};
    // what drum F was scored on (scoreRun): the flip study re-scores the run with some picks' decisions changed
    std::shared_ptr<const bs::DrumLabels> labels;
    double durationS = 0, lagMs = 0;
    std::optional<std::string> error;
    // per state: how many picks
    long long count(VpState s) const {
        long long n = 0;
        for (const auto& p : picks) n += p.state == s;
        return n;
    }
};

struct Line {
    double t;
    long long sf;
    bool has;
    double vp;
};

// The stream's lines: time, sf (every line must carry one), vp (null until the chip's first scored pick).
inline std::vector<Line> streamLines(const Value& cap, const std::string& where) {
    const std::vector<double> t = cpl::lineTimes(cap, where);
    const auto* sf = cpl::column(cap, "sf", where);
    const auto* vp = cpl::column(cap, "vp", where);
    if (!sf || !vp) throw std::runtime_error(where + ": the stream has no sf or no vp");
    std::vector<Line> out;
    out.reserve(t.size());
    for (size_t i = 0; i < t.size(); i++) {
        const Value& s = (*sf)[i];
        const Value& v = (*vp)[i];
        if (!s.is_int() || s.as_number() < 0) throw std::runtime_error(where + " line " + std::to_string(i) + ": no sf");
        if (!v.is_null() && !(v.is_number() && std::isfinite(v.as_number())))
            throw std::runtime_error(where + " line " + std::to_string(i) + ": a vp that isn't a number");
        if (i && t[i] < t[i - 1]) throw std::runtime_error(where + ": line times out of order");
        out.push_back({t[i], static_cast<long long>(s.as_number()), !v.is_null(), v.is_null() ? 0.0 : v.as_number()});
    }
    return out;
}

// The vp events: the lines whose vp differs from the line before's (the first line is none). A null after a value
// throws.
inline std::vector<size_t> vpEvents(const std::vector<Line>& lines, const std::string& where) {
    std::vector<size_t> out;
    for (size_t i = 0; i < lines.size(); i++) {
        if (i == 0) {
            if (CPV_MUTANT == 2 && lines[0].has) out.push_back(0);
            continue;
        }
        const Line& a = lines[i - 1];
        const Line& b = lines[i];
        if (a.has && !b.has) throw std::runtime_error(where + " line " + std::to_string(i) + ": vp null after a value");
        if (b.has && (!a.has || b.vp != a.vp)) out.push_back(i);
    }
    return out;
}

// Each pick's frame and vp (the header's rule). `picks` in time order, frames unset; returns the orphan count.
inline long long assignVp(std::vector<Pick>& picks, const std::vector<Line>& lines, const std::vector<size_t>& events) {
    // each pick's frame: the last line at or before it
    size_t k = 0;
    for (auto& p : picks) {
        while (k < lines.size() && lines[k].t <= p.t) k++;
        if (CPV_MUTANT == 1) {
            p.frame = k < lines.size() ? lines[k].sf : -1;
        } else {
            p.frame = k == 0 ? -1 : lines[k - 1].sf;
        }
        p.state = p.frame < 0 ? VP_NO_LINE : VP_NONE;
    }
    long long orphans = 0;
    size_t next = 0;   // the earliest pick that may still get an event
    for (size_t e : events) {
        const Line& ln = lines[e];
        // the picks sent before this line are waiting; expire those too far back
        while (next < picks.size() && (picks[next].frame < 0 ||
                                       (CPV_MUTANT != 3 && ln.sf - picks[next].frame > VP_HI)))
            next++;
        if (next < picks.size() && picks[next].t <= ln.t && ln.sf - picks[next].frame >= VP_LO) {
            Pick& p = picks[next++];
            p.state = VP_SET;
            p.vp = ln.vp;
            p.delay = ln.sf - p.frame;
        } else {
            orphans++;
        }
    }
    return orphans;
}

// Drum F on the picks a cut-off keeps (every pick without a vp kept), at the run's lag.
inline double drumFAt(const std::vector<Pick>& picks, double cut, const bs::DrumLabels& labels, double duration,
                      double lagMs) {
    std::vector<bs::Detection> det;
    for (const auto& p : picks) {
        const bool has = p.state == VP_SET;
        if (CPV_MUTANT == 4 && !has) continue;
        if (has && p.vp < cut) continue;
        det.emplace_back(p.t, p.strength);
    }
    return bs::score_drums(det, labels, duration, lagMs).drum_f;
}

// The run's labels: the track's complete human review, windowed to the segment played and re-timed to its start.
inline bs::DrumLabels segmentLabels(const std::string& corpus, const cpl::Unit& u) {
    const auto path = bs::drum_label_path(corpus, u.track);
    bs::DrumLabels l = bs::load_drum_labels(path, std::filesystem::path(corpus) / (u.track + ".onsets_consensus.json"));
    if (path.parent_path().filename() != "drums_human")   // drum_label_path picks a human file only when complete
        throw std::runtime_error(u.track + ": no complete human review (labels from " + path.string() + ")");
    return l.window(u.seek, u.seek + u.durationS, u.seek);
}

// One chip's run: the picks, their vp and truth, drum F today (checked against the box's) and at each cut-off.
inline Run scoreRun(const cpl::Unit& u, const std::string& chip, const Value& entry, const bs::DrumLabels& labels) {
    Run r;
    r.track = u.track;
    r.chip = chip;
    r.run = u.run;
    r.seek = u.seek;
    r.labels = std::make_shared<const bs::DrumLabels>(labels);
    r.durationS = u.durationS;
    const std::string where = u.file + " " + chip;
    const Value& cap = cpl::member(entry, "capture", where);
    const Value& score = cpl::member(entry, "score", where);
    const std::string sw = where + " score";
    const Value& drums = cpl::member(score, "drums", sw);
    const std::string ls = cpl::text(drums, "lagSource", where + " score.drums");
    if (ls != "measured") {
        r.error = "the box's drum score has no measured lag (" + ls + ")";
        return r;
    }
    // the measured lag unrounded: a measured estimate's check window is centred on it (lagPriorMs); lagMs is it to 0.1 ms
    const double lagMs = cpl::number(drums, "lagPriorMs", where + " score.drums");
    if (std::fabs(cpl::number(drums, "lagMs", where + " score.drums") - lagMs) > 0.05 + 1e-9)
        throw std::runtime_error(where + ": score.drums lagPriorMs and lagMs disagree");
    r.fBox = cpl::number(drums, "drumF", where + " score.drums");
    r.lagS = lagMs / 1000.0;
    r.lagMs = lagMs;
    const Value& tr = cpl::member(cap, "transients", where);
    if (!tr.is_array()) throw std::runtime_error(where + ": transients is not a list");
    for (const auto& x : tr.as_array()) {
        Pick p;
        p.t = cpl::number(x, "t", where + " transient");
        p.strength = cpl::number(x, "strength", where + " transient");
        if (!r.picks.empty() && p.t < r.picks.back().t) throw std::runtime_error(where + ": transients out of order");
        r.picks.push_back(p);
    }
    const std::vector<Line> lines = streamLines(cap, where);
    const std::vector<size_t> ev = vpEvents(lines, where);
    r.events = static_cast<long long>(ev.size());
    r.orphans = assignVp(r.picks, lines, ev);
    std::vector<bs::Detection> det;
    for (const auto& p : r.picks) det.emplace_back(p.t, p.strength);
    const bs::DrumScore today = bs::score_drums(det, labels, u.durationS, lagMs);
    const auto truth = bs::drum_pick_truth(det, labels, *today.lag_ms);
    for (size_t i = 0; i < r.picks.size(); i++) r.picks[i].truth = truth[i];
    r.fToday = today.drum_f;
    // The box scored the unrounded times; the capture keeps them to 0.1 ms, which can move a pick across the 50 ms
    // tolerance. So the check: the box's detection count exactly, and its drum F to within one true positive (2 / (picks
    // + hits)) plus its 4-decimal rounding; a run off by any of it is counted (offByOne).
    const long long boxDet = static_cast<long long>(cpl::number(drums, "detections", where + " score.drums"));
    const double oneTp = 2.0 / static_cast<double>(r.picks.size() + bs::drum_hits(labels.kicks, labels.snares).size());
    const double diff = std::fabs(r.fToday - r.fBox);
    r.offByOne = diff > 5e-5 + 1e-9;
    if (CPV_MUTANT != 8 && (boxDet != static_cast<long long>(r.picks.size()) || diff > oneTp + 5e-5 + 1e-9)) {
        char b[200];
        std::snprintf(b, sizeof b, "drum F %.4f on %zu picks doesn't reproduce the box's %.4f on %lld", r.fToday,
                      r.picks.size(), r.fBox, boxDet);
        r.error = b;
        return r;
    }
    for (int c = 0; c < 2; c++) r.fCut[c] = drumFAt(r.picks, CUTS[c], labels, u.durationS, lagMs);
    return r;
}

// ---- the statistics ----

// AUROC of `score` for true (1) against false (0): P(a true pick scores above a false one), a tie a half (Mann-Whitney
// by ranks with mid-ranks). NaN without both kinds.
inline double auroc(const std::vector<double>& score, const std::vector<int>& label) {
    if (score.size() != label.size()) throw std::runtime_error("auroc: scores against labels");
    std::vector<size_t> idx(score.size());
    for (size_t i = 0; i < idx.size(); i++) idx[i] = i;
    std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return score[a] < score[b]; });
    double rankSum = 0;
    long long nPos = 0, nNeg = 0;
    for (size_t i = 0; i < idx.size();) {
        size_t j = i;
        while (j < idx.size() && score[idx[j]] == score[idx[i]]) j++;
        // mid-rank of the tie group (ranks from 1); mutant 5: the group's top rank (a tie a win)
        const double rank = CPV_MUTANT == 5 ? static_cast<double>(j) : (static_cast<double>(i + 1 + j)) / 2.0;
        for (size_t k = i; k < j; k++)
            if (label[idx[k]]) rankSum += rank;
        i = j;
    }
    for (int l : label) (l ? nPos : nNeg)++;
    if (!nPos || !nNeg) return NAN;
    const double np = static_cast<double>(nPos), nn = static_cast<double>(nNeg);
    return (rankSum - np * (np + 1) / 2.0) / (np * nn);
}

// The picks the AUROC reads: a vp, and true or false (not on a minor hit).
struct Scored {
    std::vector<double> vp, strength;
    std::vector<int> truth;
    void add(const Run& r) {
        for (const auto& p : r.picks)
            if (p.state == VP_SET && p.truth != bs::PICK_MINOR) {
                vp.push_back(p.vp);
                strength.push_back(p.strength);
                truth.push_back(p.truth == bs::PICK_DRUM);
            }
    }
    void add(const Scored& o) {
        vp.insert(vp.end(), o.vp.begin(), o.vp.end());
        strength.insert(strength.end(), o.strength.begin(), o.strength.end());
        truth.insert(truth.end(), o.truth.begin(), o.truth.end());
    }
};

struct AurocCI {
    double vp = NAN, strength = NAN;           // pooled
    double vpLo = NAN, vpHi = NAN, dLo = NAN, dHi = NAN;   // 95% by-track bootstrap: vp's, and vp's minus strength's
};

// Pooled over tracks, with the by-track bootstrap (pls::N_BOOT resamples of the tracks with replacement, each drawn
// track's picks pooled; seeded as the studies' bootstrap).
inline AurocCI pooledAuroc(const std::vector<Scored>& perTrack, int nBoot = pls::N_BOOT, std::uint64_t seed = pls::SEED) {
    AurocCI out;
    if (perTrack.empty()) throw std::runtime_error("an AUROC of no tracks");
    Scored all;
    for (const auto& s : perTrack) all.add(s);
    out.vp = auroc(all.vp, all.truth);
    out.strength = auroc(all.strength, all.truth);
    blinky_scoring::SplitMix64 rng(seed);
    std::vector<double> a, d;
    const long long n = static_cast<long long>(perTrack.size());
    for (int b = 0; b < nBoot; b++) {
        Scored s;
        if (CPV_MUTANT == 6) {
            const long long m = static_cast<long long>(all.vp.size());
            for (long long k = 0; k < m; k++) {
                const size_t i = static_cast<size_t>(rng.integers(0, m));
                s.vp.push_back(all.vp[i]);
                s.strength.push_back(all.strength[i]);
                s.truth.push_back(all.truth[i]);
            }
        } else {
            for (long long k = 0; k < n; k++) s.add(perTrack[static_cast<size_t>(rng.integers(0, n))]);
        }
        const double x = auroc(s.vp, s.truth), y = auroc(s.strength, s.truth);
        if (std::isfinite(x)) a.push_back(x);
        if (std::isfinite(x) && std::isfinite(y)) d.push_back(x - y);
    }
    if (a.empty() || d.empty()) throw std::runtime_error("no bootstrap resample had both true and false picks");
    out.vpLo = pls::quantile(a, 0.025);
    out.vpHi = pls::quantile(a, 0.975);
    out.dLo = pls::quantile(d, 0.025);
    out.dHi = pls::quantile(d, 0.975);
    return out;
}

inline double pearson(const std::vector<double>& x, const std::vector<double>& y) {
    if (x.size() != y.size() || x.size() < 2) return NAN;
    const double mx = pls::mean(x), my = pls::mean(y);
    double sxy = 0, sxx = 0, syy = 0;
    for (size_t i = 0; i < x.size(); i++) {
        sxy += (x[i] - mx) * (y[i] - my);
        sxx += (x[i] - mx) * (x[i] - mx);
        syy += (y[i] - my) * (y[i] - my);
    }
    return sxx > 0 && syy > 0 ? sxy / std::sqrt(sxx * syy) : NAN;
}

// Run 1's and run 2's picks of one track on one chip, on the track clock (t - lag + seek), paired one-to-one within
// REPEAT_TOL_S (the drum score's matching, blinky_scoring::detail::match_sorted); of the pairs with a vp in both, the
// vp's correlation and the share kept or dropped alike at each cut-off.
struct Repeat {
    long long picks1 = 0, picks2 = 0, paired = 0, bothVp = 0;
    std::vector<double> v1, v2;   // the paired vp's (both set)
    long long agree[2] = {0, 0};
};

// The one-to-one pairing of run 1's (a) and run 2's (b) picks: on the track clock, within REPEAT_TOL_S (the drum
// score's matching, blinky_scoring::detail::match_sorted), in time order; ia[k] and ib[k] are pair k's picks.
inline long long matchRuns(const Run& a, const Run& b, std::vector<size_t>& ia, std::vector<size_t>& ib) {
    auto clock = [](const Run& r) {
        std::vector<double> t;
        for (const auto& p : r.picks) t.push_back(CPV_MUTANT == 7 ? p.t : p.t - r.lagS + r.seek);
        return t;
    };
    const std::vector<double> ta = clock(a), tb = clock(b);   // in pick order: sorted (the transients are)
    ia.clear();
    ib.clear();
    return bs::detail::match_sorted(ta, tb, REPEAT_TOL_S, &ib, &ia);
}

inline Repeat repeatPairs(const Run& a, const Run& b) {
    Repeat out;
    out.picks1 = static_cast<long long>(a.picks.size());
    out.picks2 = static_cast<long long>(b.picks.size());
    std::vector<size_t> ia, ib;
    out.paired = matchRuns(a, b, ia, ib);
    for (size_t k = 0; k < ib.size(); k++) {
        const Pick& p = a.picks[ia[k]];
        const Pick& q = b.picks[ib[k]];
        if (p.state != VP_SET || q.state != VP_SET) continue;
        out.bothVp++;
        out.v1.push_back(p.vp);
        out.v2.push_back(q.vp);
        for (int c = 0; c < 2; c++) out.agree[c] += (p.vp < CUTS[c]) == (q.vp < CUTS[c]);
    }
    return out;
}

// ---- one chip's study (the rules registered in the design note before the numbers) ----

struct ChipStudy {
    std::string chip;
    std::vector<std::string> tracks;
    std::vector<double> fToday, fCut[2];   // per track, the mean over its runs
    std::vector<double> aurocVp, aurocStrength;   // per track, its runs' picks pooled
    AurocCI pooled;
    pls::Summary gain[2];                  // fCut[c] - fToday
    long long picks = 0, set = 0, none = 0, noLine = 0, minor = 0, events = 0, orphans = 0;
    std::map<long long, long long> delays; // an event's sf - its pick's frame
    // repeats (tracks with runs 1 and 2)
    std::vector<std::string> repTracks;
    std::vector<double> gain1[2], gain2[2], auroc1, auroc2;
    long long repPicks = 0, repPaired = 0, repBoth = 0, repAgree[2] = {0, 0};
    double repVpR = NAN;
    int withinVp = 0, withinStrength = 0, withinN = 0;

    double share(long long a, long long b) const { return b ? static_cast<double>(a) / static_cast<double>(b) : NAN; }
    double agreeShare(int c) const { return share(repAgree[c], repBoth); }
    double gainR(int c) const { return pearson(gain1[c], gain2[c]); }
    // the registered rule
    bool readable() const { return share(set, picks) >= 0.90 && share(orphans, events) <= 0.01; }
    bool separates() const { return pooled.dLo > 0 && withinVp >= 16; }
    bool helps() const { return gain[0].lo > 0; }
    bool consistent() const { return agreeShare(0) >= 0.90 && gainR(0) >= 0.7; }
};

inline ChipStudy study(const std::vector<Run>& runs, const std::string& chip) {
    ChipStudy s;
    s.chip = chip;
    std::map<std::string, std::vector<const Run*>> byTrack;
    for (const auto& r : runs) {
        if (r.chip != chip) continue;
        if (r.error) throw std::runtime_error(r.track + " run " + std::to_string(r.run) + " on " + chip + ": " + *r.error);
        byTrack[r.track].push_back(&r);
    }
    std::vector<Scored> perTrack;
    std::vector<double> v1, v2;
    for (auto& [t, rs] : byTrack) {
        std::sort(rs.begin(), rs.end(), [](const Run* a, const Run* b) { return a->run < b->run; });
        s.tracks.push_back(t);
        std::vector<double> ft, fc[2];
        Scored sc;
        for (const Run* r : rs) {
            ft.push_back(r->fToday);
            for (int c = 0; c < 2; c++) fc[c].push_back(r->fCut[c]);
            sc.add(*r);
            s.picks += static_cast<long long>(r->picks.size());
            s.set += r->count(VP_SET);
            s.none += r->count(VP_NONE);
            s.noLine += r->count(VP_NO_LINE);
            for (const auto& p : r->picks) {
                s.minor += p.truth == bs::PICK_MINOR;
                if (p.state == VP_SET) s.delays[p.delay]++;
            }
            s.events += r->events;
            s.orphans += r->orphans;
        }
        s.fToday.push_back(pls::mean(ft));
        for (int c = 0; c < 2; c++) s.fCut[c].push_back(pls::mean(fc[c]));
        s.aurocVp.push_back(auroc(sc.vp, sc.truth));
        s.aurocStrength.push_back(auroc(sc.strength, sc.truth));
        if (std::isfinite(s.aurocVp.back())) {
            s.withinN++;
            s.withinVp += s.aurocVp.back() > 0.5;
            s.withinStrength += s.aurocStrength.back() > 0.5;
        }
        perTrack.push_back(std::move(sc));
        // the repeat: runs 1 and 2
        const Run *r1 = nullptr, *r2 = nullptr;
        for (const Run* r : rs) {
            if (r->run == 1) r1 = r;
            if (r->run == 2) r2 = r;
        }
        if (r1 && r2) {
            s.repTracks.push_back(t);
            for (int c = 0; c < 2; c++) {
                s.gain1[c].push_back(r1->fCut[c] - r1->fToday);
                s.gain2[c].push_back(r2->fCut[c] - r2->fToday);
            }
            Scored a, b;
            a.add(*r1);
            b.add(*r2);
            s.auroc1.push_back(auroc(a.vp, a.truth));
            s.auroc2.push_back(auroc(b.vp, b.truth));
            const Repeat rp = repeatPairs(*r1, *r2);
            s.repPicks += rp.picks1;
            s.repPaired += rp.paired;
            s.repBoth += rp.bothVp;
            for (int c = 0; c < 2; c++) s.repAgree[c] += rp.agree[c];
            v1.insert(v1.end(), rp.v1.begin(), rp.v1.end());
            v2.insert(v2.end(), rp.v2.begin(), rp.v2.end());
        }
    }
    if (s.tracks.empty()) throw std::runtime_error("no run on " + chip);
    s.pooled = pooledAuroc(perTrack);
    for (int c = 0; c < 2; c++) s.gain[c] = pls::summarize(s.fCut[c], s.fToday);
    s.repVpR = pearson(v1, v2);   // the paired picks' vp, pooled over tracks
    return s;
}

// ---- why paired picks flip across the cut-off (section 6, step 3's follow-up; registered before its numbers) ----
//
// A pair (matchRuns' pairing, a vp in both picks) flips when one pick's vp is below the cut-off 0.1 and the other's
// isn't. Measured per chip, and on both chips together (a track's pairs on both chips one unit of the bootstrap):
//   agreement  the share of pairs that don't flip, with its 95% bootstrap interval by track (pls::N_BOOT, seed 0).
//   boundary   per pick |vp - 0.1|, flipping pairs against stable ones (quartiles); the share of flips with both vp in
//              [0.05, 0.2]. The flip rate that one homogeneous noise predicts: on the logit, a pick is its pair's true
//              value plus noise of one spread for every pick, so a pair's mean m and difference D are independent and
//              the pair flips when |D| > 2 |m - c| (c = logit 0.1): P(flip | m) = 2 (1 - Phi(2 |m - c| / sd(D))),
//              summed over the pairs at their own m; sd(D) robust (1.4826 MAD) and plain (n - 1). Observed minus
//              predicted (robust), with its interval by track.
//   drift      the autocorrelation of D at lags 1 and 16 along each track's pairs in time order, centred on that
//              track's mean D (lag 1 with its interval by track); P(flip) after a flipped pair against after a stable
//              one; the flip rate by time from the run's start (< 10 s, 10-30 s, >= 30 s) and with or without an
//              unpartnered pick (either run) in the 2 s before the pair on the track clock; per-track flip rates.
//   truth      pairs by their two picks' truth: both on a hit, both false, one on a hit and one false, a minor hit in
//              either; per class its share of the flips and its flip rate.
//   offset     the flip rate by |run 2's time - run 1's| on the track clock: <= 8 ms, 8-16 ms, 16-32 ms.
//   cost       drum F at 0.1 against each run with its flipped pairs' picks decided by truth (kept iff on a hit: the
//              most the flips can cost; a minor hit's pick unchanged) and by the pair's mean vp (consistent, with no
//              new information): per track the mean over its runs, the change's mean with its paired bootstrap
//              interval by track. Hits lost to flips (the dropped pick of a flipped pair on a hit) and false picks
//              kept by them (the kept pick false).
//   baselines  the picker's own repeat: the Dice of the picks, 2 P / (n1 + n2) (P pairs), and of the true picks;
//              the same after the cut-off (Dice of the picks kept, and of the true picks kept; a pick without a vp is
//              kept, as drumFAt). A strength cut-off matched to vp's drop rate per track: that track's paired picks'
//              strength quantile at the share of them vp drops, and its agreement on the same pairs.
// Must-fail mutants: 9 a vp exactly at the cut-off counted as dropped in a flip, 10 the noise model without its factor
// 2, 11 the autocorrelation over the tracks strung together on one mean, 12 the agreement's bootstrap resamples pairs,
// 13 the truth decision applied to every pair, 14 a pick without a vp dropped in the kept counts, 15 the strength
// quantile over every pick of both runs, 16 the unpartnered window after the pair.

constexpr double FLIP_CUT = CUTS[0];
constexpr double VP_UNIT = 0.0005;                 // half the stream's last decimal: a vp of 0 or 1 read this far in
constexpr double NEAR_LO = 0.05, NEAR_HI = 0.2;    // within a factor 2 of the cut-off
constexpr double BEFORE_S = 2.0;                   // an unpartnered pick this long before a pair
constexpr double TIME_EDGES[2] = {10.0, 30.0};     // s from the run's start
constexpr double DT_EDGES[2] = {0.008, 0.016};     // |the pair's offset| on the track clock
constexpr int ACF_FAR = 16;
enum PairClass : int { PC_HIT = 0, PC_FALSE = 1, PC_MIXED = 2, PC_MINOR = 3, PC_N = 4 };
constexpr const char* PC_NAMES[PC_N] = {"both on a hit", "both false", "one on a hit, one false", "a minor hit"};

inline bool flipDropped(double vp) { return CPV_MUTANT == 9 ? vp <= FLIP_CUT : vp < FLIP_CUT; }
inline double logitVp(double v) {
    const double x = std::min(std::max(v, VP_UNIT), 1.0 - VP_UNIT);
    return std::log(x / (1.0 - x));
}
inline double normCdf(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }

struct PairRec {
    double t = 0, tc = 0;                              // run 1's pick: s from the run's start; on the track clock
    double vp1 = 0, vp2 = 0, s1 = 0, s2 = 0, dt = 0;   // dt: run 2's pick - run 1's on the track clock (s)
    int truth1 = bs::PICK_FALSE, truth2 = bs::PICK_FALSE;
    bool unpBefore = false;   // an unpartnered pick (either run) in the BEFORE_S before tc
    bool sFlip = false;       // the matched strength cut-off flips it (flipSeq)
    bool flip() const { return flipDropped(vp1) != flipDropped(vp2); }
    double d() const { return logitVp(vp1) - logitVp(vp2); }
    double m() const { return 0.5 * (logitVp(vp1) + logitVp(vp2)); }
    int cls() const {
        if (truth1 == bs::PICK_MINOR || truth2 == bs::PICK_MINOR) return PC_MINOR;
        if (truth1 == bs::PICK_DRUM && truth2 == bs::PICK_DRUM) return PC_HIT;
        if (truth1 == bs::PICK_FALSE && truth2 == bs::PICK_FALSE) return PC_FALSE;
        return PC_MIXED;
    }
};

// One track's two runs on one chip: the pairs with a vp in both (time order), the counts the Dice read, drum F.
struct FlipSeq {
    std::string track, chip;
    std::vector<PairRec> pairs;
    long long n1 = 0, n2 = 0, paired = 0;                   // picks; pairs
    long long t1 = 0, t2 = 0, pairedTrue = 0;               // true picks; pairs of two true picks
    long long k1 = 0, k2 = 0, pairedKept = 0;               // picks kept at the cut-off; pairs of two kept
    long long kt1 = 0, kt2 = 0, pairedKeptTrue = 0;         // true picks kept; pairs of two of them
    long long hitsLost = 0, falseKept = 0;
    double strengthCut = NAN;
    double fCut = NAN, fOracle = NAN, fMean = NAN;          // the mean over the two runs
};

// A pick kept at the cut-off (drumFAt's rule: a pick without a vp is kept).
inline std::vector<char> keptAt(const Run& r) {
    std::vector<char> k;
    for (const auto& p : r.picks) k.push_back(p.state == VP_SET ? !(p.vp < FLIP_CUT) : CPV_MUTANT != 14);
    return k;
}

inline double drumFKept(const Run& r, const std::vector<char>& keep) {
    if (!r.labels) throw std::runtime_error(r.track + " run " + std::to_string(r.run) + ": no labels to re-score");
    std::vector<bs::Detection> det;
    for (size_t i = 0; i < r.picks.size(); i++)
        if (keep[i]) det.emplace_back(r.picks[i].t, r.picks[i].strength);
    return bs::score_drums(det, *r.labels, r.durationS, r.lagMs).drum_f;
}

inline FlipSeq flipSeq(const Run& a, const Run& b) {
    FlipSeq s;
    s.track = a.track;
    s.chip = a.chip;
    std::vector<size_t> ia, ib;
    s.paired = matchRuns(a, b, ia, ib);
    s.n1 = static_cast<long long>(a.picks.size());
    s.n2 = static_cast<long long>(b.picks.size());
    std::vector<char> pa(a.picks.size(), 0), pb(b.picks.size(), 0);
    for (size_t k = 0; k < ia.size(); k++) pa[ia[k]] = pb[ib[k]] = 1;
    std::vector<double> unp;   // the unpartnered picks on the track clock
    for (size_t i = 0; i < a.picks.size(); i++)
        if (!pa[i]) unp.push_back(a.picks[i].t - a.lagS + a.seek);
    for (size_t i = 0; i < b.picks.size(); i++)
        if (!pb[i]) unp.push_back(b.picks[i].t - b.lagS + b.seek);
    std::sort(unp.begin(), unp.end());
    const std::vector<char> ka = keptAt(a), kb = keptAt(b);
    for (const Run* r : {&a, &b})
        if (std::fabs(drumFKept(*r, r == &a ? ka : kb) - r->fCut[0]) > 1e-12)
            throw std::runtime_error(r->track + " run " + std::to_string(r->run) + ": the kept picks don't give fCut");
    auto isHit = [](const Pick& p) { return p.truth == bs::PICK_DRUM; };
    for (size_t i = 0; i < a.picks.size(); i++) {
        s.t1 += isHit(a.picks[i]);
        s.k1 += ka[i];
        s.kt1 += ka[i] && isHit(a.picks[i]);
    }
    for (size_t i = 0; i < b.picks.size(); i++) {
        s.t2 += isHit(b.picks[i]);
        s.k2 += kb[i];
        s.kt2 += kb[i] && isHit(b.picks[i]);
    }
    std::vector<char> oa = ka, ob = kb, ma = ka, mb = kb;
    auto byTruth = [](const Pick& p, char now) { return p.truth == bs::PICK_MINOR ? now : static_cast<char>(p.truth == bs::PICK_DRUM); };
    for (size_t k = 0; k < ia.size(); k++) {
        const Pick& p = a.picks[ia[k]];
        const Pick& q = b.picks[ib[k]];
        const bool hp = isHit(p), hq = isHit(q), kp = ka[ia[k]], kq = kb[ib[k]];
        s.pairedTrue += hp && hq;
        s.pairedKept += kp && kq;
        s.pairedKeptTrue += kp && kq && hp && hq;
        if (p.state != VP_SET || q.state != VP_SET) continue;
        PairRec r;
        r.t = p.t;
        r.tc = p.t - a.lagS + a.seek;
        r.dt = (q.t - b.lagS + b.seek) - r.tc;
        r.vp1 = p.vp;
        r.vp2 = q.vp;
        r.s1 = p.strength;
        r.s2 = q.strength;
        r.truth1 = p.truth;
        r.truth2 = q.truth;
        const auto lo = CPV_MUTANT == 16 ? std::upper_bound(unp.begin(), unp.end(), r.tc)
                                         : std::lower_bound(unp.begin(), unp.end(), r.tc - BEFORE_S);
        r.unpBefore = CPV_MUTANT == 16 ? lo != unp.end() && *lo <= r.tc + BEFORE_S : lo != unp.end() && *lo < r.tc;
        if (r.flip()) {
            const bool aDropped = !kp;
            s.hitsLost += isHit(aDropped ? p : q);
            s.falseKept += (aDropped ? q : p).truth == bs::PICK_FALSE;
            const char keep = 0.5 * (p.vp + q.vp) >= FLIP_CUT;
            ma[ia[k]] = mb[ib[k]] = keep;
        }
        if (r.flip() || CPV_MUTANT == 13) {
            oa[ia[k]] = byTruth(p, oa[ia[k]]);
            ob[ib[k]] = byTruth(q, ob[ib[k]]);
        }
        s.pairs.push_back(r);
    }
    // the strength cut-off matched to vp's drop rate on this track's pairs
    std::vector<double> str;
    long long drops = 0;
    for (const auto& r : s.pairs) {
        str.push_back(r.s1);
        str.push_back(r.s2);
        drops += (r.vp1 < FLIP_CUT) + (r.vp2 < FLIP_CUT);
    }
    if (CPV_MUTANT == 15) {
        str.clear();
        for (const auto& p : a.picks) str.push_back(p.strength);
        for (const auto& p : b.picks) str.push_back(p.strength);
    }
    if (!s.pairs.empty()) {
        s.strengthCut = pls::quantile(str, static_cast<double>(drops) / (2.0 * static_cast<double>(s.pairs.size())));
        for (auto& r : s.pairs) r.sFlip = (r.s1 < s.strengthCut) != (r.s2 < s.strengthCut);
    }
    s.fCut = 0.5 * (a.fCut[0] + b.fCut[0]);
    s.fOracle = 0.5 * (drumFKept(a, oa) + drumFKept(b, ob));
    s.fMean = 0.5 * (drumFKept(a, ma) + drumFKept(b, mb));
    return s;
}

// The statistics the bootstrap redraws, over a set of track sequences.
struct FlipStats {
    long long pairs = 0, flips = 0;
    double agree = NAN, sdRobust = NAN, sdPlain = NAN, predRobust = NAN, predPlain = NAN;   // predicted flip rates
    double acf1 = NAN, acfFar = NAN, afterFlip = NAN, afterStable = NAN;
};

inline double medianOf(std::vector<double> x) { return pls::quantile(std::move(x), 0.5); }

inline FlipStats flipStats(const std::vector<const FlipSeq*>& seqs) {
    FlipStats f;
    std::vector<std::vector<double>> ds;   // D per sequence
    std::vector<double> all, ms;
    long long nAfterF = 0, fAfterF = 0, nAfterS = 0, fAfterS = 0;
    for (const FlipSeq* s : seqs) {
        ds.emplace_back();
        for (size_t i = 0; i < s->pairs.size(); i++) {
            const PairRec& r = s->pairs[i];
            f.pairs++;
            f.flips += r.flip();
            ds.back().push_back(r.d());
            all.push_back(r.d());
            ms.push_back(r.m());
            if (i) {
                if (s->pairs[i - 1].flip()) nAfterF++, fAfterF += r.flip();
                else nAfterS++, fAfterS += r.flip();
            }
        }
    }
    if (!f.pairs) return f;
    f.agree = 1.0 - static_cast<double>(f.flips) / static_cast<double>(f.pairs);
    f.afterFlip = nAfterF ? static_cast<double>(fAfterF) / static_cast<double>(nAfterF) : NAN;
    f.afterStable = nAfterS ? static_cast<double>(fAfterS) / static_cast<double>(nAfterS) : NAN;
    const double med = medianOf(all);
    std::vector<double> dev;
    for (double d : all) dev.push_back(std::fabs(d - med));
    f.sdRobust = 1.4826 * medianOf(dev);
    if (all.size() > 1) {
        const double mu = pls::mean(all);
        double ss = 0;
        for (double d : all) ss += (d - mu) * (d - mu);
        f.sdPlain = std::sqrt(ss / static_cast<double>(all.size() - 1));
    }
    const double c = logitVp(FLIP_CUT), k = CPV_MUTANT == 10 ? 1.0 : 2.0;
    auto predict = [&](double sd) -> double {
        if (!(sd > 0)) return NAN;
        double p = 0;
        for (double m : ms) p += 2.0 * (1.0 - normCdf(k * std::fabs(m - c) / sd));
        return p / static_cast<double>(ms.size());
    };
    f.predRobust = predict(f.sdRobust);
    f.predPlain = predict(f.sdPlain);
    if (CPV_MUTANT == 11) {   // the tracks strung together, one mean
        std::vector<double> one;
        for (const auto& d : ds) one.insert(one.end(), d.begin(), d.end());
        ds.assign(1, one);
    }
    double num1 = 0, numFar = 0, den = 0;
    for (const auto& d : ds) {
        if (d.empty()) continue;
        const double mu = pls::mean(d);
        for (size_t i = 0; i < d.size(); i++) {
            den += (d[i] - mu) * (d[i] - mu);
            if (i + 1 < d.size()) num1 += (d[i] - mu) * (d[i + 1] - mu);
            if (i + ACF_FAR < d.size()) numFar += (d[i] - mu) * (d[i + ACF_FAR] - mu);
        }
    }
    if (den > 0) {
        f.acf1 = num1 / den;
        f.acfFar = numFar / den;
    }
    return f;
}

struct FlipReport {
    std::string name;
    FlipStats all;
    double agreeLo = NAN, agreeHi = NAN, excessLo = NAN, excessHi = NAN, acf1Lo = NAN, acf1Hi = NAN;
    double distFlip[3] = {NAN, NAN, NAN}, distStable[3] = {NAN, NAN, NAN};   // |vp - cut| quartiles, per pick
    long long nearFlips = 0;   // flips with both vp in [NEAR_LO, NEAR_HI]
    long long timeN[3] = {0, 0, 0}, timeF[3] = {0, 0, 0}, unpN[2] = {0, 0}, unpF[2] = {0, 0};
    long long dtN[3] = {0, 0, 0}, dtF[3] = {0, 0, 0}, clsN[PC_N] = {0, 0, 0, 0}, clsF[PC_N] = {0, 0, 0, 0};
    long long sFlips = 0;
    long long n1 = 0, n2 = 0, paired = 0, t1 = 0, t2 = 0, pairedTrue = 0, k1 = 0, k2 = 0, pairedKept = 0, kt1 = 0,
              kt2 = 0, pairedKeptTrue = 0, hitsLost = 0, falseKept = 0;
    std::vector<std::string> tracks;
    std::vector<double> trackAgree, fCut, fOracle, fMean;   // per track (its sequences' mean)
    pls::Summary costOracle, costMean;                      // fOracle - fCut, fMean - fCut
    static double dice(long long m, long long a, long long b) {
        return a + b ? 2.0 * static_cast<double>(m) / static_cast<double>(a + b) : NAN;
    }
    double dicePicks() const { return dice(paired, n1, n2); }
    double diceTrue() const { return dice(pairedTrue, t1, t2); }
    double diceKept() const { return dice(pairedKept, k1, k2); }
    double diceKeptTrue() const { return dice(pairedKeptTrue, kt1, kt2); }
};

// `groups`: per track, its sequences (one per chip in the report). The bootstrap redraws whole tracks.
inline FlipReport flipReport(const std::string& name, const std::vector<std::vector<const FlipSeq*>>& groups,
                             int nBoot = pls::N_BOOT, std::uint64_t seed = pls::SEED) {
    FlipReport out;
    out.name = name;
    std::vector<const FlipSeq*> flat;
    for (const auto& g : groups) {
        if (g.empty()) throw std::runtime_error("a track with no sequence");
        flat.insert(flat.end(), g.begin(), g.end());
        long long n = 0, fl = 0;
        double fc = 0, fo = 0, fm = 0;
        for (const FlipSeq* s : g) {
            for (const auto& r : s->pairs) n++, fl += r.flip();
            fc += s->fCut;
            fo += s->fOracle;
            fm += s->fMean;
        }
        const double k = static_cast<double>(g.size());
        out.tracks.push_back(g[0]->track);
        out.trackAgree.push_back(n ? 1.0 - static_cast<double>(fl) / static_cast<double>(n) : NAN);
        out.fCut.push_back(fc / k);
        out.fOracle.push_back(fo / k);
        out.fMean.push_back(fm / k);
    }
    out.all = flipStats(flat);
    if (!out.all.pairs) throw std::runtime_error(name + ": no pairs with a vp in both");
    std::vector<double> dF, dS;
    for (const FlipSeq* s : flat) {
        out.n1 += s->n1, out.n2 += s->n2, out.paired += s->paired;
        out.t1 += s->t1, out.t2 += s->t2, out.pairedTrue += s->pairedTrue;
        out.k1 += s->k1, out.k2 += s->k2, out.pairedKept += s->pairedKept;
        out.kt1 += s->kt1, out.kt2 += s->kt2, out.pairedKeptTrue += s->pairedKeptTrue;
        out.hitsLost += s->hitsLost, out.falseKept += s->falseKept;
        for (const auto& r : s->pairs) {
            const bool fl = r.flip();
            auto& dist = fl ? dF : dS;
            dist.push_back(std::fabs(r.vp1 - FLIP_CUT));
            dist.push_back(std::fabs(r.vp2 - FLIP_CUT));
            if (fl) {
                auto near = [](double v) { return v >= NEAR_LO && v <= NEAR_HI; };
                out.nearFlips += near(r.vp1) && near(r.vp2);
            }
            const int tb = r.t < TIME_EDGES[0] ? 0 : (r.t < TIME_EDGES[1] ? 1 : 2);
            out.timeN[tb]++, out.timeF[tb] += fl;
            out.unpN[r.unpBefore]++, out.unpF[r.unpBefore] += fl;
            const double adt = std::fabs(r.dt);
            const int db = adt <= DT_EDGES[0] ? 0 : (adt <= DT_EDGES[1] ? 1 : 2);
            out.dtN[db]++, out.dtF[db] += fl;
            out.clsN[r.cls()]++, out.clsF[r.cls()] += fl;
            out.sFlips += r.sFlip;
        }
    }
    for (int q = 0; q < 3; q++) {
        if (!dF.empty()) out.distFlip[q] = pls::quantile(dF, 0.25 * (q + 1));
        if (!dS.empty()) out.distStable[q] = pls::quantile(dS, 0.25 * (q + 1));
    }
    out.costOracle = pls::summarize(out.fOracle, out.fCut);
    out.costMean = pls::summarize(out.fMean, out.fCut);
    // the bootstrap by track
    blinky_scoring::SplitMix64 rng(seed);
    std::vector<double> ag, ex, ac;
    const long long n = static_cast<long long>(groups.size());
    std::vector<PairRec> allPairs;
    for (const FlipSeq* s : flat) allPairs.insert(allPairs.end(), s->pairs.begin(), s->pairs.end());
    for (int b = 0; b < nBoot; b++) {
        std::vector<const FlipSeq*> draw;
        FlipSeq pooled;   // mutant 12's pick-level draw
        if (CPV_MUTANT == 12) {
            const long long m = static_cast<long long>(allPairs.size());
            for (long long k = 0; k < m; k++) pooled.pairs.push_back(allPairs[static_cast<size_t>(rng.integers(0, m))]);
            draw.push_back(&pooled);
        } else {
            for (long long k = 0; k < n; k++) {
                const auto& g = groups[static_cast<size_t>(rng.integers(0, n))];
                draw.insert(draw.end(), g.begin(), g.end());
            }
        }
        const FlipStats f = flipStats(draw);
        if (!f.pairs) continue;
        ag.push_back(f.agree);
        if (std::isfinite(f.predRobust)) ex.push_back((1.0 - f.agree) - f.predRobust);
        if (std::isfinite(f.acf1)) ac.push_back(f.acf1);
    }
    if (ag.empty()) throw std::runtime_error(name + ": no bootstrap resample had pairs");
    out.agreeLo = pls::quantile(ag, 0.025);
    out.agreeHi = pls::quantile(ag, 0.975);
    if (!ex.empty()) out.excessLo = pls::quantile(ex, 0.025), out.excessHi = pls::quantile(ex, 0.975);
    if (!ac.empty()) out.acf1Lo = pls::quantile(ac, 0.025), out.acf1Hi = pls::quantile(ac, 0.975);
    return out;
}

// Every chip's sequences (tracks with runs 1 and 2), chip by chip in name order, tracks in name order.
inline std::vector<FlipSeq> flipSeqs(const std::vector<Run>& runs) {
    std::map<std::pair<std::string, std::string>, std::pair<const Run*, const Run*>> by;   // (chip, track)
    for (const auto& r : runs) {
        if (r.error) throw std::runtime_error(r.track + " run " + std::to_string(r.run) + " on " + r.chip + ": " + *r.error);
        auto& slot = by[{r.chip, r.track}];
        if (r.run == 1) slot.first = &r;
        if (r.run == 2) slot.second = &r;
    }
    std::vector<FlipSeq> out;
    for (const auto& [key, rr] : by)
        if (rr.first && rr.second) out.push_back(flipSeq(*rr.first, *rr.second));
    return out;
}

}  // namespace cpv
