#pragma once
// The pattern lock signal for the LEDs (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.27; reported, and its
// lock state read by the vote's memory, VoteMemory.h).
//
// Held by RhythmSignals, which feeds it: every frame (the ring of the gated kick events advances), each kick event
// (its frame's bit set), each rejection by the kick evidence (the event's bit cleared: the kick gate), each snare
// stage D event (K_snare's train), and each cycle report (the check of the cycle that ended, then the next
// cycle's predicted hits). Nothing reads it but the stream and the host harness.
//
// Predicted hits (plan 4.27, "The candidates"; the rule is selected at run time, the chips run DEFAULT_VARIANT):
//   K         the fold's rule (AudioTracker::updatePlpAnalysis's: up to 12 epochs of the cycle's period before its
//             start, within 792 frames; per bin the Winsorized, recency-weighted mean (decay 0.2 per epoch, the first
//             minimum and maximum epoch left out from 4 epochs on), its CV blend toward the fold's mean, min-max) on an
//             impulse train of the gated kick events; the predicted bins are the pattern's local maxima >= 0.5, one
//             per match window (of two closer than 50 ms on the cycle's circle, the higher; plan §7 item 7b)
//   K_FREEZE  K with the epochs inside a break skipped (no event within the epoch +-1 frame, and the events either side
//             at least 2 s apart, the present standing in for the next event): the pattern is held through a break;
//             the skipped epochs don't count toward the 792 frames, the reach is at most 30 s; without a break it is K
//   K_HOLD    K whose reported pattern switches only when the new one has come twice in a row at an unchanged period
//             (the same bins, the period within 4%); patterns are the same when every bin of each has one of the
//             other within +-1 bin
//   K_SNARE   K on snare stage D's events alone. Through the mic that score fires on kicks and snares alike (82% of its
//             events on one or the other), and the kick events only blurred the pattern (plan §9, 2026-12-14; until then
//             the train was both). Its lock is checked against both kinds of event, below.
//   K_SOFT    the fold's rule on every candidate the snare score decides and scores, each weighted by the hit score's p
//             (its second set of weights, fitted to any labelled kick or snare: SnareScore::pHit), folded over the
//             multiple of the cycle's period that is 1.5-3 s (the bar: barMultiple, powers of two; the period itself
//             when it is longer), read over the cycle in force: the bar fold's predicted bins (the peak rule and one per
//             match window, at the bar's period) before the cycle's own period, each on the cycle's nearest bin, then
//             one per match window on the cycle's circle. More
//             recall pays only with a bar-long memory and the reverse (plan §9, 2026-12-14: "Recall and a bar-long
//             memory, together", "The hit score's soft fold"). Its lock is checked as K_SNARE's.
//   K_GATE    K_SOFT's mask while the tracker's period flaps, else K_SNARE's: the switch rate (switchRate()) is a leaky
//             count of cycle reports whose period differs from the previous cycle's by more than 4% (decay SW_TAU, 30 s),
//             per minute, and K_SOFT is read while it is at least SW_RATE (10 a minute). The tracker takes each
//             decision's best candidate with no hold (AudioTracker::acfDecide): on the 18 reviews the steady tracks
//             switch 0-7 times a minute and the broken-beat ones 13-40, and those are the two groups on which K_SNARE
//             (sparse events on the beat) and K_SOFT (more recall over a bar) each win (plan §9, "Where in time the lock
//             is lost" and "The switch rate as the choice", 2026-12-15; Davies & Plumbley 2007 likewise keep their
//             context-dependent state only while the tracker's observations stay consistent). The rate is the tracker's
//             own state, so it favours neither variant. Its lock is checked as K_SNARE's.
//   K_MEM     the memories combined by their certainty (plan 5.3, "as designed", 2026-12-24; IDyOM's rule, from its code:
//             github.com/mtpearce/idyom mvs/prediction-sets.lisp and mvs/params.lisp; Pearce, Conklin & Wiggins, CMMR
//             2004, LNCS 3310, 2005, found the weighted geometric mean better than the arithmetic). Over the cycle in
//             force (nb bins at offsetQ), each memory present gives a per-bin hit probability p_m(j) in (0, 1):
//               F   the lock's own fold, on the train K_GATE reads at this report (stage D's events, or K_SOFT's
//                   candidates by p while the gate reads K_SOFT; read at the cycle's own period, not the bar, so every
//                   memory is on one grid), as counts (S3's estimator): h_r(j) the train's largest value x max(0, 1 -
//                   |d| / 2), d the frame's distance (frames) from the bin's position in epoch r (an event on the bin
//                   counts 1, a frame off 0.5, two frames off 0: a tolerance for jitter with one peak at the event's own
//                   frame), unweighted; p_F = (sum_r h_r + 0.5) / (E + 1). Absent under 2 epochs.
//               S3  RhythmSignals' section memory (kick events), read after it learned the cycle that ended, through a
//                   read-only view (MemoryView): its p at the S3 bin S3 would learn an event at bin j's phase into
//                   (lround(j nbS3 / nb), the last half bin wrapping to bin 0, as scoreCycle places events). Present only
//                   with counts and its cycle within 4% of the cycle in force (else it predicts another cycle).
//               T   the templates (SeedTemplates.h; host switch memTemplates(), off: they are 4/4 bar priors): the row
//                   of highest cosine with F's counts resampled to 16 bins (AudioTracker's resampling), used above 0.5
//                   (the seeding rule); p_T = (2 t / max t + 0.5) / 3, t resampled onto nb. Needs F.
//               C   4b's slot cache in MEM mode (SlotCache.h, plan 5.3d; a host switch, off on the chips): the recalled
//                   section, an earlier S3 posterior that predicted S3's last cycles better than S3 itself, passed in while
//                   that holds; its level's p at the slot bin of bin j's phase (lround(j nbSlot / nb), wrapping, as S3's),
//                   present only with its cycle within 4% of the cycle in force. Its weight (memWeight(3)) is the rest of
//                   1 after the others' stored weights.
//             Weights per memory per cycle: H_rel = the mean binary entropy
//             of its p over the bins (bits; H_max 1 bit a bin), w = max(H_rel, MEM_H_FLOOR)^(-b), b = memBias() (the
//             setting plmembias, 0..16, default 7: IDyOM's STM-LTM default; the floor stands in for its safe-expt;
//             normalised in the log domain, so no power overflows). Per bin, geometric over {hit, no hit}: g1 =
//             sum (w/W) ln p, g0 = sum (w/W) ln(1 - p), p = 1 / (1 + e^(g0 - g1)); one memory present: its p exactly; none: nothing predicted. Read as the lock
//             reads a fold (min-max, the peak rule, one per match window; no CV blend: p carries the evidence), checked
//             as K_SNARE's. (Until 2026-12-24, before any number, F's count was a box, any value within +-1 frame
//             counting 1: an exactly repeated hit made a 2-3 bin plateau and the peak rule took its last bin, a frame
//             late.) The memories present and their weights are host outputs (memories(), memWeight()); the stream's
//             record is unchanged.
//   K_Q       K_SOFT's mask while the trust Q is below Q_SOFT (0.5), else K_SNARE's (plan 5.3b, designed 2026-12-25
//             before any number): K_GATE's choice, with the trust in place of the switch rate, the proxy it stands
//             for. Q is RhythmSignals' (plan 4.11: the min of the monotone maps from fold peakiness and repPred to
//             P(the pattern prediction holds), falling at once, rising with a 2 s time constant) at the cycle report,
//             passed in (TrustView); no Q yet: K_SNARE (K_GATE's choice at a rate of 0). 0.5 is the maps' decision
//             point at equal costs (they are fitted as a probability), never tuned. The precedents: Degara et al.,
//             IEEE TASLP 20(1), 2012 (act on an estimate of the tracker's reliability) and Zapata, Davies & Gomez,
//             IEEE/ACM TASLP 22(4), 2014 (choose among a committee). The choice (qSoft()) is kept for every variant,
//             as the switch rate is. Host only, the screen's secondary gates (qGate(), a function-local static the
//             chips never set: they run QG_Q): the gate from one map alone (repPred's or peakiness's map value at the
//             report as RhythmSignals computed it, without Q's rise filter, which applies to Q only; no value: K_SNARE),
//             and Q with the switch rate (either: rate >= SW_RATE or Q < Q_SOFT; both: the two). Its lock is checked as
//             K_SNARE's.
// The lock (label-free, causal): the predicted hits (each cycle's bins, from its start to the next cycle's) and the
// gated kick events are matched one to one within +-50 ms as one stream: at each cycle report the items up to the
// report frame are added in time order; a run of items closer than 50 ms to each other is settled (closest pairs
// first, then augmenting paths) once no later item can join it, and a run still open at the report waits for the next
// one. A pair is a hit (1), an unmatched prediction or event a miss (0), in time order (a hit before a miss at the
// same time), into a 16-outcome history. K_SNARE's predictions are matched to the gated kick events and stage D's events
// together, a kick within 3 frames (48 ms) of a stage D event being the same hit, counted once. Stage D decides an event
// 2 frames after its frame, so that check stops LATE (5) frames before the report, where every event and every pair is
// known; the last frames wait for the next report. The lock judges the predictions only (LOCK_A, plan 5.3k): extra hits
// never end it. A variant checked on the kicks alone, and the fold beside it, lock after 3 hits in a row and unlock after
// LOCK_OFF (8) misses in a row, unchanged between (the dead band). Confidence: the hits among the history. (Plan 4.27 first checked each cycle against the
// events in [start - 50 ms, next start - 50 ms): a hit predicted in a cycle's last 50 ms then had its event in the
// next window, two misses for a right prediction, found writing these tests, 2026-12-10.)
//
// The chip's fold beside it (the reference every pre-registered row pairs against, plan 4.27): at each cycle report
// the pattern AudioTracker holds (plpPattern_, the bass-flux fold the pattern bias reads) gives its predicted bins by
// the same peak rule (local maxima >= 0.5, circular; none under 3 bins), placed at j P / n of the cycle in force, and
// the run-counting lock runs on them against the gated kick events (whatever the variant), so the fold has a lock state too.
//
// The cycle record (reported only; plan 4.27, "The pattern lock signal on the box's chips"): what a scorer needs to
// place each cycle's predictions on the chip's frame clock, for the signal and the fold alike: the cycle's number,
// variant, report frame, start (`back`, Q16) and period (Q16), both locks, and both whole masks. record() copies it
// consistently (a sequence count, odd while onCycle runs: on the ESP32-S3 the stream reads it from the other core);
// writeRecord() writes it as the stream's "plr" array, and the host harness's --pl-record writes the same bytes.
//
// Times: positions and distances are Q16 fixed point (1/65536 frame) relative to the report frame, so equal epoch
// values are exactly equal (the Winsorizing's choice of which epoch to drop is then decided by the rule, not by float
// rounding at the positions' magnitude) and the check's distances tie exactly. C++11 (the nRF52840 core's gnu++11);
// no NaN anywhere (-Ofast): "none" is a flag.
//
// Memory (R6): about 1.4 KB, inside RhythmSignals' R6 cap (the reference's mask and its check: about 0.17 KB of it; K_SOFT's
// candidates 0.48 KB: CANDS of 3 B, a frame's low 16 bits and p in 1/255, kept for SN_RING frames, the oldest dropped
// when full, counted: candDropped()). The
// fold's per-bin values use the caller's scratch (two arrays of MAX_BINS floats: AudioTracker's updatePlpAnalysis
// buffers, idle at a cycle report); without it the fold is
// skipped (no predicted hits). The check's matching works per run of events and predictions closer than 50 ms
// (independent of each other), at most RUN items a side (PEND carried between reports); a longer run is split
// (counted: runSplits()).

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "BarCycle.h"
#include "SeedTemplates.h"
#include "SlotCache.h"

// Must-fail mutants for the unit tests (tests/unit/test_pattern_lock_signal.cpp, built once per mutant by CI): 0 in
// every real build, where each `PL_MUTANT == n` test is a constant false the compiler removes.
#ifndef PL_MUTANT
#define PL_MUTANT 0
#endif

class PatternLockSignal {
    friend struct PatternLockSignalTest;
    friend struct BarCycleTest;

public:
    enum Variant : uint8_t {
        K = 0, K_FREEZE = 1, K_HOLD = 2, K_SNARE = 3, K_SOFT = 4, K_GATE = 5, K_MEM = 6, K_Q = 7, VARIANTS = 8
    };
    static constexpr uint8_t DEFAULT_VARIANT = K_GATE;   // plan §9, "K_gate on the chips" (job 95a4b6cd30e0)

    static constexpr int MAX_BINS = 264;          // AudioTracker::MAX_PATTERN_LEN: the scratch's length
    static constexpr int MASK_BYTES = (MAX_BINS + 7) / 8;
    static constexpr int EPOCHS = 12;
    static constexpr int BUFFER = 792;            // the fold's reach (frames)
    static constexpr int FREEZE = 125;            // 2 s: a break (S3's FREEZE)
    static constexpr int FREEZE_BACK = 1875;      // 30 s: K_FREEZE's furthest reach (S3's FREEZE_MAX)
    // The kick ring: the furthest read is FREEZE_BACK + a cycle's back (< MAX_BINS) + 2 frames before the report.
    static constexpr int RING = 2176;
    static constexpr int SN_RING = 1088;          // K_SNARE reads BUFFER + back + 2
    static constexpr int32_t Q = 65536;           // Q16
    static constexpr int32_t TOL_Q = 204800;      // 50 ms = 3.125 frames, exactly
    static constexpr int32_t SAME_HIT = 3;        // a kick this close to a stage D event (frames) is the same hit
    static constexpr int32_t LATE = 5;            // stage D's 2 frames of delay + SAME_HIT (the kick evidence takes 4)
    static constexpr int LOCK_ON = 3;
    static constexpr int LOCK_OFF = 8;
    static constexpr int HIST = 16;
    // The lock of the variants checked on both kinds of event (checksBoth; plan 5.3k): each prediction is one trial
    // against the chance level, summed in [0, LOCK_A] (Page 1954), on at LOCK_A, off at 0. An event no prediction
    // matches is never a miss; it only raises the chance level. The events: every scored candidate at its p, the gated
    // kicks at 1. The constants were set before any measurement and aren't fitted.
    static constexpr float LOCK_A = 4.59512f;    // ln 99: Wald's bound at 1% errors
    static constexpr float LOCK_RIGHT = 0.5f;    // a right pattern's mean evidence: this share of the way from chance to 1
    static constexpr int32_t NEAR = 3;           // whole frames within TOL_Q
    // A prediction is judged once every event within 50 ms of it is final: the kick evidence rejects a kick up to 4
    // frames after it, so a prediction in the last SETTLED frames before a report waits for the next one. At most one
    // does: the check ends LATE before the report and predictions are more than NEAR frames apart (oneMatchWindow).
    static constexpr int32_t SETTLED = 4 + NEAR + 1;
    static_assert(SETTLED - LATE <= NEAR, "one waiting prediction is enough");
    static constexpr float EV_UNIT = 8192.0f;    // evidence_'s steps a nat (LOCK_A fits 16 bits)
    static constexpr int RUN = 16;                // the matching's items a side per run
    static constexpr int PEND = 8;                // a run's items a side carried from one report to the next
    // K_SOFT: the scored candidates kept (the most in any SN_RING frames on the 18 reviews' recordings, both chips: 163;
    // at that peak the three oldest are dropped, counted; the fold reads at most BUFFER + a cycle's back + 2 frames,
    // about 3/4 of the span, so none it reads), and p's unit
    static constexpr int CANDS = 160;
    static constexpr int P_UNIT = 255;
    // K_GATE: a period switch (the cycle's period against the previous cycle's), the rate's decay (frames: 30 s at 62.5
    // frames a second) and the rate (per minute) from which K_SOFT is read; set before any measurement of the gate
    // (the gap between the two groups' rates on job cf06099820de), never fitted
    static constexpr float SW_TOL = 0.04f;
    static constexpr float SW_TAU_F = 1875.0f;
    static constexpr float SW_RATE = 10.0f;
    // K_MEM (plan 5.3 as designed): IDyOM's default STM-LTM bias, the floor on a memory's relative entropy, S3's period
    // tolerance (RhythmSignals::FAMILY_TOL, asserted there), the templates' refusal (AudioTracker's seeding rule), and
    // the memories' bits in memories()
    static constexpr uint8_t MEM_BIAS = 7;
    static constexpr uint8_t MEM_BIAS_MAX = 16;   // plmembias' range, 0..16 (IDyOM's was 2-16; b = 0: equal weights)
    static constexpr float MEM_H_FLOOR = 1e-3f;
    static constexpr float MEM_TOL = 0.04f;
    static constexpr float MEM_T_SIM = 0.5f;
    enum : uint8_t { MEM_F = 1, MEM_S3 = 2, MEM_T = 4, MEM_C = 8 };
    static constexpr int MEMS = 4;   // F, S3, T, C
    // S3's counts as K_MEM reads them (RhythmSignals' S3, read only; valid for the onCycle call it is passed to)
    struct MemoryView {
        const uint16_t* alpha;   // Q8 hit and miss counts, nb bins
        const uint16_t* beta;
        int nb;
        float periodF;   // the cycle S3's bins span (frames)
    };
    // K_MEM's host switch for the templates T (a function-local static, as RsProfile's: the signal's size is
    // unchanged; nothing on the chips sets it, so they run F and S3)
    static bool& memTemplates() {
        static bool t = false;
        return t;
    }
    // K_Q (plan 5.3b): the trust from which K_SOFT is no longer read (the maps' decision point), the trust at a cycle
    // report as RhythmSignals passes it (each value meaningful only with its flag), and the host's secondary gates
    // (a function-local static as memBias(); the chips run QG_Q)
    static constexpr float Q_SOFT = 0.5f;
    struct TrustView {
        bool hasQ;
        float q;         // Q (RhythmSignals::trust(), has: hasTrust())
        bool hasRep;
        float rep;       // repPred's map value at the report (has: hasRepPred())
        bool hasPeak;
        float peak;      // fold peakiness's map value (has: hasPeakiness())
    };
    enum QGate : uint8_t { QG_Q = 0, QG_REP = 1, QG_PEAK = 2, QG_Q_OR_RATE = 3, QG_Q_AND_RATE = 4, QG_GATES = 5 };
    static QGate& qGate() {
        static QGate g = QG_Q;
        return g;
    }

    // --- the shadow record (plan Part C, "The shadow stream"; reported only: onCycle writes it only into a store the
    // caller passes, and nothing reads it but the stream and the host harness) ---
    // Every expert of the lock at one cycle report, so the C++ replay (tests/tracker/pl_shadow.h) can score any of them
    // offline on the chips' own inputs:
    //   SNARE, SOFT, MEM  K_SNARE's, K_SOFT's and K_MEM's predicted bins for this cycle (predict(), whatever the
    //                     variant; K_MEM at memBias()), each with its length as the record's (1 with none set: no pattern)
    //   F, S3, C          K_MEM's memories each alone: the lock's reading of that memory's p by itself (readMem: min-max,
    //                     the peak rule, one per match window; the harness's memReadingHook masks), length 0 when the
    //                     memory is absent (F under 2 epochs, S3 inactive or off the cycle's 4%, C without 4b's MEM recall)
    //   gate              K_GATE's choice (bit 0: it read K_SOFT) and K_Q's (bit 1): their predicted bins are SOFT's or
    //                     SNARE's
    //   events            the lock's target for those predictions: the gated kick events (EV_KICK) and stage D's events
    //                     (EV_SNARE) at frames in (from, to], to = the report frame - LATE (where the check stops) and from
    //                     the last report's to, at most EV_REACH frames back (the snare ring's reach); each its frames
    //                     before the report, and the hit score's p (1/P_UNIT) of the candidate at its frame (the onset
    //                     verifier's vp, SnareScore::pHit; EV_VP when there is one). At most EVENTS, oldest first; the rest
    //                     counted (dropped)
    // The masks are computed by the same calls the variant's own prediction makes, and the variant's own mask is the
    // shadow's when it is one of them (onCycle), so replaying the variant from the shadow is the record exactly.
    struct Shadow {
        enum Expert : uint8_t { SNARE = 0, SOFT = 1, MEM = 2, F = 3, S3 = 4, C = 5, EXPERTS = 6 };
        enum : uint8_t { EV_KICK = 1, EV_SNARE = 2, EV_VP = 4 };
        enum : uint8_t { GATE_SOFT = 1, Q_SOFT = 2 };
        static constexpr int EVENTS = 32;
        uint32_t cycle, frame;    // the report: the cycle's number (Record::cycle) and frame
        int32_t backQ, pQ;        // the cycle in force (Record's)
        uint32_t from, to;        // the events' frames: (from, to]
        uint16_t dropped;         // events past EVENTS (saturating)
        int16_t len[EXPERTS];
        uint8_t mask[EXPERTS][MASK_BYTES];   // bin j at byte j / 8, bit j % 8
        uint8_t memBias, gate, events;
        uint16_t evBack[EVENTS];   // frames before `frame`
        uint8_t evKind[EVENTS], evP[EVENTS];
    };
    static constexpr int32_t EV_REACH = SN_RING - LATE;   // the events' furthest frame back from `to`
    PatternLockSignal()
        : haveFrame_(false), haveEvicted_(false), haveCur_(false), havePrev_(false), haveWait_(false), gateSoft_(false), qSoft_(false),
          fill_(false), share_(false) {}
    void reset() { *this = PatternLockSignal(); }
    // The settings below refuse a value out of range: false, and nothing changes. The caller says so (AudioTracker).
    bool setVariant(uint8_t v) {
        if (v >= VARIANTS) return false;
        variant_ = v;
        return true;
    }
    uint8_t variant() const { return variant_; }
    // K_MEM's bias b (serial `plmembias`, runtime only; the harness's --pl-mem-bias). No other variant reads it.
    bool setMemBias(uint8_t b) {
        if (b > MEM_BIAS_MAX) return false;
        memBias_ = b;
        return true;
    }
    uint8_t memBias() const { return memBias_; }
    float lockEvidence() const { return (float)evidence_ / EV_UNIT; }
    void setLockOff(int n) { lockOff_ = (uint8_t)(n < 1 ? 1 : (n > HIST ? HIST : n)); }

    // --- Part C's Design 1: the bar-cycle filter for K_SOFT's cycle (BarCycle.h; the runtime setting barcycle, off on
    // the chips by default). Off: nothing below runs and K_SOFT folds at barMultiple() of the tracker's period. ---
    static_assert(BarCycle::LATE == LATE, "a hypothesis is scored once stage D has decided its cycle");
    void setBarCycle(bool on) { bar_.setOn(on); }
    // Fill the prediction's gaps from repeated confident hits (plan 5.3m; the runtime setting plfill): fillGaps.
    void setFill(bool on) { fill_ = on; }
    bool fill() const { return fill_; }
    // K_SOFT's beats share their evidence round the bar (plan 5.3n; the runtime setting plshare): shareBeats.
    void setShare(bool on) { share_ = on; }
    bool share() const { return share_; }
    const BarCycle& barCycle() const { return bar_; }
    // A tempo decision's families (AudioTracker, BarCycle::collapse) and the tracker's own; cycleF: the tracker's cycle
    // in force (alpha at a new family's entry).
    template <class F>
    void refreshBarH2(F factor) { bar_.refreshH2(factor); }   // before onBarDecision: H2's factor for a beat
    void onBarDecision(uint32_t frame, const BarCycle::Family* f, int nf, int trk, float cycleF) {
        bar_.onDecision(frame, f, nf, trk, cycleF);
    }
    // The cycle K_SOFT folds on for a tracker cycle of periodF frames: today's (periodF x barMultiple) unless the
    // filter is on and has chosen a hypothesis whose bar differs from it by more than 4% (then that bar).
    float softBarF(float periodF) const {
        const float today = periodF * (float)barMultiple(periodF);
        const int h = bar_.on() ? bar_.chosen() : -1;
        if (h < 0) return today;
        const float L = bar_.barF(h);
        if (!(L >= 2.0f) || L > (float)MAX_BINS || ratioOne(L, today)) return today;
        return L;
    }
    // Every frame (after its candidates): at most one hypothesis's spread fold advances by at most BarCycle::READS
    // reads (a, b: MAX_BINS floats of scratch, free between calls; nullptr: nothing). When its last bin is in, the
    // hypothesis's prequential Brier score updates its weight (BarCycle.h, "SCORING").
    // Not inlined: its locals stay out of AudioTracker::processFrame's frame, which is under the listener's deepest path.
    __attribute__((noinline)) void barStep(uint32_t frame, float* a, float* b) {
        if (!bar_.on() || bar_.n_ == 0 || !a || !b || !haveFrame_) return;
        if (bar_.cur_ == BarCycle::NONE) {
            const int due = bar_.due(frame);
            if (due < 0) return;
            bar_.cur_ = (uint8_t)due;
            bar_.bin_ = 0;
            bar_.acc_[0] = bar_.acc_[1] = 0.0f;
            bar_.flags_ = (uint8_t)(bar_.flags_ & ~BarCycle::F_PASS_B);
        }
        const int h = bar_.cur_;
        const float L = bar_.barF(h);
        const int nb = L >= 2.0f ? (int)L : 0;
        if (nb < 2 || nb > MAX_BINS || nb > 255) {
            bar_.scored(h, 0.0f, false);
            return;
        }
        const int32_t barQ = (int32_t)lroundf(L * (float)Q);
        // the cycle's start relative to this frame (Q16): its age on the Q4 clock
        const uint16_t ageQ4 = (uint16_t)((uint16_t)(frame * (uint32_t)BarCycle::Q4) - bar_.h_[h].startQ4);
        const int64_t s = -(int64_t)ageQ4 * (Q / BarCycle::Q4);
        const Reader rd(this, frame);
        int64_t e0s[EPOCHS];
        const uint8_t keepE = lastEpochs_, keepS = lastSkipped_;   // the lock's own outputs stay the last report's
        // mutant 1: the scored cycle inside its own fold (the epochs end at the cycle's end)
        const int E = epochs(rd, frame, BC_MUTANT == 1 ? s + barQ : s, barQ, false, e0s);
        lastEpochs_ = keepE;
        lastSkipped_ = keepS;
        if (E < 2) {
            bar_.scored(h, 0.0f, false);
            return;
        }
        const int per = BarCycle::READS / (E + 1);
        const int j0 = bar_.bin_, j1 = j0 + (per < 1 ? 1 : per) < nb ? j0 + (per < 1 ? 1 : per) : nb;
        const float unit = 1.0f / ((float)Q * (float)P_UNIT);
        SoftTrain tr(this, frame, BC_MUTANT == 2, true);   // mutant 2: hard events
        foldBins(e0s, E, nb, barQ, tr, unit, a, b, j0, j1);
        const bool passB = (bar_.flags_ & BarCycle::F_PASS_B) != 0;
        if (!passB) {
            for (int j = j0; j < j1; j++) bar_.acc_[0] += a[j];
        } else {
            const float fm = bar_.acc_[0] / (float)nb;
            SoftTrain ty(this, frame, BC_MUTANT == 2, true);
            for (int j = j0; j < j1; j++) {
                // the forecast: K_SOFT's CV blend toward the fold's mean (shape()'s first step)
                const float f = blend(a[j], b[j], fm);
                // the target: the scored cycle at the same bin, read as one more epoch
                const int64_t pos = s + offsetQ(j, barQ, nb);
                const int32_t i = floorQ(pos);
                const int32_t frac = (int32_t)(pos - (int64_t)i * Q);
                int32_t t0, t1;
                ty(0, i, t0, t1);
#if BC_MUTANT == 6
                t0 = biasedPick(frame, i) ? P_UNIT : 0;   // mutant 6: the biased picker's onsets as the target
                t1 = biasedPick(frame, i + 1) ? P_UNIT : 0;
#endif
                const float y = (float)(t0 * (Q - frac) + t1 * frac) * unit;
                bar_.acc_[1] += f * f - 2.0f * f * y;
            }
        }
        bar_.bin_ = (uint8_t)j1;
        if (j1 < nb) return;
        if (!passB) {
            bar_.flags_ = (uint8_t)(bar_.flags_ | BarCycle::F_PASS_B);
            bar_.bin_ = 0;
            return;
        }
        const float loss = bar_.acc_[1] * (L / (float)nb);   // per frame of the bar
#ifdef BLINKY_HOST_HARNESS
        if (barScoreHook()) barScoreHook()(frame, h, bar_.h_[h].startQ4, L, E, loss);
#endif
        bar_.scored(h, loss, true);
    }
#ifdef BLINKY_HOST_HARNESS
    // Host only (the harness's --bar-dump): each hypothesis's score as it lands (its cycle's start on the Q4 clock).
    typedef void (*BarScoreHook)(uint32_t frame, int h, uint16_t startQ4, float barF, int epochs, float loss);
    static BarScoreHook& barScoreHook() {
        static BarScoreHook f = nullptr;
        return f;
    }
#endif
#if BC_MUTANT == 6
    // mutant 6 only: the biased picker's onsets (RhythmSignals::onPick), the last 512 frames
    static uint8_t* biasedRing() {
        static uint8_t r[64] = {0};
        return r;
    }
    void onBiasedPick(uint32_t frame) { biasedRing()[(frame % 512) >> 3] |= (uint8_t)(1u << (frame & 7)); }
    bool biasedPick(uint32_t at, int32_t rel) const {
        const uint32_t f = at + (uint32_t)rel;
        if ((int32_t)(at - f) < 0 || at - f >= 500u) return false;
        return (biasedRing()[(f % 512) >> 3] >> (f & 7)) & 1u;
    }
#endif

    // --- feeding ---
    // Every frame, before any event of that frame: the ring moves to `frame` (frames it skips are empty).
    void onFrame(uint32_t frame) {
        if (!haveFrame_) {
            haveFrame_ = true;
            last_ = first_ = frame;
            return;
        }
        if ((int32_t)(frame - last_) <= 0) return;
        const uint32_t steps = frame - last_;
        if (steps >= (uint32_t)RING) {
            int32_t r;
            if (newestKickAtOrBefore(last_, r)) { evicted_ = last_ + (uint32_t)r; haveEvicted_ = true; }
            memset(kick_, 0, sizeof kick_);
            memset(snare_, 0, sizeof snare_);
            if (PL_MUTANT != 27) candN_ = 0;   // mutant 27: candidates kept past SN_RING frames
            bar_.restartCycles(frame);   // Design 1: the hypotheses' cycles start again at the present
        } else {
            for (uint32_t f = last_ + 1; f != frame + 1; f++) {
                const uint32_t i = f % RING;
                if (bitAt(kick_, i)) { evicted_ = f - RING; haveEvicted_ = true; }   // ascending: the newest stays
                clr(kick_, i);
                clr(snare_, f % SN_RING);
            }
        }
#if BC_MUTANT == 6
        for (uint32_t f = last_ + 1; f != frame + 1 && f - last_ <= 512u; f++)
            biasedRing()[(f % 512) >> 3] &= (uint8_t)~(1u << (f & 7));
#endif
        last_ = frame;
        // K_SOFT's candidates older than SN_RING frames leave (so a frame's low 16 bits always place it)
        while (candN_ > 0 && candAge(0) >= (uint32_t)SN_RING && PL_MUTANT != 27) {
            candHead_ = (uint8_t)((candHead_ + 1) % CANDS);
            candN_--;
        }
    }
    void onKick(uint32_t frame) {
        if (inRing(frame, RING)) set(kick_, frame % RING);
    }
    // The kick evidence rejected the event at `frame` (decided later): the kick gate leaves it out.
    void reject(uint32_t frame) {
        if (PL_MUTANT == 6) return;   // mutant 6: the kick gate ignored
        if (inRing(frame, RING)) clr(kick_, frame % RING);
    }
    void onSnare(uint32_t frame) {
        if (inRing(frame, SN_RING)) set(snare_, frame % SN_RING);
    }
    // A candidate the snare score decided and scored, at its frame, with the hit score's p (K_SOFT's train; every
    // variant keeps them, so a switch to K_SOFT has its history). In frame order; a candidate older than the newest is
    // ignored. Full: the oldest is dropped (counted).
    void onCandidate(uint32_t frame, float p) {
        if (!inRing(frame, SN_RING)) return;
        if (candN_ > 0 && (int32_t)(frame - candFrame(candN_ - 1)) <= 0) return;
        if (candN_ == CANDS) {
            candDropped_++;
            if (PL_MUTANT == 26) return;   // mutant 26: the newest dropped instead
            candHead_ = (uint8_t)((candHead_ + 1) % CANDS);
            candN_--;
        }
        const float q = p <= 0.0f ? 0.0f : (p >= 1.0f ? (float)P_UNIT : p * (float)P_UNIT + 0.5f);
        const int i = (candHead_ + candN_) % CANDS;
        candF_[i] = (uint16_t)frame;
        candP_[i] = (uint8_t)q;
        candN_++;
    }

    // A cycle of `periodF` frames began `back` frames before `frame`: the cycle that ended is checked, then the new
    // cycle's predicted hits are computed (a, b: MAX_BINS floats each, or nullptr: none). fold: the pattern the tracker
    // holds at this report (foldLen bins; nullptr or 0: none), the reference's predicted bins. s3: S3's counts after it
    // learned the cycle that ended (K_MEM's memory S3; nullptr: S3 inactive). Under K_MEM, b holds the combined p after
    // the call (len() bins; the host reads it). trust: RhythmSignals' trust at this report (K_Q's; nullptr: none).
    // slotC: 4b's recalled slot in MEM mode (K_MEM's memory C; nullptr: none, always on the chips).
    // shadow: the store the shadow record of this report goes into (plan Part C; nullptr: none, the default on every
    // chip); it changes no other output.
    void onCycle(uint32_t frame, float back, float periodF, float* a, float* b, const float* fold = nullptr,
                 int foldLen = 0, const MemoryView* s3 = nullptr, const TrustView* trust = nullptr,
                 const SlotCache::Slot* slotC = nullptr, Shadow* shadow = nullptr) {
        // odd while the cycle's state changes (record()); on one task (the inline profile) nothing reads it meanwhile
        __atomic_store_n(&seq_, seq_ + 1u, __ATOMIC_RELAXED);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        const int32_t backQ = (int32_t)lroundf(back * (float)Q);
        const int32_t pQ = (int32_t)lroundf(periodF * (float)Q);
        // the cycle in force becomes the previous one: its bins up to this cycle's start are still to be checked
        if (haveCur_) {
            memcpy(sig_.prevMask, mask_, MASK_BYTES);
            sig_.prevLen = curLen_;
            memcpy(ref_.prevMask, PL_MUTANT == 11 ? mask_ : foldMask_, MASK_BYTES);   // mutant 11: see below
            ref_.prevLen = PL_MUTANT == 11 ? curLen_ : foldLen_;
            prevFrame_ = curFrame_;
            prevBackQ_ = curBackQ_;
            prevPQ_ = curPQ_;
            havePrev_ = true;
        }
        // the switch rate (every variant keeps it, so a switch to K_GATE has its history)
        if (haveCur_) {
            if (PL_MUTANT != 28) swCount_ *= expf(-(float)(frame - curFrame_) / SW_TAU_F);   // mutant 28: no decay
            if (fabsf(periodF - curP_) > SW_TOL * curP_ && PL_MUTANT != 29) swCount_ += 1.0f;  // mutant 29: no switches
        }
        // mutant 30: the gate the wrong way round
        gateSoft_ = (switchRate() >= SW_RATE) != (PL_MUTANT == 30);
        qSoft_ = qChoice(trust);   // K_Q's choice (every variant keeps it, as the rate)
        // Design 1 (BarCycle.h): the tracker's family follows its phase, fixed share, the choice of K_SOFT's cycle
        bar_.onCycle(frame, back, periodF);
        const uint8_t v = variant_ == K_GATE ? (uint8_t)(gateSoft_ ? K_SOFT : K_SNARE)
                          : variant_ == K_Q  ? (uint8_t)(qSoft_ ? K_SOFT : K_SNARE)
                                             : variant_;
        uint8_t m[MASK_BYTES];
        int len = shadow ? shadowCycle(frame, backQ, pQ, periodF, v, a, b, m, s3, slotC, *shadow)
                         : predict(frame, backQ, pQ, periodF, v, a, b, m, s3, slotC);
        if (fill_) len = fillGaps(frame, backQ, pQ, periodF, m, len);
        if (variant_ == K_HOLD && haveCur_) {
            const bool comparable = rawLen_ == len && curLen_ == len && ratioOne(periodF, curP_);
            bool keep = comparable && !samePattern(m, mask_, len) && !samePattern(m, raw_, len);
            if (PL_MUTANT == 4) keep = false;                                   // mutant 4: switches at once
            if (PL_MUTANT == 5) keep = comparable && !samePattern(m, mask_, len);   // mutant 5: never confirms
            memcpy(raw_, m, MASK_BYTES);
            if (!keep) memcpy(mask_, m, MASK_BYTES);
        } else {
            memcpy(raw_, m, MASK_BYTES);
            memcpy(mask_, m, MASK_BYTES);
        }
        rawLen_ = len;
        curLen_ = len;
        curFrame_ = frame;
        curBackQ_ = backQ;
        curPQ_ = pQ;
        curP_ = periodF;
        haveCur_ = true;
        cycles_++;
        setFold(fold, foldLen);
        feed(sig_, mask_, curLen_, frame, checksBoth());
        // mutant 11: the fold's check reads the signal's bins (and the previous cycle's, above)
        if (PL_MUTANT == 11) feed(ref_, mask_, curLen_, frame, false);
        // mutant 20: the fold's check follows the variant
        else feed(ref_, foldMask_, foldLen_, frame, PL_MUTANT == 20 && variant_ == K_SNARE);
        __atomic_store_n(&seq_, seq_ + 1u, __ATOMIC_RELEASE);
    }

    // --- outputs ---
    bool locked() const { return sig_.locked; }
    int historyLength() const { return sig_.histN; }
    int hits() const { return popcount16((uint16_t)(sig_.hist & lowMask(sig_.histN))); }
    // The predicted bins of the cycle in force (len() bins; 1 bin and none set when there is no pattern).
    int len() const { return haveCur_ ? curLen_ : 0; }
    bool predicted(int j) const { return j >= 0 && j < curLen_ && bitAt(mask_, (uint32_t)j); }
    int predictedCount() const {
        int n = 0;
        for (int j = 0; j < curLen_; j++) n += predicted(j) ? 1 : 0;
        return n;
    }
    // The cycle in force: its start (frames before `cycleFrame()`) and period.
    uint32_t cycleFrame() const { return curFrame_; }
    float cycleBack() const { return (float)curBackQ_ / (float)Q; }
    float cyclePeriod() const { return curP_; }
    uint32_t cycles() const { return cycles_; }
    uint32_t runSplits() const { return sig_.runSplits; }
    // The chip's fold at the cycle in force (the reference): its bins (0: no pattern at the report), predicted bins and
    // lock state (the same rule on its predictions); fold patterns refused as longer than MAX_BINS (never on the chip:
    // AudioTracker's patterns fit, static_assert there).
    int foldLen() const { return haveCur_ ? foldLen_ : 0; }
    bool foldPredicted(int j) const { return j >= 0 && j < foldLen_ && bitAt(foldMask_, (uint32_t)j); }
    // S5's input (plan 4.8; RhythmSignals' Synchrony): the signed offset, in frames, of an event at `frame` from the
    // nearest bin the fold predicts, over the cycle in force and the one either side of it (each the cycle's bins
    // shifted a period). False when there is none to place (no cycle, no fold, or none of its bins predicted). Causal:
    // the cycle in force when the event is heard, so an event just before a report is placed on the cycle ending.
    // Halfway between two positions the earlier wins (the event is late): of two equally near, the positive offset is
    // kept. The scan isn't in time order across the cycle boundary (bin 0's next-cycle copy comes before the later bins),
    // so the tie is decided by the sign, not by which came first (review, 2026-12-24).
    bool foldOffset(uint32_t frame, float& offsetFrames) const {
        if (!haveCur_ || foldLen_ <= 0 || curPQ_ <= 0) return false;
        // the event relative to the cycle's start, Q16 (a signed 32-bit frame difference: events are recent)
        const int64_t e = (int64_t)(int32_t)(frame - curFrame_) * Q + curBackQ_;
        bool found = false;
        int64_t best = 0;
        // mutant 33: the signal's own bins instead of the fold's
        const uint8_t* m = PL_MUTANT == 33 ? mask_ : foldMask_;
        const int n = PL_MUTANT == 33 ? curLen_ : foldLen_;
        for (int j = 0; j < n; j++) {
            if (!bitAt(m, (uint32_t)j)) continue;
            const int64_t at = offsetQ(j, curPQ_, n);
            for (int k = PL_MUTANT == 32 ? 0 : -1; k <= (PL_MUTANT == 32 ? 0 : 1); k++) {   // mutant 32: this cycle only
                const int64_t d = e - (at + (int64_t)k * curPQ_);
                const int64_t ad = d < 0 ? -d : d, ab = best < 0 ? -best : best;
                if (!found || ad < ab || (ad == ab && d > best)) best = d, found = true;
            }
        }
        if (found) offsetFrames = (float)best / (float)Q;
        return found;
    }
    bool foldLocked() const { return ref_.locked; }
    int foldHits() const { return popcount16((uint16_t)(ref_.hist & lowMask(ref_.histN))); }
    int foldHistoryLength() const { return ref_.histN; }
    uint32_t foldRefused() const { return foldRefused_; }
    // K_SOFT's candidates held and dropped (the store full), and the last bar fold's multiple of the period (1 before
    // the first, or for another variant).
    int candidates() const { return candN_; }
    uint32_t candDropped() const { return candDropped_; }
    int lastMultiple() const { return lastMult_; }
    // The tracker's period switches per minute at the last cycle report (K_GATE's rate; kept for every variant), and
    // whether K_GATE read K_SOFT there.
    float switchRate() const { return swCount_ * (60.0f * 62.5f / SW_TAU_F); }
    bool gateSoft() const { return gateSoft_; }
    // Whether K_Q read K_SOFT at the last cycle report (kept for every variant; under qGate()'s gate).
    bool qSoft() const { return qSoft_; }
    // K_MEM at the last cycle report (host outputs; 0 for another variant): the memories present (MEM_F | MEM_S3 |
    // MEM_T | MEM_C), the template T read (0-7, when MEM_T), and each memory's normalised weight w/W (0 F, 1 S3, 2 T, in
    // 1/P_UNIT; 3 C, the rest of 1, when C is present: its own byte would cross R6).
    uint8_t memories() const { return (uint8_t)(memMask_ & 15u); }
    int memTemplate() const { return (memMask_ >> 4) & 7; }
    float memWeight(int k) const {
        if (k >= 0 && k < 3) return (float)memW_[k] / (float)P_UNIT;
        if (k != 3 || !(memMask_ & MEM_C)) return 0.0f;
        const float r = 1.0f - (float)(memW_[0] + memW_[1] + memW_[2]) / (float)P_UNIT;
        return r > 0.0f ? r : 0.0f;
    }
#ifdef BLINKY_HOST_HARNESS
    // Host only (the harness's --pl-mem-dump; plan 5.3's diagnostics): at each K_MEM report, each memory's own reading
    // (the lock's reading of that memory's p alone: min-max, the peak rule, one per match window), and S3's view as
    // RhythmSignals passed it (its bins and the cycle they span, frames; 0 without a view), whether or not K_MEM took
    // it (S3 is absent outside the 4% tolerance). The hook only reads: the signal and its outputs are unchanged (L4).
    struct MemReading {
        int nb;
        int s3Nb;
        float s3PeriodF;
        uint8_t present;                   // MEM_F | MEM_S3 | MEM_T | MEM_C
        uint8_t masks[MEMS][MASK_BYTES];   // F, S3, T, C: bin j at byte j / 8, bit j % 8
    };
    typedef void (*MemReadingHook)(const MemReading&);
    static MemReadingHook& memReadingHook() {
        static MemReadingHook h = nullptr;
        return h;
    }
#endif
    // The bar (K_SOFT): the power of two that brings periodF into 1.5-3 s (93.75 to 187.5 frames); 1 when the
    // period is longer. At most 64 (a period of 1.5 frames or more reaches the bar by then).
    static int barMultiple(float periodF) {
        if (PL_MUTANT == 24) return 1;   // mutant 24: no bar
        return BarCycle::barMult(periodF);   // doubling from below 1.5 s stays within 3 s
    }

    // --- the cycle record ---
    struct Record {
        uint32_t cycle, frame;   // the cycle's number (1 = the first report) and its report frame
        int32_t backQ, pQ;       // its start, Q16 frames before `frame`, and its period, Q16 frames
        int16_t len, foldLen;    // the signal's bins (1 with none set: no pattern) and the fold's (0: none)
        uint8_t variant;
        bool locked, foldLocked;   // both locks after this report's check
        uint8_t mask[MASK_BYTES], fold[MASK_BYTES];   // bin j at byte j / 8, bit j % 8
    };
    // --- the shadow record (Shadow, above): its text ---
    // The longest writeShadow() text plus its NUL: [c,f,bq,pq,b,g, 6 x (len,"mask"), from,to,dropped,[back,kind,vp,...]].
    static constexpr int SHADOW_CHARS = 1 + (10 + 1) * 2 + (11 + 1) * 2 + (2 + 1) + (1 + 1) +
                                        Shadow::EXPERTS * (3 + 1 + 2 + 2 * MASK_BYTES + 1) + (10 + 1) * 2 + (5 + 1) +
                                        2 + Shadow::EVENTS * (4 + 1 + 1 + 1 + 3 + 1) + 1 + 1;
    // The shadow as the stream's "pls" JSON array: [cycle, frame, backQ, pQ, memBias, gate, lenSNARE, "SNARE", lenSOFT,
    // "SOFT", lenMEM, "MEM", lenF, "F", lenS3, "S3", lenC, "C", from, to, dropped, [back, kind, vp, ...]]: the masks as
    // the record's (ceil(len / 8) bytes of hex; "" at length 0), the events as flat triples, kind EV_KICK | EV_SNARE and
    // vp in 1/P_UNIT or -1 without one. Integers only.
    template <class Out>
    static void writeShadow(const Shadow& sh, Out& out) {
        out.put('[');
        putUint(out, sh.cycle);
        out.put(',');
        putUint(out, sh.frame);
        out.put(',');
        putInt(out, sh.backQ);
        out.put(',');
        putInt(out, sh.pQ);
        out.put(',');
        putUint(out, sh.memBias);
        out.put(',');
        putUint(out, sh.gate);
        out.put(',');
        for (int e = 0; e < Shadow::EXPERTS; e++) {
            putUint(out, (uint32_t)(sh.len[e] > 0 ? sh.len[e] : 0));
            putHexMask(out, sh.mask[e], sh.len[e]);
        }
        putUint(out, sh.from);
        out.put(',');
        putUint(out, sh.to);
        out.put(',');
        putUint(out, sh.dropped);
        out.put(',');
        out.put('[');
        for (int i = 0; i < sh.events && i < Shadow::EVENTS; i++) {
            if (i) out.put(',');
            putUint(out, sh.evBack[i]);
            out.put(',');
            putUint(out, (uint32_t)(sh.evKind[i] & (Shadow::EV_KICK | Shadow::EV_SNARE)));
            out.put(',');
            // mutant 65: an event without a candidate written as p 0
            if ((sh.evKind[i] & Shadow::EV_VP) || PL_MUTANT == 65) putUint(out, sh.evP[i]);
            else putInt(out, -1);
        }
        out.put(']');
        out.put(']');
    }
    // writeShadow into a char buffer of SHADOW_CHARS, NUL-terminated; returns the length (the harness's --pl-shadow).
    static int formatShadow(const Shadow& sh, char* buf) {
        struct Chars {
            char* p;
            void put(char c) { *p++ = c; }
        } out = {buf};
        writeShadow(sh, out);
        *out.p = '\0';
        return (int)(out.p - buf);
    }

    // The stream's per-line fields at `frame` ("plk", "plc", "pln", "plm"), all of one report: under the same sequence
    // count as record(). While a report is being written (the audio task mid-onCycle) the next hit isn't given (haveNext
    // false), since the new cycle's bins against the old one's start would name a wrong time.
    struct Live {
        bool locked, haveNext;
        int hits, history, predicted;
        float next;
    };
    Live live(uint32_t frame) const {
        Live v = {false, false, 0, 0, 0, 0.0f};
        for (int attempt = 0; attempt < 3; attempt++) {
            const uint32_t s0 = __atomic_load_n(&seq_, __ATOMIC_ACQUIRE);
            v.locked = locked();
            v.hits = hits();
            v.history = historyLength();
            v.predicted = predictedCount();
            v.haveNext = nextHit(frame, v.next);
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            if (!(s0 & 1u) && __atomic_load_n(&seq_, __ATOMIC_RELAXED) == s0) return v;
        }
        v.haveNext = false;
        return v;
    }

    // The cycle in force as one consistent record: false before the first report, or while onCycle is running (on the
    // ESP32-S3 it runs on the audio core; the caller tries again later). A sequence count read before and after the
    // copy (odd while onCycle runs) tells a torn copy. With a shadow store (sh, the one onCycle writes) it is copied
    // into shCopy inside the same check, so the two belong to one report when shCopy->cycle and frame are the record's.
    bool record(Record& r, const Shadow* sh = nullptr, Shadow* shCopy = nullptr) const {
        for (int attempt = 0; attempt < 3; attempt++) {
            const uint32_t s0 = __atomic_load_n(&seq_, __ATOMIC_ACQUIRE);
            if ((s0 & 1u) && PL_MUTANT != 12) continue;   // mutant 12: a copy taken while onCycle runs
            if (!haveCur_) return false;
            r.cycle = cycles_;
            r.frame = curFrame_;
            r.backQ = curBackQ_;
            r.pQ = curPQ_;
            r.len = curLen_;
            r.foldLen = foldLen_;
            r.variant = variant_;
            r.locked = sig_.locked;
            r.foldLocked = ref_.locked;
            memcpy(r.mask, mask_, MASK_BYTES);
            memcpy(r.fold, foldMask_, MASK_BYTES);
            if (sh && shCopy) memcpy(shCopy, sh, sizeof(Shadow));
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            if (__atomic_load_n(&seq_, __ATOMIC_RELAXED) == s0) return true;
        }
        return false;
    }
    // The longest formatRecord() text plus its NUL: [c,v,f,bq,pq,k,n,"mask",fn,"fold",fk] with 10-digit counters,
    // 11-character Q16 values, 3-digit lengths and MAX_BINS bins of hex in each mask.
    static constexpr int RECORD_CHARS = 1 + 10 + 1 + 1 + 1 + 10 + 1 + 11 + 1 + 11 + 1 + 1 + 1 + 3 + 1 +
                                        (2 + 2 * MASK_BYTES) + 1 + 3 + 1 + (2 + 2 * MASK_BYTES) + 1 + 1 + 1 + 1;
    // The record as the stream's "plr" JSON array: [cycle, variant, frame, backQ, pQ, lock, len, "mask", foldLen,
    // "fold", foldLock]. A mask is ceil(len / 8) bytes in hex, byte 0 first, each byte's bit k bin 8 i + k (an empty
    // string for no bins). Integers only: nothing rounds. Each character goes to out.put(char) (the stream writes it
    // straight into its line: no buffer on the loop task's stack).
    template <class Out>
    static void writeRecord(const Record& r, Out& out) {
        out.put('[');
        putUint(out, r.cycle);
        out.put(',');
        putUint(out, r.variant);
        out.put(',');
        putUint(out, r.frame);
        out.put(',');
        putInt(out, r.backQ);
        out.put(',');
        putInt(out, r.pQ);
        out.put(',');
        out.put(r.locked ? '1' : '0');
        out.put(',');
        putUint(out, (uint32_t)(r.len > 0 ? r.len : 0));
        putHexMask(out, r.mask, r.len);
        putUint(out, (uint32_t)(r.foldLen > 0 ? r.foldLen : 0));
        putHexMask(out, r.fold, r.foldLen);
        out.put(r.foldLocked ? '1' : '0');
        out.put(']');
    }
    // writeRecord into a char buffer of RECORD_CHARS, NUL-terminated; returns the length (the host harness's
    // --pl-record, and the tests).
    static int formatRecord(const Record& r, char* buf) {
        struct Chars {
            char* p;
            void put(char c) { *p++ = c; }
        } out = {buf};
        writeRecord(r, out);
        *out.p = '\0';
        return (int)(out.p - buf);
    }
    // The last fold's epochs taken and skipped (K_FREEZE's breaks); 0 when it had none.
    int lastEpochs() const { return lastEpochs_; }
    int lastSkipped() const { return lastSkipped_; }
    // Frames from the end of `frame` to the next predicted hit at or after it: the cycle in force's bins, then the
    // same pattern a period later (plan 6's h = 2 rule). False when nothing is predicted.
    bool nextHit(uint32_t frame, float& frames) const {
        if (!haveCur_) return false;
        const int64_t now = (int64_t)(int32_t)(frame - curFrame_) * Q;
        for (int rep = 0; rep < 3; rep++) {
            for (int j = 0; j < curLen_; j++) {
                if (!bitAt(mask_, (uint32_t)j)) continue;
                const int64_t t = (int64_t)(-curBackQ_) + (int64_t)rep * curPQ_ + offsetQ(j, curPQ_, curLen_);
                if (t >= now) {
                    frames = (float)(t - now) / (float)Q;
                    return true;
                }
            }
        }
        return false;
    }

    // Same pattern (K_HOLD's test): every set bin of each has one of the other within +-1 bin (circular); both empty
    // is the same, one empty is not.
    static bool samePattern(const uint8_t* x, const uint8_t* y, int n) {
        bool ax = false, ay = false;
        for (int j = 0; j < n; j++) {
            ax = ax || bitAt(x, (uint32_t)j);
            ay = ay || bitAt(y, (uint32_t)j);
        }
        if (!ax && !ay) return true;
        if (!ax || !ay) return false;
        return covered(x, y, n) && covered(y, x, n);
    }
    static bool ratioOne(float x, float y) {
        const float lo = x < y ? x : y, hi = x < y ? y : x;
        return hi - lo <= 0.04f * lo;
    }
    // The bin's offset from the cycle start (Q16): j P / nb, truncated.
    static int64_t offsetQ(int j, int32_t pQ, int nb) { return (int64_t)j * pQ / nb; }

private:
    // The peak rule (the fold's and every candidate's predicted bins): local maxima >= 0.5 of a circular pattern of nb
    // bins, the later of two equal neighbours; none under 3 bins.
    static void peakMask(const float* a, int nb, uint8_t* m) {
        if (nb < 3) return;
        for (int j = 0; j < nb; j++) {
            const float p = a[j], l = a[j == 0 ? nb - 1 : j - 1], r = a[j == nb - 1 ? 0 : j + 1];
            if (p >= l && p > r && p >= 0.5f) set(m, (uint32_t)j);
        }
    }
    // One prediction per match window (plan §7 item 7b; the signal's bins only, the fold is the chip's own rule): of two
    // predicted bins closer than TOL_Q on the cycle's circle (placed at offsetQ), the higher stays, the later of two
    // equal. The lock matches one to one within TOL_Q, so the second could only be a miss (plan §9: trance-goa on the
    // ESP32-S3 had two in one window in half its cycles). Greedy from the highest (non-maximum suppression): each pass
    // keeps the highest bin not yet kept and clears the others within TOL_Q of it. No scratch beyond one mask.
    static void oneMatchWindow(const float* a, int nb, int32_t pQ, uint8_t* m) {
        uint8_t kept[MASK_BYTES] = {0};
        for (;;) {
            int best = -1;
            for (int j = 0; j < nb; j++)
                if (bitAt(m, (uint32_t)j) && !bitAt(kept, (uint32_t)j) && (best < 0 || (PL_MUTANT == 15 ? a[j] < a[best] : a[j] >= a[best]))) best = j;   // mutant 15: the lower
            if (best < 0) return;
            set(kept, (uint32_t)best);
            const int64_t at = offsetQ(best, pQ, nb);
            for (int j = 0; j < nb; j++) {
                if (j == best || !bitAt(m, (uint32_t)j) || bitAt(kept, (uint32_t)j)) continue;
                int64_t d = offsetQ(j, pQ, nb) - at;
                if (d < 0) d = -d;
                if (pQ - d < d && PL_MUTANT != 16) d = pQ - d;   // mutant 16: no wrap across the cycle's end
                // mutant 14: no suppression
                if (PL_MUTANT == 14 ? d <= 0 : d < TOL_Q) m[j >> 3] = (uint8_t)(m[j >> 3] & ~(1u << (j & 7)));
            }
        }
    }
    // The reference's bins at this report: the peak rule on the tracker's pattern.
    void setFold(const float* fold, int n) {
        memset(foldMask_, 0, MASK_BYTES);
        foldLen_ = 0;
        if (!fold || n <= 0) return;
        if (n > MAX_BINS) {   // never on the chip (AudioTracker's static_assert): counted, and the harness fails on it
            foldRefused_++;
            return;
        }
        foldLen_ = (int16_t)n;
        if (PL_MUTANT == 10) {   // mutant 10: the record's fold is the signal's own mask
            memcpy(foldMask_, mask_, MASK_BYTES);
            foldLen_ = curLen_;
            return;
        }
        peakMask(fold, n, foldMask_);
    }
    template <class Out>
    static void putUint(Out& out, uint32_t v) {
        char t[10];
        int n = 0;
        do {
            t[n++] = (char)('0' + v % 10u);
            v /= 10u;
        } while (v);
        while (n) out.put(t[--n]);
    }
    template <class Out>
    static void putInt(Out& out, int32_t v) {
        if (v < 0) {
            out.put('-');
            putUint(out, (uint32_t)0 - (uint32_t)v);
        } else {
            putUint(out, (uint32_t)v);
        }
    }
    // ,"<hex>", after a length: ceil(n / 8) bytes of the mask
    template <class Out>
    static void putHexMask(Out& out, const uint8_t* m, int n) {
        static const char H[] = "0123456789abcdef";
        out.put(',');
        out.put('"');
        const int bytes = n > 0 ? (n + 7) / 8 : 0;
        for (int i = 0; i < bytes; i++) {
            if (PL_MUTANT == 13) {   // mutant 13: the nibbles swapped
                out.put(H[m[i] & 15]);
                out.put(H[m[i] >> 4]);
                continue;
            }
            out.put(H[m[i] >> 4]);
            out.put(H[m[i] & 15]);
        }
        out.put('"');
        out.put(',');
    }

    static bool bitAt(const uint8_t* m, uint32_t i) { return (m[i >> 3] >> (i & 7)) & 1u; }
    static void set(uint8_t* m, uint32_t i) { m[i >> 3] = (uint8_t)(m[i >> 3] | (1u << (i & 7))); }
    static void clr(uint8_t* m, uint32_t i) { m[i >> 3] = (uint8_t)(m[i >> 3] & ~(1u << (i & 7))); }
    static uint16_t lowMask(int n) { return n >= 16 ? (uint16_t)0xFFFF : (uint16_t)((1u << n) - 1u); }
    static int popcount16(uint16_t x) {
        int n = 0;
        for (; x; x = (uint16_t)(x & (x - 1u))) n++;
        return n;
    }
    static bool covered(const uint8_t* x, const uint8_t* y, int n) {   // every bin of x has one of y within 1
        for (int j = 0; j < n; j++) {
            if (!bitAt(x, (uint32_t)j)) continue;
            const int l = j == 0 ? n - 1 : j - 1, r = j == n - 1 ? 0 : j + 1;
            if (!bitAt(y, (uint32_t)j) && !bitAt(y, (uint32_t)l) && !bitAt(y, (uint32_t)r)) return false;
        }
        return true;
    }
    // floor(x / Q) for any sign
    static int32_t floorQ(int64_t x) { return (int32_t)(x >= 0 ? x / Q : -((-x + Q - 1) / Q)); }

    bool inRing(uint32_t frame, int ring) const {
        return haveFrame_ && (int32_t)(last_ - frame) >= 0 && (last_ - frame) < (uint32_t)ring;
    }
    // The newest kick event at or before frame `from`, as r frames relative to it (r <= 0); the ring only.
    bool newestKickAtOrBefore(uint32_t from, int32_t& r) const {
        for (int32_t k = 0; k < RING; k++) {
            const uint32_t f = from - (uint32_t)k;
            if (!inRing(f, RING)) return false;
            if (bitAt(kick_, f % RING)) { r = -k; return true; }
        }
        return false;
    }

    // The rings read relative to a report frame `at` (one modulo per cycle, none per read): frame at + rel is in a
    // ring when rel lies in [minRel, maxRel].
    struct Reader {
        const PatternLockSignal* o;
        int32_t baseK, baseS, minK, minS, maxRel;
        Reader(const PatternLockSignal* self, uint32_t at) : o(self) {
            baseK = (int32_t)(at % RING);
            baseS = (int32_t)(at % SN_RING);
            const int32_t ahead = (int32_t)(self->last_ - at);   // >= 0: the ring's newest frame relative to at
            maxRel = self->haveFrame_ ? ahead : -1;
            minK = ahead - (RING - 1);
            minS = ahead - (SN_RING - 1);
        }
        bool kick(int32_t rel) const {
            if (rel < minK || rel > maxRel) return false;
            int32_t i = baseK + rel;
            if (i < 0) i += RING;
            else if (i >= RING) i -= RING;
            return bitAt(o->kick_, (uint32_t)i);
        }
        bool snare(int32_t rel) const {
            if (rel < minS || rel > maxRel) return false;
            int32_t i = baseS + rel;
            if (i < 0) i += SN_RING;
            else if (i >= SN_RING) i -= SN_RING;
            return bitAt(o->snare_, (uint32_t)i);
        }
        // the fold's impulse train: stage D's events (K_SNARE), or the gated kick events
        int train(int32_t rel, bool snares) const {
            if (PL_MUTANT == 17) return (kick(rel) ? 1 : 0) + (snares && snare(rel) ? 1 : 0);   // mutant 17: both
            return (snares ? snare(rel) : kick(rel)) ? 1 : 0;
        }
        // an event of the lock's check: a gated kick, or (both) a stage D event or a kick with none within 3 frames
        bool hit(int32_t rel, bool both) const {
            if (!both) return kick(rel);
            if (snare(rel)) return true;
            if (!kick(rel)) return false;
            for (int32_t d = 1; d <= SAME_HIT && PL_MUTANT != 18; d++)   // mutant 18: one hit counted twice
                if (snare(rel - d) || snare(rel + d)) return false;
            return true;
        }
    };

    // K_FREEZE's break search state across one cycle's epochs, newest first: the newest event before the last
    // epoch's lower edge, and the first event after its upper edge (each search would otherwise rescan a silence once
    // per epoch).
    struct BreakCache {
        int32_t beforeR = 0, afterFrom = 0, afterR = 0;
        bool beforeValid = false, haveBefore = false, afterValid = false, haveAfter = false;
    };

    // K_FREEZE's break test for the epoch [e0, e0 + P] (Q16, relative to the report frame; s the cycle start): no event
    // in [e0 - 1, e0 + P + 1]; the newest event before it exists (in the ring, or the newest that left it) and the
    // first after it (before s; else s itself) is at least FREEZE frames later.
    bool inBreak(const Reader& rd, uint32_t at, int64_t e0, int32_t pQ, int64_t s, BreakCache& c) const {
        const int64_t lo = e0 - Q, hi = e0 + pQ + Q;
        const int32_t first = -floorQ(-lo);            // ceil(lo / Q)
        const int32_t lastIn = floorQ(hi);
        for (int32_t r = first; r <= lastIn; r++)
            if ((int64_t)r * Q < s && rd.kick(r)) return false;
        if (PL_MUTANT == 3) return true;   // mutant 3: every empty epoch is a break
        // the newest event before `first`: a previous search from higher up holds unless its event is >= first
        if (!(c.beforeValid && (!c.haveBefore || c.beforeR < first))) {
            c.beforeValid = true;
            c.haveBefore = false;
            for (int32_t r = first - 1; r >= rd.minK; r--)
                if (rd.kick(r)) { c.beforeR = r; c.haveBefore = true; break; }
        }
        int64_t before = 0;
        bool haveBefore = c.haveBefore;
        if (haveBefore) before = (int64_t)c.beforeR * Q;
        else if (haveEvicted_) { before = (int64_t)(int32_t)(evicted_ - at) * Q; haveBefore = true; }
        if (!haveBefore) return false;
        // the first event after lastIn and before s: a previous search from further up, extended down to here
        int32_t from = lastIn + 1;
        int32_t stop = c.afterValid ? c.afterFrom : INT32_MAX;
        bool found = false;
        int32_t fr = 0;
        for (int32_t r = from; r < stop && (int64_t)r * Q < s; r++)
            if (rd.kick(r)) { fr = r; found = true; break; }
        if (!found && c.afterValid && c.haveAfter) { fr = c.afterR; found = true; }
        c.afterValid = true;
        c.afterFrom = from;
        c.haveAfter = found;
        c.afterR = fr;
        const int64_t end = found ? (int64_t)fr * Q : s;
        return end - before >= (int64_t)FREEZE * Q;
    }

    // K_Q's choice at a cycle report (the header's K_Q): K_SOFT while Q < Q_SOFT; no Q yet: K_SNARE. The host's
    // secondary gates (qGate()) read one map alone, or Q with the switch rate (this report's, as K_GATE's).
    bool qChoice(const TrustView* t) const {
#if PL_MUTANT == 47
        // mutant 47: the trust of the previous report (a static: the mutant's own build only)
        static TrustView last = {false, 0.0f, false, 0.0f, false, 0.0f};
        const TrustView prev = last;
        last = t ? *t : TrustView{false, 0.0f, false, 0.0f, false, 0.0f};
        t = &prev;
#endif
        // mutant 45: the threshold's side flipped (0.5 reads K_SOFT)
        bool low = t && t->hasQ && (PL_MUTANT == 45 ? t->q <= Q_SOFT : t->q < Q_SOFT);
        const bool rate = switchRate() >= SW_RATE;
        if (PL_MUTANT == 46) low = rate;   // mutant 46: the switch rate read instead of Q
        const QGate g = qGate();
        // cppcheck-suppress knownConditionTrueFalse ; a host switch: the harness sets it, the chips never do
        if (g == QG_REP) return t && t->hasRep && t->rep < Q_SOFT;
        // cppcheck-suppress knownConditionTrueFalse ; as above
        if (g == QG_PEAK) return t && t->hasPeak && t->peak < Q_SOFT;
        // cppcheck-suppress knownConditionTrueFalse ; as above
        if (g == QG_Q_OR_RATE) return rate || low;
        // cppcheck-suppress knownConditionTrueFalse ; as above
        if (g == QG_Q_AND_RATE) return rate && low;
        return low;   // QG_Q (the harness refuses any other value)
    }

    // The predicted bins for a cycle starting backQ before `at` with period pQ under variant v: m gets the mask; returns
    // its length (1 with nothing set when there is no pattern).
    // hook: K_MEM's host reading hook may run (false for the shadow's other experts: one reading per cycle call).
    int predict(uint32_t at, int32_t backQ, int32_t pQ, float periodF, uint8_t v, float* a, float* b, uint8_t* m,
                const MemoryView* s3, const SlotCache::Slot* slotC, bool hook = true) {
        memset(m, 0, MASK_BYTES);
        lastEpochs_ = lastSkipped_ = 0;
        lastMult_ = 1;
        memMask_ = 0;
        memW_[0] = memW_[1] = memW_[2] = 0;
        const int nb = periodF >= 2.0f ? (int)periodF : 2;
        if (!a || !b || nb > MAX_BINS || pQ <= 0) return 1;
        const int64_t s = -(int64_t)backQ;
        const Reader rd(this, at);
        if (v == K_MEM) return predictMem(rd, at, s, pQ, periodF, nb, a, b, m, s3, slotC, hook);
        if (v == K_SOFT) return predictSoft(rd, at, s, pQ, periodF, nb, a, b, m);
        return predictFold(rd, at, s, pQ, nb, v, a, b, m);
    }

    // The listener's deepest path runs through predict() (tools/check_stack_depth.py), so no variant's locals sit in its
    // frame: each fold, predictMem and the shadow's aloneMasks are functions of their own, not inlined.
    __attribute__((noinline)) int predictFold(const Reader& rd, uint32_t at, int64_t s, int32_t pQ, int nb, uint8_t v,
                                              float* a, float* b, uint8_t* m) {
        const bool snare = v == K_SNARE;
        int64_t e0s[EPOCHS];
        const int E = epochs(rd, at, s, pQ, v == K_FREEZE, e0s);
        if (E < 2) return 1;
        KickTrain tr = {&rd, snare};
        foldBins(e0s, E, nb, pQ, tr, 1.0f / (float)Q, a, b);
        shape(a, b, nb, pQ, m);
        return nb;
    }

    // K_SOFT: the fold at the bar, read over this cycle. The bar is today's (barMultiple of the period) unless
    // Design 1 chose another hypothesis's (softBarF; BarCycle.h, "OUTPUT"), then that bar, tiled over the cycle
    // when the cycle is longer. Not inlined, as predictFold.
    __attribute__((noinline)) int predictSoft(const Reader& rd, uint32_t at, int64_t s, int32_t pQ, float periodF, int nb,
                                              float* a, float* b, uint8_t* m) {
        const int q = barMultiple(periodF);
        const float softF = softBarF(periodF);
        const bool d1 = softF != periodF * (float)q;
        const float barF = d1 ? softF : periodF * (float)q;
        const int nbBar = barF >= 2.0f ? (int)barF : 2;
        const int64_t barQ = d1 ? (int64_t)lroundf(barF * (float)Q) : (int64_t)pQ * q;
        if (nbBar > MAX_BINS || barQ > INT32_MAX) return 1;
        lastMult_ = (uint8_t)(d1 ? 0 : q);   // 0: Design 1's bar, not a multiple of the period
        int64_t e0s[EPOCHS];
        const int E = epochs(rd, at, s, (int32_t)barQ, false, e0s);
        if (E < 2) return 1;
        SoftTrain tr(this, at);
        foldBins(e0s, E, nbBar, (int32_t)barQ, tr, 1.0f / ((float)Q * (float)P_UNIT), a, b);
        if (share_ && !d1 && q > 1) shareBeats(a, nbBar, q);
        uint8_t mb[MASK_BYTES];
        memset(mb, 0, MASK_BYTES);
        shape(a, b, nbBar, (int32_t)barQ, mb);
        // each bar bin before the cycle's own period, on the cycle's nearest bin (the last for one within half a bin
        // of the end), valued by its highest bar bin (b, free once shape() has read it). A bar shorter than the cycle
        // (only Design 1's) repeats over it: copy c at c bars.
        for (int64_t c0 = 0; c0 == 0 || c0 < pQ; c0 += barQ) {
            for (int j = 0; j < nbBar; j++) {
                if (!bitAt(mb, (uint32_t)j)) continue;
                const int64_t off = c0 + offsetQ(j, (int32_t)barQ, nbBar);
                if (off >= pQ && PL_MUTANT != 25) continue;   // mutant 25: the bar's later bins kept (on the last bin)
                int64_t k = (off * nb + pQ / 2) / pQ;
                if (k > nb - 1) k = nb - 1;
                if (!bitAt(m, (uint32_t)k) || a[j] > b[k]) b[k] = a[j];
                set(m, (uint32_t)k);
            }
            if (barQ >= pQ) break;   // today's bar: one copy (it is at least the cycle)
        }
        // One prediction per match window again, now on the cycle's circle (2026-12-22): the bar's check ran on the
        // bar's circle, where the next cycle's downbeat a fraction of a frame before pQ (the bar's bins are spaced
        // barF / (int)barF > 1 frame) is a whole cycle from bin 0, but the clamp above puts it on bin nb - 1, beside
        // bin 0 across the cycle's wrap; rounding can also bring two bins closer than TOL_Q. Found in 9.4% of K_SOFT's
        // cycles on the 18 reviews, every one across the wrap.
        if (PL_MUTANT != 31) oneMatchWindow(b, nb, pQ, m);   // mutant 31: the bar's check only
        return nb;
    }

    // The beats share their evidence (plan 5.3n). A bar fold keeps its beats apart, and the peak rule predicts a bin only
    // at half the fold's range or more, so a kick whose hit score is lower on the beats without a snare went silent there
    // (trance-goa: nothing predicted in 30% of its beats). Each bar bin becomes half its own mean and half the average of
    // the q bins a period apart round the bar: the bar's estimate backed off to the beat's, as interpolated smoothing
    // backs a long context off to a shorter one (n-gram models; IDyOM, Pearce 2005). At one half a bin never heard stays
    // under the peak rule however strong its copies are: at most (q - 1) / (2q - 1) of theirs, below 1/2.
    // a: the bar's nb means, q >= 2 periods of nb / q bins (not whole), read between bins.
    static constexpr int SHARE_BINS = 96;
    static_assert(BarCycle::BAR_MIN_F + 2.0f <= (float)SHARE_BINS, "a period with q >= 2 (barMultiple), and the bin after its last");
    __attribute__((noinline)) static void shareBeats(float* a, int nb, int q) {
        const float own = PL_MUTANT == 81 ? 1.0f : (PL_MUTANT == 82 ? 0.0f : 0.5f);   // 81: no sharing; 82: shared whole
        const float step = (float)nb / (float)(PL_MUTANT == 83 ? q + 1 : q);          // 83: the copies at a wrong distance
        float mean[SHARE_BINS];
        const int n = (int)step + 2;
        for (int i = 0; i < n; i++) {
            float sum = 0.0f;
            for (int k = 0; k < q; k++) {
                const float x = (float)i + (float)k * step;
                const int at = (int)x;
                const float f = x - (float)at;
                sum += a[at % nb] * (1.0f - f) + a[(at + 1) % nb] * f;
            }
            mean[i] = sum / (float)q;
        }
        for (int j = 0; j < nb; j++) {
            const float r = (float)j - step * (float)(int)((float)j / step);   // in [0, step), up to rounding
            const int at = r > 0.0f ? (int)r : 0;
            const float f = r > 0.0f ? r - (float)at : 0.0f;
            a[j] = own * a[j] + (1.0f - own) * (mean[at] * (1.0f - f) + mean[at + 1] * f);
        }
    }

    // --- fill-ins (plan 5.3m) ---
    // Predictions added to a cycle's own (m, len bins; the new length is returned) from K_SOFT's candidates: one in the
    // last bar before the cycle, with another within FILL_TOL frames of a bar earlier (the nearest) and a mean p of at
    // least FILL_P over the two, is predicted again at every whole bar on that falls in the cycle, unless a prediction
    // lies within FILL_GAP frames: the cycle's own (a period either side too, so across its edges), the previous
    // cycle's before this one's start, or an earlier fill-in. The bar is the one K_SOFT folds on (softBarF). Not
    // inlined, as shadowCycle.
    static constexpr int FILL_TOL = 3, FILL_GAP = 6;
    static constexpr int FILL_P2 = 332;   // the two p's sum in 1/P_UNIT: 2 x 0.65 x 255, rounded up
    __attribute__((noinline)) int fillGaps(uint32_t at, int32_t backQ, int32_t pQ, float periodF, uint8_t* m,
                                           int len) const {
        const int nb = periodF >= 2.0f ? (int)periodF : 0;
        if (nb < 2 || nb > MAX_BINS || pQ <= 0) return len;
        const int64_t barQ = (int64_t)lroundf(softBarF(periodF) * (float)Q);
        if (barQ <= 2 * (int64_t)FILL_GAP * Q) return len;
        const int64_t s = -(int64_t)backQ;
        for (int k = 0; k < candN_; k++) {
            const int64_t c = (int64_t)(int32_t)(candFrame(k) - at) * Q;
            if (c >= s) break;
            if (c < s - barQ && PL_MUTANT != 75) continue;   // mutant 75: hits of any bar before, not the last one's
            int64_t best = (int64_t)FILL_TOL * Q + 1;
            int mate = -1;
            for (int i = 0; i < k; i++) {                  // oldest first
                int64_t d = (int64_t)(int32_t)(candFrame(i) - at) * Q - (c - barQ);
                if (d > (int64_t)FILL_TOL * Q) break;
                if (d < 0) d = -d;
                if (d < best) best = d, mate = i;
            }
            if (mate < 0 && PL_MUTANT != 76) continue;     // mutant 76: no repeat needed
            const int p = candP_[(candHead_ + k) % CANDS];
            const int p2 = p + (mate < 0 ? p : candP_[(candHead_ + mate) % CANDS]);
            if (p2 < FILL_P2 && PL_MUTANT != 77) continue;   // mutant 77: any score
            for (int64_t off = c + barQ - s; off < pQ; off += barQ) {
                if (off < 0 || (PL_MUTANT != 78 && filled(at, s, off, pQ, m, len))) continue;   // mutant 78: doubles
                if (len != nb) {   // no pattern of its own: the cycle's bins, none set
                    memset(m, 0, MASK_BYTES);
                    len = nb;
                }
                const int64_t j = (off * nb + pQ / 2) / pQ;
                set(m, (uint32_t)(j > nb - 1 ? nb - 1 : j));
            }
        }
        return len;
    }
    // Whether a prediction lies within FILL_GAP frames of `off` into the cycle that starts at s (Q16 from `at`).
    bool filled(uint32_t at, int64_t s, int64_t off, int32_t pQ, const uint8_t* m, int len) const {
        const int64_t gap = (int64_t)FILL_GAP * Q;
        for (int j = 0; j < len; j++) {
            if (!bitAt(m, (uint32_t)j)) continue;
            int64_t d = off - offsetQ(j, pQ, len);
            if (d < 0) d = -d;
            if (d <= gap || (pQ - d <= gap && PL_MUTANT != 79)) return true;   // mutant 79: not across the cycle's edge
        }
        if (!havePrev_ || sig_.prevLen <= 0 || off > gap) return false;
        const int64_t p0 = (int64_t)(int32_t)(prevFrame_ - at) * Q - prevBackQ_ - s;   // its start, from this one's
        for (int j = 0; j < sig_.prevLen; j++) {
            if (!bitAt(sig_.prevMask, (uint32_t)j)) continue;
            const int64_t t = p0 + offsetQ(j, prevPQ_, sig_.prevLen);
            if (t < 0 && off - t <= gap && PL_MUTANT != 80) return true;   // mutant 80: the previous cycle's ignored
        }
        return false;
    }

    // --- the shadow record (the header's Shadow) ---
    // The shadow's experts at this report: the memories alone, then K_SNARE's, K_SOFT's and K_MEM's predictions with the
    // variant's own (v) last, K_MEM's host hook only for the variant's, so every side effect (the scratch, the last
    // fold's epochs and multiple, K_MEM's memories and weights, the hook's one reading) is the variant's as without the
    // shadow; then the events. Into m and returned: the variant's prediction, the shadow's own mask when v is one of the
    // three (one computation: under -Ofast two inlined copies of a float expression may round apart). Not inlined, so
    // its locals stay out of onCycle's frame on the listener's deepest path (tools/check_stack_depth.py).
    __attribute__((noinline)) int shadowCycle(uint32_t at, int32_t backQ, int32_t pQ, float periodF, uint8_t v, float* a,
                                              float* b, uint8_t* m, const MemoryView* s3, const SlotCache::Slot* slotC,
                                              Shadow& sh) {
        sh.cycle = cycles_ + 1u;   // onCycle counts this report after the prediction
        sh.frame = at;
        sh.backQ = backQ;
        sh.pQ = pQ;
        sh.memBias = memBias_;
        // mutant 61: K_Q's choice read from K_GATE's
        sh.gate = (uint8_t)((gateSoft_ ? Shadow::GATE_SOFT : 0) | ((PL_MUTANT == 61 ? gateSoft_ : qSoft_) ? Shadow::Q_SOFT : 0));
        aloneMasks(at, backQ, pQ, periodF, a, b, s3, slotC, sh);
        static const uint8_t ex[3] = {K_SNARE, K_SOFT, K_MEM};   // Shadow::SNARE, SOFT, MEM
        const int own = v == K_SNARE ? 0 : (v == K_SOFT ? 1 : (v == K_MEM ? 2 : -1));
        for (int i = 0; i < 3; i++)
            if (i != own || PL_MUTANT == 62)   // mutant 62: the variant's own computed first (its side effects lost)
                sh.len[i] = (int16_t)predict(at, backQ, pQ, periodF, ex[i], a, b, sh.mask[i], s3, slotC, false);
        shadowEvents(at, sh);
        if (own < 0) return predict(at, backQ, pQ, periodF, v, a, b, m, s3, slotC);
        if (PL_MUTANT != 62) sh.len[own] = (int16_t)predict(at, backQ, pQ, periodF, v, a, b, sh.mask[own], s3, slotC);
        memcpy(m, sh.mask[own], MASK_BYTES);
        return sh.len[own];
    }

    // K_MEM's memories F, S3 and C each alone (the harness's memReadings, the same arithmetic): its p into b, then the
    // lock's reading into its mask; length nb when present, else 0. The templates T (a host switch, off on the chips)
    // are no expert.
    __attribute__((noinline)) void aloneMasks(uint32_t at, int32_t backQ, int32_t pQ, float periodF, float* a,
                                              float* b, const MemoryView* s3, const SlotCache::Slot* slotC,
                                              Shadow& sh) {
        for (int e = Shadow::F; e <= Shadow::C; e++) {
            sh.len[e] = 0;
            memset(sh.mask[e], 0, MASK_BYTES);
        }
        const int nb = periodF >= 2.0f ? (int)periodF : 2;
        if (!a || !b || nb > MAX_BINS || pQ <= 0) return;
        const Reader rd(this, at);
        Memories mem;
        gatherMem(rd, at, -(int64_t)backQ, pQ, periodF, nb, a, s3, slotC, mem);
        static const int ks[3] = {0, 1, 3};   // Memories' F, S3, C
        for (int i = 0; i < 3; i++) {
            if (!mem.have(ks[i])) continue;
            const int k = PL_MUTANT == 63 && i == 1 && mem.have(0) ? 0 : ks[i];   // mutant 63: S3 alone reads F's p
            for (int j = 0; j < nb; j++) b[j] = mem.p(k, j);   // F's p reads its counts in a: all of b before a is read into
            readMem(b, nb, pQ, a, sh.mask[Shadow::F + i]);
            sh.len[Shadow::F + i] = (int16_t)nb;
        }
    }

    // The events the lock checks K_SNARE's predictions against, at frames in (from, to] (the header's Shadow): each
    // frame's gated kick and stage D bits from the rings (final by `to`: the kick evidence decides 4 frames after an
    // event, stage D 2), and the candidate at the same frame's p.
    void shadowEvents(uint32_t at, Shadow& sh) const {
        const uint32_t to = at - (uint32_t)(PL_MUTANT == 59 ? 0 : LATE);   // mutant 59: events not decided yet
        // mutant 60: from the last report's frame, so its last LATE frames come twice
        uint32_t from = havePrev_ ? prevFrame_ - (uint32_t)(PL_MUTANT == 60 ? 0 : LATE) : to - (uint32_t)EV_REACH;
        if ((int32_t)(to - from) > EV_REACH) from = to - (uint32_t)EV_REACH;
        if ((int32_t)(to - from) < 0) from = to;   // a report before the last one: none
        sh.from = from;
        sh.to = to;
        sh.events = 0;
        sh.dropped = 0;
        const Reader rd(this, at);
        const int32_t ahead = (int32_t)(last_ - at);
        int k = 0;
        for (uint32_t f = from + 1u; (int32_t)(to - f) >= 0; f++) {
            const int32_t rel = (int32_t)(f - at);
            const bool kick = rd.kick(rel), sn = rd.snare(rel);
            if (!kick && !sn) continue;
            if (sh.events == Shadow::EVENTS) {
                if (sh.dropped < 0xFFFFu) sh.dropped++;
                continue;
            }
            while (k < candN_ && ahead - (int32_t)candAge(k) < rel) k++;
            const int32_t want = PL_MUTANT == 64 ? rel + 1 : rel;   // mutant 64: the candidate a frame later
            while (PL_MUTANT == 64 && k < candN_ && ahead - (int32_t)candAge(k) < want) k++;
            const bool vp = k < candN_ && ahead - (int32_t)candAge(k) == want;
            const int i = sh.events++;
            sh.evBack[i] = (uint16_t)(at - f);
            sh.evKind[i] = (uint8_t)((kick ? Shadow::EV_KICK : 0) | (sn ? Shadow::EV_SNARE : 0) | (vp ? Shadow::EV_VP : 0));
            sh.evP[i] = vp ? candP_[(candHead_ + k) % CANDS] : 0;
        }
    }

    // --- K_MEM: the memories combined by their certainty (plan 5.3 as designed; the header's K_MEM) ---
    // The memories present at one report, each read per bin: p(k, j), k = 0 F, 1 S3, 2 T, 3 C.
    struct Memories {
        const float* counts = nullptr;   // F: sum_r h_r(j) per bin (the caller's a), E epochs
        int E = 0, nb = 0, tpl = -1;
        float tMax = 0.0f;
        const MemoryView* s3 = nullptr;
        const SlotCache::Slot* c = nullptr;
        bool have(int k) const {
            return k == 0 ? counts != nullptr : (k == 1 ? s3 != nullptr : (k == 2 ? tpl >= 0 : c != nullptr));
        }
        // S3's bin for bin j: the one an event at j's phase is learned into (lround(j nbS3 / nb); RhythmSignals'
        // scoreCycle), the last half bin wrapping to bin 0
        int s3Bin(int j) const {
            int i = (int)((2 * (int64_t)j * s3->nb + nb) / (2 * (int64_t)nb));
            if (i >= s3->nb) i -= s3->nb;
            return i;
        }
        // template tpl resampled onto nb bins (AudioTracker::resamplePattern's rule)
        float t(int j) const { return resampled(SEED_TEMPLATES[tpl], SEED_TEMPLATE_BINS, j, nb); }
        float p(int k, int j) const {
            if (k == 0) return (counts[j] + 0.5f) / ((float)E + 1.0f);
            if (k == 1) {   // RhythmSignals::p, the same expression
                const int i = s3Bin(j);
                return (s3->alpha[i] / 256.0f + 0.5f) / ((s3->alpha[i] + s3->beta[i]) / 256.0f + 1.0f);
            }
            if (k == 3) return SlotCache::mapP(*c, 1.0f, nb, j);   // the slot's bin at j's phase (s3Bin's rule)
            return (2.0f * t(j) / tMax + 0.5f) / 3.0f;
        }
    };
    // dst[i] of AudioTracker::resamplePattern(src, srcLen, dst, dstLen), the same arithmetic
    static float resampled(const float* src, int srcLen, int i, int dstLen) {
        const float srcPos = (float)i / (float)dstLen * (float)srcLen;
        const int idx0 = (int)srcPos % srcLen;
        const float frac = srcPos - floorf(srcPos);
        const int idx1 = (idx0 + 1) % srcLen;
        return src[idx0] * (1.0f - frac) + src[idx1] * frac;
    }
    // binary entropy in bits, p in (0, 1)
    static float h2(float p) { return -(p * log2f(p) + (1.0f - p) * log2f(1.0f - p)); }
    // ln w for a relative entropy h: w = max(h, MEM_H_FLOOR)^(-b). The floor stands in for IDyOM's safe-expt; today's
    // memories never reach it (their p are counts with a prior, at least 1 / (2 (n + 1)) from 0 and 1).
    static float memLogWeight(float h, float bias) {
        if (h < MEM_H_FLOOR && PL_MUTANT != 44) h = MEM_H_FLOOR;   // mutant 44: no floor
        return (PL_MUTANT == 35 ? bias : -bias) * logf(h);       // mutant 35: weights not inverted
    }

    // The combined p of the memories present into out (nb bins), their normalised weights into wn (MEMS floats, per
    // memory; 0 when absent); returns how many are present. Bias b. One present: its p exactly; none: out untouched.
    static int combine(const Memories& mem, float bias, float* out, float* wn) {
        int ks[MEMS], n = 0;
        for (int k = 0; k < MEMS; k++) {
            wn[k] = 0.0f;
            if (mem.have(k)) ks[n++] = k;
        }
        if (n == 0) return 0;
        if (n == 1) {
            wn[ks[0]] = 1.0f;
            for (int j = 0; j < mem.nb; j++) out[j] = mem.p(ks[0], j);
            return 1;
        }
        // ln w = -b ln max(H_rel, floor), normalised as exp(ln w - max ln w) / sum
        float lw[MEMS], mx = 0.0f;
        for (int i = 0; i < n; i++) {
            float h = 0.0f;
            for (int j = 0; j < mem.nb; j++) h += h2(mem.p(ks[i], j));
            h /= (float)mem.nb;
            lw[i] = memLogWeight(h, bias);
            if (i == 0 || lw[i] > mx) mx = lw[i];
        }
        float W = 0.0f;
        for (int i = 0; i < n; i++) W += (lw[i] = expf(lw[i] - mx));
        for (int i = 0; i < n; i++) wn[ks[i]] = lw[i] / W;
        for (int j = 0; j < mem.nb; j++) {
            float w[MEMS];
            for (int i = 0; i < n; i++) w[i] = wn[ks[i]];
            if (PL_MUTANT == 36) {   // mutant 36: weights per bin, from each bin's own entropy
                float m2 = 0.0f, s2 = 0.0f;
                for (int i = 0; i < n; i++) {
                    w[i] = memLogWeight(h2(mem.p(ks[i], j)), bias);
                    if (i == 0 || w[i] > m2) m2 = w[i];
                }
                for (int i = 0; i < n; i++) s2 += (w[i] = expf(w[i] - m2));
                for (int i = 0; i < n; i++) w[i] /= s2;
            }
            float g1 = 0.0f, g0 = 0.0f, ar = 0.0f;
            for (int i = 0; i < n; i++) {
                const float p = mem.p(ks[i], j);
                g1 += w[i] * logf(p);
                g0 += w[i] * logf(1.0f - p);
                ar += w[i] * p;
            }
            if (PL_MUTANT == 34) out[j] = ar;                 // mutant 34: the arithmetic mean
            else if (PL_MUTANT == 41) out[j] = expf(g1);      // mutant 41: not normalised over {hit, no hit}
            else out[j] = 1.0f / (1.0f + expf(g0 - g1));
        }
        return n;
    }

    // F's counts (the lock's fold as counts): per bin sum_r h_r(j), h_r the train's largest value (stage D's events: 1;
    // K_SOFT's candidates: p) times max(0, 1 - |d| / 2), d the frame's distance from the bin's position in epoch r
    // (frames), into c.
    void countBins(const Reader& rd, uint32_t at, const int64_t* e0s, int E, int nb, int32_t pQ, bool soft,
                   float* c) const {
        int cur[EPOCHS] = {0};   // soft: each epoch's first candidate not before its last bin's window start
        const int32_t ahead = (int32_t)(last_ - at);
        for (int j = 0; j < nb; j++) {
            const int64_t off = offsetQ(j, pQ, nb);
            float sum = 0.0f;
            for (int r = 0; r < E; r++) {
                const int64_t pos = e0s[r] + off;
                // the frames with |d| < 2 (the window's ends weigh 0)
                const int32_t lo = -floorQ(-(pos - 2 * Q)), hi = floorQ(pos + 2 * Q);
                float h = 0.0f;
                // soft: the epoch's first candidate at or after the window (the windows only move up), then a scan
                int k = cur[r];
                while (soft && k < candN_ && ahead - (int32_t)candAge(k) < lo) k++;
                cur[r] = k;
                for (int32_t f = lo; f <= hi; f++) {
                    int64_t d = (int64_t)f * Q - pos;
                    if (d < 0) d = -d;
                    float w = 1.0f - (float)d / (float)(2 * Q);
                    if (PL_MUTANT == 38) w = d <= Q ? 1.0f : 0.0f;   // mutant 38: the box, any value within +-1 frame
                    if (w <= 0.0f) continue;
                    float x;
                    if (!soft) {
                        x = rd.snare(f) ? 1.0f : 0.0f;
                    } else {   // the candidate at frame f, if any
                        while (k < candN_ && ahead - (int32_t)candAge(k) < f) k++;
                        x = k < candN_ && ahead - (int32_t)candAge(k) == f
                                ? (float)candP_[(candHead_ + k) % CANDS] / (float)P_UNIT
                                : 0.0f;
                    }
                    if (x * w > h) h = x * w;
                }
                sum += PL_MUTANT == 37 ? expf(-0.2f * (float)r) * h : h;   // mutant 37: recency weights
            }
            c[j] = sum;
        }
    }

    // T: the template of highest cosine with F's counts resampled to 16 bins (AudioTracker's resampling and cosine,
    // the first of equals), refused at MEM_T_SIM or below (-1); tMax its largest value resampled onto nb.
    static int bestTemplate(const float* counts, int nb, float& tMax) {
        float d[SEED_TEMPLATE_BINS];
        for (int i = 0; i < SEED_TEMPLATE_BINS; i++) d[i] = resampled(counts, nb, i, SEED_TEMPLATE_BINS);
        int best = -1;
        float bestSim = 0.0f;
        for (int t = 0; t < NUM_SEED_TEMPLATES; t++) {
            float dot = 0.0f, na = 0.0f, nt = 0.0f;
            for (int i = 0; i < SEED_TEMPLATE_BINS; i++) {
                dot += d[i] * SEED_TEMPLATES[t][i];
                na += d[i] * d[i];
                nt += SEED_TEMPLATES[t][i] * SEED_TEMPLATES[t][i];
            }
            const float denom = sqrtf(na) * sqrtf(nt);
            const float sim = denom > 1e-10f ? dot / denom : 0.0f;   // no evidence: no template (AudioTracker's)
            if (sim > bestSim) {
                bestSim = sim;
                best = t;
            }
        }
        if (best < 0 || (bestSim <= MEM_T_SIM && PL_MUTANT != 43)) return -1;   // mutant 43: never refused
        tMax = 0.0f;
        for (int j = 0; j < nb; j++) {
            const float t = resampled(SEED_TEMPLATES[best], SEED_TEMPLATE_BINS, j, nb);
            if (t > tMax) tMax = t;
        }
        return best;
    }

    // K_MEM's predicted bins for the cycle (s, pQ; nb bins): F's counts into a, the combination into b, its min-max
    // into a, then the lock's reading (the peak rule, one per match window).
    // The memories present at this report (F's counts into a), for K_MEM and the shadow's memories alone.
    void gatherMem(const Reader& rd, uint32_t at, int64_t s, int32_t pQ, float periodF, int nb, float* a,
                   const MemoryView* s3, const SlotCache::Slot* slotC, Memories& mem) {
        mem.nb = nb;
        int64_t e0s[EPOCHS];
        const int E = epochs(rd, at, s, pQ, false, e0s);
        if (E >= 2) {
            countBins(rd, at, e0s, E, nb, pQ, gateSoft_, a);
            mem.counts = a;
            mem.E = E;
        }
        // mutant 40: S3 present at any period
        if (s3 && s3->alpha && s3->beta && s3->nb > 0 && (ratioOne(s3->periodF, periodF) || PL_MUTANT == 40)) {
            bool any = false;
            for (int i = 0; i < s3->nb && !any; i++) any = s3->alpha[i] + s3->beta[i] > 0;
            if (any) mem.s3 = s3;
        }
        // cppcheck-suppress knownConditionTrueFalse ; a host switch: the harness sets it, the chips never do
        if (mem.counts && memTemplates()) mem.tpl = bestTemplate(a, nb, mem.tMax);
        // C (4b MEM): the recalled slot, on the cycle in force's period as S3 (none on the chips)
        if (slotC && slotC->nb > 0 && ratioOne(slotC->periodF(), periodF)) mem.c = slotC;
    }

    __attribute__((noinline)) int predictMem(const Reader& rd, uint32_t at, int64_t s, int32_t pQ, float periodF,
                                             int nb, float* a, float* b, uint8_t* m, const MemoryView* s3,
                                             const SlotCache::Slot* slotC, bool hook) {
        Memories mem;
        gatherMem(rd, at, s, pQ, periodF, nb, a, s3, slotC, mem);
        float wn[MEMS];
        const int n = combine(mem, PL_MUTANT == 48 ? (float)MEM_BIAS : (float)memBias_, b, wn);   // mutant 48: b ignored
        for (int k = 0; k < MEMS; k++) {
            if (mem.have(k)) memMask_ = (uint8_t)(memMask_ | (1u << k));
            if (k < 3) memW_[k] = (uint8_t)(wn[k] * (float)P_UNIT + 0.5f);
        }
        if (mem.tpl >= 0) memMask_ = (uint8_t)(memMask_ | (mem.tpl << 4));
#ifdef BLINKY_HOST_HARNESS
        if (hook && memReadingHook()) memReadings(mem, pQ, s3);   // before a is overwritten: F's counts are in it
#else
        (void)hook;
#endif
        if (n == 0) return 1;
        readMem(b, nb, pQ, a, m);
        return nb;
    }

    // K_MEM's reading of a per-bin p (nb bins): its min-max into a, then the peak rule and one prediction per match
    // window into m.
    static void readMem(const float* p, int nb, int32_t pQ, float* a, uint8_t* m) {
        float mn = p[0], mx = p[0];
        for (int j = 1; j < nb; j++) {
            if (p[j] < mn) mn = p[j];
            if (p[j] > mx) mx = p[j];
        }
        const float range = mx - mn;
        for (int j = 0; j < nb; j++)
            a[j] = PL_MUTANT == 42 ? p[j] : (range > 1e-10f ? (p[j] - mn) / range : 0.0f);   // mutant 42: no min-max
        peakMask(a, nb, m);
        oneMatchWindow(a, nb, pQ, m);
    }

#ifdef BLINKY_HOST_HARNESS
    // Each memory's own reading (memReadingHook): readMem of its p alone, which is K_MEM's own when it is the only one
    // present (combine gives its p exactly). Reads only.
    static void memReadings(const Memories& mem, int32_t pQ, const MemoryView* s3) {
        MemReading r;
        memset(&r, 0, sizeof r);
        r.nb = mem.nb;
        if (s3) {
            r.s3Nb = s3->nb;
            r.s3PeriodF = s3->periodF;
        }
        float p[MAX_BINS], a[MAX_BINS];
        for (int k = 0; k < MEMS; k++) {
            if (!mem.have(k)) continue;
            r.present = (uint8_t)(r.present | (1u << k));
            for (int j = 0; j < mem.nb; j++) p[j] = mem.p(k, j);
            readMem(p, mem.nb, pQ, a, r.masks[k]);
        }
        memReadingHook()(r);
    }
#endif

    // The epochs the fold reads for a cycle starting at s (Q16, relative to `at`) with period pQ: up to EPOCHS starts,
    // newest first, into e0s; each within BUFFER frames (K_FREEZE: its breaks skipped, up to FREEZE_BACK) and at or after
    // the first frame heard. Returns how many.
    int epochs(const Reader& rd, uint32_t at, int64_t s, int32_t pQ, bool freeze, int64_t* e0s) {
        BreakCache cache;
        const uint32_t heard = at - first_;
        const uint32_t since = heard > (uint32_t)(4 * RING) ? (uint32_t)(4 * RING) : heard;
        int E = 0, skipped = 0;
        for (int k = 0; E < EPOCHS; k++) {
            const int64_t e0 = s - (int64_t)(k + 1) * pQ;
            const int64_t reachQ = freeze ? (int64_t)FREEZE_BACK * Q < (int64_t)BUFFER * Q + (int64_t)skipped * pQ
                                                ? (int64_t)FREEZE_BACK * Q
                                                : (int64_t)BUFFER * Q + (int64_t)skipped * pQ
                                          : (int64_t)BUFFER * Q;
            // an epoch must start at or after the first frame heard (the clock's start in the harness; any uptime, and
            // the uint32 clock's wrap, on a chip)
            if ((int64_t)since * Q + e0 < 0 || (int64_t)(k + 1) * pQ > reachQ) break;
            if (PL_MUTANT == 8) e0s[E] = e0 + pQ;   // mutant: the newest epoch is the cycle itself (reads the future)
            if (freeze && inBreak(rd, at, e0, pQ, s, cache)) {
                skipped++;
                continue;
            }
            if (PL_MUTANT != 8) e0s[E] = e0;
            E++;
        }
        lastEpochs_ = (uint8_t)E;
        lastSkipped_ = (uint8_t)(skipped > 255 ? 255 : skipped);
        return E;
    }

    // The fold's trains: tr(r, i, t0, t1) gives the train at frames i and i + 1 (relative to the report) for epoch r,
    // in units (K's: an event is 1; K_SOFT's: p in 1/P_UNIT). For one epoch, i only grows from call to call.
    struct KickTrain {
        const Reader* rd;
        bool snare;
        void operator()(int, int32_t i, int32_t& t0, int32_t& t1) const {
            t0 = rd->train(i, snare);
            t1 = rd->train(i + 1, snare);
        }
    };
    // K_SOFT's: the candidates' p summed per frame, through one cursor per epoch (the candidates are in frame order)
    struct SoftTrain {
        const PatternLockSignal* o;
        int32_t ahead;   // the newest frame heard relative to the report
        int16_t cur[EPOCHS];
        bool hard;   // every candidate weighs 1 (Design 1's mutant 2 only)
        // seek: each epoch's cursor starts by binary search (Design 1's spread fold starts mid-cycle every frame; the
        // same candidates, found in log time); otherwise from the oldest, as K_SOFT's whole fold reads them
        SoftTrain(const PatternLockSignal* self, uint32_t at, bool hardEvents = false, bool seek = false)
            : o(self), ahead((int32_t)(self->last_ - at)), hard(hardEvents) {
            for (int r = 0; r < EPOCHS; r++) cur[r] = (int16_t)(seek ? -1 : 0);
        }
        int32_t rel(int k) const { return ahead - (int32_t)o->candAge(k); }
        int32_t weight(int k) const {
            if (PL_MUTANT == 23 || hard) return P_UNIT;   // mutant 23: every candidate weighs 1
            return o->candP_[(o->candHead_ + k) % CANDS];
        }
        void operator()(int r, int32_t i, int32_t& t0, int32_t& t1) {
            int k = cur[r];
            if (k < 0) {   // the first candidate at or after i (the candidates are in frame order)
                int hi = o->candN_;
                k = 0;
                while (k < hi) {
                    const int mid = (k + hi) / 2;
                    if (rel(mid) < i) k = mid + 1;
                    else hi = mid;
                }
            }
            while (k < o->candN_ && rel(k) < i) k++;
            cur[r] = (int16_t)k;
            t0 = t1 = 0;
            for (; k < o->candN_; k++) {
                const int32_t f = rel(k);
                if (f == i) t0 += weight(k);
                else if (f == i + 1) t1 += weight(k);
                else break;
            }
        }
    };

    // Per bin the Winsorized, recency-weighted mean of the epochs' train (linear between frames) and its variance, into
    // a and b; unit: one train unit's value. Bins j0 to j1 (all by default: Design 1 spreads its folds over frames).
    template <class Train>
    static void foldBins(const int64_t* e0s, int E, int nb, int32_t pQ, Train& tr, float unit, float* a, float* b,
                         int j0 = 0, int j1 = -1) {
        static const float W[EPOCHS] = {1.0f,        0.81873075f, 0.67032005f, 0.54881164f, 0.44932896f, 0.36787944f,
                                        0.30119421f, 0.24659696f, 0.20189652f, 0.16529889f, 0.13533528f, 0.11080316f};
        if (j1 < 0) j1 = nb;
        for (int j = j0; j < j1; j++) {
            const int64_t off = offsetQ(j, pQ, nb);
            int32_t v[EPOCHS];
            for (int r = 0; r < E; r++) {
                const int64_t pos = e0s[r] + off;
                const int32_t i = floorQ(pos);
                const int32_t frac = (int32_t)(pos - (int64_t)i * Q);
                int32_t t0, t1;
                tr(r, i, t0, t1);
                v[r] = t0 * (Q - frac) + t1 * frac;
            }
            int lo = -1, hi = -1;
            if (E >= 4 && PL_MUTANT != 7) {   // mutant 7: no Winsorizing
                lo = hi = 0;
                for (int r = 1; r < E; r++) {
                    if (v[r] < v[lo]) lo = r;
                    if (v[r] > v[hi]) hi = r;
                }
            }
            float tot = 0.0f, sm = 0.0f, sq = 0.0f;
            for (int r = 0; r < E; r++) {
                if (r == lo || r == hi) continue;
                const float x = (float)v[r] * unit;
                tot += W[r];
                sm += W[r] * x;
                sq += W[r] * x * x;
            }
            const float mean = sm / tot;
            const float var = sq / tot - mean * mean;
            a[j] = mean;
            b[j] = var > 0.0f ? var : 0.0f;
        }
    }

    // The CV blend of one bin (its mean and variance over the epochs) toward the fold's mean: shape()'s, and the
    // forecast Design 1 scores (barStep), one rule.
    static float blend(float mean, float var, float foldMean) {
        const float cv = mean > 0.01f ? sqrtf(var) / mean : 1.0f;
        const float rel = 1.0f / (1.0f + cv * cv);
        return mean * rel + foldMean * (1.0f - rel);
    }
    // The fold's pattern from its per-bin means and variances (a, b): the CV blend toward the fold's mean, min-max into
    // a, then the predicted bins into m (the peak rule, one per match window at the period pQ).
    static void shape(float* a, const float* b, int nb, int32_t pQ, uint8_t* m) {
        float fm = 0.0f;
        for (int j = 0; j < nb; j++) fm += a[j];
        fm /= (float)nb;
        float mn = 0.0f, mx = 0.0f;
        for (int j = 0; j < nb; j++) {
            a[j] = blend(a[j], b[j], fm);
            if (j == 0 || a[j] < mn) mn = a[j];
            if (j == 0 || a[j] > mx) mx = a[j];
        }
        const float range = mx - mn;
        for (int j = 0; j < nb; j++) a[j] = range > 1e-10f ? (a[j] - mn) / range : 0.0f;
        peakMask(a, nb, m);
        oneMatchWindow(a, nb, pQ, m);
    }

    // K_SOFT's candidate k (0 the oldest): its age in frames from the newest frame heard, and its frame
    uint32_t candAge(int k) const {
        return (uint16_t)((uint16_t)last_ - candF_[(candHead_ + k) % CANDS]);
    }
    uint32_t candFrame(int k) const { return last_ - candAge(k); }

    // --- the check ---
    struct Item {
        int32_t t;        // Q16, relative to the report frame (|t| < 2^31: the checked span is at most MAX_SPAN)
        int8_t match;     // the other side's index in the run, or -1
    };
    static constexpr int32_t MAX_SPAN = 16384;   // frames: the stream's reach back from a report (|t| < 2^31 in Q16)

    // One predictor's check against the gated kick events (the lock rule): the signal's, and the fold's (the
    // reference).
    struct Check {
        uint8_t prevMask[MASK_BYTES] = {0};   // the previous cycle's bins (checked up to this cycle's start)
        int32_t pendT[2][PEND] = {{0}};       // the open run carried to the next report: events', predictions' times
        int32_t lateT[2] = {0, 0};            // predictions of the cycle that ended, between the check's end and its own
        uint8_t pendN[2] = {0, 0};
        uint8_t lateN = 0;                    // at most 2: they are at least 50 ms apart (oneMatchWindow), in 5 frames
        uint32_t fed = 0, runSplits = 0;
        uint16_t hist = 0;
        int16_t prevLen = 0;
        uint8_t histN = 0;
        bool haveFed = false, locked = false;
    };

    void outcome(Check& c, bool hit) const {
        c.hist = (uint16_t)((c.hist << 1) | (hit ? 1u : 0u));
        if (c.histN < HIST) c.histN++;
        if (&c == &sig_ && checksBoth()) return;   // the lock is trial()'s
        const int off = PL_MUTANT == 1 ? 1 : lockOff_;   // mutant 1: no dead band
        if (c.histN >= LOCK_ON && (c.hist & lowMask(LOCK_ON)) == lowMask(LOCK_ON)) c.locked = true;
        else if (c.histN >= off && (c.hist & lowMask(off)) == 0) c.locked = false;
    }

    // The canonical matching on one run (closest pairs first by (distance, event, prediction); then for each free
    // event in order an augmenting path, neighbours nearest first), then its outcomes in time order.
    void settle(Check& c, Item* ev, int ne, Item* pr, int np) {
        for (int i = 0; i < ne; i++) ev[i].match = -1;
        for (int j = 0; j < np; j++) pr[j].match = -1;
        for (;;) {   // closest first
            int bi = -1, bj = -1;
            int32_t bd = 0;
            for (int i = 0; i < ne; i++) {
                if (ev[i].match >= 0) continue;
                for (int j = 0; j < np; j++) {
                    if (pr[j].match >= 0) continue;
                    const int32_t d = ev[i].t > pr[j].t ? ev[i].t - pr[j].t : pr[j].t - ev[i].t;
                    if (d > TOL_Q) continue;
                    if (bi < 0 || d < bd) { bi = i; bj = j; bd = d; }   // ties: the first (event, prediction)
                }
            }
            if (bi < 0) break;
            ev[bi].match = (int8_t)bj;
            pr[bj].match = (int8_t)bi;
        }
        for (int i0 = 0; i0 < ne && PL_MUTANT != 9; i0++) {   // mutant 9: closest pairs only
            if (ev[i0].match >= 0) continue;
            augment(ev, ne, pr, np, i0);
        }
        // outcomes: hits at their events' times, misses at unmatched events and predictions; a hit first at a tie
        int i = 0, j = 0;
        for (;;) {
            while (j < np && pr[j].match >= 0) j++;
            if (i >= ne && j >= np) break;
            if (j >= np || (i < ne && (ev[i].t < pr[j].t || (ev[i].t == pr[j].t && ev[i].match >= 0)))) {
                outcome(c, ev[i].match >= 0);
                if (PL_MUTANT == 70 && ev[i].match < 0 && lockEvidence() > 0.0f && &c == &sig_) {   // mutant 70: an extra is a miss
                    setEvidence(lockEvidence() - 1.0f);
                    if (evidence_ == 0) c.locked = false;
                }
                i++;
            } else {
                outcome(c, false);
                j++;
            }
        }
    }

    // The neighbour of event i after (d0, j0) in (distance, index) order, unvisited; -1 if none.
    static int nextNeighbour(const Item* ev, int i, const Item* pr, int np, int32_t& d0, int8_t& j0, uint32_t seen) {
        int bj = -1;
        int32_t bd = 0;
        for (int j = 0; j < np; j++) {
            if (seen & (1u << j)) continue;
            const int32_t d = ev[i].t > pr[j].t ? ev[i].t - pr[j].t : pr[j].t - ev[i].t;
            if (d > TOL_Q) continue;
            if (j0 >= 0 && (d < d0 || (d == d0 && j <= j0))) continue;   // already tried
            if (bj < 0 || d < bd) { bj = j; bd = d; }
        }
        if (bj >= 0) { d0 = bd; j0 = (int8_t)bj; }
        return bj;
    }

    // One depth-first search for an augmenting path from the free event i0 (each prediction visited once).
    static void augment(Item* ev, int ne, Item* pr, int np, int i0) {
        (void)ne;
        int8_t stackE[RUN];
        int32_t stackD[RUN];
        int8_t stackJ[RUN];
        int8_t via[RUN];     // per prediction: the event that reached it
        uint32_t seen = 0;
        int depth = 0;
        stackE[0] = (int8_t)i0;
        stackD[0] = 0;
        stackJ[0] = -1;
        depth = 1;
        while (depth > 0) {
            const int e = stackE[depth - 1];
            const int j = nextNeighbour(ev, e, pr, np, stackD[depth - 1], stackJ[depth - 1], seen);
            if (j < 0) { depth--; continue; }
            seen |= 1u << j;
            via[j] = (int8_t)e;
            if (pr[j].match < 0) {   // free: flip the path back to i0
                int jj = j;
                for (;;) {
                    const int ee = via[jj];
                    const int prev = ev[ee].match;
                    ev[ee].match = (int8_t)jj;
                    pr[jj].match = (int8_t)ee;
                    if (ee == i0) break;
                    jj = prev;
                }
                return;
            }
            if (depth < RUN) {
                stackE[depth] = pr[j].match;
                stackD[depth] = 0;
                stackJ[depth] = -1;
                depth++;
            }
        }
    }

    // Adds the items after the last report up to this one's frame `at` (events at frames in (fed, at]; the previous
    // cycle's bins before this cycle's start, this cycle's (cur, curLen) from its start; both after `fed` and at most
    // `at`) to c's stream in time order, settling each run once complete; the open run waits in c.pend.
    static constexpr int64_t WAIT_UNIT = 4;   // wait_'s steps, Q16: NEAR frames fit 16 bits
    // The variants whose check reads the gated kicks and stage D's events; mutant 19: kicks only.
    bool checksBoth() const {
        return (variant_ == K_SNARE || variant_ == K_SOFT || variant_ == K_GATE || variant_ == K_MEM || variant_ == K_Q) &&
               PL_MUTANT != 19;
    }
    void setEvidence(float e) {
        const float top = PL_MUTANT == 73 ? 7.9f : LOCK_A;   // mutant 73: a higher cap
        evidence_ = (uint16_t)((e < 0.0f ? 0.0f : e > top ? top : e) * EV_UNIT + 0.5f);
    }
    // An event's weight at a frame relative to the report, 0 with none.
    // k: the candidate search's place, for calls in ascending rel (0 at the first).
    float evWeight(const Reader& rd, int32_t rel, int& k) const {
        if (rd.kick(rel)) return 1.0f;
        // a candidate's place relative to the report: the newest frame's (maxRel) less its age
        while (k < candN_ && rd.maxRel - (int32_t)candAge(k) < rel) k++;
        if (k >= candN_ || rd.maxRel - (int32_t)candAge(k) != rel) return 0.0f;
        if (PL_MUTANT == 72) return 1.0f;   // mutant 72: every candidate a full hit
        return (float)candP_[(candHead_ + k) % CANDS] / (float)P_UNIT;
    }
    // What a prediction placed at random over the last BUFFER frames before the check's end would have read.
    float chanceLevel(const Reader& rd, uint32_t at, int32_t late) const {
        const int64_t heard = (int64_t)(int32_t)(at - first_) + 1 - late;
        const int n = heard < BUFFER ? (int)(heard < 0 ? 0 : heard) : BUFFER;
        static_assert(2 * NEAR + 1 <= 8, "the window fits its ring");
        float win[8] = {0.0f};   // the weights of the last 8 frames, frame r at r & 7
        int k = 0;
        float sum = 0.0f, m = 0.0f;   // m: the largest weight at r - 2 NEAR .. r, last seen at mAt
        const int32_t from = -late - n + 1;
        int32_t mAt = from - NEAR;
        for (int32_t r = from - NEAR; r <= -late + NEAR; r++) {
            // past the check's end the kicks may still be rejected and candidates undecided: read none there
            const float x = r <= -late ? evWeight(rd, r, k) : 0.0f;
            win[r & 7] = x;
            if (x >= m) {
                m = x;
                mAt = r;
            } else if (r - mAt > 2 * NEAR) {   // it left the window: the largest of what is in it
                m = 0.0f;
                for (int32_t i = r - 2 * NEAR; i <= r; i++)
                    if (win[i & 7] >= m) { m = win[i & 7]; mAt = i; }
            }
            if (r - NEAR >= from) sum += m;
        }
        return (sum + 0.5f) / ((float)n + 1.0f);
    }
    // One prediction at t (Q16, relative to the report) judged: the largest weight within 50 ms of it against chance q.
    void trial(Check& c, const Reader& rd, int64_t t, float q) {
        float w = 0.0f;
        int k = 0;
        for (int32_t r = -floorQ(-(t - TOL_Q)); (int64_t)r * Q <= t + TOL_Q; r++) {
            const float x = evWeight(rd, r, k);
            if (x > w) w = x;
        }
        if (PL_MUTANT == 71) q = 0.05f;   // mutant 71: busy music not allowed for
        const float h = q + (1.0f - q) * LOCK_RIGHT;
        const float e = lockEvidence() + w * logf(h / q) + (1.0f - w) * logf((1.0f - h) / (1.0f - q));
        setEvidence(e);
        if (e >= LOCK_A) c.locked = true;
        else if (e <= 0.0f) c.locked = false;
    }

    void feed(Check& c, const uint8_t* cur, int curLen, uint32_t at, bool both) {
        Item ev[RUN], pr[RUN];
        int ne = 0, np = 0;
        int64_t lastT = 0;
        bool any = false;
        // the check reads up to `late` frames before the report; the times carried over are relative to that frame (c.fed)
        const int32_t late = both && PL_MUTANT != 21 ? LATE : 0;   // mutant 21: reads events not decided yet
        const int64_t endQ = -(int64_t)late * Q;
        const int32_t gap = (int32_t)(at - c.fed);
        if (c.haveFed && gap < 0) return;   // a report before the last one: nothing new
        const bool cont = c.haveFed && gap <= MAX_SPAN;   // the stream continues from the last report
        if (cont) {   // the open run, rebased to `at`
            for (int i = 0; i < c.pendN[0]; i++) ev[ne++].t = c.pendT[0][i] - gap * Q;
            for (int i = 0; i < c.pendN[1]; i++) pr[np++].t = c.pendT[1][i] - gap * Q;
            for (int i = 0; i < ne; i++) {
                if (!any || ev[i].t > lastT) lastT = ev[i].t;
                any = true;
            }
            for (int i = 0; i < np; i++) {
                if (!any || pr[i].t > lastT) lastT = pr[i].t;
                any = true;
            }
        } else {   // too long ago to rebase: its items are misses
            for (int i = 0; i < c.pendN[0] + c.pendN[1] + c.lateN; i++) outcome(c, false);
            c.lateN = 0;
        }
        c.pendN[0] = c.pendN[1] = 0;
        int64_t carried[2];   // the last report's late predictions: before every bin read below
        const int nCarried = c.lateN;
        for (int i = 0; i < nCarried; i++) carried[i] = (int64_t)c.lateT[i] - (int64_t)gap * Q;
        c.lateN = 0;
        int iCarried = 0;
        const Reader rd(this, at);
        const bool judging = &c == &sig_ && checksBoth();
        const float q = judging ? chanceLevel(rd, at, late) : 0.0f;
        if (judging && haveWait_) {   // the last report's waiting prediction (a new stream: too long ago to judge)
            haveWait_ = false;
            if (cont) trial(c, rd, (int64_t)wait_ * WAIT_UNIT - (int64_t)(SETTLED + (int32_t)(at - (c.fed + (uint32_t)late))) * Q, q);
        }
        const int64_t sCur = -(int64_t)curBackQ_;
        // the lower bound (exclusive): the last report's frame; a new stream starts at this cycle's start less TOL
        const int64_t low = cont ? -(int64_t)gap * Q : sCur - TOL_Q - 1;
        // the previous cycle's bins, then this one's, as one ascending sequence of (cycle, bin)
        int stage = havePrev_ ? 0 : 1, j = 0;
        int32_t r = -floorQ(-low);                // the first event frame: > low
        if ((int64_t)r * Q <= low) r++;
        for (;;) {
            int64_t tp = 0;
            bool haveP = iCarried < nCarried;
            if (haveP) tp = carried[iCarried];
            while (stage < 2 && !haveP) {
                const uint8_t* mk = stage == 0 ? c.prevMask : cur;
                const int mlen = stage == 0 ? c.prevLen : curLen;
                const int32_t pq = stage == 0 ? prevPQ_ : curPQ_;
                const int64_t s0 = stage == 0 ? (int64_t)(int32_t)(prevFrame_ - at) * Q - prevBackQ_ : sCur;
                while (j < mlen) {
                    if (bitAt(mk, (uint32_t)j)) {
                        const int64_t t = s0 + offsetQ(j, pq, mlen);
                        if (stage == 0 && t >= sCur) { j = mlen; break; }   // past its cycle
                        if (t > endQ) {   // not yet: this cycle's bins are read again at the next report, the last's aren't
                            if (stage == 0 && t <= 0 && c.lateN < 2 && PL_MUTANT != 22)   // mutant 22: forgotten
                                c.lateT[c.lateN++] = (int32_t)(t - endQ);
                            j++;
                            continue;
                        }
                        if (t > low && (stage == 1 || t < sCur)) { tp = t; haveP = true; break; }
                    }
                    j++;
                }
                if (!haveP) { stage++; j = 0; }
            }
            while (r <= -late && !rd.hit(r, both)) r++;
            const bool haveE = r <= -late;
            if (!haveE && !haveP) break;
            const int64_t te = (int64_t)r * Q;
            const bool takeE = haveE && (!haveP || te <= tp);
            const int64_t t = takeE ? te : tp;
            // a gap wider than TOL ends a run (no pair can cross it); a full side splits it (counted)
            const bool full = (takeE ? ne : np) == RUN;
            if (any && (t - lastT > TOL_Q || full)) {
                if (full && t - lastT <= TOL_Q) c.runSplits++;
                settle(c, ev, ne, pr, np);
                ne = np = 0;
            }
            if (takeE) {
                ev[ne++].t = (int32_t)t;
                r++;
            } else {
                if (judging) {
                    if (t > -(int64_t)SETTLED * Q && PL_MUTANT != 74) {   // mutant 74: judged on events not final yet
                        wait_ = (uint16_t)((t + (int64_t)SETTLED * Q) / WAIT_UNIT);
                        haveWait_ = true;
                    } else {
                        trial(c, rd, t, q);
                    }
                }
                pr[np++].t = (int32_t)t;
                if (iCarried < nCarried) iCarried++;
                else j++;
            }
            lastT = t;
            any = true;
        }
        // complete when nothing later can join: every later item is after the check's end (time > endQ)
        if (any && (ne || np)) {
            const bool complete = lastT + TOL_Q <= endQ || PL_MUTANT == 2;   // mutant 2: no carry-over
            if (complete || ne > PEND || np > PEND) {
                if (!complete) c.runSplits++;
                settle(c, ev, ne, pr, np);
            } else {
                for (int i = 0; i < ne; i++) c.pendT[0][i] = ev[i].t - (int32_t)endQ;
                for (int i = 0; i < np; i++) c.pendT[1][i] = pr[i].t - (int32_t)endQ;
                c.pendN[0] = (uint8_t)ne;
                c.pendN[1] = (uint8_t)np;
            }
        }
        c.fed = at - (uint32_t)late;
        c.haveFed = true;
    }

    // the rings: one bit per frame, slot frame % ring
    uint8_t kick_[RING / 8] = {0};
    uint8_t snare_[SN_RING / 8] = {0};
    // the cycle in force: its reported mask, K's raw mask (K_HOLD), the fold's bins, where it started and its period;
    // the previous cycle's start and period (its bins before this one's start are checked at this cycle's report)
    uint8_t mask_[MASK_BYTES] = {0};
    uint8_t raw_[MASK_BYTES] = {0};
    uint8_t foldMask_[MASK_BYTES] = {0};
    // K_SOFT's candidates, oldest first from candHead_: each frame's low 16 bits and the hit score's p in 1/P_UNIT
    uint16_t candF_[CANDS] = {0};
    uint8_t candP_[CANDS] = {0};
    uint32_t candDropped_ = 0;
    Check sig_, ref_;   // the signal's check and the fold's
    uint32_t last_ = 0, first_ = 0, evicted_ = 0, curFrame_ = 0, prevFrame_ = 0, cycles_ = 0, foldRefused_ = 0;
    uint32_t seq_ = 0;   // the record's sequence count: odd while onCycle runs
    int32_t curBackQ_ = 0, curPQ_ = 0, prevBackQ_ = 0, prevPQ_ = 0;
    float curP_ = 0.0f;
    uint16_t evidence_ = 0;   // the sum of the trials, in 1 / EV_UNIT
    uint16_t wait_ = 0;       // and the prediction waiting to be judged: its time after SETTLED before its report, / WAIT_UNIT
    float swCount_ = 0.0f;   // K_GATE: the leaky count of period switches
    int16_t curLen_ = 0, rawLen_ = 0, foldLen_ = 0;
    uint8_t lockOff_ = LOCK_OFF, variant_ = DEFAULT_VARIANT, memBias_ = MEM_BIAS, lastEpochs_ = 0, lastSkipped_ = 0, lastMult_ = 1;
    uint8_t candHead_ = 0, candN_ = 0;
    uint8_t memMask_ = 0, memW_[3] = {0, 0, 0};   // K_MEM's memories (and template) and weights at the last report
    // one byte (R6); set in the constructor: C++11 has no initializers for bit-fields
    bool haveFrame_ : 1, haveEvicted_ : 1, haveCur_ : 1, havePrev_ : 1;
    bool haveWait_ : 1;
    bool gateSoft_ : 1, qSoft_ : 1;   // K_GATE's and K_Q's choice at the last report
    bool fill_ : 1;                   // fillGaps (the setting plfill)
    bool share_ : 1;                  // shareBeats (the setting plshare)
    BarCycle bar_;   // Design 1 (off: never read)
};
