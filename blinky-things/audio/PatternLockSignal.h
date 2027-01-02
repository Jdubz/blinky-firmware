#pragma once
// The pattern lock signal for the LEDs (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.27; reported, and its
// lock state read by the vote's memory, VoteMemory.h).
//
// Held by RhythmSignals, which reports each cycle to it (the check of the cycle that ended, then the next cycle's predicted
// hits) with the two lists it reads: the drum events (DrumEvents.h: the kick events the kick evidence kept, the kick gate,
// and the snare stage D events) and the scored onset candidates (HitHistory.h).
//
// Predicted hits: one rule (plan 5.3n; the owner's choice, 2026-12-30, on the box's chips: PL_f over its bar null
// 0.43 -> 0.49 on the ESP32-S3 and 0.43 -> 0.48 on the nRF52840 against the rule it replaced, which switched between
// a fold of stage D's events and this one without the sharing). It is a fold (up to 12 epochs of the bar before the
// cycle's start, within 792 frames; per bin the Winsorized, recency-weighted mean, decay 0.2 per epoch, the first
// minimum and maximum epoch left out from 4 epochs on, its CV blend toward the fold's mean, min-max) on every
// candidate the snare score scores, each weighted by the hit score's p (SnareScore::pHit: fitted to any labelled kick
// or snare):
//   the bar      the multiple of the cycle's period that is 1.5-3 s (barMultiple, powers of two; the period itself when
//                it is longer). More recall pays only with a bar-long memory and the reverse (plan §9, 2026-12-14)
//   the sharing  the bar's beats back each other up (shareBeats)
//   the bins     the pattern's local maxima >= 0.5, one per match window (of two closer than 50 ms on the circle, the
//                higher; plan §7 item 7b) at the bar's period, then those before the cycle's own period, each on the
//                cycle's nearest bin, then one per match window on the cycle's circle
// The lock (label-free, causal): the predicted hits (each cycle's bins, from its start to the next cycle's) are matched
// one to one within +-50 ms, as one stream, to the gated kick events and stage D's events together, a kick within 3
// frames (48 ms) of a stage D event being the same hit, counted once: at each cycle report the items up to the check's
// end are added in time order; a run of items closer than 50 ms to each other is settled (closest pairs first, then
// augmenting paths) once no later item can join it, and a run still open waits for the next report. A pair is a hit (1),
// an unmatched prediction or event a miss (0), in time order (a hit before a miss at the same time), into a 16-outcome
// history, reported. Stage D decides an event 2 frames after its frame, so the check stops LATE (5) frames before the
// report, where every event and every pair is known; the last frames wait for the next report. The lock itself judges
// the predictions only (LOCK_A, plan 5.3k): extra hits never end it. (Plan 4.27 first checked each cycle against the
// events in [start - 50 ms, next start - 50 ms): a hit predicted in a cycle's last 50 ms then had its event in the next
// window, two misses for a right prediction, found writing these tests, 2026-12-10.)
//
// This is the only pattern (2026-12-31): AudioTracker reads the bar it folded at each cycle (takePattern) for the
// LEDs' pulse and the picker's bias, and S5 places each kick event against its predicted hits (hitOffset).
//
// The cycle record (reported only; plan 4.27, "The pattern lock signal on the box's chips"): what a scorer needs to
// place each cycle's predictions on the chip's frame clock: the cycle's number, predictor's number (PREDICTOR),
// report frame, start (`back`, Q16) and period (Q16), the lock, and the whole mask. record() copies it consistently
// (a sequence count, odd while onCycle runs: on the ESP32-S3 the stream reads it from the other core); writeRecord()
// writes it as the stream's "plr" array, and the host harness's --pl-record writes the same bytes.
//
// Times: positions and distances are Q16 fixed point (1/65536 frame) relative to the report frame, so equal epoch
// values are exactly equal (the Winsorizing's choice of which epoch to drop is then decided by the rule, not by float
// rounding at the positions' magnitude) and the check's distances tie exactly. C++11 (the nRF52840 core's gnu++11);
// no NaN anywhere (-Ofast): "none" is a flag.
//
// Memory (R6): about 0.5 KB, inside RhythmSignals' R6 cap (the hits are HitHistory's, read during the report). The fold's
// per-bin values use the caller's scratch (two arrays of MAX_BINS floats, AudioTracker's); without it the fold is skipped
// (no predicted hits). The check's matching works per run of events and predictions closer than 50 ms (independent of
// each other), at most RUN items a side (PEND carried between reports); a longer run is split (counted: runSplits()).

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "DrumEvents.h"
#include "HitHistory.h"

// Must-fail mutants for the unit tests (tests/unit/test_pattern_lock_signal.cpp, built once per mutant by CI): 0 in
// every real build, where each `PL_MUTANT == n` test is a constant false the compiler removes.
#ifndef PL_MUTANT
#define PL_MUTANT 0
#endif

class PatternLockSignal {
    friend struct PatternLockSignalTest;

public:
    // The predictor's number in the cycle record ("plr") and json info ("plVariant"): blinky-server's checks know it by
    // this one, from when the rule was one of eight.
    static constexpr uint8_t PREDICTOR = 4;

    static constexpr int MAX_BINS = 264;          // AudioTracker::MAX_PATTERN_LEN: the scratch's length
    static constexpr int MASK_BYTES = (MAX_BINS + 7) / 8;
    static constexpr int EPOCHS = 12;
    static constexpr int BUFFER = 792;            // the fold's reach (frames)
    static_assert(DrumEvents::SPAN >= BUFFER + MAX_BINS + 2, "the event log holds the furthest frame read");
    static constexpr int32_t Q = 65536;           // Q16
    // A cycle's predictions run from SEAM frames (48 ms) after its accent to SEAM after the next. The accent is found
    // anew each cycle, a fraction of a frame either way, and hits sit on it: with the seam there, one cycle put a hit
    // on its last bin and the next on its first (predicted twice), or neither had it. 48 ms is about halfway to the
    // next 16th.
    static constexpr int32_t SEAM = PL_MUTANT == 86 ? 0 : 3;   // mutant 86: the seam on the accent
    static constexpr int32_t TOL_Q = 204800;      // 50 ms = 3.125 frames, exactly
    static constexpr int32_t SAME_HIT = 3;        // a kick this close to a stage D event (frames) is the same hit
    static constexpr int32_t LATE = 5;            // stage D's 2 frames of delay + SAME_HIT (the kick evidence takes 4)
    static constexpr int HIST = 16;
    // The lock (plan 5.3k): each prediction is one trial against the chance level, summed in [0, LOCK_A] (Page 1954), on at LOCK_A, off at 0. An event no prediction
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
    // the unit of a hit's p in the fold's integer sums
    static constexpr int P_UNIT = 255;
    static constexpr float BAR_MIN_F = 93.75f;    // the bar's shortest: 1.5 s at 62.5 frames a second
    PatternLockSignal()
        : haveCur_(false), havePrev_(false), haveWait_(false), fill_(false), carry_(false) {}
    void reset() { *this = PatternLockSignal(); }
    float lockEvidence() const { return (float)evidence_ / EV_UNIT; }

    // Fill the prediction's gaps from repeated confident hits (plan 5.3m; the runtime setting plfill): fillGaps.
    void setFill(bool on) { fill_ = on; }
    bool fill() const { return fill_; }
    // A cycle's pattern goes on, period after period, until the next cycle starts (plan 5.3y; the runtime setting plcarry).
    // Off: its predictions end after one period, though a cycle lasts longer when the tracker moves to a longer period
    // or steps its phase back.
    void setCarry(bool on) { carry_ = on; }
    bool carry() const { return carry_; }
    // The bar the predictor folds on for a tracker cycle of periodF frames.
    static float barF(float periodF) { return periodF * (float)barMultiple(periodF); }
#ifdef BLINKY_HOST_HARNESS
    // The bar's estimate the peak rule reads (nb bins in 0-1, bin j at j / nb of the bar from the cycle's start), when a
    // cycle has one: the host harness's --nudge-dump.
    static inline void (*estimateHook)(const float* a, int nb) = nullptr;
#endif

    // --- feeding ---
    // A cycle of `periodF` frames began (its accent) `back` frames before `frame`: the cycle that ended is checked, then the new
    // cycle's predicted hits are computed (a, b: MAX_BINS floats each, or nullptr: none).
    // hits, events: the recent scored hits and the drum events, on the same frame clock (HitHistory.h, DrumEvents.h).
    void onCycle(const HitHistory& hits, const DrumEvents& events, uint32_t frame, float back, float periodF, float* a, float* b) {
        hits_ = &hits;
        events_ = &events;
        // odd while the cycle's state changes (record()); on one task (the inline profile) nothing reads it meanwhile
        __atomic_store_n(&seq_, seq_ + 1u, __ATOMIC_RELAXED);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        const int32_t accentQ = (int32_t)lroundf(back * (float)Q);
        const int32_t backQ = accentQ - SEAM * Q;   // the predictions' start; may lie ahead of `frame`
        const int32_t pQ = (int32_t)lroundf(periodF * (float)Q);
        // the cycle in force becomes the previous one: its bins up to this cycle's start are still to be checked
        if (haveCur_) {
            memcpy(check_.prevMask, mask_, MASK_BYTES);
            check_.prevLen = curLen_;
            prevFrame_ = curFrame_;
            prevBackQ_ = curBackQ_;
            prevPQ_ = curPQ_;
            havePrev_ = true;
        }
        int len = predict(frame, accentQ, pQ, periodF, a, b, mask_);
        if (fill_) len = fillGaps(frame, backQ, pQ, periodF, mask_, len);
        curLen_ = len;
        curFrame_ = frame;
        curBackQ_ = backQ;
        curPQ_ = pQ;
        curP_ = periodF;
        haveCur_ = true;
        cycles_++;
        feed(frame);
        __atomic_store_n(&seq_, seq_ + 1u, __ATOMIC_RELEASE);
    }

    // --- outputs ---
    bool locked() const { return check_.locked; }
    int historyLength() const { return check_.histN; }
    int hits() const { return popcount16((uint16_t)(check_.hist & lowMask(check_.histN))); }
    // The predicted bins of the cycle in force (len() bins; 1 bin and none set when there is no pattern).
    int len() const { return haveCur_ ? curLen_ : 0; }
    bool predicted(int j) const { return j >= 0 && j < curLen_ && bitAt(mask_, (uint32_t)j); }
    int predictedCount() const {
        int n = 0;
        for (int j = 0; j < curLen_; j++) n += predicted(j) ? 1 : 0;
        return n;
    }
    // The cycle in force: its predictions' start (frames before `cycleFrame()`; SEAM after the accent) and period.
    uint32_t cycleFrame() const { return curFrame_; }
    float cycleBack() const { return (float)curBackQ_ / (float)Q; }
    float cyclePeriod() const { return curP_; }
    uint32_t cycles() const { return cycles_; }
    uint32_t runSplits() const { return check_.runSplits; }
    // S5's input (plan 4.8; RhythmSignals' Synchrony): the signed offset, in frames, of an event at `frame` from the
    // nearest predicted bin, over the cycle before, the cycle in force and the one after (its bins shifted a period; so is
    // the one before when there was none). False when there is none to place (no cycle, or none of its bins predicted). Causal:
    // the cycle in force when the event is heard, so an event just before a report is placed on the cycle ending.
    // Halfway between two positions the earlier wins (the event is late): of two equally near, the positive offset is
    // kept. The scan isn't in time order across the cycle boundary (bin 0's next-cycle copy comes before the later bins),
    // so the tie is decided by the sign, not by which came first (review, 2026-12-24).
    bool hitOffset(uint32_t frame, float& offsetFrames) const {
        if (!haveCur_ || curLen_ <= 0 || curPQ_ <= 0) return false;
        // the event relative to the cycle's start, Q16 (a signed 32-bit frame difference: events are recent)
        const int64_t e = (int64_t)(int32_t)(frame - curFrame_) * Q + curBackQ_;
        // Its own cycle must predict something, or it would be placed far off a neighbour's hits. An event is settled 2-4
        // frames late, so that can be the cycle before.
        const bool previous = e < 0 && havePrev_ && PL_MUTANT != 89;   // mutant 89: always the cycle in force
        const bool current = predictedCount() > 0;
        if (previous ? !predictedBefore() : !current) return false;
        bool found = false;
        int64_t best = 0;
        const auto near = [&](int64_t at) {
            const int64_t d = e - at;
            const int64_t ad = d < 0 ? -d : d, ab = best < 0 ? -best : best;
            if (!found || ad < ab || (ad == ab && d > best)) best = d, found = true;
        };
        // The predictions a period either side of the event hold the nearest (mutant 32: this cycle only). The cycle in force
        // begins at 0, so for an event before it that is its first period (mutant 92: short of it).
        const int64_t last = (e > 0 || PL_MUTANT == 92 ? e : 0) + curPQ_;
        int64_t at = 0;
        if (current) {
            Train t(mask_, curLen_, havePrev_ || PL_MUTANT == 32 ? 0 : -(int64_t)curPQ_, curPQ_, e - curPQ_, PL_MUTANT != 32);
            while (t.next(at) && at <= last) near(at);
        }
        if (havePrev_ && PL_MUTANT != 32 && prevPQ_ > 0) {
            // those before this cycle's start; with nothing in the cycle in force, the last one's hits go on
            const int64_t x = current && e > 0 ? 0 : e;
            // a pattern that doesn't go on can have ended more than a period ago: read whole (mutant 93: a period back)
            const bool on = carry_ || !current;
            const int64_t start = previousStart() + curBackQ_;
            Train t(check_.prevMask, check_.prevLen, start, prevPQ_, on || PL_MUTANT == 93 ? x - prevPQ_ : start, on);
            while (t.next(at) && at <= x + prevPQ_)
                if (at < 0 || !current) near(at);
        }
        if (found) offsetFrames = (float)best / (float)Q;
        return found;
    }
    // The last bar's multiple of the period (1 before the first).
    int lastMultiple() const { return lastMult_; }
    // The bar: the power of two that brings periodF into 1.5-3 s (93.75 to 187.5 frames); 1 when the
    // period is longer. At most 64 (a period of 1.5 frames or more reaches the bar by then).
    static int barMultiple(float periodF) {
        if (PL_MUTANT == 24) return 1;   // mutant 24: no bar
        int q = 1;
        while (q < 64 && periodF * (float)q < BAR_MIN_F) q *= 2;   // doubling from below 1.5 s stays within 3 s
        return q;
    }

    // --- the cycle record ---
    struct Record {
        uint32_t cycle, frame;   // the cycle's number (1 = the first report) and its report frame
        int32_t backQ, pQ;       // its start, Q16 frames before `frame`, and its period, Q16 frames
        int16_t len;             // its bins (1 with none set: no pattern)
        bool locked;             // after this report's check
        uint8_t mask[MASK_BYTES];   // the predicted bins: bin j at byte j / 8, bit j % 8
    };
    // The stream's per-line fields at `frame` ("plk", "plc", "pln", "plm"), all of one report: under the same sequence
    // count as record(). While a report is being written (the audio task mid-onCycle) the next hit isn't given (haveNext
    // false), since the new cycle's bins against the old one's start would name a wrong time.
    struct Live {
        bool locked, haveNext;
        int hits, history, predicted;
        float next;
    };
    Live live(uint32_t frame) const {
        for (int attempt = 0; attempt < 3; attempt++) {
            const uint32_t s0 = __atomic_load_n(&seq_, __ATOMIC_ACQUIRE);
            if ((s0 & 1u) && PL_MUTANT != 94) continue;   // mutant 94: read while onCycle runs
            // a copy, read only once it is known whole: nextHit() goes on period after period until it meets a predicted
            // bin, so the new cycle's bins with the old one's length, none within it, kept the loop task there until the
            // watchdog reset the chip (the nRF52840, 2027-01-01)
            const PatternLockSignal whole = *this;
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            if (__atomic_load_n(&seq_, __ATOMIC_RELAXED) != s0) continue;
            Live v = {whole.locked(), false, whole.hits(), whole.historyLength(), whole.predictedCount(), 0.0f};
            v.haveNext = whole.nextHit(frame, v.next);
            return v;
        }
        return {locked(), false, hits(), historyLength(), predictedCount(), 0.0f};
    }

    // The cycle in force as one consistent record: false before the first report, or while onCycle is running (on the
    // ESP32-S3 it runs on the audio core; the caller tries again later). A sequence count read before and after the
    // copy (odd while onCycle runs) tells a torn copy.
    bool record(Record& r) const {
        for (int attempt = 0; attempt < 3; attempt++) {
            const uint32_t s0 = __atomic_load_n(&seq_, __ATOMIC_ACQUIRE);
            if ((s0 & 1u) && PL_MUTANT != 12) continue;   // mutant 12: a copy taken while onCycle runs
            if (!haveCur_) return false;
            r.cycle = cycles_;
            r.frame = curFrame_;
            r.backQ = curBackQ_;
            r.pQ = curPQ_;
            r.len = curLen_;
            r.locked = check_.locked;
            memcpy(r.mask, mask_, MASK_BYTES);
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            if (__atomic_load_n(&seq_, __ATOMIC_RELAXED) == s0) return true;
        }
        return false;
    }
    // The longest formatRecord() text plus its NUL: [c,v,f,bq,pq,k,n,"mask"] with 10-digit counters,
    // 11-character Q16 values, 3-digit lengths and MAX_BINS bins of hex.
    static constexpr int RECORD_CHARS = 1 + 10 + 1 + 1 + 1 + 10 + 1 + 11 + 1 + 11 + 1 + 1 + 1 + 3 + 1 +
                                        (2 + 2 * MASK_BYTES) + 1 + 1;
    // The record as the stream's "plr" JSON array: [cycle, PREDICTOR, frame, backQ, pQ, lock, len, "mask"].
    // The mask is ceil(len / 8) bytes in hex, byte 0 first, each byte's bit k bin 8 i + k (an empty
    // string for no bins). Integers only: nothing rounds. Each character goes to out.put(char) (the stream writes it
    // straight into its line: no buffer on the loop task's stack).
    template <class Out>
    static void writeRecord(const Record& r, Out& out) {
        out.put('[');
        putUint(out, r.cycle);
        out.put(',');
        putUint(out, PREDICTOR);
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
    // The last fold's epochs taken; 0 when it had none.
    int lastEpochs() const { return lastEpochs_; }
    // Frames from the end of `frame` to the next predicted hit at or after it: the cycle before's until this one's
    // start (SEAM frames after the accent, so still ahead at the report), then the cycle in force's, period after period
    // (plan 6's h = 2 rule). False when nothing is predicted. Never while onCycle runs: another task reads live().
    bool nextHit(uint32_t frame, float& frames) const {
        if (!haveCur_) return false;
        const int64_t now = (int64_t)(int32_t)(frame - curFrame_) * Q;
        int64_t t = 0;
        bool found = false;
        if (havePrev_ && PL_MUTANT != 87) {   // mutant 87: not the cycle before's
            Train before(check_.prevMask, check_.prevLen, previousStart(), prevPQ_, now, carry_);
            found = before.next(t) && t < -(int64_t)curBackQ_;
        }
        if (!found) found = Train(mask_, curLen_, -(int64_t)curBackQ_, curPQ_, now, true).next(t);
        if (found) frames = (float)(t - now) / (float)Q;
        return found;
    }

    // The bin's offset from the cycle start (Q16): j P / nb, truncated.
    static int64_t offsetQ(int j, int32_t pQ, int nb) { return (int64_t)j * pQ / nb; }

private:
    // A cycle's predictions as times, ascending, from `from` on: its bins over the period that begins at `start`, and with
    // `on` the same again every period after (then next() is false only when no bin is set: the caller stops at the next
    // cycle's start). The one place that says when a cycle's predictions are.
    struct Train {
        const uint8_t* m;
        int64_t at, from;   // the period being read
        int32_t p;
        int len, j = 0;
        bool on = false;
        Train(const uint8_t* mask, int n, int64_t start, int32_t pQ, int64_t from_, bool goesOn)
            : m(mask), at(start), from(from_), p(pQ), len(n) {
            for (int i = 0; goesOn && pQ > 0 && i < (n + 7) / 8; i++) on = on || m[i];
            if (PL_MUTANT == 90) on = false;   // mutant 90: one period only
            if (on && from > at) at += (from - at) / p * p;   // the periods wholly before it
        }
        bool next(int64_t& t) {
            for (;;) {
                while (j < len) {
                    const int k = j++;
                    if (!bitAt(m, (uint32_t)k)) continue;
                    t = at + offsetQ(k, p, len);
                    if (t >= from) return true;
                }
                if (!on) return false;
                at += p;
                j = 0;
            }
        }
    };
    // The previous cycle's start (Q16, relative to the report frame).
    bool predictedBefore() const {
        for (int j = 0; j < check_.prevLen; j++)
            if (bitAt(check_.prevMask, (uint32_t)j)) return true;
        return false;
    }
    int64_t previousStart() const { return (int64_t)(int32_t)(prevFrame_ - curFrame_) * Q - prevBackQ_; }
    // The peak rule (the predicted bins): local maxima >= 0.5 of a circular pattern of nb
    // bins, the later of two equal neighbours; none under 3 bins.
    static void peakMask(const float* a, int nb, uint8_t* m) {
        if (nb < 3) return;
        for (int j = 0; j < nb; j++) {
            const float p = a[j], l = a[j == 0 ? nb - 1 : j - 1], r = a[j == nb - 1 ? 0 : j + 1];
            if (p >= l && p > r && p >= 0.5f) set(m, (uint32_t)j);
        }
    }
    // One prediction per match window (plan §7 item 7b): of two
    // predicted bins closer than TOL_Q on the cycle's circle (placed at offsetQ), the higher stays, the later of two
    // equal. The lock matches one to one within TOL_Q, so the second could only be a miss (plan §9: trance-goa on the
    // ESP32-S3 had two in one window in half its cycles). Greedy from the highest (non-maximum suppression): each pass
    // keeps the highest bin not yet kept and clears the others within TOL_Q of it. No scratch beyond one mask.
    // A cycle of P frames has (int)P bins, so they are a frame apart or more and only the nearest few can be that close.
    static constexpr int MATCH_BINS = 4;
    static_assert(MATCH_BINS * Q > TOL_Q + Q / 2, "no bin past the nearest MATCH_BINS lies within TOL_Q");
    static void oneMatchWindow(const float* a, int nb, int32_t pQ, uint8_t* m) {
        uint8_t kept[MASK_BYTES] = {0};
        for (;;) {
            int best = -1;
            for (int i = 0; i < (nb + 7) / 8; i++)
                for (uint8_t left = (uint8_t)(m[i] & ~kept[i]); left; left = (uint8_t)(left & (left - 1u))) {
                    const int j = i * 8 + __builtin_ctz(left);
                    if (best < 0 || (PL_MUTANT == 15 ? a[j] < a[best] : a[j] >= a[best])) best = j;   // mutant 15: the lower
                }
            if (best < 0) return;
            set(kept, (uint32_t)best);
            const int64_t at = offsetQ(best, pQ, nb);
            for (int k = -MATCH_BINS; k <= MATCH_BINS; k++) {
                const int j = ((best + k) % nb + nb) % nb;
                if (j == best || !bitAt(m, (uint32_t)j) || bitAt(kept, (uint32_t)j)) continue;
                int64_t d = offsetQ(j, pQ, nb) - at;
                if (d < 0) d = -d;
                if (pQ - d < d && PL_MUTANT != 16) d = pQ - d;   // mutant 16: no wrap across the cycle's end
                // mutant 14: no suppression
                if (PL_MUTANT == 14 ? d <= 0 : d < TOL_Q) m[j >> 3] = (uint8_t)(m[j >> 3] & ~(1u << (j & 7)));
            }
        }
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
    // ,"<hex>" after a length: ceil(n / 8) bytes of the mask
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
    }

    static bool bitAt(const uint8_t* m, uint32_t i) { return (m[i >> 3] >> (i & 7)) & 1u; }
    static void set(uint8_t* m, uint32_t i) { m[i >> 3] = (uint8_t)(m[i >> 3] | (1u << (i & 7))); }
    static uint16_t lowMask(int n) { return n >= 16 ? (uint16_t)0xFFFF : (uint16_t)((1u << n) - 1u); }
    static int popcount16(uint16_t x) {
        int n = 0;
        for (; x; x = (uint16_t)(x & (x - 1u))) n++;
        return n;
    }
    // floor(x / Q) for any sign
    static int32_t floorQ(int64_t x) { return (int32_t)(x >= 0 ? x / Q : -((-x + Q - 1) / Q)); }

    // The drum events relative to a report's frame, as the check reads them.
    struct Reader : DrumEvents::Reader {
        Reader(const DrumEvents& d, uint32_t at) : DrumEvents::Reader(d, at) {}
        // the first gated kick in [rel, last] (mutant 6: the kick gate ignored)
        int32_t nextKick(int32_t rel, int32_t last) const {
            return next(PL_MUTANT == 6 ? DrumEvents::KICKS : DrumEvents::KEPT_KICKS, rel, last);
        }
        bool kick(int32_t rel) const { return PL_MUTANT == 6 ? has(DrumEvents::KICK, rel) : kept(rel); }
        bool snare(int32_t rel) const { return has(DrumEvents::SNARE, rel); }
        // an event of the check: a stage D event, or a gated kick with none within 3 frames
        bool hit(int32_t rel) const {
            if (snare(rel) && PL_MUTANT != 19) return true;   // mutant 19: checked on the kicks alone
            if (!kick(rel)) return false;
            for (int32_t d = 1; d <= SAME_HIT && PL_MUTANT != 18; d++)   // mutant 18: one hit counted twice
                if (snare(rel - d) || snare(rel + d)) return false;
            return true;
        }
    };

    // The predicted bins for a cycle whose accent was backQ before `at`, with period pQ: m gets the mask (its bins from
    // SEAM after the accent); returns its length (1
    // with nothing set when there is no pattern). Not inlined: the listener's deepest path runs through onCycle
    // (tools/check_stack_depth.py), and these locals stay out of its frame.
    __attribute__((noinline)) int predict(uint32_t at, int32_t backQ, int32_t pQ, float periodF, float* a, float* b,
                                          uint8_t* m) {
        memset(m, 0, MASK_BYTES);
        lastEpochs_ = 0;
        lastMult_ = 1;
        const int nb = periodF >= 2.0f ? (int)periodF : 2;
        if (!a || !b || nb > MAX_BINS || pQ <= 0) return 1;
        const int q = barMultiple(periodF);
        const float bar = barF(periodF);
        const int nbBar = bar >= 2.0f ? (int)bar : 2;
        const int64_t barQ = (int64_t)pQ * q;
        if (nbBar > MAX_BINS || barQ > INT32_MAX) return 1;
        lastMult_ = (uint8_t)q;
        int64_t e0s[EPOCHS];
        const int E = epochs(at, -(int64_t)backQ, (int32_t)barQ, e0s);
        if (E < 2) return 1;
        foldBins(at, e0s, E, nbBar, (int32_t)barQ, a, b);
        if (q > 1) shareBeats(a, nbBar, q);
        uint8_t mb[MASK_BYTES];
        memset(mb, 0, MASK_BYTES);
        shape(a, b, nbBar, (int32_t)barQ, mb);
#ifdef BLINKY_HOST_HARNESS
        if (estimateHook) estimateHook(a, nbBar);
#endif
        // each bar bin of the cycle's own period from the seam (a bin before it is the next bar's), on the cycle's nearest bin (the last for one within half a bin
        // of the end), valued by its highest bar bin (b, free once shape() has read it)
        for (int j = 0; j < nbBar; j++) {
            if (!bitAt(mb, (uint32_t)j)) continue;
            int64_t off = offsetQ(j, (int32_t)barQ, nbBar) - (int64_t)SEAM * Q;
            if (off < 0) off += barQ;
            if (off >= pQ && PL_MUTANT != 25) continue;   // mutant 25: the bar's later bins kept (on the last bin)
            int64_t k = (off * nb + pQ / 2) / pQ;
            if (k > nb - 1) k = nb - 1;
            if (!bitAt(m, (uint32_t)k) || a[j] > b[k]) b[k] = a[j];
            set(m, (uint32_t)k);
        }
        // One prediction per match window again, now on the cycle's circle (2026-12-22): the bar's check ran on the
        // bar's circle, where the next cycle's downbeat a fraction of a frame before pQ (the bar's bins are spaced
        // bar / (int)bar > 1 frame) is a whole cycle from bin 0, but the clamp above puts it on bin nb - 1, beside
        // bin 0 across the cycle's wrap; rounding can also bring two bins closer than TOL_Q. Found in 9.4% of the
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
    static_assert(BAR_MIN_F + 2.0f <= (float)SHARE_BINS, "a period with q >= 2 (barMultiple), and the bin after its last");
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
    // Predictions added to a cycle's own (m, len bins; the new length is returned) from the candidates: one in the
    // last bar before the cycle, with another within FILL_TOL frames of a bar earlier (the nearest) and a mean p of at
    // least FILL_P over the two, is predicted again at every whole bar on that falls in the cycle, unless a prediction
    // lies within FILL_GAP frames: the cycle's own (a period either side too, so across its edges), the previous
    // cycle's before this one's start, or an earlier fill-in. The bar is the predictor's (barF). Not
    // inlined, as predict().
    static constexpr int FILL_TOL = 3, FILL_GAP = 6;
    static constexpr int FILL_P2 = 332;   // the two p's sum in 1/P_UNIT: 2 x 0.65 x 255, rounded up
    __attribute__((noinline)) int fillGaps(uint32_t at, int32_t backQ, int32_t pQ, float periodF, uint8_t* m,
                                           int len) const {
        const int nb = periodF >= 2.0f ? (int)periodF : 0;
        if (nb < 2 || nb > MAX_BINS || pQ <= 0) return len;
        const int64_t barQ = (int64_t)lroundf(barF(periodF) * (float)Q);
        if (barQ <= 2 * (int64_t)FILL_GAP * Q) return len;
        const int64_t s = -(int64_t)backQ;
        for (int k = 0; k < hits_->size(); k++) {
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
            const int p = hits_->p8(k);
            const int p2 = p + (mate < 0 ? p : hits_->p8(mate));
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
        if (!havePrev_ || check_.prevLen <= 0 || off > gap) return false;
        const int64_t p0 = (int64_t)(int32_t)(prevFrame_ - at) * Q - prevBackQ_ - s;   // its start, from this one's
        int64_t t = 0;
        return Train(check_.prevMask, check_.prevLen, p0, prevPQ_, off - gap, carry_).next(t) && t < 0 &&
               PL_MUTANT != 80;   // mutant 80: the previous cycle's ignored
    }

    // The epochs the fold reads for a cycle starting at s (Q16, relative to `at`) with period pQ: up to EPOCHS starts,
    // newest first, into e0s; each within BUFFER frames and at or after the first frame heard. Returns how many.
    int epochs(uint32_t at, int64_t s, int32_t pQ, int64_t* e0s) {
        const uint32_t heard = at - events_->first();
        const uint32_t since = heard > (uint32_t)(4 * DrumEvents::SPAN) ? (uint32_t)(4 * DrumEvents::SPAN) : heard;
        int E = 0;
        while (E < EPOCHS) {
            const int64_t e0 = s - (int64_t)(E + 1) * pQ;
            // an epoch must start at or after the first frame heard (the clock's start in the harness; any uptime, and
            // the uint32 clock's wrap, on a chip)
            if ((int64_t)since * Q + e0 < 0 || (int64_t)(E + 1) * pQ > (int64_t)BUFFER * Q) break;
            e0s[E] = PL_MUTANT == 8 ? e0 + pQ : e0;   // mutant 8: the newest epoch is the cycle itself (reads the future)
            E++;
        }
        lastEpochs_ = (uint8_t)E;
        return E;
    }

    // One epoch of the fold's train, read at rising positions: the candidates' p, linear between frames. Most reads find
    // none, so the next candidate's frame is kept and they cost one comparison.
    struct Epoch {
        int32_t start;   // the epoch's start (Q16, relative to the report)
        int32_t next;    // the first candidate's frame not yet behind the reads, or INT32_MAX
        int k;           // that candidate
    };
    int32_t candRel(int32_t ahead, int k) const { return k < hits_->size() ? ahead - (int32_t)candAge(k) : INT32_MAX; }
    int32_t candWeight(int k) const {
        if (PL_MUTANT == 23) return P_UNIT;   // mutant 23: every candidate weighs 1
        return hits_->p8(k);
    }
    // The train at pos (Q16), in 1 / (Q P_UNIT). ahead: the newest frame heard relative to the report.
    int32_t readTrain(Epoch& e, int32_t pos, int32_t ahead) const {
        const int32_t i = pos >> 16;   // floor
        if (e.next > i + 1) return 0;
        while (e.next < i) e.next = candRel(ahead, ++e.k);
        const int32_t frac = pos & (Q - 1);
        if (e.next == i + 1) return candWeight(e.k) * frac;
        if (e.next != i) return 0;
        int32_t v = candWeight(e.k) * (Q - frac);
        if (candRel(ahead, e.k + 1) == i + 1) v += candWeight(e.k + 1) * frac;   // one candidate a frame at most
        return v;
    }

    // Per bin the Winsorized, recency-weighted mean of the epochs' train (linear between frames) and its variance, into
    // a and b. Every position lies within BUFFER frames and a cycle's back of the report, so Q16 fits 32 bits.
    void foldBins(uint32_t at, const int64_t* e0s, int E, int nb, int32_t pQ, float* a, float* b) const {
        const float unit = 1.0f / ((float)Q * (float)P_UNIT);
        static const float W[EPOCHS] = {1.0f,        0.81873075f, 0.67032005f, 0.54881164f, 0.44932896f, 0.36787944f,
                                        0.30119421f, 0.24659696f, 0.20189652f, 0.16529889f, 0.13533528f, 0.11080316f};
        const int32_t ahead = (int32_t)(events_->last() - at);
        Epoch ep[EPOCHS];
        for (int r = 0; r < E; r++) ep[r] = {(int32_t)e0s[r], candRel(ahead, 0), 0};
        const int32_t step = pQ / nb, part = pQ % nb;   // offsetQ(j) from bin to bin, exactly
        int32_t off = 0, rest = 0;
        for (int j = 0; j < nb; j++) {
            int32_t v[EPOCHS];
            int32_t any = 0;
            for (int r = 0; r < E; r++) any |= v[r] = readTrain(ep[r], ep[r].start + off, ahead);
            off += step;
            rest += PL_MUTANT == 85 ? 0 : part;   // mutant 85: the bins' spacing cut to whole Q16 steps
            if (rest >= nb) rest -= nb, off++;
            if (!any) {
                a[j] = b[j] = 0.0f;
                continue;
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
                tot += W[r];
                if (v[r] == 0) continue;
                const float x = (float)v[r] * unit;
                sm += W[r] * x;
                sq += W[r] * x * x;
            }
            const float mean = sm / tot;
            const float var = sq / tot - mean * mean;
            a[j] = mean;
            b[j] = var > 0.0f ? var : 0.0f;
        }
    }

    // The CV blend of one bin (its mean and variance over the epochs) toward the fold's mean.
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

    // Candidate k (0 the oldest): its age in frames from the newest frame heard, and its frame
    uint32_t candAge(int k) const {
        return hits_->age(k);
    }
    uint32_t candFrame(int k) const { return events_->last() - candAge(k); }
    // The first candidate at or after frame rel, by halving: they are in frame order. ahead: the newest frame heard; both
    // relative to the report.
    int firstCand(int32_t ahead, int32_t rel) const {
        int k = 0, hi = hits_->size();
        while (k < hi) {
            const int mid = (k + hi) / 2;
            if (ahead - (int32_t)candAge(mid) < rel) k = mid + 1;
            else hi = mid;
        }
        return k;
    }

    // --- the check ---
    struct Item {
        int32_t t;        // Q16, relative to the report frame (|t| < 2^31: the checked span is at most MAX_SPAN)
        int8_t match;     // the other side's index in the run, or -1
    };
    static constexpr int32_t MAX_SPAN = 16384;   // frames: the stream's reach back from a report (|t| < 2^31 in Q16)

    // The check of the predictions against the events heard: the stream carried from one report to the next.
    static constexpr int LATE_MAX = 3;
    static_assert(LATE_MAX * TOL_Q >= (LATE + 3) * Q, "every prediction between the check's end and the cycle's");
    struct Check {
        uint8_t prevMask[MASK_BYTES] = {0};   // the previous cycle's bins (checked up to this cycle's start)
        int32_t pendT[2][PEND] = {{0}};       // the open run carried to the next report: events', predictions' times
        int32_t lateT[LATE_MAX] = {0};        // predictions of the cycle that ended, between the check's end and its own
        uint8_t pendN[2] = {0, 0};
        uint8_t lateN = 0;                    // they are at least 50 ms apart (oneMatchWindow), in LATE + SEAM frames
        uint32_t fed = 0, runSplits = 0;
        uint16_t hist = 0;
        int16_t prevLen = 0;
        uint8_t histN = 0;
        bool haveFed = false, locked = false;
    };

    void outcome(bool hit) {
        check_.hist = (uint16_t)((check_.hist << 1) | (hit ? 1u : 0u));
        if (check_.histN < HIST) check_.histN++;
    }

    // The canonical matching on one run (closest pairs first by (distance, event, prediction); then for each free
    // event in order an augmenting path, neighbours nearest first), then its outcomes in time order.
    void settle(Item* ev, int ne, Item* pr, int np) {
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
                outcome(ev[i].match >= 0);
                if (PL_MUTANT == 70 && ev[i].match < 0 && lockEvidence() > 0.0f) {   // mutant 70: an extra is a miss
                    setEvidence(lockEvidence() - 1.0f);
                    if (evidence_ == 0) check_.locked = false;
                }
                i++;
            } else {
                outcome(false);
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
    // cycle's bins before this cycle's start, this cycle's from its start; both after `fed` and at most
    // `at`) to the stream in time order, settling each run once complete; the open run waits in check_.pendT.
    static constexpr int64_t WAIT_UNIT = 4;   // wait_'s steps, Q16: NEAR frames fit 16 bits
    void setEvidence(float e) {
        const float top = PL_MUTANT == 73 ? 7.9f : LOCK_A;   // mutant 73: a higher cap
        evidence_ = (uint16_t)((e < 0.0f ? 0.0f : e > top ? top : e) * EV_UNIT + 0.5f);
    }
    // An event's weight at a frame relative to the report, 0 with none.
    // k: the candidate search's place, for calls in ascending rel (at the first, any at or before firstCand's).
    float evWeight(const Reader& rd, int32_t rel, int& k) const {
        if (rd.kick(rel)) return 1.0f;
        // a candidate's place relative to the report: the newest frame's (maxRel) less its age
        while (k < hits_->size() && rd.maxRel - (int32_t)candAge(k) < rel) k++;
        if (k >= hits_->size() || rd.maxRel - (int32_t)candAge(k) != rel) return 0.0f;
        return candEvidence(k);
    }
    float candEvidence(int k) const {
        if (PL_MUTANT == 72) return 1.0f;   // mutant 72: every candidate a full hit
        return (float)hits_->p8(k) / (float)P_UNIT;
    }
    // What a prediction placed at random over the last BUFFER frames before the check's end would have read.
    float chanceLevel(const Reader& rd, uint32_t at, int32_t late) const {
        const int64_t heard = (int64_t)(int32_t)(at - events_->first()) + 1 - late;
        const int n = heard < BUFFER ? (int)(heard < 0 ? 0 : heard) : BUFFER;
        static_assert(2 * NEAR + 1 <= 8, "the window fits its ring");
        float win[8] = {0.0f};   // the weights of the last 8 frames, frame r at r & 7
        float sum = 0.0f, m = 0.0f;   // m: the largest weight at r - 2 NEAR .. r, last seen at mAt
        const int32_t from = -late - n + 1, end = -late + NEAR;
        int32_t mAt = from - NEAR;
        // The next kick and the next candidate are kept, so a frame with neither costs two comparisons. Past the check's
        // end the kicks may still be rejected and candidates undecided: none is read there.
        int k = firstCand(rd.maxRel, from - NEAR);
        int32_t kick = rd.nextKick(from - NEAR, -late), cand = candRel(rd.maxRel, k);
        for (int32_t r = from - NEAR; r <= end; r++) {
            float x = 0.0f;
            if (r <= -late && (r == kick || r == cand)) {
                if (r == kick) {
                    x = 1.0f;
                    kick = rd.nextKick(r + 1, -late);
                }
                if (r == cand) {
                    if (x == 0.0f) x = candEvidence(k);
                    cand = candRel(rd.maxRel, ++k);
                }
            }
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
    void trial(const Reader& rd, int64_t t, float q) {
        float w = 0.0f;
        const int32_t first = -floorQ(-(t - TOL_Q));
        int k = firstCand(rd.maxRel, first);
        for (int32_t r = first; (int64_t)r * Q <= t + TOL_Q; r++) {
            const float x = evWeight(rd, r, k);
            if (x > w) w = x;
        }
        if (PL_MUTANT == 71) q = 0.05f;   // mutant 71: busy music not allowed for
        const float h = q + (1.0f - q) * LOCK_RIGHT;
        const float e = lockEvidence() + w * logf(h / q) + (1.0f - w) * logf((1.0f - h) / (1.0f - q));
        setEvidence(e);
        if (e >= LOCK_A) check_.locked = true;
        else if (e <= 0.0f) check_.locked = false;
    }

    void feed(uint32_t at) {
        Item ev[RUN], pr[RUN];
        int ne = 0, np = 0;
        int64_t lastT = 0;
        bool any = false;
        // the check reads up to `late` frames before the report; the times carried over are relative to that frame (check_.fed)
        const int32_t late = PL_MUTANT != 21 ? LATE : 0;   // mutant 21: reads events not decided yet
        const int64_t endQ = -(int64_t)late * Q;
        const int32_t gap = (int32_t)(at - check_.fed);
        if (check_.haveFed && gap < 0) return;   // a report before the last one: nothing new
        const bool cont = check_.haveFed && gap <= MAX_SPAN;   // the stream continues from the last report
        if (cont) {   // the open run, rebased to `at`
            for (int i = 0; i < check_.pendN[0]; i++) ev[ne++].t = check_.pendT[0][i] - gap * Q;
            for (int i = 0; i < check_.pendN[1]; i++) pr[np++].t = check_.pendT[1][i] - gap * Q;
            for (int i = 0; i < ne; i++) {
                if (!any || ev[i].t > lastT) lastT = ev[i].t;
                any = true;
            }
            for (int i = 0; i < np; i++) {
                if (!any || pr[i].t > lastT) lastT = pr[i].t;
                any = true;
            }
        } else {   // too long ago to rebase: its items are misses
            for (int i = 0; i < check_.pendN[0] + check_.pendN[1] + check_.lateN; i++) outcome(false);
            check_.lateN = 0;
        }
        check_.pendN[0] = check_.pendN[1] = 0;
        int64_t carried[LATE_MAX];   // the last report's late predictions: before every bin read below
        int nCarried = 0;
        const int nLate = check_.lateN;
        check_.lateN = 0;
        for (int i = 0; i < nLate; i++) {
            const int64_t t = (int64_t)check_.lateT[i] - (int64_t)gap * Q;
            if (t <= endQ) carried[nCarried++] = t;
            else if (t < -(int64_t)curBackQ_) check_.lateT[check_.lateN++] = (int32_t)(t - endQ);   // a report within LATE + SEAM frames: later still
        }
        int iCarried = 0;
        const Reader rd(*events_, at);
        const float q = chanceLevel(rd, at, late);
        if (haveWait_) {   // the last report's waiting prediction (a new stream: too long ago to judge)
            haveWait_ = false;
            if (cont) trial(rd, (int64_t)wait_ * WAIT_UNIT - (int64_t)(SETTLED + (int32_t)(at - (check_.fed + (uint32_t)late))) * Q, q);
        }
        const int64_t sCur = -(int64_t)curBackQ_;
        // the lower bound (exclusive): the last report's frame; a new stream starts at this cycle's start less TOL
        const int64_t low = cont ? -(int64_t)gap * Q : sCur - TOL_Q - 1;
        // the previous cycle's predictions, then this one's, as one ascending sequence
        int stage = havePrev_ ? 0 : 1;
        Train train = havePrev_ ? Train(check_.prevMask, check_.prevLen,
                                        (int64_t)(int32_t)(prevFrame_ - at) * Q - prevBackQ_, prevPQ_, low + 1, carry_)
                                : Train(mask_, curLen_, sCur, curPQ_, low + 1, carry_);
        int64_t tNext = 0;        // the train's next prediction, once read
        bool haveNext = false;
        int32_t r = -floorQ(-low);                // the first event frame: > low
        if ((int64_t)r * Q <= low) r++;
        for (;;) {
            int64_t tp = 0;
            bool haveP = iCarried < nCarried;
            if (haveP) tp = carried[iCarried];
            while (stage < 2 && !haveP) {
                if (!haveNext) haveNext = train.next(tNext);
                // the last cycle's end where this one starts (mutant 91: after it); this cycle's are read again at the next
                // report from the check's end on
                if (!haveNext || (stage == 0 ? tNext >= sCur + (PL_MUTANT == 91 ? curPQ_ : 0) : tNext > endQ)) {
                    if (stage++ == 0) train = Train(mask_, curLen_, sCur, curPQ_, low + 1, carry_);
                    haveNext = false;
                } else if (tNext > endQ) {   // not yet, and the last cycle's aren't read again
                    // mutant 22: forgotten; 88: those after the report
                    if (check_.lateN < LATE_MAX && PL_MUTANT != 22 && (PL_MUTANT != 88 || tNext <= 0))
                        check_.lateT[check_.lateN++] = (int32_t)(tNext - endQ);
                    haveNext = false;
                } else {
                    tp = tNext;
                    haveP = true;
                }
            }
            while (r <= -late && !rd.hit(r)) r++;
            const bool haveE = r <= -late;
            if (!haveE && !haveP) break;
            const int64_t te = (int64_t)r * Q;
            const bool takeE = haveE && (!haveP || te <= tp);
            const int64_t t = takeE ? te : tp;
            // a gap wider than TOL ends a run (no pair can cross it); a full side splits it (counted)
            const bool full = (takeE ? ne : np) == RUN;
            if (any && (t - lastT > TOL_Q || full)) {
                if (full && t - lastT <= TOL_Q) check_.runSplits++;
                settle(ev, ne, pr, np);
                ne = np = 0;
            }
            if (takeE) {
                ev[ne++].t = (int32_t)t;
                r++;
            } else {
                if (t > -(int64_t)SETTLED * Q && PL_MUTANT != 74) {   // mutant 74: judged on events not final yet
                    wait_ = (uint16_t)((t + (int64_t)SETTLED * Q) / WAIT_UNIT);
                    haveWait_ = true;
                } else {
                    trial(rd, t, q);
                }
                pr[np++].t = (int32_t)t;
                if (iCarried < nCarried) iCarried++;
                else haveNext = false;
            }
            lastT = t;
            any = true;
        }
        // complete when nothing later can join: every later item is after the check's end (time > endQ)
        if (any && (ne || np)) {
            const bool complete = lastT + TOL_Q <= endQ || PL_MUTANT == 2;   // mutant 2: no carry-over
            if (complete || ne > PEND || np > PEND) {
                if (!complete) check_.runSplits++;
                settle(ev, ne, pr, np);
            } else {
                for (int i = 0; i < ne; i++) check_.pendT[0][i] = ev[i].t - (int32_t)endQ;
                for (int i = 0; i < np; i++) check_.pendT[1][i] = pr[i].t - (int32_t)endQ;
                check_.pendN[0] = (uint8_t)ne;
                check_.pendN[1] = (uint8_t)np;
            }
        }
        check_.fed = at - (uint32_t)late;
        check_.haveFed = true;
    }

    // the cycle in force: its predicted bins, where it started and its period;
    // the previous cycle's start and period (its predictions before this one's start are checked at this cycle's report)
    uint8_t mask_[MASK_BYTES] = {0};
    Check check_;
    uint32_t curFrame_ = 0, prevFrame_ = 0, cycles_ = 0;
    uint32_t seq_ = 0;   // the record's sequence count: odd while onCycle runs
    int32_t curBackQ_ = 0, curPQ_ = 0, prevBackQ_ = 0, prevPQ_ = 0;
    float curP_ = 0.0f;
    uint16_t evidence_ = 0;   // the sum of the trials, in 1 / EV_UNIT
    uint16_t wait_ = 0;       // and the prediction waiting to be judged: its time after SETTLED before its report, / WAIT_UNIT
    int16_t curLen_ = 0;
    uint8_t lastEpochs_ = 0, lastMult_ = 1;
    const HitHistory* hits_ = nullptr;     // onCycle's, for the call
    const DrumEvents* events_ = nullptr;   // and these
    // one byte (R6); set in the constructor: C++11 has no initializers for bit-fields
    bool haveCur_ : 1, havePrev_ : 1;
    bool haveWait_ : 1;
    bool fill_ : 1;                   // fillGaps (the setting plfill)
    bool carry_ : 1;                  // the pattern goes on until the next cycle (the setting plcarry)
};
