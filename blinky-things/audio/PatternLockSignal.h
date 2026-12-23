#pragma once
// The pattern lock signal for the LEDs (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.27; reported only).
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
//   K_SIG     (host only until adopted: PL_SIGNATURE; docs/SIGNATURE_MEMORY_DESIGN_2026_12.md) K_SOFT's candidates
//             without a class: each joins a group by its sonic signature (the 11 band attack dBs; leader clustering,
//             Hartigan 1975: the nearest centroid within SIG_R_DB RMS, else a new group, SIG_G at most, the stalest
//             unweighted one replaced), weighted in its group's fold by its salience (the prominence over the frames
//             before it, dB, clipped to SIG_SAL_MAX). Each group is folded over the bar as K_SOFT, and weighted by its
//             own record: at each report, the chance-corrected F of what its fold predicted for the cycle just ended
//             (from the epochs before it) against its own events there (F minus its mean over every rotation of the
//             predicted bins), forgotten at SIG_ALPHA per report, floored at 0. The prediction: the weighted mean of
//             the groups' shaped bar folds, the peak rule, onto the cycle's bins as K_SOFT. Its lock is checked as
//             K_SNARE's. The owner, 2026-12-22: "when similar onsets are more repetitive and predictable they should be
//             tracked by the pattern with more importance. we dont care if it is a kick, snare, or hat."
// The lock (label-free, causal): the predicted hits (each cycle's bins, from its start to the next cycle's) and the
// gated kick events are matched one to one within +-50 ms as one stream: at each cycle report the items up to the
// report frame are added in time order; a run of items closer than 50 ms to each other is settled (closest pairs
// first, then augmenting paths) once no later item can join it, and a run still open at the report waits for the next
// one. A pair is a hit (1), an unmatched prediction or event a miss (0), in time order (a hit before a miss at the
// same time), into a 16-outcome history. K_SNARE's predictions are matched to the gated kick events and stage D's events
// together, a kick within 3 frames (48 ms) of a stage D event being the same hit, counted once. Stage D decides an event
// 2 frames after its frame, so that check stops LATE (5) frames before the report, where every event and every pair is
// known; the last frames wait for the next report. On after 3 hits in a row, off after LOCK_OFF (8) misses in a row, unchanged
// between (the dead band). Confidence: the hits among the history. (Plan 4.27 first checked each cycle against the
// events in [start - 50 ms, next start - 50 ms): a hit predicted in a cycle's last 50 ms then had its event in the
// next window, two misses for a right prediction, found writing these tests, 2026-12-10.)
//
// The chip's fold beside it (the reference every pre-registered row pairs against, plan 4.27): at each cycle report
// the pattern AudioTracker holds (plpPattern_, the bass-flux fold the pattern bias reads) gives its predicted bins by
// the same peak rule (local maxima >= 0.5, circular; none under 3 bins), placed at j P / n of the cycle in force, and
// the same lock rule runs on them against the gated kick events (whatever the variant), so the fold has a lock state too.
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
// Memory (R6): about 1.3 KB, inside RhythmSignals' 4 KB (the reference's mask and its check: about 0.17 KB of it; K_SOFT's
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

// Must-fail mutants for the unit tests (tests/unit/test_pattern_lock_signal.cpp, built once per mutant by CI): 0 in
// every real build, where each `PL_MUTANT == n` test is a constant false the compiler removes.
#ifndef PL_MUTANT
#define PL_MUTANT 0
#endif
// K_SIG (host only until adopted, docs/SIGNATURE_MEMORY_DESIGN_2026_12.md): its state doesn't fit R6 beside what it
// would replace. On by default in the host harness; the chips' builds have none of it.
#ifndef PL_SIGNATURE
#ifdef BLINKY_HOST_HARNESS
#define PL_SIGNATURE 1
#else
#define PL_SIGNATURE 0
#endif
#endif

class PatternLockSignal {
    friend struct PatternLockSignalTest;

public:
    enum Variant : uint8_t {
        K = 0, K_FREEZE = 1, K_HOLD = 2, K_SNARE = 3, K_SOFT = 4, K_GATE = 5, K_SIG = 6, VARIANTS = 6 + PL_SIGNATURE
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
    static constexpr int RUN = 16;                // the matching's items a side per run
    static constexpr int PEND = 8;                // a run's items a side carried from one report to the next
    // K_SOFT: the scored candidates kept (the most in any SN_RING frames on the 18 reviews' recordings, both chips: 163;
    // the fold reads at most BUFFER + a cycle's back + 2 frames, about 3/4 of that), p's unit, and the bar's span in
    // frames (1.5 s and 3 s at 62.5 frames a second)
    static constexpr int CANDS = 160;
    static constexpr int P_UNIT = 255;
    static constexpr float BAR_MIN_F = 93.75f;
    static constexpr float BAR_MAX_F = 187.5f;
    // K_GATE: a period switch (the cycle's period against the previous cycle's), the rate's decay (frames: 30 s at 62.5
    // frames a second) and the rate (per minute) from which K_SOFT is read; set before any measurement of the gate
    // (the gap between the two groups' rates on job cf06099820de), never fitted
    static constexpr float SW_TOL = 0.04f;
    static constexpr float SW_TAU_F = 1875.0f;
    static constexpr float SW_RATE = 10.0f;
#if PL_SIGNATURE
    // K_SIG's constants, fixed before any measurement (docs/SIGNATURE_MEMORY_DESIGN_2026_12.md): groups, the join radius
    // (RMS over the bands: a doubling of amplitude per band), the centroid's slowest rate (1/64), the salience's range
    // (the uint8 store's), the record's forgetting per report (dynamic model averaging's range, Raftery et al. 2010)
    static constexpr int SIG_G = 8;
    static constexpr int SIG_NB = 11;
    static constexpr float SIG_R_DB = 6.0f;
    static constexpr int SIG_RATE_N = 64;
    static constexpr float SIG_SAL_MAX = 40.0f;
    static constexpr float SIG_ALPHA = 0.97f;
    static constexpr uint8_t SIG_NONE = 0xFF;
#endif

    void reset() { *this = PatternLockSignal(); }
    // Out of range runs the default; the caller (AudioTracker, from the range-checked plvariant) asserts first.
    void setVariant(uint8_t v) { variant_ = v < VARIANTS ? v : DEFAULT_VARIANT; }
    uint8_t variant() const { return variant_; }
    void setLockOff(int n) { lockOff_ = (uint8_t)(n < 1 ? 1 : (n > HIST ? HIST : n)); }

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
        } else {
            for (uint32_t f = last_ + 1; f != frame + 1; f++) {
                const uint32_t i = f % RING;
                if (bitAt(kick_, i)) { evicted_ = f - RING; haveEvicted_ = true; }   // ascending: the newest stays
                clr(kick_, i);
                clr(snare_, f % SN_RING);
            }
        }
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

#if PL_SIGNATURE
    // K_SIG's: the same candidate with its signature (SIG_NB band attack dBs) and prominence (dB). Every variant keeps
    // the groups, as every variant keeps the candidates.
    void onCandidate(uint32_t frame, float p, const float* attackDb, float prominenceDb) {
        onCandidate(frame, p);
        if (candN_ == 0 || candFrame(candN_ - 1) != frame) return;   // not stored (out of the ring, or out of order)
        const int i = (candHead_ + candN_ - 1) % CANDS;
        const float sal = prominenceDb <= 0.0f ? 0.0f : (prominenceDb >= SIG_SAL_MAX ? SIG_SAL_MAX : prominenceDb);
        sg_.candS[i] = (uint8_t)(sal * (255.0f / SIG_SAL_MAX) + 0.5f);
        int best = -1;
        float bd = 0.0f;
        for (int g = 0; g < SIG_G; g++) {
            if (!sg_.live[g]) continue;
            float d = 0.0f;
            for (int k = 0; k < SIG_NB; k++) d += (attackDb[k] - sg_.cen[g][k]) * (attackDb[k] - sg_.cen[g][k]);
            d = sqrtf(d / (float)SIG_NB);
            if (best < 0 || d < bd) { best = g; bd = d; }
        }
        int g = best;
        if (best < 0 || bd > SIG_R_DB) {
            g = -1;
            for (int k = 0; k < SIG_G && g < 0; k++)
                if (!sg_.live[k]) g = k;
            if (g < 0) {   // full: the stalest group without weight, else the least weighted
                for (int k = 0; k < SIG_G; k++) {
                    if (sg_.w[k] > 0.0f) continue;
                    if (g < 0 || (int32_t)(sg_.used[k] - sg_.used[g]) < 0) g = k;
                }
                if (g < 0) {
                    g = 0;
                    for (int k = 1; k < SIG_G; k++)
                        if (sg_.w[k] < sg_.w[g]) g = k;
                }
                sg_.replaced++;
            }
            sg_.live[g] = true;
            sg_.gen[g]++;          // its old events no longer count for it
            sg_.n[g] = 0;
            sg_.w[g] = 0.0f;
            for (int k = 0; k < SIG_NB; k++) sg_.cen[g][k] = attackDb[k];
            sg_.spawns++;
        }
        if (sg_.n[g] < 65535) sg_.n[g]++;
        const float rate = 1.0f / (float)(sg_.n[g] < SIG_RATE_N ? sg_.n[g] : SIG_RATE_N);
        for (int k = 0; k < SIG_NB; k++) sg_.cen[g][k] += rate * (attackDb[k] - sg_.cen[g][k]);
        sg_.used[g] = frame;
        sg_.joins++;
        sg_.candG[i] = PL_MUTANT == 32 ? (uint8_t)((g + sg_.joins) % SIG_G) : (uint8_t)g;   // mutant 32: shuffled ids
        sg_.candGen[i] = sg_.gen[sg_.candG[i]];
    }
    // A new track (S3's 30 s silence reset): the groups and their records restart.
    void sigNewTrack() { sg_ = Sig(); }
    int sigGroups() const {
        int n = 0;
        for (int g = 0; g < SIG_G; g++) n += sg_.live[g] ? 1 : 0;
        return n;
    }
    float sigWeight(int g) const { return g >= 0 && g < SIG_G && sg_.w[g] > 0.0f ? sg_.w[g] : 0.0f; }
    int sigGroupOf(int k) const { return sg_.candG[(candHead_ + k) % CANDS]; }   // candidate k (0 the oldest)
    uint32_t sigSpawns() const { return sg_.spawns; }
    uint32_t sigReplaced() const { return sg_.replaced; }
#endif

    // A cycle of `periodF` frames began `back` frames before `frame`: the cycle that ended is checked, then the new
    // cycle's predicted hits are computed (a, b: MAX_BINS floats each, or nullptr: none). fold: the pattern the tracker
    // holds at this report (foldLen bins; nullptr or 0: none), the reference's predicted bins.
    void onCycle(uint32_t frame, float back, float periodF, float* a, float* b, const float* fold = nullptr,
                 int foldLen = 0) {
        // odd while the cycle's state changes (record()); on one task (the nRF52840) nothing reads it meanwhile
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
        const uint8_t v = variant_ == K_GATE ? (uint8_t)(gateSoft_ ? K_SOFT : K_SNARE) : variant_;
        uint8_t m[MASK_BYTES];
        const int len = predict(frame, backQ, pQ, periodF, v, a, b, m);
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
        // mutant 19: kicks only
        feed(sig_, mask_, curLen_, frame,
             (variant_ == K_SNARE || variant_ == K_SOFT || variant_ == K_GATE || variant_ == K_SIG) && PL_MUTANT != 19);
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
    // The bar (K_SOFT): the power of two that brings periodF into 1.5-3 s (BAR_MIN_F to BAR_MAX_F frames); 1 when the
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
        int16_t len, foldLen;    // the signal's bins (1 with none set: no pattern) and the fold's (0: none)
        uint8_t variant;
        bool locked, foldLocked;   // both locks after this report's check
        uint8_t mask[MASK_BYTES], fold[MASK_BYTES];   // bin j at byte j / 8, bit j % 8
    };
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
            r.foldLen = foldLen_;
            r.variant = variant_;
            r.locked = sig_.locked;
            r.foldLocked = ref_.locked;
            memcpy(r.mask, mask_, MASK_BYTES);
            memcpy(r.fold, foldMask_, MASK_BYTES);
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

    // The predicted bins for a cycle starting backQ before `at` with period pQ under variant v: m gets the mask; returns
    // its length (1 with nothing set when there is no pattern).
    int predict(uint32_t at, int32_t backQ, int32_t pQ, float periodF, uint8_t v, float* a, float* b, uint8_t* m) {
        memset(m, 0, MASK_BYTES);
        lastEpochs_ = lastSkipped_ = 0;
        lastMult_ = 1;
        const int nb = periodF >= 2.0f ? (int)periodF : 2;
        if (!a || !b || nb > MAX_BINS || pQ <= 0) return 1;
        const int64_t s = -(int64_t)backQ;
        const Reader rd(this, at);
#if PL_SIGNATURE
        if (v == K_SIG) return predictSig(at, rd, s, pQ, periodF, nb, a, b, m);
#endif
        if (v != K_SOFT) {
            const bool snare = v == K_SNARE;
            int64_t e0s[EPOCHS];
            const int E = epochs(rd, at, s, pQ, v == K_FREEZE, e0s);
            if (E < 2) return 1;
            KickTrain tr = {&rd, snare};
            foldBins(e0s, E, nb, pQ, tr, 1.0f / (float)Q, a, b);
            shape(a, b, nb, pQ, m);
            return nb;
        }
        // K_SOFT: the fold at the bar, read over this cycle
        const int q = barMultiple(periodF);
        const float barF = periodF * (float)q;
        const int nbBar = barF >= 2.0f ? (int)barF : 2;
        const int64_t barQ = (int64_t)pQ * q;
        if (nbBar > MAX_BINS || barQ > INT32_MAX) return 1;
        lastMult_ = (uint8_t)q;
        int64_t e0s[EPOCHS];
        const int E = epochs(rd, at, s, (int32_t)barQ, false, e0s);
        if (E < 2) return 1;
        SoftTrain tr(this, at);
        foldBins(e0s, E, nbBar, (int32_t)barQ, tr, 1.0f / ((float)Q * (float)P_UNIT), a, b);
        uint8_t mb[MASK_BYTES];
        memset(mb, 0, MASK_BYTES);
        shape(a, b, nbBar, (int32_t)barQ, mb);
        barToCycle(a, mb, nbBar, (int32_t)barQ, nb, pQ, b, m);
        return nb;
    }

    // The bar's predicted bins (mb, valued by val) onto the cycle's: each bar bin before the cycle's own period, on the
    // cycle's nearest bin (the last for one within half a bin of the end), valued by its highest bar bin (into b, free
    // once shape() has read it), then one prediction per match window on the cycle's circle. K_SOFT's and K_SIG's.
    static void barToCycle(const float* val, const uint8_t* mb, int nbBar, int32_t barQ, int nb, int32_t pQ, float* b,
                           uint8_t* m) {
        for (int j = 0; j < nbBar; j++) {
            if (!bitAt(mb, (uint32_t)j)) continue;
            const int64_t off = offsetQ(j, (int32_t)barQ, nbBar);
            if (off >= pQ && PL_MUTANT != 25) continue;   // mutant 25: the bar's later bins kept (on the last bin)
            int64_t k = (off * nb + pQ / 2) / pQ;
            if (k > nb - 1) k = nb - 1;
            if (!bitAt(m, (uint32_t)k) || val[j] > b[k]) b[k] = val[j];
            set(m, (uint32_t)k);
        }
        // One prediction per match window again, now on the cycle's circle (2026-12-22): the bar's check ran on the
        // bar's circle, where the next cycle's downbeat a fraction of a frame before pQ (the bar's bins are spaced
        // barF / (int)barF > 1 frame) is a whole cycle from bin 0, but the clamp above puts it on bin nb - 1, beside
        // bin 0 across the cycle's wrap; rounding can also bring two bins closer than TOL_Q. Found in 9.4% of K_SOFT's
        // cycles on the 18 reviews, every one across the wrap.
        if (PL_MUTANT != 31) oneMatchWindow(b, nb, pQ, m);   // mutant 31: the bar's check only
    }
#if PL_SIGNATURE
    // K_SIG: the groups' records are updated on the cycle that ended, then their weighted bar folds predict this one.
    int predictSig(uint32_t at, const Reader& rd, int64_t s, int32_t pQ, float periodF, int nb, float* a, float* b,
                   uint8_t* m) {
        const int q = barMultiple(periodF);
        const float barF = periodF * (float)q;
        const int nbBar = barF >= 2.0f ? (int)barF : 2;
        const int64_t barQ = (int64_t)pQ * q;
        if (nbBar > MAX_BINS || barQ > INT32_MAX) return 1;
        lastMult_ = (uint8_t)q;
        // the record: each group's prediction for the cycle before the one that ended, [s - 2 pQ, s - pQ), from the
        // epochs before it, against its events there. That cycle is decided: a candidate is stored (finished) 2 frames
        // after its frame, so the cycle that just ended can still lack its last events (the lock's check stops LATE
        // frames before the report for the same reason). Mutant 37: the cycle that just ended (an end-of-cycle hit then
        // reads as a miss on every cycle).
        const int64_t sPrev = PL_MUTANT == 37 ? s - pQ : s - 2 * pQ;
        for (int g = 0; g < SIG_G; g++) {
            if (!sg_.live[g]) continue;
            uint8_t pm[MASK_BYTES];
            // mutant 33: the prediction reads the cycle it is scored on (its newest epoch starts there)
            const int np = groupBins(at, rd, g, sPrev, pQ, (int32_t)barQ, nbBar, nb, a, b, pm, PL_MUTANT == 33);
            uint8_t em[MASK_BYTES];
            memset(em, 0, MASK_BYTES);
            int ne = 0;
            const int32_t ahead = (int32_t)(last_ - at);
            for (int k = 0; k < candN_; k++) {
                const int ci = (candHead_ + k) % CANDS;
                if (sg_.candG[ci] != g || sg_.candGen[ci] != sg_.gen[g]) continue;
                const int64_t pos = (int64_t)(ahead - (int32_t)candAge(k)) * Q;
                if (pos < sPrev || pos >= sPrev + pQ) continue;
                int64_t j = ((pos - sPrev) * nb) / pQ;
                if (j > nb - 1) j = nb - 1;
                if (!bitAt(em, (uint32_t)j)) { set(em, (uint32_t)j); ne++; }
            }
            if (np + ne == 0) continue;   // nothing predicted and nothing heard: no evidence either way
            const float gain = chanceGain(pm, np, em, ne, nb, pQ);
            sg_.w[g] = SIG_ALPHA * sg_.w[g] + (1.0f - SIG_ALPHA) * gain;
        }
        // the prediction: K_SOFT's fold of every candidate, each weighing its group's record relative to the best
        // group's (in place of K_SOFT's p) times its salience; then K_SOFT's shape, its peak rule and the cycle's bins.
        // One train, as K_SOFT's: the groups predict different hits, so their events add (a mean of each group's own
        // normalised fold divided every peak by the number of groups that had one, under the peak rule's level).
        float wmax = 0.0f;
        for (int g = 0; g < SIG_G; g++)
            if (sg_.live[g] && sg_.w[g] > wmax) wmax = sg_.w[g];
        if (wmax <= 0.0f && PL_MUTANT != 35) return 1;   // no group has a record: nothing predicted
        uint8_t wq[SIG_G];
        for (int g = 0; g < SIG_G; g++) {
            const float r = PL_MUTANT == 35 ? 1.0f : (sg_.w[g] > 0.0f ? sg_.w[g] / wmax : 0.0f);   // mutant 35: all 1
            wq[g] = sg_.live[g] ? (uint8_t)(r * 255.0f + 0.5f) : 0;
        }
        int64_t e0s[EPOCHS];
        const int E = epochs(rd, at, s, (int32_t)barQ, false, e0s);
        if (E < 2) return 1;
        SigTrain tr(this, at, -1, wq);
        foldBins(e0s, E, nbBar, (int32_t)barQ, tr, 1.0f / ((float)Q * 255.0f), a, b);
        uint8_t mb[MASK_BYTES];
        memset(mb, 0, MASK_BYTES);
        shape(a, b, nbBar, (int32_t)barQ, mb);
        barToCycle(a, mb, nbBar, (int32_t)barQ, nb, pQ, b, m);
        return nb;
    }
    // Group g's predicted cycle bins (into pm, nb bins over pQ) for the cycle starting at s: its bar fold, shaped, onto
    // the cycle. Returns how many (0: too few epochs).
    int groupBins(uint32_t at, const Reader& rd, int g, int64_t s, int32_t pQ, int32_t barQ, int nbBar, int nb,
                  float* a, float* b, uint8_t* pm, bool future = false) {
        memset(pm, 0, MASK_BYTES);
        int64_t e0s[EPOCHS];
        const int E = epochs(rd, at, s, barQ, false, e0s);
        if (E < 2) return 0;
        if (future)
            for (int r = 0; r < E; r++) e0s[r] += barQ;
        SigTrain tr(this, at, g);
        foldBins(e0s, E, nbBar, barQ, tr, 1.0f / ((float)Q * 255.0f), a, b);
        uint8_t mb[MASK_BYTES];
        memset(mb, 0, MASK_BYTES);
        shape(a, b, nbBar, barQ, mb);
        barToCycle(a, mb, nbBar, barQ, nb, pQ, b, pm);
        int n = 0;
        for (int j = 0; j < nb; j++) n += bitAt(pm, (uint32_t)j) ? 1 : 0;
        return n;
    }
    // The chance-corrected F of predicted bins pm (np) against event bins em (ne) on a cycle of nb bins over pQ: F at
    // the match tolerance (one to one, greedy in bin order, circular) minus its mean over every rotation of pm.
    static float chanceGain(const uint8_t* pm, int np, const uint8_t* em, int ne, int nb, int32_t pQ) {
        const int tolB = (int)(((int64_t)TOL_Q * nb) / pQ);
        const float f = 2.0f * (float)matchCount(pm, em, nb, 0, tolB) / (float)(np + ne);
        if (PL_MUTANT == 34) return f;   // mutant 34: no chance correction
        float f0 = 0.0f;
        for (int r = 0; r < nb; r++) f0 += 2.0f * (float)matchCount(pm, em, nb, r, tolB) / (float)(np + ne);
        return f - f0 / (float)nb;
    }
    // Pairs between pm rotated by r and em, within tolB bins on the circle: each prediction in bin order takes the
    // nearest free event (the earlier of two equally near).
    static int matchCount(const uint8_t* pm, const uint8_t* em, int nb, int r, int tolB) {
        uint8_t used[MASK_BYTES];
        memset(used, 0, MASK_BYTES);
        int h = 0;
        for (int j = 0; j < nb; j++) {
            if (!bitAt(pm, (uint32_t)j)) continue;
            const int c = (j + r) % nb;
            int best = -1, bdist = 0;
            for (int d = -tolB; d <= tolB; d++) {
                const int e = ((c + d) % nb + nb) % nb;
                if (!bitAt(em, (uint32_t)e) || bitAt(used, (uint32_t)e)) continue;
                const int ad = d < 0 ? -d : d;
                if (best < 0 || ad < bdist) { best = e; bdist = ad; }
            }
            if (best >= 0) { set(used, (uint32_t)best); h++; }
        }
        return h;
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
        SoftTrain(const PatternLockSignal* self, uint32_t at) : o(self), ahead((int32_t)(self->last_ - at)) {
            for (int r = 0; r < EPOCHS; r++) cur[r] = 0;
        }
        int32_t rel(int k) const { return ahead - (int32_t)o->candAge(k); }
        int32_t weight(int k) const {
            if (PL_MUTANT == 23) return P_UNIT;   // mutant 23: every candidate weighs 1
            return o->candP_[(o->candHead_ + k) % CANDS];
        }
        void operator()(int r, int32_t i, int32_t& t0, int32_t& t1) {
            int k = cur[r];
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

#if PL_SIGNATURE
    // K_SIG's: group g's current members' salience summed per frame (SoftTrain's cursor)
    struct SigTrain {
        const PatternLockSignal* o;
        int32_t ahead;
        int g;              // one group's train (its own record), or -1: every group's, each weighed by wq
        const uint8_t* wq;  // g -1: each group's record relative to the best's, in 1/255
        int16_t cur[EPOCHS];
        SigTrain(const PatternLockSignal* self, uint32_t at, int group, const uint8_t* groupWeights = nullptr)
            : o(self), ahead((int32_t)(self->last_ - at)), g(group), wq(groupWeights) {
            for (int r = 0; r < EPOCHS; r++) cur[r] = 0;
        }
        int32_t rel(int k) const { return ahead - (int32_t)o->candAge(k); }
        // in 1/255, the range K_SOFT's p has (foldBins scales by Q16: a wider weight overflows its int32)
        int32_t weight(int k) const {
            const int ci = (o->candHead_ + k) % CANDS;
            const int cg = o->sg_.candG[ci];
            if (g >= 0 ? cg != g : cg >= SIG_G) return 0;
            if (o->sg_.candGen[ci] != o->sg_.gen[cg]) return 0;   // the group was replaced since
            const int32_t sal = PL_MUTANT == 36 ? 255 : o->sg_.candS[ci];   // mutant 36: salience ignored
            return g >= 0 ? sal : (sal * wq[cg] + 127) / 255;
        }
        void operator()(int r, int32_t i, int32_t& t0, int32_t& t1) {
            int k = cur[r];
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
#endif

    // Per bin the Winsorized, recency-weighted mean of the epochs' train (linear between frames) and its variance, into
    // a and b; unit: one train unit's value.
    template <class Train>
    static void foldBins(const int64_t* e0s, int E, int nb, int32_t pQ, Train& tr, float unit, float* a, float* b) {
        static const float W[EPOCHS] = {1.0f,        0.81873075f, 0.67032005f, 0.54881164f, 0.44932896f, 0.36787944f,
                                        0.30119421f, 0.24659696f, 0.20189652f, 0.16529889f, 0.13533528f, 0.11080316f};
        for (int j = 0; j < nb; j++) {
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

    // The fold's pattern from its per-bin means and variances (a, b): the CV blend toward the fold's mean, min-max into
    // a, then the predicted bins into m (the peak rule, one per match window at the period pQ).
    static void shape(float* a, const float* b, int nb, int32_t pQ, uint8_t* m) {
        float fm = 0.0f;
        for (int j = 0; j < nb; j++) fm += a[j];
        fm /= (float)nb;
        float mn = 0.0f, mx = 0.0f;
        for (int j = 0; j < nb; j++) {
            const float mean = a[j];
            const float cv = mean > 0.01f ? sqrtf(b[j]) / mean : 1.0f;
            const float rel = 1.0f / (1.0f + cv * cv);
            a[j] = mean * rel + fm * (1.0f - rel);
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
        const int off = PL_MUTANT == 1 ? 1 : lockOff_;   // mutant 1: no dead band
        if (c.histN >= LOCK_ON && (c.hist & lowMask(LOCK_ON)) == lowMask(LOCK_ON)) c.locked = true;
        else if (c.histN >= off && (c.hist & lowMask(off)) == 0) c.locked = false;
    }

    // The canonical matching on one run (closest pairs first by (distance, event, prediction); then for each free
    // event in order an augmenting path, neighbours nearest first), then its outcomes in time order.
    void settle(Check& c, Item* ev, int ne, Item* pr, int np) const {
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
    void feed(Check& c, const uint8_t* cur, int curLen, uint32_t at, bool both) const {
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
#if PL_SIGNATURE
 public:   // RhythmSignals' static_assert reads its size
    // K_SIG's groups (host only: not in R6's 4 KB, RhythmSignals' static_assert leaves it out)
    struct Sig {
        float cen[SIG_G][SIG_NB] = {{0}};
        float w[SIG_G] = {0};                 // the forgotten chance-corrected gain (the weight: > 0 only)
        uint32_t used[SIG_G] = {0};           // the last frame a candidate joined
        uint16_t n[SIG_G] = {0};
        uint8_t gen[SIG_G] = {0};             // bumped when the slot is reused: older members no longer count
        bool live[SIG_G] = {false};
        uint8_t candG[CANDS];                 // per candidate slot: its group (SIG_NONE: none), generation, salience
        uint8_t candGen[CANDS] = {0};
        uint8_t candS[CANDS] = {0};
        uint32_t spawns = 0, replaced = 0, joins = 0;
        Sig() { memset(candG, SIG_NONE, sizeof candG); }
    };
 private:
    Sig sg_;
#endif
    Check sig_, ref_;   // the signal's check and the fold's
    uint32_t last_ = 0, first_ = 0, evicted_ = 0, curFrame_ = 0, prevFrame_ = 0, cycles_ = 0, foldRefused_ = 0;
    uint32_t seq_ = 0;   // the record's sequence count: odd while onCycle runs
    int32_t curBackQ_ = 0, curPQ_ = 0, prevBackQ_ = 0, prevPQ_ = 0;
    float curP_ = 0.0f;
    float swCount_ = 0.0f;   // K_GATE: the leaky count of period switches
    bool gateSoft_ = false;
    int16_t curLen_ = 0, rawLen_ = 0, foldLen_ = 0;
    uint8_t lockOff_ = LOCK_OFF, variant_ = DEFAULT_VARIANT, lastEpochs_ = 0, lastSkipped_ = 0, lastMult_ = 1;
    uint8_t candHead_ = 0, candN_ = 0;
    bool haveFrame_ = false, haveEvicted_ = false, haveCur_ = false, havePrev_ = false;
};
