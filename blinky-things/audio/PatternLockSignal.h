#pragma once
// The pattern lock signal for the LEDs (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.27; reported only).
//
// Held by RhythmSignals, which feeds it: every frame (the ring of the gated kick events advances), each kick event
// (its frame's bit set), each rejection by the kick evidence (the event's bit cleared: the kick gate), each snare
// stage D event (K_snare's second train), and each cycle report (the check of the cycle that ended, then the next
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
//   K_SNARE   K on the gated kick events and snare stage D's events together
//   V_EQ, V_SHARE  the evidence vote (plan 4.29): four sources (the gated kicks, the snare events, the un-biased onset
//             candidates, the chip's bass-flux fold) each give their own predicted bins by K's rule; a source supports
//             time t by 1 - (distance to its nearest hit on the cycle's circle) / 50 ms, and the predicted bins are the
//             peaks (K's rule) of the weighted mean support; none when neither the kicks nor the snares predict. V_EQ weighs them equally. V_SHARE weighs them by fixed
//             share (Herbster & Warmuth 1998; Cesa-Bianchi et al. 2012) on what each adds to the vote: updateWeights().
// The lock (label-free, causal): the predicted hits (each cycle's bins, from its start to the next cycle's) and the
// gated kick events are matched one to one within +-50 ms as one stream: at each cycle report the items up to the
// report frame are added in time order; a run of items closer than 50 ms to each other is settled (closest pairs
// first, then augmenting paths) once no later item can join it, and a run still open at the report waits for the next
// one. A pair is a hit (1), an unmatched prediction or event a miss (0), in time order (a hit before a miss at the
// same time), into a 16-outcome history. On after 3 hits in a row, off after LOCK_OFF (8) misses in a row, unchanged
// between (the dead band). Confidence: the hits among the history. (Plan 4.27 first checked each cycle against the
// events in [start - 50 ms, next start - 50 ms): a hit predicted in a cycle's last 50 ms then had its event in the
// next window, two misses for a right prediction, found writing these tests, 2026-12-10.)
//
// The chip's fold beside it (the reference every pre-registered row pairs against, plan 4.27): at each cycle report
// the pattern AudioTracker holds (plpPattern_, the bass-flux fold the pattern bias reads) gives its predicted bins by
// the same peak rule (local maxima >= 0.5, circular; none under 3 bins), placed at j P / n of the cycle in force, and
// the same lock rule runs on them against the same gated kick events, so the fold has a lock state too.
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
// Memory (R6): about 1.1 KB (the vote's ring, masks and weights: about 0.29 KB), inside RhythmSignals' 4 KB (the reference's mask and its check: about 0.17 KB of it). The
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

class PatternLockSignal {
    friend struct PatternLockSignalTest;

public:
    enum Variant : uint8_t { K = 0, K_FREEZE = 1, K_HOLD = 2, K_SNARE = 3, V_EQ = 4, V_SHARE = 5, VARIANTS = 6 };
    enum Source : uint8_t { S_KICK = 0, S_SNARE = 1, S_ONSET = 2, S_FOLD = 3, SOURCES = 4 };
    static constexpr uint8_t DEFAULT_VARIANT = K;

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
    static constexpr int LOCK_ON = 3;
    // V_SHARE's constants, from the regret bound and not from any track: for a best source that changes every S = 16 s
    // (one round a second, d = 4 sources) the bound is smallest at alpha = 1 / S and
    // eta = sqrt(8 (ln d / S + h(1 / S))) = 1.601, h the binary entropy (nats).
    static constexpr float SHARE_ETA = 1.601f;            // per second, on a loss in [0, 1]
    static constexpr float SHARE_LOG_KEEP = -0.0645385f;  // ln(1 - 1 / 16), per second
    static constexpr float FRAME_S = 0.016f;
    static constexpr int LOCK_OFF = 8;
    static constexpr int HIST = 16;
    static constexpr int RUN = 16;                // the matching's items a side per run
    static constexpr int PEND = 8;                // a run's items a side carried from one report to the next

    void reset() { *this = PatternLockSignal(); }
    void setVariant(uint8_t v) {
        v = v < VARIANTS ? v : (uint8_t)DEFAULT_VARIANT;
        if (v == variant_) return;
        variant_ = v;
        for (int i = 0; i < SOURCES; i++) w_[i] = 1.0f / SOURCES;   // the vote starts afresh
        srcLen_ = 0;
    }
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
            memset(onset_, 0, sizeof onset_);
        } else {
            for (uint32_t f = last_ + 1; f != frame + 1; f++) {
                const uint32_t i = f % RING;
                if (bitAt(kick_, i)) { evicted_ = f - RING; haveEvicted_ = true; }   // ascending: the newest stays
                clr(kick_, i);
                clr(snare_, f % SN_RING);
                clr(onset_, f % SN_RING);
            }
        }
        last_ = frame;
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
    // The un-biased picker's pulse at each spectral frame: a candidate is the first frame of each run of pulses.
    void onPulse(uint32_t frame, bool on) {
        if (on && !prevPulse_ && inRing(frame, SN_RING)) set(onset_, frame % SN_RING);
        prevPulse_ = on;
    }

    // A cycle of `periodF` frames began `back` frames before `frame`: the cycle that ended is checked, then the new
    // cycle's predicted hits are computed (a, b, c: MAX_BINS floats each, or nullptr: none; only the vote needs c).
    // fold: the pattern the tracker holds at this report (foldLen bins; nullptr or 0: none), the reference's predicted
    // bins and the vote's fourth source.
    void onCycle(uint32_t frame, float back, float periodF, float* a, float* b, const float* fold = nullptr,
                 int foldLen = 0, float* c = nullptr) {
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
        uint8_t m[MASK_BYTES];
        int len;
        if (variant_ == V_EQ || variant_ == V_SHARE) {
            if (variant_ == V_SHARE && haveCur_) updateWeights(frame, backQ);
            len = vote(frame, backQ, pQ, periodF, a, b, c, fold, foldLen, m);
        } else {
            len = predict(frame, backQ, pQ, periodF, variant_ == K_FREEZE, variant_ == K_SNARE ? T_KICK | T_SNARE : T_KICK,
                          a, b, m);
        }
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
        feed(sig_, mask_, curLen_, frame);
        // mutant 11: the fold's check reads the signal's bins (and the previous cycle's, above)
        if (PL_MUTANT == 11) feed(ref_, mask_, curLen_, frame);
        else feed(ref_, foldMask_, foldLen_, frame);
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
    // The vote's weight of a source and whether it predicts bin j of the cycle in force (V_EQ, V_SHARE).
    float weight(int source) const { return w_[source]; }
    bool sourcePredicted(int source, int j) const { return j >= 0 && j < srcLen_ && bitAt(src_[source], (uint32_t)j); }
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

    // Which event trains a fold reads.
    static constexpr uint8_t T_KICK = 1, T_SNARE = 2, T_ONSET = 4;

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
        bool shortRing(const uint8_t* ring, int32_t rel) const {
            if (rel < minS || rel > maxRel) return false;
            int32_t i = baseS + rel;
            if (i < 0) i += SN_RING;
            else if (i >= SN_RING) i -= SN_RING;
            return bitAt(ring, (uint32_t)i);
        }
        bool snare(int32_t rel) const { return shortRing(o->snare_, rel); }
        bool onset(int32_t rel) const { return shortRing(o->onset_, rel); }
        int train(int32_t rel, uint8_t trains) const {
            return ((trains & T_KICK) && kick(rel) ? 1 : 0) + ((trains & T_SNARE) && snare(rel) ? 1 : 0) +
                   ((trains & T_ONSET) && onset(rel) ? 1 : 0);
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

    // The predicted bins for a cycle starting backQ before `at` with period pQ: m gets the mask; returns its length
    // (1 with nothing set when there is no pattern).
    int predict(uint32_t at, int32_t backQ, int32_t pQ, float periodF, bool freeze, uint8_t trains, float* a, float* b,
                uint8_t* m) {
        memset(m, 0, MASK_BYTES);
        lastEpochs_ = lastSkipped_ = 0;
        const int nb = periodF >= 2.0f ? (int)periodF : 2;
        if (!a || !b || nb > MAX_BINS || pQ <= 0) return 1;
        static const float W[EPOCHS] = {1.0f,        0.81873075f, 0.67032005f, 0.54881164f, 0.44932896f, 0.36787944f,
                                        0.30119421f, 0.24659696f, 0.20189652f, 0.16529889f, 0.13533528f, 0.11080316f};
        const int64_t s = -(int64_t)backQ;
        const Reader rd(this, at);
        BreakCache cache;
        const uint32_t heard = at - first_;
        const uint32_t since = heard > (uint32_t)(4 * RING) ? (uint32_t)(4 * RING) : heard;
        int64_t e0s[EPOCHS];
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
        if (E < 2) return 1;
        float fm = 0.0f;
        for (int j = 0; j < nb; j++) {
            const int64_t off = offsetQ(j, pQ, nb);
            int32_t v[EPOCHS];
            for (int r = 0; r < E; r++) {
                const int64_t pos = e0s[r] + off;
                const int32_t i = floorQ(pos);
                const int32_t frac = (int32_t)(pos - (int64_t)i * Q);
                v[r] = rd.train(i, trains) * (Q - frac) + rd.train(i + 1, trains) * frac;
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
                const float x = (float)v[r] * (1.0f / (float)Q);
                tot += W[r];
                sm += W[r] * x;
                sq += W[r] * x * x;
            }
            const float mean = sm / tot;
            const float var = sq / tot - mean * mean;
            a[j] = mean;
            b[j] = var > 0.0f ? var : 0.0f;
            fm += mean;
        }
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
        return nb;
    }

    // --- the evidence vote (plan 4.29) ---
    // A distance on a circle of pQ.
    static int64_t circular(int64_t d, int32_t pQ) {
        if (d < 0) d = -d;
        return pQ - d < d && PL_MUTANT != 17 ? pQ - d : d;   // mutant 17: no wrap across the cycle's end
    }
    // A source's support at offset t of the cycle (srcLen_ bins over pQ): 1 at its nearest predicted hit, 0 at 50 ms.
    float support(int source, int64_t t, int32_t pQ) const {
        int64_t best = TOL_Q;
        for (int j = 0; j < srcLen_; j++) {
            if (!bitAt(src_[source], (uint32_t)j)) continue;
            const int64_t d = circular(offsetQ(j, pQ, srcLen_) - t, pQ);
            if (d < best) best = d;
        }
        return 1.0f - (float)best * (1.0f / (float)TOL_Q);
    }
    bool awake(int source) const {
        for (int i = 0; i < MASK_BYTES; i++)
            if (src_[source][i]) return true;
        return false;
    }
    // The awake sources' weights, rescaled to sum to 1 (0 for a source that predicts nothing); false when none does.
    bool awakeWeights(float* u) const {
        float tot = 0.0f;
        for (int i = 0; i < SOURCES; i++) tot += u[i] = awake(i) ? w_[i] : 0.0f;
        if (!(tot > 0.0f)) return false;
        for (int i = 0; i < SOURCES; i++) u[i] /= tot;
        return true;
    }

    // The vote's predicted bins for a cycle (predict()'s arguments and return). Each source's bins are kept for the
    // weights' update at the next report.
    int vote(uint32_t at, int32_t backQ, int32_t pQ, float periodF, float* a, float* b, float* c, const float* fold,
             int foldLen, uint8_t* m) {
        memset(m, 0, MASK_BYTES);
        memset(src_, 0, sizeof src_);
        srcLen_ = 0;
        if (!a || !b || !c) return 1;
        static const uint8_t TRAIN[3] = {T_KICK, T_SNARE, T_ONSET};
        int nb = 1;
        for (int i = 0; i < 3; i++) nb = predict(at, backQ, pQ, periodF, false, TRAIN[i], a, b, src_[i]);
        if (nb < 3) {   // too little heard (the same for every train): no source, the fold included
            memset(src_, 0, sizeof src_);
            return nb;
        }
        srcLen_ = (int16_t)nb;
        if (fold && foldLen > 0 && foldLen <= MAX_BINS) {
            for (int j = 0; j < nb; j++) a[j] = fold[j * foldLen / nb];
            peakMask(a, nb, src_[S_FOLD]);
            oneMatchWindow(a, nb, pQ, src_[S_FOLD]);
        }
        float u[SOURCES];
        // the onsets and the fold back a kick or a snare, they never make a hit alone (hats aren't a target, R2)
        if ((!awake(S_KICK) && !awake(S_SNARE) && PL_MUTANT != 24) || !awakeWeights(u)) {   // mutant 24: they do
            memset(src_, 0, sizeof src_);
            return nb;
        }
        const int near = (int)((int64_t)TOL_Q * nb / pQ) + 1;   // a hit supports the bins within 50 ms of it
        for (int j = 0; j < nb; j++) c[j] = 0.0f;
        for (int i = 0; i < SOURCES; i++) {
            if (!(u[i] > 0.0f)) continue;
            for (int j = 0; j < nb; j++) b[j] = 0.0f;
            for (int h = 0; h < nb; h++) {
                if (!bitAt(src_[i], (uint32_t)h)) continue;
                for (int k = -near; k <= near; k++) {
                    const int j = (((h + k) % nb) + nb) % nb;
                    const int64_t d = circular(offsetQ(j, pQ, nb) - offsetQ(h, pQ, nb), pQ);
                    if (d >= TOL_Q) continue;
                    const float v = 1.0f - (float)d * (1.0f / (float)TOL_Q);
                    if (v > b[j]) b[j] = v;
                }
            }
            for (int j = 0; j < nb; j++) c[j] += u[i] * b[j];
        }
        float mn = c[0], mx = c[0];
        for (int j = 1; j < nb; j++) {
            if (c[j] < mn) mn = c[j];
            if (c[j] > mx) mx = c[j];
        }
        const float range = mx - mn;
        for (int j = 0; j < nb; j++) c[j] = range > 1e-10f ? (c[j] - mn) / range : 0.0f;
        peakMask(c, nb, m);
        oneMatchWindow(c, nb, pQ, m);
        return nb;
    }

    // V_SHARE's weights, at the report that ends the cycle in force (curFrame_, curBackQ_, curPQ_, src_): `at` and backQ
    // are the new cycle's. The target is label-free: the gated kicks and the snare events heard in the cycle, one per
    // 50 ms (y = 1); a hit some source predicted with no event within 50 ms is a site with y = 0 (one per 50 ms). The
    // loss is (V - y)^2 at each site; a source's share of its gradient, g = mean of (V - y) support in [-1, 1], is what
    // moving weight to it would cost the vote. Fixed share on (1 + g) / 2, a cycle of T seconds counting T rounds.
    void updateWeights(uint32_t at, int32_t backQ) {
        const int32_t gap = (int32_t)(at - curFrame_);
        if (srcLen_ < 3 || gap < 0 || gap > MAX_SPAN) return;
        const int64_t start = -(int64_t)gap * Q - curBackQ_;   // the ended cycle's start, relative to `at`
        const int64_t end = -(int64_t)backQ;                   // and its end: the new cycle's start
        // a prediction covers one cycle: with no report for longer, what came after it is neither right nor wrong
        const int64_t span = end - start > curPQ_ && PL_MUTANT != 23 ? curPQ_ : end - start;   // mutant 23: all of it
        float u[SOURCES];
        if (span <= 0 || !awakeWeights(u)) return;
        const Reader rd(this, at);
        // its events have left the rings (no report for over 17 s): it can't be checked
        if (start - TOL_Q < (int64_t)rd.minS * Q && PL_MUTANT != 25) return;   // mutant 25: checked all the same
        const int32_t last = floorQ(start + span - 1);         // the cycle's last frame
        bool present = false;                                  // a break: nothing heard for 2 s
        for (int32_t r = last; r > last - FREEZE && !present; r--) present = rd.train(r, T_KICK | T_SNARE) != 0;
        if (!present && PL_MUTANT != 18) return;               // mutant 18: learns through a break
        float g[SOURCES] = {0.0f};
        int sites = 0;
        int64_t prev = 0;
        bool any = false;
        for (int32_t r = -floorQ(-start); r <= last; r++) {    // the events
            if (!rd.train(r, PL_MUTANT == 19 ? T_KICK : (uint8_t)(T_KICK | T_SNARE))) continue;   // mutant 19: kicks only
            const int64_t t = (int64_t)r * Q - start;
            if (any && t - prev < TOL_Q) continue;
            any = true;
            prev = t;
            addSite(g, u, t, 1.0f);
            sites++;
        }
        any = false;
        for (int j = 0; j < srcLen_; j++) {                    // the hits nothing answered
            bool hit = false;
            for (int i = 0; i < SOURCES; i++) hit = hit || bitAt(src_[i], (uint32_t)j);
            const int64_t t = offsetQ(j, curPQ_, srcLen_);
            if (!hit || t >= span || (any && t - prev < TOL_Q)) continue;
            bool heard = false;
            const int32_t hi = floorQ(start + t + TOL_Q);
            for (int32_t r = -floorQ(-(start + t - TOL_Q)); r <= hi && !heard; r++) heard = rd.train(r, T_KICK | T_SNARE) != 0;
            if (heard) continue;
            any = true;
            prev = t;
            addSite(g, u, t, 0.0f);
            sites++;
        }
        if (!sites) return;
        float blend = 0.0f;
        for (int i = 0; i < SOURCES; i++) {
            g[i] /= (float)sites;
            blend += u[i] * g[i];
        }
        const float sec = (float)span * (FRAME_S / (float)Q);
        float tot = 0.0f;
        for (int i = 0; i < SOURCES; i++) {
            const float gi = u[i] > 0.0f || PL_MUTANT == 20 ? g[i] : blend;   // asleep: the vote's own loss (mutant 20: not)
            tot += w_[i] *= expf(-SHARE_ETA * sec * 0.5f * (1.0f + gi));
        }
        const float keep = PL_MUTANT == 21 ? 1.0f : expf(SHARE_LOG_KEEP * sec);   // mutant 21: no share
        for (int i = 0; i < SOURCES; i++) w_[i] = (1.0f - keep) / SOURCES + keep * w_[i] / tot;
    }
    void addSite(float* g, const float* u, int64_t t, float y) const {
        float k[SOURCES], v = 0.0f;
        for (int i = 0; i < SOURCES; i++) {
            k[i] = support(i, t, curPQ_);
            v += u[i] * k[i];
        }
        for (int i = 0; i < SOURCES; i++) g[i] += (PL_MUTANT == 22 ? (y > 0.5f ? -1.0f : 1.0f) : v - y) * k[i];   // mutant 22: its own score
    }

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
        uint8_t pendN[2] = {0, 0};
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
    void feed(Check& c, const uint8_t* cur, int curLen, uint32_t at) const {
        Item ev[RUN], pr[RUN];
        int ne = 0, np = 0;
        int64_t lastT = 0;
        bool any = false;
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
        } else if (c.pendN[0] + c.pendN[1] > 0) {   // too long ago to rebase: its items are misses
            for (int i = 0; i < c.pendN[0] + c.pendN[1]; i++) outcome(c, false);
        }
        c.pendN[0] = c.pendN[1] = 0;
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
            bool haveP = false;
            while (stage < 2 && !haveP) {
                const uint8_t* mk = stage == 0 ? c.prevMask : cur;
                const int mlen = stage == 0 ? c.prevLen : curLen;
                const int32_t pq = stage == 0 ? prevPQ_ : curPQ_;
                const int64_t s0 = stage == 0 ? (int64_t)(int32_t)(prevFrame_ - at) * Q - prevBackQ_ : sCur;
                while (j < mlen) {
                    if (bitAt(mk, (uint32_t)j)) {
                        const int64_t t = s0 + offsetQ(j, pq, mlen);
                        if ((stage == 0 && t >= sCur) || t > 0) { j = mlen; break; }   // past its cycle, or not yet
                        if (t > low && (stage == 1 || t < sCur)) { tp = t; haveP = true; break; }
                    }
                    j++;
                }
                if (!haveP) { stage++; j = 0; }
            }
            while (r <= 0 && !rd.kick(r)) r++;
            const bool haveE = r <= 0;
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
                j++;
            }
            lastT = t;
            any = true;
        }
        // complete when nothing later can join: every later item is after `at` (time > 0)
        if (any && (ne || np)) {
            const bool complete = lastT + TOL_Q <= 0 || PL_MUTANT == 2;   // mutant 2: no carry-over
            if (complete || ne > PEND || np > PEND) {
                if (!complete) c.runSplits++;
                settle(c, ev, ne, pr, np);
            } else {
                for (int i = 0; i < ne; i++) c.pendT[0][i] = ev[i].t;
                for (int i = 0; i < np; i++) c.pendT[1][i] = pr[i].t;
                c.pendN[0] = (uint8_t)ne;
                c.pendN[1] = (uint8_t)np;
            }
        }
        c.fed = at;
        c.haveFed = true;
    }

    // the rings: one bit per frame, slot frame % ring
    uint8_t kick_[RING / 8] = {0};
    uint8_t snare_[SN_RING / 8] = {0};
    uint8_t onset_[SN_RING / 8] = {0};
    // the vote: each source's predicted bins of the cycle in force (srcLen_ bins; 0: none) and its weight
    uint8_t src_[SOURCES][MASK_BYTES] = {{0}};
    float w_[SOURCES] = {0.25f, 0.25f, 0.25f, 0.25f};
    // the cycle in force: its reported mask, K's raw mask (K_HOLD), the fold's bins, where it started and its period;
    // the previous cycle's start and period (its bins before this one's start are checked at this cycle's report)
    uint8_t mask_[MASK_BYTES] = {0};
    uint8_t raw_[MASK_BYTES] = {0};
    uint8_t foldMask_[MASK_BYTES] = {0};
    Check sig_, ref_;   // the signal's check and the fold's
    uint32_t last_ = 0, first_ = 0, evicted_ = 0, curFrame_ = 0, prevFrame_ = 0, cycles_ = 0, foldRefused_ = 0;
    uint32_t seq_ = 0;   // the record's sequence count: odd while onCycle runs
    int32_t curBackQ_ = 0, curPQ_ = 0, prevBackQ_ = 0, prevPQ_ = 0;
    float curP_ = 0.0f;
    int16_t curLen_ = 0, rawLen_ = 0, foldLen_ = 0, srcLen_ = 0;
    uint8_t lockOff_ = LOCK_OFF, variant_ = DEFAULT_VARIANT, lastEpochs_ = 0, lastSkipped_ = 0;
    bool prevPulse_ = false, haveFrame_ = false, haveEvicted_ = false, haveCur_ = false, havePrev_ = false;
};
