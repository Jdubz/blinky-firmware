#pragma once
// The drum events the un-biased pickers find: kicks, the kicks the kick evidence rejected afterwards, high-band events and
// the snare score's snares, one bit a frame each, for the last SPAN frames (17.4 s). One log, written by RhythmSignals and
// read by everything that looks back over events: the tempo votes (S1, S2), the kick memory (S3) and the pattern lock.
// The scored onset candidates are a separate list (HitHistory.h): each has a score, and is not one of these events.
//
// 556 B. C++11; no NaN (nothing here is a float).
//
// Must-fail mutants (DE_MUTANT; tests/unit/test_drum_events.cpp; 0 in every real build): 1 old bits not cleared, 2 a jump
// past SPAN not cleared, 3 a rejected kick still kept, 4 a skip a byte too far, 5 an event outside the span taken, 6 the
// wrap off by a byte.

#include <stdint.h>
#include <string.h>

#ifndef DE_MUTANT
#define DE_MUTANT 0
#endif

class DrumEvents {
public:
    // The furthest read is the pattern lock's: its fold's reach (792 frames), a cycle's back (< 264) and a few frames.
    static constexpr int SPAN = 1088;
    static_assert(SPAN % 8 == 0, "the ring wraps at a byte");
    static constexpr int32_t NONE = INT32_MAX;
    // HIGH_BAND: Arduino.h defines HIGH as a macro.
    enum Kind : uint8_t { KICK = 0, REJECTED, HIGH_BAND, SNARE, KINDS };
    // What a reader asks for: every kick event, those the kick evidence didn't reject (so far), or kicks and high-band
    // events together (one a frame).
    enum Want : uint8_t { KICKS = 0, KEPT_KICKS, KICKS_AND_HIGHS };

    // Every frame, before its events: the log moves to `frame` (frames it skips are empty).
    void onFrame(uint32_t frame) {
        if (!have_) {
            have_ = true;
            last_ = first_ = frame;
            return;
        }
        if ((int32_t)(frame - last_) <= 0) return;
        if (frame - last_ >= (uint32_t)SPAN) {
            if (DE_MUTANT != 2) memset(bits_, 0, sizeof bits_);
        } else {
            for (uint32_t n = frame - last_; n > 0; n--) {
                head_ = head_ + 1 == SPAN ? 0 : head_ + 1;
                if (DE_MUTANT == 1) continue;
                for (int k = 0; k < KINDS; k++) bits_[k][head_ >> 3] &= (uint8_t)~(1u << (head_ & 7));
            }
        }
        last_ = frame;
    }
    // An event at `frame`, at most the newest frame and within SPAN of it.
    void add(Kind k, uint32_t frame) {
        const uint32_t age = last_ - frame;   // past SPAN too for a frame not heard yet
        if (!have_ || (age >= (uint32_t)SPAN && DE_MUTANT != 5)) return;
        const int i = slotOf((int32_t)(age % SPAN));
        bits_[k][i >> 3] |= (uint8_t)(1u << (i & 7));
    }

    bool heard() const { return have_; }
    uint32_t last() const { return last_; }     // the newest frame
    uint32_t first() const { return first_; }   // the first frame ever heard

    // The log read relative to a frame `from`: frame from + rel is held for rel in [minRel, maxRel].
    struct Reader {
        const DrumEvents* o;
        int32_t minRel, maxRel;
        Reader(const DrumEvents& d, uint32_t from) : o(&d) {
            maxRel = d.have_ ? (int32_t)(d.last_ - from) : -1;
            minRel = d.have_ ? maxRel - (SPAN - 1) : 0;
        }
        bool has(Kind k, int32_t rel) const {
            if (rel < minRel || rel > maxRel) return false;
            const int32_t i = slot(rel);
            return (o->bits_[k][i >> 3] >> (i & 7)) & 1u;
        }
        bool kept(int32_t rel) const { return has(KICK, rel) && (DE_MUTANT == 3 || !has(REJECTED, rel)); }
        // The first event of `w` in [rel, last], or NONE: a byte of the log at a time.
        int32_t next(Want w, int32_t rel, int32_t last) const {
            if (rel < minRel) rel = minRel;
            if (last > maxRel) last = maxRel;
            while (rel <= last) {
                const int32_t i = slot(rel);
                uint32_t b = (uint32_t)o->byteOf(w, i >> 3) >> (i & 7);
                if (!b) {
                    rel += 8 - (i & 7) + (DE_MUTANT == 4 ? 8 : 0);
                    continue;
                }
                while (!(b & 1u)) { b >>= 1; rel++; }
                return rel <= last ? rel : NONE;   // past last, the byte's other bits may be the log's oldest frames
            }
            return NONE;
        }
        int32_t slot(int32_t rel) const { return o->slotOf(maxRel - rel); }
    };

private:
    // The slot of the frame `age` (less than SPAN) before the newest. From the newest frame's own slot, not the frame's
    // number, so the 32-bit clock's wrap moves nothing.
    int slotOf(int32_t age) const {
        const int i = head_ - age;
        return i < 0 ? i + SPAN - (DE_MUTANT == 6 && i + SPAN >= 8 ? 8 : 0) : i;
    }
    uint8_t byteOf(Want w, int i) const {
        if (w == KEPT_KICKS) return (uint8_t)(bits_[KICK][i] & (DE_MUTANT == 3 ? 0xFF : ~bits_[REJECTED][i]));
        return w == KICKS ? bits_[KICK][i] : (uint8_t)(bits_[KICK][i] | bits_[HIGH_BAND][i]);
    }

    uint8_t bits_[KINDS][SPAN / 8] = {{0}};
    uint32_t last_ = 0, first_ = 0;
    int16_t head_ = 0;   // the newest frame's slot
    bool have_ = false;
};
