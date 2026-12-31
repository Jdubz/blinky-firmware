#pragma once
// The hit nudge (docs/HIT_NUDGE_DESIGN_2026_12.md): a small network's chance of a drum at each 16th place of the pattern
// lock's coming cycle, and what it makes of the lock's predictions. ESP32-S3 only. It corrects the next hit the device
// announces (nextHit(), the stream's "pln"), each place from the frame it is computed in; until then, and at a place already
// past, the lock's own prediction stands. The lock goes on judging its own predictions: a corrected one is never its evidence, so
// the lock, the vote and the hits are the same with and without it.
//
// The training rows (tests/tracker/nudge_rows.h) and the simulation (nudge_apply.h) use its geometry, search and
// rule (HitNudgeRule.h), so what was trained and what was tested is what runs. The inputs' order is the trainer's (blinky_time
// ml-training/nudge_train.py features()); nudge_parity.cpp holds the two together: the chip's chances against the
// trainer's scores on the same places.
//
//   places    the cycle's period halved until it is 6 to 12 frames (96 to 192 ms): a 16th of the bar at any of the
//             tracker's octaves. 16 places are a bar.
//   heard     per place, for each of the 8 bars before: the likeliest scored candidate within half a place. Its hit score,
//             how far off the place it was, its share of low energy, its flux against the track's own. A bar that began
//             before the first frame is not known (p = -1), which isn't silence (0).
//   inputs    the cycle's and the lock's state, the place's own history, and the lock's estimate and hit scores at the
//             4 places either side. What isn't known is 0 with a flag beside it.
//   the say   Say (HitNudgeRule.h): a weighted average of the lock's and the network's opinions.
//   announced a copy of the lock's predicted bins: a place the say drops loses its bins, one it adds gets the bin nearest
//             to where its hits were heard (Announced). Beyond the cycle the same bins are read a period later, as the lock's are.
//
// Cost: one place is about 29,000 multiplications, so step() does one place a frame, after the frame's own work. Most of its
// time went into reading the weights: from flash as floats 5.2 ms, more than the cache holds, every place anew. In 16 bits
// from the external RAM (load()) it is 1.9 ms (measured on the chip, 2026-12-30), with the same decisions. A place
// is at least 6 frames long, so each is done before it is due, except the first (the cycle has begun when it is reported).
// Only what was decided by the cycle's report is read, whichever frame a place is computed in.
//
// Must-fail mutants (HN_MUTANT; 0 in every real build): 1 a candidate used before it was decided, 4 bars of 8 places,
// 5 an unknown bar read as silence, 7 the estimate's last bins not wrapped to the first place, 20 the places either side
// swapped, 21 a neighbour outside the cycle read as heard silence, 22 the hidden layers without their ReLU, 23 the lock's evidence ignored,
// 24 every row at the first one's scale, 25 a dropped place keeps its bins, 26 an added bin at the place itself, 27 the next
// cycle starts with the last one's bins, 28 a cycle without a pattern can't be added to.

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "../types/BlinkyAssert.h"
#include "HitNudgeRule.h"
#include "PatternLockSignal.h"

namespace hitnudge {

// The cycle, as the lock reports it.
struct Cycle {
    uint32_t cycle = 0, frame = 0;       // the lock's cycle number and report frame
    double start = 0.0, period = 0.0;    // frames
    bool locked = false;
    float evidence = 0.0f;
    int hits = 0, checked = 0;           // of the last 16 predictions
    bool have[SIGNALS] = {false};
    float signal[SIGNALS] = {0.0f};
    const float* estimate = nullptr;     // read during begin() only; nb 0: the cycle had none
    int nb = 0;
    double bar = 0.0;                    // the estimate's circle, frames
};

// The predicted bins of the cycle in force, as announced. Used by the chip and by the study of its run (tests/tracker/nudge_chip.h).
struct Announced {
    uint8_t mask[PatternLockSignal::MASK_BYTES] = {0};
    int len = 0;
    uint32_t frame = 0;
    int32_t backQ = 0, pQ = 0;

    // The lock's own. A cycle without a pattern has one bin, unset: it gets a bin a frame, as any other, to add to.
    void start(const PatternLockSignal::Record& r) {
        frame = r.frame, backQ = r.backQ, pQ = r.pQ;
        len = r.len;
        if (HN_MUTANT != 27) memcpy(mask, r.mask, sizeof mask);
        if (len < 3 && HN_MUTANT != 28) {
            memset(mask, 0, sizeof mask);
            len = r.pQ / PatternLockSignal::Q;
            if (len > PatternLockSignal::MAX_BINS) len = PatternLockSignal::MAX_BINS;
        }
    }
    static int placeOf(int bin, int len, int places) { return static_cast<int>(lround(static_cast<double>(bin) / len * places)) % places; }
    // The say at place j of n, each `width` frames; own: the lock predicted it; offset: frames from the place.
    void correct(int j, int n, double width, bool own, bool say, double offset) {
        if (own == say || len < 3) return;
        if (!say) {
            if (HN_MUTANT == 25) return;
            for (int b = 0; b < len; b++)
                if (placeOf(b, len, n) == j) mask[b >> 3] = static_cast<uint8_t>(mask[b >> 3] & ~(1u << (b & 7)));
            return;
        }
        const double at = j * width + (HN_MUTANT == 26 ? 0.0 : offset);
        const int b = static_cast<int>((lround(at * PatternLockSignal::Q / pQ * len) + len) % len);
        mask[b >> 3] = static_cast<uint8_t>(mask[b >> 3] | (1u << (b & 7)));
    }
    bool next(uint32_t now, float& frames) const { return PatternLockSignal::nextOf(mask, len, frame, backQ, pQ, now, frames); }
};

// Model: IN, HIDDEN, mean(), spread(), w1(), w1Scale(), b1(), w2(), w2Scale(), b2(), w3(), b3() (row-major: outputs x
// inputs; w1 and w2 in 16 bits, a scale a row) and say().
template <class Model>
class HitNudgeT {
    friend struct HitNudgeTest;

public:
    static constexpr int PLACES = 32;   // a period of up to 384 frames: over the tracker's longest cycle (264)
    // The scored candidates kept. 8 bars of at most 192 frames, a cycle and a place are 1812 frames; the most heard in any
    // 1088 frames of the 18 reviews' recordings is 163 (PatternLockSignal::CANDS).
    static constexpr int CANDS = 320;
    static_assert(Model::IN == INPUTS, "the network was trained on other inputs");
    static constexpr size_t WEIGHTS = static_cast<size_t>(Model::HIDDEN) * (INPUTS + Model::HIDDEN);   // of w1 and w2

    // Before the first step: `room` for WEIGHTS values, where w1 and w2 are read from.
    void load(int16_t* room) {
        BLINKY_ASSERT(room, "HitNudge: no memory for the weights");
        if (!room) return;
        memcpy(room, Model::w1(), static_cast<size_t>(Model::HIDDEN) * INPUTS * sizeof *room);
        memcpy(room + Model::HIDDEN * INPUTS, Model::w2(), static_cast<size_t>(Model::HIDDEN) * Model::HIDDEN * sizeof *room);
        weights_ = room;
    }

    // One cycle's answer: places done (all of them unless the next cycle came first), each one's chance in 1 / 65535, where
    // an added prediction would go (1/16 frame from the place), and whether the place is predicted, all told.
    struct Report {
        uint32_t cycle = 0, frame = 0, stepUs = 0;   // stepUs: the longest place, us
        int32_t startQ = 0, widthQ = 0;              // Q16 frames: the start from the report frame, a place
        uint16_t evidence = 0;                       // 1/8192 nat
        uint8_t places = 0, done = 0;
        uint16_t chance[PLACES] = {0};
        int8_t offset[PLACES] = {0};
        uint32_t own = 0, say = 0;                   // bit j: the lock's own answer at place j; with the network's say
    };

    // A candidate the snare score decided and scored, in frame order.
    void onCandidate(uint32_t frame, float p, float low, float strength) {
        if (n_ == CANDS) {
            head_ = static_cast<uint16_t>((head_ + 1) % CANDS);
            n_--;
            if (known_ > 0) known_--;
        }
        Candidate& c = cand_[(head_ + n_) % CANDS];
        c.frame = frame, c.p = p, c.low = low, c.strength = strength;
        n_++;
    }

    // A cycle was reported: rec is the lock's record of it, c the rest of what the network reads.
    void begin(const Cycle& c, const PatternLockSignal::Record& rec) {
        change([&] { said_.start(rec); });
        if (active_) publish();   // the next cycle came first (a tempo jump): what was done of the last one
        active_ = false;
        const double w = placeWidth(c.period);
        const int n = w > 0.0 ? static_cast<int>(lround(c.period / w)) : 0;
        const bool changed = cycles_ > 0 && fabs(c.period / lastPeriod_ - 1.0) > 0.04;
        steady_ = changed ? 0 : steady_ + (cycles_ > 0 ? 1 : 0);
        cycles_++;
        lastPeriod_ = c.period;
        BLINKY_ASSERT_ONCE(n > 0 && n <= PLACES, "HitNudge: a cycle without places, or with too many");
        if (n <= 0 || n > PLACES) return;
        start_ = c.start;
        width_ = w;
        n_places_ = n;
        known_ = HN_MUTANT == 1 ? CANDS : n_;
        for (int j = 0; j < n; j++) est_[j] = estimateAt(c.estimate, c.nb, c.bar, j * w, w);
        own_ = 0;
        for (int b = 0; b < rec.len; b++)
            if ((rec.mask[b >> 3] >> (b & 7)) & 1) own_ |= 1u << Announced::placeOf(b, rec.len, n);
        // the inputs that are the cycle's
        int i = 0;
        const float head[9] = {c.locked ? 1.0f : 0.0f, changed ? 1.0f : 0.0f, static_cast<float>(steady_), c.evidence,
                               static_cast<float>(c.hits), static_cast<float>(c.checked), static_cast<float>(w),
                               static_cast<float>(c.period), static_cast<float>(n)};
        for (float v : head) x_[i++] = v;
        for (int s = 0; s < SIGNALS; s++) {
            x_[i++] = c.have[s] ? 1.0f : 0.0f;
            x_[i++] = c.have[s] ? c.signal[s] : 0.0f;
        }
        evidence_ = c.evidence;
        work_ = Report();
        work_.cycle = c.cycle;
        work_.frame = c.frame;
        work_.startQ = static_cast<int32_t>(lround((c.start - static_cast<double>(c.frame)) * 65536.0));
        work_.widthQ = static_cast<int32_t>(lround(w * 65536.0));
        work_.evidence = static_cast<uint16_t>(lroundf(c.evidence * 8192.0f));
        work_.places = static_cast<uint8_t>(n);
        work_.own = own_;
        for (int j = 0; j < NEAR && j < n; j++) hear(j);   // the places after the first; step() hears one more each time
        active_ = true;
    }

    bool active() const { return active_; }

    // One place of the cycle in hand. The caller times it: took() after each.
    void step() {
        BLINKY_ASSERT_ONCE(weights_, "HitNudge: a step before load()");
        if (!weights_) active_ = false;   // no report, so nothing waits for one
        if (!active_) return;
        const int j = work_.done;
        if (j + NEAR < n_places_) hear(j + NEAR);
        inputs(j);
        const float z = forward();
        const double chance = 1.0 / (1.0 + exp(-static_cast<double>(z)));
        BLINKY_ASSERT_ONCE(chance >= 0.0 && chance <= 1.0, "HitNudge: the network's chance is not a chance");
        chance_[j] = static_cast<float>(chance);
        work_.chance[j] = static_cast<uint16_t>(lround(chance * 65535.0));
        work_.offset[j] = static_cast<int8_t>(lround(offsetOf(heard_[j % KEEP], BACK) * 16.0));   // within half a place: 6 frames
        const bool own = (own_ >> j) & 1u, say = Model::say().predicts(own, chance, evidence_);
        if (say) work_.say |= 1u << j;
        // the offset as reported (1/16 frame), so a study of the report has the chip's bin
        if (own != say) change([&] { said_.correct(j, n_places_, width_, own, say, work_.offset[j] / 16.0); });
        work_.done++;
    }
    void took(uint32_t us) {
        if (us > work_.stepUs) work_.stepUs = us;
        if (active_ && work_.done == n_places_) {
            publish();
            active_ = false;
        }
    }

    // The last cycle finished, as one consistent copy: false before the first, or while it is being replaced (the ESP32-S3's
    // stream runs on the other core; the caller tries again on its next line). PatternLockSignal::record()'s sequence count.
    bool report(Report& r) const {
        for (int attempt = 0; attempt < 3; attempt++) {
            const uint32_t s0 = __atomic_load_n(&seq_, __ATOMIC_ACQUIRE);
            if (s0 & 1u) continue;
            if (s0 == 0) return false;
            memcpy(static_cast<void*>(&r), &done_, sizeof r);
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            if (__atomic_load_n(&seq_, __ATOMIC_RELAXED) == s0) return true;
        }
        return false;
    }
    // Frames from the end of `frame` to the next hit announced, as PatternLockSignal::nextHit. False with none, or while the
    // bins are being changed (the stream runs on the other core): the lock's live() says the same then.
    bool nextHit(uint32_t frame, float& frames) const {
        for (int attempt = 0; attempt < 3; attempt++) {
            const uint32_t s0 = __atomic_load_n(&saidSeq_, __ATOMIC_ACQUIRE);
            if (s0 & 1u) continue;
            Announced a;
            memcpy(static_cast<void*>(&a), &said_, sizeof a);
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            if (__atomic_load_n(&saidSeq_, __ATOMIC_RELAXED) == s0) return a.next(frame, frames);
        }
        return false;
    }
#ifdef BLINKY_HOST_HARNESS
    static inline void (*doneHook)(const Report& r, const float* chance) = nullptr;   // each report, its chances unrounded
#endif

    // [cycle, frame, startQ, widthQ, evidence, places, done, own, say, "chances", "offsets", us]: the chances 4 hex digits
    // each, the offsets 2 (two's complement). Integers only.
    template <class Out>
    static void write(const Report& r, Out& out) {
        out.put('[');
        const int64_t v[9] = {r.cycle, r.frame, r.startQ, r.widthQ, r.evidence, r.places, r.done, r.own, r.say};
        for (int64_t x : v) {
            putInt(out, x);
            out.put(',');
        }
        out.put('"');
        for (int j = 0; j < r.done; j++)
            for (int s = 12; s >= 0; s -= 4) out.put(hex((r.chance[j] >> s) & 15));
        out.put('"');
        out.put(',');
        out.put('"');
        for (int j = 0; j < r.done; j++) {
            const uint8_t o = static_cast<uint8_t>(r.offset[j]);
            out.put(hex(o >> 4));
            out.put(hex(o & 15));
        }
        out.put('"');
        out.put(',');
        putInt(out, r.stepUs);
        out.put(']');
    }

private:
    static constexpr int KEEP = 2 * NEAR + 1;

    static char hex(int v) { return "0123456789abcdef"[v]; }
    template <class Out>
    static void putInt(Out& out, int64_t v) {
        if (v < 0) {
            out.put('-');
            v = -v;
        }
        char b[20];
        int n = 0;
        do b[n++] = static_cast<char>('0' + v % 10);
        while ((v /= 10) > 0);
        while (n > 0) out.put(b[--n]);
    }

    // What was heard at place j in the bars before, among the candidates known at the report.
    void hear(int j) {
        const auto get = [this](int i) -> const Candidate& { return cand_[(head_ + i) % CANDS]; };
        const int n = known_ < n_ ? known_ : n_;
        for (int k = 1; k <= BACK; k++) heard_[j % KEEP][k - 1] = heardAt(start_ + j * width_ - k * barFrames(width_), width_, n, get);
    }

    void inputs(int j) {
        int i = 9 + 2 * SIGNALS;
        x_[i++] = (own_ >> j) & 1u ? 1.0f : 0.0f;
        for (const Heard& h : heard_[j % KEEP]) {
            x_[i++] = h.offset;
            x_[i++] = h.low;
            x_[i++] = h.strength;
        }
        for (int by = -NEAR; by <= NEAR; by++) {
            const int at = HN_MUTANT == 20 ? j - by : j + by;
            const bool there = at >= 0 && at < n_places_;
            known(i, there ? est_[at] : (HN_MUTANT == 21 ? 0.0f : -1.0f));
            for (int k = 0; k < BACK; k++) known(i, there ? heard_[at % KEEP][k].p : (HN_MUTANT == 21 ? 0.0f : -1.0f));
        }
        BLINKY_ASSERT_ONCE(i == INPUTS, "HitNudge: the inputs don't fill the network's");
    }
    void known(int& i, float v) {
        x_[i++] = v >= 0.0f ? 1.0f : 0.0f;
        x_[i++] = v >= 0.0f ? v : 0.0f;
    }

    template <class W>
    static float dot(const W* a, const float* b, int n) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            s0 += static_cast<float>(a[i]) * b[i];
            s1 += static_cast<float>(a[i + 1]) * b[i + 1];
            s2 += static_cast<float>(a[i + 2]) * b[i + 2];
            s3 += static_cast<float>(a[i + 3]) * b[i + 3];
        }
        for (; i < n; i++) s0 += static_cast<float>(a[i]) * b[i];
        return (s0 + s1) + (s2 + s3);
    }
    static void layer(const int16_t* w, const float* scale, const float* bias, const float* in, int n, float* out) {
        for (int h = 0; h < Model::HIDDEN; h++) out[h] = relu(dot(w + h * n, in, n) * scale[HN_MUTANT == 24 ? 0 : h] + bias[h]);
    }
    static float relu(float v) { return v > 0.0f || HN_MUTANT == 22 ? v : 0.0f; }
    float forward() {
        constexpr int H = Model::HIDDEN;
        for (int i = 0; i < INPUTS; i++) z_[i] = (x_[i] - Model::mean()[i]) / Model::spread()[i];
        layer(weights_, Model::w1Scale(), Model::b1(), z_, INPUTS, h1_);
        layer(weights_ + H * INPUTS, Model::w2Scale(), Model::b2(), h1_, H, h2_);
        return dot(Model::w3(), h2_, H) + Model::b3()[0];
    }

    template <class Do>
    void change(Do what) {   // of the announced bins, odd while it runs
        __atomic_store_n(&saidSeq_, saidSeq_ + 1u, __ATOMIC_RELAXED);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        what();
        __atomic_store_n(&saidSeq_, saidSeq_ + 1u, __ATOMIC_RELEASE);
    }
    void publish() {
        __atomic_store_n(&seq_, seq_ + 1u, __ATOMIC_RELAXED);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        done_ = work_;
        __atomic_store_n(&seq_, seq_ + 1u, __ATOMIC_RELEASE);
#ifdef BLINKY_HOST_HARNESS
        if (doneHook) doneHook(done_, chance_);
#endif
    }

    Candidate cand_[CANDS];
    const int16_t* weights_ = nullptr;   // w1, then w2
    uint16_t head_ = 0;
    int n_ = 0, known_ = 0;       // candidates kept; those of them known at the report
    double start_ = 0.0, width_ = 0.0, lastPeriod_ = 0.0;
    int n_places_ = 0, steady_ = 0;
    uint32_t cycles_ = 0, own_ = 0;
    float evidence_ = 0.0f;
    bool active_ = false;
    float est_[PLACES] = {0.0f}, chance_[PLACES] = {0.0f};
    Heard heard_[KEEP][BACK];
    float x_[INPUTS] = {0.0f}, z_[INPUTS] = {0.0f}, h1_[Model::HIDDEN] = {0.0f}, h2_[Model::HIDDEN] = {0.0f};
    Report work_, done_;
    Announced said_;
    uint32_t seq_ = 0, saidSeq_ = 0;
};

}  // namespace hitnudge
