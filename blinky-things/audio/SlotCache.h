#pragma once
// 4b: the slot cache, rebuilt as a cache of S3's posteriors (docs/COUPLED_RHYTHM_PLAN_2026_12.md 5.3d; the plan's
// phase 4 "4b"; 5.3's "between sections" memory). A host switch first (mode(), a function-local static as
// S1Cycle::mode(): nothing on the chips sets it, so they run OFF and nothing here changes their state); a chip
// setting only if the host screen passes.
//
// What it is. S3 (RhythmSignals, plan 4.7) is the section memory: per bin of the tracker's cycle, Beta counts of kick
// events, built up with no forgetting and reset on events (a lock change across the family, 30 s of silence) or
// quartered on novelty. One set of counts holds one section. The cache keeps SLOTS earlier sections: S3's posterior p
// per bin (4 bits, (q + 1/2) / 16), the cycle its bins span and their count. IDyOM's short-term model is such a cache
// (Kuhn & De Mori's, kept for the whole piece: Pearce 2005); a bar-pointer tracker's pattern states are the same idea
// with the patterns learned offline, the one in force chosen by how well each predicts the observations (Krebs, Boeck &
// Widmer, ISMIR 2013; Holzapfel, Krebs & Srinivasamurthy, ISMIR 2014). Here the patterns are S3's own, learned online.
//
// The four rules (plan phase 4, 4b), as built:
//   1. No confidence boost on recall. Nothing reads the cache but S3 (a seed) and K_MEM (its fourth memory, MEM mode).
//      Q and S1 read S3's repPred, which scores S3 against the cycle's own kick events: a seed is evidence S3 predicts
//      with, never a confidence (plan 5.3: "stored memories contribute predictions, never confidence").
//   2. A recall seeds S3 at N0 = 2 cycles per bin: ADD (the primary, the 2026-12-09 what-if's better variant) adds
//      the slot's p as N0 pseudo-cycles to S3's counts; REPLACE (its pre-registered second variant) sets S3's counts
//      to them. MEM seeds nothing: K_MEM reads the recalled slot as a fourth memory C while it predicts better than S3.
//   3. A lock change. The 2026-12-09 what-if cleared every slot at S1's switches, and they emptied the cache 55 times
//      on the 18 reviews (11 on garage alone): S1 flips between two families there, and each return found nothing. A
//      slot here is keyed by the cycle its bins span instead and is read only in that cycle's x1/x2/x4 family (4%,
//      S3's remap rule), so a pattern is never read on another period, which is what the reset was for, and a family
//      the lock returns to finds its pattern. The literal rule is a host switch (clearOnSwitch(), a secondary row).
//   4. A save gate on Q: S3's posterior is saved only while the trust Q is at least SAVE_Q (0.5, the maps' decision
//      point, K_Q's Q_SOFT: they are fitted as P(the next cycle's kicks are predicted)) and S3 holds at least N0
//      cycles per bin, never on a cycle a seed was written (a seed isn't saved back).
//
// Recall, by prediction (Krebs 2013's and Holzapfel 2014's choice of pattern state, in place of today's B11 cosine on
// the bass-flux fold, which rarely opened on the reviews: Q reached the old gate on 12 of 18 tracks). At each cycle S3
// scores (kick events in it), every slot in the cycle's family and not the one S3 is saving into is scored on the same
// kept hits with S3's own information content (repPred's ic: a kept hit costs -log2 of the highest p within a bin, an
// uncovered bin -log2(1 - p)), against S3's own on those hits. A slot that predicted LEAD (2) scored cycles in a row
// strictly better than S3 is recalled (S3's novelty and S1's re-open read two cycles too); an unscored cycle ends every
// run. The finding of 2026-12-09 (plan 9): at the 9 label breaks S3 freezes rather than forgets, so after a break S3
// still predicts and no slot beats it: the cache does nothing there, as it should. It acts where S3 has lost the
// section: after a reset (a lock change, a silence over the freeze) and after another section was learned over it
// (A B A).
//
// Slots: SLOTS (2). Each save writes the active slot (S3's current section); S3's reset or novelty releases it, so the
// next save opens a slot: an empty one, else the one used least recently (with two, the one not used last). A recall
// makes its slot the one used last; under ADD and REPLACE it becomes the active slot (S3 continues that section). Two
// slots hold the section before and the section now, the A B A case; Holzapfel 2014's errata and Krebs et al. (EUSIPCO
// 2014) found more patterns pay only for genuinely different rhythm families. R6 decides the rest: 2 x 64 bins at 4 bits
// fit in RhythmSignals' 5 KB (S3's cycles longer than 64 bins, 2 s, are not saved: counted on the host).
//
// Must-fail mutants (PL_MUTANT 49-58, tests/unit/test_slot_cache.cpp; 0 in every real build): 49 a recall on one
// cycle's lead, 50 no save gate on Q, 51 a seed saved back, 52 a slot read off its family, 53 no release on S3's
// reset or novelty, 54 ADD writing REPLACE's counts, 55 the active slot compared, 56 MEM's C kept after S3 caught up,
// 57 the slot's bins mapped without the cycle's multiple, 58 a new slot evicting the one used last.
//
// C++11 (the nRF52840 core's gnu++11); no NaN (-Ofast): "none" is an index of -1 or an empty slot (nb 0).

#include <math.h>
#include <stdint.h>
#include <string.h>

#ifndef PL_MUTANT
#define PL_MUTANT 0
#endif

class SlotCache {
public:
    enum Mode : uint8_t { OFF = 0, ADD = 1, REPLACE = 2, MEM = 3, MODES = 4 };
    // What the last cycle call did (bits; the harness's --slot-dump and its invariants).
    enum : uint8_t { A_SAVE = 1, A_OPEN = 2, A_RECALL = 4, A_SEED = 8, A_RELEASE = 16, A_CLEAR = 32, A_LONG = 64 };

    static constexpr int SLOTS = 2;
    static constexpr int MAX_BINS = 64;     // S3 bins a slot holds (cycles up to 128 frames, 2 s)
    static constexpr int N0 = 2;            // a seed: N0 pseudo-cycles per bin (plan 4b)
    static constexpr int LEAD = 2;          // scored cycles in a row a slot must beat S3 on (S3's NOVELTY_CYCLES)
    static constexpr float SAVE_Q = 0.5f;   // the save gate on Q (PatternLockSignal::Q_SOFT, the maps' decision point)
    static constexpr float SAVE_N = 2.0f;   // ... and S3's mean cycles per bin (N0)
    static constexpr float TOL = 0.04f;     // the family tolerance (RhythmSignals::FAMILY_TOL, asserted there)
    static constexpr int LEVELS = 16;       // p in 4 bits

    // The host switches (function-local statics: the class's size is unchanged; the chips run OFF, no clear).
    static Mode& mode() {
        static Mode m = OFF;
        return m;
    }
    static bool& clearOnSwitch() {
        static bool c = false;
        return c;
    }

    struct Slot {
        uint8_t nib[MAX_BINS / 2];   // bin i's level at nib[i / 2], low nibble for even i
        uint16_t periodQ8;           // the cycle the bins span, frames in 1/256 (at most 128 frames: MAX_BINS)
        uint8_t nb;                  // 0: empty
        uint8_t lead;                // scored cycles in a row it beat S3
        float periodF() const { return (float)periodQ8 / 256.0f; }
    };

    // --- the levels ---
    static uint8_t level(float p) {
        int q = (int)(p * (float)LEVELS);
        if (q < 0) q = 0;
        if (q > LEVELS - 1) q = LEVELS - 1;
        return (uint8_t)q;
    }
    static float levelP(int q) { return ((float)q + 0.5f) / (float)LEVELS; }
    static int nibble(const Slot& s, int i) { return (s.nib[i >> 1] >> ((i & 1) * 4)) & 15; }
    static float slotP(const Slot& s, int i) { return levelP(nibble(s, i)); }

    // The multiple m (1, 2, 4, 1/2, 1/4) with cycle within TOL of m x slotPeriod (inclusive, cross-multiplied as
    // RhythmSignals::within), 0 for none: S3's remap rule, the slot's cycle in place of S3's old one.
    static float multiple(float cycle, float slotPeriod) {
        if (!(cycle > 0.0f && slotPeriod > 0.0f)) return 0.0f;
        const float ks[5] = {1.0f, 2.0f, 4.0f, 0.5f, 0.25f};
        for (int i = 0; i < 5; i++)
            if (fabsf(cycle - ks[i] * slotPeriod) <= TOL * ks[i] * slotPeriod) return ks[i];
        return 0.0f;
    }

    // The slot's p at S3's bin i of nb over a cycle m times the slot's (m: multiple(), never 0), by phase: m = 1, 2, 4,
    // the slot's bin at i m / nb of its cycle, rounded (S3 places an event at lround(phase x nb)); the slot k = 1/m (2,
    // 4) times the cycle, the mean of its bins at (i + r nb) / (k nb), r < k (S3's remap averages).
    static float mapP(const Slot& s, float m, int nb, int i) {
        const int64_t ns = s.nb, n = nb;
        if (m >= 1.0f) {
            const int64_t mi = PL_MUTANT == 57 ? 1 : (int64_t)(m + 0.5f);   // mutant 57: the multiple ignored
            return slotP(s, (int)(((2 * (int64_t)i * mi * ns + n) / (2 * n)) % ns));
        }
        const int64_t k = PL_MUTANT == 57 ? 1 : (int64_t)(1.0f / m + 0.5f);
        float sum = 0.0f;
        for (int64_t r = 0; r < k; r++) sum += slotP(s, (int)(((2 * ((int64_t)i + r * n) * ns + k * n) / (2 * k * n)) % ns));
        return sum / (float)k;
    }
    // The slot's multiple for S3's cycle (0: none: an empty slot, or off its family).
    static float slotMultiple(const Slot& s, float cycle) {
        if (s.nb == 0) return 0.0f;
        if (PL_MUTANT == 52) return 1.0f;   // mutant 52: read off its family
        return multiple(cycle, s.periodF());
    }
    // A slot read on S3's bins (the accessor ic() takes).
    struct Mapped {
        const Slot* s;
        float m;
        int nb;
        float operator()(int i) const { return mapP(*s, m, nb, i); }
    };

    // S3's information content of a cycle (RhythmSignals::scoreCycle's ic, the same terms) under p(i), nb bins: over
    // the nh heard bins, a kept hit costs -log2 of the highest p of its bin and its neighbours, a bin with no kept hit
    // within one bin -log2(1 - p). p in (0, 1): S3's posteriors and the slots' levels both are. P: any p(int) callable.
    template <class P>
    static float ic(const P& p, const bool* keepHit, int nh, int nb) {
        float s = 0.0f;
        for (int i = 0; i < nh; i++) {
            const int ip = (i + nb - 1) % nb, in = (i + 1) % nb;
            if (keepHit[i]) {
                float q = p(i);
                const float a = p(ip), b = p(in);
                if (a > q) q = a;
                if (b > q) q = b;
                s -= log2f(q);
            } else if (!keepHit[ip] && !keepHit[in]) {
                s -= log2f(1.0f - p(i));
            }
        }
        return s;
    }

    void reset() { *this = SlotCache(); }

    // --- the cycle protocol (RhythmSignals, at each cycle call; nothing runs while the mode is OFF) ---
    // The call begins: the action bits clear.
    void begin() {
        action_ = 0;
        seeded_ = compared_ = scored_ = false;
    }
    // S1 switched at this call (the host's literal rule 3): every slot clears.
    void lockChanged() {
        // cppcheck-suppress knownConditionTrueFalse ; a host switch: the harness sets it, the chips never do
        if (!clearOnSwitch()) return;
        bool any = false;
        for (int k = 0; k < SLOTS; k++) any = any || slots_[k].nb != 0;
        clear();
        if (any) action_ |= A_CLEAR;
    }
    // S3 reset or quartered its counts (a new section): the active slot is released, so S3's next save opens one.
    void release() {
        if (PL_MUTANT == 53) return;   // mutant 53: no release
        if (active_ >= 0) action_ |= A_RELEASE;
        active_ = -1;
    }

    // A cycle S3 scored (kick events in it), before it learns: s3p(i) S3's p per bin (nb), keepHit the cycle's kept
    // hits (nh heard bins), cycle S3's cycle (frames). Each slot's lead moves; a recall is chosen (for learning()) when a
    // slot reached LEAD, the lowest ic of those at this cycle (the first of equals). Under MEM the recall in force (C)
    // ends at the first cycle S3 ties or beats it. Returns the slot chosen or -1.
    template <class P>
    int compare(const P& s3p, const bool* keepHit, int nh, int nb, float cycle) {
        compared_ = true;
        pending_ = -1;
        const float icS3 = ic(s3p, keepHit, nh, nb);
        float best = 0.0f;
        for (int k = 0; k < SLOTS; k++) {
            Slot& s = slots_[k];
            const float m = slotMultiple(s, cycle);
            if ((k == active_ && PL_MUTANT != 55) || m == 0.0f) {   // mutant 55: the active slot compared
                s.lead = 0;
                continue;
            }
            const Mapped mp = {&s, m, nb};
            const float icK = ic(mp, keepHit, nh, nb);
            s.lead = icK < icS3 ? (uint8_t)(s.lead < 255 ? s.lead + 1 : 255) : 0;
#if defined(BLINKY_HOST_HARNESS) || defined(BLINKY_RS_UNIT_TEST)
            if (compareHook) compareHook(k, icK, icS3);
#endif
            if (s.lead >= (PL_MUTANT == 49 ? 1 : LEAD) && (pending_ < 0 || icK < best)) {   // mutant 49: one cycle
                pending_ = (int8_t)k;
                best = icK;
            }
        }
        if (mode() == MEM) {
            // the recall in force while its slot keeps beating S3 (mutant 56: kept after S3 caught up)
            if (recalled_ >= 0 && slots_[recalled_].lead == 0 && PL_MUTANT != 56) recalled_ = -1;
            if (pending_ >= 0 && pending_ != recalled_) {
                recalled_ = pending_;
                mru_ = (uint8_t)pending_;
                action_ |= A_RECALL;
            }
        }
        return pending_;
    }

    // S3 is about to learn the cycle (after its novelty quarter): under ADD and REPLACE the chosen recall seeds S3's Q8
    // counts (alpha, beta over nb bins of `cycle` frames) with N0 pseudo-cycles of the slot's p per bin, added (ADD) or
    // in place of the counts (REPLACE), with S3's count ceiling (halving, as its learning). The slot becomes the active
    // one and the one used last; every lead restarts. Returns whether it seeded.
    bool learning(uint16_t* alpha, uint16_t* beta, int nb, float cycle, uint32_t ceilQ8) {
        scored_ = true;
        if ((mode() != ADD && mode() != REPLACE) || pending_ < 0) return false;
        const Slot& s = slots_[pending_];
        const float m = slotMultiple(s, cycle);
        if (m == 0.0f) return false;   // unreachable: compare() read it on this cycle
        const bool replace = mode() == REPLACE || PL_MUTANT == 54;   // mutant 54: ADD writes REPLACE's counts
        for (int i = 0; i < nb; i++) {
            const uint32_t a = (uint32_t)lroundf((float)(N0 * 256) * mapP(s, m, nb, i));
            const uint32_t b = (uint32_t)(N0 * 256) - a;
            uint32_t na = replace ? a : alpha[i] + a, nbt = replace ? b : beta[i] + b;
            while (na + nbt > ceilQ8) { na /= 2; nbt /= 2; }
            alpha[i] = (uint16_t)na;
            beta[i] = (uint16_t)nbt;
        }
        active_ = pending_;
        recalled_ = pending_;
        mru_ = (uint8_t)pending_;
        for (int k = 0; k < SLOTS; k++) slots_[k].lead = 0;
        seeded_ = PL_MUTANT != 51;   // mutant 51: a seed saved back
        action_ |= A_RECALL | A_SEED;
        pending_ = -1;
        return true;
    }

    // The call ends: hasQ, q the trust at the report; s3p(i) S3's p per bin after it learned (nb bins of `cycle`
    // frames), repN S3's mean cycles per bin. A call S3 didn't compare at ends every lead (and MEM's recall in force).
    // The save gate (rule 4), on a call S3 learned at, writes S3's posterior into the active slot, opening one when
    // there is none.
    template <class P>
    void end(bool hasQ, float q, const P& s3p, int nb, float cycle, float repN) {
        if (!compared_) {
            for (int k = 0; k < SLOTS; k++) slots_[k].lead = 0;
            if (mode() == MEM) recalled_ = -1;
        }
        if (mode() != MEM && !(action_ & A_SEED)) recalled_ = -1;   // ADD, REPLACE: the seed's call only
        pending_ = -1;
        if (!scored_ || seeded_) return;
        if (!(PL_MUTANT == 50 || (hasQ && q >= SAVE_Q)) || !(repN >= SAVE_N)) return;   // mutant 50: no Q gate
        if (nb > MAX_BINS || !(cycle < 255.0f)) {   // the second never with S3's 2-frame bins (asserted below)
            action_ |= A_LONG;
            return;
        }
        if (active_ < 0) {
            int k = -1;
            for (int j = 0; j < SLOTS && k < 0; j++)
                if (slots_[j].nb == 0 && j != recalled_) k = j;
            // else the one used least recently (mutant 58: the one used last), never MEM's recall in force
            if (k < 0) k = PL_MUTANT == 58 ? mru_ : (mru_ + 1) % SLOTS;
            if (k == recalled_ && PL_MUTANT != 58) k = (k + 1) % SLOTS;
            active_ = (int8_t)k;
            action_ |= A_OPEN;
        }
        Slot& s = slots_[active_];
        memset(s.nib, 0, sizeof s.nib);
        for (int i = 0; i < nb; i++) s.nib[i >> 1] = (uint8_t)(s.nib[i >> 1] | (level(s3p(i)) << ((i & 1) * 4)));
        s.nb = (uint8_t)nb;
        s.periodQ8 = (uint16_t)lroundf(cycle * 256.0f);   // cycle < 255 frames (above)
        s.lead = 0;
        mru_ = (uint8_t)active_;
        action_ |= A_SAVE;
    }

    // --- outputs (the harness, the tests; K_MEM's fourth memory) ---
    const Slot& slot(int k) const { return slots_[k]; }
    int active() const { return active_; }
    // ADD, REPLACE: the slot seeded at the last call (-1: none); MEM: the recall in force (K_MEM's C).
    int recalled() const { return recalled_; }
    int usedLast() const { return mru_; }
    uint8_t action() const { return action_; }
    bool compared() const { return compared_; }
    bool scored() const { return scored_; }
#if defined(BLINKY_HOST_HARNESS) || defined(BLINKY_RS_UNIT_TEST)
    // Host only (the harness's --slot-dump and invariants): each slot scored at a comparison, its ic and S3's (static:
    // the state's size is the chip's).
    static inline void (*compareHook)(int slot, float icSlot, float icS3) = nullptr;
#endif

private:
    void clear() {
        for (int k = 0; k < SLOTS; k++) {
            memset(slots_[k].nib, 0, sizeof slots_[k].nib);
            slots_[k].periodQ8 = 0;
            slots_[k].nb = 0;
            slots_[k].lead = 0;
        }
        active_ = recalled_ = pending_ = -1;
        mru_ = 0;
    }

    Slot slots_[SLOTS] = {};
    int8_t active_ = -1, recalled_ = -1, pending_ = -1;
    uint8_t mru_ = 0, action_ = 0;
    bool seeded_ = false, compared_ = false, scored_ = false;
};
static_assert(SlotCache::SLOTS == 2, "the eviction (the slot not used last) assumes two slots");
static_assert(SlotCache::MAX_BINS % 2 == 0, "two bins a byte");
// S3's bins span about 2 frames (RhythmSignals::nBins: 4 ceil(P / 8); its remaps keep the width within 4%), so a cycle
// of at most MAX_BINS bins is under about 2.1 MAX_BINS frames, within periodQ8's 256.
static_assert(2 * SlotCache::MAX_BINS + 8 < 256, "a slot's cycle fits periodQ8");
