/**
 * 4b's slot cache unit tests (blinky-things/audio/SlotCache.h; docs/COUPLED_RHYTHM_PLAN_2026_12.md 5.3d), native C++
 * at -O1 and -Ofast. Known answers from each case's construction:
 *
 *   1. The levels: p in 4 bits, (q + 1/2) / 16, clamped at both ends.
 *   2. The family: a cycle within 4% (inclusive) of 1, 2, 4, 1/2 or 1/4 times the slot's, never 3 or another ratio.
 *   3. The mapping by phase: a slot read on a cycle 2 and 4 times its own tiles; on one 1/2 its own averages pairs of
 *      bins; on its own cycle with other bins (S3 within the family: 16 bins at 32 frames read on 20 at 33) bin i reads
 *      lround(i ns / nb).
 *   4. The information content: S3's repPred terms (a kept hit -log2 of the best p within a bin, an uncovered bin
 *      -log2(1 - p)), by hand, and against RhythmSignals' own repPred on a run (ic under S3's p is S3's ic).
 *   5. The save gate (rule 4): Q at least 0.5 (exactly 0.5 saves; no Q never), S3's mean cycles per bin at least 2, a
 *      call S3 learned at; cycles over 64 bins are counted, not saved; the slot holds S3's levels, bins and cycle.
 *   6. The recall: a slot in the family that beat S3 strictly on two scored cycles in a row is recalled at the second
 *      (one isn't enough, a tie breaks the run, an unscored call between breaks it); ADD adds N0 = 2 pseudo-cycles of
 *      its p to S3's counts, REPLACE sets them, both under S3's ceiling (by hand); the slot becomes the active one; a
 *      seed is never saved back on its own call.
 *   7. The family read: a slot on a 32-frame cycle is never read on 48 (x1.5), and is on 64 (x2, tiled).
 *   8. Release and eviction: S3's reset or novelty releases the active slot, so the next save opens the empty one, and
 *      with both full the one used least recently; MEM's recall in force is never the one evicted.
 *   9. The active slot is never compared (it is S3's own section).
 *  10. MEM: the recall is K_MEM's C while its slot beats S3, ended by the first cycle S3 ties or beats it and by an
 *      unscored call; nothing seeds S3's counts.
 *  11. Rule 3's literal variant (clearOnSwitch) clears every slot at a lock change, and only then.
 *  12. End to end through RhythmSignals, a section A, a section B, 35 s of silence (S3 resets) and A again: the cache
 *      saves A and B in two slots (B's novelty released A's), recalls A on the second scored cycle back and seeds it
 *      (ADD), so S3's repPred after the seed is above the same run's with the cache off; up to the seed's own report
 *      every output equals the off run's (L3: the seed comes after S3 scored the cycle, and nothing else moves). Off,
 *      nothing acts and every slot stays empty. MEM: no seed (repPred the off run's at every report) and K_MEM reads
 *      the recall as its fourth memory.
 *
 * Must-fail mutants: SlotCache.h's PL_MUTANT 49-58 (a recall on one cycle's lead, no Q gate, a seed saved back, a slot
 * read off its family, no release, ADD writing REPLACE's counts, the active slot compared, MEM's C kept after S3
 * caught up, the multiple ignored in the mapping, the eviction of the slot used last). CI builds this file once per
 * mutant and requires a failure (pr-validation.yml, "4b slot cache unit tests").
 *
 *   g++ -std=c++17 -O1 -I blinky-things tests/unit/test_slot_cache.cpp -o build/test_slot_cache
 */
#ifndef ARDUINO_ARCH_NRF52
#define ARDUINO_ARCH_NRF52 1   // hal/Platform.h: RhythmSignals owns the snare score; the host builds the nRF52840's
#endif
#define BLINKY_RS_UNIT_TEST 1   // SlotCache::compareHook

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "audio/RhythmSignals.h"
#include "audio/SlotCache.h"

static int failures = 0;
#define CHECK(cond, ...)                                    \
    do {                                                    \
        if (!(cond)) {                                      \
            failures++;                                     \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                       \
            std::printf("\n");                              \
        }                                                   \
    } while (0)

typedef SlotCache SC;
static bool same(float a, float b) { return a == b; }   // no NaN here (-Ofast): plain equality

// p per bin from an array (SlotCache's accessor)
struct Arr {
    const float* p;
    float operator()(int i) const { return p[i]; }
};

static SC::Slot mkSlot(const int* levels, int n, float period) {
    SC::Slot s;
    std::memset(&s, 0, sizeof s);
    for (int i = 0; i < n; i++) s.nib[i >> 1] = (uint8_t)(s.nib[i >> 1] | (levels[i] << ((i & 1) * 4)));
    s.nb = (uint8_t)n;
    s.periodQ8 = (uint16_t)std::lround(period * 256.0f);
    return s;
}

// One cycle call as RhythmSignals makes it: begin, a comparison when the cycle has kick events, S3's learning (when it
// scored: not frozen), the end with the trust and S3's p after the cycle (pAfter, or pBefore when null).
struct Call {
    const float* pBefore = nullptr;
    const float* pAfter = nullptr;
    const bool* keep = nullptr;
    int nh = 0, nb = 0;
    float cycle = 32.0f;
    bool any = true, scored = true, hasQ = true;
    float q = 0.9f, repN = 10.0f;
    uint16_t* alpha = nullptr;
    uint16_t* beta = nullptr;
};
static int cycleCall(SC& c, const Call& k) {
    c.begin();
    int r = -1;
    if (k.any) r = c.compare(Arr{k.pBefore}, k.keep, k.nh, k.nb, k.cycle);
    if (k.scored) {
        static uint16_t a0[SC::MAX_BINS * 2], b0[SC::MAX_BINS * 2];
        c.learning(k.alpha ? k.alpha : a0, k.beta ? k.beta : b0, k.nb, k.cycle, 200u * 256u);
    }
    c.end(k.hasQ, k.q, Arr{k.pAfter ? k.pAfter : k.pBefore}, k.nb, k.cycle, k.repN);
    return r;
}

// Pattern A on 16 bins: hits at 0, 4, 8, 12 (p 0.95 there, 0.05 elsewhere); B: hits at 0, 6, 10.
static void patA(float* p, bool* keep) {
    for (int i = 0; i < 16; i++) {
        keep[i] = i % 4 == 0;
        p[i] = keep[i] ? 0.95f : 0.05f;
    }
}
static void patB(float* p, bool* keep) {
    for (int i = 0; i < 16; i++) {
        keep[i] = i == 0 || i == 6 || i == 10;
        p[i] = keep[i] ? 0.95f : 0.05f;
    }
}
static void flat(float* p, int n, float v = 0.5f) {
    for (int i = 0; i < n; i++) p[i] = v;
}

// A cache holding A in slot 0 (saved from S3's p on a 32-frame cycle), released (no active slot).
static SC withA() {
    SC c;
    float p[16];
    bool keep[16];
    patA(p, keep);
    Call k;
    k.pBefore = p;
    k.keep = keep;
    k.nh = k.nb = 16;
    cycleCall(c, k);
    c.release();
    return c;
}

// --- 1, 2: levels and the family ---
static void testLevelsAndFamily() {
    CHECK(SC::level(0.0f) == 0 && SC::level(0.0624f) == 0 && SC::level(0.0625f) == 1 && SC::level(0.5f) == 8 &&
              SC::level(0.999f) == 15 && SC::level(1.0f) == 15 && SC::level(-0.5f) == 0 && SC::level(2.0f) == 15,
          "levels: %d %d %d %d %d %d", SC::level(0.0f), SC::level(0.0625f), SC::level(0.5f), SC::level(0.999f),
          SC::level(1.0f), SC::level(-0.5f));
    CHECK(same(SC::levelP(0), 1.0f / 32.0f) && same(SC::levelP(8), 17.0f / 32.0f) && same(SC::levelP(15), 31.0f / 32.0f),
          "level p: %g %g %g", (double)SC::levelP(0), (double)SC::levelP(8), (double)SC::levelP(15));
    struct {
        float cycle, slot, want;
    } cases[] = {{32, 32, 1},   {64, 32, 2},   {128, 32, 4}, {16, 32, 0.5f}, {8, 32, 0.25f}, {33.2f, 32, 1},
                 {30.8f, 32, 1}, {33.4f, 32, 0}, {48, 32, 0},  {96, 32, 0},    {66.4f, 32, 2},  {67, 32, 0},
                 {0, 32, 0},    {32, 0, 0}};
    for (const auto& t : cases)
        CHECK(same(SC::multiple(t.cycle, t.slot), t.want), "multiple(%g, %g) = %g, want %g", (double)t.cycle,
              (double)t.slot, (double)SC::multiple(t.cycle, t.slot), (double)t.want);
}

// --- 3: the mapping ---
static void testMapping() {
    const int L4[4] = {15, 0, 7, 3};
    const SC::Slot s4 = mkSlot(L4, 4, 32.0f);
    bool ok = true;
    for (int i = 0; i < 8; i++) ok = ok && same(SC::mapP(s4, 2.0f, 8, i), SC::levelP(L4[i % 4]));
    CHECK(ok, "x2 tiles the slot's bins");
    ok = true;
    for (int i = 0; i < 16; i++) ok = ok && same(SC::mapP(s4, 4.0f, 16, i), SC::levelP(L4[i % 4]));
    CHECK(ok, "x4 tiles the slot's bins");
    const int L8[8] = {0, 1, 2, 3, 12, 13, 14, 15};
    const SC::Slot s8 = mkSlot(L8, 8, 64.0f);
    ok = true;
    for (int i = 0; i < 4; i++)
        ok = ok && fabsf(SC::mapP(s8, 0.5f, 4, i) - 0.5f * (SC::levelP(L8[i]) + SC::levelP(L8[i + 4]))) < 1e-6f;
    CHECK(ok, "x1/2 averages the slot's bin pairs");
    int L16[16];
    for (int i = 0; i < 16; i++) L16[i] = i;
    const SC::Slot s16 = mkSlot(L16, 16, 32.0f);
    ok = true;
    for (int i = 0; i < 20; i++) {
        const int want = (int)std::lround(i * 16.0 / 20.0) % 16;
        if (!same(SC::mapP(s16, 1.0f, 20, i), SC::levelP(want))) {
            ok = false;
            std::printf("  bin %d of 20: %g, want level %d\n", i, (double)SC::mapP(s16, 1.0f, 20, i), want);
        }
    }
    CHECK(ok, "16 bins read on 20 at their phase");
    // the multiple, through the cache: a slot of 32 frames read on S3's 64-frame cycle (32 bins) is the tile
    CHECK(same(SC::slotMultiple(s4, 64.0f), 2.0f) && same(SC::slotMultiple(s4, 48.0f), 0.0f), "slot multiples");
}

// --- 4: the information content ---
static void testIc() {
    const float p[4] = {0.8f, 0.1f, 0.5f, 0.2f};
    const bool keep[4] = {true, false, false, false};
    const float want = -log2f(0.8f) - log2f(0.5f);   // bin 0's hit; bin 2 uncovered; 1 and 3 next to the hit
    CHECK(fabsf(SC::ic(Arr{p}, keep, 4, 4) - want) < 1e-5f, "ic %g, want %g", (double)SC::ic(Arr{p}, keep, 4, 4),
          (double)want);
    const bool keep2[4] = {false, false, true, false};   // the hit's best neighbour: bin 1's 0.1 < bin 2's 0.5
    const float want2 = -log2f(0.5f) - log2f(1.0f - 0.8f);
    CHECK(fabsf(SC::ic(Arr{p}, keep2, 4, 4) - want2) < 1e-5f, "ic %g, want %g", (double)SC::ic(Arr{p}, keep2, 4, 4),
          (double)want2);
    const bool keep3[4] = {false, false, false, true};   // the hit wraps to bin 0's 0.8; heard bins 0-1 only (nh 2)
    const float want3 = -log2f(1.0f - 0.1f);             // bin 0 covered by 3's hit; bin 1 uncovered
    CHECK(fabsf(SC::ic(Arr{p}, keep3, 2, 4) - want3) < 1e-5f, "ic over heard bins %g, want %g",
          (double)SC::ic(Arr{p}, keep3, 2, 4), (double)want3);
}

// --- 5: the save gate ---
static void testSaveGate() {
    SC::mode() = SC::ADD;
    float p[16];
    bool keep[16];
    patA(p, keep);
    Call k;
    k.pBefore = p;
    k.keep = keep;
    k.nh = k.nb = 16;
    struct {
        bool hasQ, scored;
        float q, repN;
        int nb;
        bool save;
    } cases[] = {{true, true, 0.49f, 10, 16, false}, {true, true, 0.5f, 10, 16, true},  {false, true, 0.9f, 10, 16, false},
                 {true, true, 0.9f, 1.9f, 16, false}, {true, true, 0.9f, 2.0f, 16, true}, {true, false, 0.9f, 10, 16, false},
                 {true, true, 0.9f, 10, 72, false}};
    for (const auto& t : cases) {
        SC c;
        static float pl[72];
        static bool kl[72];
        for (int i = 0; i < 72; i++) {
            pl[i] = i < 16 ? p[i] : 0.3f;
            kl[i] = i < 16 ? keep[i] : false;
        }
        Call kk = k;
        kk.pBefore = pl;
        kk.keep = kl;
        kk.nh = kk.nb = t.nb;
        kk.cycle = t.nb == 72 ? 140.0f : 32.0f;
        kk.hasQ = t.hasQ;
        kk.q = t.q;
        kk.repN = t.repN;
        kk.scored = t.scored;
        cycleCall(c, kk);
        const bool saved = (c.action() & SC::A_SAVE) != 0;
        CHECK(saved == t.save, "Q %g (has %d) repN %g nb %d scored %d: saved %d, want %d", (double)t.q, (int)t.hasQ,
              (double)t.repN, t.nb, (int)t.scored, (int)saved, (int)t.save);
        if (t.nb == 72) CHECK((c.action() & SC::A_LONG) != 0, "a cycle over 64 bins is counted");
        if (saved) {
            const SC::Slot& s = c.slot(c.active());
            bool same16 = s.nb == 16 && same(s.periodF(), 32.0f) && c.active() == 0 && (c.action() & SC::A_OPEN);
            for (int i = 0; i < 16; i++) same16 = same16 && SC::nibble(s, i) == SC::level(p[i]);
            CHECK(same16, "the slot holds S3's levels, bins and cycle, in slot 0, opened");
        }
    }
}

// --- 6: the recall and the seed ---
static void testRecallAndSeed() {
    for (int mode = SC::ADD; mode <= SC::REPLACE; mode++) {
        SC::mode() = (SC::Mode)mode;
        SC c = withA();
        float pA[16], s3[16];
        bool keep[16];
        patA(pA, keep);
        flat(s3, 16);
        uint16_t al[16], be[16];
        for (int i = 0; i < 16; i++) { al[i] = 256; be[i] = 256; }   // S3: one cycle per bin, p 0.5
        Call k;
        k.pBefore = s3;
        k.keep = keep;
        k.nh = k.nb = 16;
        k.alpha = al;
        k.beta = be;
        uint16_t a0[16], b0[16];
        std::memcpy(a0, al, sizeof al);
        std::memcpy(b0, be, sizeof be);
        // the first cycle: a lead, no recall, and A's cycle saves S3's p into a new slot (no active slot)
        int r = cycleCall(c, k);
        CHECK(r == -1 && c.slot(0).lead == 1 && !(c.action() & SC::A_SEED), "one cycle's lead: recall %d, lead %d",
              r, c.slot(0).lead);
        CHECK(std::memcmp(al, a0, sizeof al) == 0 && std::memcmp(be, b0, sizeof be) == 0, "no seed on one cycle");
        CHECK(c.active() == 1 && (c.action() & SC::A_OPEN), "the save opened the empty slot 1 (active %d)", c.active());
        // the second: recalled and seeded
        r = cycleCall(c, k);
        CHECK(r == 0 && (c.action() & SC::A_SEED) && (c.action() & SC::A_RECALL) && c.active() == 0 &&
                  c.recalled() == 0 && c.usedLast() == 0,
              "two cycles' lead: recall %d, action %d, active %d", r, c.action(), c.active());
        CHECK(!(c.action() & SC::A_SAVE), "a seed is not saved back (action %d)", c.action());
        bool counts = true;
        for (int i = 0; i < 16; i++) {
            const uint32_t a = (uint32_t)std::lround(512.0f * SC::levelP(SC::level(pA[i])));
            const uint32_t wa = mode == SC::ADD ? a0[i] + a : a, wb = mode == SC::ADD ? b0[i] + 512 - a : 512 - a;
            counts = counts && al[i] == wa && be[i] == wb;
        }
        CHECK(counts, "mode %d: the seed's counts (bin 0: %u, %u)", mode, al[0], be[0]);
        CHECK(c.slot(0).lead == 0 && c.slot(1).lead == 0, "the leads restart after a seed");
        // the next call: the recall is the seed's call only (ADD, REPLACE)
        r = cycleCall(c, k);
        CHECK(c.recalled() == -1, "the recall lasts the seed's call (recalled %d)", c.recalled());
    }
    SC::mode() = SC::ADD;
    // the ceiling: S3 at 199 cycles a bin, a seed of 2 halves (as S3's learning)
    {
        SC c = withA();
        float s3[16], pA[16];
        bool keep[16];
        patA(pA, keep);
        flat(s3, 16);
        uint16_t al[16], be[16];
        for (int i = 0; i < 16; i++) { al[i] = 100 * 256; be[i] = 99 * 256; }
        Call k;
        k.pBefore = s3;
        k.keep = keep;
        k.nh = k.nb = 16;
        k.alpha = al;
        k.beta = be;
        uint16_t a0[16], b0[16];
        std::memcpy(a0, al, sizeof al);
        std::memcpy(b0, be, sizeof be);
        cycleCall(c, k);
        cycleCall(c, k);
        bool ok = true;
        for (int i = 0; i < 16; i++) {
            const uint32_t a = (uint32_t)std::lround(512.0f * SC::levelP(SC::level(pA[i])));
            ok = ok && al[i] == (a0[i] + a) / 2 && be[i] == (b0[i] + 512 - a) / 2;
        }
        CHECK(ok, "the ceiling halves the seeded counts (bin 0: %u, %u)", al[0], be[0]);
    }
    // a tie breaks the run: S3's p exactly the slot's levels
    {
        SC c = withA();
        float s3[16], pA[16];
        bool keep[16];
        patA(pA, keep);
        for (int i = 0; i < 16; i++) s3[i] = SC::levelP(SC::level(pA[i]));
        Call k;
        k.pBefore = s3;
        k.keep = keep;
        k.nh = k.nb = 16;
        k.q = 0.0f;   // no saves: slot 0 alone
        int r1 = cycleCall(c, k), r2 = cycleCall(c, k);
        CHECK(r1 == -1 && r2 == -1 && c.slot(0).lead == 0, "a tie is no lead: %d %d, lead %d", r1, r2, c.slot(0).lead);
    }
    // an unscored call between breaks the run
    {
        SC c = withA();
        float s3[16], pA[16];
        bool keep[16];
        patA(pA, keep);
        flat(s3, 16);
        Call k;
        k.pBefore = s3;
        k.keep = keep;
        k.nh = k.nb = 16;
        k.q = 0.0f;
        Call none = k;
        none.any = false;
        none.scored = false;
        const int r1 = cycleCall(c, k);
        cycleCall(c, none);
        const int r2 = cycleCall(c, k);
        CHECK(r1 == -1 && r2 == -1 && c.slot(0).lead == 1, "an unscored call ends the run: %d %d, lead %d", r1, r2,
              c.slot(0).lead);
        const int r3 = cycleCall(c, k);
        CHECK(r3 == 0, "then two in a row recall: %d", r3);
    }
}

// --- 7: the family read ---
static void testFamilyRead() {
    SC::mode() = SC::ADD;
    // S3 on 48 frames (24 bins), hits where A's tiles would: never read
    {
        SC c = withA();
        float s3[24];
        bool keep[24];
        flat(s3, 24);
        for (int i = 0; i < 24; i++) keep[i] = i % 6 == 0;
        Call k;
        k.pBefore = s3;
        k.keep = keep;
        k.nh = k.nb = 24;
        k.cycle = 48.0f;
        k.q = 0.0f;
        const int r1 = cycleCall(c, k), r2 = cycleCall(c, k), r3 = cycleCall(c, k);
        CHECK(r1 == -1 && r2 == -1 && r3 == -1 && c.slot(0).lead == 0, "x1.5 never read: %d %d %d", r1, r2, r3);
    }
    // S3 on 64 frames (32 bins), A twice: read tiled, recalled at the second cycle
    {
        SC c = withA();
        float s3[32];
        bool keep[32];
        flat(s3, 32);
        for (int i = 0; i < 32; i++) keep[i] = i % 4 == 0;
        Call k;
        k.pBefore = s3;
        k.keep = keep;
        k.nh = k.nb = 32;
        k.cycle = 64.0f;
        k.q = 0.0f;
        const int r1 = cycleCall(c, k), r2 = cycleCall(c, k);
        CHECK(r1 == -1 && r2 == 0, "x2 read tiled: %d %d", r1, r2);
    }
}

// --- 8: release and eviction ---
static void testReleaseAndEviction() {
    SC::mode() = SC::ADD;
    float pA[16], pB[16], pC[16];
    bool kA[16], kB[16], kC[16];
    patA(pA, kA);
    patB(pB, kB);
    for (int i = 0; i < 16; i++) {
        kC[i] = i == 2;
        pC[i] = kC[i] ? 0.95f : 0.05f;
    }
    Call k;
    k.nh = k.nb = 16;
    k.any = false;   // no comparisons: saves only
    SC c;
    k.pBefore = pA;
    cycleCall(c, k);
    CHECK(c.active() == 0, "A opens slot 0");
    c.begin();
    c.release();
    CHECK(c.active() == -1 && (c.action() & SC::A_RELEASE), "released: active %d action %d", c.active(), c.action());
    k.pBefore = pB;
    cycleCall(c, k);
    CHECK(c.active() == 1 && SC::nibble(c.slot(0), 0) == SC::level(0.95f) && SC::nibble(c.slot(0), 4) == SC::level(0.95f) &&
              SC::nibble(c.slot(1), 6) == SC::level(0.95f),
          "B opens the empty slot 1, A kept in 0 (active %d)", c.active());
    // both full, slot 1 used last: C evicts slot 0
    c.release();
    k.pBefore = pC;
    cycleCall(c, k);
    CHECK(c.active() == 0 && SC::nibble(c.slot(0), 2) == SC::level(0.95f) && SC::nibble(c.slot(1), 6) == SC::level(0.95f),
          "C evicts the slot used least recently (0): active %d", c.active());
    // MEM's recall in force is never evicted: slot 1 (B) recalled under MEM, then a new section saves
    SC::mode() = SC::MEM;
    {
        SC m;
        Call s = k;
        s.pBefore = pA;
        cycleCall(m, s);   // A in slot 0 (active)
        m.release();
        s.pBefore = pB;
        cycleCall(m, s);   // B in slot 1 (active, used last)
        m.release();
        // S3 learns a new section: flat p, hits of A: slot 0 recalled (MEM), the save opens...
        float s3[16];
        flat(s3, 16);
        Call r = k;
        r.pBefore = s3;
        r.keep = kA;
        r.any = true;
        r.q = 0.0f;
        cycleCall(m, r);
        cycleCall(m, r);
        CHECK(m.recalled() == 0 && m.usedLast() == 0, "MEM recalls A: recalled %d, used last %d", m.recalled(),
              m.usedLast());
        r.q = 0.9f;
        r.pAfter = pC;
        cycleCall(m, r);
        CHECK(m.recalled() == 0 && m.active() == 1 && SC::nibble(m.slot(0), 4) == SC::level(0.95f),
              "the save opens slot 1, never MEM's recall in force (active %d, recalled %d)", m.active(), m.recalled());
    }
    SC::mode() = SC::ADD;
}

// --- 9: the active slot is never compared ---
static void testActiveNotCompared() {
    SC::mode() = SC::ADD;
    float pA[16], s3[16];
    bool keep[16];
    patA(pA, keep);
    flat(s3, 16);
    SC c;
    Call k;
    k.nh = k.nb = 16;
    k.keep = keep;
    k.pBefore = pA;
    k.any = false;
    cycleCall(c, k);   // A saved, slot 0 active
    k.pBefore = s3;
    k.any = true;
    k.q = 0.0f;
    const int r1 = cycleCall(c, k), r2 = cycleCall(c, k), r3 = cycleCall(c, k);
    CHECK(r1 == -1 && r2 == -1 && r3 == -1 && c.slot(0).lead == 0 && c.active() == 0,
          "the active slot is S3's own: never compared (%d %d %d, lead %d)", r1, r2, r3, c.slot(0).lead);
}

// --- 10: MEM ---
static void testMem() {
    SC::mode() = SC::MEM;
    float pA[16], s3[16], good[16];
    bool keep[16];
    patA(pA, keep);
    flat(s3, 16);
    for (int i = 0; i < 16; i++) good[i] = keep[i] ? 0.99f : 0.01f;   // S3 better than the slot's levels
    SC c = withA();
    uint16_t al[16], be[16];
    for (int i = 0; i < 16; i++) { al[i] = 256; be[i] = 256; }
    Call k;
    k.pBefore = s3;
    k.keep = keep;
    k.nh = k.nb = 16;
    k.q = 0.0f;
    k.alpha = al;
    k.beta = be;
    cycleCall(c, k);
    cycleCall(c, k);
    bool untouched = true;
    for (int i = 0; i < 16; i++) untouched = untouched && al[i] == 256 && be[i] == 256;
    CHECK(c.recalled() == 0 && (c.action() & SC::A_RECALL) && !(c.action() & SC::A_SEED) && untouched,
          "MEM recalls without a seed: recalled %d, action %d", c.recalled(), c.action());
    cycleCall(c, k);
    CHECK(c.recalled() == 0 && !(c.action() & SC::A_RECALL), "in force while it beats S3 (recalled %d, action %d)",
          c.recalled(), c.action());
    k.pBefore = good;
    cycleCall(c, k);
    CHECK(c.recalled() == -1, "ended at the first cycle S3 beats it (recalled %d)", c.recalled());
    // an unscored call ends it too
    SC d = withA();
    k.pBefore = s3;
    cycleCall(d, k);
    cycleCall(d, k);
    Call none = k;
    none.any = false;
    none.scored = false;
    cycleCall(d, none);
    CHECK(d.recalled() == -1, "an unscored call ends MEM's recall (recalled %d)", d.recalled());
    SC::mode() = SC::ADD;
}

// --- 11: the literal rule 3 ---
static void testClearOnSwitch() {
    SC::mode() = SC::ADD;
    SC c = withA();
    c.begin();
    c.lockChanged();
    CHECK(c.slot(0).nb == 16 && !(c.action() & SC::A_CLEAR), "slots keep through a lock change by default");
    SC::clearOnSwitch() = true;
    c.begin();
    c.lockChanged();
    CHECK(c.slot(0).nb == 0 && (c.action() & SC::A_CLEAR) && c.active() == -1, "clearOnSwitch clears every slot");
    SC::clearOnSwitch() = false;
}

// --- 12: end to end through RhythmSignals ---
struct Report {
    bool hasRep;
    float repPred, trust;
    uint8_t action;
    int recalled;
    uint8_t mem;
};
// 64-frame cycles (32 bins), S1 locked at 64 by decisions; section A (kicks at 0, 16, 32, 48 frames into each cycle) for
// 40 cycles, B (0, 24, 40) for 40, 35 s of silence (S3 resets, cycles go on), then A for 12 cycles.
static std::vector<Report> runAba(SC::Mode mode, int variant = PatternLockSignal::K_GATE) {
    SC::mode() = mode;
    static RhythmSignals r;
    r.reset();
    r.setPatternLockVariant((uint8_t)variant);
    static float a[PatternLockSignal::MAX_BINS], b[PatternLockSignal::MAX_BINS];
    const int lag[3] = {64, 64, 64};
    const float str[3] = {0.5f, 0.5f, 0.5f};
    std::vector<Report> out;
    const uint32_t silenceStart = 80 * 64, silenceEnd = silenceStart + 2240, end = silenceEnd + 12 * 64 + 1;
    for (uint32_t f = 0; f < end; f++) {
        const bool quiet = f >= silenceStart && f < silenceEnd;
        const uint32_t off = f >= silenceEnd ? (f - silenceEnd) % 64 : f % 64;
        const bool secB = f >= 40 * 64 && f < silenceStart;
        const bool kick = !quiet && (secB ? (off == 0 || off == 24 || off == 40) : off % 16 == 0);
        r.onFrame(f, kick ? 1.0f : 0.0f, 0.0f, kick ? 20.0f : 0.0f);
        if (f % 6 == 0 && !quiet) r.onDecision(f, 64.0f, lag, str);
        if (off == 0) {
            r.onCycle(f, 0.0f, 64.0f, a, b);
            const SC& c = r.slotCache();
            out.push_back(Report{r.hasRepPred(), r.repPred(), r.trust(), c.action(), c.recalled(),
                                 r.patternLock().memories()});
        }
    }
    SC::mode() = SC::OFF;
    return out;
}

// The kick gate's counts stay within S3's (n <= alpha + beta) through a seed that cuts S3's: section A (40 cycles),
// B for 120, A again with no silence, so A's slot seeds an S3 full of B.
static void testSeedKeepsGateCounts() {
    for (SC::Mode mode : {SC::ADD, SC::REPLACE}) {
        SC::mode() = mode;
        static RhythmSignals r;
        r.reset();
        const int lag[3] = {64, 64, 64};
        const float str[3] = {0.5f, 0.5f, 0.5f};
        int seeds = 0, over = 0;
        for (uint32_t f = 0; f < 200 * 64; f++) {
            const uint32_t off = f % 64, cyc = f / 64;
            const bool secB = cyc >= 40 && cyc < 160;
            const bool kick = secB ? (off == 0 || off == 24 || off == 40) : off % 16 == 0;
            r.onFrame(f, kick ? 1.0f : 0.0f, 0.0f, kick ? 20.0f : 0.0f);
            if (f % 6 == 0) r.onDecision(f, 64.0f, lag, str);
            if (off != 0) continue;
            r.onCycle(f, 0.0f, 64.0f);
            if (r.slotCache().action() & SC::A_SEED) seeds++;
            for (int i = 0; r.s3Active() && i < r.s3Bins(); i++)
                if (r.s3GateN(i) > (r.s3Alpha(i) + r.s3Beta(i)) / 256 || r.s3GateC(i) > r.s3GateN(i)) over++;
        }
        CHECK(seeds > 0 && over == 0, "mode %d: %d seeds, %d gate counts past S3's", (int)mode, seeds, over);
    }
    SC::mode() = SC::OFF;
}

static void testEndToEnd() {
    const std::vector<Report> off = runAba(SC::OFF);
    bool offQuiet = true;
    for (const Report& x : off) offQuiet = offQuiet && x.action == 0 && x.recalled == -1;
    CHECK(offQuiet, "off: no action");
    const std::vector<Report> add = runAba(SC::ADD);
    CHECK(add.size() == off.size(), "the same reports");
    int saves = 0, opens = 0, seedAt = -1, firstBack = -1;
    for (size_t i = 0; i < add.size(); i++) {
        saves += (add[i].action & SC::A_SAVE) ? 1 : 0;
        opens += (add[i].action & SC::A_OPEN) ? 1 : 0;
        if (seedAt < 0 && (add[i].action & SC::A_SEED)) seedAt = (int)i;
    }
    // the first report after the silence with repPred (A back, S3 empty before it)
    const size_t back = 80 + 2240 / 64;
    for (size_t i = back; i < add.size() && firstBack < 0; i++)
        if (off[i].hasRep) firstBack = (int)i;
    std::printf("A B A: %d saves, %d opens, seed at report %d (A's first scored report back %d)\n", saves, opens,
                seedAt, firstBack);
    CHECK(saves > 20 && opens == 2, "A and B saved in two slots: saves %d, opens %d", saves, opens);
    CHECK(seedAt > (int)back && seedAt <= firstBack + 2, "A recalled within two scored cycles back: seed at %d (back %d)",
          seedAt, firstBack);
    if (seedAt > 0) {
        CHECK(add[seedAt].recalled == 0, "slot 0 (A) recalled: %d", add[seedAt].recalled);
        bool l3 = true;
        for (int i = 0; i <= seedAt; i++)
            l3 = l3 && add[i].hasRep == off[i].hasRep && same(add[i].repPred, off[i].repPred) &&
                 same(add[i].trust, off[i].trust);
        CHECK(l3, "up to the seed's own report every output is the off run's");
        CHECK(seedAt + 1 < (int)add.size() && add[seedAt + 1].hasRep && add[seedAt + 1].repPred > off[seedAt + 1].repPred,
              "after the seed S3 predicts better: repPred %g against %g off", (double)add[seedAt + 1].repPred,
              (double)off[seedAt + 1].repPred);
    }
    // MEM: no seed (S3 untouched: repPred the off run's at every report); K_MEM reads the recall as C
    const std::vector<Report> mem = runAba(SC::MEM, PatternLockSignal::K_MEM);
    const std::vector<Report> memOff = runAba(SC::OFF, PatternLockSignal::K_MEM);
    bool sameRep = mem.size() == memOff.size(), anyC = false, cOnlyRecalled = true;
    for (size_t i = 0; sameRep && i < mem.size(); i++) {
        sameRep = mem[i].hasRep == memOff[i].hasRep && same(mem[i].repPred, memOff[i].repPred);
        const bool c = (mem[i].mem & PatternLockSignal::MEM_C) != 0;
        anyC = anyC || c;
        cOnlyRecalled = cOnlyRecalled && (!c || mem[i].recalled >= 0);
    }
    CHECK(sameRep, "MEM seeds nothing: S3's repPred the off run's");
    CHECK(anyC && cOnlyRecalled, "K_MEM reads C, only with a recall in force (any %d)", (int)anyC);
    bool memOffNoC = true;
    for (const Report& x : memOff) memOffNoC = memOffNoC && !(x.mem & PatternLockSignal::MEM_C);
    CHECK(memOffNoC, "off: K_MEM never reads C");
}

// The host hook (the harness's --slot-dump): called at every comparison of the A B A run, every ic finite and >= 0.
static int hookCalls = 0, hookBad = 0;
static void hook(int, float icK, float icS3) {
    hookCalls++;
    if (!(icK >= 0.0f && icS3 >= 0.0f && icK < 1e6f && icS3 < 1e6f)) hookBad++;
}
static void testHook() {
    SC::compareHook = hook;
    runAba(SC::ADD);
    SC::compareHook = nullptr;
    CHECK(hookCalls > 10 && hookBad == 0, "comparisons %d, bad %d", hookCalls, hookBad);
}

int main() {
    std::printf("sizeof(SlotCache) = %zu, sizeof(RhythmSignals) = %zu\n", sizeof(SlotCache), sizeof(RhythmSignals));
    testLevelsAndFamily();
    testMapping();
    testIc();
    testSaveGate();
    testRecallAndSeed();
    testFamilyRead();
    testReleaseAndEviction();
    testActiveNotCompared();
    testMem();
    testClearOnSwitch();
    testEndToEnd();
    testSeedKeepsGateCounts();
    testHook();
    SC::mode() = SC::OFF;
    if (failures) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("4b slot cache: all passed (PL_MUTANT %d)\n", PL_MUTANT);
    return 0;
}
