/**
 * 4c, S1's lock as the cycle (blinky-things/audio/S1Cycle.h; docs/COUPLED_RHYTHM_PLAN_2026_12.md 5.3c), native C++:
 * known answers by construction on the choice AudioTracker::acfDecide makes, and through RhythmSignals' S1.
 *
 *   1. Locked at 30 and the best candidate off the family (45): the in-family best is in force (60, x2, over 31), and
 *      with OWN the own multiple (31) first. Today's rule within the kept ones: the highest score, the first of equals.
 *   2. None in the family: abstain (no kept best, today's choice). No lock: today's choice, nothing kept. OFF: nothing.
 *   3. OWN with no candidate at the lock's own multiple: its family. FAMILY never reads the own multiple first.
 *   4. The 4% edges (RhythmSignals' exact cross-multiplied test): 26 and 52 against 25 are in, 52.01 is out, and 26 is
 *      the own multiple, 24.01 too, 52 not.
 *   5. The lock: 0 until S1 has locked (its lockPeriod() follows every decision before that), then the lock's period.
 *   6. One pass through RhythmSignals: kicks every 30 frames, a decision every 6 frames with two candidates, 30 and 45
 *      (1.5x: another family). For 900 frames 30 scores higher, then 45. S1 locks at 30; after the change the period in
 *      force stays at 30 (the filter) while S1, reading the unfiltered decisions (45), switches to 45; the first
 *      decision after the switch applies (at a cycle boundary) puts 45 in force, and every one after it. With the
 *      switch off the period in force is the unfiltered decision throughout.
 *
 * Must-fail mutants (S1C_MUTANT 1-4, S1Cycle.h; CI builds this file once per mutant and requires a failure):
 *   1 S1 fed the filtered decision (case 6: S1 never switches), 2 no abstain (case 2), 3 FAMILY reading the own
 *   multiple first (cases 1 and 3), 4 the lock read from lockPeriod() alone (case 5).
 *
 *   g++ -std=c++17 -O1 -I blinky-things tests/unit/test_s1_cycle.cpp -o build/test_s1_cycle
 */
#include <cstdint>
#include <cstdio>

#ifndef ARDUINO_ARCH_NRF52
#define ARDUINO_ARCH_NRF52 1   // hal/Platform.h: RhythmSignals owns the snare score; the host builds the nRF52840's
#endif
#include "audio/S1Cycle.h"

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

static S1Cycle::Best cand(float periodF, float score, int multiplier = 1) {
    S1Cycle::Best b;
    b.score = score;
    b.strength = 0.5f;
    b.periodF = periodF;
    b.accentBin = 3.0f;
    b.period = static_cast<int16_t>(periodF + 0.5f);
    b.source = 1;
    b.multiplier = static_cast<uint8_t>(multiplier);
    return b;
}

// Offers each candidate as AudioTracker's pass 2 does (only those wants() takes), in order.
static void offerAll(S1Cycle& c, const S1Cycle::Best* bs, int n) {
    for (int i = 0; i < n; i++)
        if (c.wants(bs[i].periodF, bs[i].score)) c.offer(bs[i]);
}

static float inForcePeriod(const S1Cycle& c) { return c.inForce() ? c.inForce()->periodF : -1.0f; }

static void testOffFamilyBest() {
    const S1Cycle::Best bs[4] = {cand(45.0f, 0.9f), cand(60.0f, 0.5f, 2), cand(31.0f, 0.4f), cand(15.0f, 0.3f)};
    S1Cycle c;
    c.begin(S1Cycle::FAMILY, 30.0f);
    offerAll(c, bs, 4);
    CHECK(c.decide() == S1Cycle::C_FAMILY && inForcePeriod(c) == 60.0f,
          "FAMILY: the family's best (60) in force, not the off-family 45: choice %d, %f", c.choice(), inForcePeriod(c));
    CHECK(c.inForce() && c.inForce()->multiplier == 2 && c.inForce()->accentBin == 3.0f && c.inForce()->score == 0.5f,
          "the kept best whole (multiplier, accent, score)");
    c.begin(S1Cycle::OWN, 30.0f);
    offerAll(c, bs, 4);
    CHECK(c.decide() == S1Cycle::C_OWN && inForcePeriod(c) == 31.0f,
          "OWN: the own multiple (31) first: choice %d, %f", c.choice(), inForcePeriod(c));
    // today's rule within the kept ones: the first of equal scores stays
    const S1Cycle::Best eq[3] = {cand(59.0f, 0.5f, 2), cand(61.0f, 0.5f, 2), cand(45.0f, 0.7f)};
    c.begin(S1Cycle::FAMILY, 30.0f);
    offerAll(c, eq, 3);
    c.decide();
    CHECK(inForcePeriod(c) == 59.0f, "equal scores: the first (59) stays, as pass 2's running best: %f", inForcePeriod(c));
}

static void testAbstainAndNoLock() {
    const S1Cycle::Best bs[2] = {cand(45.0f, 0.9f), cand(75.0f, 0.5f)};
    S1Cycle c;
    c.begin(S1Cycle::FAMILY, 30.0f);
    offerAll(c, bs, 2);
    CHECK(c.decide() == S1Cycle::C_ABSTAIN && !c.inForce(), "none in the family: abstain (today's choice): %d",
          c.choice());
    c.begin(S1Cycle::OWN, 30.0f);
    offerAll(c, bs, 2);
    CHECK(c.decide() == S1Cycle::C_ABSTAIN && !c.inForce(), "OWN, none in the family: abstain: %d", c.choice());
    c.begin(S1Cycle::FAMILY, 0.0f);
    CHECK(!c.wants(30.0f, 1.0f) && !c.wants(60.0f, 1.0f), "no lock: nothing kept");
    offerAll(c, bs, 2);
    CHECK(c.decide() == S1Cycle::C_NO_LOCK && !c.inForce() && c.lock() == 0.0f, "no lock: today's choice: %d",
          c.choice());
    c.begin(S1Cycle::OFF, 30.0f);
    CHECK(!c.wants(30.0f, 1.0f) && c.lock() == 0.0f, "off: nothing kept, no lock read");
    c.offer(cand(30.0f, 1.0f));
    CHECK(c.decide() == S1Cycle::C_OFF && !c.inForce(), "off: today's choice: %d", c.choice());
    CHECK(S1Cycle::mode() == S1Cycle::OFF, "the host switch's default is OFF (the chips)");
}

static void testOwnFallsBackToFamily() {
    const S1Cycle::Best bs[3] = {cand(45.0f, 0.9f), cand(120.0f, 0.6f, 4), cand(60.0f, 0.4f, 2)};
    S1Cycle c;
    c.begin(S1Cycle::OWN, 30.0f);
    offerAll(c, bs, 3);
    CHECK(c.decide() == S1Cycle::C_FAMILY && inForcePeriod(c) == 120.0f,
          "OWN with no own multiple: the family's best (120): choice %d, %f", c.choice(), inForcePeriod(c));
    // FAMILY: the family's best even with an own-multiple candidate below it
    const S1Cycle::Best fs[2] = {cand(120.0f, 0.6f, 4), cand(30.5f, 0.2f)};
    c.begin(S1Cycle::FAMILY, 30.0f);
    offerAll(c, fs, 2);
    CHECK(c.decide() == S1Cycle::C_FAMILY && inForcePeriod(c) == 120.0f,
          "FAMILY never reads the own multiple first: %f", inForcePeriod(c));
}

static void testEdges() {
    S1Cycle c;
    c.begin(S1Cycle::OWN, 25.0f);
    CHECK(c.wants(26.0f, 0.1f) && c.wants(52.0f, 0.1f) && c.wants(104.0f, 0.1f), "26, 52, 104 against 25: in");
    CHECK(!c.wants(52.01f, 0.1f) && !c.wants(37.5f, 0.1f) && !c.wants(75.0f, 0.1f), "52.01, 37.5 (x1.5), 75 (x3): out");
    const S1Cycle::Best own[1] = {cand(26.0f, 0.1f)};
    offerAll(c, own, 1);
    CHECK(c.decide() == S1Cycle::C_OWN, "26 is 25's own multiple at exactly 4%%: %d", c.choice());
    c.begin(S1Cycle::OWN, 25.0f);
    const S1Cycle::Best x2[1] = {cand(52.0f, 0.1f, 2)};
    offerAll(c, x2, 1);
    CHECK(c.decide() == S1Cycle::C_FAMILY, "52 is 25's family, not its own multiple: %d", c.choice());
}

// RhythmSignals as AudioTracker feeds it, a kick every `kickEvery` frames from 0.
static void kickFrame(RhythmSignals& r, uint32_t f, int kickEvery) {
    const bool kick = f % static_cast<uint32_t>(kickEvery) == 0;
    r.onFrame(f, kick ? 1.0f : 0.0f, 0.0f, kick ? 20.0f : 0.0f);
}

static void testLockOf() {
    RhythmSignals r;
    const int lag[3] = {30, 30, 30};
    const float str[3] = {0.5f, 0.5f, 0.5f};
    uint32_t f = 0;
    for (; f < 120; f++) {
        kickFrame(r, f, 30);
        if (f % 6 == 0) r.onDecision(f, 30.0f, lag, str);
    }
    CHECK(!r.locked() && r.lockPeriod() == 30.0f, "the case: S1 follows the decisions before it locks (%f)",
          r.lockPeriod());
    CHECK(S1Cycle::lockOf(r) == 0.0f, "no lock before S1 locks: %f", S1Cycle::lockOf(r));
    for (; f < 600; f++) {
        kickFrame(r, f, 30);
        if (f % 6 == 0) r.onDecision(f, 30.0f, lag, str);
    }
    CHECK(r.locked() && S1Cycle::lockOf(r) == 30.0f, "locked: its period (%f)", S1Cycle::lockOf(r));
}

// Case 6. Returns false (with a FAIL) on any broken expectation; mode OFF checks the unfiltered path.
struct LoopResult {
    bool lockedAt30 = false;
    uint32_t switchFrame = 0;          // the frame S1's switch applied (0: never)
    uint32_t firstForce45 = 0;         // the first decision with 45 in force (0: never)
    int filteredBeforeSwitch = 0;      // decisions after the change with 30 in force while the unfiltered was 45
    int offAfterSwitch = 0;            // decisions after the switch with anything but 45 in force
    int unfilteredMismatch = 0;        // decisions where S1 read anything but the unfiltered best
};

static LoopResult runLoop(S1Cycle::Mode mode) {
    LoopResult out;
    RhythmSignals r;
    S1Cycle c;
    const int lag[3] = {30, 30, 30};
    const float str[3] = {0.5f, 0.5f, 0.5f};
    float inForce = 30.0f;   // the period the cycles run at
    uint32_t nextCycle = 0;
    const uint32_t change = 900, end = 2400;
    for (uint32_t f = 0; f < end; f++) {
        kickFrame(r, f, 30);
        if (f == nextCycle) {
            const unsigned before = r.switches();
            r.onCycle(HitHistory(), f, 0.0f, inForce);
            if (r.switches() > before && !out.switchFrame) out.switchFrame = f;
            nextCycle = f + static_cast<uint32_t>(inForce);
        }
        if (f % 6 != 0) continue;
        if (f == change - 6) out.lockedAt30 = r.locked() && r.lockPeriod() == 30.0f;
        // a decision: two candidates, scored in this order (30 first), as pass 2 offers them
        const bool late = f >= change;
        const S1Cycle::Best bs[2] = {cand(30.0f, late ? 0.4f : 0.8f), cand(45.0f, late ? 0.8f : 0.4f)};
        c.begin(mode, S1Cycle::lockOf(r));
        float bestScore = -1.0f, unfiltered = 0.0f;
        for (const auto& b : bs) {
            if (b.score > bestScore) { bestScore = b.score; unfiltered = b.periodF; }
            if (c.wants(b.periodF, b.score)) c.offer(b);
        }
        c.decide();
        const float force = c.inForce() ? c.inForce()->periodF : unfiltered;
        const float s1 = S1Cycle::s1Input(unfiltered, force);
        if (s1 != unfiltered) out.unfilteredMismatch++;
        r.onDecision(f, s1, lag, str);
        inForce = force;
        if (late && !out.switchFrame && force == 30.0f && unfiltered == 45.0f) out.filteredBeforeSwitch++;
        if (force == 45.0f && !out.firstForce45) out.firstForce45 = f;
        if (out.switchFrame && force != 45.0f) out.offAfterSwitch++;
    }
    return out;
}

static void testSwitchingThroughTheFilter() {
    const LoopResult on = runLoop(S1Cycle::FAMILY);
    CHECK(on.lockedAt30, "S1 locked at 30 before the change");
    CHECK(on.unfilteredMismatch == 0, "S1 read the unfiltered decision at every decision (%d not)",
          on.unfilteredMismatch);
    CHECK(on.filteredBeforeSwitch > 20, "the filter held 30 in force after the change until the switch (%d decisions)",
          on.filteredBeforeSwitch);
    CHECK(on.switchFrame > 900 && on.switchFrame < 900 + 400,
          "S1 switched from the unfiltered decisions while the filter was on (frame %u; the change at 900, due about "
          "0.8 T_switch = 225 frames later)", on.switchFrame);
    CHECK(on.firstForce45 >= on.switchFrame && on.firstForce45 < on.switchFrame + 6,
          "the period in force follows at the first decision from the switch on (switch %u, 45 in force from %u)",
          on.switchFrame, on.firstForce45);
    CHECK(on.offAfterSwitch == 0, "and stays at the new lock's family (%d decisions off it)", on.offAfterSwitch);
    const LoopResult off = runLoop(S1Cycle::OFF);
    CHECK(off.filteredBeforeSwitch == 0 && off.firstForce45 == 900,
          "off: the unfiltered decision in force from the change (%d held, 45 from %u)", off.filteredBeforeSwitch,
          off.firstForce45);
}

int main() {
    testOffFamilyBest();
    testAbstainAndNoLock();
    testOwnFallsBackToFamily();
    testEdges();
    testLockOf();
    testSwitchingThroughTheFilter();
    if (failures) {
        std::printf("%d check(s) FAILED\n", failures);
        return 1;
    }
    std::printf("S1Cycle: all checks passed\n");
    return 0;
}
