/**
 * 4e, the onset verifier as a vote (blinky-things/audio/VerifierVote.h; docs/COUPLED_RHYTHM_PLAN_2026_12.md 5.3g),
 * native C++: known answers by construction, on a fake snare score whose candidates are set by hand (start: the
 * candidate at a frame, its warm-up flag and early hit logit; decide: its pHit and delayed part).
 *
 *   1. WAIT: a pick whose scored candidate starts at its frame is held (nothing out at its frame or the next) and,
 *      when the candidate is decided 2 frames later, emitted with its own strength and its own frame's time iff
 *      pHit >= 0.1: kept at exactly 0.1, dropped at 0.0999.
 *   2. A pick with no candidate at its frame (none pending, or one pending from an earlier frame) is emitted at once.
 *   3. A pick whose candidate is in the score's warm-up (no pHit to come) is emitted at once.
 *   4. EARLY: before Q_WARMUP candidates are learnt it waits as WAIT (an early part of +10 is held). With the delayed
 *      parts all -1 the quantile is exactly -1, so a pick is early-kept iff h_n - 1 >= logit(0.1): h_n = logit(0.1) + 1
 *      is emitted at once, logit(0.1) + 0.5 is held; WAIT holds both.
 *   5. The quantile: the delayed parts cycling over 0..99 (a fixed permutation), 6400 candidates: its mean over the
 *      last 3200 is near the 5th percentile (within [0, 12]), not the median.
 *   6. Switched off while holding: the held onset is emitted at once (flushed), never lost; the pick of that frame
 *      too.
 *   7. A held pick decided at the frame of a new unmatched pick: both onsets, in order, each with its own time; the
 *      frame's pulse the stronger.
 *   8. Only scored decisions are learnt (a warm-up decision isn't).
 *   9. A decision of another candidate while a pick is held (impossible in the tracker: one pending candidate at a
 *      time) is counted as an anomaly and the onset kept.
 *
 * Must-fail mutants (VV_MUTANT 1-8, 10 and 11, VerifierVote.h; CI builds this file once per mutant and requires a
 * failure): 1 keep iff pHit > 0.1 (case 1), 2 unmatched picks dropped (case 2), 3 warm-up picks dropped (case 3), 4 the
 * early test without the quantile (case 4), 5 the quantile at the median (case 5), 6 a held onset timed at its emission
 * (case 1), 7 early keeps before the warm-up (case 4), 8 a held onset lost when switched off (case 6), 10 two emissions
 * in one frame cut to the stronger (cases 6 and 7), 11 a held onset's frame its emission's (case 1). Mutant 9 is in AudioTracker's call: the harness's invariants refuse
 * it (tests/tracker/tracker_harness.cpp, VoteCheck).
 *
 *   g++ -std=c++17 -O1 -I blinky-things tests/unit/test_verifier_vote.cpp -o build/test_verifier_vote
 */
#include <cmath>
#include <cstdint>
#include <cstdio>

#include "audio/VerifierVote.h"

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

using VV = VerifierVote;

// The snare score's interface as the vote reads it (SnareScoreT), set by hand.
struct FakeScore {
    uint32_t decided_ = 0, lastFrame_ = 0, pendFrame_ = 0;
    bool lastScored_ = false, pending_ = false, pendScored_ = false;
    float pHit_ = 0.0f, hitLate_ = 0.0f, pendHit_ = 0.0f;
    uint32_t decided() const { return decided_; }
    uint32_t lastFrame() const { return lastFrame_; }
    bool lastScored() const { return lastScored_; }
    float pHit() const { return pHit_; }
    float lastHitLate() const { return hitLate_; }
    bool pendingCandidate() const { return pending_; }
    uint32_t pendingFrame() const { return pendFrame_; }
    bool pendingScored() const { return pendScored_; }
    float pendingHitLogit() const { return pendHit_; }
    void start(uint32_t f, bool scored = true, float hEarly = 0.0f) {
        pending_ = true;
        pendFrame_ = f;
        pendScored_ = scored;
        pendHit_ = hEarly;
    }
    void decide(float pHit, float hLate = 0.0f, bool scored = true) {
        decided_++;
        lastFrame_ = pendFrame_;
        lastScored_ = scored;
        pHit_ = pHit;
        hitLate_ = hLate;
        pending_ = false;
    }
};

static uint32_t usOf(uint32_t f) { return 1000000u + 16000u * f; }

// One frame: the step, its emissions, and the stronger one's strength and time (0 and 0 for none).
struct Out {
    VV::Emitted e;
    float pulse;
    uint32_t us;
};
static Out step(VV& v, VV::Mode m, FakeScore& s, uint32_t f, float pick = 0.0f) {
    Out o;
    const uint8_t n = v.step(m, pick, f, usOf(f), s, o.e);
    CHECK(n == o.e.n && n <= 2, "frame %u: %u emissions", f, n);
    for (int i = 0; i < n; i++)
        CHECK(usOf(o.e.frame[i]) == o.e.us[i], "frame %u: an emission's frame (%u) and time (%u) differ", f, o.e.frame[i],
              o.e.us[i]);
    o.pulse = o.e.strongest();
    o.us = o.e.n == 0 ? 0 : (o.e.n == 1 || o.e.pulse[0] >= o.e.pulse[1] ? o.e.us[0] : o.e.us[1]);
    return o;
}

static void testWait() {
    for (int k = 0; k < 2; k++) {
        const float p = k == 0 ? 0.1f : 0.0999f;
        VV v;
        FakeScore s;
        step(v, VV::WAIT, s, 9);   // the vote's first frame
        s.start(10);
        Out o = step(v, VV::WAIT, s, 10, 0.7f);
        CHECK(o.pulse == 0.0f && v.holding(), "pHit %g: held at its frame (out %g)", p, o.pulse);
        o = step(v, VV::WAIT, s, 11);
        CHECK(o.pulse == 0.0f && v.holding(), "pHit %g: still held a frame later", p);
        s.decide(p);
        o = step(v, VV::WAIT, s, 12);
        CHECK(!v.holding(), "pHit %g: decided 2 frames later", p);
        if (k == 0) {
            CHECK(o.pulse == 0.7f, "pHit exactly 0.1: kept (out %g)", o.pulse);
            CHECK(o.us == usOf(10), "a held onset keeps its own frame's time (%u, expected %u)", o.us, usOf(10));
            CHECK(v.events(VV::KEPT_LATE) == 1 && v.events(VV::DROPPED) == 0, "counted kept late");
        } else {
            CHECK(o.pulse == 0.0f, "pHit 0.0999: dropped (out %g)", o.pulse);
            CHECK(v.events(VV::DROPPED) == 1 && v.events(VV::KEPT_LATE) == 0, "counted dropped");
        }
    }
}

static void testUnmatched() {
    VV v;
    FakeScore s;
    step(v, VV::WAIT, s, 0);
    Out o = step(v, VV::WAIT, s, 5, 0.6f);
    CHECK(o.pulse == 0.6f && o.us == usOf(5) && !v.holding(), "no candidate: emitted at once (out %g)", o.pulse);
    s.start(19);
    o = step(v, VV::WAIT, s, 20, 0.5f);
    CHECK(o.pulse == 0.5f && !v.holding(), "a candidate pending from an earlier frame isn't the pick's (out %g)",
          o.pulse);
    CHECK(v.events(VV::NOW_UNMATCHED) == 2, "counted unmatched: %u", v.events(VV::NOW_UNMATCHED));
}

static void testWarmup() {
    VV v;
    FakeScore s;
    step(v, VV::EARLY, s, 0);
    s.start(3, false);
    Out o = step(v, VV::EARLY, s, 3, 0.4f);
    CHECK(o.pulse == 0.4f && !v.holding(), "warm-up candidate: emitted at once (out %g)", o.pulse);
    CHECK(v.events(VV::NOW_WARMUP) == 1, "counted warm-up");
}

// n candidates decided with delayed part x, each started and decided over 3 frames from frame f; returns the next frame.
static uint32_t learnN(VV& v, VV::Mode m, FakeScore& s, uint32_t f, int n, float x) {
    for (int i = 0; i < n; i++) {
        s.start(f);
        step(v, m, s, f);
        step(v, m, s, f + 1);
        s.decide(0.5f, x);
        step(v, m, s, f + 2);
        f += 3;
    }
    return f;
}

static void testEarly() {
    {
        VV v;
        FakeScore s;
        step(v, VV::EARLY, s, 0);
        uint32_t f = learnN(v, VV::EARLY, s, 1, VV::Q_WARMUP - 1, -1.0f);
        s.start(f, true, 10.0f);
        Out o = step(v, VV::EARLY, s, f, 0.8f);
        CHECK(o.pulse == 0.0f && v.holding(), "before the warm-up EARLY waits (learnt %u, out %g)", v.learnt(), o.pulse);
    }
    for (int mi = 0; mi < 2; mi++) {
        const VV::Mode m = mi == 0 ? VV::EARLY : VV::WAIT;
        VV v;
        FakeScore s;
        step(v, m, s, 0);
        uint32_t f = learnN(v, m, s, 1, VV::Q_WARMUP, -1.0f);
        CHECK(v.hasQuantile() && v.quantile() == -1.0f, "constant delayed parts: the quantile is exactly -1 (%g)",
              v.quantile());
        s.start(f, true, VV::LOGIT_CUT + 1.0f);
        Out o = step(v, m, s, f, 0.8f);
        if (m == VV::EARLY) CHECK(o.pulse == 0.8f && !v.holding(), "h_n + q clears the cut: emitted at once (%g)", o.pulse);
        else CHECK(o.pulse == 0.0f && v.holding(), "WAIT holds it");
        step(v, m, s, f + 1);
        s.decide(0.5f, -1.0f);
        step(v, m, s, f + 2);
        f += 3;
        s.start(f, true, VV::LOGIT_CUT + 0.5f);
        o = step(v, m, s, f, 0.8f);
        CHECK(o.pulse == 0.0f && v.holding(), "%s: h_n + q below the cut: held (out %g)",
              m == VV::EARLY ? "EARLY" : "WAIT", o.pulse);
    }
}

static void testQuantile() {
    VV v;
    FakeScore s;
    step(v, VV::EARLY, s, 0);
    uint32_t f = 1;
    double sum = 0.0;
    int n = 0;
    for (int i = 0; i < 6400; i++) {
        const float x = static_cast<float>((i * 37) % 100);
        f = learnN(v, VV::EARLY, s, f, 1, x);
        if (i >= 3200) {
            sum += v.quantile();
            n++;
        }
    }
    const double mean = sum / n;
    CHECK(mean >= 0.0 && mean <= 12.0, "the 5%% quantile of 0..99: mean %g over the last 3200", mean);
}

static void testFlush() {
    VV v;
    FakeScore s;
    step(v, VV::WAIT, s, 0);
    s.start(4);
    step(v, VV::WAIT, s, 4, 0.9f);
    CHECK(v.holding(), "held");
    Out o = step(v, VV::OFF, s, 5, 0.3f);
    CHECK(o.pulse == 0.9f && o.us == usOf(4) && !v.holding(), "switched off: the held onset flushed (out %g)", o.pulse);
    CHECK(o.e.n == 2 && o.e.pulse[0] == 0.9f && o.e.pulse[1] == 0.3f && o.e.us[1] == usOf(5),
          "and the frame's own pick after it (%u)", o.e.n);
    CHECK(v.events(VV::FLUSHED) == 1, "counted flushed");
}

static void testSameFrame() {
    for (int k = 0; k < 2; k++) {
        const float other = k == 0 ? 0.4f : 0.9f;
        VV v;
        FakeScore s;
        step(v, VV::WAIT, s, 0);
        s.start(10);
        step(v, VV::WAIT, s, 10, 0.7f);
        step(v, VV::WAIT, s, 11);
        s.decide(0.8f);
        Out o = step(v, VV::WAIT, s, 12, other);   // no candidate at 12: unmatched
        CHECK(o.e.n == 2 && o.e.pulse[0] == 0.7f && o.e.us[0] == usOf(10) && o.e.pulse[1] == other &&
                  o.e.us[1] == usOf(12),
              "two emissions in one frame: both, in order (%u: %g at %u, %g at %u)", o.e.n, o.e.pulse[0], o.e.us[0],
              o.e.pulse[1], o.e.us[1]);
        CHECK(o.pulse == (other > 0.7f ? other : 0.7f), "the frame's pulse the stronger (%g)", o.pulse);
    }
}

static void testLearnScoredOnly() {
    VV v;
    FakeScore s;
    step(v, VV::EARLY, s, 0);
    s.start(2, false);
    step(v, VV::EARLY, s, 2);
    s.decide(0.0f, 5.0f, false);
    step(v, VV::EARLY, s, 4);
    CHECK(v.learnt() == 0, "a warm-up decision isn't learnt (%u)", v.learnt());
    learnN(v, VV::EARLY, s, 5, 1, 2.0f);
    CHECK(v.learnt() == 1 && v.quantile() == 2.0f, "a scored one is (%u, %g)", v.learnt(), v.quantile());
}

static void testAnomaly() {
    VV v;
    FakeScore s;
    step(v, VV::WAIT, s, 0);
    s.start(10);
    step(v, VV::WAIT, s, 10, 0.7f);
    s.pendFrame_ = 9;   // the decision is another candidate's
    s.decide(0.0f);
    Out o = step(v, VV::WAIT, s, 12);
    CHECK(v.anomalies() == 1 && o.pulse == 0.7f && !v.holding(), "another candidate's decision: anomaly, onset kept");
}

// The vote off for a while (its caller skips step() and calls idle()), candidates decided meanwhile: on again, the first
// step has nothing decided now, so it learns nothing.
static void testBackOn() {
    VV v;
    FakeScore s;
    s.start(0);
    step(v, VV::EARLY, s, 0);
    v.idle();
    s.decide(0.5f, 0.2f);
    step(v, VV::EARLY, s, 10);
    CHECK(v.learnt() == 0, "back on: learned %u", v.learnt());
    s.start(11);
    step(v, VV::EARLY, s, 11);
    s.decide(0.5f, 0.2f);
    step(v, VV::EARLY, s, 13);
    CHECK(v.learnt() == 1, "then the next decided one: %u", v.learnt());
}

int main() {
    testWait();
    testUnmatched();
    testWarmup();
    testEarly();
    testQuantile();
    testFlush();
    testSameFrame();
    testLearnScoredOnly();
    testAnomaly();
    testBackOn();
    if (failures) {
        std::printf("%d check(s) FAILED\n", failures);
        return 1;
    }
    std::printf("verifier vote: all checks passed\n");
    return 0;
}
