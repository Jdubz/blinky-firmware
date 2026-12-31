/**
 * 4e, the onset verifier as a vote (blinky-things/audio/VerifierVote.h; docs/COUPLED_RHYTHM_PLAN_2026_12.md 5.3g),
 * native C++: known answers by construction, on a fake snare score whose candidates are set by hand (start: the
 * candidate at a frame, its warm-up flag and early hit logit; decide: its pHit and delayed part).
 *
 *   1. WAIT: a pick whose scored candidate starts at its frame is held (nothing out at its frame or the next) and,
 *      when the candidate is decided 2 frames later, emitted with its own strength and its own frame's time iff
 *      pHit >= CUT: kept at exactly the cut, dropped 0.0001 below it.
 *   2. A pick with no candidate at its frame (none pending, or one pending from an earlier frame) is emitted at once.
 *   3. A pick whose candidate is in the score's warm-up (no pHit to come) is emitted at once.
 *   4. EARLY: before Q_WARMUP candidates are learnt it waits as WAIT (an early part of +10 is held). With the delayed
 *      parts all -1 the quantile is exactly -1, so a pick is early-kept iff h_n - 1 >= logit(CUT): h_n = logit(CUT) + 1
 *      is emitted at once, logit(CUT) + 0.5 is held; WAIT holds both.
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
 *  10. The memory alone (VoteMemory.h): repeats a bar apart found and averaged, up to 4; nothing within 2 frames of the
 *      place found is no repeat; each step starts from the last one found, so a bar 1.5 frames short still links 4; a
 *      score further from the mean than 2 SD is judged alone; a long gap empties it.
 *  11. The vote with it: a pick below the cut kept where its repeats are above it, one above the cut dropped where they
 *      are below, a clear score kept against them, and a pick its early bound would send at once held when the average
 *      is below the cut. Without a bar, each as its own score says.
 *
 * VoteMemory's must-fail mutants: VM_MUTANT 1-4. VV_MUTANT 12 and 13: the early keep and the decision without the memory.
 * Must-fail mutants (VV_MUTANT 1-8, 10 and 11, VerifierVote.h; CI builds this file once per mutant and requires a
 * failure): 1 keep iff pHit > CUT (case 1), 2 unmatched picks dropped (case 2), 3 warm-up picks dropped (case 3), 4 the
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
    HitHistory hits;   // the recent hits, as AudioTracker writes them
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
        if (scored) hits.push(lastFrame_, pHit);
    }
};

static uint32_t usOf(uint32_t f) { return 1000000u + 16000u * f; }

// One frame: the step, its emissions, and the stronger one's strength and time (0 and 0 for none).
struct Out {
    VV::Emitted e;
    float pulse;
    uint32_t us;
};
// late: the frames since the pick's candidate started.
static Out step(VV& v, VV::Mode m, FakeScore& s, uint32_t f, float pick = 0.0f, float bar = 0.0f, uint32_t late = 0) {
    Out o;
    s.hits.onFrame(f);
    const VV::Pick p = {pick, f - late, usOf(f - late)};
    const uint8_t n = v.step(m, &p, pick > 0.0f ? 1 : 0, f, usOf(f), s, s.hits, o.e, bar);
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
        const float p = k == 0 ? VV::CUT : VV::CUT - 0.0001f;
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
            CHECK(o.pulse == 0.7f, "pHit exactly the cut: kept (out %g)", o.pulse);
            CHECK(o.us == usOf(10), "a held onset keeps its own frame's time (%u, expected %u)", o.us, usOf(10));
            CHECK(v.events(VV::KEPT_LATE) == 1 && v.events(VV::DROPPED) == 0, "counted kept late");
        } else {
            CHECK(o.pulse == 0.0f, "pHit just below the cut: dropped (out %g)", o.pulse);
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

// A pick after its candidate: judged with it while it's pending, at once when it is decided already.
static void testLatePick() {
    for (int late = 1; late <= 3; late++)
        for (int k = 0; k < 2; k++) {
            VV v;
            FakeScore s;
            step(v, VV::WAIT, s, 9);
            s.start(10);
            step(v, VV::WAIT, s, 10);
            Out o = step(v, VV::WAIT, s, 11, late == 1 ? 0.7f : 0.0f, 0.0f, 1);
            CHECK(o.pulse == 0.0f && v.holding() == (late == 1), "a pick 1 frame late waits for the decision");
            s.decide(k == 0 ? 0.9f : 0.01f);
            o = step(v, VV::WAIT, s, 12, late == 2 ? 0.7f : 0.0f, 0.0f, 2);
            if (late == 3) o = step(v, VV::WAIT, s, 13, 0.7f, 0.0f, 3);
            CHECK(o.pulse == (k == 0 ? 0.7f : 0.0f) && !v.holding(), "%d late: its candidate's score (out %g)", late, o.pulse);
            CHECK(k == 1 || o.us == usOf(10), "%d late: at its candidate's time (%u)", late, o.us);
            CHECK(v.events(VV::NOW_UNMATCHED) == 0 && v.events(k ? VV::DROPPED : VV::KEPT_LATE) == 1, "%d late: counted", late);
        }
    VV v;   // an old candidate's pick and a new candidate's in one frame
    FakeScore s;
    step(v, VV::WAIT, s, 9);
    s.start(10);
    step(v, VV::WAIT, s, 10);
    s.decide(0.9f);
    s.start(12);
    s.hits.onFrame(12);
    const VV::Pick two[2] = {{0.4f, 10, usOf(10)}, {0.8f, 12, usOf(12)}};
    VV::Emitted e;
    v.step(VV::WAIT, two, 2, 12, usOf(12), s, s.hits, e);
    CHECK(e.n == 1 && e.frame[0] == 10 && v.holding(), "the old one out, the new one held (%u)", e.n);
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

static bool near(float a, float b) { return std::fabs(a - b) < 0.05f; }

// The list at a run of frames, by logit.
struct Hits {
    HitHistory h;
    void push(uint32_t f, float logit) { h.onFrame(f), h.push(f, 1.0f / (1.0f + std::exp(-logit))); }
    VoteMemory::Recall recall(uint32_t f, float bar) const { return VoteMemory::recall(h, f, bar); }
};

static void testMemory() {
    {   // four bars found and averaged, the fifth not
        Hits m;
        const float x[5] = {9.0f, -1.0f, -2.0f, -3.0f, -4.0f};
        for (int k = 0; k < 5; k++) {
            m.push(1000 + 100 * k, x[k]);
            m.push(1040 + 100 * k, 5.0f);   // another sound between
        }
        const VoteMemory::Recall r = m.recall(1500, 100.0f);
        CHECK(r.n == 4 && near(r.mean, -2.5f), "4 bars, mean -2.5: %d, %g", r.n, r.mean);
        CHECK(near(VoteMemory::judge(-2.0f, r), -2.4f), "judged on the average of 5: %g", VoteMemory::judge(-2.0f, r));
        CHECK(VoteMemory::judge(1.0f, r) == 1.0f, "3.5 from the mean, past 2 SD (2.01): alone (%g)", VoteMemory::judge(1.0f, r));
        CHECK(VoteMemory::judge(-0.6f, r) < -2.0f, "1.9 from the mean: averaged (%g)", VoteMemory::judge(-0.6f, r));
        CHECK(m.recall(1520, 100.0f).n == 0, "20 frames off every one: none (%d)", m.recall(1520, 100.0f).n);
        CHECK(m.recall(1502, 100.0f).n == 4 && m.recall(1503, 100.0f).n == 0, "2 frames off found, 3 not");
        CHECK(m.recall(1500, 0.0f).n == 0, "no bar: none");
    }
    {   // the real repeat is 101.5 frames, the bar says 100: each step from the last one found
        Hits m;
        const uint32_t f[4] = {1000, 1102, 1203, 1305};
        for (int k = 0; k < 4; k++) m.push(f[k], -1.0f);
        CHECK(m.recall(1406, 100.0f).n == 4, "a bar 1.5 frames short links all 4: %d", m.recall(1406, 100.0f).n);
    }
    {   // a missing bar is stepped over
        Hits m;
        m.push(1000, 1.0f);
        m.push(1200, 2.0f);
        const VoteMemory::Recall r = m.recall(1300, 100.0f);
        CHECK(r.n == 2 && near(r.mean, 1.5f), "a gap stepped over: %d, %g", r.n, r.mean);
    }
    {   // the clamp
        Hits m;
        for (int k = 0; k < 300; k++) m.push(1000 + 10 * k, 50.0f);
        CHECK(near(m.recall(4000, 100.0f).mean, VoteMemory::CLAMP), "clamped: %g", m.recall(4000, 100.0f).mean);
        CHECK(near(VoteMemory::logitOf(VV::CUT), VV::LOGIT_CUT) && VoteMemory::logitOf(1.0f) > 10.0f &&
                  VoteMemory::logitOf(0.0f) < -10.0f, "logits finite at 0 and 1");
    }
}

static float pOf(float logit) { return 1.0f / (1.0f + std::exp(-logit)); }

static void testVoteMemory() {
    struct { float past, now; bool alone, with; const char* what; } C[] = {   // logits from the cut
        {1.0f, -0.4f, false, true, "below the cut, its repeats above: kept"},
        {-1.0f, 0.4f, true, false, "above the cut, its repeats below: dropped"},
        {-3.8f, 1.2f, true, true, "a clear score against its repeats: its own"},
        {3.2f, -1.8f, false, false, "a clear miss against its repeats: its own"}};
    for (const auto& c : C)
        for (int b = 0; b < 2; b++) {
            const float bar = b ? 100.0f : 0.0f;
            VV v;
            FakeScore s;
            step(v, VV::WAIT, s, 0, 0.0f, bar);
            for (int k = 0; k < 4; k++) {
                s.start(100 + 100 * k);
                step(v, VV::WAIT, s, 100 + 100 * k, 0.0f, bar);
                s.decide(pOf(VV::LOGIT_CUT + c.past));
                step(v, VV::WAIT, s, 102 + 100 * k, 0.0f, bar);
            }
            s.start(500);
            step(v, VV::WAIT, s, 500, 0.6f, bar);
            s.decide(pOf(VV::LOGIT_CUT + c.now));
            const Out o = step(v, VV::WAIT, s, 502, 0.0f, bar);
            CHECK((o.pulse > 0.0f) == (b ? c.with : c.alone), "%s (bar %g, out %g)", c.what, bar, o.pulse);
            CHECK(v.changed() == (b && c.with != c.alone ? 1u : 0u), "%s: changed %u", c.what, v.changed());
        }
    // the early keep: constant delayed parts of 0, so the early bound is the early part
    for (int b = 0; b < 2; b++) {
        const float bar = b ? 100.0f : 0.0f;
        VV v;
        FakeScore s;
        step(v, VV::EARLY, s, 0, 0.0f, bar);
        for (int k = 0; k < VV::Q_WARMUP + 4; k++) {
            s.start(100 + 100 * k);
            step(v, VV::EARLY, s, 100 + 100 * k, 0.0f, bar);
            s.decide(pOf(VV::LOGIT_CUT - 1.0f), 0.0f);
            step(v, VV::EARLY, s, 102 + 100 * k, 0.0f, bar);
        }
        const uint32_t f = 100 + 100 * (VV::Q_WARMUP + 4);
        s.start(f, true, VV::LOGIT_CUT + 0.4f);
        const Out o = step(v, VV::EARLY, s, f, 0.6f, bar);
        CHECK(v.holding() == (b == 1) && (o.pulse > 0.0f) == (b == 0),
              "an early keep its repeats doubt is held (bar %g, out %g)", bar, o.pulse);
    }
}

int main() {
    testMemory();
    testVoteMemory();
    testWait();
    testUnmatched();
    testLatePick();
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
