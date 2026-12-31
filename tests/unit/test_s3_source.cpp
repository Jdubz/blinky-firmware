/**
 * RhythmSignals' host-only switches for the snare memory by PL (plan 4.28, 7 item 5; built with
 * -DBLINKY_HOST_HARNESS, as the tracker harness is): the events S3 learns (s3Events), the replayed S1 re-open
 * (reopenHook) and the replayed snare normaliser restarts (restartReplay). Known answers, each with a must-fail mutant
 * (RS_HOST_MUTANT 1-4, pr-validation.yml builds each and requires a failure):
 *
 *   1. S3_HIGH: S3 learns the high-band events, half a cycle after the kicks, not the kicks (mutant 1: the kicks).
 *   2. reopenHook: S1 takes the hook's re-open, not its own: a hook that refuses every re-open delays the switch to
 *      the full window (mutant 2: the hook is ignored, the re-open fires).
 *   3. restartReplay: with the replay set, S3's own 30 s silence reset doesn't restart the snare normaliser, and the
 *      replay's call does (mutant 3: S3's reset restarts it too).
 *   4. S3_SNARE: the high-band picker's events stay out of the high ring (it holds the snare events): S2's merged vote
 *      reads the kicks alone (mutant 4: the high events go in as well).
 *  And the chip's build (no BLINKY_HOST_HARNESS) has none of it: tests/unit/test_rhythm_signals.cpp runs without it.
 *
 * Compile and run:
 *   g++ -std=c++17 -O1 -DBLINKY_HOST_HARNESS -I blinky-things tests/unit/test_s3_source.cpp -o build/test_s3_source
 */
#include <cstdint>
#include <cstdio>

#ifndef BLINKY_HOST_HARNESS
#error "the host switches exist only in the host build: compile with -DBLINKY_HOST_HARNESS"
#endif
#ifndef ARDUINO_ARCH_NRF52
#define ARDUINO_ARCH_NRF52 1   // hal/Platform.h: RhythmSignals owns the snare score; the host builds the nRF52840's
#endif
#include "audio/RhythmSignals.h"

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

static void resetSwitches() {
    RhythmSignals::s3Events = RhythmSignals::S3_KICKS;
    RhythmSignals::reopenHook = nullptr;
    RhythmSignals::restartReplay = nullptr;
    RhythmSignals::newTrackHook = nullptr;
}

// A kick at each cycle's start and a high-band hit 15 frames in (the real pickers, onFrame), cycles of 30 frames, no
// decisions (no lock: every cycle is scored). Returns the frame offset of S3's most-learned bin.
static float learnedOffset(uint8_t events) {
    resetSwitches();
    RhythmSignals::s3Events = events;
    RhythmSignals r;
    for (uint32_t f = 0; f < 1500; f++) {
        if (f % 30 == 0) r.onCycle(HitHistory(), f, 0.0f, 30.0f);
        const bool on = f % 30 == 0, hi = f % 30 == 15;
        r.onFrame(f, on ? 0.5f : 0.0f, hi ? 0.05f : 0.0f, (on || hi) ? 50.0f : 0.0f);
    }
    const int nb = r.s3Bins();
    int best = 0;
    for (int i = 1; i < nb; i++)
        if (r.s3Alpha(i) > r.s3Alpha(best)) best = i;
    resetSwitches();
    return nb > 0 ? 30.0f * best / nb : -1.0f;
}

static void testS3LearnsTheChosenEvents() {
    const float kicks = learnedOffset(RhythmSignals::S3_KICKS), high = learnedOffset(RhythmSignals::S3_HIGH);
    CHECK(kicks == 0.0f, "S3 on the kicks learns the cycle's start: offset %f", kicks);
    CHECK(high > 13.0f && high < 17.0f, "S3 on the high-band events learns 15 frames in: offset %f", high);
}

// plan 4.5's re-open scenario (test_rhythm_signals.cpp reopenSwitchFrame, cycles on the lock): S1 re-opens and
// switches about 120 frames after the change. With a hook refusing every re-open it waits for the full window.
static int hookCalls = 0;
static bool refuse(uint32_t, bool) { hookCalls++; return false; }

static uint32_t switchAfterChange(bool (*hook)(uint32_t, bool)) {
    resetSwitches();
    RhythmSignals::reopenHook = hook;
    RhythmSignals r;
    const uint32_t T = 3090;
    const float str[3] = {0.5f, 0.5f, 0.5f};
    uint32_t out = 0;
    for (uint32_t f = 0; f < 4500 && !out; f++) {
        const uint32_t c = f / 30;
        const bool kick = f < 3000 ? f % 30 == 0 : f % 30 == (c % 2 ? 10u : 20u);
        r.onFrame(f, kick ? 1.0f : 0.0f, 0.0f, kick ? 20.0f : 0.0f);
        const float g = f <= T ? 30.0f : 45.0f;
        const int lag[3] = {static_cast<int>(g), static_cast<int>(g), static_cast<int>(g)};
        if (f % 6 == 0) r.onDecision(f, g, lag, str);
        if (f % 30 == 0) r.onCycle(HitHistory(), f, 0.0f, 30.0f);
        if (r.switches() > 0) out = f - T;
    }
    resetSwitches();
    return out;
}

static void testReopenHookDecides() {
    const uint32_t own = switchAfterChange(nullptr);
    hookCalls = 0;
    const uint32_t refused = switchAfterChange(refuse);
    CHECK(own > 0 && own <= 160, "S1's own re-open: switch %u frames after the change (want <= 160)", own);
    CHECK(refused >= 230, "a hook refusing the re-open: switch %u frames after (want the full window, >= 230)", refused);
    CHECK(hookCalls > 500, "the hook is asked at every decision: %d calls", hookCalls);
}

// Locked kicks every 30 frames for 3000 frames, then `silence` frames without a kick (cycles of 45 frames off the
// lock): S3's 30 s silence reset is its new-track signal (test_rhythm_signals.cpp snareRestartAfterSilence).
static uint32_t replayAt = 0;
static int replayCalls = 0;
static bool replay(uint32_t frame) { replayCalls++; return frame == replayAt; }

static bool restartAfterSilence(bool (*rr)(uint32_t), uint32_t at) {
    resetSwitches();
    RhythmSignals::restartReplay = rr;
    replayAt = at;
    RhythmSignals r;
    const int lag[3] = {30, 30, 30};
    const float str[3] = {0.5f, 0.5f, 0.5f};
    for (uint32_t f = 0; f < 3000; f++) {
        const bool kick = f % 30 == 0;
        r.onFrame(f, kick ? 1.0f : 0.0f, 0.0f, kick ? 20.0f : 0.0f);
        if (f % 6 == 0) r.onDecision(f, 30.0f, lag, str);
        if (f % 30 == 0) r.onCycle(HitHistory(), f, 0.0f, 30.0f);
    }
    for (uint32_t f = 3000; f < 3000 + 2190; f++) {
        r.onFrame(f, 0.0f, 0.0f, 0.0f);
        if ((f - 3000) % 45 == 0) r.onCycle(HitHistory(), f, 0.0f, 45.0f);
    }
    const bool pending = r.snare().restartPending();
    resetSwitches();
    return pending;
}

static void testRestartReplayOwnsTheRestarts() {
    CHECK(restartAfterSilence(nullptr, 0), "S3's own silence reset restarts the snare normaliser");
    replayCalls = 0;
    CHECK(!restartAfterSilence(replay, 1), "with the replay set, S3's own reset doesn't restart it");
    CHECK(replayCalls > 100, "the replay is asked at every cycle call: %d", replayCalls);
    CHECK(restartAfterSilence(replay, 3000 + 45 * 10), "the replay's call restarts it");
}

// Kicks every 30 frames with a high-band hit 15 frames after each (testKickHighVoteAndEvidence's input): the merged
// vote is 15 with the high events in the ring, 30 when the ring holds only the snare events (none here).
static float voteWith(uint8_t events) {
    resetSwitches();
    RhythmSignals::s3Events = events;
    RhythmSignals r;
    for (uint32_t f = 1; f <= 300; f++) {
        const bool on = f % 30 == 0, hi = (f + 15) % 30 == 0 && f > 15;
        r.onFrame(f, on ? 0.5f : 0.0f, hi ? 0.05f : 0.0f, (on || hi) ? 50.0f : 0.0f);
    }
    const float v = r.kickHighVote(300);
    resetSwitches();
    return v;
}

static void testSnareModeKeepsHighEventsOut() {
    const float kicks = voteWith(RhythmSignals::S3_KICKS), snare = voteWith(RhythmSignals::S3_SNARE);
    CHECK(kicks == 15.0f, "the high events in the ring: merged vote %f (want 15)", kicks);
    CHECK(snare == 30.0f, "S3 on the snare events: the high ring holds none of the high events, vote %f (want 30)", snare);
}

int main() {
    testS3LearnsTheChosenEvents();
    testReopenHookDecides();
    testRestartReplayOwnsTheRestarts();
    testSnareModeKeepsHighEventsOut();
    if (failures) {
        std::printf("%d S3 source check(s) failed\n", failures);
        return 1;
    }
    std::printf("all S3 source checks passed\n");
    return 0;
}
