#pragma once
#include <stdint.h>

/**
 * LoadGovernor — keeps the audio listener inside its frame budget by shedding work in a fixed
 * order, so an overloaded listener degrades instead of dropping audio or resetting the chip.
 *
 * Why: on the ESP32-S3 the listener has core 0 to itself. Calibrated on the test chip
 * (blinky-firmware#188, `listener burn`): its own work is ~4.3 ms of every 16 ms spectral frame;
 * ~11 ms more fits; at ~12 ms more the mic DMA overruns and samples are lost, and a core held
 * at 100% for the task watchdog's 5 s resets the chip (it watches both idle tasks). A heavier
 * onset NN is about to take most of that room, and its cost varies with the model. Nothing
 * reacted to an overload before this.
 *
 * Input, once per listener step: the step's cost, the spectral frames it processed, and the
 * frames' worth of mic samples that were already waiting when it started (1 = up to date; a
 * DMA buffer is one frame on the ESP32-S3). The cost per frame is smoothed (EMA over
 * kEmaShift: ~16 frames, 0.25 s).
 *
 * Levels, each shedding everything the one before does:
 *   Full         everything runs.
 *   HalfExpensive  the detector's expensive per-frame work (the onset NN; `listener burn`,
 *                which stands in for it) runs on every other frame. The NN's input window still
 *                takes every frame (AudioTracker), only inference is skipped.
 *   DeferTempo   tempo decisions start every other ACF cycle (200 ms instead of 100 ms); a
 *                decision already running finishes on its own schedule.
 *   Shed         no expensive per-frame work, and the listener yields one tick after each
 *                step so the core's idle task runs (the watchdog never sees a hung core).
 * Never shed: the mic, the spectral front end, onset detection's cheap path, the rhythm
 * buffers, the publish. Losing those is losing audio.
 *
 * Raise one level when the smoothed cost passes kRaisePermille of the frame period, or the
 * backlog reaches kBacklogFrames; then hold kRaiseHoldFrames so the shed work shows up in the
 * average before raising again (a backlog that is still growing raises through the hold). Lower one level after a calm stretch (cost below
 * kLowerPermille, 67.5%: just under the raise line, so the level below is tried as soon as
 * it might fit) of kCalmFrames (1 s). With a wider gap a shed level could stick: level 1 costs
 * base + E/2, which stays above 50% for a 5.4–6.8 ms E even though Full (base + E) fits.
 *
 * The narrow gap means a level below that doesn't fit is found by trying it: it goes hot and
 * the governor raises again. So stepping down backs off:
 * a raise within kReboundFrames (4 s) of a lower doubles the calm stretch needed (to at most
 * kMaxCalmFrames, 32 s), and kResetFrames (60 s) without a raise resets it. Each probe of the
 * level below costs at most one hold (16 frames) above budget, and they come at most every
 * 32 s once it has learned. (tests/unit/test_load_governor.cpp sweeps E: under 1% of frames
 * over budget once settled, never a longer run than one hold.)
 *
 * Platform-free (host tests: tests/unit/test_load_governor.cpp).
 */
class LoadGovernor {
public:
    enum Level : uint8_t { Full = 0, HalfExpensive = 1, DeferTempo = 2, Shed = 3 };
    static constexpr int kLevels = 4;

    static constexpr uint32_t kFramePeriodUs = 16000;   // 256 samples at 16 kHz
    static constexpr uint32_t kRaisePermille = 750;
    static constexpr uint32_t kLowerPermille = 675;
    static constexpr uint32_t kCalmFrames = 62;         // ~1 s of frames
    static constexpr uint32_t kRaiseHoldFrames = 16;    // one EMA time constant
    static constexpr uint32_t kBacklogFrames = 3;       // 2 frames late
    static constexpr int kEmaShift = 4;                 // EMA weight 1/16 per frame
    static constexpr uint32_t kReboundFrames = 250;     // ~4 s: a raise this soon after a lower
    static constexpr uint32_t kMaxCalmFrames = 2000;    // ~32 s: the longest calm stretch needed
    static constexpr uint32_t kResetFrames = 3750;      // ~60 s without a raise: back to 1 s

    struct Stats {
        uint32_t framesAt[kLevels] = {0, 0, 0, 0};  // frames processed at each level
        uint32_t raises = 0;
        uint32_t lowers = 0;
        uint32_t backlogRaises = 0;   // raises triggered by backlog rather than cost
        uint32_t maxBacklog = 0;      // frames' worth of samples waiting, the worst seen
        uint32_t calmNeeded = kCalmFrames;  // the calm stretch a lower needs now (backoff)
    };

    // One listener step: its cost (us), the frames it processed, and the frames' worth of mic
    // samples waiting when it started. A step with no frame changes nothing.
    void noteStep(uint32_t costUs, uint32_t frames, uint32_t backlogFrames) {
        if (pinned_) return;
        if (backlogFrames > stats_.maxBacklog) stats_.maxBacklog = backlogFrames;
        if (frames == 0) return;
        stats_.framesAt[level_] += frames;
        frameCount_ += frames;
        if (frameCount_ - lastRaiseAt_ >= kResetFrames) stats_.calmNeeded = kCalmFrames;
        const uint32_t perFrame = costUs / frames;
        // EMA in us << kEmaShift: one update per step, weighted by its frames (capped, so a
        // catch-up step can't swamp the average).
        const uint32_t n = frames < 4 ? frames : 4;
        for (uint32_t i = 0; i < n; i++) emaScaled_ += perFrame - (emaScaled_ >> kEmaShift);
        if (holdFrames_ > frames) {
            holdFrames_ -= frames;
        } else {
            holdFrames_ = 0;
        }

        const uint32_t ema = emaUs();
        const bool backlog = backlogFrames >= kBacklogFrames;
        const bool hot = ema > kFramePeriodUs * kRaisePermille / 1000;
        // A backlog still growing since the last raise doesn't wait out the hold: the queue
        // would overflow the mic's ring first (a load far past the budget, from Full).
        const bool growing = backlog && backlogFrames > backlogAtRaise_;
        if ((hot || backlog) && (holdFrames_ == 0 || growing) && level_ < Shed) {
            level_ = static_cast<Level>(level_ + 1);
            stats_.raises++;
            if (stats_.lowers > 0 && frameCount_ - lastLowerAt_ < kReboundFrames) {
                const uint32_t doubled = stats_.calmNeeded * 2;
                stats_.calmNeeded = doubled < kMaxCalmFrames ? doubled : kMaxCalmFrames;
            }
            lastRaiseAt_ = frameCount_;
            backlogAtRaise_ = backlogFrames;
            if (backlog && !hot) stats_.backlogRaises++;
            holdFrames_ = kRaiseHoldFrames;
            calmFrames_ = 0;
            return;
        }
        if (ema < kFramePeriodUs * kLowerPermille / 1000 && !backlog) {
            calmFrames_ += frames;
            if (calmFrames_ >= stats_.calmNeeded && level_ > Full) {
                level_ = static_cast<Level>(level_ - 1);
                stats_.lowers++;
                lastLowerAt_ = frameCount_;
                calmFrames_ = 0;
            }
        } else {
            calmFrames_ = 0;
        }
    }

    // What to shed at this level (AudioTracker::setLoadShed takes the first three; for
    // halfExpensive the tracker keeps at least one frame between two that run the work).
    bool halfExpensive() const { return level_ == HalfExpensive || level_ == DeferTempo; }
    bool noExpensive() const { return level_ == Shed; }
    bool deferTempo() const { return level_ >= DeferTempo; }
    bool mustYield() const { return level_ == Shed; }

    // A bench switch (`listener gov off`): hold Full and stop reacting, to measure an
    // ungoverned listener. Releasing it resumes from Full.
    void pin(bool on) {
        pinned_ = on;
        if (on) {
            level_ = Full;
            calmFrames_ = holdFrames_ = 0;
        }
    }
    bool pinned() const { return pinned_; }

    Level level() const { return level_; }
    uint32_t emaUs() const { return emaScaled_ >> kEmaShift; }
    const Stats& stats() const { return stats_; }

private:
    Level level_ = Full;
    uint32_t emaScaled_ = 0;
    uint32_t calmFrames_ = 0;
    uint32_t holdFrames_ = 0;
    uint32_t frameCount_ = 0;    // frames seen since boot (wraps after ~2 years at 62.5 Hz)
    uint32_t lastRaiseAt_ = 0;
    uint32_t lastLowerAt_ = 0;
    uint32_t backlogAtRaise_ = 0;
    bool pinned_ = false;
    Stats stats_;
};
