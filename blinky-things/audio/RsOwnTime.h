#pragma once

#include <stdint.h>

/**
 * RsOwnTime - RhythmSignals' own time per spectral frame (json info rsCleanUs, rsStageCleanUs,
 * rsCleanMaxUs, rsCleanPct, rsIntPct; coupled-rhythm plan L6, R6).
 *
 * Wall time (rsUs) counts the interrupts that land in a timed span (PDM DMA, the frame clock, USB,
 * the SoftDevice): other code's time. The chip says which spans one landed in
 * (ISystemTime::costExceptions). #320 took the code's own time as the mean of the frames none
 * landed in. That is biased low: a long span is preempted more often, so the frames that carry
 * the heavy stages (a decision's S1/S2, a cycle's S3) were dropped more, and the clean frames were
 * mostly the light ones. On the box the decision stage's own time came out at 33 % of its wall
 * time against 41-51 % for the others.
 *
 * Here each stage keeps its own count: every call (a timed span it ran in) over all frames, and
 * the calls and ticks of the spans no interrupt landed in. A stage's own time per frame is its
 * clean mean per call times its calls per frame; the total is their sum. A stage that ran in the
 * window but never in a clean span has no own time: it is unknown (stageKnown() false; json null),
 * and so is the total, never a guess. What is left of the bias: within one stage, a longer call is
 * still preempted more often than a shorter one.
 *
 * The window closes on the frame and the time a CostWindow given the same frames would close on
 * (COST_WINDOW_MS after its start, on the frame that crosses it), so it covers the frames rsUs's
 * window does. Before the first window closes every figure is 0.
 *
 * Pure (no Arduino): tests/unit/test_rs_own_time.cpp.
 */
template <int Stages, uint32_t WindowMs>
struct RsOwnTime {
    static_assert(Stages > 0 && Stages <= 16, "the unknown-stage mask is 16 bits");

    // One timed span's share of a stage: its ticks, and whether an interrupt landed in the span.
    void span(int stage, uint32_t ticks, bool clean) {
        calls_[stage]++;
        if (clean) {
            cleanCalls_[stage]++;
            cleanTicks_[stage] += ticks;
        }
    }

    // A frame ends: its wall time (us), whether every span in it was clean, the clock's ticks per
    // us, the time (ms).
    void frame(bool clean, uint32_t frameUs, uint32_t ticksPerUs, uint32_t nowMs) {
        frames_++;
        if (clean) {
            cleanFrames_++;
            if (frameUs > cleanMax_) cleanMax_ = frameUs;
        }
        if (nowMs - startMs_ < WindowMs) return;
        // frames_ >= 1: this frame just counted. Sums in 64 bits: ticks x calls.
        const uint64_t div = static_cast<uint64_t>(frames_) * ticksPerUs;
        uint64_t ownTicks = 0;  // per frame x frames x ticksPerUs, summed over the stages
        unknown_ = 0;
        for (int k = 0; k < Stages; k++) {
            stageOwnUs_[k] = 0;
            if (calls_[k] == 0) continue;
            if (cleanCalls_[k] == 0) {
                unknown_ |= static_cast<uint16_t>(1u << k);
                continue;
            }
            const uint64_t t = static_cast<uint64_t>(cleanTicks_[k]) * calls_[k] / cleanCalls_[k];
            stageOwnUs_[k] = static_cast<uint32_t>(t / div);
            ownTicks += t;
        }
        ownUs_ = static_cast<uint32_t>(ownTicks / div);
        cleanPct_ = (cleanFrames_ * 100u + frames_ / 2u) / frames_;
        cleanMaxUs_ = cleanMax_;
        closed_ = true;
        frames_ = cleanFrames_ = cleanMax_ = 0;
        for (int k = 0; k < Stages; k++) calls_[k] = cleanCalls_[k] = cleanTicks_[k] = 0;
        startMs_ = nowMs;
    }

    // The last closed window.
    uint32_t ownUs() const { return ownUs_; }  // valid when known()
    bool known() const { return unknown_ == 0; }
    uint32_t stageOwnUs(int k) const { return stageOwnUs_[k]; }  // valid when stageKnown(k)
    bool stageKnown(int k) const { return (unknown_ & (1u << k)) == 0; }
    uint32_t cleanMaxUs() const { return cleanMaxUs_; }  // the longest frame no interrupt landed in
    uint32_t cleanPct() const { return cleanPct_; }      // share of frames none landed in, rounded
    uint32_t interruptedPct() const { return closed_ ? 100u - cleanPct_ : 0u; }

private:
    // the open window
    uint32_t frames_ = 0, cleanFrames_ = 0, cleanMax_ = 0;
    uint32_t calls_[Stages] = {0}, cleanCalls_[Stages] = {0}, cleanTicks_[Stages] = {0};
    uint32_t startMs_ = 0;
    // the last closed window
    bool closed_ = false;
    uint16_t unknown_ = 0;  // bit k: stage k ran, never in a clean span
    uint32_t ownUs_ = 0, cleanMaxUs_ = 0, cleanPct_ = 0;
    uint32_t stageOwnUs_[Stages] = {0};
};
