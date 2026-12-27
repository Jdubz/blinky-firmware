#pragma once

#include <atomic>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "../../audio/AudioControl.h"
#include "../../audio/PhaseClock.h"

/**
 * AudioBus — the handoff from the audio listener to the renderer
 * (docs/NEXTGEN_ESP32S3_PLAN.md, "Architecture"; docs/ESP32_REFACTOR_PLAN.md, "AudioBus").
 *
 *   AudioBus<false>  inline: listener and renderer take turns on one task (the
 *                    single-task profile; both chips run the audio as a task). read() is the tracker's own
 *                    AudioControl, by reference: nothing is copied and nothing changes.
 *   AudioBus<true>   concurrent: the listener runs as a task (on its own core) and publishes
 *                    one Frame per step; the renderer reads it on its own clock. Neither side
 *                    ever waits for the other.
 *
 * Concurrent mode, in detail:
 *   - Snapshot through a seqlock (the writer makes the sequence odd, writes, makes it even;
 *     a reader retries while it is odd or changed under it). The frame is copied as relaxed
 *     atomic words between the sequence loads and fences, the form Boehm shows correct in
 *     the C++ memory model ("Can seqlocks get along with programming language memory
 *     models?", MSPC 2012), so the race is defined behaviour, not a benign data race.
 *   - Bounded read: at most kReadAttempts tries; if none is consistent (the writer is mid-
 *     publish, or stalled there), the renderer keeps its last complete frame. Counted.
 *   - Onsets are events, not values: the listener counts them (onsetSeq) and keeps the last
 *     kOnsetRing strengths. The renderer emits ONE onset per draw when onsetSeq has moved,
 *     at the maximum strength over the sequence numbers it skipped, so a slower renderer
 *     loses none and a faster one doubles none (AudioControl.h: exactly one non-zero onset
 *     per hit). Compares are wrap-safe (int32_t of the 32-bit difference).
 *   - Between frames the renderer carries the two clock-driven fields forward, as the inline
 *     path does by reading right after the update: the phase along the sample clock
 *     (PhaseClock::outputPhase, #260) and the pulse envelope's decay (pulseDecayMs).
 *   - Stale audio: when the newest frame is older than kStaleMs (listener stalled, crashed or
 *     stopped), the renderer runs organic mode: what the tracker outputs in silence (smolder
 *     energy, no pulse, onset, PLP pulse or rhythm), phase and beatCount held. Each episode is
 *     reported once (takeStaleChange()); a frozen audio core never freezes the visuals.
 */

// What the listener publishes each step.
struct AudioFrame {
    AudioControl control;      // continuous fields; control.onset is not read (onsets below)
    uint32_t publishMs;        // millis() when published
    uint32_t onsetSeq;         // onsets since boot (wraps)
    static constexpr int kOnsetRing = 8;
    float onsetStrength[kOnsetRing];  // strength of onset n at [n % kOnsetRing]
    uint32_t onsetUs[kOnsetRing];     // when onset n happened (micros()) at [n % kOnsetRing]
    float periodFrames;        // rhythm period (spectral frames): carries the phase forward
    float pulseDecayMs;        // pulse envelope time constant: carries the pulse forward
};

template <bool Concurrent>
class AudioBus;

// ---------------------------------------------------------------------------
// Inline: a direct reference to the tracker's AudioControl.
// ---------------------------------------------------------------------------
template <>
class AudioBus<false> {
public:
    static constexpr bool kConcurrent = false;
    void attach(const AudioControl& source) { source_ = &source; }
    const AudioControl& read(uint32_t /*nowMs*/) { return *source_; }

private:
    const AudioControl* source_ = nullptr;
};

// ---------------------------------------------------------------------------
// Concurrent: seqlock snapshot + onset sequence numbers.
// ---------------------------------------------------------------------------
template <bool Concurrent>
class AudioBus {
    static_assert(Concurrent, "AudioBus<false> is the inline specialization");

public:
    static constexpr bool kConcurrent = true;
    static constexpr int kReadAttempts = 3;
    static constexpr uint32_t kStaleMs = 200;
    static constexpr int kOnsetRing = AudioFrame::kOnsetRing;

    struct Stats {
        uint32_t published;        // frames the listener published
        uint32_t reads;            // read() calls
        uint32_t readsKept;        // reads with no consistent copy in kReadAttempts: last frame kept
        uint32_t onsetsDelivered;  // draws that carried an onset
        uint32_t onsetsMerged;     // onsets folded into another draw's onset (renderer slower)
        uint32_t onsetsPastRing;   // of those, beyond the ring: counted, strength unknown
        uint32_t staleEpisodes;    // times the renderer entered organic mode
        uint32_t onsetSeq;         // the listener's onset count, as last read
        uint32_t consumedSeq;      // onsets the renderer has accounted for
        uint32_t ageMs;            // age of the newest frame at the last read
        bool stale;
    };

    // --- Listener side (one writer) ---
    void publish(const AudioFrame& f) {
        beginPublish();
        finishPublish(f);
    }
    // publish() in two halves, so a test can stall the writer mid-publish (sequence odd).
    void beginPublish() {
        const uint32_t s = seq_.load(std::memory_order_relaxed);
        seq_.store(s + 1, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
    }
    void finishPublish(const AudioFrame& f) {
        uint32_t w[kWords];
        memcpy(w, &f, sizeof(f));
        for (size_t i = 0; i < kWords; i++) words_[i].store(w[i], std::memory_order_relaxed);
        const uint32_t s = seq_.load(std::memory_order_relaxed);
        seq_.store(s + 1, std::memory_order_release);
        published_.store(published_.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
    }

    // --- Renderer side (one reader) ---
    const AudioControl& read(uint32_t nowMs) {
        stats_.reads++;
        AudioFrame f;
        Copy got = Copy::Busy;
        for (int i = 0; i < kReadAttempts && got == Copy::Busy; i++) got = tryRead(f);
        if (got == Copy::Got) {
            last_ = f;
            haveFrame_ = true;
        } else if (got == Copy::Busy) {
            stats_.readsKept++;
        }
        stats_.published = published_.load(std::memory_order_relaxed);

        // nowMs is the time the frame is rendered for (RenderClock), which can be before the
        // newest publish (a render for a slot the loop reached late): that is age 0, not a
        // wrapped 49-day age that would read as stale.
        const int32_t signedAge = haveFrame_ ? static_cast<int32_t>(nowMs - last_.publishMs) : 0;
        const uint32_t age = haveFrame_ ? (signedAge > 0 ? static_cast<uint32_t>(signedAge) : 0u) : UINT32_MAX;
        stats_.ageMs = age;
        const bool stale = !haveFrame_ || age > kStaleMs;
        if (stale != stats_.stale) {
            stats_.stale = stale;
            if (stale && haveFrame_) stats_.staleEpisodes++;
            staleChanged_ = true;
        }
        if (stale) {
            organic(nowMs);
            return out_;
        }

        out_ = last_.control;
        // Carry the clock-driven fields from publish time to now.
        const uint32_t samplesAhead = age * (SpectralConstants::SAMPLE_RATE / 1000);
        out_.phase = PhaseClock::outputPhase(last_.control.phase, samplesAhead, last_.periodFrames);
        if (last_.pulseDecayMs > 0.0f && age > 0) {
            out_.pulse = last_.control.pulse * expf(-static_cast<float>(age) / last_.pulseDecayMs);
            if (out_.pulse < 0.01f) out_.pulse = 0.0f;  // the tracker's own floor
        }
        out_.onset = takeOnset(out_.onsetUs);
        return out_;
    }

    // --- Any other reader (the LED transmit task's late hit layer) ---
    // The newest onset the listener has published (sequence number, strength, time), from a
    // consistent copy; false if none could be read. Reads only the shared words: safe beside
    // read() on another task.
    bool peekNewestOnset(uint32_t& seq, float& strength, uint32_t& us) const {
        AudioFrame f;
        for (int i = 0; i < kReadAttempts; i++) {
            if (tryRead(f) == Copy::Got) {
                seq = f.onsetSeq;
                strength = f.onsetStrength[seq % kOnsetRing];
                us = f.onsetUs[seq % kOnsetRing];
                return true;
            }
        }
        return false;
    }
    // The onsets the renderer's frames have consumed (its last read): a newer one is a hit the
    // body hasn't drawn yet.
    uint32_t bodySeq() const { return bodySeq_.load(std::memory_order_acquire); }

    // True once after the renderer enters or leaves organic mode (the caller logs it).
    bool takeStaleChange() {
        const bool c = staleChanged_;
        staleChanged_ = false;
        return c;
    }
    const Stats& stats() const { return stats_; }

private:
    static constexpr size_t kWords = (sizeof(AudioFrame) + 3) / 4;
    static_assert(sizeof(AudioFrame) % 4 == 0, "AudioFrame must be whole 32-bit words");

    enum class Copy : uint8_t { Got, Busy, Empty };

    // One attempt. Busy: the writer was mid-publish or published under us. Empty: nothing
    // published yet (not a failed read).
    Copy tryRead(AudioFrame& f) const {
        if (published_.load(std::memory_order_relaxed) == 0) return Copy::Empty;
        const uint32_t s1 = seq_.load(std::memory_order_acquire);
        if (s1 & 1u) return Copy::Busy;
        uint32_t w[kWords];
        for (size_t i = 0; i < kWords; i++) w[i] = words_[i].load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint32_t s2 = seq_.load(std::memory_order_relaxed);
        if (s1 != s2) return Copy::Busy;
        memcpy(&f, w, sizeof(f));
        return Copy::Got;
    }

    // One onset per draw: the strongest of the ones since the last draw that carried one, and
    // when it happened (us).
    float takeOnset(uint32_t& us) {
        us = 0;
        const uint32_t seq = last_.onsetSeq;
        stats_.onsetSeq = seq;
        if (!onsetSynced_) {  // the first frame: onsets before it are not this renderer's
            consumedSeq_ = seq;
            onsetSynced_ = true;
            bodySeq_.store(consumedSeq_, std::memory_order_release);
        }
        const int32_t pending = static_cast<int32_t>(seq - consumedSeq_);
        if (pending <= 0) {  // nothing new (a negative value can't come from one writer)
            stats_.consumedSeq = consumedSeq_;
            return 0.0f;
        }
        const uint32_t inRing = pending < kOnsetRing ? static_cast<uint32_t>(pending) : kOnsetRing;
        float strongest = 0.0f;
        for (uint32_t k = 0; k < inRing; k++) {
            const float s = last_.onsetStrength[(seq - k) % kOnsetRing];
            if (s > strongest) {
                strongest = s;
                us = last_.onsetUs[(seq - k) % kOnsetRing];
            }
        }
        stats_.onsetsDelivered++;
        stats_.onsetsMerged += static_cast<uint32_t>(pending) - 1;
        stats_.onsetsPastRing += static_cast<uint32_t>(pending) - inRing;
        consumedSeq_ = seq;
        stats_.consumedSeq = consumedSeq_;
        bodySeq_.store(consumedSeq_, std::memory_order_release);
        return strongest;
    }

    // What the tracker outputs in silence, with the rhythm clock held where it was.
    void organic(uint32_t nowMs) {
        const float phase = haveFrame_ ? last_.control.phase : 0.0f;
        const uint16_t beats = haveFrame_ ? last_.control.beatCount : 0;
        out_ = AudioControl();
        out_.energy = AudioControl::smolderEnergy(nowMs);
        out_.phase = phase;
        out_.beatCount = beats;
        // Onsets that land while stale are merged into the first draw after recovery.
    }

    std::atomic<uint32_t> seq_{0};
    std::atomic<uint32_t> words_[kWords] = {};
    std::atomic<uint32_t> published_{0};
    std::atomic<uint32_t> bodySeq_{0};  // consumedSeq_, for the late hit layer (another task)

    // Reader-only state.
    AudioFrame last_ = {};
    AudioControl out_;
    bool haveFrame_ = false;
    bool onsetSynced_ = false;
    uint32_t consumedSeq_ = 0;
    bool staleChanged_ = false;
    Stats stats_ = {};
};
