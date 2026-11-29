#pragma once

#include <atomic>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/**
 * SettingsMailbox — how the console (the loop task) changes what the audio listener owns:
 * its tunables (AudioTracker, AdaptiveMic, SharedSpectralAnalysis fields) and compound
 * changes (defaults, `load`, slot reset). The listener applies them at its frame boundary,
 * between two update()s, so a frame never runs on half a change
 * (docs/ESP32_REFACTOR_PLAN.md, "AudioBus").
 *
 *   SettingsMailbox<false>  inline: the console and the listener take turns on one task, so
 *                           a write is written and a call is called, right away.
 *   SettingsMailbox<true>   concurrent: a single-producer (loop task), single-consumer
 *                           (listener task) ring of kSlots entries.
 *
 * Entries:
 *   - write(ptr, bytes, bits): a setting's new value (1, 2 or 4 bytes), asynchronous: the
 *     console replies at once, and peek() lets it show a value still waiting in the ring
 *     (so `set` then `get` reads back what was set).
 *   - call(fn, arg, timeoutMs): fn(arg) at the listener's frame boundary, while the console
 *     waits (bounded): the loop task is blocked, so fn may touch the renderer's state too.
 *     On timeout (listener stalled) the entry is withdrawn if the listener hasn't taken it,
 *     and the caller is told; it never runs late behind the caller's back.
 * A full ring or a timeout returns false; the caller reports it (nothing is dropped silently).
 *
 * Concurrent mode needs a sleep for the bounded wait: the platform supplies
 * Wait::sleepMs(uint32_t) and Wait::nowMs().
 */

template <bool Concurrent, class Wait = void>
class SettingsMailbox;

// ---------------------------------------------------------------------------
// Inline: right away.
// ---------------------------------------------------------------------------
template <class Wait>
class SettingsMailbox<false, Wait> {
public:
    static constexpr bool kConcurrent = false;
    bool write(void* ptr, uint8_t bytes, uint32_t bits) {
        memcpy(ptr, &bits, bytes);  // little-endian: the low bytes are the value
        return true;
    }
    bool peek(const void*, uint8_t, uint32_t&) const { return false; }
    bool call(void (*fn)(void*), void* arg, uint32_t /*timeoutMs*/) {
        fn(arg);
        return true;
    }
    void drain() {}
    bool idle() const { return true; }
    uint32_t refused() const { return 0; }
};

// ---------------------------------------------------------------------------
// Concurrent: SPSC ring, applied by the listener at its frame boundary.
// ---------------------------------------------------------------------------
template <bool Concurrent, class Wait>
class SettingsMailbox {
    static_assert(Concurrent, "SettingsMailbox<false> is the inline specialization");

public:
    static constexpr bool kConcurrent = true;
    static constexpr uint32_t kSlots = 16;  // power of two

    // --- Producer: the loop task (console) ---
    bool write(void* ptr, uint8_t bytes, uint32_t bits) {
        Entry* e = claim();
        if (!e) return false;
        e->kind = Kind::Write;
        e->ptr = ptr;
        e->bytes = bytes;
        e->bits = bits;
        e->fn = nullptr;
        e->arg = nullptr;
        e->state.store(kQueued, std::memory_order_relaxed);
        commit();
        return true;
    }

    // The newest value waiting for ptr, if any (producer side only).
    bool peek(const void* ptr, uint8_t bytes, uint32_t& bits) const {
        const uint32_t tail = tail_.load(std::memory_order_acquire);
        const uint32_t head = head_.load(std::memory_order_relaxed);
        bool found = false;
        for (uint32_t i = tail; i != head; i++) {
            const Entry& e = ring_[i % kSlots];
            if (e.kind == Kind::Write && e.ptr == ptr && e.bytes == bytes) {
                bits = e.bits;
                found = true;  // keep going: the newest wins
            }
        }
        return found;
    }

    bool call(void (*fn)(void*), void* arg, uint32_t timeoutMs) {
        Entry* e = claim();
        if (!e) return false;
        e->kind = Kind::Call;
        e->ptr = nullptr;
        e->bytes = 0;
        e->bits = 0;
        e->fn = fn;
        e->arg = arg;
        e->state.store(kQueued, std::memory_order_relaxed);
        commit();
        const uint32_t t0 = Wait::nowMs();
        for (;;) {
            const uint8_t st = e->state.load(std::memory_order_acquire);
            if (st == kDone) return true;
            if (Wait::nowMs() - t0 >= timeoutMs) {
                uint8_t expect = kQueued;
                // Withdraw it if the listener hasn't taken it; if it has, it is running now
                // and finishes in one frame's work: wait for that.
                if (e->state.compare_exchange_strong(expect, kWithdrawn, std::memory_order_acq_rel)) {
                    refused_++;
                    return false;
                }
                while (e->state.load(std::memory_order_acquire) != kDone) Wait::sleepMs(1);
                return true;
            }
            Wait::sleepMs(1);
        }
    }

    // True when the listener has applied everything posted (producer side).
    bool idle() const {
        return tail_.load(std::memory_order_acquire) == head_.load(std::memory_order_relaxed);
    }
    uint32_t refused() const { return refused_; }

    // --- Consumer: the listener, at its frame boundary ---
    void drain() {
        uint32_t tail = tail_.load(std::memory_order_relaxed);
        const uint32_t head = head_.load(std::memory_order_acquire);
        while (tail != head) {
            Entry& e = ring_[tail % kSlots];
            uint8_t expect = kQueued;
            if (e.state.compare_exchange_strong(expect, kTaken, std::memory_order_acq_rel)) {
                if (e.kind == Kind::Write) {
                    memcpy(e.ptr, &e.bits, e.bytes);
                } else {
                    e.fn(e.arg);
                }
                e.state.store(kDone, std::memory_order_release);
            }
            // kWithdrawn: the console gave up on it; skip.
            tail++;
            tail_.store(tail, std::memory_order_release);
        }
    }

private:
    enum class Kind : uint8_t { Write, Call };
    static constexpr uint8_t kQueued = 1, kTaken = 2, kDone = 3, kWithdrawn = 4;
    static_assert((kSlots & (kSlots - 1)) == 0, "kSlots must be a power of two (index wrap)");

    struct Entry {
        Kind kind;
        uint8_t bytes;
        void* ptr;
        uint32_t bits;
        void (*fn)(void*);
        void* arg;
        std::atomic<uint8_t> state;
    };

    Entry* claim() {
        const uint32_t head = head_.load(std::memory_order_relaxed);
        if (head - tail_.load(std::memory_order_acquire) >= kSlots) {
            refused_++;
            return nullptr;  // full: the listener is stalled or far behind
        }
        return &ring_[head % kSlots];
    }
    void commit() { head_.store(head_.load(std::memory_order_relaxed) + 1, std::memory_order_release); }

    Entry ring_[kSlots] = {};
    std::atomic<uint32_t> head_{0};  // producer
    std::atomic<uint32_t> tail_{0};  // consumer
    uint32_t refused_ = 0;           // producer: full ring or timed-out calls
};
