#pragma once
// The recent hits: every onset candidate the snare score decided and scored, once, at its frame, with the hit score's p
// (SnareScore::pHit: how likely it is a drum hit). One list, written by AudioTracker where a candidate is decided, and read
// by everything that looks back over hits: the pattern lock (PatternLockSignal.h), the vote's memory (VoteMemory.h) and, on
// the ESP32-S3, the hit nudge (HitNudge.h).
//
// In frame order, one a frame, entry 0 the oldest. An entry leaves KEEP frames after its own, or when a newer one needs its
// place (counted: dropped()). The score is kept once, in 1/65535; a reader converts it to what it needs.
//   CAP, KEEP   nRF52840: 160 in 1088 frames, the pattern lock's reach (the most in any 1088 frames on the 18 reviews'
//               recordings, both chips: 163). ESP32-S3: 320 in 1824, the hit nudge's 8 bars.
// 660 B on the nRF52840, 3860 B on the ESP32-S3. No NaN (-Ofast). C++11.
//
// Must-fail mutants (HH_MUTANT; tests/unit/test_hit_history.cpp; 0 in every real build): 1 old entries kept, 2 the newest
// dropped when full, 3 an entry out of order taken, 4 the score cut instead of rounded, 5 p8() cut instead of rounded.

#include <stdint.h>

#include "../hal/Platform.h"

#ifndef HH_MUTANT
#define HH_MUTANT 0
#endif

class HitHistory {
public:
#ifdef BLINKY_PLATFORM_ESP32S3
    static constexpr int CAP = 320, KEEP = 1824;
#else
    static constexpr int CAP = 160, KEEP = 1088;
#endif
    static_assert(KEEP < 65536, "an entry's age fits the 16 bits kept of its frame");

    // Every frame, before its push. A jump past KEEP empties the list.
    void onFrame(uint32_t frame) {
        if (haveFrame_ && (int32_t)(frame - last_) <= 0) return;
        if (haveFrame_ && frame - last_ >= (uint32_t)KEEP && HH_MUTANT != 1) n_ = 0;   // before their ages wrap
        haveFrame_ = true;
        last_ = frame;
        while (n_ > 0 && age(0) >= (uint32_t)KEEP && HH_MUTANT != 1) drop();
    }
    // A scored candidate at `frame` (at most the newest frame heard, after the entry before it); p is a probability, 0..1
    // (AudioTracker asserts it).
#ifdef BLINKY_PLATFORM_ESP32S3
    // low, strength: its share of low energy and its flux against the track's own, for the hit nudge.
    void push(uint32_t frame, float p, float low, float strength) {
#else
    void push(uint32_t frame, float p) {
#endif
        if (!haveFrame_ || (int32_t)(last_ - frame) < 0 || last_ - frame >= (uint32_t)KEEP) return;
        if (n_ > 0 && (int32_t)(frame - frameOf(n_ - 1)) <= 0 && HH_MUTANT != 3) return;
        if (n_ == CAP) {
            dropped_++;
            if (HH_MUTANT == 2) return;
            drop();
        }
        const int i = at(n_);
        frame_[i] = (uint16_t)frame;
        p_[i] = (uint16_t)(int32_t)(p * 65535.0f + (HH_MUTANT == 4 ? 0.0f : 0.5f));
#ifdef BLINKY_PLATFORM_ESP32S3
        low_[i] = low;
        strength_[i] = strength;
#endif
        n_++;
        total_++;
    }

    int size() const { return n_; }
    uint32_t dropped() const { return dropped_; }
    uint32_t newest() const { return last_; }   // the newest frame heard
    // How many were ever pushed, and how many of the list's (its oldest) had been when that was `total`.
    uint32_t total() const { return total_; }
    int knownAt(uint32_t total) const {
        const int32_t k = (int32_t)(total - (total_ - (uint32_t)n_));
        if (k <= 0) return 0;
        return k >= (int32_t)n_ ? (int)n_ : (int)k;
    }

    uint32_t age(int i) const { return (uint16_t)((uint16_t)last_ - frame_[at(i)]); }   // frames before the newest heard
    uint32_t frameOf(int i) const { return last_ - age(i); }
    float p(int i) const { return (float)p_[at(i)] * (1.0f / 65535.0f); }
    uint8_t p8(int i) const { return (uint8_t)((p_[at(i)] + (HH_MUTANT == 5 ? 0u : 128u)) / 257u); }   // in 1/255
#ifdef BLINKY_PLATFORM_ESP32S3
    float low(int i) const { return low_[at(i)]; }
    float strength(int i) const { return strength_[at(i)]; }
#endif

private:
    int at(int i) const { const int k = head_ + i; return k >= CAP ? k - CAP : k; }
    void drop() { head_ = (uint16_t)at(1), n_--; }

    uint32_t last_ = 0, dropped_ = 0, total_ = 0;
#ifdef BLINKY_PLATFORM_ESP32S3
    float low_[CAP] = {0}, strength_[CAP] = {0};
#endif
    uint16_t frame_[CAP] = {0}, p_[CAP] = {0};
    uint16_t head_ = 0, n_ = 0;
    bool haveFrame_ = false;
};
