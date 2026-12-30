#pragma once

// BandNoiseFloor.h - each onset band's steady background, by windowed minimum statistics (COUPLED_RHYTHM_PLAN 5.3o).
//
//   p[t] = SMOOTH * p[t-1] + (1 - SMOOTH) * S[t],   floor = min of p over the last WINDOWS * STEPS steps (1.5 s)
//
// Martin (IEEE TSAP 9(5), 2001): between the sounds a band falls to its noise, so the smoothed band's minimum over a
// window longer than any one sound follows it, with no decision about what is noise. The window is kept as WINDOWS
// sub-windows of STEPS steps, his scheme: a floor that rises is followed within one window. A leaky minimum has no such
// bound and creeps up through dense music (issue #18). The minimum sits below the noise's mean; no bias factor is
// applied, because the one user scales it by a constant chosen on noise (SharedSpectralAnalysis::ONSET_NOISE_WEIGHT).
//
// Plain C++, no dependencies: tests/unit/test_band_noise_floor.cpp. Its must-fail mutants are BNF_MUTANT 1-4; 0 in
// every real build.
#ifndef BNF_MUTANT
#define BNF_MUTANT 0
#endif

template <int BANDS>
class BandNoiseFloor {
public:
    static constexpr float SMOOTH = 0.85f;
    static constexpr int WINDOWS = 4;
    static constexpr int STEPS = 48;   // 0.384 s of 8 ms steps: 1.54 s in all

    void reset() { *this = BandNoiseFloor(); }

    // The floor from the steps before this one. 0 until the first step: no background is known yet.
    float floor(int b) const { return floor_[b]; }

    // One step's band values (all >= 0 and finite: SharedSpectralAnalysis asserts it).
    void step(const float* s) {
        const bool first = !started_;
        started_ = true;
        for (int b = 0; b < BANDS; b++) {
            smooth_[b] = first ? s[b] : SMOOTH * smooth_[b] + (1.0f - SMOOTH) * s[b];
            const float v = BNF_MUTANT == 1 ? s[b] : smooth_[b];           // mutant 1: no smoothing
            if (first || count_ == 0 || v < low_[b]) low_[b] = v;
            if (first || low_[b] < floor_[b]) floor_[b] = low_[b];
        }
        if (++count_ < STEPS) return;
        // A sub-window closes: the floor is the least of the WINDOWS newest.
        count_ = 0;
        for (int b = 0; b < BANDS; b++) {
            past_[at_][b] = low_[b];
            float m = low_[b];
            for (int w = 0; w < (closed_ < WINDOWS ? closed_ : WINDOWS); w++) {
                if (w != at_ && past_[w][b] < m) m = past_[w][b];
            }
            if (BNF_MUTANT == 2 && floor_[b] < m) continue;                // mutant 2: never rises
            floor_[b] = BNF_MUTANT == 3 ? low_[b] : m;                     // mutant 3: one sub-window only
        }
        if (closed_ < WINDOWS) closed_++;
        if (BNF_MUTANT != 4) at_ = (at_ + 1) % WINDOWS;                    // mutant 4: the ring doesn't turn
    }

private:
    float smooth_[BANDS] = {};
    float low_[BANDS] = {};              // the open sub-window's minimum
    float past_[WINDOWS][BANDS] = {};    // the closed ones'
    float floor_[BANDS] = {};
    int count_ = 0, at_ = 0, closed_ = 0;
    bool started_ = false;
};
