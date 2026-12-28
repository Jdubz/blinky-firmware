#pragma once
// The vote's memory (docs/COUPLED_RHYTHM_PLAN_2026_12.md 5.3g, "The vote's memory"): what the hit score said at the same
// place in the bars before. VerifierVote judges a doubtful pick on the average of its own score and those, so a sound
// that repeats with a score near the cut is shown each time or not at all, not at random.
//
// Linking and averaging: Seq-NMS (Han et al., arXiv 1602.08465) gives linked detections their average score. The scores
// are the hit score's own, one fresh measurement per candidate, never the vote's decisions: a wrong decision isn't
// remembered as evidence for itself.
//   recall(f, bar)  from f back a bar at a time, up to BARS: at each step the stored candidate nearest a bar before the
//                   last one found (or before where it should have been), within TOL frames (ties: the later one).
//   judge(x)        (x + n mean) / (n + 1); x alone when nothing was found, or when x is further from the mean than
//                   GATE_SD standard deviations of two such measurements' difference (SIGMA per score): another sound.
// SIGMA is the flip study's per-pick noise (ONSET_VERIFIER_DESIGN_2026_12.md 6); BARS, TOL (repetition consistency's
// own +-32 ms) and GATE_SD were set in the plan before any number. None is tuned.
//
// Scores are kept as int8 in 1/STEP logits, clamped at +-CLAMP (pHit 0.00003 to 0.99997: far past any gate). Frames are
// the low 16 bits; push() empties the ring after a gap of more than GAP_MAX frames, and recall() finds nothing past it.
// 392 B. No NaN (-Ofast). C++11.
//
// Must-fail mutants (VM_MUTANT; tests/unit/test_verifier_vote.cpp; 0 in every real build): 1 no gate, 2 the bars counted
// from the pick, not from the last one found, 3 the newest repeat only, 4 the last bar's place taken by any candidate
// in the ring, 5 a stale ring read after a long gap.

#include <math.h>
#include <stdint.h>

#ifndef VM_MUTANT
#define VM_MUTANT 0
#endif

class VoteMemory {
public:
    enum Mode : uint8_t { OFF = 0, LOCKED = 1, ALWAYS = 2, MODES = 3 };   // when AudioTracker hands the vote a bar
    static constexpr Mode DEFAULT_MODE = LOCKED;   // owner 2026-12-28, after the chips' run (plan 5.3g)
    static constexpr int N = 128;            // candidates kept: 4 bars of 3 s at 10 a second
    static constexpr int BARS = 4;
    static constexpr int TOL = 2;            // frames
    static constexpr float SIGMA = 0.9f;     // logits
    static constexpr float GATE_SD = 2.0f;
    static constexpr float STEP = 12.0f;     // stored units a logit
    static constexpr float CLAMP = 10.5f;
    static constexpr uint32_t GAP_MAX = 30000;   // frames (8 min)

    struct Recall {
        int n;        // repeats found, at most BARS
        float mean;   // their mean logit (0 with none)
    };

    static float logitOf(float p) {
        const float lo = 2.8e-5f, hi = 1.0f - 2.8e-5f;
        const float q = p < lo ? lo : (p > hi ? hi : p);
        return logf(q / (1.0f - q));
    }
    static int8_t stored(float logit) {
        const float c = logit < -CLAMP ? -CLAMP : (logit > CLAMP ? CLAMP : logit);
        return static_cast<int8_t>(c * STEP + (c < 0.0f ? -0.5f : 0.5f));
    }

    void push(uint32_t frame, float logit) {
        if (n_ > 0 && frame - last_ > GAP_MAX && VM_MUTANT != 5) n_ = 0;
        frame_[head_] = static_cast<uint16_t>(frame);
        logit_[head_] = stored(logit);
        head_ = static_cast<uint8_t>((head_ + 1) % N);
        if (n_ < N) n_++;
        last_ = frame;
    }

    Recall recall(uint32_t frame, float bar) const {
        Recall r = {0, 0.0f};
        if (n_ == 0 || bar <= 2.0f * TOL || (frame - last_ > GAP_MAX && VM_MUTANT != 5)) return r;
        float pos = 0.0f;   // how far back the last one found is, frames
        float sum = 0.0f;
        int at = 0;         // entries newer than this are passed: a step back in time never goes forward in the ring
        for (int k = 1; k <= BARS; k++) {
            pos = VM_MUTANT == 2 ? static_cast<float>(k) * bar : pos + bar;
            float best = VM_MUTANT == 4 ? 1e9f : static_cast<float>(TOL) + 0.5f;
            int found = -1;
            for (int i = at; i < n_; i++) {
                const int j = (head_ + N - 1 - i) % N;
                const float age = static_cast<float>(static_cast<uint16_t>(static_cast<uint16_t>(frame) - frame_[j]));
                if (age > pos + TOL + 0.5f && VM_MUTANT != 4) break;
                at = i;
                const float d = fabsf(age - pos);
                if (d < best) {
                    best = d;
                    found = j;
                }
            }
            if (found < 0) continue;
            pos = static_cast<float>(static_cast<uint16_t>(static_cast<uint16_t>(frame) - frame_[found]));
            sum += static_cast<float>(logit_[found]) / STEP;
            r.n++;
            if (VM_MUTANT == 3) break;
        }
        if (r.n > 0) r.mean = sum / static_cast<float>(r.n);
        return r;
    }

    // The score a pick is judged on.
    static float judge(float x, const Recall& r) {
        if (r.n == 0) return x;
        const float n = static_cast<float>(r.n);
        if (fabsf(x - r.mean) > GATE_SD * SIGMA * sqrtf(1.0f + 1.0f / n) && VM_MUTANT != 1) return x;
        return (x + n * r.mean) / (n + 1.0f);
    }

    int size() const { return n_; }

#ifdef BLINKY_HOST_HARNESS
    // Host only: the placebo row's bar is this times the bar (a lag at which the music doesn't repeat).
    static float& barScale() {
        static float s = 1.0f;
        return s;
    }
#endif

private:
    uint32_t last_ = 0;
    uint16_t frame_[N] = {0};
    int8_t logit_[N] = {0};
    uint8_t head_ = 0, n_ = 0;
};
