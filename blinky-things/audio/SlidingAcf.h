#pragma once

#include <stdint.h>
#include <string.h>

/**
 * SlidingAcf - exact running autocorrelation over a sliding window.
 *
 * The tempo ACF (AudioTracker) reads the mean-subtracted lag products of the
 * last WINDOW frames of a rhythm source,
 *
 *     C[l] = sum_{i=0}^{N-l-1} (x_i - mu) (x_{i+l} - mu),   mu = window mean,
 *
 * at a few dozen lags per decision. Recomputing them from scratch every
 * decision cost ~88k multiply-adds (17-19 ms on the nRF52840). This keeps the
 * raw lag products P[l] = sum x_i x_{i+l} up to date instead, one sample at a
 * time: the online sliding-window ACF of madmom (Boeck et al.,
 * madmom/features/tempo.py, online mode) and BTrack (Stark, Davies &
 * Plumbley, DAFx 2009). Each new sample adds its products with the MAX_LAG
 * samples before it and, once the window is full, the sample leaving the
 * window takes its products back out: O(MAX_LAG) per sample. C[l] then
 * follows exactly from P[l] and two range sums:
 *
 *     C[l] = P[l] - mu (A_l + B_l) + (N - l) mu^2,
 *     A_l = sum_{i<N-l} x_i = S - tail(l),  B_l = sum_{i>=l} x_i = S - head(l).
 *
 * Exact, not drift-corrected: samples are quantized to 16-bit integers and the
 * sums are integers, so adding and removing a product is exact and the running
 * table equals a from-scratch sum bit for bit forever (a float table would
 * drift and need periodic recomputation). A lag's sum is below
 * WINDOW * 2^32, 48 bits at most, kept as its low 32 bits and the 16 above.
 * C[l] is a small difference of large terms when the source has a DC level (mic
 * level); it is formed in int64 as n^2 C, with no rounding before the last step.
 * Until 2026-12-29 the samples were Q24, the sums int64 and the last step
 * soft-float double: twice the memory, and several times the time per lag read.
 *
 * Deferred updates: push() only appends to the ring; applyPending() advances
 * the table. A caller can hold the table at one window (AudioTracker holds it
 * at the analysis snapshot while the analysis is spread over frames) for up
 * to SLACK pushes, then catch up.
 *
 * RAM: (WINDOW + SLACK) * 2 + (MAX_LAG + 1) * 6 bytes.
 */
template <int WINDOW, int MAX_LAG, int SLACK>
class SlidingAcf {
public:
    static_assert(MAX_LAG >= 0 && MAX_LAG < WINDOW, "lags must fit in the window");
    static_assert(WINDOW <= 1024, "centered(): 2 WINDOW^3 * 2^32 must stay below 2^63");
    static_assert(SLACK >= 1, "need room for at least one pending sample");

    static constexpr int RING = WINDOW + SLACK;
    static constexpr float Q_SCALE = 65535.0f;   // 16 bits

    // Quantize a source value. The rhythm sources are all in [0, 1] (bass
    // flux contrast and mic level are clamped there, whitened mel energy is
    // a ratio to its running max); the caller asserts that before pushing.
    static uint16_t quantize(float x) { return static_cast<uint16_t>(static_cast<uint32_t>(x * Q_SCALE + 0.5f)); }

    // Append one quantized sample. The table does not move until
    // applyPending(). Returns false (sample dropped) if SLACK samples are
    // already pending: the caller held the table too long, a bug.
    bool push(uint16_t q) {
        if (pending_ >= SLACK) return false;
        int slot = applySlot_ + pending_;
        if (slot >= RING) slot -= RING;
        ring_[slot] = q;
        pending_++;
        return true;
    }

    int pending() const { return pending_; }

    // Advance the table by up to maxSamples pending samples (all if < 0).
    void applyPending(int maxSamples = -1) {
        while (pending_ > 0 && maxSamples != 0) {
            applyOne();
            if (maxSamples > 0) maxSamples--;
        }
    }

    // Samples in the table's window.
    int count() const { return count_; }

    // Raw lag product sum P[l], in quantized units^2.
    int64_t rawLag(int l) const { return static_cast<int64_t>(static_cast<uint64_t>(lagTop_[l]) << 32 | lag_[l]); }

    // ends[l] = head[l] + tail[l]: the sum of the first l samples of the window plus the sum of the last l, for
    // l = fromLag + 1 .. maxLag (quantized units), extending ends[0..fromLag] from an earlier call on the
    // same window state (fromLag = 0 builds it: ends[0] = 0). fromLag <= maxLag <= min(MAX_LAG, count()). Only the
    // sum enters centered(), so one array, extended in place, serves every lag read so far.
    void prefixSums(uint32_t* ends, int fromLag, int maxLag) const {
        int h = applySlot_ - count_ + fromLag;   // the window's sample fromLag (oldest first)
        if (h < 0) h += RING;
        int t = applySlot_ - fromLag;            // one past the window's fromLag-th newest sample
        if (t < 0) t += RING;
        if (fromLag == 0) ends[0] = 0;
        for (int l = fromLag + 1; l <= maxLag; l++) {
            const uint32_t first = ring_[h];
            if (++h == RING) h = 0;
            if (--t < 0) t = RING - 1;
            ends[l] = ends[l - 1] + first + ring_[t];
        }
    }

    // C[l] in source units^2, from prefixSums() of the same window state. 0 <= l < count(), l <= MAX_LAG.
    float centered(int l, const uint32_t* ends) const {
        const int64_t n = count_, S = sum_;
        // n^2 C = n^2 P - S D with D = n (A + B) - (n - l) S. |D| <= 2 n S, so each term is below 2^63 (WINDOW's
        // assert) and their difference, n^2 times a sum of WINDOW products, too: exact in int64.
        const int64_t d = n * (2 * S - ends[l]) - (n - l) * S;
        const float nq = static_cast<float>(count_) * Q_SCALE;
        return static_cast<float>(n * n * rawLag(l) - S * d) / (nq * nq);
    }

    void reset() {
        memset(ring_, 0, sizeof(ring_));
        memset(lag_, 0, sizeof(lag_));
        memset(lagTop_, 0, sizeof(lagTop_));
        sum_ = 0;
        applySlot_ = pending_ = count_ = 0;
    }

private:
    void applyOne() {
        const int s = applySlot_;                 // slot of the sample entering
        const uint32_t q = ring_[s];
        const bool full = (count_ == WINDOW);
        // Slot of the sample leaving, WINDOW samples back. Still intact: at
        // most SLACK samples are pushed past it and RING = WINDOW + SLACK.
        int so = s - WINDOW;
        if (so < 0) so += RING;
        const uint32_t old = full ? ring_[so] : 0;

        // Lag 0, then lags 1..maxL: the new sample with the ones before it
        // and the leaving sample with the ones after it (all inside the
        // window, MAX_LAG < WINDOW). Before the window fills, only new pairs.
        // Contiguous runs, no modulo per element (at most 3 runs).
        move(0, q * q, old * old);
        const int maxL = full ? MAX_LAG : (count_ < MAX_LAG ? count_ : MAX_LAG);
        int pn = s - 1;                           // partner of the new sample at lag l, walking down
        if (pn < 0) pn += RING;
        int po = so + 1;                          // partner of the leaving sample at lag l, walking up
        if (po >= RING) po -= RING;
        for (int l = 1; l <= maxL;) {
            int run = maxL - l + 1;
            if (pn + 1 < run) run = pn + 1;
            if (full && RING - po < run) run = RING - po;
            if (full) {
                moveRun(l, &ring_[pn], &ring_[po], q, old, run);
            } else {
                // Nothing leaves yet (old = 0); xo must still be `run` valid
                // elements: ring_[pn + 1 - run .. pn] (run <= pn + 1 above).
                moveRun(l, &ring_[pn], &ring_[pn + 1 - run], q, 0, run);
            }
            l += run;
            pn -= run;
            if (pn < 0) pn += RING;
            po += run;
            if (po >= RING) po -= RING;
        }
        sum_ += q - old;
        if (!full) count_++;
        if (++applySlot_ == RING) applySlot_ = 0;
        pending_--;
    }

    // One product comes into lag l's sum and one goes out. Products of two 16-bit samples fit a uint32.
    void move(int l, uint32_t in, uint32_t out) {
        const int64_t v = rawLag(l) + in - out;
        lag_[l] = static_cast<uint32_t>(v);
        lagTop_[l] = static_cast<uint16_t>(v >> 32);
    }
    // Lags l .. l + run - 1: q * xn[-k] in, old * xo[k] out. Out of line, one call per contiguous run (at most 3 a
    // sample), so the loop keeps its registers.
    __attribute__((noinline))
    void moveRun(int l, const uint16_t* xn, const uint16_t* xo, uint32_t q, uint32_t old, int run) {
        for (int k = 0; k < run; k++) move(l + k, q * xn[-k], old * xo[k]);
    }

    uint16_t ring_[RING] = {};
    uint32_t lag_[MAX_LAG + 1] = {};      // P[l], bits 0 to 31
    uint16_t lagTop_[MAX_LAG + 1] = {};   // and 32 to 47
    uint32_t sum_ = 0;
    int applySlot_ = 0;   // slot of the next sample the table takes
    int pending_ = 0;     // samples pushed but not yet applied (<= SLACK)
    int count_ = 0;       // samples in the window (<= WINDOW)
};
