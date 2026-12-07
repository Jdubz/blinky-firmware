#pragma once
// Kick evidence (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.25; reported only): does each un-biased kick event look like a
// drum hit or a bass note? Median-filter harmonic/percussive separation (FitzGerald, DAFx 2010) applied to one event,
// over the 8 bands above the kick band, with Driedger, Mueller & Disch's (ISMIR 2014) separation factor beta = 2.
//
//   per frame   the 11 bands' mean pre-compressor magnitude (bandMeans; the frame dump's r0..r10); the levels of bands
//               3..10 (437 Hz-8 kHz) and of the loudest band in Q8 dB, into a ring of the last RING = 9 frames
//   per event t decided on the call K = 4 frames later (a 64 ms delay):
//                 F    = loudest level over t-1..t+1, less 60 dB             (one floor per event)
//                 m_b  = max(u_b over t-1..t+1) - median(u_b over t-4..t+4)  (u_b = max(L_b, F))
//                 P    = the lower median of the 8 margins (the 5th largest) (a majority of the upper bands)
//                 kick = P >= BETA_Q8 (6.02 dB); n = the margins >= BETA_Q8
//               with fewer than RING frames held the event is abstained (counted, not scored)
//
// Nothing on the chip reads it (R1). The Python reference (tests/tracker/kick_evidence_ref.py) is written from the plan.
// The levels come from an integer table log2 and everything after them is integer, so the decisions are exact (L3). No NaN: "not measured" is a has...() flag (the firmware core builds with -Ofast).
// Frames here are calls, one per spectral frame; an event's frame number is carried for reporting.

#include <math.h>
#include <stdint.h>
#include <string.h>

class KickEvidence {
public:
    static constexpr int NB = 11;                 // the frame dump's bands
    static constexpr int U0 = 3;                  // the first band above the kick band (437 Hz)
    static constexpr int NU = NB - U0;            // 8 upper bands
    static constexpr int K = 4;                   // half the time median, and the decision delay (calls)
    static constexpr int RING = 2 * K + 1;
    static constexpr int PEAK = 1;                // the attack window: t-1..t+1
    static constexpr int PENDING = K;             // one event per call, each held K calls (decided before the next is queued)
    static constexpr int32_t FLOOR_Q8 = 60 * 256;
    // 20 log10(2) = 6.0206 dB = 1541.27 in Q8: an integer P is at least that from 1542 (rounded up, 2026-12-07; 1541,
    // truncated, confirmed P = 6.0195 dB)
    static constexpr int32_t BETA_Q8 = 1542;
    static constexpr int32_t CLAMP_Q8 = 127 * 256;   // levels are clamped to +-127 dB
    // log2 by table (33 knots, linear interpolation; error under 0.0011 dB, a quarter of a Q8 step), in integers so the
    // chip and the reference compute the same level bit for bit, whatever the compiler does with float maths (-Ofast)
    static constexpr int LOG2_SEG_BITS = 5;   // the table: log2(1 + i/32) in Q16, i = 0..32 (in q8db)
    static constexpr int64_t DB_Q8_PER_LOG2_Q16_Q24 = 394566;   // 20 log10(2) * 256 * 2^24 / 2^16
    static constexpr float CONF_TAU = 8.0f * 62.5f;   // kcf: exponential average over decided events, 8 s (frames)
    static constexpr int LAST_BIN_END = 128;      // the bands end at the last FFT bin (bandMeans' table)
    // Tables are function-local (static const): the firmware core builds as gnu++11, where a static constexpr array
    // member indexed at run time needs a definition outside the class.

    // The 11 bands' mean magnitude, summed bin by bin in order (the reference's order).
    // FFT bins (62.5 Hz each); tests/tracker/tracker_harness.cpp FrameDump::EDGES and kick_evidence_ref.EDGES are the
    // same table.
    static void bandMeans(const float* mags, float out[NB]) {
        static const int EDGES[NB + 1] = {1, 3, 5, 7, 10, 14, 20, 28, 40, 56, 80, LAST_BIN_END};
        for (int b = 0; b < NB; b++) {
            float s = 0.0f;
            for (int i = EDGES[b]; i < EDGES[b + 1]; i++) s += mags[i];
            out[b] = s / static_cast<float>(EDGES[b + 1] - EDGES[b]);
        }
    }

    // A magnitude's level in Q8 dB (round half up), clamped to +-127 dB; zero, negative and subnormal magnitudes (below
    // any band level a microphone produces) read as -127 dB.
    static int16_t q8db(float m) {
        static const int32_t LOG2_TAB[(1 << LOG2_SEG_BITS) + 1] = {
            0,     2909,  5732,  8473,  11136, 13727, 16248, 18704, 21098, 23433, 25711, 27936, 30109, 32234, 34312, 36346,
            38336, 40286, 42196, 44068, 45904, 47705, 49472, 51207, 52911, 54584, 56229, 57845, 59434, 60997, 62534, 64047,
            65536};
        uint32_t bits;
        memcpy(&bits, &m, sizeof bits);
        const int32_t ex = static_cast<int32_t>((bits >> 23) & 0xFFu);
        if ((bits >> 31) || ex == 0) return static_cast<int16_t>(-CLAMP_Q8);
        const uint32_t f = bits & 0x7FFFFFu;
        const int idx = static_cast<int>(f >> (23 - LOG2_SEG_BITS));
        const int32_t r = static_cast<int32_t>(f & ((1u << (23 - LOG2_SEG_BITS)) - 1u));
        const int32_t t0 = LOG2_TAB[idx], dt = LOG2_TAB[idx + 1] - t0;
        const int32_t log2q16 = (ex - 127) * 65536 + t0 + ((dt * r) >> (23 - LOG2_SEG_BITS));
        int64_t q = (static_cast<int64_t>(log2q16) * DB_Q8_PER_LOG2_Q16_Q24 + (1LL << 23)) >> 24;
        if (q > CLAMP_Q8) q = CLAMP_Q8;
        if (q < -CLAMP_Q8) q = -CLAMP_Q8;
        return static_cast<int16_t>(q);
    }

    void reset() { *this = KickEvidence(); }

    // One spectral frame: its band means and whether an un-biased kick event fired on it. Returns true when an event
    // was scored on this call (last...() hold it).
    bool push(uint32_t frame, const float bands[NB], bool event) {
        float mx = bands[0];
        for (int b = 1; b < NB; b++) if (bands[b] > mx) mx = bands[b];
        for (int b = 0; b < NU; b++) lv_[head_][b] = q8db(bands[U0 + b]);
        loud_[head_] = q8db(mx);
        head_ = static_cast<uint8_t>((head_ + 1) % RING);
        if (held_ < RING) held_++;
        bool scored = false;
        for (int i = 0; i < npend_; i++) pendLeft_[i]--;
        // At most one event reaches 0 per call (one is queued per call).
        if (npend_ && pendLeft_[0] == 0) {
            const uint32_t fr = pendFrame_[0];
            for (int i = 1; i < npend_; i++) { pendFrame_[i - 1] = pendFrame_[i]; pendLeft_[i - 1] = pendLeft_[i]; }
            npend_--;
            if (held_ < RING) abstained_++;
            else {
                decide(fr, frame);
                scored = true;
            }
        }
        if (event) {   // npend_ < PENDING: every queued event is decided K calls later, one per call
            pendFrame_[npend_] = frame;
            pendLeft_[npend_] = K;
            npend_++;
        }
        return scored;
    }

    // --- outputs (reported) ---
    bool hasLast() const { return haveLast_; }
    uint32_t lastFrame() const { return lastFrame_; }
    int16_t lastP() const { return lastP_; }           // Q8 dB
    float lastPDb() const { return lastP_ / 256.0f; }
    uint8_t lastN() const { return lastN_; }
    bool lastKick() const { return lastKick_; }
    uint32_t decided() const { return decided_; }
    uint32_t confirmed() const { return confirmed_; }
    uint32_t abstained() const { return abstained_; }
    bool hasConf() const { return haveConf_; }
    float conf() const { return conf_; }               // kcf

private:
    // The ring's frame k (0 = oldest of the RING held, the event at k = K).
    int at(int k) const { return (head_ + k) % RING; }

    void decide(uint32_t eventFrame, uint32_t now) {
        int32_t fl = loud_[at(K - PEAK)];
        for (int k = K - PEAK + 1; k <= K + PEAK; k++) if (loud_[at(k)] > fl) fl = loud_[at(k)];
        fl -= FLOOR_Q8;
        int32_t margins[NU];
        for (int b = 0; b < NU; b++) {
            int32_t col[RING];
            for (int k = 0; k < RING; k++) {
                const int32_t v = lv_[at(k)][b];
                col[k] = v > fl ? v : fl;
            }
            int32_t pk = col[K - PEAK];
            for (int k = K - PEAK + 1; k <= K + PEAK; k++) if (col[k] > pk) pk = col[k];
            sortInts(col, RING);
            margins[b] = pk - col[K];          // the 5th smallest of 9: the time median
        }
        int n = 0;
        for (int b = 0; b < NU; b++) if (margins[b] >= BETA_Q8) n++;
        sortInts(margins, NU);
        const int32_t p = margins[(NU - 1) / 2];   // the lower median: the 5th largest of 8
        lastFrame_ = eventFrame;
        lastP_ = static_cast<int16_t>(p);
        lastN_ = static_cast<uint8_t>(n);
        lastKick_ = p >= BETA_Q8;
        haveLast_ = true;
        decided_++;
        if (lastKick_) confirmed_++;
        const float x = lastKick_ ? 1.0f : 0.0f;
        if (!haveConf_) conf_ = x;
        else {
            const float dt = static_cast<float>(now - lastDecision_);
            const float a = 1.0f - expf(-dt / CONF_TAU);
            conf_ += a * (x - conf_);
        }
        haveConf_ = true;
        lastDecision_ = now;
    }

    static void sortInts(int32_t* v, int n) {
        for (int i = 1; i < n; i++) {
            const int32_t x = v[i];
            int j = i - 1;
            while (j >= 0 && v[j] > x) { v[j + 1] = v[j]; j--; }
            v[j + 1] = x;
        }
    }

    int16_t lv_[RING][NU] = {{0}};
    int16_t loud_[RING] = {0};
    uint8_t head_ = 0;         // the next write
    uint8_t held_ = 0;         // frames held since reset, saturating at RING
    uint32_t pendFrame_[PENDING] = {0};
    uint8_t pendLeft_[PENDING] = {0};
    uint32_t decided_ = 0, confirmed_ = 0, abstained_ = 0;
    uint32_t lastFrame_ = 0, lastDecision_ = 0;
    float conf_ = 0.0f;
    // the small members together (R6, 2026-12-07: npend_, lastKick_/haveLast_ and haveConf_ each padded to 4 bytes)
    int16_t lastP_ = 0;
    uint8_t lastN_ = 0;
    uint8_t npend_ = 0;
    bool lastKick_ = false, haveLast_ = false;
    bool haveConf_ = false;
};
