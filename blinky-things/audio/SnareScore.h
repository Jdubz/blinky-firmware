#pragma once
// Snare score, reported only (docs/SNARE_DETECTION_RESEARCH_2026_12.md section 9, stage D).
//
// Stage B's timbre score (a logistic model on 50 features of each un-biased onset candidate, half of them made
// track-relative by an anchored normaliser), computed the way the chip can:
//   candidates  the first frame of each run of the un-biased shadow picker's pulses (AudioTracker::getUnbiasedPulse:
//               no pattern bias, R3), frames >= 2
//   timing      decided 2 frames late. At the candidate frame n the features that need only frames n-1 and n (and the
//               prominence windows before n) are computed, their z values taken from the normaliser's state before the
//               candidate, their part of the logit summed and their normaliser entries updated; at n+1 the attack
//               maxima and the noise level; at n+2 the 8 delayed features, their z values, the rest of the logit, the
//               normaliser's shared weights, the decision. Candidates are >= 2 frames apart, so one pending slot does:
//               at n+2 the old candidate is finished before a new one starts
//   new track   the normaliser is track-relative and the weights were fitted with it starting fresh on each track, so
//               newTrack() (RhythmSignals: S3's 30 s silence reset, its "new track") restarts it, warm-up included,
//               at the next candidate (a pending one finishes on the old state). The rings and the previous frame
//               are the audio's own and stay
//   decision    the committed global rule: event iff logit >= logit(tau), i.e. p >= tau. p is reported for every
//               decided candidate (the score reads sound, not role: any other rule stays offline, on p)
// The configuration (which features, which are normalised, the prominence rings, the weights) comes from
// SnareWeights.h, generated from the study's weights files (tools/gen_snare_weights.py): a measured variant on the
// ESP32-S3, the nRF52840's variant chosen by measured impact under R6 (section 9, D.6).
//
// No NaN anywhere (the core builds -Ofast): "not measured" is a flag. Header-only.

#include <math.h>
#include <stdint.h>
#include <string.h>

// One spectral frame's inputs (AudioTracker::processFrame; the frame dump's columns of the same names).
struct SnareFrame {
    float pulse;          // the un-biased shadow picker's strength (0 = none)
    const float* mag;     // compressed magnitudes (SharedSpectralAnalysis::getMagnitudes), >= 128 bins
    float act, superflux, flux, bassflux, highflux, hfc, flat, crest, cent, roll, rawflux;
    float noiseFlux;      // SharedSpectralAnalysis::getSnareNoiseBandFlux
    float bandFluxSum;    // SharedSpectralAnalysis::getSnareBandFluxSum
};

// Part C's Design 2 (setting softrecall; COUPLED_RHYTHM_PLAN_2026_12.md, "Part C, Design 2"), per frame from
// RhythmSignals: whether a candidate starting this frame takes the refit hit weights (SnareWeightsRefit.h) instead of
// the shipped ones (SnareWeights.h), and the pumping score's state at its frame (Pumping.h), the refit's two optional
// terms: the latest scored kick event's duck (dB, at most PUMP_DUCK_MAX; 0 before one) and 1 while pumping is in force
// (0 before WINDOW events). Off (refit false) the hit score is today's exactly and the pumping terms are never read.
struct SnareCtx {
    bool refit;
    float duck;
    float inForce;
};
namespace SnareRefitFeat {
constexpr int PUMP_N = 2;            // duck, in force
constexpr float PUMP_DUCK_MAX = 12.0f;
}  // namespace SnareRefitFeat
// Must-fail mutants of the refit path (SRC_MUTANT 1-4, tests/unit/test_snare_score.cpp; 0 in every real build): 1 the
// shipped column weights under the refit, 2 the pumping terms read when the refit has none, 3 the shipped bias under
// the refit, 4 the in-force weight on the duck.
#ifndef SRC_MUTANT
#define SRC_MUTANT 0
#endif

namespace SnareFeat {
constexpr int NB = 11;
constexpr int EDGES[NB + 1] = {1, 3, 5, 7, 10, 14, 20, 28, 40, 56, 80, 128};
constexpr float BIN_HZ = 62.5f;
constexpr float EPS_DB = 1e-5f;   // not EPS: the ESP32-S3's xtensa specreg.h defines EPS
// The 50 base features, stage B's order (the weights files' "base_feature_names", e.g. snare_stage_d_weights_nrf.json).
enum Id : uint8_t {
    STRENGTH, ACT, SUPERFLUX, FLUX, BASSFLUX, HIGHFLUX, HFC, FLAT, CREST, CENT, ROLL, ATTACK1, ATTACK2,
    ATTACK1_B0, ATTACK1_B1, ATTACK1_B2, ATTACK1_B3, ATTACK1_B4, ATTACK1_B5, ATTACK1_B6, ATTACK1_B7, ATTACK1_B8,
    ATTACK1_B9, ATTACK1_B10, NOISE_ATTACK1, NOISE_ATTACK2, BODY_RISE1, BODY_RISE2, BODY_X_NOISE, NOISE_SHARE,
    BODY_SHARE, LOW_SHARE, NOISE_FLUX_SHARE, P25_HZ, P50_HZ, DECAY2_NOISE, DECAY2_BODY, NOISE_OUTLASTS_BODY, RAWFLUX,
    TOP_SHARE, NOISE_VS_TOP_DB, BAND_FLATNESS, NOISE_FLATNESS, SPREAD_HZ, P75_HZ, DECAY1_NOISE, DECAY2_TOP,
    NOISE_FLUX, PROMINENCE_DB, NOISE_PROMINENCE_DB, COUNT
};
static_assert(COUNT == 50, "stage B's 50 base features");
// Known only at n+1 or n+2.
constexpr bool delayed(uint8_t f) {
    return f == ATTACK2 || f == NOISE_ATTACK2 || f == BODY_RISE2 || f == DECAY2_NOISE || f == DECAY2_BODY ||
           f == NOISE_OUTLASTS_BODY || f == DECAY1_NOISE || f == DECAY2_TOP;
}
enum Ring : uint8_t { RING_NONE = 0, RING_NOISE = 1, RING_BOTH = 2 };

// Float-only log2 and exp2, no libm calls (the M4F's newlib float log/exp can go through soft double: about 10 us a
// call there, 40-odd calls a candidate). log2: the exponent and mantissa from the bits, m in [sqrt(1/2), sqrt(2)), then
// 2/ln2 * atanh((m-1)/(m+1)) to the y^9 term (|y| <= 0.172, the next term < 2e-9): relative error about 1e-7, the
// float's own. exp2: 2^n from the bits times a degree-6 polynomial (Taylor around n + 0.5): the polynomial's own
// relative error is about 1.6e-7 (measured in double), and in float about 2.7e-7 at -O1 over the sigmoid's range
// (|x| <= 43.3). Under -Ofast (the firmware core) the reassociated x - n - 0.5 loses bits for large |x|: about 1.5e-6
// there, 2.8e-6 at |x| near 64, which moves p by under 4e-7. For x <= 0
// log2 returns -150 (below the dB floor, which EPS_DB keeps every input above). tests/unit/test_snare_score.cpp
// checks both against the libm.
inline float log2Fast(float x) {
    if (!(x > 0.0f)) return -150.0f;
    uint32_t u;
    memcpy(&u, &x, 4);                 // normal floats only (every input is >= EPS_DB or a ratio of two such)
    int e = static_cast<int>((u >> 23) & 0xFFu) - 127;
    u = (u & 0x007FFFFFu) | 0x3F800000u;
    float m;
    memcpy(&m, &u, 4);                 // m in [1, 2)
    if (m > 1.41421356f) { m *= 0.5f; e += 1; }
    const float y = (m - 1.0f) / (m + 1.0f), y2 = y * y;
    const float s = y * (1.0f + y2 * (1.0f / 3 + y2 * (1.0f / 5 + y2 * (1.0f / 7 + y2 * (1.0f / 9)))));
    return static_cast<float>(e) + 2.8853900817779268f * s;   // 2 / ln 2
}
inline float exp2Fast(float x) {
    if (x < -126.0f) return 0.0f;
    if (x > 127.0f) x = 127.0f;
    int n = static_cast<int>(x);
    if (static_cast<float>(n) > x) n -= 1;   // floor
    const float f = x - static_cast<float>(n) - 0.5f;   // in [-0.5, 0.5)
    const float t = f * 0.69314718f;   // e^t = 2^f
    const float p = 1.0f + t * (1.0f + t * (0.5f + t * (1.0f / 6 + t * (1.0f / 24 + t * (1.0f / 120 + t * (1.0f / 720))))));
    const uint32_t u = static_cast<uint32_t>(n + 127) << 23;   // 2^n, n in [-126, 127]
    float two;
    memcpy(&two, &u, 4);
    return p * 1.41421356f * two;     // 2^(n + 0.5) * 2^f
}
inline float db(float x) { return 6.0205999f * log2Fast(x + EPS_DB); }   // 20 log10(x + EPS_DB)

// The frequency below which a share q of the band totals lies, linear within a band; the lowest edge when empty.
inline float percentileHz(const float* T, float q) {
    float total = 0.0f;
    for (int b = 0; b < NB; b++) total += T[b];
    const float target = q * total;
    float cum = 0.0f;
    for (int b = 0; b < NB; b++) {
        const float below = cum;
        cum += T[b];
        if (cum >= target) {
            float frac = T[b] > 0.0f ? (target - below) / T[b] : 0.0f;
            frac = frac < 0.0f ? 0.0f : (frac > 1.0f ? 1.0f : frac);
            return EDGES[b] * BIN_HZ + frac * (EDGES[b + 1] - EDGES[b]) * BIN_HZ;
        }
    }
    return EDGES[NB] * BIN_HZ;   // only past rounding in the cumulative sum
}

// Geometric over arithmetic mean of the per-bin energies of bands [b0, b1), weighted by their bin counts; lg[b] is
// log2(E[b] + EPS_DB), computed once per candidate for both flatnesses.
inline float flatness(const float* E, const float* lg, int b0, int b1) {
    float sw = 0.0f, l = 0.0f, ar = 0.0f;
    for (int b = b0; b < b1; b++) {
        const float w = static_cast<float>(EDGES[b + 1] - EDGES[b]);
        sw += w;
        l += lg[b] * w;
        ar += (E[b] + EPS_DB) * w;
    }
    return exp2Fast(l / sw) / (ar / sw);   // the geometric mean, in base 2
}
}  // namespace SnareFeat

#include "SnareWeights.h"   // after SnareFeat: the configurations use its ids
#include "SnareWeightsRefit.h"

#ifdef BLINKY_HOST_HARNESS
// Host only (the harness's --hit-refit=FILE): the refit's weights, pumping terms and floor read from here instead of
// the generated header, so a study runs each track on the weights fitted without it (hit_refit.cpp's held-out folds).
// Static: the state's size (rsBytes) is the device's; no device build has it.
struct SnareRefitHost {
    static inline bool on = false;
    static inline float wRaw[SnareFeat::COUNT] = {0};   // the target configuration's raw columns (the first NRAW)
    static inline float wZ[SnareFeat::COUNT] = {0};     // its z columns (the first NZ)
    static inline float bias = 0.0f;
    static inline bool pump = false;
    static inline float pumpW[SnareRefitFeat::PUMP_N] = {0};
    static inline float floor = 1.0f;
};
#endif
// The refit as the score reads it: the generated header's R, or on the host the table above when set.
template <class R>
struct SnareRefitRead {
#ifdef BLINKY_HOST_HARNESS
    static float wRaw(int i) { return SnareRefitHost::on ? SnareRefitHost::wRaw[i] : R::hitWRaw(i); }
    static float wZ(int j) { return SnareRefitHost::on ? SnareRefitHost::wZ[j] : R::hitWZ(j); }
    static float bias() { return SnareRefitHost::on ? SnareRefitHost::bias : R::HIT_BIAS; }
    static bool pump() { return SnareRefitHost::on ? SnareRefitHost::pump : R::PUMP; }
    static float pumpW(int k) { return SnareRefitHost::on ? SnareRefitHost::pumpW[k] : R::pumpW(k); }
    static float floor() { return SnareRefitHost::on ? SnareRefitHost::floor : R::FLOOR; }
#else
    static constexpr float wRaw(int i) { return R::hitWRaw(i); }
    static constexpr float wZ(int j) { return R::hitWZ(j); }
    static constexpr float bias() { return R::HIT_BIAS; }
    static constexpr bool pump() { return R::PUMP; }
    static constexpr float pumpW(int k) { return R::pumpW(k); }
    static constexpr float floor() { return R::FLOOR; }
#endif
};

template <class C, class R = SnareRefitTarget>
class SnareScoreT {
    friend struct SnareScoreTest;   // tests/unit/test_snare_score.cpp

public:
    using Cfg = C;
    using Refit = SnareRefitRead<R>;
    static constexpr int NB = SnareFeat::NB;

    // --- outputs (reported) ---
    bool hasP() const { return hasP_; }              // a candidate has been decided and scored
    float p() const { return p_; }                    // the last decided, scored candidate's p
    float logit() const { return logit_; }
    // The hit score's p of the last decided, scored candidate (the same features and z values under the hit weights,
    // C::hitWRaw / hitWZ / HIT_BIAS: any labelled kick or snare; plan §9, 2026-12-14). The pattern lock's K_SOFT folds it.
    float pHit() const { return pHit_; }
    bool lastEvent() const { return lastEvent_; }
    bool lastScored() const { return lastScored_; }  // the last decided candidate had z values (past the warm-up)
    uint32_t lastFrame() const { return lastN_; }    // its candidate frame (the caller's clock)
    uint32_t decided() const { return decided_; }    // candidates decided (scored or in the normaliser's warm-up)
    uint32_t scored() const { return scored_; }
    uint32_t events() const { return events_; }      // p >= tau
    uint32_t dropped() const { return dropped_; }    // a candidate that arrived while one was pending (never, by D.2)
    // A candidate started and not yet decided, and its frame (the onset verifier waits on it: RhythmSignals::onPick).
    bool pendingCandidate() const { return pending_; }
    uint32_t pendingFrame() const { return pend_.n; }
    // 4e's vote (VerifierVote.h, plan 5.3g): the pending candidate's warm-up flag and the hit logit's early part
    // (HIT_BIAS and every term known at its frame), and the last decided, scored candidate's delayed part (the hit
    // logit less its early part: the 8 terms of frames n+1 and n+2). Reported only to the vote.
    bool pendingScored() const { return pend_.scored; }
    float pendingHitLogit() const { return pend_.hitLogit; }
    float lastHitLate() const { return hitLate_; }

    void reset() { *this = SnareScoreT(); }
    // A new track: the normaliser (anchors, MADs, the strength quantile, the warm-up count) restarts at the next
    // candidate, as the weights' fit started it on each track (SNARE_DETECTION_RESEARCH_2026_12.md 9, the review of
    // 2026-12-07).
    void newTrack() { restart_ = true; }
    bool restartPending() const { return restart_; }

#ifdef BLINKY_HOST_HARNESS
    // Host only (the harness's --snare-dump, L3 diagnosis): the decided candidate's 50 features and z values. Static,
    // so the state's size (rsBytes) is the device's.
    struct Debug {
        float x[SnareFeat::COUNT] = {0};
        float z[SnareFeat::COUNT] = {0};
        float pump[SnareRefitFeat::PUMP_N] = {0};   // the candidate's SnareCtx duck and in-force (the refit's dump)
        bool refit = false;                          // its hit weights were the refit's
    };
    static inline Debug debug;
    // Called at each decision, after the outputs are set and before a candidate at the same frame starts.
    static inline void (*decideHook)(const SnareScoreT&) = nullptr;
#endif

    // One spectral frame. `frame` is the caller's clock (reported with the decision). ctx: Design 2's per-frame
    // inputs (SnareCtx); the two-argument form is today's (the shipped hit weights).
    void step(uint32_t frame, const SnareFrame& in) { step(frame, in, SnareCtx{false, 0.0f, 0.0f}); }
    void step(uint32_t frame, const SnareFrame& in, const SnareCtx& ctx) {
        float T[NB] = {0};   // band totals (the dump's per-bin mean times the band's bins); every band written below
        for (int b = 0; b < NB; b++) {
            float e = 0.0f;
            for (int i = SnareFeat::EDGES[b]; i < SnareFeat::EDGES[b + 1]; i++) e += in.mag[i];
            T[b] = e;
        }
        Sums s = sums(T);
        // the pending candidate: n+1, then n+2 (finished before a new one can start)
        if (pending_) {
            if (pend_.stage == 1) {
                const float a = SnareFeat::db(s.all), nz = SnareFeat::db(s.noise), bo = SnareFeat::db(s.body);
                pend_.mAll = pend_.dAll > a ? pend_.dAll : a;
                pend_.mNoise = pend_.dNoise > nz ? pend_.dNoise : nz;
                pend_.mBody = pend_.dBody > bo ? pend_.dBody : bo;
                pend_.dNoise1 = nz;
                pend_.stage = 2;
            } else {
                finish(SnareFeat::db(s.noise), SnareFeat::db(s.body), SnareFeat::db(s.top));
                pending_ = false;
            }
        }
        if (in.pulse > 0.0f && !(prevPulse_ > 0.0f) && seenFrames_ >= 2) {
            if (pending_) dropped_++;
            else start(frame, in, T, s, ctx);
        }
        prevPulse_ = in.pulse;
        for (int b = 0; b < NB; b++) prevT_[b] = T[b];
        if (seenFrames_ < 2) seenFrames_++;
        push(s.all, s.noise);
    }

private:
    static constexpr int NZ = C::NZ;
    static constexpr int K = C::K;
    static constexpr int KD = K > 0 ? K : 1;   // the rings' modulus (no division by a constant 0 in dead code)
    static constexpr int RING_ALL = (C::RING == SnareFeat::RING_BOTH) ? C::K : 0;
    static constexpr int RING_NOISE = (C::RING != SnareFeat::RING_NONE) ? C::K : 0;
    static_assert((C::RING == SnareFeat::RING_NONE) == (C::K == 0), "k is 0 exactly when there are no rings");
    static_assert(C::K <= 255, "the rings count in uint8_t");

    struct Sums { float all, noise, body, low, top; };
    static Sums sums(const float* T) {
        Sums s{0.0f, 0.0f, 0.0f, 0.0f, T[10]};
        for (int b = 0; b < NB; b++) s.all += T[b];
        for (int b = 6; b <= 9; b++) s.noise += T[b];
        s.body = T[1] + T[2];
        s.low = T[0];
        return s;
    }

    void push(float all, float noise) {
        if (K == 0) return;
        if (RING_ALL > 0) ringAll_[ringHead_] = all;
        ringNoise_[ringHead_] = noise;
        ringHead_ = static_cast<uint8_t>((ringHead_ + 1) % KD);
        if (ringFill_ < K) ringFill_++;
    }

    // --- the normaliser (stage A's normalise, per feature; the shared state updated at the decision) ---
    float zOf(int j, float x) const {
        const float mean = accw_ > 0.0f ? acc_[j] / accw_ : 0.0f;
        const float m = madw_ > 0.0f ? mad_[j] / madw_ * C::MAD_SCALE : 0.0f;
        float z = m > 0.0f ? (x - mean) / m : 0.0f;
        if (z > C::Z_CLIP) z = C::Z_CLIP;
        if (z < -C::Z_CLIP) z = -C::Z_CLIP;
        return z;
    }
    void learn(int j, float x, bool anchor) {
        if (accw_ > 0.0f) mad_[j] = (1.0f - C::ALPHA) * mad_[j] + C::ALPHA * fabsf(x - acc_[j] / accw_);
        if (anchor) acc_[j] = (1.0f - C::ALPHA) * acc_[j] + C::ALPHA * x;
    }

    // The raw and normalised terms of feature f (with value x) in the logit, and in the hit score's (added to h); the z
    // state is the candidate's.
    float terms(uint8_t f, float x, bool anchor, float& h) {
        float t = 0.0f;
        const int r = C::rawIdx(f), j = C::zIdx(f);
        if (r >= 0) {
            t += C::wRaw(r) * x;
            h += (pend_.refit && SRC_MUTANT != 1 ? Refit::wRaw(r) : C::hitWRaw(r)) * x;   // mutant 1
        }
        if (j >= 0) {
            const float z = zOf(j, x);
#ifdef BLINKY_HOST_HARNESS
            debug.z[f] = z;
#endif
            t += C::wZ(j) * z;
            h += (pend_.refit && SRC_MUTANT != 1 ? Refit::wZ(j) : C::hitWZ(j)) * z;
            learn(j, x, anchor);
        }
#ifdef BLINKY_HOST_HARNESS
        debug.x[f] = x;
#endif
        return t;
    }

    void restartNormaliser() {
        for (int j = 0; j < (NZ > 0 ? NZ : 1); j++) acc_[j] = mad_[j] = 0.0f;
        accw_ = madw_ = q_ = qdev_ = qw_ = 0.0f;
        qInit_ = false;
        seen_ = 0;
        restart_ = false;
    }

    // The columns a configuration's raw weights cover (C++11: one return), for the refit's table size.
    static constexpr int rawCols(int f) { return f >= SnareFeat::COUNT ? 0 : (C::rawIdx(f) >= 0 ? 1 : 0) + rawCols(f + 1); }

    void start(uint32_t frame, const SnareFrame& in, const float* T, const Sums& s, const SnareCtx& ctx) {
        using namespace SnareFeat;
        static_assert(R::NRAW == rawCols(0) && R::NZ == NZ, "the refit (SnareWeightsRefit.h) covers the target's columns");
        if (restart_) restartNormaliser();   // before any z: the candidate is the new track's first
        float E[NB] = {0}, lg[NB] = {0};   // per-bin means and their logs: only the flatnesses read them
        for (int b = 0; b < NB; b++) {
            E[b] = T[b] / static_cast<float>(EDGES[b + 1] - EDGES[b]);
            lg[b] = log2Fast(E[b] + EPS_DB);
        }
        const float* P = prevT_;
        const Sums ps = sums(P);
        float x[COUNT] = {0};
        x[STRENGTH] = in.pulse;
        x[ACT] = in.act;
        x[SUPERFLUX] = in.superflux;
        x[FLUX] = in.flux;
        x[BASSFLUX] = in.bassflux;
        x[HIGHFLUX] = in.highflux;
        x[HFC] = in.hfc;
        x[FLAT] = in.flat;
        x[CREST] = in.crest;
        x[CENT] = in.cent;
        x[ROLL] = in.roll;
        x[RAWFLUX] = in.rawflux;
        const float dAll = db(s.all), dNoise = db(s.noise), dBody = db(s.body), dTop = db(s.top);
        const float dPall = db(ps.all), dPnoise = db(ps.noise), dPbody = db(ps.body);
        x[ATTACK1] = dAll - dPall;
        // one log per band: 20 log10 of the ratio (the reference's difference of dBs, to float rounding)
        for (int b = 0; b < NB; b++) x[ATTACK1_B0 + b] = 6.0205999f * log2Fast((T[b] + EPS_DB) / (P[b] + EPS_DB));
        x[NOISE_ATTACK1] = dNoise - dPnoise;
        x[BODY_RISE1] = dBody - dPbody;
        x[BODY_X_NOISE] = x[BODY_RISE1] < x[NOISE_ATTACK1] ? x[BODY_RISE1] : x[NOISE_ATTACK1];
        x[NOISE_SHARE] = s.noise / (s.all + EPS_DB);
        x[BODY_SHARE] = s.body / (s.all + EPS_DB);
        x[LOW_SHARE] = s.low / (s.all + EPS_DB);
        x[NOISE_FLUX_SHARE] = in.noiseFlux / (in.bandFluxSum + EPS_DB);
        x[NOISE_FLUX] = in.noiseFlux;
        x[P25_HZ] = percentileHz(T, 0.25f);
        x[P50_HZ] = percentileHz(T, 0.5f);
        x[P75_HZ] = percentileHz(T, 0.75f);
        x[TOP_SHARE] = s.top / (s.all + EPS_DB);
        x[NOISE_VS_TOP_DB] = dNoise - dTop;
        x[BAND_FLATNESS] = flatness(E, lg, 0, NB);
        x[NOISE_FLATNESS] = flatness(E, lg, 6, 10);
        float cen = 0.0f;
        for (int b = 0; b < NB; b++) cen += T[b] * bandHz(b);
        cen /= (s.all + EPS_DB);
        float var = 0.0f;
        for (int b = 0; b < NB; b++) var += T[b] * (bandHz(b) - cen) * (bandHz(b) - cen);
        x[SPREAD_HZ] = sqrtf(var / (s.all + EPS_DB));
        if (K > 0) {
            float sa = 0.0f, sn = 0.0f;
            for (int i = 0; i < ringFill_; i++) {   // oldest first, as the reference sums
                const int k = (ringHead_ + KD - ringFill_ + i) % KD;
                if (RING_ALL > 0) sa += ringAll_[k];
                sn += ringNoise_[k];
            }
            const float m = static_cast<float>(ringFill_ > 0 ? ringFill_ : 1);
            x[NOISE_PROMINENCE_DB] = dNoise - db(sn / m);
            if (RING_ALL > 0) x[PROMINENCE_DB] = dAll - db(sa / m);
        }
        // the normaliser's begin (stage A's RunningQuantile on strength, the anchor flag, the warm-up)
        const float str = in.pulse;
        if (!qInit_) { q_ = str; qInit_ = true; }
        const float q = q_;
        qdev_ = (1.0f - C::ALPHA) * qdev_ + C::ALPHA * fabsf(str - q);
        qw_ = (1.0f - C::ALPHA) * qw_ + C::ALPHA;
        q_ = q + C::Q_STEP * (qdev_ / qw_) * (C::ANCHOR_Q - (str < q ? 1.0f : 0.0f));
        pend_.anchor = str >= q;
        pend_.scored = seen_ >= C::MIN_SEEN;
        pend_.refit = ctx.refit;   // the candidate keeps its weights to its decision
        float l = C::BIAS, h = ctx.refit && SRC_MUTANT != 3 ? Refit::bias() : C::HIT_BIAS;   // mutant 3
        if (ctx.refit && (Refit::pump() || SRC_MUTANT == 2)) {   // Design 2's pumping terms, known at the candidate's frame
            h += Refit::pumpW(0) * ctx.duck + Refit::pumpW(1) * (SRC_MUTANT == 4 ? ctx.duck : ctx.inForce);   // mutant 4
        }
#ifdef BLINKY_HOST_HARNESS
        debug.pump[0] = ctx.duck;
        debug.pump[1] = ctx.inForce;
        debug.refit = ctx.refit;
#endif
        for (uint8_t f = 0; f < COUNT; f++)
            if (!delayed(f) && featureOn(f)) l += terms(f, x[f], pend_.anchor, h);
        pend_.logit = l;
        pend_.hitLogit = h;
        pend_.n = frame;
        pend_.dAll = dAll; pend_.dNoise = dNoise; pend_.dBody = dBody; pend_.dTop = dTop;
        pend_.dPall = dPall; pend_.dPnoise = dPnoise; pend_.dPbody = dPbody;
        pend_.stage = 1;
        pending_ = true;
    }

    void finish(float dNoise2, float dBody2, float dTop2) {
        using namespace SnareFeat;
        float late[COUNT] = {0};
        late[ATTACK2] = pend_.mAll - pend_.dPall;
        late[NOISE_ATTACK2] = pend_.mNoise - pend_.dPnoise;
        late[BODY_RISE2] = pend_.mBody - pend_.dPbody;
        late[DECAY2_NOISE] = dNoise2 - pend_.dNoise;
        late[DECAY2_BODY] = dBody2 - pend_.dBody;
        late[DECAY1_NOISE] = pend_.dNoise1 - pend_.dNoise;
        late[DECAY2_TOP] = dTop2 - pend_.dTop;
        late[NOISE_OUTLASTS_BODY] = late[DECAY2_NOISE] - late[DECAY2_BODY];
        float l = pend_.logit, h = pend_.hitLogit;
        for (uint8_t f = 0; f < COUNT; f++)
            if (delayed(f) && featureOn(f)) l += terms(f, late[f], pend_.anchor, h);
        // the shared weights, then the warm-up count
        if (accw_ > 0.0f) madw_ = (1.0f - C::ALPHA) * madw_ + C::ALPHA;
        if (pend_.anchor) accw_ = (1.0f - C::ALPHA) * accw_ + C::ALPHA;
        if (seen_ < 255) seen_++;
        decided_++;
        lastN_ = pend_.n;
        lastScored_ = pend_.scored;
        if (pend_.scored) {
            logit_ = l;
            const float lc = l > 30.0f ? 30.0f : (l < -30.0f ? -30.0f : l);   // expf stays finite (-Ofast)
            p_ = 1.0f / (1.0f + exp2Fast(-lc * 1.44269504f));   // e^-l = 2^(-l / ln 2)
            const float hc = h > 30.0f ? 30.0f : (h < -30.0f ? -30.0f : h);
            pHit_ = 1.0f / (1.0f + exp2Fast(-hc * 1.44269504f));
            hitLate_ = h - pend_.hitLogit;
            lastEvent_ = l >= C::LOGIT_TAU;
            hasP_ = true;
            scored_++;
            if (lastEvent_) events_++;
        } else {
            lastEvent_ = false;
        }
#ifdef BLINKY_HOST_HARNESS
        if (decideHook) decideHook(*this);
#endif
    }

    static bool featureOn(uint8_t f) { return C::rawIdx(f) >= 0 || C::zIdx(f) >= 0; }
    static float bandHz(int b) {
        return (SnareFeat::EDGES[b] + SnareFeat::EDGES[b + 1]) * 0.5f * SnareFeat::BIN_HZ;
    }

    // the frames before
    float prevT_[NB] = {0};
    float prevPulse_ = 0.0f;
    uint8_t seenFrames_ = 0;
    // prominence rings (the k frames before the candidate)
    float ringAll_[RING_ALL > 0 ? RING_ALL : 1] = {0};
    float ringNoise_[RING_NOISE > 0 ? RING_NOISE : 1] = {0};
    uint8_t ringHead_ = 0, ringFill_ = 0;
    // the normaliser
    float acc_[NZ > 0 ? NZ : 1] = {0};
    float mad_[NZ > 0 ? NZ : 1] = {0};
    float accw_ = 0.0f, madw_ = 0.0f, q_ = 0.0f, qdev_ = 0.0f, qw_ = 0.0f;
    bool qInit_ = false;
    uint8_t seen_ = 0;
    // the pending candidate
    struct Pending {
        float logit = 0.0f, hitLogit = 0.0f;
        uint32_t n = 0;
        float dAll = 0.0f, dNoise = 0.0f, dBody = 0.0f, dTop = 0.0f, dPall = 0.0f, dPnoise = 0.0f, dPbody = 0.0f;
        float mAll = 0.0f, mNoise = 0.0f, mBody = 0.0f, dNoise1 = 0.0f;
        uint8_t stage = 0;
        bool anchor = false, scored = false;
        bool refit = false;   // Design 2: the refit hit weights (SnareCtx::refit at its frame; fills padding)
    } pend_;
    bool pending_ = false;
    // outputs
    float p_ = 0.0f, logit_ = 0.0f, pHit_ = 0.0f, hitLate_ = 0.0f;
    bool hasP_ = false, lastEvent_ = false, lastScored_ = false;
    bool restart_ = false;   // newTrack() was called: the normaliser restarts at the next candidate (fills padding)
    uint32_t lastN_ = 0, decided_ = 0, scored_ = 0, events_ = 0, dropped_ = 0;
};

using SnareScore = SnareScoreT<SnareCfgTarget>;
