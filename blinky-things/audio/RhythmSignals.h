#pragma once
// Coupled-rhythm signals (docs/COUPLED_RHYTHM_PLAN_2026_12.md, phase 3).
//
// Fed by AudioTracker at these points, it computes the signals below. Read elsewhere: the pattern lock (the pattern, its predictions and
// the one confidence) and the verifier vote; the rest is reported:
//   onFrame     every spectral frame: un-biased kick (bass-flux) events, gated on the
//               onset candidates ("music present", plan 4.4), and the kick evidence (4.25, KickEvidence.h: is each kick
//               event a percussive column above the kick band or a bass note?)
//   onCycle     every phase wrap: S3 section memory over the previous cycle (4.7). The
//               pattern-sequence table (4.18) and the cycle choice (4.24) that rode on S3's cycles were removed
//               2026-12-08: neither beat the fold's own rule on the same kick input (plan section 9); the period
//               supervisor (S1, 4.5) and the votes' agreement (S2, 4.6) 2027-01-02 (plan 5.3aa)
//   onSnareFrame every spectral frame: the snare score on the onset picker's candidates (SnareScore.h;
//               SNARE_DETECTION_RESEARCH_2026_12.md section 9, stage D): the lock's check and the drum vote
//   onPick      each picked onset, before that frame's onSnareFrame: the onset verifier gives it the hit score (pHit) of
//               the un-biased candidate at its frame (owner, 2026-12-24; ONSET_VERIFIER_DESIGN_2026_12.md), which the vote reads
// The pattern lock signal for the LEDs (PatternLockSignal.h, plan 4.27) rides on these: it reads the gated kick
// events and the snare events in the one log of drum events (DrumEvents.h), and each cycle call checks the cycle that ended and predicts the next one's hits.
//
// No NaN anywhere: the firmware core builds with -Ofast (-ffinite-math-only), which lets the compiler
// drop NaN tests, so "not measured" is an explicit flag (has...()) and no arithmetic can make a NaN.
// Header-only: no build list changes. Times are spectral frames (62.5 per second) on the tracker's
// audio clock (frames processed plus frames lost to overruns), the clock the phase advances on; differences are
// taken as integers before any float, so precision doesn't decay with uptime.

#include <math.h>
#include <stdint.h>
#include <string.h>

// Must-fail mutants of the onset verifier (tests/unit/test_rhythm_signals.cpp, built once per mutant by CI): 0 in every
// real build, where each `VER_MUTANT == n` test is a constant false the compiler removes.
#ifndef VER_MUTANT
#define VER_MUTANT 0
#endif

// Must-fail mutants of the 2027-01-01 audit's fixes (tests/unit/test_rhythm_signals.cpp, built once per mutant by CI):
// 1 the silence clock counts a cut cycle's whole period, 2 S3's cycle starts on the accent,
// 9 an 8-beat cycle's bins not a multiple of 8, 10 two cycles' windows not joined (each from its own bin width), 11 a
// new cycle that isn't a multiple of the last keeps the counts, 12 a silent cycle of another
// tempo starts the memory over, 13 a kick on the next start is this cycle's too (3-8 went with S1 and S2).
#ifndef RS_MUTANT
#define RS_MUTANT 0
#endif

#include "DrumEvents.h"
#include "KickEvidence.h"
#include "PatternLockSignal.h"
#include "PeakPicker.h"
#include "SnareScore.h"
#include "VerifierVote.h"

// Cost profile (plan L6; json info rsStageUs): time spent in the stages inside RhythmSignals' calls, read by
// AudioTracker after each call. Static (function-local, C++11-safe), so the state's size (rsBytes) is unchanged;
// timing only, no output depends on it. now() is unset (nullptr) in the unit tests: nothing is timed there.
struct RsProfile {
    enum Stage : uint8_t { KICK_EVIDENCE = 0, PATTERN_LOCK, COUNT };
    typedef uint32_t (*Now)();
    static Now& now() { static Now f = nullptr; return f; }
    static uint32_t* acc() { static uint32_t a[COUNT] = {0}; return a; }
};
// Adds the ticks of its scope to one stage.
struct RsProfScope {
    uint8_t stage;
    uint32_t t0;
    explicit RsProfScope(uint8_t s) : stage(s), t0(RsProfile::now() ? RsProfile::now()() : 0u) {}
    ~RsProfScope() {
        if (RsProfile::now()) RsProfile::acc()[stage] += RsProfile::now()() - t0;
    }
};

class RhythmSignals {
    friend struct RhythmSignalsTest;   // tests/unit/test_rhythm_signals.cpp reads S3's counts

public:
    // --- constants (plan section 4; the phase 2 values) ---
    static constexpr float FPS = 62.5f;
    static constexpr int PRE_MAX = 2;            // picker: frames looked back for the maximum (30 ms)
    static constexpr int PRE_AVG = 6;            // picker: frames averaged for the threshold (100 ms)
    static constexpr int MIN_GAP = 3;            // picker: frames between events (50 ms)
    static constexpr float KICK_DELTA = 0.02f;   // bass-flux picker delta (leave-one-track-out fit, phase 2)
    static constexpr uint32_t PRESENCE_FRAMES = 125;   // events count within 2 s after an onset candidate
    static constexpr float FAMILY_TOL = 0.04f;
    // A family's largest multiple: the longest cycle the tracker offers is 8 beats (the long-cycle candidates, plan 5.3n)
    // and the shortest one beat.
    static constexpr int FAMILY_MAX = 8;
    static_assert(VerifierVote::ALPHA == SnareCfgTarget::ALPHA && VerifierVote::Q_STEP == SnareCfgTarget::Q_STEP,
                  "4e's quantile moves at the snare normaliser's rates");
    static constexpr float BIN_FRAMES = 2.0f;                 // S3: bin width (frames, 32 ms)
    // S3: the longest cycle offered (264 frames, plan 5.3n), and a beat or a bar of it remapped up to it (33 frames x8)
    static constexpr int MAX_BINS = 160;
    // S3's cycle begins 2 of its bins (3.3-4 frames) before the accent, so an early kick on it isn't cut into the cycle
    // before (the lock's SEAM, plan 5.3q), and every kick it scores (half a bin earlier still) has its evidence:
    // KickEvidence::K frames. Whole bins: a kick keeps the place in its bin it had from the accent.
    static constexpr float SEAM_BINS = RS_MUTANT == 2 ? 0.0f : 2.0f;
    static constexpr uint16_t COUNT_CEIL_Q8 = 200 * 256;
    // At most one kick event per frame (MIN_GAP >= 1), each decided exactly K frames later: never more than K pending.
    static_assert(MIN_GAP >= 1 && KickEvidence::PENDING >= KickEvidence::K, "the kick evidence's queue holds every event");
    static constexpr float FREEZE = 2.0f * FPS, FREEZE_MAX = 30.0f * FPS;
    static constexpr float NOVELTY_EMA = 8.0f * FPS, NOVELTY_MARGIN = 0.3f;
    static constexpr int NOVELTY_CYCLES = 2;

    // --- outputs (reported) ---
    // Each value is meaningful only while its has...() is true (no NaN: see the header).
    float repPred() const { return repPred_; }      // the last cycle's predictability (has: that cycle was scored)
    bool hasRepPred() const { return haveRep_; }
    float repN() const { return repN_; }
    bool hasRepN() const { return haveRepN_; }
    // The onset verifier (owner 2026-12-24: SnareScore::pHit carried to each picked onset, read by the vote). Each pick is
    // settled once: SCORED (the un-biased candidate at its frame was decided and scored: its pHit), WARMUP (decided in
    // the score's normaliser warm-up: no pHit) or UNMATCHED (no candidate at its frame:
    // every pick is one, so only in the snare score's first 2 frames). verifyP(): the last scored pick's pHit (has: once one was scored).
    enum VerifyStatus : uint8_t { VER_SCORED = 0, VER_WARMUP = 1, VER_UNMATCHED = 2 };
    float verifyP() const { return verP_; }
    bool hasVerify() const { return haveVer_; }
    uint32_t verifyFrame() const { return verFrame_; }
    uint32_t verifyPicks() const { return verPicks_; }        // picks reported (onPick calls while the score is on)
    uint32_t verifyCount(VerifyStatus st) const { return verN_[st]; }
    uint8_t verifyWaiting() const { return pickFill_; }        // picks not settled yet (at most 2: see settlePicks)
#if defined(BLINKY_HOST_HARNESS) || defined(BLINKY_RS_UNIT_TEST)
    // Host only (the harness's --verifier-dump, the unit tests): each settled pick, in pick order.
    static inline void (*verifyHook)(uint32_t pickFrame, VerifyStatus st, float pHit) = nullptr;
#endif
    uint32_t s3SkippedLong() const { return s3SkippedLong_; }   // cycles too long for S3's bins (stream "s3x")
    uint32_t kickEvents() const { return kickTotal_; }
    // Host and test reads (the harness's S3 dump): S3's state.
    bool s3Active() const { return s3Active_; }
    int s3Bins() const { return nb_; }
    float s3Cycle() const { return cycle_; }
    float s3P(int i) const { return p(i); }
    uint16_t s3Alpha(int i) const { return alpha_[i]; }
    uint16_t s3Beta(int i) const { return beta_[i]; }
    // The kick evidence (plan 4.25; the kicks it rejects are left out of the lock's check and the kick gate): each kick event's percussiveness, decided K frames later.
    const KickEvidence& kickEvidence() const { return ke_; }
    // Off (L4): nothing is pushed or decided; nothing else changes.
    void setKickEvidence(bool on) { keOn_ = on; if (!on) ke_.reset(); }

    // The kick gate (plan 4.25, owner-approved 2026-12-06): S3 learns each kick event as a hit only
    // where its slot confirms at least half the busiest slots' rate (the gated slot-confirmation weights of
    // KICK_EVIDENCE_CHOICE_RESEARCH_2026_12.md section 3.2); elsewhere it counts as a miss. Off (the harness's L4
    // check): every event is learned as a hit, as before; the slot counts still follow. Host and test reads: the counts.
    void setKickGate(bool on) { gateOn_ = on; }
    uint8_t s3GateC(int i) const { return gateC_[i]; }
    uint8_t s3GateN(int i) const { return gateN_[i]; }

    // The snare score (stage D; the vote and the lock's check read it): its state and outputs (SnareScore.h). Off (the harness's L4 check): it
    // never steps; nothing else changes.
    const SnareScore& snare() const { return snare_; }
    void setSnare(bool on) {
        snareOn_ = on;
        if (!on) { snare_.reset(); pickFill_ = 0; }
    }

    // The pattern lock signal (plan 4.27): predicted hits, the lock and its history.
    const PatternLockSignal& patternLock() const { return pl_; }
#ifdef BLINKY_HOST_HARNESS
    // Host only (the harness's --snare-restarts): called at each new-track signal, inside onCycle (static: rsBytes is
    // the device's).
    static inline void (*newTrackHook)() = nullptr;
#endif

    void reset() { *this = RhythmSignals(); }

    void onSnareFrame(uint32_t frame, const SnareFrame& in) {
        if (!snareOn_) return;
        const uint32_t events = snare_.events();
        snare_.step(frame, in);
        if (snare_.events() != events) ev_.add(DrumEvents::SNARE, snare_.lastFrame());   // a decided snare event: the lock's check
        if (pickFill_) settlePicks();
    }

    // The onset verifier: one picked onset, by its candidate's frame (AudioTracker::pickOnset), called before
    // onSnareFrame, whose step may start or decide that candidate.
    void onPick(uint32_t frame) {
        if (!snareOn_ && VER_MUTANT != 4) return;
        verPicks_++;
        // settlePicks leaves at most 2 waiting (the pending candidate's frame and one after it), so the ring can't fill
        if (pickFill_ == PICK_RING) {
            settle(picks_[0], VER_UNMATCHED, 0.0f);   // unreachable (see settlePicks); counted, never lost
            for (int i = 1; i < PICK_RING; i++) picks_[i - 1] = picks_[i];
            pickFill_--;
            verOverflow_++;
        }
        picks_[pickFill_++] = frame;
    }
    uint32_t verifyOverflow() const { return verOverflow_; }   // the unreachable case above (the harness checks 0)

    // ---------------------------------------------------------------------------------------------------
    // candidate: the onset candidate's strength this frame, 0 = none (AudioTracker::getCandidatePulse).
    // rawBands: the frame's 11 band means before the compressor (KickEvidence::bandMeans), or nullptr (no kick evidence).
    void onFrame(uint32_t frame, float bassFlux, float candidate, const float* rawBands = nullptr) {
        if (candidate > 0.0f) lastPresence_ = frame, havePresence_ = true;
        const bool present = havePresence_ && frame - lastPresence_ <= PRESENCE_FRAMES;
        const bool kick = kickPick_.step(bassFlux, KICK_DELTA, PRE_MAX, PRE_AVG, MIN_GAP, frame) && present;
        ev_.onFrame(frame);
        if (kick) {
            ev_.add(DrumEvents::KICK, frame);
            kickTotal_++;
        }
        if (keOn_ && rawBands) {
            RsProfScope prof(RsProfile::KICK_EVIDENCE);
            // A decided event the kick evidence rejected is marked: the kick gate and the lock's check leave it out.
            if (ke_.push(frame, rawBands, kick) && !ke_.lastKick()) ev_.add(DrumEvents::REJECTED, ke_.lastFrame());
        }
    }

    // A phase wrap began a cycle of `periodF` frames `back` frames before `frame` (back = phase x period): the
    // cycle that just ended is scored and learned by S3. scratchA, scratchB: two
    // arrays of PatternLockSignal::MAX_BINS floats the pattern lock's fold overwrites; without them
    // it predicts only the fill-ins. hits: the recent hits (HitHistory.h), which the pattern lock folds.
    void onCycle(const HitHistory& hits, uint32_t frame, float back, float periodF, float* scratchA = nullptr,
                 float* scratchB = nullptr) {
        if (havePrev_) scoreCycle(prevFrame_, prevBack_, prevPeriod_, frame, back);
        havePrev_ = true;
        prevFrame_ = frame;
        prevBack_ = back;
        prevPeriod_ = periodF;
        patternLockCycle(hits, frame, back, periodF, scratchA, scratchB);
    }

    // x within FAMILY_TOL of y (R5, plan 4.5): |x - y| <= FAMILY_TOL * y, inclusive. In this cross-multiplied form an exact
    // 4% (integer periods 26 and 25) is exact in single and double precision alike (|r - 1| <= 0.04 didn't: 26/25 rounds
    // below 1.04 in float and above it in double).
    static bool within(float x, float y) { return fabsf(x - y) <= FAMILY_TOL * y; }

private:
    // The pattern lock's cycle report.
    void patternLockCycle(const HitHistory& hits, uint32_t frame, float back, float periodF, float* scratchA,
                          float* scratchB) {
        RsProfScope prof(RsProfile::PATTERN_LOCK);
        pl_.onCycle(hits, ev_, frame, back, periodF, scratchA, scratchB);
    }

    // --- S3 ---
    static int nBins(float periodF) {
        // A multiple of 4; of 8 above the beat range (80 frames), where a cycle can be 8 beats: it divides into its beats.
        const int step = periodF > 80.0f && RS_MUTANT != 9 ? 8 : 4;
        const int nb = step * (int)ceilf(periodF / (step * BIN_FRAMES));
        return nb < 4 ? 4 : nb;
    }

    void s3Reset() {
        memset(alpha_, 0, sizeof(alpha_));
        memset(beta_, 0, sizeof(beta_));
        memset(gateC_, 0, sizeof(gateC_));
        memset(gateN_, 0, sizeof(gateN_));
        haveEma_ = false;
        below_ = 0;
    }

    // Exact remap onto a cycle that is a multiple of the last one (x1/8 to x8, within FAMILY_TOL: counts keep their
    // evidence per second); false: another tempo. The cycle compared with is S3's own last one. Until 2027-01-02
    // it was a multiple of S1's lock, and cycles off that lock were left out: a second opinion on the period beside the
    // tracker's (plan 5.3aa).
    bool s3Remap(float periodF) {
        const float ks[7] = {1.0f, 2.0f, 4.0f, 8.0f, 0.5f, 0.25f, 0.125f};
        int ki = 0;
        while (ki < 7 && !within(periodF, ks[ki] * cycle_)) ki++;
        const float m = ki < 7 ? ks[ki] : RS_MUTANT == 11 ? 1.0f : 0.0f;
        if (m == 1.0f) { cycle_ = periodF; return true; }   // a new bin width; the pointers keep their carry
        if (m == 0.0f) return false;
        if (m > 1.0f) {
            const int k = (int)(m + 0.5f);
            if (nb_ * k > MAX_BINS) return false;
            for (int i = nb_ * k - 1; i >= 0; i--) {
                alpha_[i] = alpha_[i % nb_] / k;
                beta_[i] = beta_[i % nb_] / k;
                gateC_[i] = (uint8_t)(gateC_[i % nb_] / k);
                gateN_[i] = (uint8_t)(gateN_[i % nb_] / k);
            }
            nb_ *= k;
        } else {
            const int k = (int)(1.0f / m + 0.5f);
            if (nb_ % k) return false;
            const int nn = nb_ / k;
            for (int i = 0; i < nn; i++) {
                uint32_t a = 0, b = 0, c = 0, n = 0;
                for (int j = 0; j < k; j++) {
                    a += alpha_[i + j * nn];
                    b += beta_[i + j * nn];
                    c += gateC_[i + j * nn];
                    n += gateN_[i + j * nn];
                }
                // the ceiling, keeping the ratio (the slot counts with it: n <= alpha + beta in whole events, so they
                // fit uint8 once alpha + beta is within it)
                while (a + b > COUNT_CEIL_Q8) { a /= 2; b /= 2; c /= 2; n /= 2; }
                alpha_[i] = (uint16_t)a;
                beta_[i] = (uint16_t)b;
                gateC_[i] = (uint8_t)c;
                gateN_[i] = (uint8_t)n;
            }
            nb_ = nn;
        }
        cycle_ = periodF;
        return true;
    }

    // --- the kick gate (plan 4.25) ---
    // Which bins of S3's cycle keep their event as a hit, from the slot counts c, n (whole events; quartered first when
    // `novel`, as they will be when the cycle is learned): rho_j = (c_j + 1/2)/(n_j + 1) at least half the reference
    // rate rho* = (C2 + 1/2)/(N2 + 1), C2 = sum c_j^2 and N2 = sum c_j n_j: each bin's confirmation rate weighted by its
    // confirmed events, the rate a confirmed event's slot shows (plan 4.25, redesigned 2026-12-07). The reference
    // until then pooled the bins holding at least half the most events, which assumed the kicks were the densest
    // events; a bass line as dense as the kicks pooled into it and halved the threshold. Exact in integers:
    // 2 (2 c_j + 1)(N2 + 1) >= (n_j + 1)(2 C2 + 1) (uint64: C2, N2 <= 160 x 255^2). With every event confirmed every bin
    // keeps (c = n: rho_j >= 1/2 > rho* / 2).
    void gateKeep(bool novel, bool keep[MAX_BINS]) const {
        uint64_t C2 = 0, N2 = 0;
        for (int i = 0; i < nb_; i++) {
            const uint64_t c = novel ? gateC_[i] / 4u : gateC_[i], n = novel ? gateN_[i] / 4u : gateN_[i];
            C2 += c * c;
            N2 += c * n;
        }
        for (int i = 0; i < nb_; i++) {
            const uint64_t c = novel ? gateC_[i] / 4u : gateC_[i], n = novel ? gateN_[i] / 4u : gateN_[i];
            keep[i] = !gateOn_ || 2u * (2u * c + 1u) * (N2 + 1u) >= (n + 1u) * (2u * C2 + 1u);
        }
    }
    // S3's p of bin i above bin j's, as they will be after this cycle's novelty quarter (when `novel`): the snap reads
    // it. Exact in the Q8 integers (cross-multiplied): since 2026-12-07's removal of the p > 0.5
    // floor, low-p ties such as (alpha 0, beta 1) against (1, 4), both 1/4, are reachable, and a float compare could
    // break them either way under the core's -Ofast.
    bool pAfterGt(int i, int j, bool novel) const {
        const int64_t ai = novel ? alpha_[i] / 4 : alpha_[i], bi = novel ? beta_[i] / 4 : beta_[i];
        const int64_t aj = novel ? alpha_[j] / 4 : alpha_[j], bj = novel ? beta_[j] / 4 : beta_[j];
        return (ai + 128) * (aj + bj + 256) > (aj + 128) * (ai + bi + 256);
    }

    // The cycle's snap (repetition.py snap(), plan 4.7) and the kick gate's verdicts (plan 4.25), read on S3's counts
    // as they will be after this cycle's novelty quarter when `novel`, within the nh heard bins: learn = the snapped
    // hits, confL = the learned
    // bin's event confirmed, moved = each hit's snap (-1, 0, +1), keepBin = the gate per bin, keepHit = each raw hit's
    // verdict (its snapped bin's). One-bin jitter goes to the bin that already expects it: an event near a bin edge must
    // not split into two bins, whatever its slot's rate (no floor on p, plan 10 item 7).
    void snapAndGate(const bool* hits, const bool* conf, bool novel, int nh, bool* learn, bool* confL, int8_t* moved,
                     bool* keepBin, bool* keepHit) const {
        for (int i = 0; i < nb_; i++) { learn[i] = hits[i]; confL[i] = conf[i]; moved[i] = 0; }
        for (int i = 0; i < nb_; i++) {
            if (!hits[i]) continue;
            int best = i;
            const int nbrs[2] = {(i + nb_ - 1) % nb_, (i + 1) % nb_};
            for (int k = 0; k < 2; k++) {
                const int j = nbrs[k];
                // never into a bin past the next start (nh: the heard bins), which this cycle doesn't learn
                if (j < nh && !hits[j] && !learn[j] && pAfterGt(j, best, novel)) best = j;
            }
            if (best != i) {
                learn[i] = false;
                learn[best] = true;
                confL[i] = false;
                confL[best] = conf[i];
                moved[i] = (int8_t)(best == nbrs[0] ? -1 : 1);
            }
        }
        // the slot counts before this cycle counts it (an event never votes for itself)
        gateKeep(novel, keepBin);
        for (int i = 0; i < nb_; i++) keepHit[i] = hits[i] && keepBin[(i + nb_ + moved[i]) % nb_];
    }

    // Any kick in a cycle that lasted `span`: from half a bin before its start to half a bin before its end, the next start
    // or its period, whichever is first (a kick on the next start is the next cycle's).
    bool anyKick(uint32_t startFrame, float back, float periodF, float span) const {
        const int nb = nBins(periodF);
        const float end = span < periodF && RS_MUTANT != 13 ? span : periodF;
        // Frames whose place in the cycle, frame + back, is in [-half, end - half).
        const float half = periodF / nb * 0.5f;
        const DrumEvents::Reader rd(ev_, startFrame);
        for (int32_t r = rd.next(DrumEvents::KICKS, (int32_t)floorf(-half - back), rd.maxRel); r != DrumEvents::NONE;
             r = rd.next(DrumEvents::KICKS, r + 1, rd.maxRel)) {
            const float rel = (float)r + back;
            if (rel >= end - half) break;
            if (!(rel < -half)) return true;
        }
        return false;
    }

    // S3's new-track signal: the snare score's normaliser restarts.
    void newTrackSignal() {
        snare_.newTrack();
#ifdef BLINKY_HOST_HARNESS
        if (newTrackHook) newTrackHook();
#endif
    }

    // S3's silence clock (plan 4.7): no kick for FREEZE (2 s) freezes the counts, FREEZE_MAX (30 s) more resets them.
    // Every cycle that ends advances it: scored or too long for S3. Returns true while frozen.
    // The reset is S3's "new track" (repetition.py: IDyOM empties its short-term model per piece): the snare score's
    // track-relative normaliser restarts with it (SnareScore::newTrack; the weights were fitted fresh per track), once
    // per silence: S3 resets again on every cycle until a kick returns.
    // span: the frames the cycle really lasted (a phase correction can cut it short). Until 2027-01-01 a cut cycle counted
    // its whole period, so a breakdown's jumps could reach the reset in a fraction of the time.
    bool silenceStep(bool any, float span) {
        if (any) { quiet_ = 0.0f; frozen_ = 0.0f; }
        else quiet_ += span;
        if (!(quiet_ >= FREEZE)) return false;
        const bool first = !(frozen_ >= FREEZE_MAX);   // the silence's first reset
        frozen_ += span;
        if (frozen_ >= FREEZE_MAX) {
            s3Reset();
            if (first) newTrackSignal();
        }
        return true;
    }

    // A cycle too long for S3's bins: S3 stops until a shorter one, the silence clock runs on (until 2026-12-26 it
    // stopped too: 400-frame cycles through a silence, and the snare score never restarted for the next track).
    void skipLong(bool any, float span) {
        s3Active_ = false;
        s3SkippedLong_++;
        silenceStep(any, span);
    }

    // The bins of this cycle heard before the next one began (plan 4.7, 2026-12-08, a code review): a forward phase
    // correction reports the next cycle at a decision, after it began, so this cycle can end before its period is out.
    // Bin b (centred b x period / nb after the start) is heard when it lies before the next start: b x period < span x
    // nb, span = the next start (now - nextBack) less this start (startFrame - back). Exact in integers (Q8 frames): the
    // count is ceil(span x nb / period), at most nb (span >= period: a whole cycle). Bins at or after
    // the next start are neither hit nor miss for this cycle; its kicks there are the next cycle's.
    static int heardBins(uint32_t startFrame, float back, float periodF, uint32_t now, float nextBack, int nb) {
        const int64_t e = (int64_t)(int32_t)(now - startFrame) * 256 + (int64_t)lroundf((back - nextBack) * 256.0f);
        const int64_t c = (int64_t)lroundf(periodF * 256.0f);
        if (e <= 0 || c <= 0) return 0;
        const int64_t h = (e * nb + c - 1) / c;
        return h < nb ? (int)h : nb;
    }

    void scoreCycle(uint32_t startFrame, float back, float periodF, uint32_t now, float nextBack) {
        // Until this cycle is scored: a skipped cycle (silent on another tempo, too long) reports no value, not the last one; repN
        // too (until 2026-12-08 it kept streaming the last measured value through skipped cycles).
        haveRep_ = false;
        haveRepN_ = false;
        const float span = (float)(int32_t)(now - startFrame) + (back - nextBack);   // start to next start
        const float quiet = RS_MUTANT == 1 ? periodF : span;
        if (!s3Active_) {
            nb_ = nBins(periodF);
            if (nb_ > MAX_BINS) { skipLong(anyKick(startFrame, back, periodF, span), quiet); return; }
            cycle_ = periodF;
            s3Reset();
            s3Active_ = true;
        } else if (fabsf(periodF / cycle_ - 1.0f) > 1e-3f && !s3Remap(periodF)) {
            // Another tempo: the memory starts over on it, once a cycle of it holds a kick. In silence the ACF decides x2
            // and x3 periods, and the counts last through a breakdown.
            if (!anyKick(startFrame, back, periodF, span) && RS_MUTANT != 12) {
                silenceStep(false, quiet);
                return;
            }
            nb_ = nBins(periodF);
            if (nb_ > MAX_BINS) { skipLong(anyKick(startFrame, back, periodF, span), quiet); return; }
            cycle_ = periodF;
            s3Reset();
        }
        const float seam = SEAM_BINS * periodF / nb_;
        back += seam;
        nextBack += seam;
        bool hits[MAX_BINS] = {false};
        bool conf[MAX_BINS] = {false};   // the bin's event not rejected by the kick evidence (so far: the kick gate)
        bool any = false;
        // The cycle ends at the next start or at its period, whichever is first: a forward phase correction can start
        // the next cycle before this one's period is out (plan 4.7, 2026-12-08). Only the heard bins (heardBins) learn.
        const float end = span < periodF ? span : periodF;
        const int nh = heardBins(startFrame, back, periodF, now, nextBack, nb_);
        // The cycle collects from half a bin before its start to half a bin before its end: a kick just before the next
        // start is the next cycle's bin 0 (repetition.py cycle_hits), never this cycle's too.
        const float half = periodF / nb_ * 0.5f;
        // The half bin and the seam are this cycle's: with another bin width the last cycle's window ended elsewhere, so
        // this one begins where that one stopped (no kick learned twice), or up to a bin before its own start (none lost
        // between them). Kick frames are whole: collectedTo_ is the first one no cycle has read.
        const DrumEvents::Reader rd(ev_, startFrame);
        int32_t from = (int32_t)ceilf(-half - back);
        const int32_t left = (int32_t)(collectedTo_ - startFrame);
        if (haveCollected_ && (float)(from - left) * nb_ <= periodF && RS_MUTANT != 10) from = left;
        collectedTo_ = startFrame + (uint32_t)(int32_t)ceilf(end - half - back);
        haveCollected_ = true;
        for (int32_t r = rd.next(DrumEvents::KICKS, from, rd.maxRel); r != DrumEvents::NONE;
             r = rd.next(DrumEvents::KICKS, r + 1, rd.maxRel)) {
            const float rel = (float)r + back;
            if (rel >= end - half) break;
            int b = (int)lroundf(rel / periodF * nb_);
            if (b < 0) b = 0;
            if (b > nb_ - 1) b = nb_ - 1;
            if (b >= nh) {   // past the next start (the float edge against the integer count): the next cycle's
                collectedTo_ = startFrame + (uint32_t)r;
                break;
            }
            hits[b] = true;
            if (rd.kept(r)) conf[b] = true;
            any = true;
        }
        repN_ = 0.0f;
        for (int i = 0; i < nb_; i++) repN_ += (alpha_[i] + beta_[i]) / 256.0f;
        repN_ /= nb_;
        haveRepN_ = true;
        if (silenceStep(any, quiet)) return;   // freeze / reset on silence
        bool novel = false;
        // The snap and the kick gate's verdicts on the counts before this cycle (S3's counts as they are now): the
        // cycle is scored on its kept hits, the events the memory learns as hits (fixed 2026-12-08: scoring every event
        // charged each gated one about 8.6 bits against the miss the memory had learned for it, so the kick gate drove
        // repPred below 0 on steady tracks).
        // On a novelty cycle the verdicts are read again below, on the quartered counts the cycle is learned into.
        bool learn[MAX_BINS];
        bool confL[MAX_BINS];   // the learned bin's event confirmed
        int8_t moved[MAX_BINS];  // each hit's snap: -1, 0 or +1 bin
        bool keepBin[MAX_BINS], keepHit[MAX_BINS];
        snapAndGate(hits, conf, false, nh, learn, confL, moved, keepBin, keepHit);
        uint32_t sumA = 0, sumAll = 0;
        for (int i = 0; i < nb_; i++) { sumA += alpha_[i]; sumAll += alpha_[i] + beta_[i]; }
        if (sumAll > 0 && any) {
            const float r = (sumA / 256.0f + 0.5f) / (sumAll / 256.0f + 1.0f);
            const float bitsHit = log2f(r), bitsMiss = log2f(1.0f - r);   // the same in every bin
            float ic = 0.0f, ic0 = 0.0f;
            for (int i = 0; i < nh; i++) {   // the heard bins: the rest are neither hit nor miss
                const int ip = (i + nb_ - 1) % nb_, in = (i + 1) % nb_;
                const bool covered = keepHit[i] || keepHit[ip] || keepHit[in];
                if (keepHit[i]) {
                    float q = p(i);
                    if (p(ip) > q) q = p(ip);
                    if (p(in) > q) q = p(in);
                    ic -= log2f(q);
                    ic0 -= bitsHit;
                } else if (!covered) {
                    ic -= log2f(1.0f - p(i));
                    ic0 -= bitsMiss;
                }
            }
            if (ic0 > 0.0f) {
                repPred_ = 1.0f - ic / ic0;
                haveRep_ = true;
                if (!haveEma_) { ema_ = repPred_; haveEma_ = true; }
                else {
                    below_ = repPred_ < ema_ - NOVELTY_MARGIN ? below_ + 1 : 0;
                    ema_ += (1.0f - expf(-periodF / NOVELTY_EMA)) * (repPred_ - ema_);
                }
                if (below_ >= NOVELTY_CYCLES) {   // S3's counts x0.25 below
                    below_ = 0;
                    novel = true;
                }
            }
        }
        // Learned on S3's counts as they will be after this cycle's novelty quarter (below).
        if (novel) {
            snapAndGate(hits, conf, true, nh, learn, confL, moved, keepBin, keepHit);
            for (int i = 0; i < nb_; i++) {
                alpha_[i] /= 4;
                beta_[i] /= 4;
                gateC_[i] /= 4;
                gateN_[i] /= 4;
            }
        }
        // learn (no forgetting: build-up section memory), with the count ceiling: a kept event is a hit, a gated one a
        // miss; every event counts in its bin's n, a confirmed one in c. The heard bins only (heardBins).
        for (int i = 0; i < nh; i++) {
            if (learn[i] && keepBin[i]) alpha_[i] += 256; else beta_[i] += 256;
            if (learn[i]) {
                gateN_[i]++;
                if (confL[i]) gateC_[i]++;
            }
            if ((uint32_t)alpha_[i] + beta_[i] > COUNT_CEIL_Q8) {
                alpha_[i] /= 2;
                beta_[i] /= 2;
                gateC_[i] /= 2;
                gateN_[i] /= 2;
            }
        }
    }

    float p(int i) const { return (alpha_[i] / 256.0f + 0.5f) / ((alpha_[i] + beta_[i]) / 256.0f + 1.0f); }
    // pickers and events
    PeakPicker<PRE_AVG> kickPick_;
    uint32_t lastPresence_ = 0;
    DrumEvents ev_;                   // the kick and snare events
    uint32_t kickTotal_ = 0;
    // S3
    uint16_t alpha_[MAX_BINS] = {0}, beta_[MAX_BINS] = {0};
    int nb_ = 0;
    float cycle_ = 0.0f;
    float quiet_ = 0.0f, frozen_ = 0.0f, ema_ = 0.0f;
    int below_ = 0;
    float repPred_ = 0.0f, repN_ = 0.0f;
    uint32_t prevFrame_ = 0;
    float prevBack_ = 0.0f, prevPeriod_ = 0.0f;
    uint32_t s3SkippedLong_ = 0;
    // the kick gate (plan 4.25): per S3 bin, the events learned there (n) and the confirmed ones (c), whole counts under
    // S3's section rules (n <= alpha + beta <= 201 events: uint8)
    uint8_t gateC_[MAX_BINS] = {0}, gateN_[MAX_BINS] = {0};

    // the kick evidence (plan 4.25)
    KickEvidence ke_;
    // the snare score (stage D)
    SnareScore snare_;
    // the pattern lock signal (plan 4.27)
    PatternLockSignal pl_;
    // The verifier's picks waiting for their candidate (pick order). The score decides one candidate at a time, in
    // frame order, 2 steps after it starts (SnareScore::step), so after a step a pick is final unless a candidate is
    // pending at or before its frame: a pick at the last decided candidate's frame is scored (or in the warm-up); any
    // other pick before the pending candidate, or any pick with none pending, has no candidate and never will.
    void settlePicks() {
        int k = 0;
        for (int i = 0; i < pickFill_; i++) {
            const uint32_t f = picks_[i];
            const bool at = f == snare_.lastFrame() + (VER_MUTANT == 1 ? 1u : 0u);   // mutant 1: a frame late
            if (snare_.decided() > 0 && at) {
                if (snare_.lastScored()) settle(f, VER_SCORED, VER_MUTANT == 3 ? snare_.p() : snare_.pHit());
                else settle(f, VER_WARMUP, 0.0f);
            } else if (VER_MUTANT != 2 && snare_.pendingCandidate() &&
                       static_cast<int32_t>(f - snare_.pendingFrame()) >= 0) {
                picks_[k++] = f;   // its candidate may be the pending one
            } else {
                settle(f, VER_UNMATCHED, 0.0f);
            }
        }
        pickFill_ = static_cast<uint8_t>(k);
    }
    void settle(uint32_t f, VerifyStatus st, float p) {
        verN_[st]++;
        if (st == VER_SCORED) { verP_ = p; verFrame_ = f; haveVer_ = true; }
#if defined(BLINKY_HOST_HARNESS) || defined(BLINKY_RS_UNIT_TEST)
        if (verifyHook) verifyHook(f, st, p);
#endif
    }

    static constexpr int PICK_RING = 4;
    uint32_t picks_[PICK_RING] = {0};   // the verifier's waiting picks
    uint8_t pickFill_ = 0;
    bool haveVer_ = false;
    float verP_ = 0.0f;
    uint32_t verFrame_ = 0, verPicks_ = 0, verOverflow_ = 0;
    uint32_t collectedTo_ = 0;    // S3: the first frame whose kicks no cycle has read (scoreCycle)
    uint32_t verN_[3] = {0, 0, 0};      // by VerifyStatus

    // Small members last, together (R6, 2026-12-07: each lone bool between 4-byte members padded 3 bytes)
    bool havePresence_ = false, s3Active_ = false, haveEma_ = false, haveRep_ = false, haveRepN_ = false;
    bool havePrev_ = false, gateOn_ = true, keOn_ = true, snareOn_ = true, haveCollected_ = false;
};

// R6 (plan 8; the owner's hard cap, 2026-12-07): all of RhythmSignals' state within 4 KB on the nRF52840, raised to
// 5 KB (owner, 2026-12-24; ask before going past it), where the json info's rsBytes is
// this sizeof (it has no pointers, so the host's equals the chip's).
static_assert(sizeof(RhythmSignals) <= 5120, "RhythmSignals over R6's 5 KB: pack or find room, don't trim features");
