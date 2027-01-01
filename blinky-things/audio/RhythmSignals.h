#pragma once
// Coupled-rhythm signals (docs/COUPLED_RHYTHM_PLAN_2026_12.md, phase 3).
//
// Fed by AudioTracker at these points, it computes the signals below. Read elsewhere: the pattern lock (the pattern, its predictions and
// the one confidence), the verifier vote and, with its setting on, H2; the rest is reported:
//   onFrame     every spectral frame: un-biased kick (bass-flux) events, gated on the
//               onset candidates ("music present", plan 4.4), and the kick evidence (4.25, KickEvidence.h: is each kick
//               event a percussive column above the kick band or a bass note?); S5 phase synchrony (4.8, Synchrony.h): each
//               kick event against the nearest hit the pattern lock predicts;
//               the pumping score (4.19, Pumping.h): each kick event's pad-band dip after it, and whether pumping is in
//               force
//   onDecision  every tempo decision: S1 period supervisor (plan 4.5), S2 agreement of the votes with the
//               period in force and with the lock (4.6); the hi-hat grid (4.16, Tatum.h): the tatum of the high band's
//               last 4.1 s (pushed each onFrame), whether today's period is a tatum multiple, and S2's agreement with
//               the tatum's vote added
//   onCycle     every phase wrap: S3 section memory over the previous cycle, following S1's lock (4.7). The
//               pattern-sequence table (4.18) and the cycle choice (4.24) that rode on S3's cycles were removed
//               2026-12-08: neither beat the fold's own rule on the same kick input (plan section 9)
//   onSnareFrame every spectral frame: the snare score on the onset picker's candidates (SnareScore.h;
//               SNARE_DETECTION_RESEARCH_2026_12.md section 9, stage D): the lock's check, the drum vote and S5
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
// 1 the silence clock counts a cut cycle's whole period, 2 S3's bins don't turn with the cycle's start, 3 a pending switch
// is never withdrawn, 4 the old lock's support kept after a switch, 5 rejected kicks reach S5 and the evidence gate, 6 the
// event votes not doubled into the beat range, 7 an event vote is one whole frame, 8 events a frame apart counted as two,
// 9 an 8-beat cycle's bins not a multiple of 8, 10 S3's cycle starts on the accent.
#ifndef RS_MUTANT
#define RS_MUTANT 0
#endif

#include "DrumEvents.h"
#include "KickEvidence.h"
#include "PatternLockSignal.h"
#include "PeakPicker.h"
#include "Pumping.h"
#include "SnareScore.h"
#include "Synchrony.h"
#include "Tatum.h"
#include "VerifierVote.h"

// Cost profile (plan L6; json info rsStageUs): time spent in the stages inside RhythmSignals' calls, read by
// AudioTracker after each call. Static (function-local, C++11-safe), so the state's size (rsBytes) is unchanged;
// timing only, no output depends on it. now() is unset (nullptr) in the unit tests: nothing is timed there.
struct RsProfile {
    enum Stage : uint8_t { KICK_EVIDENCE = 0, VOTES, PATTERN_LOCK, TATUM, COUNT };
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
    static constexpr uint32_t EVIDENCE_FRAMES = 125;   // S1 and S2: a kick event at most 2 s (125 frames) back
    static constexpr int32_t IOI_WINDOW = 500;   // the votes' window: events less than 8 s (500 frames) old
    // Intervals in [100 ms, 1.28 s): up to the longest beat lag the ACF votes search (80 frames), so a kick every two
    // beats below 117 BPM still votes (until 2026-12-08 the range ended at 1.024 s, 64 frames, and those abstained).
    static constexpr float IOI_MIN = 0.10f * FPS, IOI_MAX = 1.28f * FPS;
    static constexpr int IOI_MIN_COUNT = 4;
    static constexpr float FAMILY_TOL = 0.04f;
    // A family's largest multiple: the longest cycle the tracker offers is 8 beats (the long-cycle candidates, plan 5.3n)
    // and the shortest one beat. At x4, one beat and a two-bar cycle of the same music read as two tempos, and S1 switched
    // between them (A11, 2026-12-30).
    static constexpr int FAMILY_MAX = 8;
    static_assert(TATUM_MUTANT != 0 || Tatum::FAMILY_TOL == FAMILY_TOL, "the hi-hat grid's families are S1's");
    static_assert(VerifierVote::ALPHA == SnareCfgTarget::ALPHA && VerifierVote::Q_STEP == SnareCfgTarget::Q_STEP,
                  "4e's quantile moves at the snare normaliser's rates");
    static constexpr float T_SWITCH = 4.5f * FPS;      // S1 window (frames)
    static constexpr float FULL_TOL = 0.15f * FPS;     // S1: the window is full once its run spans T_switch - 0.15 s
    // S1 reads at most one decision per S1_MIN_GAP frames (96 ms), so the 48-entry window holds every decision of the
    // last T_switch at any acfPeriodMs (50-500 ms; at 50 ms it reads every other decision). Plan 4.5.
    static constexpr int S1_MIN_GAP = 6;
    static constexpr int SUP_WIN = 48;                 // S1 window entries
    static_assert((SUP_WIN - 1) * S1_MIN_GAP > T_SWITCH, "S1's window must hold every entry of the last T_switch");
    // Shares as exact integer tests (plan 4.5): a family holds LOCK_SHARE (3/5) when 5 x count >= 3 x n, and the
    // lock's family is below LOCK_LOSE (1/5) when 5 x count < n. (0.6f * n rounded above 3k for some n = 5k.)
    static constexpr int SHARE_NUM = 3, LOSE_NUM = 1, SHARE_DEN = 5;
    static constexpr float SUPPORT_TAU = 8.0f * FPS;   // lockSupport: exponential average, 8 s
    static constexpr float BIN_FRAMES = 2.0f;                 // S3: bin width (frames, 32 ms)
    // S3: the longest cycle offered (264 frames, plan 5.3n), and a beat or a bar of it remapped up to it (33 frames x8)
    static constexpr int MAX_BINS = 160;
    // S3's cycle begins 2 bins before the accent, so an early kick on it isn't cut into the cycle before (the lock's SEAM,
    // plan 5.3q), and every kick it scores is at least KickEvidence::K frames old: its evidence is in.
    static constexpr float S3_SEAM = RS_MUTANT == 10 ? 0.0f : 2.0f * BIN_FRAMES;
    static_assert(RS_MUTANT || S3_SEAM >= KickEvidence::K, "every kick S3 scores has its evidence");
    static constexpr uint16_t COUNT_CEIL_Q8 = 200 * 256;
    // At most one kick event per frame (MIN_GAP >= 1), each decided exactly K frames later: never more than K pending.
    static_assert(MIN_GAP >= 1 && KickEvidence::PENDING >= KickEvidence::K, "the kick evidence's queue holds every event");
    static_assert(Pumping::NB == KickEvidence::NB, "the pumping score reads the kick evidence's band means");
    static_assert(MIN_GAP >= 2, "the pumping score's queue: a cut event is decided the frame after the next event");
    static constexpr float FREEZE = 2.0f * FPS, FREEZE_MAX = 30.0f * FPS;
    static constexpr float NOVELTY_EMA = 8.0f * FPS, NOVELTY_MARGIN = 0.3f;
    static constexpr int NOVELTY_CYCLES = 2;

    // --- outputs (reported) ---
    float lockPeriod() const { return L_; }
    bool locked() const { return locked_; }
    // Each value is meaningful only while its has...() is true (no NaN: see the header).
    float lockSupport() const { return support_; }
    bool hasLockSupport() const { return haveSupport_; }
    float agree() const { return agree_; }          // votes in the family of the period in force (today's decision)
    bool hasAgree() const { return haveAgree_; }
    float agreeLock() const { return agreeLock_; }  // ... in the lock's family
    bool hasAgreeLock() const { return haveAgreeLock_; }
    float repPred() const { return repPred_; }      // the last cycle's predictability (has: that cycle was scored)
    bool hasRepPred() const { return haveRep_; }
    float repN() const { return repN_; }
    bool hasRepN() const { return haveRepN_; }
    // S5 (plan 4.8): synchrony, the running signed offset (ms, + late) and the last event's own offset (has: once an
    // event was placed), and the events placed.
    float sync() const { return sync_.s; }
    float syncPhaseMs() const { return sync_.dMs; }
    float syncLastOffsetMs() const { return lastSyncOffMs_; }
    bool hasSync() const { return sync_.has(); }
    uint32_t syncEvents() const { return sync_.n; }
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
    // The hi-hat grid (plan 4.16, Tatum.h; reported only), as of the last decision: tau, the tatum in frames (has: the
    // window full and a supported peak); tatumOk, today's period a tatum multiple (has: tau and a period); agreeT, S2's
    // agree with the tatum's vote added (has: as agree; equal to agree when tau is absent).
    float tatum() const { return tau_; }
    bool hasTatum() const { return haveTau_; }
    bool tatumOk() const { return tatumOk_; }
    bool hasTatumOk() const { return haveTatumOk_; }
    float agreeT() const { return agreeT_; }
    bool hasAgreeT() const { return haveAgreeT_; }
    // High-flux samples outside [0, 1] the tatum refused (a bug upstream; the harness checks 0).
    uint32_t tatumRejected() const { return tatum_.rejected(); }
    const Tatum& tatumWindow() const { return tatum_; }
    // The pumping score (plan 4.19, Pumping.h; reported only): the latest scored kick event's duck, the pad band's dip
    // after it in dB (has: an event scored); pumping in force (has: 32 scored events decided).
    bool hasDuck() const { return pump_.hasDuck(); }
    float duck() const { return pump_.duck(); }
    bool hasPumping() const { return pump_.hasInForce(); }
    bool pumping() const { return pump_.inForce(); }
    const Pumping& pumpingScore() const { return pump_; }
    uint16_t switches() const { return switches_; }
    uint32_t s3SkippedLong() const { return s3SkippedLong_; }   // cycles too long for S3's bins (stream "s3x")
    uint32_t lastKickFrame() const { return haveKick_ ? lastKick_ : 0; }
    uint32_t kickEvents() const { return kickTotal_; }
    // Host and test reads (the harness's S3 dump): S3's state.
    bool s3Active() const { return s3Active_; }
    int s3Bins() const { return nb_; }
    float s3Cycle() const { return cycle_; }
    float s3P(int i) const { return p(i); }
    uint16_t s3Alpha(int i) const { return alpha_[i]; }
    uint16_t s3Beta(int i) const { return beta_[i]; }
    // The kick evidence (plan 4.25; the kicks it rejects are left out of the lock's check, S1-S5 and the kick gate): each kick event's percussiveness, decided K frames later.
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
    void setPatternLockFill(bool on) { pl_.setFill(on); }   // plan 5.3m, the setting plfill
    // S2's kick+snare vote at a decision (plan 4.6; onDecision's fifth vote): the mode of the intervals between the drums the lock
    // counts (kept kicks and snares), 0 when it abstains. hasEvidence: a kick event at most 2 s back (S1's and S2's evidence gate).
    // Host reads (the harness's --vote-dump, item 8's family series): the chip's own vote, no mirror.
    float drumVote(uint32_t frame) const { return ioiPeriod(ev_, DrumEvents::DRUMS, frame); }
    bool hasEvidence(uint32_t frame) const { return haveKick_ && frame - lastKick_ <= EVIDENCE_FRAMES; }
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
        if (snare_.events() != events) {
            ev_.add(DrumEvents::SNARE, snare_.lastFrame());   // a decided snare event: the lock's check
            placeDrum(snare_.lastFrame());
        }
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
    void onFrame(uint32_t frame, float bassFlux, float highFlux, float candidate, const float* rawBands = nullptr) {
        tatum_.push(highFlux);   // every frame: the hi-hat grid reads the band, never its events (R3)
        if (candidate > 0.0f) lastPresence_ = frame, havePresence_ = true;
        const bool present = havePresence_ && frame - lastPresence_ <= PRESENCE_FRAMES;
        const bool kick = kickPick_.step(bassFlux, KICK_DELTA, PRE_MAX, PRE_AVG, MIN_GAP, frame) && present;
        ev_.onFrame(frame);
        if (kick) {
            ev_.add(DrumEvents::KICK, frame);
            if (!(keOn_ && rawBands)) {   // no kick evidence to wait for
                lastKick_ = frame, haveKick_ = true;
                placeDrum(frame);
            }
            kickTotal_++;
        }
        if (rawBands) pump_.push(frame, rawBands, kick);   // the un-biased kick events, as the kick evidence's
        if (keOn_ && rawBands) {
            RsProfScope prof(RsProfile::KICK_EVIDENCE);
            // A decided event the kick evidence rejected is marked: the kick gate and the lock's check leave it out.
            if (ke_.push(frame, rawBands, kick)) {
                if (!ke_.lastKick()) ev_.add(DrumEvents::REJECTED, ke_.lastFrame());
                if (ke_.lastKick() || RS_MUTANT == 5) placeDrum(ke_.lastFrame());
            }
        }
    }

    // g: today's period (frames; <= 0 = no candidate). srcLag/srcStr: each ACF source's best beat lag, the lag in
    // 20-80 frames (every one) where its normalized autocorrelation is largest, and that value (plan 4.6;
    // AudioTracker::acfSnapshot). tauIn: the tatum already measured for this decision (H2 on, at its snapshot: plan
    // 5.3h), reported as is; nullptr (H2 off, the default): measured here on the window as it stands.
    void onDecision(uint32_t frame, float g, const int srcLag[3], const float srcStr[3],
                    const Tatum::Measured* tauIn = nullptr) {
        // A kick event at most 2 s back, inclusive (plan 4.5): age <= 125 frames.
        const bool evidence = hasEvidence(frame);
        float votes[6];   // the three sources, the two event votes, and the tatum's
        int nv = 0;
        for (int s = 0; s < 3; s++) votes[nv++] = (srcStr[s] > 0.05f && srcLag[s] > 0) ? (float)srcLag[s] : 0.0f;
        {
            RsProfScope prof(RsProfile::VOTES);
            // (doubled into the beat range: an 8th or a 16th is x16 or x32 of an 8-beat cycle, past a family's reach)
            votes[nv++] = ioiPeriod(ev_, DrumEvents::KEPT_KICKS, frame);
            votes[nv++] = drumVote(frame);
        }
        for (int i = 3; i < 5; i++)
            while (votes[i] > 0.0f && votes[i] < 20.0f && RS_MUTANT != 6) votes[i] *= 2.0f;
        const bool reopen = evidence && recentReps_ == NOVELTY_CYCLES && recentMax_ < 0.0f;
        decide(frame, g, reopen, evidence);
        // Like S1's decisions, agreement needs music: without kick events in the last 2 s it is undefined. On room
        // noise the ACF still decides a period and its source votes clear the 0.05 floor (agree read about 0.3 on the
        // synthetic A9 until 2026-12-04; plan 4.6 expects undefined).
        haveAgree_ = evidence && agreement(g, votes, nv, agree_);
        haveAgreeLock_ = evidence && agreement(L_, votes, nv, agreeLock_);
        // The hi-hat grid (plan 4.16): tau on the window as it stands, its mark on today's period, and agree_t
        if (tauIn) {
            haveTau_ = tauIn->have;
            if (haveTau_) tau_ = tauIn->tau;
        } else {
            RsProfScope prof(RsProfile::TATUM);
            haveTau_ = tatum_.compute(tau_);
        }
        haveTatumOk_ = haveTau_ && g > 0.0f;
        tatumOk_ = haveTatumOk_ && Tatum::ok(g, tau_);
        if (haveTau_) votes[nv++] = Tatum::vote(tau_);
        haveAgreeT_ = evidence && agreement(g, votes, nv, agreeT_);
    }

    // A phase wrap began a cycle of `periodF` frames `back` frames before `frame` (back = phase x period): S1's
    // pending switch applies, and the cycle that just ended is scored and learned by S3. scratchA, scratchB: two
    // arrays of PatternLockSignal::MAX_BINS floats the pattern lock's fold overwrites; without them
    // it predicts nothing. hits: the recent hits (HitHistory.h), which the pattern lock folds.
    void onCycle(const HitHistory& hits, uint32_t frame, float back, float periodF, float* scratchA = nullptr,
                 float* scratchB = nullptr) {
        if (pending_ > 0.0f) {
            L_ = pending_;
            pending_ = 0.0f;
            if (RS_MUTANT != 4) haveSupport_ = false;   // the old lock's
            switches_++;
        }
        if (havePrev_) {
            scoreCycle(prevFrame_, prevBack_ + S3_SEAM, prevPeriod_, prevLock_, prevSw_, frame, back + S3_SEAM);
            s3Align(frame, back);
            // S1's re-open reads the last two ENDED cycles, both scored (phase2_study.completed_reps): an unscored
            // cycle (off the lock, frozen, too long) ends the run, so a collapse from before a breakdown can't
            // re-open the lock after it.
            if (!haveRep_) recentReps_ = 0;
        }
        havePrev_ = true;
        prevFrame_ = frame;
        prevBack_ = back;
        prevPeriod_ = periodF;
        // The lock S3 follows for this cycle (plan 4.5, 4.7; phase2_study.cycle_lock_of): S1's lock as of this report.
        // A switch applied at this boundary (above) is in force for the cycle it starts. Before the first lock there is
        // none (L follows g until then, which is not a lock), and a cycle that started before the decision S1 first
        // locked at (a forward phase correction reports the cycle at a decision, `back` frames after its start) started
        // without one. Until 2026-12-05 the chip took L after the call, locked or not.
        prevLock_ = (locked_ && (float)(int32_t)(frame - lockFrame_) >= back) ? L_ : 0.0f;
        prevSw_ = switches_;   // the lock's identity: S1's switches so far (S3's "same lock", s3Remap)
        patternLockCycle(hits, frame, back, periodF, scratchA, scratchB);
    }

    // Families (R5, plan 4.5): x within FAMILY_TOL of m * y means |x - m y| <= FAMILY_TOL * m y, inclusive. In this
    // cross-multiplied form an exact 4% (integer lags 26 and 25, 52 and 25) is exact in single and double precision
    // alike, so the chip and the references put it on the same side (|r - 1| <= 0.04 didn't: 26/25 rounds below 1.04 in
    // float and above it in double).
    static bool within(float x, float y) { return fabsf(x - y) <= FAMILY_TOL * y; }
    static bool sameFamily(float a, float b) {
        if (!(a > 0.0f && b > 0.0f)) return false;
        const float hi = a > b ? a : b, lo = a > b ? b : a;
        for (int m = 1; m <= FAMILY_MAX; m *= 2)
            if (within(hi, (float)m * lo)) return true;
        return false;
    }
    static bool ratioOne(float a, float b) {
        const float hi = a > b ? a : b, lo = a > b ? b : a;
        return within(hi, lo);
    }

private:
    // The pattern lock's cycle report.
    void patternLockCycle(const HitHistory& hits, uint32_t frame, float back, float periodF, float* scratchA,
                          float* scratchB) {
        RsProfScope prof(RsProfile::PATTERN_LOCK);
        pl_.onCycle(hits, ev_, frame, back, periodF, scratchA, scratchB);
    }

    // The interval between the events of `w` in the last IOI_WINDOW frames ((t - 8 s, t]: one exactly 500 frames old is
    // out), its mode in whole frames within [IOI_MIN, IOI_MAX) (ties: the shortest); 0 without IOI_MIN_COUNT intervals.
    // Each frame of it is 3-14% of a fast one, so the mode's mean takes its neighbours in too (a
    // period between two frames alternates between them), and events closer than MIN_GAP are one hit (a kick and its
    // snare a frame apart split every interval around them). 2027-01-01.
    static float ioiPeriod(const DrumEvents& ev, DrumEvents::Want w, uint32_t now) {
        static constexpr int LO = 6, HI = 80;   // [IOI_MIN, IOI_MAX) in whole frames: 7..79
        uint8_t counts[HI + 1] = {0};
        int nd = 0;
        const DrumEvents::Reader rd(ev, now);
        int32_t prev = DrumEvents::NONE;
        for (int32_t r = rd.next(w, 1 - IOI_WINDOW, 0); r != DrumEvents::NONE; r = rd.next(w, r + 1, 0)) {
            if (prev != DrumEvents::NONE) {
                const int d = r - prev;
                if (d < MIN_GAP && RS_MUTANT != 8) continue;
                if (d > LO && d < HI) { counts[d]++; nd++; }
            }
            prev = r;
        }
        if (nd < IOI_MIN_COUNT) return 0.0f;
        int top = 0, best = 0;
        for (int d = LO + 1; d < HI; d++) {
            const int c = counts[d] * 2 + counts[d - 1] + counts[d + 1];   // the frame itself weighs double
            if (c > best) best = c, top = d;
        }
        if (RS_MUTANT == 7) return static_cast<float>(top);
        const int n = counts[top - 1] + counts[top] + counts[top + 1];
        return static_cast<float>((top - 1) * counts[top - 1] + top * counts[top] + (top + 1) * counts[top + 1]) / n;
    }

    // Share of the votes with evidence in P's family into `out`; false (out untouched) with no P or no evidence.
    static bool agreement(float P, const float* votes, int nv, float& out) {
        if (!(P > 0.0f)) return false;
        int n = 0, a = 0;
        for (int i = 0; i < nv; i++) {
            if (!(votes[i] > 0.0f)) continue;
            n++;
            if (sameFamily(votes[i], P)) a++;
        }
        if (!n) return false;
        out = (float)a / n;
        return true;
    }

    // --- S1 ---
    // Plan 4.5. The window is the decisions S1 read in the last T_switch, kept whole; a re-open halves the span the
    // shares are taken over, and the older entries count again once it ends (a view, not a deletion). It is full once
    // the run of entries it holds has lasted span - 0.15 s; a run starts at an entry that finds no other in the span.
    void decide(uint32_t frame, float g, bool reopen, bool evidence) {
        const float span = reopen ? T_SWITCH / 2.0f : T_SWITCH;
        if (!(g > 0.0f) || !evidence) return;
        const int newest = (winHead_ + SUP_WIN - 1) % SUP_WIN;
        if (winCount_ && frame - winFrame_[newest] < (uint32_t)S1_MIN_GAP) return;   // at most one per 96 ms
        if (!winCount_ || !((float)(frame - winFrame_[newest]) <= span)) runStart_ = frame;
        winFrame_[winHead_] = frame;
        winG_[winHead_] = g;
        winHead_ = (winHead_ + 1) % SUP_WIN;
        if (winCount_ < SUP_WIN) winCount_++;
        // the entries within the span, oldest first
        float gs[SUP_WIN];
        int n = 0;
        for (int k = winCount_ - 1; k >= 0; k--) {
            const int i = (winHead_ + SUP_WIN - 1 - k) % SUP_WIN;
            if ((float)(frame - winFrame_[i]) <= span) gs[n++] = winG_[i];
        }
        const bool full = (float)(frame - runStart_) >= span - FULL_TOL;
        if (!locked_) {
            L_ = g;
            float rep, cent;
            int top = topFamily(gs, n, rep, cent);
            if (full && top * SHARE_DEN >= SHARE_NUM * n) {
                L_ = foldTo(g, cent) > 0.0f ? g : rep;
                locked_ = true;
                lockFrame_ = frame;
                lastSupportFrame_ = frame;
            }
            return;
        }
        // lockSupport: exponential average (tau 8 s) of "this decision is in the lock's family"
        const bool agreeL = sameFamily(g, L_);
        const float dt = (float)(frame - lastSupportFrame_);
        const float a = 1.0f - expf(-dt / SUPPORT_TAU);
        support_ = haveSupport_ ? support_ + a * ((agreeL ? 1.0f : 0.0f) - support_) : (agreeL ? 1.0f : 0.0f);
        haveSupport_ = true;
        lastSupportFrame_ = frame;
        // Within the family L tracks g's tempo at L's own level: g at ratio 1, g moved by x2 or x4 onto L at the other
        // multiples, so the multiple holds and the tempo follows (plan 4.5; until 2026-12-08 L held its value at x2 and
        // x4 and went stale as the tempo drifted there).
        if (agreeL) {
            const float v = foldTo(g, L_);
            if (v > 0.0f) L_ = v;
        }
        if (RS_MUTANT != 3) pending_ = 0.0f;   // judged again at every decision until the cycle ends: it can be withdrawn
        if (full && !(pending_ > 0.0f)) {
            float rep, cent;
            const int top = topFamily(gs, n, rep, cent);
            int mine = 0;
            for (int i = 0; i < n; i++) if (foldTo(gs[i], L_) > 0.0f) mine++;
            if (!(foldTo(L_, cent) > 0.0f) && top * SHARE_DEN >= SHARE_NUM * n && mine * SHARE_DEN < LOSE_NUM * n)
                pending_ = rep;
        }
    }

    // g moved by x1, x2, x4 or x8 (either way) to the value nearest c, if within FAMILY_TOL of c (within(), inclusive);
    // else 0.
    static float foldTo(float g, float c) {
        const float fs[7] = {1.0f, 2.0f, 0.5f, 4.0f, 0.25f, 8.0f, 0.125f};
        float best = 0.0f, bestErr = 1e30f;
        for (int i = 0; i < 7; i++) {
            const float v = g * fs[i];
            const float err = fabsf(v - c);
            if (within(v, c) && err < bestErr) { best = v; bestErr = err; }
        }
        return best;
    }

    // The largest family among gs (first-seen order breaks ties): its size; rep = its latest member. Each family keeps
    // a centroid; a value joins if, folded by x1 to x8, it is within FAMILY_TOL of it (rhythm_ref._families): jitter
    // stays one family and x2 steps can't chain one past x8.
    static int topFamily(const float* gs, int n, float& rep, float& centroid) {
        float cent[SUP_WIN], reps[SUP_WIN];
        uint8_t counts[SUP_WIN];
        int nf = 0;
        for (int i = 0; i < n; i++) {
            int f = 0;
            float v = 0.0f;
            for (; f < nf; f++) {
                v = foldTo(gs[i], cent[f]);
                if (v > 0.0f) break;
            }
            if (f == nf) { cent[nf] = reps[nf] = gs[i]; counts[nf++] = 1; }
            else {
                cent[f] = (cent[f] * counts[f] + v) / (counts[f] + 1);
                reps[f] = gs[i];
                counts[f]++;
            }
        }
        int best = 0;
        for (int f = 1; f < nf; f++) if (counts[f] > counts[best]) best = f;
        rep = nf ? reps[best] : 0.0f;
        centroid = nf ? cent[best] : 0.0f;
        return nf ? counts[best] : 0;
    }

    // S5 (plan 4.8): a drum the lock checks itself on (a kick the kick evidence kept, or a snare), once it is decided,
    // against the nearest hit it predicts. Until 2027-01-01 every bass-flux event counted, and most of those are bass
    // notes the lock leaves out (the kick evidence keeps 10-50% of them on the reviews).
    void placeDrum(uint32_t frame) {
        if (!haveKick_ || (int32_t)(frame - lastKick_) > 0) lastKick_ = frame, haveKick_ = true;
        float off;
        if (!pl_.hitOffset(frame, off)) return;
        lastSyncOffMs_ = off * (1000.0f / FPS);
        sync_.update(lastSyncOffMs_);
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

    // The cycle that begins may start anywhere in S3's: the accent moved (up to a quarter of the cycles on broken beats,
    // 2027-01-01) or a phase correction jumped. The bins turn with it, so each keeps its place in the music; a start
    // within a bin of the expected one is the tempo's drift, followed as before. After a silence, or more than 4 cycles
    // since the last start placed, the time says nothing: the accent is trusted.
    void s3Align(uint32_t frame, float back) {
        if (!s3Active_) { haveRef_ = false; return; }
        const float gone = (float)(int32_t)(frame - refFrame_) + refBack_ - back;   // since the last start
        if (haveRef_ && quiet_ < FREEZE && gone > 0.0f && gone <= 4.5f * cycle_) {
            const float w = cycle_ / nb_;
            float off = fmodf(gone, cycle_);
            if (off > cycle_ * 0.5f) off -= cycle_;
            if (fabsf(off) > w && RS_MUTANT != 2) {
                int s = (int)lroundf(off / w) % nb_;
                if (s < 0) s += nb_;
                turn(alpha_, s);
                turn(beta_, s);
                turn(gateC_, s);
                turn(gateN_, s);
            }
        }
        haveRef_ = true;
        refFrame_ = frame;
        refBack_ = back;
    }
    template <typename T>
    static void flip(T* x, int i, int j) {
        for (; i < j; i++, j--) { const T t = x[i]; x[i] = x[j]; x[j] = t; }
    }
    template <typename T>
    void turn(T* x, int s) const {   // x[i] becomes x[(i + s) % nb_]
        flip(x, 0, s - 1);
        flip(x, s, nb_ - 1);
        flip(x, 0, nb_ - 1);
    }

    // periodF's multiple of the lock (1/8 to 8, a power of two; sameFamily's test), 0 with no lock or off its family.
    static float lockMultiple(float periodF, float lock) {
        if (!(lock > 0.0f && periodF > 0.0f)) return 0.0f;
        const float hi = periodF > lock ? periodF : lock, lo = periodF > lock ? lock : periodF;
        for (float m = 1.0f; m <= (float)FAMILY_MAX; m *= 2.0f)
            if (within(hi, m * lo)) return periodF >= lock ? m : 1.0f / m;
        return 0.0f;
    }

    // The lock S3's cycle was set against (its identity: S1's switch count then) and the cycle's multiple of it (0: no
    // lock), wherever cycle_ is set.
    void followLock(float lockAtStart, uint16_t swAtStart) {
        lockSw_ = swAtStart;
        lockMult_ = lockMultiple(cycle_, lockAtStart > 0.0f ? lockAtStart : 0.0f);
    }

    // Exact remap within a period family (counts keep their evidence per second); false = reset needed. S3 follows
    // S1's lock (plan 4.7: a lock change remaps within the family and resets across it): with the same lock as the one
    // S3's cycle was set against (no S1 switch since: S1's lock follows its in-family decisions, so its value drifts
    // with no lock change) the remap is the change of the cycle's multiple of the lock, so S3 resets only when the lock
    // does. Without a lock (or after a lock change) the new cycle is compared with S3's own. Until 2026-12-07 it always
    // was: in-family steps of up to 4% each chained past the tolerance while the lock stood still (A3: a held 60-frame
    // cycle, 2.05 beats, then 28.6, 0.98 beats, reset S3 on a 29.3 lock). Until 2026-12-08 the same lock was a value
    // within the tolerance of the one recorded, re-recorded at every remap, so S1's drift chained past it instead
    // (reggaeton-fuego-lento's breakdown: 19.58 recorded, then 20.38 with no switch, 4.1% off: a reset).
    bool s3Remap(float periodF, float lockAtStart, uint16_t swAtStart) {
        const float ks[7] = {1.0f, 2.0f, 4.0f, 8.0f, 0.5f, 0.25f, 0.125f};
        float m = 0.0f;
        const float kNew = lockMultiple(periodF, lockAtStart);
        if (kNew > 0.0f && lockMult_ > 0.0f && swAtStart == lockSw_) {
            const float r = kNew / lockMult_;   // a power of two, exact
            for (int ki = 0; ki < 7; ki++)
                if (r == ks[ki]) m = r;
        } else {
            int ki = 0;
            while (ki < 7 && !within(periodF, ks[ki] * cycle_)) ki++;
            if (ki < 7) m = ks[ki];
        }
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

    // Any kick in a cycle of nb bins: from half a bin before its start to half a bin before its end.
    bool anyKick(uint32_t startFrame, float back, float periodF, int nb) const {
        // Frames whose place in the cycle, frame + back, is in [-half, periodF - half).
        const float half = periodF / nb * 0.5f;
        const DrumEvents::Reader rd(ev_, startFrame);
        for (int32_t r = rd.next(DrumEvents::KICKS, (int32_t)floorf(-half - back), rd.maxRel); r != DrumEvents::NONE;
             r = rd.next(DrumEvents::KICKS, r + 1, rd.maxRel)) {
            const float rel = (float)r + back;
            if (rel >= periodF - half) break;
            if (!(rel < -half)) return true;
        }
        return false;
    }

    // S3's new-track signal: the snare score's normaliser restarts.
    void newTrackSignal() {
        snare_.newTrack();
        pump_.reset();   // its verdict is over the last 32 events: the last song's
#ifdef BLINKY_HOST_HARNESS
        if (newTrackHook) newTrackHook();
#endif
    }

    // S3's silence clock (plan 4.7): no kick for FREEZE (2 s) freezes the counts, FREEZE_MAX (30 s) more resets them.
    // Every cycle that ends advances it: scored, off the lock or too long for S3. Returns true while frozen.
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
    // stopped too: four times a 50-frame lock through a silence, and the snare score never restarted for the next track).
    void skipLong(uint32_t startFrame, float back, float periodF, float span) {
        s3Active_ = false;
        s3SkippedLong_++;
        silenceStep(anyKick(startFrame, back, periodF, nBins(periodF)), span);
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

    void scoreCycle(uint32_t startFrame, float back, float periodF, float lockAtStart, uint16_t swAtStart, uint32_t now,
                    float nextBack) {
        // Until this cycle is scored: a skipped cycle (off the lock, too long) reports no value, not the last one; repN
        // too (until 2026-12-08 it kept streaming the last measured value through skipped cycles).
        haveRep_ = false;
        haveRepN_ = false;
        const float span = (float)(int32_t)(now - startFrame) + (back - nextBack);   // start to next start
        const float quiet = RS_MUTANT == 1 ? periodF : span;
        if (lockAtStart > 0.0f && !sameFamily(periodF, lockAtStart)) {
            // Off the lock: nothing scored, learned, remapped or reset by the period; but the silence clock runs, over
            // the cycle's own bins, so a new track arriving after 30 s of silence resets S3 even while the tracker's
            // cycles wander off the lock (they do in silence, where the ACF decides x2 and x3 periods). Plan 4.7. While
            // S3 is inactive too (a cycle too long for it): the snare score's new-track restart rides on this clock.
            silenceStep(anyKick(startFrame, back, periodF, nBins(periodF)), quiet);
            return;
        }
        if (!s3Active_) {
            nb_ = nBins(periodF);
            if (nb_ > MAX_BINS) { skipLong(startFrame, back, periodF, quiet); return; }
            cycle_ = periodF;
            s3Reset();
            s3Active_ = true;
            followLock(lockAtStart, swAtStart);
        } else if (fabsf(periodF / cycle_ - 1.0f) > 1e-3f) {
            if (!s3Remap(periodF, lockAtStart, swAtStart)) {
                nb_ = nBins(periodF);
                if (nb_ > MAX_BINS) { skipLong(startFrame, back, periodF, quiet); return; }
                cycle_ = periodF;
                s3Reset();
            }
            followLock(lockAtStart, swAtStart);
        }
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
        const DrumEvents::Reader rd(ev_, startFrame);
        for (int32_t r = rd.next(DrumEvents::KICKS, (int32_t)floorf(-half - back), rd.maxRel); r != DrumEvents::NONE;
             r = rd.next(DrumEvents::KICKS, r + 1, rd.maxRel)) {
            const float rel = (float)r + back;
            if (rel >= end - half) break;
            if (rel < -half) continue;
            int b = (int)lroundf(rel / periodF * nb_);
            if (b < 0) b = 0;
            if (b > nb_ - 1) b = nb_ - 1;
            if (b >= nh) continue;   // past the next start (the float edge against the integer count): unheard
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
        // repPred below 0 on steady tracks, holding S1's re-open).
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
                if (recentReps_ < NOVELTY_CYCLES) recentReps_++;
                recent_[1] = recent_[0];
                recent_[0] = repPred_;
                recentMax_ = recentReps_ >= 2 ? fmaxf(recent_[0], recent_[1]) : recent_[0];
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
    DrumEvents ev_;                   // the kick, high-band and snare events
    uint32_t lastKick_ = 0;           // S1's evidence
    uint32_t kickTotal_ = 0;
    // S1
    uint32_t winFrame_[SUP_WIN] = {0};   // full frames: a long quiet gap can't alias old entries into the span
    float winG_[SUP_WIN] = {0};
    int winHead_ = 0, winCount_ = 0;
    uint32_t runStart_ = 0;              // the first entry of the window's current run
    float L_ = 0.0f, pending_ = 0.0f;
    uint32_t lockFrame_ = 0;   // the decision S1 first locked at (prevLock_)
    float support_ = 0.0f;
    uint32_t lastSupportFrame_ = 0;
    // S2
    float agree_ = 0.0f, agreeLock_ = 0.0f;
    // S3
    uint16_t alpha_[MAX_BINS] = {0}, beta_[MAX_BINS] = {0};
    int nb_ = 0;
    float cycle_ = 0.0f;
    float lockMult_ = 0.0f;   // followLock (lockSw_ with the small members)
    float quiet_ = 0.0f, frozen_ = 0.0f, ema_ = 0.0f;
    int below_ = 0;
    float repPred_ = 0.0f, repN_ = 0.0f;
    float recent_[2] = {0.0f, 0.0f};
    float recentMax_ = 0.0f;
    int recentReps_ = 0;
    uint32_t prevFrame_ = 0;
    uint32_t refFrame_ = 0;   // s3Align: the last cycle start placed on S3's bins
    float refBack_ = 0.0f;
    float prevBack_ = 0.0f, prevPeriod_ = 0.0f, prevLock_ = 0.0f;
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

    Tatum tatum_;                 // the hi-hat grid (plan 4.16): the high band's last 256 frames, Q24
    Pumping pump_;                // the pumping score (plan 4.19): the pad band's last 32 levels, the events in flight
    float tau_ = 0.0f, agreeT_ = 0.0f;
    Synchrony sync_;              // S5 (plan 4.8)
    float lastSyncOffMs_ = 0.0f;  // the last placed event's own offset, ms
    static constexpr int PICK_RING = 4;
    uint32_t picks_[PICK_RING] = {0};   // the verifier's waiting picks
    uint8_t pickFill_ = 0;
    bool haveVer_ = false;
    float verP_ = 0.0f;
    uint32_t verFrame_ = 0, verPicks_ = 0, verOverflow_ = 0;
    uint32_t verN_[3] = {0, 0, 0};      // by VerifyStatus

    // Small members last, together (R6, 2026-12-07: each lone bool between 4-byte members padded 3 bytes)
    uint16_t switches_ = 0;
    uint16_t lockSw_ = 0, prevSw_ = 0;   // followLock's lock identity (S1's switches then); the reported cycle's
    bool havePresence_ = false, haveKick_ = false, locked_ = false, haveSupport_ = false;
    bool haveAgree_ = false, haveAgreeLock_ = false, s3Active_ = false, haveEma_ = false, haveRep_ = false;
    bool haveRepN_ = false, havePrev_ = false, gateOn_ = true, keOn_ = true, snareOn_ = true;
    bool haveTau_ = false, tatumOk_ = false, haveTatumOk_ = false;
    bool haveAgreeT_ = false;
    bool haveRef_ = false;
};

// R6 (plan 8; the owner's hard cap, 2026-12-07): all of RhythmSignals' state within 4 KB on the nRF52840, raised to
// 5 KB for the hi-hat grid's exact port (owner, 2026-12-24; ask before going past it), where the json info's rsBytes is
// this sizeof (it has no pointers, so the host's equals the chip's).
static_assert(sizeof(RhythmSignals) <= 5120, "RhythmSignals over R6's 5 KB: pack or find room, don't trim features");
