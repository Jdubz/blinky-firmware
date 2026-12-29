#pragma once
// Coupled-rhythm signals (docs/COUPLED_RHYTHM_PLAN_2026_12.md, phase 3).
//
// Fed by AudioTracker at four points, it computes the signals below. Read elsewhere: the trust (Q) by control_.beatTrust, and
// with their settings on the beat gate, the verifier vote and H2; the rest is reported:
//   onFrame     every spectral frame: un-biased kick (bass-flux) and high-band events, gated on un-biased
//               SuperFlux onsets ("music present", plan 4.4), and the kick evidence (4.25, KickEvidence.h: is each kick
//               event a percussive column above the kick band or a bass note?); S5 phase synchrony (4.8, Synchrony.h): each
//               kick event against the nearest kick position the tracker's fold predicts (the pattern lock's reference);
//               the pumping score (4.19, Pumping.h): each kick event's pad-band dip after it, and whether pumping is in
//               force
//   onDecision  every tempo decision: S1 period supervisor (plan 4.5), S2 agreement of the votes with the
//               period in force and with the lock (4.6); the hi-hat grid (4.16, Tatum.h): the tatum of the high band's
//               last 4.1 s (pushed each onFrame), whether today's period is a tatum multiple, and S2's agreement with
//               the tatum's vote added
//   onCycle     every phase wrap: S3 section memory over the previous cycle, following S1's lock (4.7). The
//               pattern-sequence table (4.18) and the cycle choice (4.24) that rode on S3's cycles were removed
//               2026-12-08: neither beat the fold's own rule on the same kick input (plan section 9)
//   onPattern   every PLP analysis: fold peakiness (4.10)
//   onSnareFrame every spectral frame: the snare score on the un-biased shadow picker's candidates (SnareScore.h;
//               SNARE_DETECTION_RESEARCH_2026_12.md section 9, stage D), reported only
//   onPick      each picked onset, before that frame's onSnareFrame: the onset verifier gives it the hit score (pHit) of
//               the un-biased candidate at its frame (owner, 2026-12-24; ONSET_VERIFIER_DESIGN_2026_12.md), reported only
// The pattern lock signal for the LEDs (PatternLockSignal.h, plan 4.27) rides on these: the gated kick events and the
// snare events feed its rings, and each cycle call checks the cycle that ended and predicts the next one's hits.
// 4b's slot cache (SlotCache.h, plan 5.3d; a host switch, the chips run it OFF) rides on S3's cycles: earlier sections'
// posteriors, a recall seeding S3 or read by K_MEM as a fourth memory.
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

#include "KickEvidence.h"
#include "PatternLockSignal.h"
#include "Pumping.h"
#include "SlotCache.h"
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

#ifdef BLINKY_HOST_HARNESS
#ifndef RS_HOST_MUTANT
#define RS_HOST_MUTANT 0   // the host switches' must-fail mutants (tests/unit/test_s3_source.cpp, 1-4); real builds: 0
#endif
#endif

class RhythmSignals {
    friend struct RhythmSignalsTest;   // tests/unit/test_rhythm_signals.cpp reads S3's counts

public:
    // --- constants (plan section 4; the phase 2 values) ---
    static constexpr float FPS = 62.5f;
    static constexpr int PRE_MAX = 2;            // picker: frames looked back for the maximum (30 ms)
    static constexpr int PRE_AVG = 6;            // picker: frames averaged for the threshold (100 ms)
    static constexpr int MIN_GAP = 3;            // picker: frames between events (50 ms)
    static constexpr float KICK_DELTA = 0.02f;   // bass-flux picker delta (leave-one-track-out fit, phase 2)
    // high-band picker delta, on getHighFlux (a per-bin mean, peaks 0.003-0.02): the leave-one-track-out fit
    // against the human snares, all tracks (plan section 9, "Fixed 2026-12-03"); the kick delta, 0.02,
    // never fired on it
    static constexpr float HIGH_DELTA = 0.002745f;
    static constexpr float PRESENCE_DELTA = 8.0f;  // the flux detector's delta, on SuperFlux
    static constexpr int PRESENCE_AVG = 12;
    static constexpr int PRESENCE_MIN_GAP = 2;
    static constexpr uint32_t PRESENCE_FRAMES = 125;   // events count within 2 s after an un-biased onset
    static constexpr uint32_t EVIDENCE_FRAMES = 125;   // S1 and S2: a kick event at most 2 s (125 frames) back
    // Kick and high-band events kept, each ring the newest EVENT_RING (plan 4.6, 8): 8 s at 12 a second (16th notes
    // at 180 BPM). The busiest corpus track averages 6.8 kick events a second (techno-minimal-01: bass notes fire
    // them too), where the old 32-event ring bound on 97% of its decisions. Past 12 a second the votes read the
    // newest 96 events, defined so on both sides (rhythm_ref.EVENT_RING). Frames are stored mod 65536: an event is
    // dropped once EVENT_KEEP frames old (nothing reads one older than about 6 s), so a stored age is never ambiguous.
    static constexpr int EVENT_RING = 96;
    static constexpr uint32_t EVENT_KEEP = 32768;
    static constexpr float IOI_WINDOW = 8.0f * FPS;   // the votes' window: events less than 8 s (500 frames) old
    // Intervals in [100 ms, 1.28 s): up to the longest beat lag the ACF votes search (80 frames), so a kick every two
    // beats below 117 BPM still votes (until 2026-12-08 the range ended at 1.024 s, 64 frames, and those abstained).
    static constexpr float IOI_MIN = 0.10f * FPS, IOI_MAX = 1.28f * FPS, IOI_BIN = 0.016f * FPS;
    static constexpr int IOI_BINS = 74;   // ceil((IOI_MAX - IOI_MIN) / IOI_BIN)
    static constexpr int IOI_MIN_COUNT = 4;
    static constexpr float FAMILY_TOL = 0.04f;
    static_assert(PatternLockSignal::MEM_TOL == FAMILY_TOL, "K_MEM reads S3 at S3's family tolerance");
    static_assert(TATUM_MUTANT != 0 || Tatum::FAMILY_TOL == FAMILY_TOL, "the hi-hat grid's families are S1's");
    static_assert(VerifierVote::ALPHA == SnareCfgTarget::ALPHA && VerifierVote::Q_STEP == SnareCfgTarget::Q_STEP,
                  "4e's quantile moves at the snare normaliser's rates");
    static_assert(SlotCache::TOL == FAMILY_TOL, "4b's slots are read in S3's remap family");
    static_assert(SlotCache::SAVE_Q == PatternLockSignal::Q_SOFT, "4b's save gate is the maps' decision point, K_Q's");
    static_assert(BarCycle::TOL == FAMILY_TOL, "Design 1's families are S1's and S3's");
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
    static constexpr int MAX_BINS = 88;                // S3: cycles up to 2.8 s (a 4-beat bar from 86 BPM)
    static constexpr uint16_t COUNT_CEIL_Q8 = 200 * 256;
    // At most one kick event per frame (MIN_GAP >= 1), each decided exactly K frames later: never more than K pending.
    static_assert(MIN_GAP >= 1 && KickEvidence::PENDING >= KickEvidence::K, "the kick evidence's queue holds every event");
    static_assert(Pumping::NB == KickEvidence::NB, "the pumping score reads the kick evidence's band means");
    static_assert(MIN_GAP >= 2, "the pumping score's queue: a cut event is decided the frame after the next event");
    static constexpr float FREEZE = 2.0f * FPS, FREEZE_MAX = 30.0f * FPS;
    static constexpr float NOVELTY_EMA = 8.0f * FPS, NOVELTY_MARGIN = 0.3f;
    static constexpr int NOVELTY_CYCLES = 2;
    // Trust Q (plan 4a, 4.11): monotone maps from fold peakiness (at the cycle start) and S3's repPred to
    // P(the next cycle's kicks are predicted), fitted on the owner's reviews (plan 4.11, all
    // tracks, 16 knots); Q = the min of the available maps, falling at once and rising with a 2 s time constant.
    static constexpr int TRUST_KNOTS = 16;    // the maps' tables live in updateTrustTarget() (function-local)
    static constexpr float TRUST_RISE = 0.00796808f;   // 1 - exp(-1 / (2 s x 62.5 fps)) per frame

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
    float peakiness() const { return peakiness_; }
    bool hasPeakiness() const { return havePeak_; }
    float trust() const { return trust_; }           // Q (has: once a map input is available)
    // Q's two map values as of the last update (has: hasPeakiness(), hasRepPred()), without Q's rise filter: the
    // pattern lock's host-only gates (PatternLockSignal::qGate(), plan 5.3b)
    float peakMap() const { return peakMap_; }
    float repMap() const { return repMap_; }
    // S5 (plan 4.8): synchrony, the running signed offset (ms, + late) and the last event's own offset (has: once an
    // event was placed), and the events placed.
    float sync() const { return sync_.s; }
    float syncPhaseMs() const { return sync_.dMs; }
    float syncLastOffsetMs() const { return lastSyncOffMs_; }
    bool hasSync() const { return sync_.has(); }
    uint32_t syncEvents() const { return sync_.n; }
    // The onset verifier (owner 2026-12-24: SnareScore::pHit carried to each picked onset; reported only). Each pick is
    // settled once: SCORED (the un-biased candidate at its frame was decided and scored: its pHit), WARMUP (decided in
    // the score's normaliser warm-up: no pHit) or UNMATCHED (no candidate at its frame: the pattern bias admitted a
    // pick the un-biased picker didn't make). verifyP(): the last scored pick's pHit (has: once one was scored).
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
    bool hasTrust() const { return haveTrust_; }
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
    // 4b's slot cache (plan 5.3d; host switch SlotCache::mode(), OFF on the chips): its slots and last call's actions.
    const SlotCache& slotCache() const { return slots_; }
    uint16_t switches() const { return switches_; }
    uint32_t s3SkippedLong() const { return s3SkippedLong_; }   // cycles too long for S3's bins (stream "s3x")
    uint32_t lastKickFrame() const { return haveKick_ ? lastKick_ : 0; }
    uint32_t kickEvents() const { return kickTotal_; }
    uint32_t highEvents() const { return highTotal_; }   // traced, so L3 parity checks the high-band picker itself
    // Host and test reads (the harness's S3 dump): S3's state.
    bool s3Active() const { return s3Active_; }
    int s3Bins() const { return nb_; }
    float s3Cycle() const { return cycle_; }
    float s3P(int i) const { return p(i); }
    uint16_t s3Alpha(int i) const { return alpha_[i]; }
    uint16_t s3Beta(int i) const { return beta_[i]; }
    // The kick evidence (plan 4.25; reported only): each kick event's percussiveness, decided K frames later.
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

    // The snare score (stage D; reported only): its state and outputs (SnareScore.h). Off (the harness's L4 check): it
    // never steps; nothing else changes.
    const SnareScore& snare() const { return snare_; }
    void setSnare(bool on) {
        snareOn_ = on;
        if (!on) { snare_.reset(); pickFill_ = 0; }
    }

    // The pattern lock signal (plan 4.27; reported only): predicted hits, the lock and its history. Host and test
    // switches: the predicted-hits rule (PatternLockSignal::Variant) and the misses that turn the lock off.
    const PatternLockSignal& patternLock() const { return pl_; }
    bool setPatternLockVariant(uint8_t v) { return pl_.setVariant(v); }
    bool setPatternLockMemBias(uint8_t b) { return pl_.setMemBias(b); }
    void setPatternLockOff(int n) { pl_.setLockOff(n); }
    // Part C's Design 1, the bar-cycle filter for K_soft's cycle (BarCycle.h; the setting barcycle, off by default):
    // the switch, a decision's families, and each frame's step of the spread fold (scratch as onCycle's).
    void setBarCycle(bool on) { pl_.setBarCycle(on); }
    void setPatternLockFill(bool on) { pl_.setFill(on); }   // plan 5.3m, the setting plfill
    void setPatternLockShare(bool on) { pl_.setShare(on); }   // plan 5.3n, the setting plshare
    template <class F>
    void refreshBarH2(F factor) { pl_.refreshBarH2(factor); }
    void onBarDecision(uint32_t frame, const BarCycle::Family* f, int nf, int trk, float cycleF) {
        pl_.onBarDecision(frame, f, nf, trk, cycleF);
    }
    void onBarFrame(uint32_t frame, float* scratchA, float* scratchB) { pl_.barStep(frame, scratchA, scratchB); }
    // S2's kick+snare vote at a decision (plan 4.6; onDecision's fifth vote): the mode of the merged kick and high-band
    // event intervals, 0 when it abstains. hasEvidence: a kick event at most 2 s back (S1's and S2's evidence gate).
    // Host reads (the harness's --vote-dump, item 8's family series): the chip's own vote, no mirror.
    float kickHighVote(uint32_t frame) const { return ioiPeriod(kicks_, &highs_, frame); }
    bool hasEvidence(uint32_t frame) const { return haveKick_ && frame - lastKick_ <= EVIDENCE_FRAMES; }
#ifdef BLINKY_HOST_HARNESS
    // Host only (the harness's --snare-restarts): called at each new-track signal, inside onCycle (static: rsBytes is
    // the device's).
    static inline void (*newTrackHook)() = nullptr;
    // Host only (the harness's --s3-events; plan 4.28, the snare memory by PL): the events S3 learns, and with it the
    // structures that ride on S3's cycles in the restored build (the cycle choice and the pattern-sequence table). The
    // chip's S3 learns the kick events (S3_KICKS). S3_HIGH: the high-band events (the snare evidence before stage D).
    // S3_SNARE: snare stage D's events, each pushed when decided at its candidate frame, in place of the high-band
    // events in the high ring (nothing else reads that ring but S2's kick+snare vote, a reported output). Off the kick
    // events the kick gate has no evidence, so the harness runs these with the gate off. Static: rsBytes is the
    // device's; no device build has it.
    enum : uint8_t { S3_KICKS = 0, S3_HIGH = 1, S3_SNARE = 2 };
    static inline uint8_t s3Events = S3_KICKS;
    // Host only (the harness's --s3-couple-dump and --s3-couple-from): S3's two couplings to the rest of the tracker,
    // recorded on one run and replayed on another, so a run whose S3 learns other events keeps the reference run's S1
    // and snare events. reopenHook(frame, reopen) is called at every decision with S1's re-open (S3's last two scored
    // cycles below 0) and returns the re-open S1 uses. restartReplay(frame), when set, is asked at every cycle call
    // whether the reference run's S3 signalled a new track there: the snare score's normaliser restarts then, and S3's
    // own silence resets restart nothing.
    static inline bool (*reopenHook)(uint32_t frame, bool reopen) = nullptr;
    static inline bool (*restartReplay)(uint32_t frame) = nullptr;
#endif

    void reset() { *this = RhythmSignals(); }

    void onSnareFrame(uint32_t frame, const SnareFrame& in) {
        if (!snareOn_) return;
        const uint32_t events = snare_.events(), decided = snare_.decided();
        snare_.step(frame, in);
        // every scored candidate, weighted by the hit score (K_soft's train)
        if (snare_.decided() != decided && snare_.lastScored()) pl_.onCandidate(snare_.lastFrame(), snare_.pHit());
        if (snare_.events() != events) {
            pl_.onSnare(snare_.lastFrame());   // a decided snare event (K_snare's train)
#ifdef BLINKY_HOST_HARNESS
            if (s3Events == S3_SNARE) highs_.push(snare_.lastFrame());   // S3's events (host only): its candidate frame
#endif
        }
        if (pickFill_) settlePicks(snare_.decided() != decided);
    }

    // The onset verifier: one picked onset at `frame` (AudioTracker::pickOnset's pulse), called before onSnareFrame for
    // the same frame, whose step may start the un-biased candidate at that frame.
    void onPick(uint32_t frame) {
#if BC_MUTANT == 6
        pl_.onBiasedPick(frame);   // Design 1's mutant 6: the biased picker's onsets as its target
#endif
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
    // rawBands: the frame's 11 band means before the compressor (KickEvidence::bandMeans), or nullptr (no kick evidence).
    void onFrame(uint32_t frame, float bassFlux, float highFlux, float superFlux, const float* rawBands = nullptr) {
        tatum_.push(highFlux);   // every frame: the hi-hat grid reads the band, never its events (R3)
        if (presence_.step(superFlux, PRESENCE_DELTA, PRE_MAX, PRESENCE_AVG, PRESENCE_MIN_GAP, frame))
            lastPresence_ = frame, havePresence_ = true;
        const bool present = havePresence_ && frame - lastPresence_ <= PRESENCE_FRAMES;
        const bool kick = kickPick_.step(bassFlux, KICK_DELTA, PRE_MAX, PRE_AVG, MIN_GAP, frame) && present;
        const bool high = highPick_.step(highFlux, HIGH_DELTA, PRE_MAX, PRE_AVG, MIN_GAP, frame) && present;
        // Drop events EVENT_KEEP frames old (all of them after a jump that long), so every stored age is < 65536.
        if (haveFrame_ && frame - lastFrame_ >= EVENT_KEEP) kicks_.count = highs_.count = 0;
        kicks_.prune(frame);
        highs_.prune(frame);
        lastFrame_ = frame;
        haveFrame_ = true;
        pl_.onFrame(frame);
        if (kick) {
            kickRejSet(kicks_.head, false);   // the slot the event takes: not rejected (until its decision says so)
            kicks_.push(frame);
            pl_.onKick(frame);
            // S5 (plan 4.8): the event against the fold's predicted kick positions, the cycle in force
            float off;
            if (pl_.foldOffset(frame, off)) {
                lastSyncOffMs_ = off * (1000.0f / FPS);
                sync_.update(lastSyncOffMs_);
            }
            lastKick_ = frame;
            haveKick_ = true;
            kickTotal_++;
        }
        if (high) {
#ifdef BLINKY_HOST_HARNESS
            if (s3Events != S3_SNARE || RS_HOST_MUTANT == 4)   // the high ring holds the snare events instead (host only; mutant 4: both)
#endif
            highs_.push(frame);
            highTotal_++;
        }
        if (rawBands) pump_.push(frame, rawBands, kick);   // the un-biased kick events, as the kick evidence's
        if (keOn_ && rawBands) {
            RsProfScope prof(RsProfile::KICK_EVIDENCE);
            // A decided event the kick evidence rejected is marked in the kick ring: the kick gate reads it.
            if (ke_.push(frame, rawBands, kick) && !ke_.lastKick()) {
                markRejected(ke_.lastFrame(), frame);
                pl_.reject(ke_.lastFrame());
            }
        }
        // Q falls to its target at once and rises toward it with a 2 s time constant.
        if (haveTarget_) {
            if (!haveTrust_ || trustTarget_ <= trust_) trust_ = trustTarget_;
            else trust_ += TRUST_RISE * (trustTarget_ - trust_);
            haveTrust_ = true;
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
            votes[nv++] = ioiPeriod(kicks_, nullptr, frame);
            votes[nv++] = kickHighVote(frame);
        }
        bool reopen = evidence && recentReps_ == NOVELTY_CYCLES && recentMax_ < 0.0f;
#ifdef BLINKY_HOST_HARNESS
        if (reopenHook && RS_HOST_MUTANT != 2) reopen = reopenHook(frame, reopen);   // mutant 2: hook ignored
#endif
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
    // arrays of PatternLockSignal::MAX_BINS floats the pattern lock's fold may overwrite (AudioTracker's
    // updatePlpAnalysis buffers, idle here); without them it predicts nothing. fold, foldLen: the pattern the tracker
    // holds at this report (the one onPattern just read; nullptr: none), the pattern lock's reference.
    // shadow: the pattern lock's shadow record store (plan Part C; PatternLockSignal::Shadow), or nullptr (the default).
    void onCycle(uint32_t frame, float back, float periodF, float* scratchA = nullptr, float* scratchB = nullptr,
                 const float* fold = nullptr, int foldLen = 0, PatternLockSignal::Shadow* shadow = nullptr) {
#ifdef BLINKY_HOST_HARNESS
        // A coupled run (restartReplay): the snare score's normaliser restarts where the reference run's S3 signalled a
        // new track, at this call (there, inside scoreCycle below; nothing in between reads the snare score).
        if (restartReplay && restartReplay(frame)) {
            snare_.newTrack();
            if (newTrackHook) newTrackHook();
        }
#endif
        // mutant 39 (PatternLockSignal.h's numbering): K_MEM reads S3 before it learns the cycle that ended
        if (PL_MUTANT == 39) patternLockCycle(frame, back, periodF, scratchA, scratchB, fold, foldLen, shadow);
        // cppcheck-suppress knownConditionTrueFalse ; a host switch: the harness sets it, the chips never do
        const bool slotsOn = SlotCache::mode() != SlotCache::OFF;
        if (slotsOn) slots_.begin();
        if (pending_ > 0.0f) {
            L_ = pending_;
            pending_ = 0.0f;
            switches_++;
            if (slotsOn) slots_.lockChanged();
        }
        if (havePrev_) {
            scoreCycle(prevFrame_, prevBack_, prevPeriod_, prevLock_, prevSw_, frame, back);
            // S1's re-open reads the last two ENDED cycles, both scored (phase2_study.completed_reps): an unscored
            // cycle (off the lock, frozen, too long) ends the run, so a collapse from before a breakdown can't
            // re-open the lock after it.
            if (!haveRep_) recentReps_ = 0;
        }
        updateTrustTarget();
        // 4b's save gate reads Q as of this report, after the cycle's update (plan 5.3d)
        if (slotsOn) slots_.end(haveTrust_, trust_, S3P{this}, nb_, cycle_, s3MeanCycles());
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
        if (PL_MUTANT != 39) patternLockCycle(frame, back, periodF, scratchA, scratchB, fold, foldLen, shadow);
    }

    void onPattern(const float* p, int n) {
        if (n <= 0) return;
        float mx = p[0], mn = p[0], sum = 0.0f;
        for (int i = 0; i < n; i++) {
            if (p[i] > mx) mx = p[i];
            if (p[i] < mn) mn = p[i];
            sum += p[i];
        }
        peakiness_ = (mx <= 0.0f || mn == mx) ? 0.0f : (mx - sum / n) / mx;
        havePeak_ = true;
        updateTrustTarget();
    }

    // Families (R5, plan 4.5): x within FAMILY_TOL of m * y means |x - m y| <= FAMILY_TOL * m y, inclusive. In this
    // cross-multiplied form an exact 4% (integer lags 26 and 25, 52 and 25) is exact in single and double precision
    // alike, so the chip and the references put it on the same side (|r - 1| <= 0.04 didn't: 26/25 rounds below 1.04 in
    // float and above it in double).
    static bool within(float x, float y) { return fabsf(x - y) <= FAMILY_TOL * y; }
    static bool sameFamily(float a, float b) {
        if (!(a > 0.0f && b > 0.0f)) return false;
        const float hi = a > b ? a : b, lo = a > b ? b : a;
        return within(hi, lo) || within(hi, 2.0f * lo) || within(hi, 4.0f * lo);
    }
    static bool ratioOne(float a, float b) {
        const float hi = a > b ? a : b, lo = a > b ? b : a;
        return within(hi, lo);
    }

private:
    // The pattern lock's cycle report, after S3 learned the cycle that ended: S3's counts go to K_MEM as a read-only
    // view (plan 5.3 as designed), none while S3 is inactive; the trust as of this report (Q after the cycle's update)
    // to K_Q (plan 5.3b).
    void patternLockCycle(uint32_t frame, float back, float periodF, float* scratchA, float* scratchB, const float* fold,
                          int foldLen, PatternLockSignal::Shadow* shadow) {
        RsProfScope prof(RsProfile::PATTERN_LOCK);
        const PatternLockSignal::MemoryView s3 = {alpha_, beta_, nb_, cycle_};
        const PatternLockSignal::TrustView q = {haveTrust_, trust_, haveRep_, repMap_, havePeak_, peakMap_};
        // 4b MEM: the recall in force, K_MEM's fourth memory C (plan 5.3d)
        const SlotCache::Slot* c =
            SlotCache::mode() == SlotCache::MEM && slots_.recalled() >= 0 ? &slots_.slot(slots_.recalled()) : nullptr;
        pl_.onCycle(frame, back, periodF, scratchA, scratchB, fold, foldLen, s3Active_ ? &s3 : nullptr, &q, c, shadow);
    }

    // --- online Böck picker (the Python pick_events, causal) ---
    template <int N>
    struct Picker {
        float hist[N] = {0};
        int head = 0;              // next write
        int filled = 0;            // entries held (saturates at N: no counter to overflow)
        uint32_t last = 0;
        bool any = false;
        // The newest k values, oldest first, are hist[(head - k + i) mod N] for i = 0..k-1.
        bool step(float x, float delta, int preMax, int preAvg, int minGap, uint32_t frame) {
            hist[head] = x;
            head = (head + 1) % N;
            if (filled < N) filled++;
            const int kMax = preMax + 1 < filled ? preMax + 1 : filled;
            const int kAvg = preAvg + 1 < filled ? preAvg + 1 : filled;
            float mx = -1e30f, sum = 0.0f;
            for (int i = 0; i < kMax; i++) {
                const float v = hist[(head - kMax + i + N) % N];
                if (v > mx) mx = v;
            }
            for (int i = 0; i < kAvg; i++) sum += hist[(head - kAvg + i + N) % N];
            if (x < mx) return false;
            if (x < sum / kAvg + delta) return false;
            if (any && frame - last < (uint32_t)minGap) return false;
            last = frame;
            any = true;
            return true;
        }
    };

    // The newest EVENT_RING event frames, mod 65536 (EVENT_KEEP keeps every stored age below that).
    struct EventRing {
        uint16_t f[EVENT_RING] = {0};
        uint8_t head = 0;          // next write
        uint8_t count = 0;
        // The age (frames) of the k-th newest event (k = 0: the newest) at `now`.
        uint16_t age(int k, uint32_t now) const {
            // head + EVENT_RING - 1 - k is in [0, 2 EVENT_RING - 2] (head < EVENT_RING, 0 <= k < count <= EVENT_RING):
            // one conditional subtraction is the modulo (the votes read every event twice per decision, plan 8).
            int i = head + EVENT_RING - 1 - k;
            if (i >= EVENT_RING) i -= EVENT_RING;
            return (uint16_t)((uint16_t)now - f[i]);
        }
        void push(uint32_t frame) {
            f[head] = (uint16_t)frame;
            head = (uint8_t)((head + 1) % EVENT_RING);
            if (count < EVENT_RING) count++;
        }
        void prune(uint32_t now) {
            while (count && age(count - 1, now) >= EVENT_KEEP) count--;
        }
    };
    static_assert(EVENT_RING <= 255, "EventRing counts in uint8_t");

    // Walks the events of ring a, or of a and b merged (one event per frame), that are less than IOI_WINDOW old at
    // `now`, oldest first, as ages.
    struct WindowWalk {
        const EventRing* a;
        const EventRing* b;
        uint32_t now;
        int ka, kb;                // the next index of each ring (counting back from its newest), -1 = done
        WindowWalk(const EventRing* a_, const EventRing* b_, uint32_t now_) : a(a_), b(b_), now(now_) {
            ka = start(a);
            kb = start(b);
        }
        int start(const EventRing* r) const {
            if (!r) return -1;
            // (t - 8 s, t]: an event exactly 500 frames old is out. The largest k still inside: a ring's ages rise
            // strictly with k (one event per frame, pushed in time order, pruned at EVENT_KEEP), so a binary search
            // finds the index the linear scan from the oldest did.
            int lo = 0, hi = r->count - 1, k = -1;
            while (lo <= hi) {
                const int mid = (lo + hi) / 2;
                if ((float)r->age(mid, now) < IOI_WINDOW) { k = mid; lo = mid + 1; }
                else hi = mid - 1;
            }
            return k;
        }
        bool next(int& ageOut) {
            if (ka < 0 && kb < 0) return false;
            const int x = ka >= 0 ? a->age(ka, now) : -1, y = kb >= 0 ? b->age(kb, now) : -1;
            // The older first; equal ages are one frame: one event.
            if (x >= y) {
                ageOut = x;
                ka--;
                if (y == x) kb--;
            } else {
                ageOut = y;
                kb--;
            }
            return true;
        }
    };

    // Mode of consecutive inter-event intervals among the events less than IOI_WINDOW old (ring a, or a and b
    // merged), refined by the mean of the intervals in the modal bin (ties: the shortest bin); 0 without
    // IOI_MIN_COUNT intervals. An interval of exactly IOI_MAX (80 frames) is out. Two walks, no per-interval storage.
    static float ioiPeriod(const EventRing& a, const EventRing* b, uint32_t now) {
        uint8_t counts[IOI_BINS] = {0};
        int nd = 0, m = 0, prev = 0, age = 0;
        WindowWalk w(&a, b, now);
        while (w.next(age)) {
            if (m++ > 0) {
                const int b0 = ioiBin(prev - age);
                if (b0 >= 0) { counts[b0]++; nd++; }
            }
            prev = age;
        }
        if (m < IOI_MIN_COUNT + 1 || nd < IOI_MIN_COUNT) return 0.0f;
        int top = 0;
        for (int i = 1; i < IOI_BINS; i++) if (counts[i] > counts[top]) top = i;
        float s = 0.0f;
        int c = 0;
        m = 0;
        WindowWalk w2(&a, b, now);
        while (w2.next(age)) {
            if (m++ > 0 && ioiBin(prev - age) == top) { s += (float)(prev - age); c++; }
            prev = age;
        }
        return s / c;
    }

    // The histogram bin of an interval of `d` frames, or -1 outside [IOI_MIN, IOI_MAX).
    static int ioiBin(int d) {
        const float di = (float)d;
        if (di < IOI_MIN || di >= IOI_MAX) return -1;
        const int b = (int)((di - IOI_MIN) / IOI_BIN);
        return b < IOI_BINS ? b : -1;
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
        if (full && !(pending_ > 0.0f)) {
            float rep, cent;
            const int top = topFamily(gs, n, rep, cent);
            int mine = 0;
            for (int i = 0; i < n; i++) if (foldTo(gs[i], L_) > 0.0f) mine++;
            if (!(foldTo(L_, cent) > 0.0f) && top * SHARE_DEN >= SHARE_NUM * n && mine * SHARE_DEN < LOSE_NUM * n)
                pending_ = rep;
        }
    }

    // g moved by x1, x2 or x4 (either way) to the value nearest c, if within FAMILY_TOL of c (within(), inclusive);
    // else 0.
    static float foldTo(float g, float c) {
        const float fs[5] = {1.0f, 2.0f, 0.5f, 4.0f, 0.25f};
        float best = 0.0f, bestErr = 1e30f;
        for (int i = 0; i < 5; i++) {
            const float v = g * fs[i];
            const float err = fabsf(v - c);
            if (within(v, c) && err < bestErr) { best = v; bestErr = err; }
        }
        return best;
    }

    // The largest family among gs (first-seen order breaks ties): its size; rep = its latest member. Each family keeps
    // a centroid; a value joins if, folded by x1/x2/x4, it is within FAMILY_TOL of it (rhythm_ref._families): jitter
    // stays one family and x2 steps can't chain one past x4.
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

    // --- S3 ---
    static int nBins(float periodF) {
        const int nb = 4 * (int)ceilf(periodF / (4.0f * BIN_FRAMES));
        return nb < 4 ? 4 : nb;
    }

    void s3Reset() {
        slots_.release();   // 4b: a new section opens a slot at its first save (plan 5.3d)
        memset(alpha_, 0, sizeof(alpha_));
        memset(beta_, 0, sizeof(beta_));
        memset(gateC_, 0, sizeof(gateC_));
        memset(gateN_, 0, sizeof(gateN_));
        haveEma_ = false;
        below_ = 0;
    }

    // periodF's multiple of the lock (1/4, 1/2, 1, 2 or 4; sameFamily's test), 0 with no lock or off its family.
    static float lockMultiple(float periodF, float lock) {
        if (!(lock > 0.0f && periodF > 0.0f)) return 0.0f;
        const float hi = periodF > lock ? periodF : lock, lo = periodF > lock ? lock : periodF;
        for (float m = 1.0f; m <= 4.0f; m *= 2.0f)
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
        const float ks[5] = {1.0f, 2.0f, 4.0f, 0.5f, 0.25f};
        float m = 0.0f;
        const float kNew = lockMultiple(periodF, lockAtStart);
        if (kNew > 0.0f && lockMult_ > 0.0f && swAtStart == lockSw_) {
            const float r = kNew / lockMult_;   // a power of two, exact
            for (int ki = 0; ki < 5; ki++)
                if (r == ks[ki]) m = r;
        } else {
            int ki = 0;
            while (ki < 5 && !within(periodF, ks[ki] * cycle_)) ki++;
            if (ki < 5) m = ks[ki];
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

    // The events S3 learns: the kick events (the chip); on the host, the high ring under --s3-events (s3Events).
    const EventRing& s3Ring() const {
#ifdef BLINKY_HOST_HARNESS
        if (s3Events != S3_KICKS && RS_HOST_MUTANT != 1) return highs_;   // mutant 1: S3 reads the kicks
#endif
        return kicks_;
    }
    // S3's k-th newest event not rejected by the kick evidence (the kick gate's confirmation). Off the kick events (host
    // only) there is no kick evidence: every event counts as confirmed, and the harness runs with the gate off.
    bool s3Confirmed(int k) const {
#ifdef BLINKY_HOST_HARNESS
        if (s3Events != S3_KICKS) return true;
#endif
        return !kickRej(kickSlot(k));
    }

    // S3's event (frame, from the ring's age at `now`) relative to a cycle start (startFrame - back): an integer
    // difference first, then the fractional start.
    float kickRel(int k, uint32_t now, uint32_t startFrame, float back) const {
        const uint32_t e = now - s3Ring().age(k, now);
        return (float)(int32_t)(e - startFrame) + back;
    }

    // --- the kick gate (plan 4.25) ---
    // The kick ring's slot of its k-th newest event.
    int kickSlot(int k) const {
        int i = kicks_.head + EVENT_RING - 1 - k;
        if (i >= EVENT_RING) i -= EVENT_RING;
        return i;
    }
    bool kickRej(int slot) const { return (kickRej_[slot >> 3] >> (slot & 7)) & 1u; }
    void kickRejSet(int slot, bool v) {
        if (v) kickRej_[slot >> 3] = (uint8_t)(kickRej_[slot >> 3] | (1u << (slot & 7)));
        else kickRej_[slot >> 3] = (uint8_t)(kickRej_[slot >> 3] & ~(1u << (slot & 7)));
    }
    // The kick evidence rejected the event of `eventFrame` (decided at `now`, K frames later): it is among the newest
    // events (one per frame at most), so the search ends within K + 1 of them.
    void markRejected(uint32_t eventFrame, uint32_t now) {
        for (int k = 0; k < kicks_.count; k++) {
            const uint32_t e = now - kicks_.age(k, now);
            if (e == eventFrame) { kickRejSet(kickSlot(k), true); return; }
            if ((int32_t)(eventFrame - e) > 0) return;   // past it: the event left the ring (never on a contiguous clock)
        }
    }
    // Which bins of S3's cycle keep their event as a hit, from the slot counts c, n (whole events; quartered first when
    // `novel`, as they will be when the cycle is learned): rho_j = (c_j + 1/2)/(n_j + 1) at least half the reference
    // rate rho* = (C2 + 1/2)/(N2 + 1), C2 = sum c_j^2 and N2 = sum c_j n_j: each bin's confirmation rate weighted by its
    // confirmed events, the rate a confirmed event's slot shows (plan 4.25, redesigned 2026-12-07). The reference
    // until then pooled the bins holding at least half the most events, which assumed the kicks were the densest
    // events; a bass line as dense as the kicks pooled into it and halved the threshold. Exact in integers:
    // 2 (2 c_j + 1)(N2 + 1) >= (n_j + 1)(2 C2 + 1) (uint64: C2, N2 <= 88 x 255^2). With every event confirmed every bin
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
    bool anyKick(uint32_t startFrame, float back, float periodF, int nb, uint32_t now) const {
        const float half = periodF / nb * 0.5f;
        for (int k = 0; k < s3Ring().count; k++) {
            const float rel = kickRel(k, now, startFrame, back);
            if (!(rel < -half || rel >= periodF - half)) return true;
        }
        return false;
    }

    // S3's new-track signal: the snare score's normaliser restarts (on the host, a coupled run restarts it at the
    // reference run's calls instead, onCycle).
    void newTrackSignal() {
#ifdef BLINKY_HOST_HARNESS
        if (restartReplay && RS_HOST_MUTANT != 3) return;   // mutant 3: S3's own reset restarts it too
#endif
        snare_.newTrack();
#ifdef BLINKY_HOST_HARNESS
        if (newTrackHook) newTrackHook();
#endif
    }

    // S3's silence clock (plan 4.7): no kick for FREEZE (2 s) freezes the counts, FREEZE_MAX (30 s) more resets them.
    // Every cycle that ends advances it: scored, off the lock or too long for S3. Returns true while frozen.
    // The reset is S3's "new track" (repetition.py: IDyOM empties its short-term model per piece): the snare score's
    // track-relative normaliser restarts with it (SnareScore::newTrack; the weights were fitted fresh per track), once
    // per silence: S3 resets again on every cycle until a kick returns.
    bool silenceStep(bool any, float periodF) {
        if (any) { quiet_ = 0.0f; frozen_ = 0.0f; }
        else quiet_ += periodF;
        if (!(quiet_ >= FREEZE)) return false;
        const bool first = !(frozen_ >= FREEZE_MAX);   // the silence's first reset
        frozen_ += periodF;
        if (frozen_ >= FREEZE_MAX) {
            s3Reset();
            if (first) newTrackSignal();
        }
        return true;
    }

    // A cycle too long for S3's bins: S3 stops until a shorter one, the silence clock runs on (until 2026-12-26 it
    // stopped too: four times a 50-frame lock through a silence, and the snare score never restarted for the next track).
    void skipLong(uint32_t startFrame, float back, float periodF, uint32_t now) {
        s3Active_ = false;
        s3SkippedLong_++;
        silenceStep(anyKick(startFrame, back, periodF, nBins(periodF), now), periodF);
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
        if (lockAtStart > 0.0f && !sameFamily(periodF, lockAtStart)) {
            // Off the lock: nothing scored, learned, remapped or reset by the period; but the silence clock runs, over
            // the cycle's own bins, so a new track arriving after 30 s of silence resets S3 even while the tracker's
            // cycles wander off the lock (they do in silence, where the ACF decides x2 and x3 periods). Plan 4.7. While
            // S3 is inactive too (a cycle too long for it): the snare score's new-track restart rides on this clock.
            silenceStep(anyKick(startFrame, back, periodF, nBins(periodF), now), periodF);
            return;
        }
        if (!s3Active_) {
            nb_ = nBins(periodF);
            if (nb_ > MAX_BINS) { skipLong(startFrame, back, periodF, now); return; }
            cycle_ = periodF;
            s3Reset();
            s3Active_ = true;
            followLock(lockAtStart, swAtStart);
        } else if (fabsf(periodF / cycle_ - 1.0f) > 1e-3f) {
            if (!s3Remap(periodF, lockAtStart, swAtStart)) {
                nb_ = nBins(periodF);
                if (nb_ > MAX_BINS) { skipLong(startFrame, back, periodF, now); return; }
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
        const float span = (float)(int32_t)(now - startFrame) + (back - nextBack);
        const float end = span < periodF ? span : periodF;
        const int nh = heardBins(startFrame, back, periodF, now, nextBack, nb_);
        for (int k = 0; k < s3Ring().count; k++) {
            // The cycle collects from half a bin before its start to half a bin before its end: a kick just before
            // the next start is the next cycle's bin 0 (repetition.py cycle_hits), never this cycle's too.
            const float rel = kickRel(k, now, startFrame, back);
            const float half = periodF / nb_ * 0.5f;
            if (rel < -half || rel >= end - half) continue;
            int b = (int)lroundf(rel / periodF * nb_);
            if (b < 0) b = 0;
            if (b > nb_ - 1) b = nb_ - 1;
            if (b >= nh) continue;   // past the next start (the float edge against the integer count): unheard
            hits[b] = true;
            if (s3Confirmed(k)) conf[b] = true;
            any = true;
        }
        repN_ = 0.0f;
        for (int i = 0; i < nb_; i++) repN_ += (alpha_[i] + beta_[i]) / 256.0f;
        repN_ /= nb_;
        haveRepN_ = true;
        if (silenceStep(any, periodF)) return;   // freeze / reset on silence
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
        // 4b (plan 5.3d): the slots against S3 on this cycle's kept hits, S3's counts before it learns (as repPred)
        // cppcheck-suppress knownConditionTrueFalse ; a host switch: the harness sets it, the chips never do
        if (any && SlotCache::mode() != SlotCache::OFF) slots_.compare(S3P{this}, keepHit, nh, nb_, cycle_);
        // Learned on S3's counts as they will be after this cycle's novelty quarter (below).
        if (novel) {
            slots_.release();   // 4b: a new section
            snapAndGate(hits, conf, true, nh, learn, confL, moved, keepBin, keepHit);
            for (int i = 0; i < nb_; i++) {
                alpha_[i] /= 4;
                beta_[i] /= 4;
                gateC_[i] /= 4;
                gateN_[i] /= 4;
            }
        }
        // 4b: a recall seeds S3 before it learns the cycle (plan 5.3d)
        // cppcheck-suppress knownConditionTrueFalse ; a host switch: the harness sets it, the chips never do
        if (SlotCache::mode() != SlotCache::OFF && slots_.learning(alpha_, beta_, nb_, cycle_, COUNT_CEIL_Q8)) {
            // the seed cut the counts: the kick gate's stay within them (n <= alpha + beta), at the same rate
            for (int i = 0; i < nb_; i++)
                while (gateN_[i] > ((uint32_t)alpha_[i] + beta_[i]) / 256) { gateN_[i] /= 2; gateC_[i] /= 2; }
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
    // S3's p as the slot cache reads it (SlotCache's accessors), and its mean cycles per bin (repN after learning)
    struct S3P {
        const RhythmSignals* rs;
        float operator()(int i) const { return rs->p(i); }
    };
    float s3MeanCycles() const {
        if (!s3Active_ || nb_ <= 0) return 0.0f;   // inactive: nb_ can be past the bins
        float n = 0.0f;
        for (int i = 0; i < nb_; i++) n += (alpha_[i] + beta_[i]) / 256.0f;
        return n / nb_;
    }

    // The last knot at or below x (the first knot below it).
    static float lut(const float* xs, const float* ys, float x) {
        int i = 0;
        while (i + 1 < TRUST_KNOTS && xs[i + 1] <= x) i++;
        return ys[i];
    }

    void updateTrustTarget() {
        // Fitted on the owner's reviews (plan 4.11, all tracks, 16 knots: x, P(T3 ok)).
        static const float PEAK_X[TRUST_KNOTS] = {0.5191f, 0.6859f, 0.728f, 0.7692f, 0.8197f, 0.8429f, 0.8604f, 0.8714f,
                                                  0.8808f, 0.8888f, 0.8957f, 0.905f, 0.9175f, 0.9249f, 0.9284f, 0.9728f};
        static const float PEAK_Y[TRUST_KNOTS] = {0.0f, 0.0f, 0.0f, 0.0167f, 0.0217f, 0.0972f, 0.2222f, 0.4732f,
                                                  0.5472f, 0.5842f, 0.5842f, 0.5842f, 0.6538f, 0.8273f, 0.8273f, 0.8273f};
        static const float REP_X[TRUST_KNOTS] = {-1.2559f, -0.3169f, -0.0446f, 0.0612f, 0.1428f, 0.1952f, 0.2441f, 0.3035f,
                                                 0.3459f, 0.4013f, 0.4633f, 0.5274f, 0.6056f, 0.7196f, 0.8074f, 0.9526f};
        static const float REP_Y[TRUST_KNOTS] = {0.0f, 0.0667f, 0.0727f, 0.1356f, 0.1356f, 0.2574f, 0.3269f, 0.3805f,
                                                 0.3805f, 0.5f, 0.6693f, 0.6693f, 0.6892f, 0.9048f, 0.9524f, 1.0f};
        // The min of the maps whose inputs are measured; no target until one is.
        const float a = havePeak_ ? lut(PEAK_X, PEAK_Y, peakiness_) : 0.0f;
        const float b = haveRep_ ? lut(REP_X, REP_Y, repPred_) : 0.0f;
        peakMap_ = a;
        repMap_ = b;
        haveTarget_ = havePeak_ || haveRep_;
        if (havePeak_ && haveRep_) trustTarget_ = a < b ? a : b;
        else if (havePeak_) trustTarget_ = a;
        else if (haveRep_) trustTarget_ = b;
        // Q falls at once (onFrame keeps the slow rise): here too, not only at the next frame, since a cycle wrap
        // (onCycle, onPattern) comes after the frame's onFrame and the frame's outputs read Q before another runs
        // (2026-12-08: the beat a falling target should suppress went out with the old, higher Q).
        if (haveTrust_ && trustTarget_ < trust_) trust_ = trustTarget_;
    }

    // pickers and events
    Picker<16> presence_;            // needs PRESENCE_AVG + 1 = 13
    Picker<8> kickPick_, highPick_;   // need PRE_AVG + 1 = 7
    uint32_t lastPresence_ = 0;
    EventRing kicks_, highs_;
    uint32_t lastKick_ = 0, lastFrame_ = 0;   // full frames: S1's evidence, and the jump check of the rings
    uint32_t kickTotal_ = 0, highTotal_ = 0;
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
    float prevBack_ = 0.0f, prevPeriod_ = 0.0f, prevLock_ = 0.0f;
    uint32_t s3SkippedLong_ = 0;
    // the kick gate (plan 4.25): per S3 bin, the events learned there (n) and the confirmed ones (c), whole counts under
    // S3's section rules (n <= alpha + beta <= 201 events: uint8); the kick ring's rejected flags, one bit per slot
    uint8_t gateC_[MAX_BINS] = {0}, gateN_[MAX_BINS] = {0};
    uint8_t kickRej_[(EVENT_RING + 7) / 8] = {0};

    // the kick evidence (plan 4.25)
    KickEvidence ke_;
    // the snare score (stage D)
    SnareScore snare_;
    // the pattern lock signal (plan 4.27)
    PatternLockSignal pl_;
    // The verifier's picks waiting for their candidate (pick order). The score decides one candidate at a time, in
    // frame order, 2 steps after it starts (SnareScore::step), so after a step a pick is final unless a candidate is
    // pending at or before its frame: a pick at the decided candidate's frame is scored (or in the warm-up); any
    // other pick before the pending candidate, or any pick with none pending, has no candidate and never will.
    void settlePicks(bool decidedNow) {
        int k = 0;
        for (int i = 0; i < pickFill_; i++) {
            const uint32_t f = picks_[i];
            const bool at = f == snare_.lastFrame() + (VER_MUTANT == 1 ? 1u : 0u);   // mutant 1: a frame late
            if (decidedNow && at) {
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
    SlotCache slots_;             // 4b (plan 5.3d): earlier sections' S3 posteriors; untouched while its mode is OFF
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
    // peakiness and trust
    float peakiness_ = 0.0f;
    float trustTarget_ = 0.0f, trust_ = 0.0f;
    float peakMap_ = 0.0f, repMap_ = 0.0f;   // the maps' values at the last update (the pattern lock's host gates)

    // Small members last, together (R6, 2026-12-07: each lone bool between 4-byte members padded 3 bytes)
    uint16_t switches_ = 0;
    uint16_t lockSw_ = 0, prevSw_ = 0;   // followLock's lock identity (S1's switches then); the reported cycle's
    bool havePresence_ = false, haveKick_ = false, haveFrame_ = false, locked_ = false, haveSupport_ = false;
    bool haveAgree_ = false, haveAgreeLock_ = false, s3Active_ = false, haveEma_ = false, haveRep_ = false;
    bool haveRepN_ = false, havePrev_ = false, gateOn_ = true, keOn_ = true, snareOn_ = true, havePeak_ = false;
    bool haveTarget_ = false, haveTrust_ = false, haveTau_ = false, tatumOk_ = false, haveTatumOk_ = false;
    bool haveAgreeT_ = false;
};

// R6 (plan 8; the owner's hard cap, 2026-12-07): all of RhythmSignals' state within 4 KB on the nRF52840, raised to
// 5 KB for the hi-hat grid's exact port (owner, 2026-12-24; ask before going past it), where the json info's rsBytes is
// this sizeof (it has no pointers, so the host's equals the chip's). Raised by 56 B to 5176 for Part C's Design 1
// (BarCycle, 64 B; the owner allowed up to +64 B for it alone, 2026-12-26): exactly what it needs over 5112 B.
static_assert(sizeof(RhythmSignals) <= 5176, "RhythmSignals over R6's 5176 B: pack or find room, don't trim features");
