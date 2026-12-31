#pragma once
// 4e: the onset verifier as a vote (docs/COUPLED_RHYTHM_PLAN_2026_12.md 5.3g; ONSET_VERIFIER_DESIGN_2026_12.md 4 and
// 6). The owner's decision (2026-12-26, R1): a picked onset whose verifier score (SnareScore::pHit, the hit score of
// the un-biased candidate at its frame: what RhythmSignals::onPick reports as `vp`) is below CUT is dropped.
// The rhythm-pattern bias stays beside it, unchanged; the picker's delta is not re-set here (that is later).
//
// The vote filters the picker's output only. The picker's own state (its gap, the last onset's frame, the presence
// that reads it) and every estimator are untouched: the picks feed no estimator (R3), so nothing upstream of the
// onsets the device emits can move. AudioTracker::processFrame runs it after the frame's snare step, so the candidate
// at the pick's frame has started.
//
// When pHit is known (SnareScore.h, "timing"): the score decides a candidate 2 frames after it starts. At the
// candidate frame n it sums the features that need only frames n-1 and n (the hit logit's early part, h_n); at n+1
// it reads the attack maxima, at n+2 the decays, and the hit score's 8 delayed terms (attack2, noise_attack2,
// body_rise2, the decays; all raw features with positive weights in the shipped hit weights) complete the logit. The
// picker emits each onset at its own frame n with no look-ahead. So an exact vote has to hold every kept onset 2
// frames, 32 ms at 62.5 frames a second. The early part alone is a different score from the approved one, and its
// weights were fitted with the delayed terms in the model, so it can't be read as pHit at frame n.
//
// The modes (`verifiervote`, runtime only; the harness's --verifier-vote):
//   OFF    every pick is emitted at its frame (the vote's code is not called).
//   WAIT   the owner's rule, exact. A pick whose candidate starts at its frame and is past the score's warm-up is held
//          until the candidate is decided (2 frames), then emitted iff pHit >= CUT. A pick with no candidate at its
//          frame (every pick is a candidate, but the score starts none in its first 2 frames) or one in the
//          score's normaliser warm-up has no pHit and never will: it is emitted at once, as the chips' step-3 study
//          kept every pick without a `vp` at every cut-off. Cost: +32 ms on every kept onset that had a score.
//   EARLY  the chips' default (DEFAULT_MODE; owner 2026-12-27, two chip jobs, plan 5.3g).
//          WAIT, except that a pick is emitted at once when its early part already clears the cut by a margin the
//          delayed terms rarely take back: h_n + q >= logit(CUT), with q the running EARLY_Q (5%) quantile of the
//          delayed part (h - h_n) over the decided candidates (never reset: a new track's come to outweigh the old in about 1/ALPHA). A delayed decision only where it is needed:
//          detect at once, decide later only the ambiguous ones (the early-exit cascade, Viola & Jones, CVPR 2001; the
//          delayed decision of real-time percussion classification, Stowell & Plumbley, J. New Music Research 39(3),
//          2010, whose classifier gained from analysis frames after the onset). Dropping costs no latency (a dropped
//          onset never shows), so only keeps are made early and every drop still waits for pHit. The disagreement with
//          WAIT is bounded by the quantile: if the delayed part is independent of the early part, at most EARLY_Q of
//          the early keeps would have been dropped, and only picks whose logit ends near the cut (step 3's flip study:
//          those are coin tosses at any cut-off, deciding them alike cost no drum F).
//          The quantile: stochastic approximation as the snare normaliser's (SnareScore::start: q moves by
//          Q_STEP x the running mean absolute deviation x (EARLY_Q - [x < q]), the deviation at ALPHA 1/32), on every
//          decided, scored candidate (un-biased: not only the picks), causal (a candidate is learnt when decided, so a
//          pick's own candidate never informs its early test). Until Q_WARMUP (32, one memory length 1/ALPHA) have
//          been learnt, EARLY waits as WAIT does.
//
// A pick can come up to the picker's gap after its candidate started (AudioTracker::pickOnset: the pattern bias refused
// the candidate's first step and let a later one through). It is the candidate's all the same: judged as above while
// the candidate is pending, and at once when it is decided already.
//
// Every emission carries the pick's own strength and frame time (AudioTracker's onset time, the HitClock's catch-up
// reference): a held onset is emitted late but timed where it was heard. A frame can emit two onsets: a held one
// decided (or flushed) and the frame's own pick emitted at once (EARLY, unmatched, warm-up), two hits a gap apart that
// the hold brought into one frame. Both go out, in their order (AudioTracker's onset list carries each with its own
// time; the frame's pulse is the stronger).
//
// The memory (VoteMemory.h; the setting `votememory`, by default while the pattern lock is locked): given a bar's length, a pick with a score is judged
// on the average of its own and those at the same place in the bars before, and goes out early only when its early bound
// clears the cut both alone and with them.
//
// State: 72 B in AudioTracker (not RhythmSignals: R6's rsBytes grows only by SnareScore's 4 B lastHitLate, 5108 to
// 5112). No NaN (-Ofast): "none" is a flag or a count. C++11 (the nRF52840 core's gnu++11). Header-only.
//
// Must-fail mutants (VV_MUTANT; tests/unit/test_verifier_vote.cpp, and 9 in AudioTracker's call, refused by the
// harness's invariants; 0 in every real build): 1 keep iff pHit > CUT (the boundary), 2 a pick without a candidate
// dropped, 3 a pick in the warm-up dropped, 4 the early test without the quantile (h_n alone against the cut), 5 the
// quantile at the median, 6 a held onset timed at its emission, 7 early keeps before the warm-up, 8 a held onset lost
// when the vote is switched off, 9 the vote stepped before the frame's snare step (AudioTracker), 10 two emissions in
// one frame cut to the stronger, 11 a held onset's frame its emission's, 12 early keeps that don't ask the memory, 13 a decision that
// doesn't, 14 a pick whose candidate is decided already taken for one without.

#include <math.h>
#include <stdint.h>

#include "VoteMemory.h"

#ifndef VV_MUTANT
#define VV_MUTANT 0
#endif

class VerifierVote {
public:
    enum Mode : uint8_t { OFF = 0, WAIT = 1, EARLY = 2, MODES = 3 };
    static constexpr Mode DEFAULT_MODE = EARLY;   // not DEFAULT: the ESP32 core's Arduino.h defines that as a macro
    // What happened to a pick (or a learnt candidate), for the host's invariants (hook) and the counts.
    enum Event : uint8_t { NOW_UNMATCHED = 0, NOW_WARMUP, NOW_EARLY, HELD, KEPT_LATE, DROPPED, FLUSHED, LEARN, EVENTS };

    static constexpr float CUT = 0.15f;                // the owner's cut-off, 2026-12-30, on both chips' verdict (plan 5.3p)
    static constexpr float LOGIT_CUT = -1.73460106f;   // ln(0.15 / 0.85): pHit >= CUT iff the hit logit >= this
    static constexpr float EARLY_Q = 0.05f;            // EARLY's quantile of the delayed part
    static constexpr float ALPHA = 0.03125f;           // the snare normaliser's rate (SnareCfg ALPHA)
    static constexpr float Q_STEP = 0.25f;             // and its quantile step (SnareCfg Q_STEP)
    static constexpr uint8_t Q_WARMUP = 32;            // candidates learnt before EARLY decides early (1 / ALPHA)

    // One picked onset: its strength, and its candidate's frame and time (when it was heard).
    struct Pick {
        float pulse;
        uint32_t frame, us;
    };
    // A frame's emissions, in order (a held onset before the frame's own pick): at most 2 (one held onset at a time).
    struct Emitted {
        uint8_t n = 0;
        float pulse[2] = {0.0f, 0.0f};
        uint32_t us[2] = {0, 0};
        uint32_t frame[2] = {0, 0};   // the pick's own frame: when it was heard, on the caller's frame clock
        float strongest() const { return n == 0 ? 0.0f : (n == 1 || pulse[0] >= pulse[1] ? pulse[0] : pulse[1]); }
    };

    // Off and nothing held: the caller skips step(), so what it saw decided last goes stale (step()'s haveDecided_).
    void idle() { haveDecided_ = false; }

    // One spectral frame, after the frame's snare step. picks: the frame's n picks, oldest candidate first; frame: the
    // snare score's clock (RhythmSignals' signal frame); us: this frame's time. m = OFF flushes a held onset (the
    // setting switched off, or the rhythm signals disabled) and passes the picks. Writes the frame's emissions, each
    // with its strength and its own frame's time, and returns how many. S: the snare score's interface (SnareScoreT; a
    // fake in the unit test). hits: the recent hits, this frame's decision among them. bar: the bar in frames for the memory, 0 for none (the vote on each score alone).
    template <class S>
    uint8_t step(Mode m, const Pick* picks, int n, uint32_t frame, uint32_t us, const S& s, const HitHistory& hits, Emitted& out,
                 float bar = 0.0f) {
        out = Emitted();
        const uint32_t dec = s.decided();
        const bool decidedNow = haveDecided_ && dec != decidedSeen_;
        decidedSeen_ = dec;
        haveDecided_ = m != OFF;   // off, candidates go by unseen: none is "decided now" at the first step on again
        if (m == OFF) {
            if (held_ && VV_MUTANT != 8) {
                held_ = false;
                count(FLUSHED, heldFrame_, frame, heldPulse_, s);
                emit(out, heldPulse_, heldUs_, heldFrame_);
            }
            for (int i = 0; i < n; i++) emit(out, picks[i].pulse, picks[i].us, picks[i].frame);
            return out.n;
        }
        if (decidedNow && s.lastScored()) learn(s.lastHitLate(), frame, s);
        if (held_ && decidedNow) resolve(frame, us, s, hits, out, bar);
        for (int i = 0; i < n; i++) take(m, picks[i], frame, us, s, hits, out, bar);
        return out.n;
    }

    // EARLY's test on a pick's early part (the quantile as it stands: before its own candidate is decided).
    bool earlyKeep(float hEarly) const {
        if (VV_MUTANT == 4) return hEarly >= LOGIT_CUT;
        if (qn_ < Q_WARMUP && VV_MUTANT != 7) return false;
        return hEarly + q_ >= LOGIT_CUT;
    }

    // The held pick's decision: pHit against the cut, or with a bar and repeats found, the average judged.
    bool keep(const HitHistory& hits, float pHit, float bar) {
        const bool alone = VV_MUTANT == 1 ? pHit > CUT : pHit >= CUT;
        if (bar <= 0.0f || VV_MUTANT == 13) return alone;
        const VoteMemory::Recall r = VoteMemory::recall(hits, heldFrame_, bar);
        if (r.n == 0) return alone;
        const float x = VoteMemory::logitOf(pHit), y = VoteMemory::judge(x, r);
        if (y == x) return alone;   // another sound: its own score
        recalled_++;
        const bool k = y >= LOGIT_CUT;
        if (k != alone) changed_++;
        return k;
    }
    // Whether the early bound clears the cut with the memory too (true with none).
    bool memoryAgrees(const HitHistory& hits, float hEarly, uint32_t frame, float bar) const {
        if (bar <= 0.0f || VV_MUTANT == 12) return true;
        return VoteMemory::judge(hEarly + q_, VoteMemory::recall(hits, frame, bar)) >= LOGIT_CUT;
    }

    bool holding() const { return held_; }
    bool hasQuantile() const { return qn_ >= Q_WARMUP; }
    float quantile() const { return q_; }
    uint8_t learnt() const { return qn_; }
    uint32_t picks() const { return picks_; }
    uint32_t events(Event e) const { return n_[e]; }
    uint32_t anomalies() const { return anomalies_; }
    uint32_t recalled() const { return recalled_; }   // decisions made on an average, and those it turned
    uint32_t changed() const { return changed_; }

    // Host only (the harness's invariants): every event, with the pick's frame (the learnt candidate's for LEARN), the
    // frame it happened at, the decided candidate's pHit and the vote's state after it.
    typedef void (*Hook)(Event e, uint32_t pickFrame, uint32_t frame, float pulse, float pHit, float hEarly, float q,
                         uint8_t qn, float x);
    static Hook& hook() {
        static Hook h = nullptr;
        return h;
    }

private:
    // One pick, by its candidate: none, decided already, or pending.
    template <class S>
    void take(Mode m, const Pick& p, uint32_t frame, uint32_t us, const S& s, const HitHistory& hits, Emitted& out,
              float bar) {
        picks_++;
        const bool pending = s.pendingCandidate() && s.pendingFrame() == p.frame;
        const bool decided = !pending && s.decided() > 0 && s.lastFrame() == p.frame && VV_MUTANT != 14;
        if (!pending && !decided) {
            count(NOW_UNMATCHED, p.frame, frame, p.pulse, s);
            if (VV_MUTANT != 2) emit(out, p.pulse, p.us, p.frame);
        } else if (!(pending ? s.pendingScored() : s.lastScored())) {
            count(NOW_WARMUP, p.frame, frame, p.pulse, s);
            if (VV_MUTANT != 3) emit(out, p.pulse, p.us, p.frame);
        } else if (pending && m == EARLY && earlyKeep(s.pendingHitLogit()) &&
                   memoryAgrees(hits, s.pendingHitLogit(), p.frame, bar)) {
            count(NOW_EARLY, p.frame, frame, p.pulse, s);
            emit(out, p.pulse, p.us, p.frame);
        } else {
            if (held_) {   // impossible: a candidate can't start while the held one's is pending
                anomalies_++;
                count(FLUSHED, heldFrame_, frame, heldPulse_, s);
                emit(out, heldPulse_, heldUs_, heldFrame_);
            }
            held_ = true;
            heldFrame_ = p.frame;
            heldPulse_ = p.pulse;
            heldUs_ = p.us;
            count(HELD, p.frame, frame, p.pulse, s);
            if (decided) resolve(frame, us, s, hits, out, bar);
        }
    }
    // The held pick on the last decided candidate, its own (one pending candidate at a time, decided in order).
    template <class S>
    void resolve(uint32_t frame, uint32_t us, const S& s, const HitHistory& hits, Emitted& out, float bar) {
        held_ = false;
        if (s.lastFrame() != heldFrame_) {
            anomalies_++;   // impossible (see AudioTracker::processFrame); counted, the onset kept
            count(FLUSHED, heldFrame_, frame, heldPulse_, s);
            emit(out, heldPulse_, heldUs_, heldFrame_);
        } else if (!s.lastScored() || keep(hits, s.pHit(), bar)) {
            count(KEPT_LATE, heldFrame_, frame, heldPulse_, s);
            emit(out, heldPulse_, VV_MUTANT == 6 ? us : heldUs_, VV_MUTANT == 11 ? frame : heldFrame_);
        } else {
            count(DROPPED, heldFrame_, frame, heldPulse_, s);
        }
    }
    // At most 2 by construction (candidates start more than a frame apart, so a frame sees two at most, each emitted once).
    void emit(Emitted& out, float pulse, uint32_t us, uint32_t frame) {
        if (VV_MUTANT == 10 && out.n == 1) {   // mutant 10: the stronger only
            if (pulse > out.pulse[0]) {
                out.pulse[0] = pulse;
                out.us[0] = us;
                out.frame[0] = frame;
            }
            return;
        }
        if (out.n >= 2) {
            anomalies_++;   // impossible; counted, the earlier two kept
            return;
        }
        out.pulse[out.n] = pulse;
        out.frame[out.n] = frame;
        out.us[out.n++] = us;
    }
    template <class S>
    void count(Event e, uint32_t pickFrame, uint32_t frame, float pulse, const S& s) {
        n_[e]++;
        if (hook()) {
            const bool decided = e == KEPT_LATE || e == DROPPED;
            hook()(e, pickFrame, frame, pulse, decided ? s.pHit() : 0.0f,
                   s.pendingCandidate() ? s.pendingHitLogit() : 0.0f, q_, qn_, 0.0f);
        }
    }
    template <class S>
    void learn(float x, uint32_t frame, const S& s) {
        const float level = VV_MUTANT == 5 ? 0.5f : EARLY_Q;
        if (!qInit_) {
            q_ = x;
            qInit_ = true;
        }
        const float q = q_;
        qdev_ = (1.0f - ALPHA) * qdev_ + ALPHA * fabsf(x - q);
        qw_ = (1.0f - ALPHA) * qw_ + ALPHA;
        q_ = q + Q_STEP * (qdev_ / qw_) * (level - (x < q ? 1.0f : 0.0f));
        if (qn_ < 255) qn_++;
        n_[LEARN]++;
        if (hook()) hook()(LEARN, s.lastFrame(), frame, 0.0f, s.pHit(), 0.0f, q_, qn_, x);
    }

    uint32_t heldFrame_ = 0, heldUs_ = 0, decidedSeen_ = 0;
    float heldPulse_ = 0.0f;
    float q_ = 0.0f, qdev_ = 0.0f, qw_ = 0.0f;   // EARLY's quantile of the delayed part
    uint32_t picks_ = 0, anomalies_ = 0, recalled_ = 0, changed_ = 0;
    uint32_t n_[EVENTS] = {0};
    uint8_t qn_ = 0;
    bool held_ = false, qInit_ = false, haveDecided_ = false;
};
