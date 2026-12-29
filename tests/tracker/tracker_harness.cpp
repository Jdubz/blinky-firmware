// Host harness: run the firmware's AudioTracker on recorded audio with a
// simulated main loop, and log what the generators would see.
//
// Purpose: verify rhythm tracking (tempo, phase, beat counter, pulses) is
// independent of main-loop rate and doesn't drift — offline and
// deterministic, instead of eyeballing LEDs. See tests/tracker/README.md.
//
// Input:  raw little-endian int16 mono PCM at 16 kHz (the PDM rate).
// Output: CSV, one row per simulated loop iteration:
//   t_ms,phase,plp_pulse,pulse,onset,beat_count,bpm,period_f,rhythm,frames,level,energy,
//   plp_conf,plp_value,act   (pattern-bias inputs and picker activation, #340)
//   periodicity,acf_peak,reliability,nn_agree,source,slot,accent_phase,pattern_len
//            (the tracker's confidences and their context, coupled-rhythm plan phase 1)
//   ..., slot_resets   (the last column: slot-cache resets on a tempo jump so far, plan 11)
// --pattern-dump=PATH: at each phase wrap, t_ms,period_f,len and the accent-aligned pattern (len values).
// --s3-dump=PATH: at each RhythmSignals cycle call (plan 4.7, S3's section memory), after it:
//   frame,back,period,s3_active,nb,s3_cycle|S3's alpha (nb Q8 ints);S3's beta (nb Q8 ints): the exact counts.
//   (Until 2026-12-08 --ps-dump and --cc-dump carried S3's state beside the pattern-sequence table's and the cycle
//   choice's, removed then.)
// --no-kick-evidence=1: the kick evidence off (plan 4.25, L4: everything else byte-identical).
// --no-kick-gate=1: S3 learns every kick event as a hit (plan 4.25's kick gate off, L4).
// --snare-dump=PATH: at each decision of the snare score (SNARE_DETECTION_RESEARCH_2026_12.md 9, stage D; the
//   target's configuration, RhythmSignals' instance): frame,decided,scored,logit,p,event,dframe,phit (phit: the hit
//   score's p, K_soft's weight), then the 50 features and
//   the 50 z values (SnareScore's host debug record). --snare-full-dump=PATH: the same for the ESP32-S3's full
//   configuration, a standalone instance fed the same frames (the host builds the nRF52840's as the target).
//   --snare-restarts=PATH: the frame of each new-track signal (S3's 30 s silence reset); both instances restart their
//   normaliser at the first candidate after it.
// --no-snare=1: the snare score off (L4: everything else byte-identical).
// --vote-dump=PATH (with --signals-trace): after each tempo decision, frame,evidence,vote: S2's kick+snare vote as
//   RhythmSignals computes it (kickHighVote: the mode of the merged kick and high-band event intervals, 0 when it
//   abstains) and its evidence gate (a kick event at most 2 s back). Item 8's vote series (period_whatif) reads it.
// --s3-events=kicks|high|snare (plan 4.28, the snare memory by PL): the events S3 learns, with the cycle choice and the
//   table riding on it in the restored build. kicks is the chip's; high the high-band events; snare stage D's events
//   (RhythmSignals::s3Events). high and snare need --no-kick-gate=1 (the gate's evidence is the kick events').
// --s3-couple-dump=PATH: S3's couplings to the rest of the tracker, as they happen: "D,frame,reopen" at every decision
//   (S1's re-open, read from S3) and "R,frame" at every new-track signal (S3's silence reset restarting the snare
//   score's normaliser). --s3-couple-from=PATH replays such a file on another run: S1 takes the recorded re-open at
//   each decision and the normaliser restarts at the recorded calls, whatever this run's S3 learns, so its S1 and
//   snare events stay the reference run's. A decision or a restart frame that doesn't match, or entries left over at
//   the end, is an error (exit 1). Not both in one run.
// The pattern lock signal (plan 4.27, RhythmSignals' PatternLockSignal; reported only): the rows end with
//   pl_lock,pl_hits,pl_n,pl_next,pl_nmask (the lock, the hits among its last n <= 16 outcomes, the frames to the next
//   predicted hit, nan when none, and the predicted bins of the cycle in force).
//   --pl-variant=K|K_freeze|K_hold|K_snare|K_soft|K_gate|K_mem|K_q  the predicted-hits rule (default: the chips',
//                    PatternLockSignal::DEFAULT_VARIANT)
//   --pl-q-gate=q|rep|peak|q_or_rate|q_and_rate  K_q's gate (plan 5.3b; default q, the chips'): Q < 0.5; repPred's or
//                    peakiness's map value alone at the report (no rise filter, which is Q's only); either Q < 0.5 or
//                    the switch rate >= 10 a minute; both (PatternLockSignal::qGate(), host only)
//   --pl-gate-dump=PATH  after each cycle call: frame,rate,gate_soft,has_q,q,q_soft,has_rep,rep_map,has_peak,peak_map
//                    (the switch rate per minute and K_gate's choice, RhythmSignals' trust and K_q's choice under its
//                    gate, both kept for every variant, and Q's two map values; host only: every other output unchanged)
//   --pl-mem-bias=B  K_mem's bias b, an integer 0..16 (the chips' setting plmembias, default 7; plan 5.3 as designed);
//                    --pl-mem-templates=1: K_mem reads the templates too (off on the chips)
//   --pl-mem-dump=PATH  after each cycle call: frame,memories,w_F,w_S3,w_T,template,s3_period,s3_bins|F|S3|T (K_mem's
//                    memories present, bits 1 F, 2 S3, 4 T, and their normalised weights in 1/255 steps; template -1
//                    unless T; S3's view as RhythmSignals passed it, the cycle its bins span (frames) and their count,
//                    0,0 without one, taken or not; then each memory's own reading, the bins the lock's reading gives
//                    its p alone, empty when absent (PatternLockSignal::memReadingHook; the signal's own bins when it
//                    is alone, checked). Host only: the stream's record and every other output are unchanged)
//   --pl-lock-off=N  the misses in a row that turn the lock off (default 8)
//   --long-cycle=off|on  each input's own strongest repeat above the beat range is a tempo candidate (plan 5.3n; the
//                    chips' setting longcycle, default off).
//   --pl-share=off|on  K_soft's beats share their evidence round the bar (plan 5.3n; the chips' setting plshare,
//                    default off).
//   --pl-fill=off|on  the pattern lock's gaps filled from hits repeated a bar apart (plan 5.3m; the chips' setting
//                    plfill, default off).
//   --bar-cycle=off|on  Part C's Design 1, the bar-cycle filter for K_soft's cycle (blinky-things/audio/BarCycle.h; the
//                    chips' setting barcycle, default off). --bar-dump=PATH: after each cycle call
//                    "C,frame,n,chosen,tracker,softbar,period|beat:beats:off16:w:h2;..." (the hypotheses, their bars'
//                    beats, offsets in 16ths, normalised weights and H2 factors; softbar the cycle K_soft folds on at
//                    this report), and each hypothesis's score as it lands, "S,frame,h,start_q4,bar,epochs,loss". The
//                    run checks at every cycle call that K_soft folded on softBarF() (exit 1 otherwise).
//   --pl-dump=PATH  after each cycle call: frame,back,period,len,lock,hits,n,run_splits|the predicted bins (indices < len)
//   --pl-record=PATH  after each cycle call: the cycle record, the stream's "plr" text (PatternLockSignal::
//                     formatRecord)
//   --pl-shadow=PATH  the shadow record on (the chips' plshadow; plan Part C): after each cycle call its "pls" text
//                     (PatternLockSignal::formatShadow: every expert's mask, the gates' choices and the lock's events),
//                     checked against the signal: the variant's own mask is its expert's (K_gate's and K_q's by their
//                     choice), the cycle the record's, the events' windows tiling the run, and under K_mem with
//                     --pl-mem-dump each memory alone its reading there. Every other output unchanged (L4)
// The onset verifier (owner 2026-12-24; ONSET_VERIFIER_DESIGN_2026_12.md, reported only): the rows end with ver_p (the
//   last scored picked onset's SnareScore::pHit, nan until one). --verifier-dump=PATH: each settled pick, "frame,status,
//   phit" (status 0 scored, 1 in the score's warm-up, 2 no un-biased candidate at its frame); the run fails if a pick
//   is lost or settled twice.
// S5, phase synchrony (plan 4.8; RhythmSignals' Synchrony, reported only): the rows end with sync,sync_dph (nan until
//   a kick event was placed). --s5-dump=PATH: after each onFrame call that placed a kick event,
//   frame,sync,dph_ms,offset_ms (the event's own offset from the nearest kick the fold predicts). Every frame checks
//   its range (sync in [-1, 0.95], dph within +-100 ms): a violation fails the run.
//   The harness checks the signal's invariants as it runs (bins within the cycle, hits <= n <= 16, the next hit ahead
//   of the frame and within three periods) and exits 1 on a violation.
// --level-dump=PATH: one row per spectral frame: sframe,end_sample,loop,level,mic_level,valley,peak. level is rhythm
//   source 2 as the frame wrote it (its own samples' level, plan 11), mic_level the mic's level at that update(),
//   valley and peak its normalizer's window; loop counts update() calls, so frames sharing a loop came in one update.
// The frame dump (--frame-features) ends with upulse (the un-biased shadow picker's strength) and sframe (the
//   frame on RhythmSignals' clock).
// --rhythm-oracle=PATH: one pulse time (s, audio clock) per line; the rhythm sources named by
//   --rhythm-oracle-sources (default "0"; "012" = all three) read 1.0 in the frame whose end is nearest each
//   pulse (frame = round(t * 62.5), diagnostics_study.oracle_frames) and 0.5 in the next, 0 elsewhere,
//   instead of their signals (coupled-rhythm plan D1). --rhythm-oracle-dump=PATH logs "frame,value" for
//   every frame where the first overridden source read a pulse (the L0/L2 check of the placement).
//
// The hi-hat grid (plan 4.16; RhythmSignals' Tatum, reported only): the rows end with tatum,tatum_ok,agree_t as of the
//   last decision (nan when absent). --tatum-dump=PATH: after each onFrame call, sframe,tau (0 = absent), the chip's
//   tau on the window as it stands. --tatum-decisions=PATH: after each onDecision call, frame,g,tau,tatum_ok,agree,
//   agree_t (nan where not measured), the chip's own values. Any high-flux sample the tatum refused (outside [0, 1])
//   fails the run.
// The pumping score (plan 4.19; RhythmSignals' Pumping, reported only): the rows end with duck,pump (the latest scored
//   kick event's pad-band dip in dB, pumping in force; nan until measured). --pumping-dump=PATH: each decided kick
//   event, in decision order: frame,decided,scored,duck,rejected,in_force (duck nan when unscored; in_force the rule's
//   state the event was judged by), the chip's own values. --pump-band=low: the low band (FFT bins 1-4, M3's second
//   band) in place of the pad band (host only). Any event lost (dropped(): a jump in frames, or the queue's unreachable
//   overflow) or two decided on one frame fails the run.
// --tatum-filter=N [--tatum-filter-dump=PATH]: the hi-hat grid's what-if. At each decision the candidates are filtered
//   by the chip's tau at the snapshot's frame: N bit 1 H1 (Tatum::ok), bit 2 H2 (Tatum::inVoteFamily); N = 0 filters
//   nothing (the hook installed, the L4 check). When tau is absent or no candidate passes, every candidate is kept. The
//   dump logs one row per candidate: sframe,tau,mode,action,i,period,mult,derived,keep.
// --family=PATH --family-filter=N [--family-filter-dump=PATH]: the period what-if (plan 4.5, 7 item 8), the same
//   filter point and abstain rule with a period instead of a tatum. PATH holds "sframe,period" per frame
//   (period_whatif.write_family_file: frames, 0 = absent): S1's lock or S2's kick+snare vote from a run with the hook
//   off. N = 1 keeps the candidates in the period's x1/x2/x4 family (RhythmSignals::sameFamily); N = 2 keeps those at
//   its own multiple (ratio 1, within 4%) and, if none is, its family; N = 0 filters nothing. When the period is absent
//   or no candidate passes, every candidate is kept (period_whatif.keep). The dump has the tatum dump's columns, the
//   period in the tau column. Not with --tatum-filter (one filter hook).
// --s1-cycle=N: 4c, S1's lock as the cycle (plan 5.3c; blinky-things/audio/S1Cycle.h, the chip's own one-pass decision
//   path, not a hook): N = 1 the period in force from the candidates in S1's lock's x1/x2/x4 family, N = 2 its own
//   multiple then its family, N = 0 off (today's). S1 reads the unfiltered decision. Not with --family, --family-filter
//   or --tatum-filter: those drop candidates before pass 2 scores them, so S1's input would be filtered too (and two
//   period filters would compound).
// --tatum-period=off|beat|period: H2, the hi-hat grid as period evidence (plan 5.3h; blinky-things/audio/
//   TatumPeriod.h, the chip's own decision path and its setting tatumperiod, which this sets). beat: at each decision
//   where the tatum is present at its snapshot, the period in force is the best scored candidate whose beat (period /
//   multiplier) is in the tatum vote's x1/x2/x4 family; period: whose whole period is (plan 4.16's what-if H2). No
//   tatum, or none such scored: today's choice. --tatum-period-dump=PATH: one line per decision,
//   "sframe,action,tau,unfiltered,h2,in_force" (action: TatumPeriod's A_*; tau 0 when absent; periods 0 for none).
//   With --tatum-period given (any mode) the run prints "[TATUM-PERIOD] mode=... decisions=N absent=N abstain=N
//   kept=N moved=N" (moved: H2's decision not today's) and checks, at every decision (exit 1): tau and its presence
//   are the window's at the snapshot (measured here at the snapshot); the action is the rule's (off, absent, abstain
//   or kept) from every scored candidate's test recomputed in double; H2's decision is the first best-scored passing
//   candidate (today's when off, absent or abstaining), S1's input is it, and with 4c on the period in force passes
//   the test whenever H2 kept one. Not with --tatum-filter, --family or --family-filter (they drop candidates first).
// --slot-cache=off|add|replace|mem: 4b, the slot cache of S3's posteriors (plan 5.3d; blinky-things/audio/SlotCache.h,
//   RhythmSignals' own, a host switch: the chips run off). add / replace: a recall seeds S3 at 2 pseudo-cycles per bin;
//   mem: no seed, K_mem reads the recalled slot as its fourth memory C (not with --pl-mem-dump, whose lines hold F, S3
//   and T). --slot-clear-on-switch=1 (needs a mode other than off): every slot clears at S1's switches (the plan's
//   literal rule 3, a secondary row). --slot-dump=PATH: after each cycle call,
//   frame,action,active,recalled,s3_nb,s3_cycle,ic_s3,then per slot nb,period,lead,ic (action: SlotCache's A_* bits; -1
//   for none; ic: nan when not scored at that call). Invariants, checked on every run whatever the mode (exit 1): off,
//   nothing acts and every slot stays empty; a save only with Q >= 0.5 at the report, of S3's own posterior (its bins,
//   cycle and levels), never with a seed; a seed only under add or replace, its slot active; a recall only of a slot in
//   S3's family that beat S3 on this and the previous scored cycle with none unscored between; K_mem's C only under mem
//   with a recall in force.
// --bias-q=off|q|qpb: 4d, the picker's pattern bias scaled by the trust Q (plan 5.3e; blinky-things/audio/
//   PatternBias.h, AudioTracker::pickOnset's own path, a host switch: the chips run off). q: 1 + min(beta Q (1 - v),
//   0.3) with beta = onsetPatternBias (--onset-pattern-bias); qpb: v shaped by S3's p_b, max(v, p_b). Every run (any
//   mode) prints one stderr line, "[PATTERN-BIAS] mode=... frames=N mean=... mean_today=... active=... active_today=...
//   q_share=... mean_q=... pb_share=...": over the picker's evidence frames, the mean bias used and today's rule's at
//   the same inputs, the shares of frames biased (> 1.001) by each, the share with Q and its mean, the share with p_b.
//   Invariants, checked on every run (exit 1): off, the bias is today's rule; q and qpb, it is the rule recomputed
//   here from Q (RhythmSignals' trust as the picker read it), the pattern and S3's counts, within [1, 1.3]; q reads no
//   p_b; qpb reads p_b exactly where S3 holds a cycle of this period, and never biases more than q at the same inputs.
// --verifier-vote=off|wait|early: 4e, the onset verifier as a vote (plan 5.3g; blinky-things/audio/VerifierVote.h, the
//   firmware setting verifiervote). wait: a pick whose un-biased candidate starts at its frame, past the score's warm-up,
//   is held until the candidate is decided (2 frames) and emitted iff pHit >= 0.1; a pick without one is emitted at
//   once. early: wait, except a pick whose early hit logit plus the running 5% quantile of the delayed part clears
//   logit(0.1), emitted at once. The rows' onset columns are the emitted onsets; ver_p, --verifier-dump and every
//   estimator still read the picker's own picks. With the switch given, one stderr line, "[VERIFIER-VOTE] mode=...
//   picks=N unmatched=N warmup=N early=N held=N kept_late=N dropped=N flushed=N kept=N delayed_share=... added_ms=...
//   q_n=N q=...": the picks by what the vote did, the share of the kept picks emitted late and the mean latency that
//   adds over the kept picks (2 frames of 16 ms each late one), and EARLY's quantile at the end. Invariants, checked
//   on every run (any mode, exit 1): every frame's emitted onset is the picker's while the vote is off, and the
//   strongest emission the vote reported while on; every pick the vote saw is the verifier's (RhythmSignals::onPick,
//   an independent path): unmatched there iff emitted at once as unmatched, in the warm-up iff emitted at once as
//   warm-up, scored iff early-kept or held; a held pick decided at the verifier's own decision of it, 2 frames later,
//   kept iff its pHit >= 0.1; an early keep iff the rule recomputed here from a replica of the vote's quantile (its
//   update written out again, fed the vote's learnt values), never under wait; no anomaly.
// --phase-s5=off|on|events: 4f, the phase correction weighted by S5 (plan 5.3f; blinky-things/audio/PhaseS5.h,
//   AudioTracker's own phase path, a host switch: the chips run off). on: each un-biased kick event moves the phase
//   toward itself by w (100 ms / pi) sin(pi d / 100 ms), d its live offset from the fold's nearest predicted kick
//   and w = max(0, s) the live synchrony before it, and each decision's fold pull is 0.3 (1 - w); events: the event
//   coupling with today's fold pull. --phase-s5-dump=PATH: one line per kick event the coupling read,
//   "E,frame,phase_before,period,offset_frames,w,corr_ms,s_after,phase_after", and per decision
//   "D,frame,gain,w,g0,jump". With --phase-s5 given (any mode) the run prints "[PHASE-S5] mode=... events=N
//   corrected=N mean_w=... mean_abs_off_ms=... mean_abs_corr_ms=... decisions=N mean_gain=...". Invariants, checked
//   on every run (exit 1): the offset recomputed here from the fold's predicted bins and the phase before; w from a
//   replica of the live synchrony, before the event's own update; the correction the rule in double (0 under off;
//   |c| <= 30.2 ms); the phase after it; the fold gain today's under off and events, 0.3 (1 - w) under on (never
//   below its 5% floor), 1 on a period jump.
//
// Default build: no TFLite, and the onset NN is off (BLINKY_ONSET_NN_ENABLED=0,
// as on devices), so onset pulses come from spectral flux, exactly as the
// device runs. Build with BLINKY_HOST_NN (build_host_nn.sh) to run the real NN.

#include "audio/AudioTracker.h"
#include "audio/PatternBias.h"
#include "audio/PhaseS5.h"
#include "audio/VerifierVote.h"
#include "types/BlinkyAssert.h"
#include "audio/HostCostHook.h"
#include "acf_reference.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int SAMPLE_RATE = 16000;
constexpr int PDM_BLOCK = 256;  // samples per PDM DMA buffer (512 B), as on device

class HostTime : public ISystemTime {
public:
    uint64_t us = 0;
    uint32_t millis() const override { return static_cast<uint32_t>(us / 1000); }
    uint32_t micros() const override { return static_cast<uint32_t>(us); }
    void delay(uint32_t) override {}
    void delayMicroseconds(uint32_t) override {}
    void disableInterrupts() override {}
    void enableInterrupts() override {}
};

class HostPdm : public IPdmMic {
public:
    const std::vector<int16_t>* pcm = nullptr;
    size_t pos = 0;        // next sample to deliver
    size_t blockEnd = 0;   // end of the block the "ISR" is currently draining
    ReceiveCallback cb = nullptr;

    bool begin(int, long) override { return true; }
    void end() override {}
    void setGain(int) override {}
    void onReceive(ReceiveCallback c) override { cb = c; }
    int available() override { return static_cast<int>((blockEnd - pos) * 2); }
    int read(int16_t* buf, int maxBytes) override {
        size_t n = std::min<size_t>(blockEnd - pos, static_cast<size_t>(maxBytes / 2));
        std::memcpy(buf, pcm->data() + pos, n * 2);
        pos += n;
        return static_cast<int>(n * 2);
    }
    // Deliver one DMA block through the ISR callback, as hardware would.
    bool deliverBlock() {
        if (pos + PDM_BLOCK > pcm->size()) return false;
        blockEnd = pos + PDM_BLOCK;
        if (cb) cb();
        pos = blockEnd;  // ISR reads everything available
        return true;
    }
};

int usage() {
    std::fprintf(stderr,
        "Usage: tracker_harness <in.pcm16> <out.csv> [loop_fps=60] [jitter=0.25] [seed=1]\n"
        "  loop_fps  mean simulated main-loop rate (device: ~30-90 depending on load)\n"
        "  jitter    relative std-dev of each loop period (0 = perfectly periodic)\n"
        "  then optional overrides: [plpPhaseGain] [tempoPriorWidth] [syncopatedCandidateScale]\n"
        "  [pulseOnsetFloor] [fluxPeakWeight];\n"
        "  \"-\" keeps the firmware\n"
        "  default for that slot\n"
        "  --nn-cost-us=N --frame-cost-us=N --render-cost-us=N  CPU cost model: the loop\n"
        "  period becomes render cost + audio work (loop_fps is ignored; jitter scales the\n"
        "  render cost)\n"
        "  --onset-pattern-bias=X  shared rhythm-pattern gate (0 = off)\n"
        "  --onset-max-frames=N --onset-min-gap=N  shared online peak picker (W1, W5)\n"
        "  --flux-avg-frames=N --flux-lambda=X  SuperFlux picker average (W3) and log lambda\n"
        "  --flux-peak=X  SuperFlux picker delta as a share of the ODF's recent peak (overrides the positional fluxPeakWeight)\n"
        "  --onset-detector=NAME  spectral-flux | onset-nn (NN builds)\n"
        "  --frame-features=PATH  per-frame feature dump\n"
        "  --frame-features-exact=1  the frame dump at 9 significant digits (float32 round trip; snare stage D)\n"
        "  --acf-trace=PATH  each tempo decision next to the old batch code's on the same snapshot\n"
        "  --phase-trace=PATH  the phase filter's inputs (plan 4.17): decisions, patterns, today's phase per frame\n"
        "  --rhythm-oracle=PATH [--rhythm-oracle-sources=012] [--rhythm-oracle-dump=PATH]  D1 oracle input\n"
        "  --s3-dump=PATH  S3's counts after each cycle call (plan 4.7)\n"
        "  --no-kick-evidence=1  the kick evidence off (plan 4.25, L4)\n"
        "  --no-kick-gate=1  S3 learns every kick event (the kick gate off; plan 4.25, L4)\n"
        "  --snare-dump=PATH --snare-full-dump=PATH  each snare-score decision (target / full config; stage D)\n"
        "  --snare-restarts=PATH  the frame of each new-track signal (the snare normaliser restarts after it)\n"
        "  --no-snare=1  the snare score off (stage D, L4)\n"
        "  --vote-dump=PATH  S2's kick+snare vote at each decision (item 8's vote series; needs --signals-trace)\n"
        "  --s3-events=kicks|high|snare  the events S3 learns (plan 4.28; high and snare need --no-kick-gate=1)\n"
        "  --s3-couple-dump=PATH | --s3-couple-from=PATH  record / replay S3's couplings (S1's re-open, restarts)\n"
        "  --pl-variant=K|K_freeze|K_hold|K_snare|K_soft|K_gate|K_mem|K_q --pl-lock-off=N\n"
        "  --pl-dump=PATH\n"
        "  --pl-q-gate=q|rep|peak|q_or_rate|q_and_rate --pl-gate-dump=PATH  K_q's gate and the choices (plan 5.3b)\n"
        "  --pl-mem-bias=B --pl-mem-templates=1 --pl-mem-dump=PATH  K_mem's bias, templates and memories (plan 5.3)\n"
        "  --pl-record=PATH  the pattern lock signal (plan 4.27)\n"
        "  --pl-shadow=PATH  its shadow record: every expert per cycle (plan Part C)\n"
        "  --level-dump=PATH  each frame's rhythm source 2 (its level) beside the mic's (plan 11)\n"
        "  --tatum-dump=PATH --tatum-decisions=PATH --tatum-filter=N [--tatum-filter-dump=PATH]  the hi-hat grid\n"
        "  --pumping-dump=PATH [--pump-band=low|pad]  the pumping score's decided events\n"
        "  --family=PATH --family-filter=N [--family-filter-dump=PATH]  the period what-if (plan 4.5, item 8)\n"
        "  --s1-cycle=0|1|2  4c: S1's lock as the cycle (plan 5.3c; 1 its family, 2 its own multiple then family)\n"
        "  --long-cycle=off|on  each input's own strongest long repeat is a tempo candidate (plan 5.3n)\n"
        "  --pl-share=off|on  K_soft's beats share their evidence round the bar (plan 5.3n)\n"
        "  --pl-fill=off|on  the pattern lock's gaps filled from repeated confident hits (plan 5.3m)\n"
        "  --bar-cycle=off|on [--bar-dump=PATH]  Part C's Design 1: the bar-cycle filter for K_soft's cycle\n"
        "  --slot-cache=off|add|replace|mem [--slot-clear-on-switch=1] [--slot-dump=PATH]  4b's slot cache (plan 5.3d)\n"
        "  --bias-q=off|q|qpb  4d: the pattern bias scaled by Q, shaped by S3's p_b with qpb (plan 5.3e)\n"
        "  --verifier-vote=off|wait|early  4e: the onset verifier as a vote (plan 5.3g)\n"
        "  --vote-memory=off|locked|always|placebo  the vote's memory of the bars before (placebo: at 0.382 bars)\n"
        "  --phase-s5=off|on|events [--phase-s5-dump=PATH]  4f: the phase correction weighted by S5 (plan 5.3f)\n"
        "  --tatum-period=off|beat|period [--tatum-period-dump=PATH]  H2: the hi-hat grid as period evidence (plan 5.3h)\n");
    return 2;
}

// ---- CPU cost model (--nn-cost-us / --frame-cost-us / --render-cost-us) ----
// Off by default: the virtual clock then moves only by the simulated loop
// period, as before. With any cost set, the loop period is emergent: each
// iteration costs --render-cost-us, and every spectral frame / NN inference
// the tracker reports via BLINKY_HOST_COST advances the clock by its cost
// while the PDM "DMA" keeps delivering blocks. This reproduces on the host
// what the device does when audio work competes with rendering.
HostTime* g_time = nullptr;
HostPdm* g_pdm = nullptr;
uint64_t g_nextBlockUs = 0;
bool g_more = true;
double g_nnCostUs = 0, g_frameCostUs = 0, g_renderCostUs = 0;
uint64_t g_nnCount = 0;

void deliverDueBlocks() {
    while (g_more && g_nextBlockUs <= g_time->us) {
        if (!g_pdm->deliverBlock()) { g_more = false; break; }
        g_nextBlockUs += static_cast<uint64_t>(PDM_BLOCK * 1e6 / SAMPLE_RATE);
    }
}

void onWork(int work) {
    if (work == HostCost::NN_INFER) g_nnCount++;
    const double cost = (work == HostCost::NN_INFER) ? g_nnCostUs : g_frameCostUs;
    g_time->us += static_cast<uint64_t>(cost);
    deliverDueBlocks();  // the ISR keeps running while the CPU is busy
}

}  // namespace

namespace HostCost { void (*onWork)(int) = nullptr; }

// ---- Per-frame feature dump (--frame-features=PATH, drum verifier work, #280) ----
// One row per spectral frame, written from AudioTracker's frame hook: the
// frame's end time, the picker's output (pulse > 0 = onset at this frame:
// the online picker has no look-ahead), the detector activation, the
// SuperFlux ODF, global spectral features,
// energy + half-wave flux in 11 log-spaced bands of the compressed magnitudes,
// the high-band flux, and the 11 bands' mean raw (pre-compressor) magnitude.
namespace FrameDump {
constexpr int NB = 11;
using EventBands::EDGES;
static_assert(NB == EventBands::NB, "the dump's bands are EventBands'");
static_assert(NB == KickEvidence::NB, "the frame dump's bands are the kick evidence's");
FILE* out = nullptr;
const AudioTracker* tracker = nullptr;
float prev[SpectralConstants::NUM_BINS] = {0};
// --frame-features-exact=1 (snare stage D, SNARE_DETECTION_RESEARCH_2026_12.md 9 D.3): every value at %.9g, which
// round-trips a float32, so a reference reads what the chip computed. Off: the rounded columns the studies were fitted
// on, unchanged.
bool exact = false;

void hook(void*) {
    const SharedSpectralAnalysis& s = tracker->getSpectral();
    const float* m = s.getMagnitudes();
    std::fprintf(out, exact ? "%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g"
                            : "%.4f,%.4f,%.4f,%.5f,%.5f,%.5f,%.5f,%.4f,%.4f,%.4f,%.4f,%.5f",
                 tracker->getLastFrameEndSampleIdx() / 16000.0, tracker->getLastFramePulse(),
                 tracker->getOnsetActivation(), s.getSuperFlux(), s.getSpectralFlux(), s.getBassFlux(),
                 s.getRawSpectralFlux(), s.getRawFlatness(), s.getRawCrest(),
                 s.getSpectralCentroid(), s.getRawRolloff(), s.getRawHFC());
    for (int b = 0; b < NB; b++) {
        float e = 0.0f, f = 0.0f;
        for (int i = EDGES[b]; i < EDGES[b + 1]; i++) {
            e += m[i];
            const float d = m[i] - prev[i];
            if (d > 0.0f) f += d;
        }
        const float n = static_cast<float>(EDGES[b + 1] - EDGES[b]);
        std::fprintf(out, exact ? ",%.9g,%.9g" : ",%.5f,%.5f", e / n, f / n);
    }
    std::fprintf(out, exact ? ",%.9g" : ",%.6f", s.getHighFlux());
    // The same bands' mean magnitude before the soft-knee compressor (getPreWhitenMagnitudes): the band levels M3
    // reads (plan 4.15). The compressor's gain (instant attack, 2 s release) dips every band after any loud frame,
    // which would read as ducking after the louder events whatever the music does.
    const float* raw = s.getPreWhitenMagnitudes();
    for (int b = 0; b < NB; b++) {
        float e = 0.0f;
        for (int i = EDGES[b]; i < EDGES[b + 1]; i++) e += raw[i];
        std::fprintf(out, exact ? ",%.9g" : ",%.6g", e / static_cast<float>(EDGES[b + 1] - EDGES[b]));
    }
    std::fprintf(out, exact ? ",%.9g,%u" : ",%.4f,%u", tracker->getUnbiasedPulse(), tracker->getSignalFrame());
    std::fputc('\n', out);
    for (int i = 0; i < SpectralConstants::NUM_BINS; i++) prev[i] = m[i];
}
}  // namespace FrameDump
static const char* g_frameFeatures = nullptr;

// ---- Per-frame level (--level-dump=PATH, plan 11: each frame of a multi-frame update carries its own level) ----
namespace LevelDump {
FILE* out = nullptr;
AudioTracker* tracker = nullptr;
uint64_t loop = 0;   // update() calls so far: the update the frame came in
void hook() {
    const AdaptiveMic& m = tracker->getMicForTuning();
    std::fprintf(out, "%u,%u,%llu,%.9g,%.9g,%.9g,%.9g\n", tracker->getSignalFrame(),
                 tracker->getLastFrameEndSampleIdx(), static_cast<unsigned long long>(loop),
                 static_cast<double>(tracker->getLastFrameLevel()), static_cast<double>(m.getLevel()),
                 static_cast<double>(m.getValleyLevel()), static_cast<double>(m.getPeakLevel()));
}
}  // namespace LevelDump
static const char* g_levelDump = nullptr;

// ---- Snare score dumps (--snare-dump / --snare-full-dump, stage D) ----
// One row per decision: the candidate's frame (RhythmSignals' clock), the decisions so far, scored, logit, p, event,
// the decision's own frame (dframe: the clock at the decision, 2 frames after the candidate unless an overrun advanced
// the clock by more), the hit score's p (phit), then the 50 features and 50 z values from SnareScore's host debug record (written at the decision, before a
// candidate at the same frame starts). The full configuration runs standalone on the same frames, from the frame hook.
namespace SnareDump {
FILE* out = nullptr;
FILE* fullOut = nullptr;
FILE* restartsOut = nullptr;   // --snare-restarts=PATH: the frame of each new-track signal (RhythmSignals' S3 reset)
SnareScoreT<SnareCfgS3> full;
const AudioTracker* tracker = nullptr;
bool fullRestart = false;      // a new track signalled this frame: the standalone full score takes it after its step,
//                                as RhythmSignals' instance does (its step for the frame came before onCycle)

FILE* coupleOut = nullptr;     // --s3-couple-dump: the new-track calls ("R,frame")
void newTrack() {
    if (restartsOut) std::fprintf(restartsOut, "%u\n", tracker->getSignalFrame());
    if (coupleOut) std::fprintf(coupleOut, "R,%u\n", tracker->getSignalFrame());
    fullRestart = true;
}

template <class S>
void write(FILE* f, const S& s) {
    std::fprintf(f, "%u,%u,%d,%.9g,%.9g,%d,%u,%.9g", s.lastFrame(), s.decided(), s.lastScored() ? 1 : 0,
                 static_cast<double>(s.logit()), static_cast<double>(s.p()), s.lastEvent() ? 1 : 0,
                 tracker->getSignalFrame(), static_cast<double>(s.pHit()));
    for (int i = 0; i < SnareFeat::COUNT; i++) std::fprintf(f, ",%.9g", static_cast<double>(S::debug.x[i]));
    for (int i = 0; i < SnareFeat::COUNT; i++) std::fprintf(f, ",%.9g", static_cast<double>(S::debug.z[i]));
    std::fputc('\n', f);
}

void header(FILE* f) {
    std::fprintf(f, "frame,decided,scored,logit,p,event,dframe,phit");
    for (int i = 0; i < SnareFeat::COUNT; i++) std::fprintf(f, ",x%d", i);
    for (int i = 0; i < SnareFeat::COUNT; i++) std::fprintf(f, ",z%d", i);
    std::fputc('\n', f);
}

void stepFull() {
    const SharedSpectralAnalysis& s = tracker->getSpectral();
    const SnareFrame sf{tracker->getUnbiasedPulse(), s.getMagnitudes(), tracker->getOnsetActivation(), s.getSuperFlux(),
                        s.getSpectralFlux(), s.getBassFlux(), s.getHighFlux(), s.getRawHFC(), s.getRawFlatness(),
                        s.getRawCrest(), s.getSpectralCentroid(), s.getRawRolloff(), s.getRawSpectralFlux(),
                        s.getSnareNoiseBandFlux(), s.getSnareBandFluxSum()};
    full.step(tracker->getSignalFrame(), sf);
    if (fullRestart) {
        full.newTrack();
        fullRestart = false;
    }
}
}  // namespace SnareDump

// ---- The phase filter's inputs (--phase-trace=PATH, plan 4.17) ----
// What a second phase estimate beside today's reads of the tracker, in the order it happens, on RhythmSignals' clock:
//   D,frame,target,periodF,jump      each applied decision (after today's phase correction)
//   A,frame,bin0,rotated,n,p0..      each PLP analysis that wrote the pattern (bin0: the frame where bin 0 sits)
//   S,frame,n,p0..                   each slot check (it may blend a cached pattern in)
//   F,frame,phase,periodF,kicks      the end of every spectral frame: today's phase and period, the kick events so far
// D and A lines of a frame come before its F line; S lines after the F line of the update's last frame.
namespace PhaseTrace {
FILE* out = nullptr;
const AudioTracker* tracker = nullptr;
void hook(void*, char kind, uint32_t frame, const double* v, int nv, const float* p, int n) {
    std::fprintf(out, "%c,%u", kind, frame);
    for (int i = 0; i < nv; i++) std::fprintf(out, ",%.17g", v[i]);
    if (kind != 'D') {
        std::fprintf(out, ",%d", n);
        for (int i = 0; i < n; i++) std::fprintf(out, ",%.9g", static_cast<double>(p[i]));
    }
    std::fputc('\n', out);
}
void frame() {
    std::fprintf(out, "F,%u,%.9g,%.9g,%u\n", tracker->getSignalFrame(), static_cast<double>(tracker->getPlpPhase()),
                 static_cast<double>(tracker->getPlpPeriodF()),
                 static_cast<unsigned>(tracker->getRhythmSignals().kickEvents()));
}
}  // namespace PhaseTrace

// The tracker's one frame hook: the frame dump, the standalone full snare score and the phase trace's frame lines,
// each when asked for.
namespace VoteCheck { void frame(); }   // 4e's frame check (below)
void harnessFrameHook(void*) {
    if (FrameDump::out) FrameDump::hook(nullptr);
    if (SnareDump::fullOut) SnareDump::stepFull();
    if (PhaseTrace::out) PhaseTrace::frame();
    if (LevelDump::out) LevelDump::hook();
    VoteCheck::frame();
}

// ---- Tempo decision trace (--acf-trace=PATH, ACF equivalence) ----
// One row per decision: the firmware's (incremental tables, spread over the
// cycle) and the old batch runAcf's (tests/tracker/acf_reference.h) on the
// same snapshot. tests/tracker/acf_gate.cpp gates them.
namespace AcfTraceDump {
FILE* out = nullptr;
const AudioTracker* tracker = nullptr;
void hook(void*, const AudioTracker::AcfTrace& t) {
    if (!out) return;
    AcfRefParams prm{tracker->plpDecayRate, tracker->syncopatedCandidateScale, tracker->tempoPriorWidth,
                     tracker->plpFoldFractional};
    prm.longCycle = tracker->longCycle;
    prm.priorBin = t.valid ? t.priorBin : -1.0f;   // the running phase's prediction (the reference has none)
    const AcfRefDecision r = acfReferenceDecision(t.sources, t.counts, prm);
    std::fprintf(out, "%u,%u,%d,%d,%d,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.7f,%.7f,%.7f,%.7f",
                 t.snapFrame, t.applyFrame, t.valid ? 1 : 0, r.valid ? 1 : 0,
                 t.valid ? t.period : 0, r.valid ? r.period : 0,
                 t.valid ? t.multiplier : 0, r.valid ? r.multiplier : 0,
                 t.valid ? t.source : -1, r.valid ? r.source : -1,
                 t.valid ? t.periodF : 0.0f, r.valid ? r.periodF : 0.0f,
                 t.valid ? t.accentBin : 0.0f, r.valid ? r.accentBin : 0.0f,
                 t.valid ? t.snapTargetPhase : 0.0f, r.valid ? r.targetPhase : 0.0f,
                 t.strength, r.strength);
    // Each source's own best beat lag (plan 4.6): the lag in 20-80 frames (every lag, below n) where its
    // mean-subtracted autocorrelation over its zero-lag value is largest (the first on equal values), and that value;
    // no lag (0) for a silent or constant source (zero-lag energy below 1e-10). The per-source votes of the
    // coupled-rhythm plan's agreement signal (S2), computed here in double from the snapshot; the firmware computes the
    // same from its integer ACF tables (AudioTracker::sourceVote). The value is printed in full: phase 2 reads
    // "r > 0.05" from it. The runner-up (the largest value at any other lag, the
    // src*_lag2 / src*_r2 columns) lets the comparison tell a precision tie (two lags equal within float precision)
    // from a wrong lag.
    // src*_lag_grid: the pre-2026-12-04 chip's vote, for the record (rhythm_xref reports how often it left the
    // definition's family): pass 1's strongest local maximum on its 2-lag grid (lags 20..min(82, n/2 - 1), counts of
    // at least 160, a peak above 0.05), parabolically refined.
    // src*_rtol: how far the firmware's value may sit from this one. The firmware's ACF tables hold the samples in
    // Q24 (SlidingAcf.h: |error| <= 2^-24 each), so its C[l] is within 2^-24 (sum|x_i| + sum|x_i+l|) <= 2^-23 sum|x| of
    // the exact one, and r = C[l] / C[0] within 2^-23 (1 + |r|) sum|x| / C[0], plus float rounding (1e-6). On a quiet
    // source (synthetic A8's hats at the device level) that is 1e-4 and more.
    int lag2[3] = {0, 0, 0}, lagGrid[3] = {0, 0, 0};
    double r2[3] = {0.0, 0.0, 0.0}, rtol[3] = {0.0, 0.0, 0.0};
    for (int src = 0; src < 3; src++) {
        const float* x = t.sources[src];
        const int n = t.counts[src];
        double e0 = 0.0, sabs = 0.0;
        for (int i = 0; i < n; i++) {
            e0 += static_cast<double>(x[i]) * x[i];
            sabs += std::fabs(static_cast<double>(x[i]));
        }
        int bestLag = 0;
        double best = 0.0;
        double acf[83] = {0.0};
        for (int lag = 20; lag <= 82 && lag < n && e0 >= 1e-10; lag++) {
            double r = 0.0;
            for (int i = 0; i + lag < n; i++) r += static_cast<double>(x[i]) * x[i + lag];
            r /= e0;
            acf[lag] = r;
            if (lag > 80) continue;
            if (r > best) {
                lag2[src] = bestLag;
                r2[src] = best;
                best = r;
                bestLag = lag;
            } else if (r > r2[src]) {
                lag2[src] = lag;
                r2[src] = r;
            }
        }
        std::fprintf(out, ",%d,%.9g", bestLag, best);
        rtol[src] = e0 >= 1e-10 ? std::ldexp(1.0, -23) * (1.0 + std::fabs(best)) * sabs / e0 + 1e-6 : 0.0;
        const int scanEnd = n / 2 - 1 < 82 ? n / 2 - 1 : 82;
        double gridBest = 0.0, prev = 0.0, prevPrev = 0.0;
        for (int lag = 20; n >= 160 && e0 >= 1e-10 && lag <= scanEnd; lag += 2) {
            const double v = acf[lag];
            if (prev > prevPrev && prev > v && prev > 0.05 && lag - 2 >= 20 && lag - 2 <= 80) {
                int pk = lag - 2;
                double st = prev;
                const double den = prevPrev - 2.0 * prev + v;
                if (std::fabs(den) > 1e-10) {
                    const double d = 0.5 * (prevPrev - v) / den;
                    if (d > -1.0 && d < 1.0) {
                        const int refined = pk + static_cast<int>(std::round(d * 2.0));
                        if (refined >= 20 && refined <= 80) pk = refined;
                        st = prev - 0.25 * (prevPrev - v) * d;
                    }
                }
                if (st > gridBest) { gridBest = st; lagGrid[src] = pk; }
            }
            prevPrev = prev;
            prev = v;
        }
    }
    for (int src = 0; src < 3; src++) std::fprintf(out, ",%d,%.9g", lag2[src], r2[src]);
    for (int src = 0; src < 3; src++) std::fprintf(out, ",%d", lagGrid[src]);
    for (int src = 0; src < 3; src++) std::fprintf(out, ",%.3g", rtol[src]);
    std::fputc('\n', out);
}
}  // namespace AcfTraceDump
static const char* g_acfTrace = nullptr;
static const char* g_patternDump = nullptr;  // --pattern-dump=PATH
static const char* g_rhythmOracle = nullptr;        // --rhythm-oracle=PATH
static const char* g_rhythmOracleSources = "0";     // --rhythm-oracle-sources=0|01|012
static const char* g_rhythmOracleDump = nullptr;    // --rhythm-oracle-dump=PATH

namespace RhythmOracle {
std::vector<float> byFrame;   // value per spectral frame (frame = frame-end sample / 256)
bool sources[3] = {false, false, false};
int firstSource = -1;         // the dump logs this source's reads
FILE* dump = nullptr;
const AudioTracker* tracker = nullptr;
float hook(void*, int src, float value) {
    if (src < 0 || src > 2 || !sources[src]) return value;
    const uint32_t f = tracker->getLastFrameEndSampleIdx() / 256;
    const float v = f < byFrame.size() ? byFrame[f] : 0.0f;
    if (dump && src == firstSource && v > 0.0f) std::fprintf(dump, "%u,%.1f\n", f, v);
    return v;
}
}  // namespace RhythmOracle

// ---- The hi-hat grid's what-if (--tatum-filter, --tatum-filter-dump; plan 4.16) ----
// The filter reads the chip's own tau (RhythmSignals' Tatum at the snapshot's frame) and its own tests (Tatum::ok,
// Tatum::inVoteFamily): one implementation (owner, 2026-12-09).
static int g_tatumFilter = -1;                  // --tatum-filter=N (bit 1 H1, bit 2 H2); -1: no hook
static const char* g_tatumFilterDump = nullptr; // --tatum-filter-dump=PATH
static const char* g_tatumDump = nullptr;       // --tatum-dump=PATH
static const char* g_tatumDecisions = nullptr;  // --tatum-decisions=PATH
static const char* g_pumpDump = nullptr;        // --pumping-dump=PATH
static const char* g_phaseTrace = nullptr;      // --phase-trace=PATH (plan 4.17, the phase filter's inputs)

namespace TatumFilter {
const AudioTracker* tracker = nullptr;
FILE* dump = nullptr;
void hook(void*, uint32_t sframe, const int* period, const int* mult, const bool* derived, int n, bool* keep) {
    float tau = 0.0f;
    const bool have = tracker->getRhythmSignals().tatumWindow().compute(tau);
    const char* action = "absent";
    if (g_tatumFilter == 0) {
        action = "off";
    } else if (have) {
        int kept = 0;
        for (int i = 0; i < n; i++) {
            const float P = static_cast<float>(period[i]);
            bool ok = true;
            if (g_tatumFilter & 1) ok = ok && Tatum::ok(P, tau);
            if (g_tatumFilter & 2) ok = ok && Tatum::inVoteFamily(P, tau);
            keep[i] = ok;
            kept += ok;
        }
        if (kept == 0) {
            for (int i = 0; i < n; i++) keep[i] = true;
            action = "abstain";
        } else {
            action = "filter";
        }
    }
    if (dump)
        for (int i = 0; i < n; i++)
            std::fprintf(dump, "%u,%.9g,%d,%s,%d,%d,%d,%d,%d\n", sframe, have ? static_cast<double>(tau) : 0.0,
                         g_tatumFilter, action, i, period[i], mult[i], derived[i] ? 1 : 0, keep[i] ? 1 : 0);
}
}  // namespace TatumFilter

// ---- The period what-if (--family, --family-filter, --family-filter-dump; plan 4.5, 7 item 8) ----
// The tatum filter's point, abstain rule and dump, with a period P per frame: the candidates in P's x1/x2/x4 family
// (mode 1) or at P's own multiple, else its family (mode 2). period_whatif.keep is the same operations in double (the
// periods are integers, P the reference's float32, the 4% test cross-multiplied as rhythm_ref.within), so the dump's
// keep column equals the reference's (test_period_whatif_harness).
static const char* g_family = nullptr;           // --family=PATH
static int g_familyFilter = 0;                   // --family-filter=N (1 family, 2 own multiple, else family)
static const char* g_familyFilterDump = nullptr; // --family-filter-dump=PATH
static bool g_familyFilterGiven = false;         // --family-filter given (any N: --s1-cycle refuses it)
static int g_s1Cycle = -1;                       // --s1-cycle=N (plan 5.3c); -1: not given
static int g_slotCache = -1;                     // --slot-cache=NAME (SlotCache::Mode; plan 5.3d); -1: not given
static double g_slotClear = -1.0;                // --slot-clear-on-switch=1
static const char* g_slotDump = nullptr;         // --slot-dump=PATH
static int g_biasQ = -1;                         // --bias-q=NAME (PatternBias::Mode; plan 5.3e); -1: not given

static int g_phaseS5 = -1;                       // --phase-s5=NAME (PhaseS5::Mode; plan 5.3f); -1: not given
static const char* g_phaseS5Dump = nullptr;      // --phase-s5-dump=PATH

// 4f's invariants and summary (--phase-s5; plan 5.3f): every kick event's coupling and every decision's fold gain
// against the rule recomputed here, in double, from what the tracker read (PhaseS5::hook), and the run's means.
namespace PhaseCheck {
const AudioTracker* tracker = nullptr;
FILE* dump = nullptr;
unsigned violations = 0;
long long events = 0, corrected = 0, decisions = 0;
double sumW = 0.0, sumOff = 0.0, sumCorr = 0.0, sumGain = 0.0;
double s = 0.0;   // the replica of the live synchrony (Synchrony's update, in double)
long long n = 0;
bool pending = false;      // an 'E' waits for its 'A'
double expectAfter = 0.0;  // the phase after it, by the rule
void fail(const char* what, uint32_t frame, double got, double want) {
    if (violations++ < 10)
        std::fprintf(stderr, "phase-s5 invariant at frame %u: %s (%.9g, expected %.9g)\n", frame, what, got, want);
}
double wNow() { return n > 0 && s > 0.0 ? s : 0.0; }
void hook(char kind, uint32_t frame, const float* v, int nv) {
    const int m = static_cast<int>(PhaseS5::mode());
    if (kind == 'A' && nv == 1) {
        const double after = v[0];
        if (dump) std::fprintf(dump, ",%.9g\n", after);
        if (!pending) fail("a phase after with no event before it", frame, after, 0.0);
        double dph = after - expectAfter;
        dph -= std::floor(dph + 0.5);
        if (std::fabs(dph) > 1e-4) fail("the phase after isn't the phase before less the correction", frame, after,
                                        expectAfter);
        pending = false;
        return;
    }
    if (pending) fail("an event's phase after never came", frame, 0.0, 1.0);
    if (kind == 'E' && nv == 6) {
        const double before = v[0], P = v[1], off = v[2], w = v[3], corr = v[4], sAfter = v[5];
        if (dump) std::fprintf(dump, "E,%u,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g", frame, before, P, off, w, corr, sAfter);
        // the live offset: the nearest predicted kick to the phase before, the fold's bins at j P / n and one cycle
        // either side
        const PatternLockSignal& pl = tracker->getRhythmSignals().patternLock();
        const int nb = pl.foldLen();
        bool found = false;
        double best = 0.0;
        for (int j = 0; j < nb; j++) {
            if (!pl.foldPredicted(j)) continue;
            for (int k = -1; k <= 1; k++) {
                const double d = before * P - ((double)j * P / nb + k * P);
                if (!found || std::fabs(d) < std::fabs(best) - 1e-9 ||
                    (std::fabs(std::fabs(d) - std::fabs(best)) <= 1e-9 && d > best))
                    best = d, found = true;
            }
        }
        if (!found) fail("an event placed with no predicted kick", frame, off, 0.0);
        else if (std::fabs(off - best) > 1e-3) fail("the offset isn't the live phase's", frame, off, best);
        if (std::fabs(w - wNow()) > 1e-4) fail("w isn't the live synchrony before the event", frame, w, wNow());
        // the replica's update (Synchrony: s - 0.2 (s - cos(pi u)), capped at 0.95)
        double u = off * 16.0 / 100.0;
        u = std::min(std::max(u, -1.0), 1.0);
        s -= 0.2 * (s - std::cos(M_PI * u));
        if (s > 0.95) s = 0.95;
        n++;
        if (std::fabs(sAfter - s) > 1e-4) fail("s after the event isn't the update", frame, sAfter, s);
        const double ms = off * 16.0, uc = ms / 100.0;
        double want = 0.0;
        // The rule's form at the header's GAIN (its value is the unit test's known answer; L7 judges it on the loop:
        // mutant 3 passes here and fails there).
        const double gain = static_cast<double>(PhaseS5::GAIN);
        if (m != PhaseS5::OFF && uc > -1.0 && uc < 1.0) want = gain * w * (100.0 / M_PI) * std::sin(M_PI * uc);
        if (std::fabs(corr - want) > 1e-3) fail("the correction isn't the rule", frame, corr, want);
        if (std::fabs(corr) > gain * 0.95 * 100.0 / M_PI + 1e-4)
            fail("the correction beyond its bound", frame, corr, 0.0);
        expectAfter = before - corr / (16.0 * P);
        expectAfter -= std::floor(expectAfter);
        pending = true;
        events++;
        corrected += corr != 0.0 ? 1 : 0;
        sumW += w;
        sumOff += std::fabs(ms);
        sumCorr += std::fabs(corr);
        return;
    }
    if (kind == 'D' && nv == 4) {
        const double gain = v[0], w = v[1], g0 = v[2], jump = v[3];
        if (dump) std::fprintf(dump, "D,%u,%.9g,%.9g,%.9g,%d\n", frame, gain, w, g0, jump > 0.5 ? 1 : 0);
        if (std::fabs(w - wNow()) > 1e-4) fail("the decision's w isn't the live synchrony", frame, w, wNow());
        const double want = jump > 0.5 ? 1.0 : (m == PhaseS5::ON ? g0 * (1.0 - w) : g0);
        if (std::fabs(gain - want) > 1e-6) fail("the fold gain isn't the rule", frame, gain, want);
        if (jump < 0.5 && gain < g0 * (1.0 - 0.95) - 1e-6)
            fail("the fold gain below its floor", frame, gain, g0 * 0.05);
        if (jump < 0.5) {
            decisions++;
            sumGain += gain;
        }
        return;
    }
    fail("a hook call of an unknown kind or size", frame, nv, kind);
}
void summary() {
    static const char* const NAMES[3] = {"off", "on", "events"};
    std::fprintf(stderr,
                 "[PHASE-S5] mode=%s events=%lld corrected=%lld mean_w=%.6f mean_abs_off_ms=%.6f "
                 "mean_abs_corr_ms=%.6f decisions=%lld mean_gain=%.6f\n",
                 NAMES[static_cast<int>(PhaseS5::mode())], events, corrected, events ? sumW / events : 0.0,
                 events ? sumOff / events : 0.0, events ? sumCorr / events : 0.0, decisions,
                 decisions ? sumGain / decisions : 0.0);
}
}  // namespace PhaseCheck

// H2's invariants and summary (--tatum-period; plan 5.3h): the tatum measured here at each snapshot (a candidate filter
// hook that keeps every candidate), and each decision's action and choice against the rule recomputed in double.
static int g_tatumPeriod = -1;                   // --tatum-period=NAME (TatumPeriod::Mode); -1: not given
static const char* g_tatumPeriodDump = nullptr;  // --tatum-period-dump=PATH
namespace TatumPeriodCheck {
const AudioTracker* tracker = nullptr;
FILE* dump = nullptr;
unsigned violations = 0, ties = 0;
long long decisions = 0, absent = 0, abstain = 0, kept = 0, moved = 0;
bool haveSnap = false, snapHave = false;
uint32_t snapFrame = 0;
float snapTau = 0.0f;
void fail(const char* what, uint32_t frame, double got, double want) {
    if (violations++ < 10)
        std::fprintf(stderr, "tatum-period invariant at frame %u: %s (%.9g, expected %.9g)\n", frame, what, got, want);
}
// keeps every candidate: records the tatum on the window at the snapshot
void snapshot(void*, uint32_t sframe, const int*, const int*, const bool*, int, bool*) {
    float tau = 0.0f;
    snapHave = tracker->getRhythmSignals().tatumWindow().compute(tau);
    snapTau = snapHave ? tau : 0.0f;
    snapFrame = sframe;
    haveSnap = true;
}
// x in y's x1/x2/x4 family after halving x into the beat range, the vote doubled to 20 (Tatum's rule, in double):
// 1 in, 0 out, -1 within 1e-5 of a 4% edge (a tie the float test may decide either way)
int inFamily(double x, double tau) {
    while (x > 80.0) x /= 2.0;
    double v = tau;
    while (v < 20.0) v *= 2.0;
    const double hi = std::max(x, v), lo = std::min(x, v);
    int r = 0;
    for (double k : {1.0, 2.0, 4.0}) {
        const double d = std::fabs(hi - k * lo) - 0.04 * k * lo;
        if (std::fabs(d) <= 1e-5 * k * lo) return -1;
        if (d < 0.0) r = 1;
    }
    return r;
}
void hook(void*, const AudioTracker::TatumPeriodTrace& t) {
    const TatumPeriod& tp = *t.tp;
    const uint32_t f = t.snapSignalFrame;
    const int mode = static_cast<int>(tp.currentMode());
    decisions++;
    if (mode != g_tatumPeriod) fail("the decision's mode isn't the switch's", f, mode, g_tatumPeriod);
    const bool on = g_tatumPeriod != TatumPeriod::OFF;
    if (on) {
        // (the hook runs only when pass 1 listed a candidate: with none scored there may be no measurement)
        if (!haveSnap) {
            if (t.n > 0) fail("no tatum measured at this decision's snapshot", f, 0.0, f);
        } else if (snapFrame != f) {
            fail("the snapshot's tatum is another decision's", f, snapFrame, f);
        } else if (tp.hasTau() != snapHave) fail("tau's presence isn't the snapshot window's", f, tp.hasTau(), snapHave);
        else if (snapHave && tp.tau() != snapTau) fail("tau isn't the snapshot window's", f, tp.tau(), snapTau);
    } else if (tp.hasTau()) {
        fail("tau measured with the switch off", f, tp.tau(), 0.0);
    }
    haveSnap = false;
    // the rule, from the scored candidates
    int want = TatumPeriod::A_OFF;
    double wantF = t.unfilteredF;
    bool tie = false;
    if (on && !tp.hasTau()) want = TatumPeriod::A_ABSENT;
    if (on && tp.hasTau()) {
        double bestS = -1.0;
        for (int i = 0; i < t.n; i++) {
            const double P = t.periodF[i];
            const double x = g_tatumPeriod == TatumPeriod::BEAT ? P / t.multiplier[i] : P;
            const int in = inFamily(x, tp.tau());
            if (in < 0) tie = true;
            if (in == 1 && t.score[i] > bestS) bestS = t.score[i], wantF = P;
        }
        want = bestS >= 0.0 ? TatumPeriod::A_KEPT : TatumPeriod::A_ABSTAIN;
        if (want == TatumPeriod::A_ABSTAIN) wantF = t.unfilteredF;
    }
    if (tie) {
        ties++;
    } else {
        if (tp.action() != want) fail("the action isn't the rule's", f, tp.action(), want);
        if (t.h2F != static_cast<float>(wantF)) fail("H2's decision isn't the rule's", f, t.h2F, wantF);
    }
    if (tp.action() == TatumPeriod::A_KEPT && S1Cycle::mode() != S1Cycle::OFF && t.inForceF > 0.0f) {
        // 4c's choice among the candidates H2 keeps (the in-force candidate's multiplier: the scored one at its period)
        bool found = false, pass = false;
        for (int i = 0; i < t.n && !found; i++)
            if (t.periodF[i] == t.inForceF) {
                found = true;
                pass = tp.passes(t.periodF[i], t.period[i], t.multiplier[i]);
            }
        if (!found || !pass) fail("4c put a period in force that H2 doesn't keep", f, t.inForceF, t.h2F);
    }
    if (S1Cycle::mode() == S1Cycle::OFF && t.inForceF != t.h2F) fail("in force isn't H2's decision", f, t.inForceF, t.h2F);
    absent += tp.action() == TatumPeriod::A_ABSENT;
    abstain += tp.action() == TatumPeriod::A_ABSTAIN;
    kept += tp.action() == TatumPeriod::A_KEPT;
    moved += t.h2F != t.unfilteredF;
    if (dump)
        std::fprintf(dump, "%u,%d,%.9g,%.9g,%.9g,%.9g\n", f, static_cast<int>(tp.action()),
                     tp.hasTau() ? static_cast<double>(tp.tau()) : 0.0, t.unfilteredF, t.h2F, t.inForceF);
}
void summary() {
    static const char* const NAMES[3] = {"off", "beat", "period"};
    std::fprintf(stderr, "[TATUM-PERIOD] mode=%s decisions=%lld absent=%lld abstain=%lld kept=%lld moved=%lld ties=%u\n",
                 NAMES[g_tatumPeriod], decisions, absent, abstain, kept, moved, ties);
}
}  // namespace TatumPeriodCheck

// 4d's invariants and summary (--bias-q; plan 5.3e): every frame's bias against the rule recomputed here, in double,
// from what the picker read (PatternBias::hook), and the run's means.
namespace BiasCheck {
unsigned violations = 0;
long long frames = 0, active = 0, activeToday = 0, withQ = 0, withPb = 0;
double sum = 0.0, sumToday = 0.0, sumQ = 0.0;
int mode = -1;
void fail(const char* what, double got, double want) {
    if (violations++ < 10) std::fprintf(stderr, "pattern bias invariant: %s (%.9g, expected %.9g)\n", what, got, want);
}
void hook(PatternBias::Mode m, float beta, const PatternBias::Inputs& in, float phase, float periodF, float bias,
          const RhythmSignals& rs) {
    const double tol = 1e-5;
    if (mode < 0) mode = m;
    if (m != mode) fail("the mode changed within a run", m, mode);
    const double today = in.conf > PatternBias::CONF_MIN ? 1.0 + (double)beta * in.conf * (1.0 - in.v) : 1.0;
    frames++;
    sum += bias;
    sumToday += today;
    active += bias > 1.001f ? 1 : 0;
    activeToday += today > 1.001 ? 1 : 0;
    if (!(bias >= 1.0f)) fail("bias below 1", bias, 1.0);
    if (m == PatternBias::OFF) {
        if (std::fabs(bias - today) > tol) fail("off: the bias isn't today's rule", bias, today);
        return;
    }
    if (in.haveQ != rs.hasTrust()) fail("Q's presence isn't RhythmSignals'", in.haveQ, rs.hasTrust());
    if (in.haveQ && in.q != rs.trust()) fail("Q isn't RhythmSignals' trust", in.q, rs.trust());
    if (in.haveQ) {
        withQ++;
        sumQ += in.q;
    }
    // p_b recomputed: S3 holds a cycle of this period (4%, cross-multiplied), bin lround(phase nb) and its neighbours
    bool havePb = false;
    double pb = 0.0;
    const int nb = rs.s3Bins();
    const double c = rs.s3Cycle(), P = periodF;
    if (m == PatternBias::Q_PB && rs.s3Active() && nb > 0 && P > 0 && c > 0) {
        const double hi = std::max(P, c), lo = std::min(P, c);
        if ((float)std::fabs((float)hi - (float)lo) <= 0.04f * (float)lo) {
            havePb = true;
            int b = (int)std::lround((double)std::min(std::max(phase, 0.0f), 1.0f) * nb);
            if (b >= nb) b -= nb;
            for (int k = -1; k <= 1; k++) pb = std::max(pb, (double)rs.s3P((b + k + nb) % nb));
        }
    }
    if (in.havePb != havePb) fail("p_b read where S3 doesn't hold this period's cycle, or not read where it does",
                                  in.havePb, havePb);
    if (havePb && std::fabs(in.pb - pb) > tol) fail("p_b isn't S3's at the phase", in.pb, pb);
    withPb += in.havePb ? 1 : 0;
    const double v = in.havePb ? std::max((double)in.v, (double)in.pb) : in.v;
    const double q = in.haveQ ? std::min(std::max((double)in.q, 0.0), 1.0) : 0.0;
    const double want = in.haveQ ? 1.0 + std::min((double)beta * q * (1.0 - v), (double)PatternBias::CAP) : 1.0;
    if (std::fabs(bias - want) > tol) fail("the bias isn't the rule", bias, want);
    if (bias > 1.0f + PatternBias::CAP + 1e-6f) fail("the bias above its cap", bias, 1.0 + PatternBias::CAP);
    const double qOnly = in.haveQ ? 1.0 + std::min((double)beta * q * (1.0 - in.v), (double)PatternBias::CAP) : 1.0;
    if (bias > qOnly + tol) fail("p_b raised the bias", bias, qOnly);
}
void summary() {
    if (mode < 0) return;
    static const char* const NAMES[3] = {"off", "q", "qpb"};
    const double n = frames > 0 ? (double)frames : 1.0;
    std::fprintf(stderr,
                 "[PATTERN-BIAS] mode=%s frames=%lld mean=%.6f mean_today=%.6f active=%.6f active_today=%.6f "
                 "q_share=%.6f mean_q=%.6f pb_share=%.6f\n",
                 NAMES[mode], frames, sum / n, sumToday / n, active / n, activeToday / n, withQ / n,
                 withQ ? sumQ / withQ : 0.0, withPb / n);
}
}  // namespace BiasCheck

// The CSV's `onsets` cell: the update's onsets as age_ms:strength, joined by '|' ("-": none). The age is how long before
// the row the onset was heard; readers place it there (tracker_metrics.h), as the box does with the TRANSIENT line.
static std::string onsetCell(const AudioTracker& t) {
    std::string out;
    char b[48];
    for (int i = 0; i < t.getOnsetsThisUpdate(); i++) {
        std::snprintf(b, sizeof(b), "%s%u:%.4f", i ? "|" : "", static_cast<unsigned>(t.getUpdateOnsetAgeMs(i)),
                      static_cast<double>(t.getUpdateOnset(i)));
        out += b;
    }
    return out.empty() ? "-" : out;
}

static int g_verifierVote = -1;                  // --verifier-vote=NAME (VerifierVote::Mode; plan 5.3g); -1: not given

// 4e's invariants and summary (--verifier-vote; plan 5.3g): every frame's emitted onset, every pick the vote saw against
// the verifier's own settlement of it (RhythmSignals::verifyHook), and EARLY's quantile against a replica.
static int g_voteMemory = -1;                    // --vote-memory=NAME (VoteMemory::Mode, or placebo); -1: not given
namespace VoteCheck {
using VV = VerifierVote;
// The memory's rule written out again (VoteMemory.h): the scored candidates as learnt, the last N, oldest first.
std::vector<std::pair<uint32_t, double>> heard;
double judged(uint32_t frame, double x, double bar) {
    if (bar <= 2 * VoteMemory::TOL || heard.empty()) return x;
    double from = frame, sum = 0;
    int n = 0;
    for (int k = 0; k < VoteMemory::BARS; k++) {
        const double want = from - bar;
        const std::pair<uint32_t, double>* best = nullptr;
        for (const auto& h : heard)
            if (std::fabs(h.first - want) < VoteMemory::TOL + 0.5 &&   // recall()'s own edge: half a frame past TOL is out
                (!best || std::fabs(h.first - want) <= std::fabs(best->first - want)))
                best = &h;
        from = best ? best->first : want;
        if (best) sum += best->second, n++;
    }
    if (!n || std::fabs(x - sum / n) > VoteMemory::GATE_SD * VoteMemory::SIGMA * std::sqrt(1.0 + 1.0 / n)) return x;
    return (x + sum) / (n + 1);
}
const AudioTracker* tracker = nullptr;
int mode = VV::OFF;
unsigned violations = 0;
struct Pick {
    float pulse = 0.0f;
    int first = -1, resolved = -1;   // the vote's event at the pick's frame; a held pick's decision
    uint32_t resolvedAt = 0;
    double judged = NAN;             // the held pick's score with the memory, by the rule above (NAN: no memory)
    int ver = -1;                    // the verifier's status (RhythmSignals::VerifyStatus), -1 until settled
    float verP = 0.0f;
    uint32_t verAt = 0;
};
std::map<uint32_t, Pick> picks;
float frameEmit = 0.0f;   // the strongest emission the vote reported this frame
float frameEmits[2] = {0.0f, 0.0f};   // the frame's emissions, in order
uint32_t frameEmitPick[2] = {0, 0};   // and the frames they were heard at
unsigned frameEmitN = 0;
long long doubleFrames = 0;   // frames that emitted two onsets (a held one decided beside the frame's own pick)
bool frameVoted = false;
// the replica of EARLY's quantile (VerifierVote::learn, written out again)
bool rInit = false;
float rq = 0.0f, rdev = 0.0f, rw = 0.0f;
unsigned rn = 0;
long long counts[VV::EVENTS] = {0};
uint32_t maxDelay = 0;
void fail(const char* what, uint32_t frame, double got, double want) {
    if (violations++ < 10)
        std::fprintf(stderr, "verifier vote invariant: %s at frame %u (%.9g, expected %.9g)\n", what, frame, got, want);
}
void hook(VV::Event e, uint32_t pickFrame, uint32_t frame, float pulse, float pHit, float hEarly, float q, uint8_t qn,
          float x) {
    counts[e]++;
    frameVoted = true;
    if (e == VV::LEARN) {
        if (!rInit) {
            rq = x;
            rInit = true;
        }
        const float q0 = rq;
        rdev = (1.0f - VV::ALPHA) * rdev + VV::ALPHA * std::fabs(x - q0);
        rw = (1.0f - VV::ALPHA) * rw + VV::ALPHA;
        rq = q0 + VV::Q_STEP * (rdev / rw) * (VV::EARLY_Q - (x < q0 ? 1.0f : 0.0f));
        rn = std::min(rn + 1, 255u);
        if (q != rq) fail("the quantile isn't its rule", frame, q, rq);
        if (qn != rn) fail("the quantile's count", frame, qn, rn);
        heard.emplace_back(pickFrame, VoteMemory::stored(VoteMemory::logitOf(pHit)) / (double)VoteMemory::STEP);
        if (heard.size() > VoteMemory::N) heard.erase(heard.begin());
        return;
    }
    const bool emits = e == VV::NOW_UNMATCHED || e == VV::NOW_WARMUP || e == VV::NOW_EARLY || e == VV::KEPT_LATE ||
                       e == VV::FLUSHED;
    if (emits && pulse > frameEmit) frameEmit = pulse;
    if (emits) {
        if (frameEmitN < 2) {
            frameEmits[frameEmitN] = pulse;
            frameEmitPick[frameEmitN] = pickFrame;
        }
        frameEmitN++;
    }
    if (e == VV::FLUSHED) fail("a held pick flushed (the mode is fixed for a run)", frame, pickFrame, 0);
    if (e == VV::NOW_UNMATCHED || e == VV::NOW_WARMUP || e == VV::NOW_EARLY || e == VV::HELD) {
        if (pickFrame != frame) fail("a pick's first event isn't at its frame", frame, pickFrame, frame);
        if (picks.count(pickFrame)) fail("a pick seen twice", frame, pickFrame, 0);
        Pick& p = picks[pickFrame];
        p.pulse = pulse;
        p.first = e;
        if (e == VV::NOW_EARLY || e == VV::HELD) {
            bool early = mode == VV::EARLY && rn >= VV::Q_WARMUP && hEarly + rq >= VV::LOGIT_CUT;
            const double bar = tracker->voteBarF();
            if (early && bar > 0) {
                const double y = judged(frame, hEarly + rq, bar);
                early = y >= VV::LOGIT_CUT;
                if (std::fabs(y - VV::LOGIT_CUT) < 1e-4) early = e == VV::NOW_EARLY;   // float against double, at the cut
            }
            if ((e == VV::NOW_EARLY) != early) fail("the early keep isn't the rule at the replica's quantile", frame,
                                                   e == VV::NOW_EARLY, early);
        }
        return;
    }
    auto it = picks.find(pickFrame);
    if (it == picks.end() || it->second.first != VV::HELD || it->second.resolved >= 0) {
        fail("a decision for a pick not held", frame, pickFrame, 0);
        return;
    }
    it->second.resolved = e;
    it->second.resolvedAt = frame;
    if (tracker->voteBarF() > 0) it->second.judged = judged(pickFrame, VoteMemory::logitOf(pHit), tracker->voteBarF());
    it->second.verP = pHit;   // checked against the verifier's below
    const uint32_t d = frame - pickFrame;
    maxDelay = std::max(maxDelay, d);
    if (d != 2) fail("a held pick not decided 2 frames after it (the score's n+2)", frame, d, 2);
    if (std::fabs(pulse - it->second.pulse) > 0.0f) fail("a held pick's strength changed", frame, pulse, it->second.pulse);
}
// The verifier's settlements, by pick frame (an unmatched pick settles inside the frame's snare step, before the vote
// sees it; the others 2 frames later, before the vote decides them): matched to the vote's picks at the run's end.
struct Settled {
    int st = -1;
    float p = 0.0f;
    uint32_t at = 0;
};
std::map<uint32_t, Settled> settled;
void onVerify(uint32_t f, RhythmSignals::VerifyStatus st, float p) {
    if (mode == VV::OFF) return;
    if (settled.count(f)) fail("a pick settled twice", f, st, settled[f].st);
    Settled& x = settled[f];
    x.st = st;
    x.p = p;
    x.at = tracker ? tracker->getSignalFrame() : 0;
}
void frame() {
    const float got = tracker->getLastFramePulse();
    const float want = mode == VV::OFF ? tracker->getLastPickPulse() : frameEmit;
    if (got != want) fail("the frame's emitted onset", tracker->getSignalFrame(), got, want);
    if (mode == VV::OFF && frameVoted) fail("the vote ran while off", tracker->getSignalFrame(), 1, 0);
    // every emission is in the update's onset list, in order, as its last entries (two in a frame both go out)
    if (mode != VV::OFF) {
        const int n = tracker->getOnsetsThisUpdate();
        if (frameEmitN > 2 || static_cast<int>(frameEmitN) > n)
            fail("the frame's emissions aren't in the onset list", tracker->getSignalFrame(), n, frameEmitN);
        else
            for (unsigned j = 0; j < frameEmitN; j++) {
                // its age: the frames since it was heard, 16 ms each (what the TRANSIENT line and the CSV subtract)
                const uint32_t age = tracker->getUpdateOnsetAgeMs(n - static_cast<int>(frameEmitN) + static_cast<int>(j));
                if (age != 16u * (tracker->getSignalFrame() - frameEmitPick[j]))
                    fail("an emission's age isn't the time since it was heard", tracker->getSignalFrame(), age,
                         16.0 * (tracker->getSignalFrame() - frameEmitPick[j]));
                if (tracker->getUpdateOnset(n - static_cast<int>(frameEmitN) + static_cast<int>(j)) != frameEmits[j])
                    fail("an emission missing from the onset list", tracker->getSignalFrame(),
                         tracker->getUpdateOnset(n - static_cast<int>(frameEmitN) + static_cast<int>(j)), frameEmits[j]);
            }
    }
    if (frameEmitN == 2) doubleFrames++;
    frameEmitN = 0;
    frameEmit = 0.0f;
    frameVoted = false;
}
void finish() {
    if (tracker->getVerifierVote().anomalies()) fail("anomalies", 0, tracker->getVerifierVote().anomalies(), 0);
    if (mode == VV::OFF) return;
    const uint32_t last = tracker->getSignalFrame();
    for (const auto& kv : settled)
        if (!picks.count(kv.first)) fail("the verifier settled a pick the vote didn't see", kv.first, kv.second.st, 0);
    for (auto& kv : picks) {
        const uint32_t f = kv.first;
        Pick& p = kv.second;
        const auto sv = settled.find(f);
        if (sv != settled.end()) {
            if (p.first == VV::HELD && p.resolved >= 0 && sv->second.st == RhythmSignals::VER_SCORED &&
                p.verP != sv->second.p)
                fail("a held pick decided on another pHit", f, p.verP, sv->second.p);
            p.ver = sv->second.st;
            p.verP = sv->second.p;
            p.verAt = sv->second.at;
        }
        if (p.ver < 0) {   // not settled: only within the score's 2 frames before the run's end
            if (last - f > 2) fail("a pick the verifier never settled", f, p.first, 0);
            continue;
        }
        if (p.ver == RhythmSignals::VER_UNMATCHED && p.first != VV::NOW_UNMATCHED)
            fail("an unmatched pick not emitted at once", f, p.first, VV::NOW_UNMATCHED);
        if (p.ver == RhythmSignals::VER_WARMUP && p.first != VV::NOW_WARMUP)
            fail("a warm-up pick not emitted at once", f, p.first, VV::NOW_WARMUP);
        if (p.ver == RhythmSignals::VER_SCORED) {
            if (p.first != VV::NOW_EARLY && p.first != VV::HELD) fail("a scored pick neither early nor held", f, p.first, VV::HELD);
            if (p.first == VV::HELD) {
                int want = p.verP >= VV::CUT ? VV::KEPT_LATE : VV::DROPPED;
                if (!std::isnan(p.judged) && std::fabs(p.judged - VV::LOGIT_CUT) >= 1e-4)   // float against double
                    want = p.judged >= VV::LOGIT_CUT ? VV::KEPT_LATE : VV::DROPPED;
                else if (!std::isnan(p.judged)) want = p.resolved;
                if (p.resolved != want) fail("a held pick's decision isn't the rule (pHit >= 0.1, or the memory's average)", f, p.resolved, want);
                if (p.resolvedAt != p.verAt) fail("a held pick decided off its candidate's decision", f, p.resolvedAt, p.verAt);
            }
        }
    }
    if (picks.size() != tracker->getRhythmSignals().verifyPicks())
        fail("the vote's picks aren't the verifier's", last, picks.size(), tracker->getRhythmSignals().verifyPicks());
}
void summary() {
    static const char* const NAMES[3] = {"off", "wait", "early"};
    const long long kept = counts[VV::NOW_UNMATCHED] + counts[VV::NOW_WARMUP] + counts[VV::NOW_EARLY] +
                           counts[VV::KEPT_LATE];
    const double share = kept ? (double)counts[VV::KEPT_LATE] / kept : 0.0;
    const double frameMs = 1000.0 * SpectralConstants::FFT_SIZE / SpectralConstants::SAMPLE_RATE;   // 16 ms
    std::fprintf(stderr,
                 "[VERIFIER-VOTE] mode=%s picks=%zu unmatched=%lld warmup=%lld early=%lld held=%lld kept_late=%lld "
                 "dropped=%lld flushed=%lld kept=%lld delayed_share=%.6f added_ms=%.4f max_delay_frames=%u "
                 "double_frames=%lld q_n=%u q=%.6f recalled=%u changed=%u\n",
                 NAMES[mode], picks.size(), counts[VV::NOW_UNMATCHED], counts[VV::NOW_WARMUP], counts[VV::NOW_EARLY],
                 counts[VV::HELD], counts[VV::KEPT_LATE], counts[VV::DROPPED], counts[VV::FLUSHED], kept, share,
                 share * 2.0 * frameMs, maxDelay, doubleFrames, rn, (double)rq, tracker->getVerifierVote().recalled(),
                 tracker->getVerifierVote().changed());
}
}  // namespace VoteCheck

namespace PeriodFamily {
std::vector<float> bySframe;   // P per frame on RhythmSignals' clock; 0 = absent
FILE* dump = nullptr;
bool within(double x, double y) { return std::fabs(x - y) <= 0.04 * y; }   // rhythm_ref.within, cross-multiplied
bool sameFamily(double a, double b) {
    const double hi = a > b ? a : b, lo = a > b ? b : a;
    for (double m : {1.0, 2.0, 4.0})
        if (within(hi, m * lo)) return true;
    return false;
}
bool ratioOne(double a, double b) {
    const double hi = a > b ? a : b, lo = a > b ? b : a;
    return within(hi, lo);
}
void hook(void*, uint32_t sframe, const int* period, const int* mult, const bool* derived, int n, bool* keep) {
    const double P = sframe < bySframe.size() ? static_cast<double>(bySframe[sframe]) : 0.0;
    const char* action = "absent";
    if (g_familyFilter == 0) {
        action = "off";
    } else if (P > 0.0) {
        int kept = 0;
        if (g_familyFilter == 2) {
            for (int i = 0; i < n; i++) kept += (keep[i] = ratioOne(period[i], P));
            action = "filter";
        }
        if (kept == 0) {
            for (int i = 0; i < n; i++) kept += (keep[i] = sameFamily(period[i], P));
            action = g_familyFilter == 2 ? "family" : "filter";
        }
        if (kept == 0) {
            for (int i = 0; i < n; i++) keep[i] = true;
            action = "abstain";
        }
    }
    if (dump)
        for (int i = 0; i < n; i++)
            std::fprintf(dump, "%u,%.9g,%d,%s,%d,%d,%d,%d,%d\n", sframe, P, g_familyFilter, action, i, period[i],
                         mult[i], derived[i] ? 1 : 0, keep[i] ? 1 : 0);
}
}  // namespace PeriodFamily

// Shared onset gate overrides (negative = keep the firmware default).
static double g_onsetPatternBias = -1.0;
static double g_noPhasePrior = -1.0;    // --no-phase-prior=1: the accent fold's largest value (the wrong variant)
static double g_plpFoldInteger = -1.0;  // --plp-fold-integer=1: the pre-4g integer-period fold (A/B)
static double g_noRhythmSignals = -1.0; // --no-rhythm-signals=1: don't compute them (plan L4)
static double g_beatGateTrust = -1.0;   // --beat-gate-trust=1: beat effects gate on the trust Q (plan 4a)
static const char* g_signalsTrace = nullptr;  // --signals-trace=PATH: every RhythmSignals call (plan L3)
static const char* g_s3Dump = nullptr;        // --s3-dump=PATH: S3's counts after each cycle call (plan 4.7)
static double g_noKickEvidence = -1.0;        // --no-kick-evidence=1: the kick evidence off (plan 4.25, L4)
static double g_noKickGate = -1.0;            // --no-kick-gate=1: the kick gate off (plan 4.25, L4)
static double g_noSnare = -1.0;               // --no-snare=1: the snare score off (stage D, L4)
static const char* g_snareDump = nullptr;     // --snare-dump=PATH (stage D)
static const char* g_snareFullDump = nullptr; // --snare-full-dump=PATH (stage D, the ESP32-S3's configuration)
static const char* g_snareRestarts = nullptr; // --snare-restarts=PATH (the snare normaliser's new-track signals)
static const char* g_s5Dump = nullptr;        // --s5-dump=PATH: S5 at each placed kick event (4.8)
static const char* g_verifierDump = nullptr;  // --verifier-dump=PATH: each settled picked onset (the verifier)
static FILE* g_verifierOut = nullptr;
static unsigned g_s5Violations = 0;
static const char* g_plDump = nullptr;        // --pl-dump=PATH: the pattern lock signal after each cycle call (4.27)
static const char* g_plRecord = nullptr;      // --pl-record=PATH: its cycle record after each cycle call (the stream's)
static const char* g_plShadow = nullptr;      // --pl-shadow=PATH: the shadow record after each cycle call (plan Part C)
static int g_plVariant = -1;                  // --pl-variant=NAME (PatternLockSignal::Variant)
static double g_plLockOff = -1.0;             // --pl-lock-off=N
static int g_plMemBias = -1;                  // --pl-mem-bias=B (K_mem's b, plmembias; plan 5.3)
static double g_plMemTemplates = -1.0;        // --pl-mem-templates=1 (K_mem reads the templates)
static const char* g_plMemDump = nullptr;     // --pl-mem-dump=PATH: K_mem's memories and weights after each cycle call
static int g_plQGate = -1;                    // --pl-q-gate=NAME (PatternLockSignal::QGate; plan 5.3b)
static int g_longCycle = -1;                  // --long-cycle=off|on (plan 5.3n; the setting longcycle); -1: not given
static int g_plShare = -1;                    // --pl-share=off|on (plan 5.3n; the setting plshare); -1: not given
static int g_plFill = -1;                     // --pl-fill=off|on (plan 5.3m; the setting plfill); -1: not given
static int g_barCycle = -1;                   // --bar-cycle=off|on (Design 1; the setting barcycle); -1: not given
static const char* g_barDump = nullptr;       // --bar-dump=PATH: Design 1's hypotheses and scores
static const char* g_plGateDump = nullptr;    // --pl-gate-dump=PATH: K_gate's and K_q's choice after each cycle call
static unsigned g_plViolations = 0;           // the pattern lock signal's invariants, checked as the harness runs
static const char* g_voteDump = nullptr;      // --vote-dump=PATH: S2's kick+snare vote at each decision (item 8)
static const char* g_s3Events = nullptr;      // --s3-events=kicks|high|snare (plan 4.28)
static const char* g_s3CoupleDump = nullptr;  // --s3-couple-dump=PATH
static const char* g_s3CoupleFrom = nullptr;  // --s3-couple-from=PATH

// S3's couplings recorded on one run and replayed on another (--s3-couple-dump / --s3-couple-from; plan 4.28).
namespace S3Couple {
FILE* out = nullptr;
std::vector<std::pair<uint32_t, bool>> reopens;   // the replayed decisions (frame, re-open), in order
std::vector<uint32_t> restarts;                   // the replayed new-track calls, in order
size_t nextReopen = 0, nextRestart = 0;
[[noreturn]] void fail(const char* what, uint32_t frame) {
    std::fprintf(stderr, "[S3COUPLE] %s at frame %u (decisions replayed %zu of %zu, restarts %zu of %zu)\n", what,
                 static_cast<unsigned>(frame), nextReopen, reopens.size(), nextRestart, restarts.size());
    std::exit(1);
}
bool record(uint32_t frame, bool reopen) {
    std::fprintf(out, "D,%u,%d\n", static_cast<unsigned>(frame), reopen ? 1 : 0);
    return reopen;
}
bool replay(uint32_t frame, bool) {
    if (nextReopen >= reopens.size()) fail("a decision past the replayed ones", frame);
    if (reopens[nextReopen].first != frame) fail("a decision at another frame than the replayed one", frame);
    return reopens[nextReopen++].second;
}
bool restart(uint32_t frame) {
    if (nextRestart < restarts.size() && restarts[nextRestart] < frame) fail("a replayed restart's call never came", frame);
    if (nextRestart < restarts.size() && restarts[nextRestart] == frame) { nextRestart++; return true; }
    return false;
}
bool load(const char* path) {
    FILE* f = std::fopen(path, "r");
    if (!f) return false;
    unsigned frame = 0;
    int v = 0;
    char line[128];
    while (std::fgets(line, sizeof line, f)) {
        if (std::sscanf(line, "D,%u,%d", &frame, &v) == 2 && line[0] == 'D') reopens.emplace_back(frame, v != 0);
        else if (std::sscanf(line, "R,%u", &frame) == 1 && line[0] == 'R') restarts.push_back(frame);
        else { std::fclose(f); std::fprintf(stderr, "[S3COUPLE] unreadable line in %s: %s", path, line); return false; }
    }
    std::fclose(f);
    return true;
}
}  // namespace S3Couple

namespace SignalsTrace {
FILE* out = nullptr;
FILE* s3Out = nullptr;
FILE* plOut = nullptr;
FILE* plRecOut = nullptr;
FILE* plShadowOut = nullptr;                    // --pl-shadow
PatternLockSignal::Shadow* plShadow = nullptr;  // its store (the tracker's, two slots)
uint32_t plShadowTo = 0;                        // the last shadow's events end (their windows tile the run)
bool plShadowSeen = false;
FILE* plMemOut = nullptr;   // --pl-mem-dump
FILE* plGateOut = nullptr;  // --pl-gate-dump
FILE* barOut = nullptr;     // --bar-dump
void onBarScore(uint32_t frame, int h, uint16_t startQ4, float barF, int epochs, float loss) {
    if (barOut)
        std::fprintf(barOut, "S,%u,%d,%u,%.9g,%d,%.9g\n", static_cast<unsigned>(frame), h, static_cast<unsigned>(startQ4),
                     barF, epochs, loss);
}
FILE* slotOut = nullptr;    // --slot-dump
unsigned slotViolations = 0;
// 4b's comparisons at the current cycle call (SlotCache::compareHook) and whether each slot beat S3 at the last
// compared call (reset by a call without a comparison)
float slotIc[SlotCache::SLOTS], slotIcS3 = 0.0f;
bool slotScoredNow[SlotCache::SLOTS] = {false, false}, slotBeatNow[SlotCache::SLOTS] = {false, false};
bool slotBeatPrev[SlotCache::SLOTS] = {false, false};
void onSlotCompare(int k, float icK, float icS3) {
    slotIc[k] = icK;
    slotIcS3 = icS3;
    slotScoredNow[k] = true;
    slotBeatNow[k] = icK < icS3;
}
// After a cycle call: 4b's invariants (plan 5.3d) and the dump line.
void slotDump(const float* in, const RhythmSignals& r) {
    const SlotCache& c = r.slotCache();
    const uint32_t frame = static_cast<uint32_t>(in[0]);
    const uint8_t act = c.action();
    const SlotCache::Mode mode = SlotCache::mode();
    auto bad = [&](const char* what) {
        std::fprintf(stderr, "slot cache invariant: frame %u action %d active %d recalled %d: %s\n",
                     static_cast<unsigned>(frame), act, c.active(), c.recalled(), what);
        slotViolations++;
    };
    if (mode == SlotCache::OFF) {
        bool empty = act == 0 && c.active() < 0 && c.recalled() < 0;
        for (int k = 0; k < SlotCache::SLOTS; k++) empty = empty && c.slot(k).nb == 0;
        if (!empty) bad("off, yet it acted or holds a slot");
    }
    if ((act & SlotCache::A_SEED) &&
        (!(act & SlotCache::A_RECALL) || (act & SlotCache::A_SAVE) || (mode != SlotCache::ADD && mode != SlotCache::REPLACE) ||
         c.active() != c.recalled() || c.active() < 0))
        bad("a seed without its recall, saved back, outside add or replace, or not the active slot");
    if (act & SlotCache::A_SAVE) {
        if (!(r.hasTrust() && r.trust() >= SlotCache::SAVE_Q)) bad("a save with Q under the gate");
        const int k = c.active();
        if (k < 0) {
            bad("a save with no active slot");
        } else {
            const SlotCache::Slot& s = c.slot(k);
            bool same = s.nb == r.s3Bins() && std::fabs(s.periodF() - r.s3Cycle()) <= 0.5f / 256.0f;
            for (int i = 0; same && i < s.nb; i++) same = SlotCache::nibble(s, i) == SlotCache::level(r.s3P(i));
            if (!same) bad("the saved slot isn't S3's posterior");
        }
    }
    if (act & SlotCache::A_RECALL) {
        const int k = c.recalled();
        if (k < 0 || !slotScoredNow[k] || !slotBeatNow[k] || !slotBeatPrev[k] ||
            SlotCache::multiple(r.s3Cycle(), c.slot(k).periodF()) == 0.0f)
            bad("a recall of a slot that didn't beat S3 on two scored cycles in a row, or off S3's family");
    }
    const bool memC = (r.patternLock().memories() & PatternLockSignal::MEM_C) != 0;
    if (memC && !(mode == SlotCache::MEM && c.recalled() >= 0)) bad("K_mem's C without a recall in force under mem");
    if (slotOut) {
        auto icStr = [](bool scored, float x) { return scored ? static_cast<double>(x) : NAN; };
        bool any = false;
        for (int k = 0; k < SlotCache::SLOTS; k++) any = any || slotScoredNow[k];
        std::fprintf(slotOut, "%u,%d,%d,%d,%d,%.9g,%.9g", static_cast<unsigned>(frame), act, c.active(), c.recalled(),
                     r.s3Bins(), r.s3Cycle(), icStr(any, slotIcS3));
        for (int k = 0; k < SlotCache::SLOTS; k++)
            std::fprintf(slotOut, ",%d,%.9g,%d,%.9g", c.slot(k).nb, c.slot(k).periodF(), c.slot(k).lead,
                         icStr(slotScoredNow[k], slotIc[k]));
        std::fputc('\n', slotOut);
    }
    for (int k = 0; k < SlotCache::SLOTS; k++) {
        slotBeatPrev[k] = c.compared() && slotScoredNow[k] && slotBeatNow[k];
        slotScoredNow[k] = slotBeatNow[k] = false;
    }
}
// K_mem's per-memory readings at the last cycle call (PatternLockSignal::memReadingHook, set with --pl-mem-dump)
PatternLockSignal::MemReading memReading;
bool memReadingSeen = false;
void onMemReading(const PatternLockSignal::MemReading& r) {
    if (memReadingSeen) {
        std::fprintf(stderr, "pattern lock memories: two readings in one cycle call\n");
        g_plViolations++;
    }
    memReading = r;
    memReadingSeen = true;
}
// The cycle record against the signal it reports (plan 4.27): read consistently after the call, every field the
// signal's own, the masks bit for bit, the fold within its bins.
bool recordOk(const PatternLockSignal& pl, uint32_t frame, PatternLockSignal::Record& rec) {
    if (!pl.record(rec)) return false;
    bool ok = rec.cycle == pl.cycles() && rec.frame == frame && rec.len == pl.len() && rec.locked == pl.locked() &&
              rec.foldLocked == pl.foldLocked() && rec.variant == pl.variant() && rec.foldLen == pl.foldLen() &&
              rec.foldLen >= 0 && rec.foldLen <= PatternLockSignal::MAX_BINS && pl.foldRefused() == 0 &&
              (rec.foldLen >= 3 || [&] {
                  for (int j = 0; j < rec.foldLen; j++)
                      if (pl.foldPredicted(j)) return false;
                  return true;
              }());
    for (int j = 0; ok && j < PatternLockSignal::MASK_BYTES * 8; j++) {
        const bool m = (rec.mask[j >> 3] >> (j & 7)) & 1u, f = (rec.fold[j >> 3] >> (j & 7)) & 1u;
        ok = m == pl.predicted(j) && f == pl.foldPredicted(j);
    }
    return ok;
}
FILE* voteOut = nullptr;   // --vote-dump
FILE* s5Out = nullptr;     // --s5-dump
FILE* tatumOut = nullptr;  // --tatum-dump
FILE* tatumDecOut = nullptr;  // --tatum-decisions
FILE* pumpOut = nullptr;      // --pumping-dump
uint32_t pumpSeen = 0;        // decisions written (or checked) so far
uint32_t pumpViolations = 0;  // two decided on one frame
uint32_t s5Seen = 0;
// After an onFrame call: S5's range, and its update when one came (plan 4.8).
void s5Dump(const float* in, const RhythmSignals& r) {
    if (r.hasSync() && !(r.sync() >= -1.0f && r.sync() <= Synchrony::CAP && r.syncPhaseMs() >= -Synchrony::CLAMP_MS &&
                         r.syncPhaseMs() <= Synchrony::CLAMP_MS)) {
        std::fprintf(stderr, "S5 invariant: frame %u sync %g dph %g\n", static_cast<unsigned>(in[0]), r.sync(),
                     r.syncPhaseMs());
        g_s5Violations++;
    }
    if (r.syncEvents() == s5Seen) return;
    s5Seen = r.syncEvents();
    if (s5Out)
        std::fprintf(s5Out, "%u,%.9g,%.9g,%.9g\n", static_cast<unsigned>(in[0]), r.sync(), r.syncPhaseMs(),
                     r.syncLastOffsetMs());
}
// After a cycle call with the shadow on (plan Part C): the shadow record against the signal it shadows, then its line.
void shadowDump(const PatternLockSignal& pl, uint32_t frame) {
    typedef PatternLockSignal PL;
    const PL::Shadow& sh = plShadow[0];
    auto bad = [&](const char* what) {
        std::fprintf(stderr, "pattern lock shadow: frame %u cycle %u: %s\n", static_cast<unsigned>(frame),
                     static_cast<unsigned>(sh.cycle), what);
        g_plViolations++;
    };
    auto onBit = [](const uint8_t* m, int j) { return ((m[j >> 3] >> (j & 7)) & 1u) != 0; };
    // the copy the stream takes (slot 1), in the same read as the record
    PL::Record rec = {};
    if (!pl.record(rec, &plShadow[0], &plShadow[1]) || std::memcmp(&plShadow[0], &plShadow[1], sizeof(PL::Shadow)) != 0)
        bad("the stream's copy isn't the store");
    if (sh.cycle != pl.cycles() || sh.frame != frame || sh.backQ != rec.backQ || sh.pQ != rec.pQ)
        bad("another cycle than the record's");
    if (sh.memBias != pl.memBias() || ((sh.gate & PL::Shadow::GATE_SOFT) != 0) != pl.gateSoft() ||
        ((sh.gate & PL::Shadow::Q_SOFT) != 0) != pl.qSoft() || (sh.gate & ~3u))
        bad("the bias or a gate's choice isn't the signal's");
    // the variant's own prediction is its expert's, bit for bit
    const int v = pl.variant();
    const int own = v == PL::K_SNARE ? PL::Shadow::SNARE
                    : v == PL::K_SOFT ? PL::Shadow::SOFT
                    : v == PL::K_MEM  ? PL::Shadow::MEM
                    : v == PL::K_GATE ? (pl.gateSoft() ? PL::Shadow::SOFT : PL::Shadow::SNARE)
                    : v == PL::K_Q    ? (pl.qSoft() ? PL::Shadow::SOFT : PL::Shadow::SNARE)
                                      : -1;
    if (own >= 0) {
        bool same = sh.len[own] == pl.len();
        for (int j = 0; same && j < PL::MASK_BYTES * 8; j++) same = onBit(sh.mask[own], j) == pl.predicted(j);
        if (!same) bad("the variant's prediction isn't its expert's");
    }
    for (int e = 0; e < PL::Shadow::EXPERTS; e++) {
        const bool mem = e >= PL::Shadow::F;
        if (sh.len[e] < (mem ? 0 : 1) || sh.len[e] > PL::MAX_BINS) bad("an expert's length out of range");
        for (int j = sh.len[e] > 0 ? sh.len[e] : 0; j < PL::MASK_BYTES * 8; j++)
            if (onBit(sh.mask[e], j)) { bad("a bin past an expert's length"); break; }
    }
    // under K_mem with the memory dump, each memory alone is its reading there (C is not with that dump)
    if (v == PL::K_MEM && memReadingSeen) {
        static const int k[2] = {0, 1};   // MemReading's F, S3
        for (int i = 0; i < 2; i++) {
            const bool present = (memReading.present >> k[i]) & 1u;
            const int e = PL::Shadow::F + i;
            bool same = present == (sh.len[e] > 0) && (!present || sh.len[e] == memReading.nb);
            for (int j = 0; same && j < PL::MASK_BYTES * 8; j++) same = onBit(sh.mask[e], j) == onBit(memReading.masks[k[i]], j);
            if (!same) bad("a memory alone isn't its reading in the memory dump");
        }
    }
    // the events: the windows tile the run (each from the last one's end, unless it reached back EV_REACH), ascending,
    // inside their window, at least LATE frames back
    if ((plShadowSeen && sh.from != plShadowTo && static_cast<int32_t>(sh.to - sh.from) != PL::EV_REACH) ||
        sh.to != frame - static_cast<uint32_t>(PL::LATE) || static_cast<int32_t>(sh.to - sh.from) > PL::EV_REACH ||
        sh.events > PL::Shadow::EVENTS || (sh.dropped && sh.events != PL::Shadow::EVENTS))
        bad("the events' window");
    for (int i = 0; i < sh.events; i++) {
        const uint32_t f = frame - sh.evBack[i];
        const uint8_t kind = sh.evKind[i] & (PL::Shadow::EV_KICK | PL::Shadow::EV_SNARE);
        if (kind == 0 || (sh.evKind[i] & ~7u) || static_cast<int32_t>(f - sh.from) <= 0 ||
            static_cast<int32_t>(sh.to - f) < 0 || (i && sh.evBack[i] >= sh.evBack[i - 1]) ||
            (!(sh.evKind[i] & PL::Shadow::EV_VP) && sh.evP[i] != 0)) {
            bad("an event out of its window, order or kind");
            break;
        }
    }
    plShadowTo = sh.to;
    plShadowSeen = true;
    char buf[PL::SHADOW_CHARS];
    const int n = PL::formatShadow(sh, buf);
    if (n <= 0 || n >= PL::SHADOW_CHARS) bad("the text past SHADOW_CHARS");
    if (plShadowOut) std::fprintf(plShadowOut, "%s\n", buf);
}
// After a cycle call: the pattern lock signal's cycle (plan 4.27), and its invariants.
void plDump(const float* in, const RhythmSignals& r) {
    const PatternLockSignal& pl = r.patternLock();
    const int len = pl.len();
    const uint32_t frame = static_cast<uint32_t>(in[0]);
    PatternLockSignal::Record rec;
    if (len < 1 || len > PatternLockSignal::MAX_BINS || pl.cycleFrame() != frame || pl.hits() > pl.historyLength() ||
        pl.historyLength() > PatternLockSignal::HIST || (len < 3 && pl.predictedCount() > 0) ||
        pl.foldHits() > pl.foldHistoryLength() || pl.foldHistoryLength() > PatternLockSignal::HIST ||
        !recordOk(pl, frame, rec)) {
        std::fprintf(stderr, "pattern lock invariant: frame %u len %d cycle %u hits %d n %d predicted %d fold %d/%d "
                     "refused %u\n", static_cast<unsigned>(frame), len, static_cast<unsigned>(pl.cycleFrame()),
                     pl.hits(), pl.historyLength(), pl.predictedCount(), pl.foldHits(), pl.foldHistoryLength(),
                     static_cast<unsigned>(pl.foldRefused()));
        g_plViolations++;
    } else if (plRecOut) {
        char buf[PatternLockSignal::RECORD_CHARS];
        const int n = PatternLockSignal::formatRecord(rec, buf);
        if (n <= 0 || n >= PatternLockSignal::RECORD_CHARS) {
            std::fprintf(stderr, "pattern lock record: %d characters (limit %d)\n", n,
                         PatternLockSignal::RECORD_CHARS - 1);
            g_plViolations++;
        }
        std::fprintf(plRecOut, "%s\n", buf);
    }
    if (plShadow) shadowDump(pl, frame);
    // K_mem's memories: none for another variant; with any present, the normalised weights sum to 1 (to rounding)
    const int mem = pl.memories();
    const int wq = static_cast<int>(
        std::lround((pl.memWeight(0) + pl.memWeight(1) + pl.memWeight(2) + pl.memWeight(3)) * 255.0f));
    if ((pl.variant() != PatternLockSignal::K_MEM && mem != 0) || (mem != 0 && (wq < 253 || wq > 257))) {
        std::fprintf(stderr, "pattern lock memories: frame %u variant %d memories %d weights %d/255\n",
                     static_cast<unsigned>(frame), pl.variant(), mem, wq);
        g_plViolations++;
    }
    if (plMemOut) {
        // each memory's own reading: present exactly when K_mem holds it, and the signal's own bins when it is alone
        const bool kmem = pl.variant() == PatternLockSignal::K_MEM;
        if (kmem != memReadingSeen || (memReadingSeen && memReading.present != mem)) {
            std::fprintf(stderr, "pattern lock memories: frame %u, a reading %d with memories %d (variant %d)\n",
                         static_cast<unsigned>(frame), memReadingSeen ? memReading.present : -1, mem, pl.variant());
            g_plViolations++;
        }
        const PatternLockSignal::MemReading* r = memReadingSeen ? &memReading : nullptr;
        auto maskBit = [](const uint8_t* m, int j) { return ((m[j >> 3] >> (j & 7)) & 1u) != 0; };
        if (r && (mem == PatternLockSignal::MEM_F || mem == PatternLockSignal::MEM_S3 || mem == PatternLockSignal::MEM_T)) {
            const int k = mem == PatternLockSignal::MEM_F ? 0 : (mem == PatternLockSignal::MEM_S3 ? 1 : 2);
            for (int j = 0; j < PatternLockSignal::MASK_BYTES * 8; j++)
                if (maskBit(r->masks[k], j) != pl.predicted(j)) {
                    std::fprintf(stderr, "pattern lock memories: frame %u, memory %d alone reads bin %d unlike the "
                                 "signal\n", static_cast<unsigned>(frame), k, j);
                    g_plViolations++;
                    break;
                }
        }
        std::fprintf(plMemOut, "%u,%d,%d,%d,%d,%d,%.9g,%d", static_cast<unsigned>(frame), mem,
                     static_cast<int>(std::lround(pl.memWeight(0) * 255.0f)),
                     static_cast<int>(std::lround(pl.memWeight(1) * 255.0f)),
                     static_cast<int>(std::lround(pl.memWeight(2) * 255.0f)),
                     (mem & PatternLockSignal::MEM_T) ? pl.memTemplate() : -1, r ? r->s3PeriodF : 0.0f,
                     r ? r->s3Nb : 0);
        for (int k = 0; k < 3; k++) {
            std::fputc('|', plMemOut);
            bool first = true;
            for (int j = 0; r && j < r->nb; j++) {
                if (!maskBit(r->masks[k], j)) continue;
                std::fprintf(plMemOut, first ? "%d" : ",%d", j);
                first = false;
            }
        }
        std::fputc('\n', plMemOut);
        memReadingSeen = false;
    }
    // K_q's choice is RhythmSignals' trust at the report (its gate's rule; plan 5.3b), kept for every variant
    {
        const PatternLockSignal::QGate g = PatternLockSignal::qGate();
        const bool rate = pl.switchRate() >= PatternLockSignal::SW_RATE;
        const bool low = r.hasTrust() && r.trust() < PatternLockSignal::Q_SOFT;
        const bool want = g == PatternLockSignal::QG_REP    ? r.hasRepPred() && r.repMap() < PatternLockSignal::Q_SOFT
                          : g == PatternLockSignal::QG_PEAK ? r.hasPeakiness() && r.peakMap() < PatternLockSignal::Q_SOFT
                          : g == PatternLockSignal::QG_Q_OR_RATE  ? rate || low
                          : g == PatternLockSignal::QG_Q_AND_RATE ? rate && low
                                                                  : low;
        if (pl.qSoft() != want || pl.gateSoft() != rate) {
            std::fprintf(stderr, "pattern lock choice: frame %u, K_q soft %d (want %d), K_gate soft %d (rate %g)\n",
                         static_cast<unsigned>(frame), pl.qSoft() ? 1 : 0, want ? 1 : 0, pl.gateSoft() ? 1 : 0,
                         pl.switchRate());
            g_plViolations++;
        }
    }
    // Design 1: K_soft folded on softBarF() whenever it was read at this report (lastMultiple 0: a hypothesis's bar)
    {
        const BarCycle& bc = pl.barCycle();
        const float period = pl.cyclePeriod();
        const int v = pl.variant();
        const bool soft = v == PatternLockSignal::K_SOFT || (v == PatternLockSignal::K_GATE && pl.gateSoft()) ||
                          (v == PatternLockSignal::K_Q && pl.qSoft());
        const float today = period * static_cast<float>(PatternLockSignal::barMultiple(period));
        const bool d1 = pl.softBarF(period) != today;
        if ((soft && pl.len() > 1 && (pl.lastMultiple() == 0) != d1) || (!bc.on() && d1) ||
            (bc.count() > BarCycle::N) || (bc.count() > 0 && bc.chosen() < 0)) {
            std::fprintf(stderr, "bar cycle invariant: frame %u on %d soft %d multiple %d softbar %g today %g\n",
                         static_cast<unsigned>(frame), bc.on() ? 1 : 0, soft ? 1 : 0, pl.lastMultiple(),
                         pl.softBarF(period), today);
            g_plViolations++;
        }
        if (barOut) {
            float w[BarCycle::N] = {0, 0, 0, 0};
            if (bc.count() > 0) bc.weights(w);
            std::fprintf(barOut, "C,%u,%d,%d,%d,%.9g,%.9g|", static_cast<unsigned>(frame), bc.count(), bc.chosen(),
                         bc.trackerFamily(), pl.softBarF(period), period);
            for (int h = 0; h < bc.count(); h++)
                std::fprintf(barOut, "%s%.9g:%d:%d:%.9g:%.9g", h ? ";" : "", bc.beat(h), bc.beats(h), bc.offset16(h),
                             w[h], bc.h2(h));
            std::fputc('\n', barOut);
        }
    }
    if (plGateOut)
        std::fprintf(plGateOut, "%u,%.9g,%d,%d,%.9g,%d,%d,%.9g,%d,%.9g\n", static_cast<unsigned>(frame), pl.switchRate(),
                     pl.gateSoft() ? 1 : 0, r.hasTrust() ? 1 : 0, r.trust(), pl.qSoft() ? 1 : 0, r.hasRepPred() ? 1 : 0,
                     r.repMap(), r.hasPeakiness() ? 1 : 0, r.peakMap());
    if (!plOut) return;
    std::fprintf(plOut, "%u,%.6g,%.6g,%d,%d,%d,%d,%u|", static_cast<unsigned>(frame), pl.cycleBack(), pl.cyclePeriod(),
                 len, pl.locked() ? 1 : 0, pl.hits(), pl.historyLength(), static_cast<unsigned>(pl.runSplits()));
    bool first = true;
    for (int j = 0; j < len; j++) {
        if (!pl.predicted(j)) continue;
        std::fprintf(plOut, first ? "%d" : ",%d", j);
        first = false;
    }
    std::fputc('\n', plOut);
}
// After a cycle call: S3's state, its exact Q8 counts (the reference reads the same bins, L3; the studies place the
// 1x's prediction of the coming cycle from them, L5).
void s3Dump(const float* in, const RhythmSignals& r) {
    const int nb = r.s3Active() ? r.s3Bins() : 0;
    std::fprintf(s3Out, "%.9g,%.9g,%.9g,%d,%d,%.9g|", in[0], in[1], in[2], r.s3Active() ? 1 : 0, nb, r.s3Cycle());
    for (int i = 0; i < nb; i++) std::fprintf(s3Out, i ? ",%u" : "%u", static_cast<unsigned>(r.s3Alpha(i)));
    std::fputc(';', s3Out);
    for (int i = 0; i < nb; i++) std::fprintf(s3Out, i ? ",%u" : "%u", static_cast<unsigned>(r.s3Beta(i)));
    std::fputc('\n', s3Out);
}
void hook(void*, char kind, const float* in, int n, const RhythmSignals& r) {
    if (s3Out && kind == 'C') s3Dump(in, r);
    if (kind == 'C') plDump(in, r);
    if (kind == 'C') slotDump(in, r);
    if (kind == 'F') s5Dump(in, r);
    if (kind == 'F' && tatumOut) {   // the chip's tau on the window as it stands, every frame (plan 4.16)
        float tau = 0.0f;
        const bool have = r.tatumWindow().compute(tau);
        std::fprintf(tatumOut, "%u,%.9g\n", static_cast<unsigned>(in[0]), have ? static_cast<double>(tau) : 0.0);
    }
    if (kind == 'F') {   // the pumping score: at most one event decided per frame (Pumping.h, PENDING)
        const Pumping& pm = r.pumpingScore();
        if (pm.decided() > pumpSeen + 1) pumpViolations++;
        if (pm.decided() != pumpSeen && pumpOut)
            std::fprintf(pumpOut, "%u,%u,%d,%.9g,%d,%d\n", static_cast<unsigned>(pm.lastFrame()),
                         static_cast<unsigned>(in[0]), pm.lastScored() ? 1 : 0,
                         pm.lastScored() ? static_cast<double>(pm.lastDuck()) : NAN, pm.lastRejected() ? 1 : 0,
                         pm.lastInForce() ? 1 : 0);
        pumpSeen = pm.decided();
    }
    if (kind == 'D' && tatumDecOut) {   // as onDecision left them
        const auto v = [](bool have, float x) { return have ? static_cast<double>(x) : NAN; };
        std::fprintf(tatumDecOut, "%u,%.9g,%.9g,%.0f,%.9g,%.9g\n", static_cast<unsigned>(in[0]),
                     static_cast<double>(in[1]), v(r.hasTatum(), r.tatum()),
                     v(r.hasTatumOk(), r.tatumOk() ? 1.0f : 0.0f), v(r.hasAgree(), r.agree()),
                     v(r.hasAgreeT(), r.agreeT()));
    }
    if (!out) return;
    std::fprintf(out, "%c", kind);
    for (int i = 0; i < n; i++) std::fprintf(out, ",%.9g", in[i]);
    // "not measured" prints nan (the harness isn't built with fast-math; the firmware uses the has...() flags)
    const auto v = [](bool have, float x) { return have ? static_cast<double>(x) : NAN; };
    std::fprintf(out, "|%.9g,%d,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%u,%u,%.9g,%u", r.lockPeriod(), r.locked() ? 1 : 0,
                 v(r.hasLockSupport(), r.lockSupport()), v(r.hasAgree(), r.agree()), v(r.hasAgreeLock(), r.agreeLock()),
                 v(r.hasRepPred(), r.repPred()), v(r.hasRepN(), r.repN()), v(r.hasPeakiness(), r.peakiness()),
                 static_cast<unsigned>(r.switches()), static_cast<unsigned>(r.kickEvents()), v(r.hasTrust(), r.trust()),
                 static_cast<unsigned>(r.highEvents()));
    // The kick evidence (plan 4.25), after the 12 fields above (the mirror reads those 12; the pattern-sequence table's
    // 4 and the cycle choice's 3 sat between until 2026-12-08): decided, confirmed and abstained totals, the last decided
    // event's frame (-1: none yet), P (Q8 dB), n and flag, and kcf.
    const KickEvidence& ke = r.kickEvidence();
    std::fprintf(out, ",%u,%u,%u,%lld,%d,%u,%d,%.9g\n", static_cast<unsigned>(ke.decided()),
                 static_cast<unsigned>(ke.confirmed()), static_cast<unsigned>(ke.abstained()),
                 ke.hasLast() ? static_cast<long long>(ke.lastFrame()) : -1LL, static_cast<int>(ke.lastP()),
                 static_cast<unsigned>(ke.lastN()), ke.lastKick() ? 1 : 0, v(ke.hasConf(), ke.conf()));
    if (voteOut && kind == 'D') {   // after the decision: the rings and the last kick are as onDecision read them
        const uint32_t f = static_cast<uint32_t>(in[0]);
        std::fprintf(voteOut, "%u,%d,%.9g\n", static_cast<unsigned>(f), r.hasEvidence(f) ? 1 : 0,
                     static_cast<double>(r.kickHighVote(f)));
    }
}
}  // namespace SignalsTrace
static double g_onsetMaxFrames = -1.0;
static double g_onsetMinGap = -1.0;
static double g_fluxAvgFrames = -1.0;
static double g_fluxLambda = -1.0;
static double g_fluxPeak = -1.0;
static const char* g_onsetDetector = nullptr;  // --onset-detector=NAME

// --rs-driver=DIR (alone): drive RhythmSignals directly from a call trace on stdin, one call per line in the
// --signals-trace head format (plan 4.25, L3 on constructed inputs such as the kick gate's pending rule):
// "F,frame,bassFlux,highFlux,superFlux,b0..b10", "D,frame,g,lag0,lag1,lag2,str0,str1,str2", "C,frame,back,period".
// Writes DIR/sig.csv (the trace with every call's outputs), DIR/s3.csv (S3's counts) and DIR/tatum.csv (the tatum after
// each F call), as a harness run's --signals-trace, --s3-dump and --tatum-dump.
static int rsDriver() {
    static RhythmSignals rs;
    static float scratchA[PatternLockSignal::MAX_BINS], scratchB[PatternLockSignal::MAX_BINS];
    rs.reset();
    char line[2048];
    while (std::fgets(line, sizeof line, stdin)) {
        float v[16] = {0.0f};
        int n = 0;
        const char kind = line[0];
        for (char* p = line + 1; *p == ',' && n < 16;) {
            char* end = nullptr;
            v[n++] = std::strtof(p + 1, &end);
            p = end;
        }
        const uint32_t frame = static_cast<uint32_t>(v[0]);
        if (kind == 'F' && n == 4 + KickEvidence::NB) {
            rs.onFrame(frame, v[1], v[2], v[3], v + 4);
        } else if (kind == 'D' && n == 8) {
            const int lags[3] = {static_cast<int>(v[2]), static_cast<int>(v[3]), static_cast<int>(v[4])};
            rs.onDecision(frame, v[1], lags, v + 5);
        } else if (kind == 'C' && n == 3) {
            rs.onCycle(frame, v[1], v[2], scratchA, scratchB);
        } else {
            std::fprintf(stderr, "rs-driver: bad command: %s", line);
            return 2;
        }
        SignalsTrace::hook(nullptr, kind, v, n, rs);
    }
    return 0;
}

// An output that couldn't be written whole (a full disk) fails the run: a record cut at a line's end parses.
static void closeOut(FILE* f) {
    const bool bad = std::ferror(f) != 0;
    if (std::fclose(f) != 0 || bad) {
        std::fprintf(stderr, "an output wasn't written whole\n");
        std::exit(6);
    }
}

int main(int rawArgc, char** rawArgv) {
    if (rawArgc == 2 && std::strncmp(rawArgv[1], "--rs-driver=", 12) == 0) {
        const std::string dir = rawArgv[1] + 12;
        SignalsTrace::out = std::fopen((dir + "/sig.csv").c_str(), "w");
        SignalsTrace::s3Out = std::fopen((dir + "/s3.csv").c_str(), "w");
        SignalsTrace::tatumOut = std::fopen((dir + "/tatum.csv").c_str(), "w");
        if (!SignalsTrace::out || !SignalsTrace::s3Out || !SignalsTrace::tatumOut) {
            std::fprintf(stderr, "rs-driver: can't write to %s\n", dir.c_str());
            return 2;
        }
        std::fprintf(SignalsTrace::tatumOut, "sframe,tau\n");
        const int rc = rsDriver();
        std::fclose(SignalsTrace::out);
        std::fclose(SignalsTrace::s3Out);
        std::fclose(SignalsTrace::tatumOut);
        return rc;
    }
    // Split --name=value options from the positional arguments.
    std::vector<char*> pos;
    for (int i = 0; i < rawArgc; i++) {
        const char* a = rawArgv[i];
        if (i > 0 && std::strncmp(a, "--", 2) == 0) {
            const char* eq = std::strchr(a, '=');
            if (!eq) return usage();
            if (std::strncmp(a, "--onset-detector=", 17) == 0) {
                g_onsetDetector = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--frame-features=", 17) == 0) {
                g_frameFeatures = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--level-dump=", 13) == 0) {
                g_levelDump = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--frame-features-exact=", 23) == 0) {
                FrameDump::exact = std::atoi(eq + 1) != 0;
                continue;
            }
            if (std::strncmp(a, "--acf-trace=", 12) == 0) {
                g_acfTrace = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--signals-trace=", 16) == 0) {
                g_signalsTrace = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--s3-dump=", 10) == 0) {
                g_s3Dump = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--snare-dump=", 13) == 0) {
                g_snareDump = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--vote-dump=", 12) == 0) {
                g_voteDump = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--s3-events=", 12) == 0) {
                g_s3Events = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--s3-couple-dump=", 17) == 0) {
                g_s3CoupleDump = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--s3-couple-from=", 17) == 0) {
                g_s3CoupleFrom = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--snare-full-dump=", 18) == 0) {
                g_snareFullDump = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--snare-restarts=", 17) == 0) {
                g_snareRestarts = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--pl-record=", 12) == 0) {
                g_plRecord = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--pl-shadow=", 12) == 0) {
                g_plShadow = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--pl-mem-dump=", 14) == 0) {
                g_plMemDump = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--pl-gate-dump=", 15) == 0) {
                g_plGateDump = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--long-cycle=", 13) == 0) {
                const char* v = eq + 1;
                g_longCycle = std::strcmp(v, "off") == 0 ? 0 : (std::strcmp(v, "on") == 0 ? 1 : -2);
                if (g_longCycle < 0) return usage();
                continue;
            }
            if (std::strncmp(a, "--pl-share=", 11) == 0) {
                const char* v = eq + 1;
                g_plShare = std::strcmp(v, "off") == 0 ? 0 : (std::strcmp(v, "on") == 0 ? 1 : -2);
                if (g_plShare < 0) return usage();
                continue;
            }
            if (std::strncmp(a, "--pl-fill=", 10) == 0) {
                const char* v = eq + 1;
                g_plFill = std::strcmp(v, "off") == 0 ? 0 : (std::strcmp(v, "on") == 0 ? 1 : -2);
                if (g_plFill < 0) return usage();
                continue;
            }
            if (std::strncmp(a, "--bar-cycle=", 12) == 0) {
                const char* v = eq + 1;
                g_barCycle = std::strcmp(v, "off") == 0 ? 0 : (std::strcmp(v, "on") == 0 ? 1 : -2);
                if (g_barCycle < 0) return usage();
                continue;
            }
            if (std::strncmp(a, "--bar-dump=", 11) == 0) {
                g_barDump = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--pl-q-gate=", 12) == 0) {
                static const char* const names[PatternLockSignal::QG_GATES] = {"q", "rep", "peak", "q_or_rate",
                                                                               "q_and_rate"};
                g_plQGate = -1;
                for (int k = 0; k < PatternLockSignal::QG_GATES; k++)
                    if (std::strcmp(eq + 1, names[k]) == 0) g_plQGate = k;
                if (g_plQGate < 0) return usage();
                continue;
            }
            if (std::strncmp(a, "--pl-dump=", 10) == 0) {
                g_plDump = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--verifier-dump=", 16) == 0) {
                g_verifierDump = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--s5-dump=", 10) == 0) {
                g_s5Dump = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--pl-variant=", 13) == 0) {
                static const char* const names[PatternLockSignal::VARIANTS] = {"K", "K_freeze", "K_hold", "K_snare",
                                                                                "K_soft", "K_gate", "K_mem", "K_q"};
                g_plVariant = -1;
                for (int k = 0; k < PatternLockSignal::VARIANTS; k++)
                    if (std::strcmp(eq + 1, names[k]) == 0) g_plVariant = k;
                if (g_plVariant < 0) return usage();
                continue;
            }
            if (std::strncmp(a, "--pattern-dump=", 15) == 0) {
                g_patternDump = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--rhythm-oracle=", 16) == 0) {
                g_rhythmOracle = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--rhythm-oracle-sources=", 24) == 0) {
                g_rhythmOracleSources = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--rhythm-oracle-dump=", 21) == 0) {
                g_rhythmOracleDump = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--phase-trace=", 14) == 0) {
                g_phaseTrace = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--tatum-dump=", 13) == 0) {
                g_tatumDump = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--tatum-decisions=", 18) == 0) {
                g_tatumDecisions = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--pumping-dump=", 15) == 0) {
                g_pumpDump = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--pump-band=", 12) == 0) {
                if (std::strcmp(eq + 1, "low") == 0) Pumping::hostLo = 0, Pumping::hostHi = 2;
                else if (std::strcmp(eq + 1, "pad") != 0) return usage();
                continue;
            }
            if (std::strncmp(a, "--tatum-filter-dump=", 20) == 0) {
                g_tatumFilterDump = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--tatum-filter=", 15) == 0) {
                g_tatumFilter = std::atoi(eq + 1);
                if (g_tatumFilter < 0 || g_tatumFilter > 3) return usage();
                continue;
            }
            if (std::strncmp(a, "--family=", 9) == 0) {
                g_family = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--family-filter-dump=", 21) == 0) {
                g_familyFilterDump = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--s1-cycle=", 11) == 0) {
                const char* v = eq + 1;
                if (!(v[0] >= '0' && v[0] < '0' + S1Cycle::MODES && v[1] == '\0')) return usage();
                g_s1Cycle = v[0] - '0';
                continue;
            }
            if (std::strncmp(a, "--slot-cache=", 13) == 0) {
                const char* v = eq + 1;
                g_slotCache = std::strcmp(v, "off") == 0       ? SlotCache::OFF
                              : std::strcmp(v, "add") == 0     ? SlotCache::ADD
                              : std::strcmp(v, "replace") == 0 ? SlotCache::REPLACE
                              : std::strcmp(v, "mem") == 0     ? SlotCache::MEM
                                                               : -1;
                if (g_slotCache < 0) return usage();
                continue;
            }
            if (std::strncmp(a, "--verifier-vote=", 16) == 0) {
                const char* v = eq + 1;
                g_verifierVote = std::strcmp(v, "off") == 0     ? VerifierVote::OFF
                                 : std::strcmp(v, "wait") == 0  ? VerifierVote::WAIT
                                 : std::strcmp(v, "early") == 0 ? VerifierVote::EARLY
                                                                : -1;
                if (g_verifierVote < 0) return usage();
                continue;
            }
            if (std::strncmp(a, "--vote-memory=", 14) == 0) {
                const char* v = eq + 1;
                g_voteMemory = std::strcmp(v, "off") == 0      ? VoteMemory::OFF
                               : std::strcmp(v, "locked") == 0 ? VoteMemory::LOCKED
                               : std::strcmp(v, "always") == 0 || std::strcmp(v, "placebo") == 0 ? VoteMemory::ALWAYS
                                                                                                  : -1;
                if (g_voteMemory < 0) return usage();
                if (std::strcmp(v, "placebo") == 0) VoteMemory::barScale() = 0.382f;   // plan 5.3g's PLACEBO row
                continue;
            }
            if (std::strncmp(a, "--bias-q=", 9) == 0) {
                const char* v = eq + 1;
                g_biasQ = std::strcmp(v, "off") == 0   ? PatternBias::OFF
                          : std::strcmp(v, "q") == 0   ? PatternBias::Q
                          : std::strcmp(v, "qpb") == 0 ? PatternBias::Q_PB
                                                       : -1;
                if (g_biasQ < 0) return usage();
                continue;
            }
            if (std::strncmp(a, "--phase-s5=", 11) == 0) {
                const char* v = eq + 1;
                g_phaseS5 = std::strcmp(v, "off") == 0      ? PhaseS5::OFF
                            : std::strcmp(v, "on") == 0     ? PhaseS5::ON
                            : std::strcmp(v, "events") == 0 ? PhaseS5::EVENTS
                                                            : -1;
                if (g_phaseS5 < 0) return usage();
                continue;
            }
            if (std::strncmp(a, "--tatum-period=", 15) == 0) {
                const char* v = eq + 1;
                g_tatumPeriod = std::strcmp(v, "off") == 0      ? TatumPeriod::OFF
                                : std::strcmp(v, "beat") == 0   ? TatumPeriod::BEAT
                                : std::strcmp(v, "period") == 0 ? TatumPeriod::PERIOD
                                                                : -1;
                if (g_tatumPeriod < 0) return usage();
                continue;
            }
            if (std::strncmp(a, "--tatum-period-dump=", 20) == 0) {
                g_tatumPeriodDump = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--phase-s5-dump=", 16) == 0) {
                g_phaseS5Dump = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--slot-dump=", 12) == 0) {
                g_slotDump = eq + 1;
                continue;
            }
            if (std::strncmp(a, "--family-filter=", 16) == 0) {
                g_familyFilter = std::atoi(eq + 1);
                g_familyFilterGiven = true;
                if (g_familyFilter < 0 || g_familyFilter > 2) return usage();
                continue;
            }
            if (std::strncmp(a, "--pl-mem-bias=", 14) == 0) {
                // the chips' setting: an integer 0..MEM_BIAS_MAX, anything else refused
                char* end = nullptr;
                const long b = std::strtol(eq + 1, &end, 10);
                if (end == eq + 1 || *end != '\0' || b < 0 || b > PatternLockSignal::MEM_BIAS_MAX) return usage();
                g_plMemBias = static_cast<int>(b);
                continue;
            }
            char* vEnd = nullptr;
            const double v = std::strtod(eq + 1, &vEnd);
            if (vEnd == eq + 1 || *vEnd != '\0') return usage();
            if (std::strncmp(a, "--nn-cost-us=", 13) == 0) g_nnCostUs = v;
            else if (std::strncmp(a, "--frame-cost-us=", 16) == 0) g_frameCostUs = v;
            else if (std::strncmp(a, "--render-cost-us=", 17) == 0) g_renderCostUs = v;
            else if (std::strncmp(a, "--onset-pattern-bias=", 21) == 0) g_onsetPatternBias = v;
            else if (std::strncmp(a, "--plp-fold-integer=", 19) == 0) g_plpFoldInteger = v;
            else if (std::strncmp(a, "--no-phase-prior=", 17) == 0) g_noPhasePrior = v;
            else if (std::strncmp(a, "--no-rhythm-signals=", 20) == 0) g_noRhythmSignals = v;
            else if (std::strncmp(a, "--no-kick-evidence=", 19) == 0) g_noKickEvidence = v;
            else if (std::strncmp(a, "--no-kick-gate=", 15) == 0) g_noKickGate = v;
            else if (std::strncmp(a, "--no-snare=", 11) == 0) g_noSnare = v;
            else if (std::strncmp(a, "--pl-lock-off=", 14) == 0) g_plLockOff = v;
            else if (std::strncmp(a, "--pl-mem-templates=", 19) == 0) g_plMemTemplates = v;
            else if (std::strncmp(a, "--slot-clear-on-switch=", 23) == 0) g_slotClear = v;
            else if (std::strncmp(a, "--beat-gate-trust=", 18) == 0) g_beatGateTrust = v;
            else if (std::strncmp(a, "--onset-max-frames=", 19) == 0) g_onsetMaxFrames = v;
            else if (std::strncmp(a, "--onset-min-gap=", 16) == 0) g_onsetMinGap = v;
            else if (std::strncmp(a, "--flux-avg-frames=", 18) == 0) g_fluxAvgFrames = v;
            else if (std::strncmp(a, "--flux-lambda=", 14) == 0) g_fluxLambda = v;
            else if (std::strncmp(a, "--flux-peak=", 12) == 0) g_fluxPeak = v;
            else return usage();
        } else {
            pos.push_back(rawArgv[i]);
        }
    }
    const int argc = static_cast<int>(pos.size());
    char** argv = pos.data();
    const bool costModel = g_nnCostUs > 0 || g_frameCostUs > 0 || g_renderCostUs > 0;
    if (argc < 3) return usage();
    double loopFps = argc > 3 ? std::atof(argv[3]) : 60.0;
    double jitter = argc > 4 ? std::atof(argv[4]) : 0.25;
    unsigned seed = argc > 5 ? static_cast<unsigned>(std::atoi(argv[5])) : 1u;
    if (loopFps <= 0) return usage();

    FILE* f = std::fopen(argv[1], "rb");
    if (!f) { std::perror(argv[1]); return 1; }
    std::vector<int16_t> pcm;
    int16_t buf[4096];
    size_t n;
    while ((n = std::fread(buf, 2, 4096, f)) > 0) pcm.insert(pcm.end(), buf, buf + n);
    std::fclose(f);
    if (pcm.size() < static_cast<size_t>(SAMPLE_RATE)) {
        std::fprintf(stderr, "input too short (%zu samples)\n", pcm.size());
        return 1;
    }

    FILE* out = std::fopen(argv[2], "w");
    if (!out) { std::perror(argv[2]); return 1; }
    std::fprintf(out, "t_ms,phase,plp_pulse,pulse,onset,beat_count,bpm,period_f,rhythm,frames,level,energy,"
                      "plp_conf,plp_value,act,periodicity,acf_peak,reliability,nn_agree,"
                      "source,slot,accent_phase,pattern_len,plp_phase,"
                      "lock_period,lock_support,agree,agree_lock,rep_pred,rep_n,peakiness,beat_trust,beat_gate,"
                      "kick_conf_share,kick_p_db,snare_decided,snare_events,snare_p,"
                      "slot_resets,pl_lock,pl_hits,pl_n,pl_next,pl_nmask,sync,sync_dph,ver_p,tatum,tatum_ok,agree_t,duck,pump,onsets\n");

    HostTime time;
    HostPdm pdm;
    pdm.pcm = &pcm;
    AudioTracker tracker(pdm, time);
    tracker.begin(SAMPLE_RATE);
    // Any firmware assert after begin() is a real failure: the firmware's
    // fallbacks keep outputs finite, so without this check a tripped
    // BLINKY_ASSERT would pass silently.
    const uint16_t assertsAfterBegin = BlinkyAssert::failCount;
    // Optional tuning overrides; "-" keeps the firmware default for that slot.
    auto given = [&](int i) { return argc > i && std::strcmp(argv[i], "-") != 0; };
    if (given(6)) tracker.plpPhaseGain = static_cast<float>(std::atof(argv[6]));
    if (given(7)) tracker.tempoPriorWidth = static_cast<float>(std::atof(argv[7]));
    if (given(8)) tracker.syncopatedCandidateScale = static_cast<float>(std::atof(argv[8]));
    if (given(9)) tracker.pulseOnsetFloor = static_cast<float>(std::atof(argv[9]));
    if (given(10)) tracker.fluxPeakWeight = static_cast<float>(std::atof(argv[10]));
    if (argc > 11) {
        std::fprintf(stderr, "slots 11-12 (pulseMinLevel, pulseThresholdMult) were removed with the online picker (#280)\n");
        return 2;
    }
    if (g_onsetPatternBias >= 0) tracker.onsetPatternBias = static_cast<float>(g_onsetPatternBias);
    if (g_verifierVote >= 0) tracker.verifierVote = static_cast<uint8_t>(g_verifierVote);
    if (g_voteMemory >= 0) tracker.voteMemory = static_cast<uint8_t>(g_voteMemory);
    VoteCheck::tracker = &tracker;
    VerifierVote::hook() = VoteCheck::hook;
    if (g_plpFoldInteger > 0) tracker.plpFoldFractional = false;
    if (g_noPhasePrior > 0) tracker.plpPhasePrior = false;
    if (g_noRhythmSignals > 0) tracker.rhythmSignalsEnabled = false;
    // the vote's effective mode: without the rhythm signals there is no score, and the vote passes every pick (OFF)
    VoteCheck::mode = tracker.rhythmSignalsEnabled ? tracker.verifierVote : static_cast<uint8_t>(VerifierVote::OFF);
    if (g_beatGateTrust > 0) tracker.beatGateTrust = true;
    if (g_noKickEvidence > 0) tracker.setKickEvidenceForTest(false);
    if (g_noKickGate > 0) tracker.setKickGateForTest(false);
    if (g_noSnare > 0) tracker.setSnareForTest(false);
    if (g_plVariant >= 0) tracker.patternLockVariant = static_cast<uint8_t>(g_plVariant);
    if (g_plLockOff > 0) tracker.setPatternLockOffForTest(static_cast<int>(g_plLockOff));
    if (g_plMemBias >= 0) tracker.patternLockMemBias = static_cast<uint8_t>(g_plMemBias);
    if (g_plMemTemplates > 0) PatternLockSignal::memTemplates() = true;
    if (g_plQGate >= 0) PatternLockSignal::qGate() = static_cast<PatternLockSignal::QGate>(g_plQGate);
    if (g_longCycle >= 0) tracker.longCycle = g_longCycle == 1;
    if (g_plShare >= 0) tracker.patternLockShare = g_plShare == 1;
    if (g_plFill >= 0) tracker.patternLockFill = g_plFill == 1;
    if (g_barCycle >= 0) tracker.barCycle = g_barCycle == 1;
    if (g_snareDump) {
        SnareDump::out = std::fopen(g_snareDump, "w");
        if (!SnareDump::out) {
            std::fprintf(stderr, "cannot open %s\n", g_snareDump);
            return 2;
        }
        SnareDump::header(SnareDump::out);
        SnareDump::tracker = &tracker;   // the decision's frame (dframe)
        SnareScore::decideHook = [](const SnareScore& sc) { SnareDump::write(SnareDump::out, sc); };
    }
    if (g_snareFullDump) {
        SnareDump::fullOut = std::fopen(g_snareFullDump, "w");
        if (!SnareDump::fullOut) {
            std::fprintf(stderr, "cannot open %s\n", g_snareFullDump);
            return 2;
        }
        SnareDump::header(SnareDump::fullOut);
        SnareDump::tracker = &tracker;
        SnareScoreT<SnareCfgS3>::decideHook = [](const SnareScoreT<SnareCfgS3>& sc) {
            SnareDump::write(SnareDump::fullOut, sc);
        };
    }
    if (g_snareRestarts) {
        SnareDump::restartsOut = std::fopen(g_snareRestarts, "w");
        if (!SnareDump::restartsOut) {
            std::fprintf(stderr, "cannot open %s\n", g_snareRestarts);
            return 2;
        }
        std::fprintf(SnareDump::restartsOut, "frame\n");
    }
    SnareDump::tracker = &tracker;
    RhythmSignals::newTrackHook = SnareDump::newTrack;
    if (g_s3Events) {
        if (std::strcmp(g_s3Events, "kicks") == 0) RhythmSignals::s3Events = RhythmSignals::S3_KICKS;
        else if (std::strcmp(g_s3Events, "high") == 0) RhythmSignals::s3Events = RhythmSignals::S3_HIGH;
        else if (std::strcmp(g_s3Events, "snare") == 0) RhythmSignals::s3Events = RhythmSignals::S3_SNARE;
        else {
            std::fprintf(stderr, "--s3-events: kicks, high or snare, not %s\n", g_s3Events);
            return 2;
        }
        if (RhythmSignals::s3Events != RhythmSignals::S3_KICKS && !(g_noKickGate > 0)) {
            std::fprintf(stderr, "--s3-events=%s needs --no-kick-gate=1: the kick gate's evidence is the kick events'\n",
                         g_s3Events);
            return 2;
        }
        if (RhythmSignals::s3Events == RhythmSignals::S3_SNARE && g_noSnare > 0) {
            std::fprintf(stderr, "--s3-events=snare needs the snare score (not --no-snare=1)\n");
            return 2;
        }
    }
    if (g_s3CoupleDump && g_s3CoupleFrom) {
        std::fprintf(stderr, "--s3-couple-dump and --s3-couple-from: one run records, another replays\n");
        return 2;
    }
    if (g_s3CoupleDump) {
        S3Couple::out = std::fopen(g_s3CoupleDump, "w");
        if (!S3Couple::out) {
            std::fprintf(stderr, "cannot open %s\n", g_s3CoupleDump);
            return 2;
        }
        SnareDump::coupleOut = S3Couple::out;
        RhythmSignals::reopenHook = S3Couple::record;
    }
    if (g_s3CoupleFrom) {
        if (!S3Couple::load(g_s3CoupleFrom)) {
            std::fprintf(stderr, "cannot read %s\n", g_s3CoupleFrom);
            return 2;
        }
        RhythmSignals::reopenHook = S3Couple::replay;
        RhythmSignals::restartReplay = S3Couple::restart;
    }
    if (g_voteDump) {
        if (!g_signalsTrace) {
            std::fprintf(stderr, "--vote-dump needs --signals-trace (it is written beside the trace's decisions)\n");
            return 2;
        }
        SignalsTrace::voteOut = std::fopen(g_voteDump, "w");
        if (!SignalsTrace::voteOut) {
            std::fprintf(stderr, "cannot open %s\n", g_voteDump);
            return 2;
        }
        std::fprintf(SignalsTrace::voteOut, "frame,evidence,vote\n");
    }
    if (g_signalsTrace) {
        SignalsTrace::out = std::fopen(g_signalsTrace, "w");
        if (!SignalsTrace::out) {
            std::fprintf(stderr, "cannot open %s\n", g_signalsTrace);
            return 2;
        }
    }
    if (g_s3Dump) {
        SignalsTrace::s3Out = std::fopen(g_s3Dump, "w");
        if (!SignalsTrace::s3Out) {
            std::fprintf(stderr, "cannot open %s\n", g_s3Dump);
            return 2;
        }
    }
    if (g_plDump) {
        SignalsTrace::plOut = std::fopen(g_plDump, "w");
        if (!SignalsTrace::plOut) {
            std::fprintf(stderr, "cannot open %s\n", g_plDump);
            return 2;
        }
    }
    if (g_plMemDump) {
        SignalsTrace::plMemOut = std::fopen(g_plMemDump, "w");
        if (!SignalsTrace::plMemOut) {
            std::fprintf(stderr, "cannot open %s\n", g_plMemDump);
            return 2;
        }
        PatternLockSignal::memReadingHook() = SignalsTrace::onMemReading;
    }
    if (g_barDump) {
        SignalsTrace::barOut = std::fopen(g_barDump, "w");
        if (!SignalsTrace::barOut) {
            std::fprintf(stderr, "cannot open %s\n", g_barDump);
            return 2;
        }
        PatternLockSignal::barScoreHook() = SignalsTrace::onBarScore;
    }
    if (g_plGateDump) {
        SignalsTrace::plGateOut = std::fopen(g_plGateDump, "w");
        if (!SignalsTrace::plGateOut) {
            std::fprintf(stderr, "cannot open %s\n", g_plGateDump);
            return 2;
        }
    }
    if (g_plRecord) {
        SignalsTrace::plRecOut = std::fopen(g_plRecord, "w");
        if (!SignalsTrace::plRecOut) {
            std::fprintf(stderr, "cannot open %s\n", g_plRecord);
            return 2;
        }
    }
    // the shadow record (plan Part C): the chips' plshadow, with the harness's own two-slot store
    static PatternLockSignal::Shadow shadowStore[2] = {};
    if (g_plShadow) {
        SignalsTrace::plShadowOut = std::fopen(g_plShadow, "w");
        if (!SignalsTrace::plShadowOut) {
            std::fprintf(stderr, "cannot open %s\n", g_plShadow);
            return 2;
        }
        SignalsTrace::plShadow = shadowStore;
        tracker.setPlShadowStore(shadowStore);
        tracker.patternLockShadow = true;
    }
    if (g_verifierDump) {
        g_verifierOut = std::fopen(g_verifierDump, "w");
        if (!g_verifierOut) {
            std::fprintf(stderr, "cannot open %s\n", g_verifierDump);
            return 2;
        }
        std::fprintf(g_verifierOut, "frame,status,phit\n");
    }
    // every settled pick: the dump (when asked for) and 4e's invariants (VoteCheck, any mode)
    RhythmSignals::verifyHook = [](uint32_t f, RhythmSignals::VerifyStatus st, float p) {
        if (g_verifierOut)
            std::fprintf(g_verifierOut, "%u,%d,%.9g\n", static_cast<unsigned>(f), static_cast<int>(st),
                         static_cast<double>(p));
        VoteCheck::onVerify(f, st, p);
    };
    if (g_tatumDump) {
        SignalsTrace::tatumOut = std::fopen(g_tatumDump, "w");
        if (!SignalsTrace::tatumOut) {
            std::fprintf(stderr, "cannot open %s\n", g_tatumDump);
            return 2;
        }
        std::fprintf(SignalsTrace::tatumOut, "sframe,tau\n");
    }
    if (g_pumpDump) {
        SignalsTrace::pumpOut = std::fopen(g_pumpDump, "w");
        if (!SignalsTrace::pumpOut) {
            std::fprintf(stderr, "cannot open %s\n", g_pumpDump);
            return 2;
        }
        std::fprintf(SignalsTrace::pumpOut, "frame,decided,scored,duck,rejected,in_force\n");
    }
    if (g_tatumDecisions) {
        SignalsTrace::tatumDecOut = std::fopen(g_tatumDecisions, "w");
        if (!SignalsTrace::tatumDecOut) {
            std::fprintf(stderr, "cannot open %s\n", g_tatumDecisions);
            return 2;
        }
        std::fprintf(SignalsTrace::tatumDecOut, "frame,g,tau,tatum_ok,agree,agree_t\n");
    }
    if (g_s5Dump) {
        SignalsTrace::s5Out = std::fopen(g_s5Dump, "w");
        if (!SignalsTrace::s5Out) {
            std::fprintf(stderr, "cannot open %s\n", g_s5Dump);
            return 2;
        }
    }
    // Always: the pattern lock signal's invariants are checked at every cycle call (plDump).
    tracker.setSignalsTraceHook(SignalsTrace::hook, nullptr);
    if (g_onsetMaxFrames >= 0) tracker.onsetMaxFrames = static_cast<uint8_t>(g_onsetMaxFrames);
    if (g_onsetMinGap >= 0) tracker.onsetMinGapFrames = static_cast<uint8_t>(g_onsetMinGap);
    if (g_fluxAvgFrames >= 0) tracker.fluxAverageFrames = static_cast<uint8_t>(g_fluxAvgFrames);
    if (g_fluxLambda >= 0) tracker.getSpectral().superFluxLambda = static_cast<float>(g_fluxLambda);
    if (g_fluxPeak >= 0) tracker.fluxPeakWeight = static_cast<float>(g_fluxPeak);
    if (g_onsetDetector && !tracker.selectOnsetDetector(g_onsetDetector)) {
        std::fprintf(stderr, "unknown or unavailable onset detector: %s\n", g_onsetDetector);
        return 2;
    }
    if (g_frameFeatures) {
        FrameDump::out = std::fopen(g_frameFeatures, "w");
        if (!FrameDump::out) {
            std::fprintf(stderr, "cannot open %s\n", g_frameFeatures);
            return 2;
        }
        std::fprintf(FrameDump::out, "t,pulse,act,superflux,flux,bassflux,rawflux,flat,crest,cent,roll,hfc");
        for (int b = 0; b < FrameDump::NB; b++) std::fprintf(FrameDump::out, ",e%d,f%d", b, b);
        std::fprintf(FrameDump::out, ",highflux");
        for (int b = 0; b < FrameDump::NB; b++) std::fprintf(FrameDump::out, ",r%d", b);
        std::fprintf(FrameDump::out, ",upulse,sframe");
        std::fputc('\n', FrameDump::out);
        FrameDump::tracker = &tracker;
    }
    if (g_phaseTrace) {
        PhaseTrace::out = std::fopen(g_phaseTrace, "w");
        if (!PhaseTrace::out) {
            std::fprintf(stderr, "cannot open %s\n", g_phaseTrace);
            return 2;
        }
        PhaseTrace::tracker = &tracker;
        tracker.setPhaseTraceHook(PhaseTrace::hook, nullptr);
    }
    if (g_levelDump) {
        LevelDump::out = std::fopen(g_levelDump, "w");
        if (!LevelDump::out) {
            std::fprintf(stderr, "cannot open %s\n", g_levelDump);
            return 2;
        }
        std::fprintf(LevelDump::out, "sframe,end_sample,loop,level,mic_level,valley,peak\n");
        LevelDump::tracker = &tracker;
    }
    tracker.setFrameHook(harnessFrameHook, nullptr);   // every run: 4e's frame check (VoteCheck::frame)

    if (g_acfTrace) {
        AcfTraceDump::out = std::fopen(g_acfTrace, "w");
        if (!AcfTraceDump::out) {
            std::fprintf(stderr, "cannot open %s\n", g_acfTrace);
            return 2;
        }
        std::fprintf(AcfTraceDump::out, "snap_frame,apply_frame,new_valid,ref_valid,new_period,ref_period,"
                     "new_mult,ref_mult,new_src,ref_src,new_period_f,ref_period_f,new_accent,ref_accent,"
                     "new_phase,ref_phase,new_strength,ref_strength,src0_lag,src0_r,src1_lag,src1_r,src2_lag,src2_r,"
                     "src0_lag2,src0_r2,src1_lag2,src1_r2,src2_lag2,src2_r2,"
                     "src0_lag_grid,src1_lag_grid,src2_lag_grid,src0_rtol,src1_rtol,src2_rtol\n");
        AcfTraceDump::tracker = &tracker;
        tracker.setAcfTraceHook(AcfTraceDump::hook, nullptr);
    }

    if (g_rhythmOracle) {
        FILE* f = std::fopen(g_rhythmOracle, "r");
        if (!f) {
            std::fprintf(stderr, "cannot open %s\n", g_rhythmOracle);
            return 2;
        }
        double ts;
        while (std::fscanf(f, "%lf", &ts) == 1) {
            if (ts < 0) continue;
            // The nearest frame end (half up), not the frame holding ts: the oracle's times are kick + the
            // median kick -> bass-flux-peak-frame-END delay, which sits about half a frame above the peak's
            // own latency, so ceil put about half the pulses one frame late (fixed 2026-12-04).
            const size_t fr = static_cast<size_t>(std::floor(ts * SAMPLE_RATE / 256.0 + 0.5));
            if (RhythmOracle::byFrame.size() < fr + 2) RhythmOracle::byFrame.resize(fr + 2, 0.0f);
            RhythmOracle::byFrame[fr] = 1.0f;
            if (RhythmOracle::byFrame[fr + 1] < 0.5f) RhythmOracle::byFrame[fr + 1] = 0.5f;
        }
        std::fclose(f);
        for (const char* c = g_rhythmOracleSources; *c; c++) {
            if (*c >= '0' && *c <= '2') RhythmOracle::sources[*c - '0'] = true;
        }
        for (int i = 2; i >= 0; i--) {
            if (RhythmOracle::sources[i]) RhythmOracle::firstSource = i;
        }
        if (g_rhythmOracleDump) {
            RhythmOracle::dump = std::fopen(g_rhythmOracleDump, "w");
            if (!RhythmOracle::dump) {
                std::fprintf(stderr, "cannot open %s\n", g_rhythmOracleDump);
                return 2;
            }
        }
        RhythmOracle::tracker = &tracker;
        tracker.setRhythmOverrideHook(RhythmOracle::hook, nullptr);
    }

    if (g_tatumFilterDump && g_tatumFilter < 0) {
        std::fprintf(stderr, "--tatum-filter-dump needs --tatum-filter\n");
        return 2;
    }
    if (g_tatumFilter >= 0) {
        if (g_tatumFilterDump) {
            TatumFilter::dump = std::fopen(g_tatumFilterDump, "w");
            if (!TatumFilter::dump) {
                std::fprintf(stderr, "cannot open %s\n", g_tatumFilterDump);
                return 2;
            }
            std::fprintf(TatumFilter::dump, "sframe,tau,mode,action,i,period,mult,derived,keep\n");
        }
        TatumFilter::tracker = &tracker;
        tracker.setCandidateFilterHook(TatumFilter::hook, nullptr);
    }
    if (g_s1Cycle >= 0 && (g_family || g_familyFilterGiven || g_familyFilterDump || g_tatumFilter >= 0)) {
        std::fprintf(stderr, "--s1-cycle is not with --family, --family-filter or --tatum-filter: they filter the "
                             "candidates before S1 reads the decision (plan 5.3c)\n");
        return 2;
    }
    if (g_s1Cycle > 0) S1Cycle::mode() = static_cast<S1Cycle::Mode>(g_s1Cycle);
    if (g_tatumPeriodDump && g_tatumPeriod < 0) {
        std::fprintf(stderr, "--tatum-period-dump needs --tatum-period\n");
        return 2;
    }
    if (g_tatumPeriod >= 0) {
        if (g_family || g_familyFilterGiven || g_familyFilterDump || g_tatumFilter >= 0) {
            std::fprintf(stderr, "--tatum-period is not with --family, --family-filter or --tatum-filter: they drop "
                                 "candidates before pass 2 (plan 5.3h)\n");
            return 2;
        }
        if (g_tatumPeriodDump) {
            TatumPeriodCheck::dump = std::fopen(g_tatumPeriodDump, "w");
            if (!TatumPeriodCheck::dump) {
                std::fprintf(stderr, "cannot open %s\n", g_tatumPeriodDump);
                return 2;
            }
            std::fprintf(TatumPeriodCheck::dump, "sframe,action,tau,unfiltered,h2,in_force\n");
        }
        tracker.tatumPeriod = static_cast<uint8_t>(g_tatumPeriod);
        TatumPeriodCheck::tracker = &tracker;
        tracker.setCandidateFilterHook(TatumPeriodCheck::snapshot, nullptr);
        tracker.setTatumPeriodHook(TatumPeriodCheck::hook, nullptr);
    }
    if (g_biasQ > 0) PatternBias::mode() = static_cast<PatternBias::Mode>(g_biasQ);
    PatternBias::hook = BiasCheck::hook;
    if (g_phaseS5 > 0) PhaseS5::mode() = static_cast<PhaseS5::Mode>(g_phaseS5);
    if (g_phaseS5Dump) {
        PhaseCheck::dump = std::fopen(g_phaseS5Dump, "w");
        if (!PhaseCheck::dump) {
            std::fprintf(stderr, "cannot open %s\n", g_phaseS5Dump);
            return 2;
        }
    }
    PhaseCheck::tracker = &tracker;
    PhaseS5::hook() = PhaseCheck::hook;
    if (g_slotClear > 0 && g_slotCache <= SlotCache::OFF) {
        std::fprintf(stderr, "--slot-clear-on-switch needs --slot-cache=add|replace|mem (plan 5.3d)\n");
        return 2;
    }
    if (g_slotCache == SlotCache::MEM && g_plMemDump) {
        std::fprintf(stderr, "--slot-cache=mem is not with --pl-mem-dump: its lines hold F, S3 and T only (plan 5.3d)\n");
        return 2;
    }
    if (g_slotCache > 0) SlotCache::mode() = static_cast<SlotCache::Mode>(g_slotCache);
    if (g_slotClear > 0) SlotCache::clearOnSwitch() = true;
    SlotCache::compareHook = SignalsTrace::onSlotCompare;
    if (g_slotDump) {
        SignalsTrace::slotOut = std::fopen(g_slotDump, "w");
        if (!SignalsTrace::slotOut) {
            std::fprintf(stderr, "cannot open %s\n", g_slotDump);
            return 2;
        }
    }
    if (g_familyFilter && !g_family) {
        std::fprintf(stderr, "--family-filter needs --family\n");
        return 2;
    }
    if (g_family && g_tatumFilter >= 0) {
        std::fprintf(stderr, "--family and --tatum-filter share the one filter hook: give one\n");
        return 2;
    }
    if (g_family) {
        FILE* f = std::fopen(g_family, "r");
        if (!f) {
            std::fprintf(stderr, "cannot open %s\n", g_family);
            return 2;
        }
        unsigned sf;
        float P;
        while (std::fscanf(f, "%u,%f", &sf, &P) == 2) {
            if (!(P >= 0.0f)) {
                std::fprintf(stderr, "--family: bad period %g at frame %u\n", static_cast<double>(P), sf);
                return 2;
            }
            if (PeriodFamily::bySframe.size() <= sf) PeriodFamily::bySframe.resize(sf + 1, 0.0f);
            PeriodFamily::bySframe[sf] = P;
        }
        if (!std::feof(f)) {
            std::fprintf(stderr, "--family: unreadable line in %s\n", g_family);
            return 2;
        }
        std::fclose(f);
        if (g_familyFilterDump) {
            PeriodFamily::dump = std::fopen(g_familyFilterDump, "w");
            if (!PeriodFamily::dump) {
                std::fprintf(stderr, "cannot open %s\n", g_familyFilterDump);
                return 2;
            }
            std::fprintf(PeriodFamily::dump, "sframe,tau,mode,action,i,period,mult,derived,keep\n");
        }
        tracker.setCandidateFilterHook(PeriodFamily::hook, nullptr);
    }

    FILE* patternOut = nullptr;
    if (g_patternDump) {
        patternOut = std::fopen(g_patternDump, "w");
        if (!patternOut) {
            std::fprintf(stderr, "cannot open %s\n", g_patternDump);
            return 2;
        }
    }
    float prevPhase = 0.0f;

    std::mt19937 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    const double meanPeriodUs = 1e6 / loopFps;
    uint64_t lastUs = 0;
    g_time = &time;
    g_pdm = &pdm;
    g_nextBlockUs = static_cast<uint64_t>(PDM_BLOCK * 1e6 / SAMPLE_RATE);
    if (costModel) HostCost::onWork = onWork;
    uint32_t prevFrames = 0;
    uint64_t loops = 0;

    // Until EOF and an empty mic ring (the break below): under the cost model a hook inside the last update() can
    // deliver the final blocks and hit EOF, so the loop header can't stop on g_more alone.
    for (;;) {
        double p = costModel ? g_renderCostUs * (1.0 + jitter * nd(rng))
                             : meanPeriodUs * (1.0 + jitter * nd(rng));
        if (p < 1000.0) p = 1000.0;  // vTaskDelay(1) floor
        time.us += static_cast<uint64_t>(p);
        // PDM DMA completes on its own clock regardless of the loop.
        deliverDueBlocks();
        // At EOF, stop only once the mic ring is drained: the call that hit EOF (or a cost hook inside the last
        // update) may have delivered the final blocks, which one more update() still consumes.
        if (!g_more && tracker.getMicForTuning().getPendingSamples() == 0) break;
        loops++;
        LevelDump::loop = loops;
        float dt = static_cast<float>((time.us - lastUs) * 1e-6);
        lastUs = time.us;
        if (dt < 0.001f) dt = 0.001f;
        if (dt > 0.1f) dt = 0.1f;   // same clamp as the firmware loop
        const AudioControl& c = tracker.update(dt);
        const RhythmSignals& rs = tracker.getRhythmSignals();
        const auto rsv = [](bool have, float x) { return have ? static_cast<double>(x) : NAN; };
        const PatternLockSignal& pl = rs.patternLock();
        float next = 0.0f;
        const bool haveNext = pl.nextHit(tracker.getSignalFrame(), next);
        if (haveNext && !(next >= 0.0f && next <= 3.0f * pl.cyclePeriod() + 1.0f)) {
            std::fprintf(stderr, "pattern lock invariant: next hit %g frames ahead, period %g\n", next,
                         pl.cyclePeriod());
            g_plViolations++;
        }
        uint32_t frames = tracker.getSpectral().getFrameCount();
        std::fprintf(out, "%.3f,%.5f,%.4f,%.4f,%.4f,%u,%.2f,%.3f,%.4f,%u,%.4f,%.4f,%.4f,%.4f,%.4f,"
                          "%.4f,%.4f,%.4f,%.4f,%d,%d,%.4f,%d,%.5f,%.3f,%.4f,%.4f,%.4f,%.4f,%.3f,%.4f,%.4f,%.4f,"
                          "%.4f,%.4f,%u,%u,%.4f,%u,%d,%d,%d,%.3f,%d,%.5f,%.4f,%.5f,%.5f,%.0f,%.4f,%.4f,%.0f,%s\n",
                     time.us / 1000.0, c.phase, c.plpPulse, c.pulse,
                     c.onset, tracker.getBeatCount(),  // delivered (gated) onset, as generators see it
                     tracker.getCurrentBpm(), tracker.getPlpPeriodF(), c.rhythmStrength,
                     frames - prevFrames, tracker.getMicForTuning().getLevel(), c.energy,
                     // What the pattern bias read at the last frame: its confidence and the
                     // pattern at the current phase (bias = 1 + onsetPatternBias * conf * (1 - value)
                     // above conf 0.3), and the picker's activation (#340).
                     tracker.getPlpConfidence(), tracker.getPlpPulseValue(), tracker.getOnsetActivation(),
                     tracker.getPeriodicityStrength(), tracker.getAcfPeakStrength(), tracker.getPlpReliability(),
                     tracker.getPlpNNAgreement(), tracker.getPlpBestSource(),
                     tracker.getActiveSlotId(), tracker.getPlpAccentPhase(), tracker.getPlpPatternLen(),
                     tracker.getPlpPhase(),
                     rsv(rs.lockPeriod() > 0.0f, rs.lockPeriod()), rsv(rs.hasLockSupport(), rs.lockSupport()),
                     rsv(rs.hasAgree(), rs.agree()), rsv(rs.hasAgreeLock(), rs.agreeLock()),
                     rsv(rs.hasRepPred(), rs.repPred()), rsv(rs.hasRepN(), rs.repN()),
                     rsv(rs.hasPeakiness(), rs.peakiness()), c.beatTrust, c.beatGate,
                     rsv(rs.kickEvidence().hasConf(), rs.kickEvidence().conf()),
                     rsv(rs.kickEvidence().hasLast(), rs.kickEvidence().lastPDb()),
                     rs.snare().decided(), rs.snare().events(), rsv(rs.snare().hasP(), rs.snare().p()),
                     static_cast<unsigned>(tracker.getSlotResetCount()), pl.locked() ? 1 : 0, pl.hits(),
                     pl.historyLength(), rsv(haveNext, next), pl.predictedCount(),
                     rsv(rs.hasSync(), rs.sync()), rsv(rs.hasSync(), rs.syncPhaseMs()),
                     rsv(rs.hasVerify(), rs.verifyP()), rsv(rs.hasTatum(), rs.tatum()),
                     rsv(rs.hasTatumOk(), rs.tatumOk() ? 1.0f : 0.0f), rsv(rs.hasAgreeT(), rs.agreeT()),
                     rsv(rs.hasDuck(), rs.duck()), rsv(rs.hasPumping(), rs.pumping() ? 1.0f : 0.0f),
                     onsetCell(tracker).c_str());
        // A phase wrap starts a cycle: dump the pattern the tracker will predict it with.
        if (patternOut && c.phase < prevPhase - 0.5f) {
            const int len = tracker.getPlpPatternLen();
            const float* pat = tracker.getPlpPatternForTest();
            std::fprintf(patternOut, "%.3f,%.3f,%d", time.us / 1000.0, tracker.getPlpPeriodF(), len);
            for (int j = 0; j < len; j++) std::fprintf(patternOut, ",%.3f", pat[j]);
            std::fputc('\n', patternOut);
        }
        prevPhase = c.phase;
        prevFrames = frames;
    }
    closeOut(out);
    if (patternOut) closeOut(patternOut);
    if (PhaseTrace::out) closeOut(PhaseTrace::out);
    if (SignalsTrace::out) closeOut(SignalsTrace::out);
    if (SignalsTrace::s3Out) closeOut(SignalsTrace::s3Out);
    if (SignalsTrace::plOut) closeOut(SignalsTrace::plOut);
    if (SignalsTrace::plMemOut) closeOut(SignalsTrace::plMemOut);
    if (SignalsTrace::plGateOut) closeOut(SignalsTrace::plGateOut);
    if (SnareDump::out) closeOut(SnareDump::out);
    if (SnareDump::fullOut) closeOut(SnareDump::fullOut);
    if (SnareDump::restartsOut) closeOut(SnareDump::restartsOut);
    if (FrameDump::out) closeOut(FrameDump::out);
    if (SignalsTrace::plRecOut) closeOut(SignalsTrace::plRecOut);
    if (SignalsTrace::plShadowOut) closeOut(SignalsTrace::plShadowOut);
    if (LevelDump::out) closeOut(LevelDump::out);
    if (SignalsTrace::barOut) closeOut(SignalsTrace::barOut);
    if (AcfTraceDump::out) closeOut(AcfTraceDump::out);
    if (RhythmOracle::dump) closeOut(RhythmOracle::dump);
    if (TatumFilter::dump) closeOut(TatumFilter::dump);
    if (PeriodFamily::dump) closeOut(PeriodFamily::dump);
    if (costModel) {
        const double secs = time.us / 1e6;
        std::fprintf(stderr, "[COST] loops=%llu sim_s=%.1f fps=%.1f nn_per_s=%.1f nn_cpu=%.0f%%\n",
                     static_cast<unsigned long long>(loops), secs, loops / secs,
                     g_nnCount / secs, 100.0 * g_nnCount * g_nnCostUs / time.us);
    }
#ifdef BLINKY_HOST_NN
    // With the real NN linked, a model that initialized must actually have
    // inferred, and every Invoke() must have succeeded: FrameOnsetNN logs a
    // failed Invoke once and returns 0, which would otherwise pass silently.
    // This build exists to run the real model, so a model refused at begin()
    // (e.g. width mismatch, initError 5) is a hard failure too: otherwise the
    // run measures nothing.
    {
        const FrameOnsetNN& nn = tracker.getFrameOnsetNN();
        if (!nn.isReady()) {
            std::fprintf(stderr, "[HARNESS] onset NN refused at begin(): the embedded model did not "
                                 "initialize (see the [ASSERT] line on stdout)\n");
            return 5;
        }
        if (nn.isReady() && (nn.getInvokeErrors() != 0 || nn.getInferCount() == 0)) {
            std::fprintf(stderr, "[HARNESS] onset NN ready but invokeErrors=%u inferCount=%u\n",
                         static_cast<unsigned>(nn.getInvokeErrors()),
                         static_cast<unsigned>(nn.getInferCount()));
            return 4;
        }
    }
#endif
    const unsigned fired = static_cast<unsigned>(BlinkyAssert::failCount - assertsAfterBegin);
    if (fired) {
        std::fprintf(stderr, "[HARNESS] %u firmware assert(s) fired during the run (see [ASSERT] lines on stdout)\n", fired);
        return 3;
    }
    if (SignalsTrace::s5Out) closeOut(SignalsTrace::s5Out);
    if (g_verifierOut) closeOut(g_verifierOut);
    {   // the verifier's invariants: every pick settled once or still waiting, and the ring never filled
        const RhythmSignals& vr = tracker.getRhythmSignals();
        uint32_t settled = 0;
        for (int st = 0; st < 3; st++) settled += vr.verifyCount(static_cast<RhythmSignals::VerifyStatus>(st));
        if (vr.verifyOverflow() || settled + vr.verifyWaiting() != vr.verifyPicks() || vr.verifyWaiting() > 3) {
            std::fprintf(stderr, "[HARNESS] verifier invariant: picks %u settled %u waiting %u overflow %u\n",
                         vr.verifyPicks(), settled, vr.verifyWaiting(), vr.verifyOverflow());
            return 1;
        }
    }
    if (SignalsTrace::tatumOut) closeOut(SignalsTrace::tatumOut);
    if (SignalsTrace::tatumDecOut) closeOut(SignalsTrace::tatumDecOut);
    if (SignalsTrace::pumpOut) closeOut(SignalsTrace::pumpOut);
    {
        const Pumping& pm = tracker.getRhythmSignals().pumpingScore();
        if (pm.dropped() || SignalsTrace::pumpViolations) {
            std::fprintf(stderr, "[HARNESS] the pumping score lost %u event(s); %u frame(s) decided two\n",
                         pm.dropped(), SignalsTrace::pumpViolations);
            return 1;
        }
    }
    if (tracker.getRhythmSignals().tatumRejected()) {
        std::fprintf(stderr, "[HARNESS] the tatum refused %u high-flux sample(s) outside [0, 1]\n",
                     tracker.getRhythmSignals().tatumRejected());
        return 1;
    }
    if (g_s5Violations) {
        std::fprintf(stderr, "[HARNESS] %u S5 invariant violation(s)\n", g_s5Violations);
        return 1;
    }
    if (g_plViolations) {
        std::fprintf(stderr, "[HARNESS] %u pattern lock signal invariant violation(s)\n", g_plViolations);
        return 1;
    }
    if (PhaseCheck::pending) PhaseCheck::fail("the run ended with an event's phase after missing", 0, 0.0, 1.0);
    if (PhaseCheck::dump) closeOut(PhaseCheck::dump);
    if (g_phaseS5 >= 0) PhaseCheck::summary();
    if (PhaseCheck::violations) {
        std::fprintf(stderr, "[HARNESS] %u phase-s5 invariant violation(s)\n", PhaseCheck::violations);
        return 1;
    }
    VoteCheck::finish();
    if (g_verifierVote >= 0) VoteCheck::summary();
    if (VoteCheck::violations) {
        std::fprintf(stderr, "[HARNESS] %u verifier vote invariant violation(s)\n", VoteCheck::violations);
        return 1;
    }
    if (TatumPeriodCheck::dump) closeOut(TatumPeriodCheck::dump);
    if (g_tatumPeriod >= 0) TatumPeriodCheck::summary();
    if (TatumPeriodCheck::violations) {
        std::fprintf(stderr, "[HARNESS] %u tatum-period invariant violation(s)\n", TatumPeriodCheck::violations);
        return 1;
    }
    if (g_biasQ >= 0) BiasCheck::summary();
    if (BiasCheck::violations) {
        std::fprintf(stderr, "[HARNESS] %u pattern bias invariant violation(s)\n", BiasCheck::violations);
        return 1;
    }
    if (SignalsTrace::slotOut) closeOut(SignalsTrace::slotOut);
    if (SignalsTrace::slotViolations) {
        std::fprintf(stderr, "[HARNESS] %u slot cache invariant violation(s)\n", SignalsTrace::slotViolations);
        return 1;
    }
    if (S3Couple::out) closeOut(S3Couple::out);
    if (SignalsTrace::voteOut) closeOut(SignalsTrace::voteOut);
    if (g_s3CoupleFrom && (S3Couple::nextReopen != S3Couple::reopens.size() ||
                           S3Couple::nextRestart != S3Couple::restarts.size())) {
        std::fprintf(stderr, "[S3COUPLE] the run ended with replayed entries left: decisions %zu of %zu, restarts %zu of %zu\n",
                     S3Couple::nextReopen, S3Couple::reopens.size(), S3Couple::nextRestart, S3Couple::restarts.size());
        return 1;
    }
    return 0;
}
