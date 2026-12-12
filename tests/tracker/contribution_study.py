#!/usr/bin/env python3
"""The feature contribution study (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.28): every pattern predictor the harness can
produce, scored window by window with the pattern lock (plan 4.26: PL_f and PL_u at h = 1, F summed over windows, the
rot-16ths chance level), so their strengths can be tied to musical situations and compared as parts of a whole. It
makes no combination decision (owner, 2026-12-09: "a features viability is not necessarily in its absolute score, but
in the way it contributes to the whole"). Reported only: nothing here changes the chip.

Host-harness screening (owner, 2026-12-09: "the local test doesn't measure the true success of the algorithm. only the
real chip does that"): every number here comes from the host harness. The combination stage uses it to choose
candidates; the chosen combination is confirmed on the box's chips. The scoring half (score_masks) doesn't care where
the predictions came from, so chip-recorded stream fields from box runs can be scored by the same PL as another source.

The features (FEATURES, in report order; each one (start s, period s, bin mask) per cycle call on the harness clock,
moved to the label clock by its known lag, harness_lag):
  today      fold            the chip's bass-flux fold at its cycles (4g: the fractional period), ONSET_S
  evidence   sfold_kicks     the fold's rules on the chip's kick events through the kick gate, KICK_EVENT_S
             sfold_kicks_ng  the same, the kick gate off (every kick event)
             sfold_onsets    the same on the picker's un-biased candidates (full band), CANDIDATE_S
             sfold_snareD    the same on snare stage D's events, CANDIDATE_S
             sfold_pump      the same on the kick events the pumping score keeps (pumping_study's causal rule)
  memory     1x              S3's 1x from the chip's --s3-dump (the kick gate on)
             1x_ng           S3's 1x replayed on every kick event (the kick gate off)
             1x_slot         S3's 1x on the gated slot-confirmation weights (slot_confirmation, mode "gated")
             1x_pump         S3's 1x on the pumping score's causal stream (pumping_study's "ducked")
  timing     fold_pf         the fold at the phase filter's (PIPPET) shadow cycles (phase_filter_whatif)
             fold_H2         the fold at the cycles of the hi-hat grid's H2 what-if run (tatum_whatif)
             1x_H2           the chip's S3 1x in that run
             fold_int        the fold in a run folding at the integer period (--plp-fold-integer=1: 4g off)
  lock sig.  K               plan 4.27's lock signal, the chip's C++ (PatternLockSignal.h) through the harness's
             K_freeze        --pl-variant and --pl-dump: the fold's rule on the gated kick events known at each call;
             K_hold          frozen while locked; holding its mask through a one-cycle change; on the kick and snare
             K_snare         D events. The kick events' lag (as 1x)
  restored   cc_chosen       the cycle choice's pick (plan 4.24)
             ps_table        the pattern-sequence table's h = 1 prediction (plan 4.18)
             ps_chosen       the table where its own choice picks it, else S3's 1x
                             All three removed from the chip in #402: their own C++ from before it (with #362's fixes)
                             put back in a harness-only build (restored_402.patch), whose --restored-dump gives the
                             masks (tracker_harness.cpp in the patch says how they are read)
  period     fold_S1         the fold in item 8's what-if runs (period_whatif): S1's lock's family, S1 at its own
             fold_S1_exact   multiple, S2's kick+snare vote's family (the vote from the harness's --vote-dump: the
             fold_vote       chip's RhythmSignals::kickHighVote)
  snare mem. 1x_snareD       S3's 1x, the restored table and the restored cycle choice learning snare stage D's events
             ps_table_snareD (the restored build with --s3-events=snare, S3's couplings replayed from the reference run:
             cc_snareD       s3_source), CANDIDATE_S. References, scored and paired but not pooled: 1x_high,
                             ps_table_high, cc_high (the high-band events), and the unions 1x+cc_snareD, 1x+1x_snareD,
                             K+cc_snareD (union_masks, the kick events' lag as K_snare's)
  ceiling    oracle          the fold's rules on the human anchors: the input ceiling, never in a combination

A new variant is one decorated function (the plug-in contract, for the other agents' rows):

    @feature("name", lag="kick", group="...", doc="...")
    def _(ctx: Ctx) -> list[tuple[float, float, np.ndarray]]:
        ...   # one (start s, period s, bin mask) per cycle call of the run it reads, harness clock

  lag: "onset", "kick" (the kick events' measured lag) or "candidate", the clock the predictions are on. ctx gives the
  base run (ctx.run, ctx.files, ctx.s3, ctx.calls()), the chip's kick events (ctx.kick_events()), the causal views
  (ctx.view()), a cached extra harness run with other flags (ctx.variant(key, args): (run, s3 dump)), and helpers
  (fold_masks, sfold_masks, s3_masks, wrap_masks). Never labels: only "oracle" reads them (ctx.anchor_frames).

Per window (shift 0): PL_f and PL_u per feature (pattern_lock's per-window F minus its rot-16ths mean), the counts
behind them (micro sums), and the window's conditions:
  period   right / wrong      T1 >= 0.5 (phase 1's period test, confidence_study.score_track on this run)
  phase    stable / unstable  T2 > 0.2
  lock     S1 lock / none     S1 reports locked at at least half the window's cycle calls (the signals trace)
  kicks    clean / bass-heavy the chip's kick events in the window matched one to one to a human kick (+-50 ms at
                              the known lag): precision >= 0.5, or below (bass notes counted as kicks); none: undefined
  density  sparse / medium / dense   anchors per human beat in the window: < 1, 1-2, >= 2
  relock   0-8 s / 8-30 s / steady / drumless   the window's centre after the last label break's entry (the
                              re-lock condition); a window with no anchor is drumless
  4otf     yes / no           the track is four-on-the-floor (plan 4.26's label property)
  Q_compiled, Q_min, Q_min_pl   low / high (0.5)   the trust Q (plan 4.11): the chip's own (its trace), and
                              trust_study's leave-one-track-out refits on T3 and on PL (candidates)
and the track and its style (the stem's first word).

Statistics (all from the per-window counts; micro, as PL itself):
  win map       per feature and condition level: the feature's micro PL minus the fold's on the windows of that level
                both score, per track (tracks with at least MIN_WINDOWS such windows), mean over tracks, its 95%
                interval by a moving-block bootstrap of windows within each track (BLOCK windows a block, BOOT draws);
                the same per track over all windows
  correlation   per track, the Pearson correlation of two features' per-window PL_f (equivalently of their errors, -PL)
                on the windows every feature scores; mean over tracks through Fisher's z
  oracle        hindsight: per window the feature with the highest per-window PL; the combination's micro PL
                (its counts and its draws' counts window by window). Causal: per window the feature with the highest
                micro PL over the windows that ENDED by this window's start, within the last N s (LOOKBACKS_S; None:
                since the start), the fold where none has; the first label-free stand-in (it reads past labels).
                Both against the fold and the best single feature on the same windows. The oracle is left out.
  marginal      per feature, how far the ceiling falls without it (hindsight, and causal at MARGINAL_LOOKBACK)
  groups        per family of FAMILIES (every pool feature in one): the ceiling with every family minus without the
                family, the family alone, and per pair of families the hindsight ceiling of the two less the better
                alone (complementarity); one window mask per track for every set (Gregorutti et al. 2015's grouped
                importance, as a leave-group-out ablation of the chooser)
  snare rows    the snare memory's pre-registered rows (plan 4.28, 7 item 5): SNARE_PRIMARY with Holm within each
                reading, both readings deciding; SNARE_SECONDARY with BH
  signal        per feature: the flicker of its predictions; for K, K_freeze, K_hold, K_snare the chip's own lock
                (the --pl-dump flag): the share of calls locked and its flips per minute
  stability     per feature: lock flips per minute (an anchor is locked when it sits in a run of LOCK_K matched anchors
                with no stray prediction, as the lock share counts them), the mean length of the unlocked stretches
                (lock lost to lock regained), re-lock tau at the label breaks, the lock share; and repeatability: the
                spread (max - min over SHIFTS) of each track's PL_f when the audio is moved by a fraction of a frame
                (shift_pcm: whole samples prepended or dropped; every lag moves by the shift)

The restored build is checked twice before anything is scored. Its every other output (rows, frame dump, ACF and
signals traces, S3, snare and phase dumps) equals today's harness byte for byte on every run (the two structures are
reported only, so nothing else may move). And with --pre402-harness (the harness built from e58f70e^, the firmware
before #402) the 7 fields the old signals trace carried for them equal the restored build's, call for call, while both
runs see the same cycles (the fixes since, #421 and #431, change some), with a must-fail mutant (each call against the
next call's fields). Each snare memory run moves nothing but S3 (s3_source_differs). The study refuses to report if any
check fails. The 1x_ng, 1x_slot and 1x_pump rows still replay S3 in Python (s3_xref, kick_choice_whatif); every other
row reads the C++.

    python tests/tracker/contribution_study.py --harness build/tracker_harness [--restored-harness PATH]
        [--pre402-harness PATH] [--json out] [--npz out.npz] [--tracks a,b] [--shifts 0,-0.5,-0.25,0.25,0.5] [--jobs N]
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import sys
import tempfile
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confidence_study as C  # noqa: E402
import harness_lag as HL  # noqa: E402
import memory_fold_study as CC  # noqa: E402
import pattern_lock_study as PS  # noqa: E402
import rhythm_xref as X  # noqa: E402
import s3_xref as SX  # noqa: E402
import verdict as V  # noqa: E402

FPS = 62.5
SR = 16000
FRAME_SAMPLES = 256            # 16 kHz / 62.5 frames a second
SHIFTS = (0.0, -0.5, -0.25, 0.25, 0.5)   # frames; the first is the reference run
READINGS = ("f", "u")
BASE = "fold"
BLOCK = 8                      # windows per bootstrap block (a 4 s window every 1 s: blocks span 11 s)
BOOT = 1000
MIN_WINDOWS = 8                # a track's windows in a condition before it counts in that cell
LOOKBACKS_S = (8.0, 16.0, 32.0, None)
MARGINAL_LOOKBACK = 16.0       # the cycle choice's tau (plan 4.24), for the causal marginal
SEED = 0
PAST_RULE = "ended"            # the causal rule's past: windows that ended by the start ("overlap": a mutant)
T1_RIGHT, T2_STABLE = CC.T1_RIGHT, CC.T2_STABLE
KICK_CLEAN = 0.5
DENSITY_EDGES = (1.0, 2.0)     # anchors per human beat
RELOCK_EDGES = (8.0, 30.0)     # s after a label break's entry (30: the re-lock cap, C.TAU_CAP_S)
LOCK_SHARE_MIN = 0.5           # S1 lock: S1 locked at at least this share of the window's cycle calls (signals trace)


# --- the features ----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Feature:
    name: str
    fn: Callable
    lag: str               # "onset", "kick", "candidate"
    group: str
    doc: str
    candidate: bool = True  # False: label-informed (the oracle), never in a combination
    pool: bool = True       # False: scored and paired, but outside the ceilings, marginals and correlations (a
                            # reference or a union of other rows: plan 4.28's snare memory rows)


FEATURES: dict[str, Feature] = {}


def feature(name: str, lag: str, group: str, doc: str, candidate: bool = True, pool: bool = True):
    """Register a feature (the plug-in contract in the module docstring)."""
    if lag not in ("onset", "kick", "candidate"):
        raise ValueError(f"lag must be onset, kick or candidate, not {lag!r}")

    def deco(fn):
        if name in FEATURES:
            raise ValueError(f"feature {name} registered twice")
        FEATURES[name] = Feature(name, fn, lag, group, doc, candidate, pool)
        return fn
    return deco


class Ctx:
    """What a feature reads: one harness run (shift applied to its audio), its dumps and cached derived streams."""

    def __init__(self, exe: str, pcm: Path, d: Path, fps: float, run: X.Run, files: dict, s3: list,
                 klag: float, anchor_frames: np.ndarray | None = None, restored_exe: str | None = None):
        self.exe, self.pcm, self.d, self.fps = exe, pcm, d, fps
        self.restored_exe = restored_exe    # the restored build (restored_402.patch): the removed structures' C++
        self.run, self.files, self.s3 = run, files, s3
        self.klag = klag                    # the kick events' lag behind the music (harness clock - audio clock)
        self.anchor_frames = anchor_frames  # the human anchors on this run's harness clock (the oracle only)
        self.cache: dict = {}

    @property
    def lags(self) -> dict[str, float]:
        return {"onset": HL.ONSET_S, "kick": self.klag, "candidate": HL.CANDIDATE_S}

    def once(self, key: str, fn: Callable):
        if key not in self.cache:
            self.cache[key] = fn()
        return self.cache[key]

    def calls(self, run: X.Run | None = None) -> list[tuple[int, int, float, float]]:
        """(trace index, frame, back, period) of every cycle call."""
        r = run or self.run
        return [(i, int(ins[0]), float(ins[1]), float(ins[2])) for i, (k, ins, _) in enumerate(r.trace) if k == "C"]

    def kick_events(self) -> np.ndarray:
        return self.once("kicks", lambda: np.asarray(X.frame_numbers(self.run)[X.fw_event_rows(self.run, X.O_KICKS)],
                                                     float))

    def view(self):
        import kick_evidence_study as KES
        import kick_evidence_xref as KX
        return self.once("view", lambda: KES.ChipView(self.run, KX.ke_fields(self.files["sig"])))

    def variant(self, key: str, args: list[str]) -> tuple[X.Run, list]:
        """A cached extra harness run on the same audio with `args` (and its own --s3-dump)."""
        def go():
            d = self.d / key
            s3d = d / "s3dump.csv"
            files = X.harness(self.exe, self.pcm, d, [f"--s3-dump={s3d}", *args], fps=self.fps)
            run = X.load(files)
            s3 = SX.read_dump(s3d)
            for p in list(files.values()) + [s3d]:
                Path(p).unlink(missing_ok=True)
            return run, s3
        return self.once(f"variant:{key}", go)


def fold_masks(run: X.Run) -> list:
    """The fold the tracker held at each cycle report (T3's: its peaks >= 0.5 over its own bins)."""
    out = []
    ci = 0
    for kind, ins, _ in run.trace:
        if kind != "C":
            continue
        frame, back, period = int(ins[0]), float(ins[1]), float(ins[2])
        fold = CC.fold_at(run, ci, frame)
        m = np.zeros(max(1, len(fold)), bool)
        m[C.peaks(np.asarray(fold, float))] = True
        out.append((C.report_start(frame, back), period / FPS, m))
        ci += 1
    return out


def sfold_masks(ctx: Ctx, events_at: Callable) -> list:
    """The fold's rules (pattern_lock_study.local_fold) at each cycle call on events_at(trace index, frame): the
    events the chip has then, harness frames."""
    out = []
    for i, frame, back, period in ctx.calls():
        s = C.report_start(frame, back)
        ev = np.asarray(events_at(i, frame), float)
        out.append((s, period / FPS, PS.local_fold(ev, s * FPS, period)))
    return out


def s3_masks(run: X.Run, s3: list) -> list:
    """S3's 1x from a --s3-dump (pattern_lock_study.chip_masks' 1x)."""
    out = []
    ci = 0
    for kind, ins, _ in run.trace:
        if kind != "C":
            continue
        frame, back, period = int(ins[0]), float(ins[1]), float(ins[2])
        d = s3[ci]
        if d.frame != frame:
            raise ValueError(f"S3 dump {ci} at frame {d.frame}, the cycle call at {frame}")
        w = CC.make_wrap(frame, period, d.nb, d.cycle, (d.s3a, d.s3b), back=back) if d.active else None
        out.append((C.report_start(frame, back), period / FPS,
                    w.preds["1x"][1] if w is not None else np.zeros(max(1, d.nb), bool)))
        ci += 1
    return out


def wrap_masks(ctx: Ctx, wraps: list) -> list:
    """A Lockstep replay's per-call wraps (None: no prediction) as masks at the run's cycle calls."""
    calls = ctx.calls()
    if len(wraps) != len(calls):
        raise ValueError(f"{len(wraps)} wraps for {len(calls)} cycle calls")
    out = []
    for (_, frame, back, period), w in zip(calls, wraps):
        out.append((C.report_start(frame, back), period / FPS,
                    w.preds["1x"][1] if w is not None else np.zeros(1, bool)))
    return out


def replays(ctx: Ctx) -> dict:
    """S3's 1x replayed on the kick streams the chip doesn't learn (kick_choice_whatif.Lockstep at the chip's own
    cycles and lock): every kick event (the gate off), the gated slot-confirmation weights, the pumping score's causal
    stream. Each stream as the chip has it at each call (kick_evidence_study.ChipView, pumping_study.causal_stream)."""
    def go():
        import kick_choice_whatif as W
        import kick_evidence_study as KES
        import pumping_study as PU
        import slot_confirmation as SL
        view = ctx.view()
        ev = [int(x) for x in ctx.kick_events()]
        asof = KES.AsOf(view, lambda p, k: (k, SL.Q))
        _, ducks, dec = PU.ducks_of(ctx.run.frames, ev, ctx.klag)
        pump = PU.causal_stream(ev, dec, PU.rejections(list(ducks), dec))
        lock = W.Lockstep({"ng": SX.Replay(), "slot": SL.WeightedReplay(asof, "gated"), "pump": SX.Replay()},
                          {"ng": view.events(ev), "slot": view.events(ev), "pump": pump}, {"slot": asof})
        W.drive(ctx.run, lock)
        return {"wraps": lock.wraps, "pump": pump}
    return ctx.once("replays", go)


@feature("fold", "onset", "today", "the chip's bass-flux fold at its cycles (fractional period, 4g)")
def _fold(ctx: Ctx) -> list:
    return fold_masks(ctx.run)


@feature("sfold_kicks", "kick", "evidence", "the fold's rules on the chip's kick events, through the kick gate")
def _sfold_kicks(ctx: Ctx) -> list:
    rej = X.Rejections(ctx.run.decisions)
    k = ctx.kick_events()

    def at(i, frame):
        gone = rej.upto(i)
        return k[~np.isin(k, np.asarray(sorted(gone), float))] if gone else k
    return sfold_masks(ctx, at)


@feature("sfold_kicks_ng", "kick", "evidence", "the same on every kick event (the kick gate off)")
def _sfold_kicks_ng(ctx: Ctx) -> list:
    k = ctx.kick_events()
    return sfold_masks(ctx, lambda i, frame: k)


@feature("sfold_onsets", "candidate", "evidence", "the same on the picker's un-biased candidates (full band)")
def _sfold_onsets(ctx: Ctx) -> list:
    import snare_stage_a_study as SA
    fr = ctx.run.frames
    on = np.asarray(fr["sframe"], float)[SA.candidate_frames(fr["upulse"])]
    return sfold_masks(ctx, lambda i, frame: on)


@feature("sfold_snareD", "candidate", "evidence", "the same on snare stage D's events (each from its decision)")
def _sfold_snare(ctx: Ctx) -> list:
    import snare_memory_study as SM
    import snare_xref as SNX
    ev = SM.chip_events(SNX.read_dump(ctx.files["snare"]))
    return sfold_masks(ctx, lambda i, frame: SM.causal_events(ev, frame))


@feature("sfold_pump", "kick", "evidence", "the same on the kick events the pumping score keeps (causal)")
def _sfold_pump(ctx: Ctx) -> list:
    pump = replays(ctx)["pump"]
    return sfold_masks(ctx, lambda i, frame: pump(frame))


@feature("1x", "kick", "memory", "S3's 1x, the chip's (kick gate on)")
def _one(ctx: Ctx) -> list:
    return s3_masks(ctx.run, ctx.s3)


@feature("1x_ng", "kick", "memory", "S3's 1x on every kick event (the kick gate off)")
def _one_ng(ctx: Ctx) -> list:
    return wrap_masks(ctx, replays(ctx)["wraps"]["ng"])


@feature("1x_slot", "kick", "memory", "S3's 1x on the gated slot-confirmation weights")
def _one_slot(ctx: Ctx) -> list:
    return wrap_masks(ctx, replays(ctx)["wraps"]["slot"])


@feature("1x_pump", "kick", "memory", "S3's 1x on the pumping score's causal stream")
def _one_pump(ctx: Ctx) -> list:
    return wrap_masks(ctx, replays(ctx)["wraps"]["pump"])


@feature("fold_pf", "onset", "timing", "the fold at the phase filter's (PIPPET) shadow cycles")
def _fold_pf(ctx: Ctx) -> list:
    import phase_filter_ref as PFR
    import phase_filter_whatif as PF
    res = PFR.run(PFR.read_phase_trace(ctx.files["phase_trace"]), PFR.PhaseFilter(lam_source=PF.s3_timeline(ctx.run)))
    out = []
    for c in PF.shadow_cycles(res):
        m = np.zeros(max(1, len(c.pattern)), bool)
        m[C.peaks(np.asarray(c.pattern, float))] = True
        out.append((c.start, c.period_s, m))
    return out


def h2_run(ctx: Ctx) -> tuple[X.Run, list]:
    import tatum_ref as T
    fr = ctx.run.frames
    tf = ctx.d / "tau.txt"
    T.write_tatum_file(tf, np.asarray(fr["sframe"], int), T.tatum_series(np.asarray(fr["highflux"], np.float32)))
    return ctx.variant("H2", ["--frame-features-exact=1", f"--tatum={tf}", f"--tatum-filter={T.H2}"])


@feature("fold_H2", "onset", "timing", "the fold at the cycles of the hi-hat grid's H2 what-if")
def _fold_h2(ctx: Ctx) -> list:
    return fold_masks(h2_run(ctx)[0])


@feature("1x_H2", "kick", "timing", "the chip's S3 1x in the H2 what-if run")
def _one_h2(ctx: Ctx) -> list:
    return s3_masks(*h2_run(ctx))


@feature("fold_int", "onset", "timing", "the fold folded at the integer period (4g off)")
def _fold_int(ctx: Ctx) -> list:
    return fold_masks(ctx.variant("int", ["--frame-features-exact=1", "--plp-fold-integer=1"])[0])


PL_VARIANTS = ("K", "K_freeze", "K_hold", "K_snare", "V_eq", "V_share")
VOTE_SOURCES = ("kick", "snare", "onset", "fold")   # PatternLockSignal::Source
PL_DEFAULT = "K"                  # the chips' and the harness's default (--pl-variant)


def read_pl_dump(path: Path) -> list[dict]:
    """The harness's --pl-dump (the chip's pattern lock signal, PatternLockSignal.h, plan 4.27): per cycle call
    "frame,back,period,len,locked,hits,n,splits|bin,bin,..." (the bins it predicts for the coming cycle), and for the
    vote's variants (plan 4.29) "|w,w,w,w", its sources' weights (VOTE_SOURCES)."""
    out = []
    for line in Path(path).read_text().splitlines():
        head, bins, *rest = line.split("|")
        f, back, period, n, lock, hits, hn, _splits = head.split(",")
        m = np.zeros(max(1, int(n)), bool)
        if bins:
            m[[int(x) for x in bins.split(",")]] = True
        out.append({"frame": int(f), "back": float(back), "period": float(period), "lock": int(lock) != 0,
                    "hits": int(hits), "n": int(hn), "mask": m,
                    "w": [float(x) for x in rest[0].split(",")] if rest else None})
    return out


def pl_cycles(ctx: Ctx, variant: str) -> list[dict]:
    """The chip's pattern lock signal under one variant (the harness's --pl-variant; the switch changes only its own
    outputs, test_pattern_lock_signal_harness's L4): the base run's dump for the default, else a cached extra run."""
    if variant == PL_DEFAULT:
        return ctx.once("pl:" + variant, lambda: read_pl_dump(ctx.files["pl"]))

    def go():
        d = ctx.d / f"pl_{variant}"
        d.mkdir(parents=True, exist_ok=True)
        pl = d / "pl.csv"
        files = X.harness(ctx.exe, ctx.pcm, d, [f"--pl-variant={variant}", f"--pl-dump={pl}"], fps=ctx.fps)
        out = read_pl_dump(pl)
        for q in list(files.values()) + [pl]:
            Path(q).unlink(missing_ok=True)
        return out
    return ctx.once("pl:" + variant, go)


def pl_masks(cycles: list[dict], calls: list | None = None) -> list:
    """The dump's predictions as a feature's cycles: (report start s, period s, bin mask), harness clock. calls: the
    run's cycle calls (Ctx.calls), one per dump line at the same frame; their back and period (the signals trace's
    %.9g) are used rather than the dump's %.6g copies."""
    if calls is None:
        return [(C.report_start(c["frame"], c["back"]), c["period"] / FPS, c["mask"]) for c in cycles]
    if len(calls) != len(cycles) or any(c["frame"] != f for c, (_, f, _, _) in zip(cycles, calls)):
        raise ValueError(f"the pattern lock dump ({len(cycles)} cycles) doesn't match the run's {len(calls)} calls")
    return [(C.report_start(f, back), per / FPS, c["mask"]) for c, (_, f, back, per) in zip(cycles, calls)]


def _pl_feature(name: str, doc: str, pool: bool = True) -> None:
    @feature(name, "kick", "lock signal", doc, pool=pool)
    def _(ctx: Ctx) -> list:
        return pl_masks(pl_cycles(ctx, name), ctx.calls())   # the switch moves no call (#443's L4)


for _name, _doc in (("K", "4.27's lock signal, the chip's C++ (--pl-variant=K): the fold's rule on the gated kicks"),
                    ("K_freeze", "4.27, the chip's C++: K with the pattern frozen while locked"),
                    ("K_hold", "4.27, the chip's C++: K holding its last mask through a one-cycle change"),
                    ("K_snare", "4.27, the chip's C++: the fold's rule on the gated kicks and snare D's events")):
    _pl_feature(_name, _doc)
# Combinations of the pool's evidence, so scored and paired but not in the pool (its ceilings stay comparable).
for _name, _doc in (("V_eq", "4.29, the chip's C++: the equal vote of the kicks', snares', onsets' and fold's hits"),
                    ("V_share", "4.29, the chip's C++: the vote weighted by fixed share on what each source adds")):
    _pl_feature(_name, _doc, pool=False)


FLICKER_TOL = 0.04                # consecutive cycles at the same period: within 4% (rhythm_ref.within)


def flicker(masks: list) -> float | None:
    """A statistic of a feature's own predictions: the share of consecutive cycles at an unchanged period (the same
    number of bins, periods within FLICKER_TOL) whose predicted mask changes at all. None with no such pair."""
    pairs = [(a, b) for a, b in zip(masks[:-1], masks[1:])
             if len(a[2]) == len(b[2]) and abs(a[1] - b[1]) <= FLICKER_TOL * min(a[1], b[1])]
    if not pairs:
        return None
    return sum(not np.array_equal(np.asarray(a[2], bool), np.asarray(b[2], bool)) for a, b in pairs) / len(pairs)


def signal_columns(ctx: Ctx, name: str, masks: list) -> dict:
    """The flicker of every feature's predictions; for the lock-signal rows, the chip's own lock (the dump's flag per
    cycle call): the share of calls locked and the lock's flips per minute of the run. The chip runs its lock rule on
    its own variants only, so other features have no label-free lock (the label-based stability row covers them)."""
    out = {"flicker": flicker(masks), "locked_share": None, "flips_per_min": None, "weights": None}
    if name in PL_VARIANTS:
        cyc = pl_cycles(ctx, name)
        lk = np.array([c["lock"] for c in cyc], bool)
        ws = [c["w"] for c in cyc if c["w"]]
        if ws:
            out["weights"] = dict(zip(VOTE_SOURCES, np.mean(ws, axis=0).tolist()))
        minutes = (cyc[-1]["frame"] - cyc[0]["frame"]) / FPS / 60.0 if cyc else 0.0
        if len(lk):
            out["locked_share"] = float(lk.mean())
            out["flips_per_min"] = float(np.sum(lk[1:] != lk[:-1]) / minutes) if minutes > 0 else None
    return out


def period_run(ctx: Ctx, name: str) -> X.Run:
    """Item 8's what-if run for one variant (period_whatif, plan 4.5: the harness's --family/--family-filter keep the
    period candidates in the family of S1's lock or of S2's kick+snare vote). The family series comes from the base
    run's trace (period_whatif.whatif takes it from its own hook-off run: the same trace, test_contribution_harness
    checks the masks are the same); the hook-on run is a cached extra run. The vote is the chip's own, from the base
    run's --vote-dump (RhythmSignals::kickHighVote; until 2026-12-10 the Python mirror's replay of it)."""
    import period_whatif as PW

    def series():
        n = int(max(int(ins[0]) for k, ins, _ in ctx.run.trace if k == "F")) + 2
        return {"S1": PW.per_frame(PW.s1_series(ctx.run.trace), n),
                "vote": PW.per_frame(PW.vote_series(ctx.files["vote"], ctx.run.trace), n)}
    ser = ctx.once("period_series", series)
    src, mode = PW.VARIANTS[name]
    ff = ctx.d / f"family_{src}.txt"
    if not ff.exists():
        PW.write_family_file(ff, ser[src])
    return ctx.variant(f"period_{name}", [f"--family={ff}", f"--family-filter={mode}"])[0]


def _period_feature(name: str) -> None:
    @feature(f"fold_{name}", "onset", "period", f"the fold in item 8's what-if run, variant {name} (period_whatif)")
    def _(ctx: Ctx) -> list:
        import period_whatif as PW
        return PW.variant_masks(period_run(ctx, name))


for _name in ("S1", "S1_exact", "vote"):
    _period_feature(_name)


RESTORED = ("cc_chosen", "ps_table", "ps_chosen")


def read_restored_dump(path: Path) -> list[dict]:
    """--restored-dump lines (tracker_harness.cpp): per cycle call frame, back, period, S3 active, nb, the three masks
    (RESTORED order) and the 7 fields the pre-#402 trace carried, as printed (strings: compared exactly)."""
    out = []
    for ln in Path(path).read_text().splitlines():
        parts = ln.split("|")
        if len(parts) != 5:
            raise ValueError(f"not a --restored-dump line: {ln[:80]}")
        h = parts[0].split(",")
        nb = int(h[4])
        masks = [np.array([c == "1" for c in m], bool) for m in parts[1:4]]
        if any(len(m) != nb for m in masks):
            raise ValueError(f"masks of {[len(m) for m in masks]} bins for nb {nb}: {ln[:80]}")
        out.append({"frame": int(float(h[0])), "back": float(h[1]), "period": float(h[2]), "active": h[3] == "1",
                    "nb": nb, "masks": dict(zip(RESTORED, masks)), "fields": parts[4].split(",")})
    return out


def restored_masks(rows: list[dict]) -> dict[str, list]:
    """Per restored feature, (start s, period s, mask) per cycle call, harness clock (an empty mask: S3 off)."""
    return {n: [(C.report_start(r["frame"], r["back"]), r["period"] / FPS,
                 r["masks"][n] if r["nb"] else np.zeros(1, bool)) for r in rows] for n in RESTORED}


def same_bytes(a: Path, b: Path) -> bool:
    return Path(a).read_bytes() == Path(b).read_bytes()


def restored(ctx: Ctx) -> dict:
    """The restored build (the harness with the cycle choice and the table back, from their own C++ before #402 with
    #362's fixes; restored_402.patch) on the same audio with the reference run's options and --restored-dump. Its
    every other output must equal the reference run's byte for byte (the two structures are reported only: nothing
    else may move), checked here; then their masks at its cycle calls, which are the reference run's."""
    def go():
        if not ctx.restored_exe:
            raise ValueError("the restored features need the restored build (--restored-harness)")
        d = ctx.d / "restored"
        args, extra = base_args(d)
        rd = d / "restored.csv"
        files = X.harness(ctx.restored_exe, ctx.pcm, d, [*args, f"--restored-dump={rd}"], fps=ctx.fps)
        files.update(extra)
        diff = [k for k in ("rows", "frames", "acf", "pat", "sig", "s3", "snare", "phase_trace", "pl", "vote", "couple")
                if not same_bytes(files[k], ctx.files[k])]
        rows = read_restored_dump(rd)
        calls = ctx.calls()
        if not diff and [(r["frame"], r["back"], r["period"]) for r in rows] != [(f, b, p) for _, f, b, p in calls]:
            diff.append("cycle calls")
        sig_c = [ln for ln in files["sig"].read_text().splitlines() if ln.startswith("C,")]
        out = {"masks": restored_masks(rows), "rows": rows, "sig_c": sig_c,
               "check": {"calls": len(rows), "differs": diff}}
        for p in list(files.values()) + [rd]:
            Path(p).unlink(missing_ok=True)
        return out
    return ctx.once("restored", go)


@feature("cc_chosen", "kick", "restored", "the cycle choice's pick (plan 4.24), restored from its C++")
def _cc(ctx: Ctx) -> list:
    return restored(ctx)["masks"]["cc_chosen"]


@feature("ps_table", "kick", "restored", "the pattern-sequence table (plan 4.18), restored from its C++")
def _ps_table(ctx: Ctx) -> list:
    return restored(ctx)["masks"]["ps_table"]


@feature("ps_chosen", "kick", "restored", "the table where its own choice picks it, else S3's 1x")
def _ps_chosen(ctx: Ctx) -> list:
    return restored(ctx)["masks"]["ps_chosen"]


# --- the snare memory by PL (plan 4.28, 7 item 5) ------------------------------------------------------------------
# S3 (and the restored cycle choice and table, which ride on it) learning snare stage D's events or the high-band
# events instead of the kick events: the restored build with --s3-events, the kick gate off (its evidence is the kick
# events'), and the reference run's S3 couplings replayed (--s3-couple-from: S1's re-open at each decision, the snare
# normaliser's restarts at each call), so S1, the cycles, the kick events and the snare events are the reference run's
# and only the memory's events differ. Checked on every run (s3_source's "differs"; the study refuses to report).

S3_SOURCES = ("snare", "high")
S3_SAME_FILES = ("frames", "acf", "pat", "snare", "phase_trace", "pl")   # byte for byte: nothing else may move
# The signals trace's outputs S3 doesn't write (S1's lock, support and switches; the event totals); S3's own (repPred,
# repN, peakiness), S2's agreement (its vote reads the high ring, which holds the snare events under "snare") and the
# trust Q (it reads both) may differ.
S3_SAME_FIELDS = (X.O_L, X.O_LOCKED, X.O_SUP, X.O_SW, X.O_KICKS, X.O_HIGHS)


def s3_source_differs(base_sig: Path, sig: Path, base: dict, files: dict, events: str) -> list[str]:
    """What a snare memory run (s3_source) moved that it must not: the files of S3_SAME_FILES, every trace line's
    inputs, the S3_SAME_FIELDS outputs and the kick evidence's fields; and S2's vote under "high" (the high ring is the
    reference run's there)."""
    diff = [k for k in S3_SAME_FILES if not same_bytes(files[k], base[k])]
    if events == "high" and not same_bytes(files["vote"], base["vote"]):
        diff.append("vote")
    a, b = Path(base_sig).read_text().splitlines(), Path(sig).read_text().splitlines()
    if len(a) != len(b):
        return diff + ["trace length"]
    for la, lb in zip(a, b):
        ia, oa = la.split("|")
        ib, ob = lb.split("|")
        oa, ob = oa.split(","), ob.split(",")
        if ia != ib:
            return diff + ["trace inputs"]
        if any(oa[j] != ob[j] for j in S3_SAME_FIELDS):
            return diff + ["S1 or the event totals"]
        if oa[X.KE_AT:] != ob[X.KE_AT:]:
            return diff + ["kick evidence"]
    return diff


def s3_source(ctx: Ctx, events: str) -> dict:
    """The restored build with S3 learning `events` ("snare": stage D's events at their candidate frames, pushed when
    decided; "high": the high-band events), the reference run's couplings replayed. Its S3 dump gives the 1x, its
    restored dump the cycle choice's and the table's masks, at the reference run's cycle calls."""
    if events not in S3_SOURCES:
        raise ValueError(f"events must be one of {S3_SOURCES}, not {events!r}")

    def go():
        if not ctx.restored_exe:
            raise ValueError("the snare memory rows need the restored build (--restored-harness)")
        d = ctx.d / f"s3_{events}"
        p = {"s3": d / "s3dump.csv", "snare": d / "snare.csv", "phase_trace": d / "phase.csv", "pl": d / "pl.csv",
             "vote": d / "vote.csv"}
        rd = d / "restored.csv"
        files = X.harness(ctx.restored_exe, ctx.pcm, d,
                          [f"--s3-dump={p['s3']}", f"--snare-dump={p['snare']}", f"--phase-trace={p['phase_trace']}",
                           f"--pl-dump={p['pl']}", "--frame-features-exact=1", f"--vote-dump={p['vote']}",
                           f"--restored-dump={rd}", f"--s3-events={events}", "--no-kick-gate=1",
                           f"--s3-couple-from={ctx.files['couple']}"], fps=ctx.fps)
        files.update(p)
        diff = s3_source_differs(ctx.files["sig"], files["sig"], ctx.files, files, events)
        rows = read_restored_dump(rd)
        calls = ctx.calls()
        if [(r["frame"], r["back"], r["period"]) for r in rows] != [(f, b, q) for _, f, b, q in calls]:
            diff.append("cycle calls")
        s3 = SX.read_dump(p["s3"])
        rm = restored_masks(rows)
        out = {"1x": s3_masks(ctx.run, s3), "cc_chosen": rm["cc_chosen"], "ps_table": rm["ps_table"],
               "check": {"calls": len(rows), "differs": diff}}
        for q in list(files.values()) + [rd]:
            Path(q).unlink(missing_ok=True)
        return out
    return ctx.once(f"s3_source:{events}", go)


def union_masks(a: list, b: list) -> list:
    """Two features' predictions at the same cycle calls, united: per call the bins either predicts, on the grid of
    the least common multiple of their bin counts (exact: bin i of n sits at i x (L / n) of L)."""
    if len(a) != len(b):
        raise ValueError(f"a union of {len(a)} and {len(b)} cycles")
    out = []
    for (s, p, m), (s2, p2, m2) in zip(a, b):
        if (s, p) != (s2, p2):
            raise ValueError(f"a union of cycles at different starts or periods: {(s, p)} and {(s2, p2)}")
        n = math.lcm(len(m), len(m2))
        u = np.zeros(n, bool)
        u[np.flatnonzero(m) * (n // len(m))] = True
        u[np.flatnonzero(m2) * (n // len(m2))] = True
        out.append((s, p, u))
    return out


def _s3_source_feature(name: str, events: str, form: str, lag: str, pool: bool, doc: str) -> None:
    @feature(name, lag, "snare memory", doc, pool=pool)
    def _(ctx: Ctx) -> list:
        return s3_source(ctx, events)[form]


for _name, _ev, _form, _lag, _pool, _doc in (
        ("1x_snareD", "snare", "1x", "candidate", True, "S3's 1x learning snare D's events (the old 1x form)"),
        ("ps_table_snareD", "snare", "ps_table", "candidate", True, "the restored table on S3's snare D counts"),
        ("cc_snareD", "snare", "cc_chosen", "candidate", True, "the restored cycle choice on snare D (the old chosen)"),
        ("1x_high", "high", "1x", "kick", False, "reference: S3's 1x learning the high-band events"),
        ("ps_table_high", "high", "ps_table", "kick", False, "reference: the restored table on the high-band events"),
        ("cc_high", "high", "cc_chosen", "kick", False, "reference: the restored cycle choice on the high-band events")):
    _s3_source_feature(_name, _ev, _form, _lag, _pool, _doc)


def _union_feature(name: str, a: str, b: str, doc: str) -> None:
    # The kick events' lag for the union (K_snare's precedent, plan 4.27): the snare forms' candidate lag is 5 ms less.
    @feature(name, "kick", "snare memory", doc, pool=False)
    def _(ctx: Ctx) -> list:
        return union_masks(FEATURES[a].fn(ctx), FEATURES[b].fn(ctx))


for _name, _a, _b, _doc in (("1x+cc_snareD", "1x", "cc_snareD", "S3's kick 1x united with the snare cycle choice"),
                            ("1x+1x_snareD", "1x", "1x_snareD", "S3's kick 1x united with the snare 1x"),
                            ("K+cc_snareD", "K", "cc_snareD", "the lock signal K united with the snare cycle choice")):
    _union_feature(_name, _a, _b, _doc)


@feature("oracle", "kick", "ceiling", "the fold's rules on the human anchors (input ceiling)", candidate=False)
def _oracle(ctx: Ctx) -> list:
    if ctx.anchor_frames is None:
        raise ValueError("the oracle needs the anchors")
    a = np.asarray(ctx.anchor_frames, float)
    return sfold_masks(ctx, lambda i, frame: a)


def base_args(d: Path) -> tuple[list[str], dict]:
    """The reference run's harness options with their dump paths under d, and those paths by name: S2's vote per
    decision (item 8's vote series) and S3's couplings to S1 and the snare score (the snare memory runs replay them)."""
    p = {"s3": d / "s3dump.csv", "snare": d / "snare.csv", "phase_trace": d / "phase.csv", "pl": d / "pl.csv",
         "vote": d / "vote.csv", "couple": d / "couple.txt"}
    return ([f"--s3-dump={p['s3']}", f"--snare-dump={p['snare']}", f"--phase-trace={p['phase_trace']}",
             f"--pl-dump={p['pl']}", "--frame-features-exact=1", f"--vote-dump={p['vote']}",
             f"--s3-couple-dump={p['couple']}"], p)


# --- the audio shift -------------------------------------------------------------------------------------------------


def shift_samples(shift_frames: float) -> int:
    return int(round(shift_frames * FRAME_SAMPLES))


def shift_pcm(src: Path, dst: Path, n: int) -> float:
    """The harness PCM moved by n samples: n > 0 prepends n zero samples (the music later on the harness clock), n < 0
    drops the first -n. Returns the shift in seconds, which every lag adds."""
    x = np.fromfile(src, dtype="<i2")
    y = np.concatenate([np.zeros(n, "<i2"), x]) if n > 0 else x[-n:]
    y.astype("<i2").tofile(dst)
    return n / SR


# --- per-window records ----------------------------------------------------------------------------------------------


def record(res: dict) -> dict:
    """The per-window counts behind a pattern_lock result (h = 1): real (3, W) = matched, missed anchors, unmatched
    predictions; draws (D, 3, W); which windows are scored and anchored."""
    def cnt(r):
        return np.array([r["Mw"], r["Uaw"], r["up"]], float)
    real = res["real"]
    for d in res["draws"]:   # a rotation keeps every cycle's start and period, so the draws score the same windows
        if d["scored"] != real["scored"] or d["anchored"] != real["anchored"]:
            raise ValueError("a draw scores other windows than the predictor")
    return {"cnt": cnt(real), "draws": np.array([cnt(d) for d in res["draws"]], float).reshape(-1, 3, len(real["up"])),
            "scored": np.asarray(real["scored"], bool), "anchored": np.asarray(real["anchored"], bool)}


def f_of(s: np.ndarray) -> np.ndarray:
    """F = 2M / (2M + Ua + Up) along axis 0 of summed counts (nan where nothing counts)."""
    s = np.asarray(s, float)
    den = 2 * s[0] + s[1] + s[2]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, 2 * s[0] / np.where(den > 0, den, 1.0), np.nan)


def usable(rec: dict, reading: str) -> np.ndarray:
    m = rec["scored"].copy()
    if reading == "u":
        m &= rec["anchored"]
    return m


def micro_pl(rec: dict, w, reading: str) -> float:
    """The micro PL over windows weighted by w (0/1, or bootstrap multiplicities), within the windows the reading
    counts: F of the summed counts minus the mean of the draws' finite F (confidence_study.lock_micro)."""
    ww = np.asarray(w, float) * usable(rec, reading)
    f = float(f_of(rec["cnt"] @ ww))
    f0 = f_of(np.einsum("dkw,w->kd", rec["draws"], ww))
    f0 = f0[np.isfinite(f0)]
    if not (math.isfinite(f) and len(f0)):
        return float("nan")
    return f - float(f0.mean())


def micro_pl_many(rec: dict, wm: np.ndarray, reading: str) -> np.ndarray:
    """micro_pl for each row of a (B, W) weight matrix."""
    ww = np.asarray(wm, float) * usable(rec, reading)[None, :]
    f = f_of(rec["cnt"] @ ww.T)                                 # (B,)
    d = rec["draws"]
    f0 = f_of((d.reshape(-1, d.shape[2]) @ ww.T).reshape(d.shape[0], 3, -1).transpose(1, 0, 2))   # (D, B)
    with np.errstate(invalid="ignore"):
        cnt = np.isfinite(f0).sum(axis=0)
        m0 = np.where(cnt > 0, np.nansum(f0, axis=0) / np.maximum(cnt, 1), np.nan)
    return f - m0


def window_pl(rec: dict, reading: str) -> np.ndarray:
    """Per window: F_w minus the mean of the draws' finite F_w (pattern_lock's PL_f / PL_u); nan where the reading
    doesn't count the window or nothing is counted in it."""
    f = f_of(rec["cnt"])
    f0 = f_of(np.transpose(rec["draws"], (1, 0, 2)))           # (D, W)
    with np.errstate(invalid="ignore"):
        cnt = np.isfinite(f0).sum(axis=0)
        m0 = np.where(cnt > 0, np.nansum(f0, axis=0) / np.maximum(cnt, 1), np.nan)
    out = f - m0
    out[~usable(rec, reading)] = np.nan
    return out


def window_score(rec: dict, reading: str) -> np.ndarray:
    """The oracle's per-window score: window_pl, 0 where the window counts but nothing is predicted or due there."""
    s = window_pl(rec, reading)
    u = usable(rec, reading)
    return np.where(u & ~np.isfinite(s), 0.0, s)


# --- the lock's stability --------------------------------------------------------------------------------------------


def lock_state(anchors_t, inside, matched, unmatched, k: int = C.LOCK_K) -> np.ndarray:
    """Per anchor: inside the span and in a run of at least k consecutive matched anchors with no unmatched prediction
    between consecutive ones (the anchors confidence_study.lock_share counts)."""
    at = np.asarray(anchors_t, float)
    un = np.sort(np.asarray(unmatched, float))
    out = np.zeros(len(at), bool)
    idx = np.flatnonzero(np.asarray(inside, bool))
    run: list[int] = []
    prev = None
    for i in idx:
        if matched[i] and run and not C.stray(un, at[prev], at[i]):
            run.append(i)
        else:
            if len(run) >= k:
                out[run] = True
            run = [i] if matched[i] else []
        prev = i
    if len(run) >= k:
        out[run] = True
    return out


def stability(anchors_t, inside, state: np.ndarray, span: tuple[float, float]) -> dict:
    """Lock flips per minute (changes of state between consecutive in-span anchors) and the unlocked stretches: from
    the first unlocked anchor after a locked one to the next locked anchor (s)."""
    at = np.asarray(anchors_t, float)
    idx = np.flatnonzero(np.asarray(inside, bool))
    st = state[idx]
    flips = int(np.sum(st[1:] != st[:-1])) if len(st) > 1 else 0
    minutes = (span[1] - span[0]) / 60.0
    gaps, lost = [], None
    for j in range(1, len(idx)):
        if st[j - 1] and not st[j]:
            lost = at[idx[j]]
        elif not st[j - 1] and st[j] and lost is not None:
            gaps.append(float(at[idx[j]] - lost))
            lost = None
    return {"flips": flips, "minutes": minutes, "flips_per_min": flips / minutes if minutes > 0 else float("nan"),
            "unlocked_s": gaps}


# --- conditions ------------------------------------------------------------------------------------------------------


def kick_precision(starts, kick_ev_t, kicks_t) -> np.ndarray:
    """Per window: the share of the chip's kick events in it matched one to one to a human kick within +-50 ms (the
    match over the whole track, confidence_study.pair_index); nan without events."""
    ev = np.sort(np.asarray(kick_ev_t, float))
    hit = np.zeros(len(ev), bool)
    for _, j in C.pair_index(np.sort(np.asarray(kicks_t, float)), ev, C.PL_TOL):
        hit[j] = True
    out = np.full(len(starts), np.nan)
    for k, w0 in enumerate(starts):
        m = (ev >= w0) & (ev < w0 + C.WIN_S)
        if m.any():
            out[k] = float(hit[m].mean())
    return out


def level(v: float, edges, names) -> str:
    if v is None or not math.isfinite(v):
        return ""
    for e, n in zip(edges, names):
        if v < e:
            return n
    return names[-1]


def window_conditions(starts, anchors_t, beat_s: float, entries, t1, t2, lock_share, kick_prec,
                      fotf: bool) -> dict[str, list[str]]:
    """Each window's level per condition ("" where undefined). t1, t2, lock_share, kick_prec: per window (nan:
    undefined); entries: the label breaks' entry anchors (the re-lock condition)."""
    at = np.asarray(anchors_t, float)
    ent = sorted(entries)
    out: dict[str, list[str]] = {k: [] for k in ("period", "T2", "lock", "kicks", "density", "relock", "4otf")}
    for k, w0 in enumerate(starts):
        n = int(((at >= w0) & (at < w0 + C.WIN_S)).sum())
        out["period"].append(level(t1[k], (T1_RIGHT,), ("period wrong", "period right")))
        out["T2"].append("" if not math.isfinite(t2[k]) else ("phase stable" if t2[k] > T2_STABLE
                                                                 else "phase unstable"))
        out["lock"].append(level(lock_share[k], (LOCK_SHARE_MIN,), ("no lock", "S1 lock")))
        out["kicks"].append(level(kick_prec[k], (KICK_CLEAN,), ("bass-heavy", "kicks clean")))
        out["density"].append(level(n / (C.WIN_S / beat_s), DENSITY_EDGES, ("sparse", "medium", "dense")))
        c = w0 + C.WIN_S / 2
        if n == 0:
            rl = "drumless"
        else:
            past = [e for e in ent if e <= c]
            rl = level(c - past[-1], RELOCK_EDGES, ("relock 0-8 s", "relock 8-30 s", "steady")) if past else "steady"
        out["relock"].append(rl)
        out["4otf"].append("4otf" if fotf else "not 4otf")
    return out


CONDITION_LEVELS = [("period", "period right"), ("period", "period wrong"), ("T2", "phase stable"),
                    ("T2", "phase unstable"), ("lock", "S1 lock"), ("lock", "no lock"),
                    ("kicks", "kicks clean"), ("kicks", "bass-heavy"), ("density", "sparse"), ("density", "medium"),
                    ("density", "dense"), ("relock", "relock 0-8 s"), ("relock", "relock 8-30 s"),
                    ("relock", "steady"), ("relock", "drumless"), ("4otf", "4otf"), ("4otf", "not 4otf")]
# The trust Q (plan 4.11) as condition columns, not features: the chip's own (the compiled maps, from its trace) and
# trust_study's two leave-one-track-out refits (on T3, on the fold's PL; candidates, not on the chip). Q estimates
# P(the window is right), so below Q_SPLIT the window is more likely wrong.
Q_COMPILED = "Q_compiled"
Q_REFITS = ("Q_min", "Q_min_pl")
Q_SPLIT = 0.5
CONDITION_LEVELS += [(q, f"{q} {lev}") for q in (Q_COMPILED,) + Q_REFITS for lev in ("low", "high")]


# --- one track -------------------------------------------------------------------------------------------------------


@dataclass
class TrackInput:
    name: str
    write_pcm: Callable          # (path) -> None: the harness PCM at the device level
    kicks: list
    snares: list
    labels: object               # what C.minor_hits reads
    owner: list | None = None    # the owner's reviewed section markers, or None


def score_shift(ctx: Ctx, names, inp: TrackInput, anchors: C.Anchors, shift_s: float, end_a: float,
                grid: dict, full: bool) -> dict:
    """Every feature's pattern lock on one host-harness run (h = 1, rot-16ths draws). full: keep the per-window
    records. The source half: the features' masks from the harness; score_masks does the rest."""
    masks = {n: FEATURES[n].fn(ctx) for n in names}
    lags = {n: ctx.lags[FEATURES[n].lag] + shift_s for n in names}
    return score_masks(masks, lags, inp, anchors, end_a, grid, full, lambda n, m: signal_columns(ctx, n, m))


def score_masks(masks: dict, lags: dict, inp: TrackInput, anchors: C.Anchors, end_a: float, grid: dict, full: bool,
                signal=None) -> dict:
    """The scoring half, independent of where the predictions came from (the data-source seam, plan 4.28): per
    feature, its (start s, period s, mask) per cycle on the recording's clock and its lag to the label clock; end_a
    the recording's length (s). Today's source is the host harness (score_shift); a box run's chip-recorded stream
    fields (the chip's own cycles and masks, with the run's seek offset in the lag, plan "Validation seeks into
    tracks") would come in here unchanged, scored by the same PL. signal: the label-free lock columns, or None."""
    names = list(masks)
    end = end_a - max(lags.values())
    starts = C.span_window_starts(end)
    q = grid["beat_s"] / 4
    breaks = C.label_breaks(inp.kicks)
    bnd = C.lock_boundaries(breaks, inp.owner or [])
    bt = [b.t for b in bnd]
    minor, _ = C.minor_hits(inp.labels)
    dc = None if len(minor) == 0 else np.asarray(minor, float)
    out: dict = {"starts": starts, "end": end, "features": {}}
    for n in names:
        cyc = PS.lock_cycles(masks[n], lags[n])
        res = C.pattern_lock(cyc, anchors.t, bt, starts, end, 1, PS.phases(cyc, q), dontcare=dc)
        real = res["real"]
        st = lock_state(anchors.t, real["inside"], real["matched"], real["unmatched"])
        stab = stability(anchors.t, real["inside"], st, res["span"])
        m = res["micro"]
        f = {"PL": {r: m[r]["PL"] for r in READINGS}, "F": {r: m[r]["F"] for r in READINGS},
             "stability": stab, "lock_share": res["lock_share"],
             "relock": [None if x is None else {"tau": x["tau"], "locked": x["locked"], "hit": x["entry_hit"]}
                        for x in res["relock"]],
             "cycles": len(cyc), "empty": float(np.mean([len(c[2]) == 0 for c in cyc])) if cyc else None,
             "signal": signal(n, masks[n]) if signal else None}
        if full:
            f["rec"] = record(res)
        out["features"][n] = f
    return out


def trace_window_mean(c_lines: list[str], starts, fps: float, field: int) -> np.ndarray:
    """Per window: the mean of one signals-trace output over the cycle calls in it (each at its frame on the harness
    clock, less the onset lag), the calls where it is measured (not nan); nan where there is none."""
    t = np.array([int(ln.split("|")[0].split(",")[1]) / fps - HL.ONSET_S for ln in c_lines], float)
    v = np.array([float(ln.split("|")[1].split(",")[field]) for ln in c_lines], float)
    out = []
    for w0 in starts:
        sel = (t >= w0) & (t < w0 + C.WIN_S) & np.isfinite(v)
        out.append(float(v[sel].mean()) if sel.any() else math.nan)
    return np.array(out, float)


def s1_locked_share(c_lines: list[str], starts, fps: float) -> np.ndarray:
    """Per window: the share of its cycle calls at which S1 reports locked (the signals trace's locked flag; its
    lock_period stays > 0 from the first lock on, so it does not tell a lock from a period in force)."""
    return trace_window_mean(c_lines, starts, fps, X.O_LOCKED)


def chip_trust(c_lines: list[str], starts, fps: float) -> np.ndarray:
    """Per window: the chip's trust Q (the compiled maps as the firmware runs them: RhythmSignals' trust, from the
    signals trace), the mean over the window's calls where it is measured."""
    return trace_window_mean(c_lines, starts, fps, X.O_TRUST)


def track_conditions(ctx: Ctx, inp: TrackInput, anchors: C.Anchors, starts, grid: dict,
                     end_rows: float) -> tuple[dict, dict]:
    """The per-window conditions of the reference run (shift 0), and the chip's trust Q per window (raw)."""
    from drum_errors_study import edges
    rows = np.genfromtxt(ctx.files["rows"], delimiter=",", names=True)
    det, _ = edges(rows)
    cw, _, _ = C.score_track(rows, ctx.run.cycles, det, inp.labels, grid["beat_s"], end_rows, HL.ONSET_S,
                             f"{inp.name} fold (conditions)")
    by = {round(float(w["t0"]), 2): w for w in cw}
    t1 = np.array([by.get(round(w0, 2), {}).get("T1", math.nan) for w0 in starts], float)
    t2 = np.array([by.get(round(w0, 2), {}).get("T2", math.nan) for w0 in starts], float)
    c_lines = trace_c_lines(ctx.files["sig"])
    ls = s1_locked_share(c_lines, starts, FPS)         # the trace's frames are spectral frames (62.5/s), not --fps
    kp = kick_precision(starts, ctx.kick_events() / FPS - ctx.klag, inp.kicks)
    bt = [b.t for b in C.lock_boundaries(C.label_breaks(inp.kicks), inp.owner or [])]
    ones = np.ones(len(anchors.t), bool)
    entries = [r["entry"] for r in C.relock(anchors.t, ones, ones, [], bt, math.inf) if r is not None]
    fotf = C.four_on_the_floor(inp.kicks, grid["beat_s"], grid["origin_s"])[1]
    out = window_conditions(starts, anchors.t, grid["beat_s"], entries, t1, t2, ls, kp, fotf)
    q = chip_trust(c_lines, starts, FPS)
    out[Q_COMPILED] = [level(x, (Q_SPLIT,), (f"{Q_COMPILED} low", f"{Q_COMPILED} high")) for x in q]
    return out, {Q_COMPILED: [None if not math.isfinite(x) else float(x) for x in q]}


def trust_windows(ctx: Ctx, inp: TrackInput, anchors: C.Anchors, grid: dict) -> list[dict]:
    """trust_study's windows on the reference run (track_windows' steps on this run's rows and cycles): each window's
    Q inputs and the fold's per-window PL (trust_study.fold_lock), for the leave-one-track-out refits (add_trust)."""
    import trust_study as TS
    from drum_errors_study import edges
    from run_tracker_eval import WARMUP_S
    rows = np.genfromtxt(ctx.files["rows"], delimiter=",", names=True)
    t = rows["t_ms"] / 1000.0
    end = float(t[-1])
    det, _ = edges(rows)
    lag = HL.ONSET_S        # the onsets' known lag (trust_study takes it from detection_lag, which returns it)
    kicks = np.asarray([k for k in inp.kicks if WARMUP_S <= k <= end], float)
    snares = np.asarray([s for s in inp.snares if WARMUP_S <= s <= end], float)
    starts = C.window_starts(t - lag, end - lag)
    wins, _, _ = C.score_windows(rows, ctx.run.cycles, kicks, snares, det - lag, lag, grid["beat_s"], end)
    bt = [b.t for b in C.lock_boundaries(C.label_breaks(inp.kicks), inp.owner or [])]
    pl = TS.fold_lock(ctx.run.cycles, lag, anchors.t, bt, starts, end - lag, grid["beat_s"] / 4)
    for i, w in enumerate(wins):
        w["track"] = inp.name
        for r in READINGS:
            w[f"PL_{r}"] = float(pl[r][i])
    return wins


def add_trust(tracks: list[dict]) -> None:
    """The refit trust Qs (Q_REFITS: trust_study.loto_q on T3 and on PL, each track's maps fitted on the other
    tracks' windows) as conditions, matched to the study's windows by start; level low / high at Q_SPLIT, "" where the
    window has no Q. The chip's own Q (Q_COMPILED) is already there (track_conditions). Raw values in t["q"]."""
    import trust_study as TS
    tw = {t["track"]: t.pop("trust_windows") for t in tracks if "trust_windows" in t}
    if not tw:
        return
    TS.loto_q(tw)
    TS.loto_q(tw, "PL")
    for t in tracks:
        if t["track"] not in tw:
            continue
        by = {round(float(w["t0"]), 2): w for w in tw[t["track"]]}
        t.setdefault("q", {})
        for q in Q_REFITS:
            v = np.array([by.get(round(w0, 2), {}).get(q, math.nan) for w0 in t["starts"]], float)
            t["q"][q] = [None if not math.isfinite(x) else float(x) for x in v]
            t["conditions"][q] = [level(x, (Q_SPLIT,), (f"{q} low", f"{q} high")) for x in v]


def run_input(inp: TrackInput, exe: str, fps: float, tmpd: Path, shifts=SHIFTS, names=None,
              pre402_exe: str | None = None, restored_exe: str | None = None) -> dict:
    """One track: the reference run with its conditions and per-window records, and the shifted runs."""
    from blinky_scoring import adtof_refine as AR
    from run_tracker_eval import WARMUP_S
    names = list(names or FEATURES)
    if BASE not in names:
        raise ValueError(f"the base feature {BASE} must be scored")
    d0 = tmpd / inp.name
    d0.mkdir(parents=True, exist_ok=True)
    pcm0 = d0 / "in.pcm"
    inp.write_pcm(pcm0)
    anchors = C.pattern_anchors(inp.kicks, inp.snares)
    out: dict = {"track": inp.name, "style": inp.name.split("-")[0], "shifts": {}}
    klag = None
    for sh in shifts:
        d = d0 / f"shift{sh:+.2f}"
        d.mkdir(parents=True, exist_ok=True)
        pcm = d / "in.pcm"
        shift_s = shift_pcm(pcm0, pcm, shift_samples(sh))
        args, extra = base_args(d)
        s3d = extra["s3"]
        files = X.harness(exe, pcm, d, args, fps=fps)
        files.update(extra)
        run = X.load(files)
        end_a = float(len(run.f_rows)) / FPS
        kev = X.frame_numbers(run)[X.fw_event_rows(run, X.O_KICKS)] / FPS - shift_s
        kicks = np.asarray([k for k in inp.kicks if WARMUP_S <= k <= end_a], float)
        if klag is None:   # the kick events' measured lag, from the reference run (a property of the chip)
            chk = HL.known(kev[kev >= WARMUP_S], kicks, end_a - WARMUP_S, HL.KICK_EVENT_S, f"{inp.name} kick events")
            klag = chk.lag_s
            out["lag_kick_events"] = chk.as_dict()
            grid = AR.track_grid(np.asarray(inp.kicks), np.asarray(inp.snares), end_a)
            out["grid"] = {"bpm": grid["bpm"], "fit_within_12ms": grid["fit_within_12ms"],
                           "poor_fit": bool(grid["fit_within_12ms"] < C.GRID_FIT_FLAG)}
            fotf = C.four_on_the_floor(inp.kicks, grid["beat_s"], grid["origin_s"])
            out["four_on_the_floor"] = bool(fotf[1])
        ctx = Ctx(exe, pcm, d, fps, run, files, SX.read_dump(s3d), klag,
                  anchor_frames=(anchors.t + klag + shift_s) * FPS, restored_exe=restored_exe)
        full = sh == shifts[0]
        sc = score_shift(ctx, names, inp, anchors, shift_s, end_a, grid, full)
        if full:
            out["starts"] = sc["starts"]
            out["conditions"], out["q"] = track_conditions(ctx, inp, anchors, sc["starts"], grid,
                                                 float(np.genfromtxt(files["rows"], delimiter=",",
                                                                     names=True)["t_ms"][-1]) / 1000.0)
            out["n_anchors"] = int(len(anchors.t))
            out["trust_windows"] = trust_windows(ctx, inp, anchors, grid)
            if "restored" in ctx.cache:
                out["restored_check"] = ctx.cache["restored"]["check"]
                if pre402_exe:
                    out["pre402"] = pre402_check(pre402_exe, pcm, d / "pre402", fps, ctx.cache["restored"])
        out["shifts"][sh] = sc
        if "restored" in ctx.cache and not full:
            out.setdefault("restored_check_shifts", {})[sh] = ctx.cache["restored"]["check"]
        for ev in S3_SOURCES:
            if f"s3_source:{ev}" in ctx.cache:
                out.setdefault("s3_source_check", {})[f"{ev} {sh:+g}"] = ctx.cache[f"s3_source:{ev}"]["check"]
        for p in list(files.values()) + [s3d, pcm]:
            Path(p).unlink(missing_ok=True)
    return out


PRE402_FIELDS = ("ps_pred", "ps_choice", "ps_stored", "ps_last", "cc_mult", "cc_f", "cc_f1")


def trace_c_lines(path: Path) -> list[str]:
    return [ln for ln in Path(path).read_text().splitlines() if ln.startswith("C,")]


# What the two structures read from the rest of the tracker, as the signals trace shows it at each cycle call: the call
# itself (frame, back, period), S1's lock and switches, S3's repPred (S3's state), the kick-event total and the kick
# evidence's 8 fields (the kick gate's verdicts). Not compared: outputs the fixes since #402 changed that the
# structures never read (#421: repN on skipped cycles, the trust Q's fall, S2's agreement range).
PRE402_INPUTS = {"lock_period": X.O_L, "locked": X.O_LOCKED, "rep_pred": X.O_REP, "switches": X.O_SW,
                 "kick_events": X.O_KICKS}
KE_N = 8


def pre402_compare(old_c: list[str], new_c: list[str], fields: list[list[str]], late: int = 0) -> dict:
    """The restored build against the pre-#402 firmware, cycle call by cycle call: while both see the same inputs to
    the two structures (PRE402_INPUTS, the call and the kick evidence's fields), the pre-#402 trace's 7 removed fields
    (PRE402_FIELDS, after the mirror's 12) must equal the restored dump's, as printed. The comparison stops at the first
    call whose inputs differ (the fixes since #402, #421 and #431, change some cycles; the structures' states part from
    there) and says which input differed. late: compare each call with the restored dump `late` calls later (a must-fail
    mutant)."""
    n_same, mism, stop = 0, [], None
    for i, (a, b) in enumerate(zip(old_c, new_c)):
        ia, oa = a.split("|")
        ib, ob = b.split("|")
        oa, ob = oa.split(","), ob.split(",")
        diff = [k for k, j in PRE402_INPUTS.items() if oa[j] != ob[j]]
        if ia != ib:
            diff.insert(0, "call")
        if oa[19:19 + KE_N] != ob[X.KE_AT:X.KE_AT + KE_N]:
            diff.append("kick_evidence")
        if diff:
            stop = {"call": i, "differs": diff}
            break
        n_same += 1
        j = i + late
        if j >= len(fields):        # the mutant's index past the dump: no comparison (never a free "caught")
            continue
        got = fields[j]
        if got != oa[12:19]:
            mism.append((i, ia, dict(zip(PRE402_FIELDS, oa[12:19])), dict(zip(PRE402_FIELDS, got))))
    return {"compared": n_same, "calls": min(len(old_c), len(new_c)), "mismatch": mism, "stopped": stop}


def pre402_check(exe: str, pcm: Path, d: Path, fps: float, rest: dict) -> dict:
    """The pre-#402 firmware's harness (e58f70e^) on this audio against the restored build's run (rest: restored()'s
    result): pre402_compare, and its must-fail mutant (each call against the next one's fields)."""
    files = X.harness(exe, pcm, d, [], fps=fps)
    old_c = trace_c_lines(files["sig"])
    fields = [r["fields"] for r in rest["rows"]]
    res = pre402_compare(old_c, rest["sig_c"], fields)
    res["mutant_late_caught"] = bool(pre402_compare(old_c, rest["sig_c"], fields, late=1)["mismatch"])
    res["mismatch"] = res["mismatch"][:3]
    for p in files.values():
        Path(p).unlink(missing_ok=True)
    return res


def review_input(stem: str, ffmpeg: str) -> TrackInput:
    from blinky_scoring.drum_scoring import load_drum_labels
    from run_tracker_eval import CORPUS, DEVICE_LEVEL_DB, decode
    labels = load_drum_labels(CORPUS / "drums_human" / f"{stem}.drums.json", CORPUS / f"{stem}.onsets_consensus.json")
    return TrackInput(stem, lambda p: decode(ffmpeg, CORPUS / f"{stem}.mp3", p, DEVICE_LEVEL_DB),
                      list(labels.kicks), list(labels.snares), labels, C.owner_markers(CORPUS, stem))


def synthetic_input(name: str) -> TrackInput:
    import synth as S
    pcm, truth = S.scenario(name)
    return TrackInput(name, lambda p: pcm.tofile(p), list(truth.kicks), list(truth.snares), truth, None)


@C.names_track()
def study_track(stem: str, exe: str, fps: float, ffmpeg: str, shifts, pre402_exe: str | None,
                restored_exe: str | None, names=None) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        return run_input(review_input(stem, ffmpeg), exe, fps, Path(tmp), shifts, names, pre402_exe=pre402_exe,
                         restored_exe=restored_exe)


@C.names_track("synthetic {}")
def pre402_synthetic(name: str, exe: str, fps: float, restored_exe: str, pre402_exe: str | None) -> dict:
    """The restored build's checks on a synthetic scenario: equal to today's harness in every other output, and equal
    to the pre-#402 firmware in the removed fields while the cycles agree."""
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        p = d / "in.pcm"
        synthetic_input(name).write_pcm(p)
        args, extra = base_args(d / "base")
        files = X.harness(exe, p, d / "base", args, fps=fps)
        files.update(extra)
        ctx = Ctx(exe, p, d / "base", fps, X.load(files), files, SX.read_dump(extra["s3"]), HL.KICK_EVENT_S,
                  restored_exe=restored_exe)
        rest = restored(ctx)
        out = {"track": name, "restored_check": rest["check"]}
        if pre402_exe:
            out["pre402"] = pre402_check(pre402_exe, p, d / "pre402", fps, rest)
        return out


# --- statistics over tracks ------------------------------------------------------------------------------------------


def candidates(names) -> list[str]:
    return [n for n in names if FEATURES[n].candidate]


def pool(names) -> list[str]:
    """The candidates the ceilings, marginals and correlations choose among (not the references and unions)."""
    return [n for n in candidates(names) if FEATURES[n].pool]


def recs(t: dict) -> dict:
    return {n: f["rec"] for n, f in t["shifts"][SHIFTS_KEY(t)]["features"].items()}


def SHIFTS_KEY(t: dict):  # noqa: N802 (the reference shift's key)
    return next(iter(t["shifts"]))


def cond_mask(t: dict, cond: str, lev: str) -> np.ndarray:
    if cond not in t["conditions"]:            # a column this track lacks (the refit Qs need two tracks): no window
        return np.zeros(len(t["starts"]), bool)
    return np.array([x == lev for x in t["conditions"][cond]], bool)


def block_indices(n: int, block: int, boots: int, rng: np.random.Generator) -> np.ndarray:
    """(boots, n) window indices of a moving-block bootstrap of n windows in order: ceil(n / block) blocks of `block`
    consecutive windows each, starts uniform in [0, n - block], cut to n."""
    b = min(block, n)
    k = int(math.ceil(n / b))
    st = rng.integers(0, n - b + 1, size=(boots, k))
    return (st[:, :, None] + np.arange(b)[None, None, :]).reshape(boots, -1)[:, :n]


def block_weights(n: int, block: int, boots: int, rng: np.random.Generator) -> np.ndarray:
    """(boots, n) multiplicities of each window in block_indices' draws."""
    if n == 0:
        return np.zeros((boots, 0))
    idx = block_indices(n, block, boots, rng)
    w = np.zeros((boots, n))
    np.add.at(w, (np.repeat(np.arange(boots), n), idx.ravel()), 1.0)
    return w


def seed_of(*parts) -> int:
    return zlib.crc32("|".join(str(p) for p in parts).encode()) ^ SEED


def pair_cell(tracks: list[dict], a: str, b: str, mask_fn: Callable, reading: str, boots: int = BOOT,
              min_windows: int = MIN_WINDOWS, tag: str = "") -> dict:
    """a's micro PL minus b's on the windows mask_fn(track) selects that both count, per track (tracks with at least
    min_windows of them), the mean over tracks and its 95% interval: each track's windows resampled in blocks, the
    mean recomputed per draw."""
    per, draws = {}, []
    for t in tracks:
        r = recs(t)
        m = mask_fn(t) & usable(r[a], reading) & usable(r[b], reading)
        if m.sum() < min_windows:
            continue
        d = micro_pl(r[a], m, reading) - micro_pl(r[b], m, reading)
        if not math.isfinite(d):
            continue
        rng = np.random.default_rng(seed_of(a, b, tag, reading, t["track"]))
        wm = block_weights(len(m), BLOCK, boots, rng) * m[None, :]
        db = micro_pl_many(r[a], wm, reading) - micro_pl_many(r[b], wm, reading)
        lo, hi = np.nanpercentile(db, [2.5, 97.5]) if np.isfinite(db).any() else (math.nan, math.nan)
        per[t["track"]] = {"delta": d, "lo": float(lo), "hi": float(hi), "windows": int(m.sum())}
        draws.append(db)
    if not per:
        return {"n": 0, "mean": None, "lo": None, "hi": None, "up": 0, "down": 0, "per_track": per}
    mean_b = np.nanmean(np.vstack(draws), axis=0)
    lo, hi = np.nanpercentile(mean_b, [2.5, 97.5])
    vals = [v["delta"] for v in per.values()]
    return {"n": len(per), "mean": float(np.mean(vals)), "lo": float(lo), "hi": float(hi),
            "up": sum(v > 0 for v in vals), "down": sum(v < 0 for v in vals), "per_track": per}


def win_map(tracks: list[dict], names, reading: str = "f", boots: int = BOOT) -> dict:
    """{feature: {"cond: level": pair_cell against the fold}} over CONDITION_LEVELS, plus "all"."""
    out: dict = {}
    for n in names:
        if n == BASE:
            continue
        out[n] = {"all": pair_cell(tracks, n, BASE, lambda t: np.ones(len(t["starts"]), bool), reading, boots,
                                   tag="all")}
        for cond, lev in CONDITION_LEVELS:
            out[n][f"{cond}: {lev}"] = pair_cell(tracks, n, BASE, lambda t, c=cond, v=lev: cond_mask(t, c, v),
                                                 reading, boots, tag=f"{cond}:{lev}")
    return out


def present(r: dict, names, reading: str) -> list[str]:
    """The features that count any window of this track (one that never predicts has no span and scores nothing: it
    is left out of the track's combinations rather than emptying the windows every feature shares)."""
    return [n for n in names if usable(r[n], reading).any()]


def common_mask(r: dict, names, reading: str) -> np.ndarray:
    m = np.ones(len(r[names[0]]["scored"]), bool)
    for n in names:
        m &= usable(r[n], reading)
    return m


def correlations(tracks: list[dict], names, reading: str = "f") -> dict:
    """Mean over tracks (Fisher's z) of the Pearson correlation of the per-window PL on the windows all score."""
    k = len(names)
    z = [[[] for _ in range(k)] for _ in range(k)]
    for t in tracks:
        r = recs(t)
        here = present(r, names, reading)
        if not here:
            continue
        m = common_mask(r, here, reading)
        s = np.array([window_score(r[n], reading)[m] if n in here else np.zeros(int(m.sum())) for n in names])
        for i in range(k):
            for j in range(k):
                if names[i] not in here or names[j] not in here or m.sum() < 3 or np.std(s[i]) == 0 \
                        or np.std(s[j]) == 0:
                    continue
                c = float(np.corrcoef(s[i], s[j])[0, 1])
                z[i][j].append(math.atanh(max(-0.999999, min(0.999999, c))))
    return {"names": list(names), "r": [[math.tanh(float(np.mean(z[i][j]))) if z[i][j] else None for j in range(k)]
                                        for i in range(k)], "tracks": [[len(z[i][j]) for j in range(k)]
                                                                       for i in range(k)]}


def combined(r: dict, names, choice: np.ndarray, m: np.ndarray, reading: str) -> float:
    """The micro PL of the combination that takes, in each window of m, the counts (real and every draw's) of the
    feature choice[w] indexes."""
    w = len(m)
    cnt = np.zeros((3, w))
    dr = np.zeros_like(r[names[0]]["draws"])
    for k, n in enumerate(names):
        sel = m & (choice == k)
        cnt[:, sel] = r[n]["cnt"][:, sel]
        dr[:, :, sel] = r[n]["draws"][:, :, sel]
    rec = {"cnt": cnt, "draws": dr, "scored": m.copy(), "anchored": m.copy()}
    return micro_pl(rec, m, "f")   # m already holds the reading's windows


def hindsight_choice(r: dict, names, m: np.ndarray, reading: str) -> np.ndarray:
    """Per window the feature with the highest per-window PL (ties to the earlier name); -1 outside m."""
    s = np.array([window_score(r[n], reading) for n in names])
    s = np.where(np.isfinite(s), s, -np.inf)
    ch = np.argmax(s, axis=0)
    return np.where(m, ch, -1)


def past_windows(starts, k: int, lookback: float | None) -> np.ndarray:
    """The windows a choice at window k may read: those that ended by its start (PAST_RULE "ended"), within the last
    lookback s. The mutant "overlap" reads every earlier window, the three still running included."""
    st = np.asarray(starts, float)
    if PAST_RULE == "ended":
        m = st + C.WIN_S <= st[k] + C.EPS_T
    elif PAST_RULE == "overlap":
        m = np.arange(len(st)) < k
    else:
        raise ValueError(PAST_RULE)
    if lookback is not None:
        m &= st >= st[k] - lookback - C.EPS_T
    return m


def causal_choice(r: dict, names, m: np.ndarray, starts, lookback: float | None, reading: str) -> np.ndarray:
    """Per window of m the feature with the highest micro PL over its past windows (past_windows, within m); the
    first name (the fold) where no past window has a finite score; ties to the earlier name."""
    ch = np.full(len(m), -1)
    for k in np.flatnonzero(m):
        past = past_windows(starts, k, lookback) & m
        best, bi = -math.inf, 0
        if past.any():
            for i, n in enumerate(names):
                v = micro_pl(r[n], past, reading)
                if math.isfinite(v) and v > best:
                    best, bi = v, i
        ch[k] = bi
    return ch


def ceilings_track(t: dict, names, reading: str, lookbacks=LOOKBACKS_S) -> dict:
    """One track: on the windows every feature counts, the fold's and each feature's micro PL, the hindsight oracle's
    and each causal rule's, and which feature each picked how often."""
    r = recs(t)
    every = list(names)
    names = present(r, every, reading)
    m = common_mask(r, names, reading)
    single = {n: micro_pl(r[n], m, reading) if n in names else float("nan") for n in every}

    def share(ch):
        return {n: float(np.mean(ch[m] == names.index(n))) if (m.any() and n in names) else 0.0 for n in every}
    hc = hindsight_choice(r, names, m, reading)
    out = {"windows": int(m.sum()), "absent": [n for n in every if n not in names], "single": single,
           "hindsight": combined(r, names, hc, m, reading), "oracle_mean": oracle_mean(r, names, m, reading),
           "single_mean": {n: (oracle_mean(r, [n], m, reading) if n in names else float("nan")) for n in every},
           "hindsight_share": share(hc), "causal": {},
           "causal_share": {}}
    for lb in lookbacks:
        cc = causal_choice(r, names, m, t["starts"], lb, reading)
        key = "all" if lb is None else f"{lb:g}s"
        out["causal"][key] = combined(r, names, cc, m, reading)
        out["causal_share"][key] = share(cc)
    return out


def oracle_mean(r: dict, names, m: np.ndarray, reading: str) -> float:
    """The mean over the windows of m of the best per-window PL among names: what the hindsight oracle maximises, so
    removing a feature can never raise it (the micro PL of the oracle's choice can rise: the per-window choice pools
    counts it did not maximise)."""
    if not m.any():
        return float("nan")
    s = np.array([window_score(r[n], reading) for n in names])
    s = np.where(np.isfinite(s), s, -np.inf).max(axis=0)
    return float(np.mean(np.where(np.isfinite(s), s, 0.0)[m]))


def marginal_track(t: dict, names, reading: str, lookback: float | None = MARGINAL_LOOKBACK) -> dict:
    """Per feature: the ceiling with every feature minus the ceiling without it, on the windows every feature counts:
    hindsight (oracle_mean, >= 0 by construction), hindsight_micro (the micro PL of the oracle's choice, as the
    ceilings table reports it; not monotone) and causal at lookback (micro; may be negative)."""
    r = recs(t)
    every = list(names)
    names = present(r, every, reading)
    m = common_mask(r, names, reading)
    full_o = oracle_mean(r, names, m, reading)
    full_h = combined(r, names, hindsight_choice(r, names, m, reading), m, reading)
    full_c = combined(r, names, causal_choice(r, names, m, t["starts"], lookback, reading), m, reading)
    out = {n: {"hindsight": 0.0, "hindsight_micro": 0.0, "causal": 0.0}
           for n in every if n not in names}                                         # absent: removing it changes nothing
    for n in names:
        rest = [x for x in names if x != n]
        if not rest:
            out[n] = {"hindsight": full_o, "hindsight_micro": full_h, "causal": full_c}
            continue
        o = oracle_mean(r, rest, m, reading)
        h = combined(r, rest, hindsight_choice(r, rest, m, reading), m, reading)
        c = combined(r, rest, causal_choice(r, rest, m, t["starts"], lookback, reading), m, reading)
        out[n] = {"hindsight": full_o - o, "hindsight_micro": full_h - h, "causal": full_c - c}
    return out


def shift_table(tracks: list[dict], names) -> dict:
    """Per feature: the mean over tracks of PL_f at each shift, and the spread (max - min over shifts) per track."""
    out: dict = {}
    for n in names:
        at = {}
        spread = {}
        for t in tracks:
            v = [t["shifts"][s]["features"][n]["PL"]["f"] for s in t["shifts"]]
            v = [x for x in v if x is not None and math.isfinite(x)]
            if len(v) == len(t["shifts"]):
                spread[t["track"]] = max(v) - min(v)
            for s in t["shifts"]:
                at.setdefault(s, []).append(t["shifts"][s]["features"][n]["PL"]["f"])
        out[n] = {"mean_at": {s: float(np.nanmean(np.asarray(v, float))) for s, v in at.items()},
                  "spread": spread, "spread_mean": float(np.mean(list(spread.values()))) if spread else None}
    return out


def stability_table(tracks: list[dict], names) -> dict:
    out = {}
    for n in names:
        fl, un, tau, nl, ls = [], [], [], 0, []
        for t in tracks:
            f = t["shifts"][SHIFTS_KEY(t)]["features"][n]
            fl.append(f["stability"]["flips_per_min"])
            un += f["stability"]["unlocked_s"]
            for x in f["relock"]:
                if x is not None:
                    tau.append(x["tau"])
                    nl += not x["locked"]
            a, b = f["lock_share"]
            if b:
                ls.append(a / b)
        sg = [t["shifts"][SHIFTS_KEY(t)]["features"][n].get("signal") for t in tracks]
        sg = [x for x in sg if x is not None]

        def sgm(k, sg=sg):
            v = [x[k] for x in sg if x[k] is not None]
            return float(np.mean(v)) if v else None
        out[n] = {"signal_locked_share": sgm("locked_share"), "signal_flips_per_min": sgm("flips_per_min"),
                  "signal_flicker": sgm("flicker"),
                  "flips_per_min": float(np.nanmean(fl)) if fl else None,
                  "unlocked_mean_s": float(np.mean(un)) if un else None, "unlocked_n": len(un),
                  "tau_mean_s": float(np.mean(tau)) if tau else None, "boundaries": len(tau), "not_locked": nl,
                  "lock_share": float(np.mean(ls)) if ls else None}
    return out


def own_rows(tracks: list[dict], names) -> dict:
    """Per feature: its own micro PL (mean over tracks) and the paired verdict row against the fold (verdict.summarize
    over the per-track deltas on the windows both count)."""
    out = {}
    for n in names:
        row = {}
        for rd in READINGS:
            own = [t["shifts"][SHIFTS_KEY(t)]["features"][n]["PL"][rd] for t in tracks]
            row[f"own_{rd}"] = float(np.nanmean(np.asarray(own, float)))
            if n != BASE:
                row[f"vs_fold_{rd}"] = V.summarize(pair_deltas(tracks, BASE, n, rd))
        out[n] = row
    return out


def pair_deltas(tracks: list[dict], a: str, b: str, rd: str) -> dict:
    """Per track, b's micro PL minus a's on the windows both count (None where either counts none)."""
    d = {}
    for t in tracks:
        r = recs(t)
        m = usable(r[b], rd) & usable(r[a], rd)
        x = micro_pl(r[b], m, rd) - micro_pl(r[a], m, rd)
        d[t["track"]] = x if math.isfinite(x) else None
    return d


# --- the snare memory by PL: the pre-registered rows (plan 4.28, 7 item 5; registered before any number) -----------
# Each row is (A, B): B's PL minus A's per track on the windows both count, verdict.summarize over tracks.
SNARE_PRIMARY = {
    "P1 the old bar by PL: the cycle choice on snare D against it on the high band": ("cc_high", "cc_snareD"),
    "P2 beside the kick memory: S3's kick 1x united with the snare cycle choice, against the kick 1x": ("1x", "1x+cc_snareD"),
}
SNARE_SECONDARY = {
    "S1 1x: snare D against the high band": ("1x_high", "1x_snareD"),
    "S2 table: snare D against the high band": ("ps_table_high", "ps_table_snareD"),
    "S3 the kick 1x united with the snare 1x, against the kick 1x": ("1x", "1x+1x_snareD"),
    "S4 K united with the snare cycle choice, against K_snare": ("K_snare", "K+cc_snareD"),
    "S5 the snare 1x against the fold": (BASE, "1x_snareD"),
    "S6 the snare table against the fold": (BASE, "ps_table_snareD"),
    "S7 the snare cycle choice against the fold": (BASE, "cc_snareD"),
}


# The combination (plan 4.29; registered before any number): against the best fixed predictor, K_snare.
VOTE_PRIMARY = {
    "P1 the equal vote against K_snare": ("K_snare", "V_eq"),
    "P2 the fixed-share vote against K_snare": ("K_snare", "V_share"),
}
VOTE_SECONDARY = {
    "S1 the equal vote against the fold": (BASE, "V_eq"),
    "S2 the fixed-share vote against the fold": (BASE, "V_share"),
    "S3 what the adaptation adds: fixed share against equal": ("V_eq", "V_share"),
}


def snare_rows(tracks: list[dict], names) -> dict | None:
    return paired_rows(tracks, names, SNARE_PRIMARY, SNARE_SECONDARY)


def vote_rows(tracks: list[dict], names) -> dict | None:
    """Plan 4.29's rows, with its screen rule per candidate (does it go to the box: above K_snare on both means) and
    the vote's mean weights per track."""
    out = paired_rows(tracks, names, VOTE_PRIMARY, VOTE_SECONDARY)
    if out is None:
        return None
    out["to_the_box"] = [r["b"] for r in out["primary"].values() if r["f"]["mean"] > 0 and r["u"]["mean"] > 0]
    out["weights"] = {t["track"]: t["shifts"][SHIFTS_KEY(t)]["features"]["V_share"].get("signal", {}).get("weights")
                      for t in tracks if "shifts" in t}
    return out


def paired_rows(tracks: list[dict], names, primary: dict, secondary: dict) -> dict | None:
    """The pre-registered rows. Primary: Holm over the two rows within each reading; a row reads gain or loss only
    when PL_f and PL_u both decide it (verdict.primary_reading). Secondary: BH within each reading, never gain or loss.
    Beside each primary row, descriptive only: the tracks down (a later investigation, never a veto: mean gain across
    styles wins) and the mean over the tracks that aren't four-on-the-floor."""
    need = {x for a, b in list(primary.values()) + list(secondary.values()) for x in (a, b)}
    if not need <= set(names):
        return None
    out: dict = {"primary": {}, "secondary": {}}
    for fam, rows, adjust in (("primary", primary, V.holm), ("secondary", secondary, V.bh)):
        s = {rd: {k: V.summarize(pair_deltas(tracks, a, b, rd)) for k, (a, b) in rows.items()} for rd in READINGS}
        adj = {rd: adjust({k: s[rd][k]["p_two_sided"] for k in rows}) for rd in READINGS}
        for k, (a, b) in rows.items():
            row = {"a": a, "b": b, "f": s["f"][k], "u": s["u"][k], "adj_f": adj["f"][k], "adj_u": adj["u"][k]}
            if fam == "primary":
                row["reading"] = V.primary_reading(s["f"][k], s["u"][k], adj["f"][k], adj["u"][k])
                row["down"] = sorted(t for t, v in s["f"][k]["per_track"].items() if v < 0)
                n4 = [v for t in tracks if not t.get("four_on_the_floor")
                      for tr, v in s["f"][k]["per_track"].items() if tr == t["track"]]
                row["non_4otf_mean_f"] = float(np.mean(n4)) if n4 else None
            else:
                row["reading"] = {rd: V.secondary_reading(s[rd][k], adj[rd][k]) for rd in READINGS}
            out[fam][k] = row
    return out


# --- group marginals (plan 7 item 8, the first step): whole families out of the pool ----------------------------
# Every pool feature in exactly one family (test_contribution_study checks the partition).
FAMILIES = {
    "fold": ("fold", "fold_pf", "fold_H2", "fold_int"),
    "period": ("fold_S1", "fold_S1_exact", "fold_vote"),
    "S3 kick memory": ("1x", "1x_ng", "1x_slot", "1x_pump", "1x_H2"),
    "kick events and K": ("sfold_kicks", "sfold_kicks_ng", "sfold_pump", "K", "K_freeze", "K_hold"),
    "snare": ("sfold_snareD", "K_snare", "1x_snareD", "ps_table_snareD", "cc_snareD"),
    "onsets": ("sfold_onsets",),
    "restored": ("cc_chosen", "ps_table", "ps_chosen"),
}


def families(names) -> dict[str, list[str]]:
    """FAMILIES restricted to the pool features of this run (a family with none left out)."""
    pl = set(pool(names))
    out = {k: [n for n in v if n in pl] for k, v in FAMILIES.items()}
    return {k: v for k, v in out.items() if v}


def ceiling_of(r: dict, names, m: np.ndarray, starts, reading: str, lookback: float | None) -> dict:
    """The three ceilings of a set of features on the windows of m: hindsight (oracle_mean), its micro PL, causal."""
    if not names:
        return {"hindsight": float("nan"), "hindsight_micro": float("nan"), "causal": float("nan")}
    return {"hindsight": oracle_mean(r, names, m, reading),
            "hindsight_micro": combined(r, names, hindsight_choice(r, names, m, reading), m, reading),
            "causal": combined(r, names, causal_choice(r, names, m, starts, lookback, reading), m, reading)}


def family_rest(here: list[str], members) -> list[str]:
    """The features left when a whole family is out (every member, not one: the leave-one-out row is marginal_track)."""
    return [n for n in here if n not in members]


def group_marginal_track(t: dict, fams: dict[str, list[str]], reading: str,
                         lookback: float | None = MARGINAL_LOOKBACK) -> dict:
    """One track, on the windows every pool feature counts (one fixed mask for every set): per family the ceiling
    with every family minus the ceiling without it (removed), the family's own ceiling (alone), and per pair of
    families the hindsight ceiling of the two together less the better of the two alone (complementarity, >= 0). The
    causal rule falls back to the first remaining feature in list order (the fold, or the first left without it)."""
    r = recs(t)
    every = [n for v in fams.values() for n in v]
    here = present(r, every, reading)
    m = common_mask(r, here, reading)
    full = ceiling_of(r, here, m, t["starts"], reading, lookback)
    out: dict = {"windows": int(m.sum()), "full": full, "removed": {}, "alone": {}, "pair": {}}
    for k, v in fams.items():
        rest = family_rest(here, v)
        alone = [n for n in here if n in v]
        wo = ceiling_of(r, rest, m, t["starts"], reading, lookback)
        out["removed"][k] = {x: (full[x] - wo[x]) if rest else full[x] for x in full}
        out["alone"][k] = ceiling_of(r, alone, m, t["starts"], reading, lookback)
    ks = list(fams)
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            both = [n for n in here if n in fams[a] or n in fams[b]]
            best = max((out["alone"][x]["hindsight"] for x in (a, b) if math.isfinite(out["alone"][x]["hindsight"])),
                       default=float("nan"))
            out["pair"][f"{a} + {b}"] = oracle_mean(r, both, m, reading) - best if both else float("nan")
    return out


def group_rows(tracks: list[dict], names) -> dict:
    """group_marginal_track over the tracks, per reading: means over tracks and the per-track values."""
    fams = families(names)
    out: dict = {"families": fams}
    for rd in READINGS:
        per = {t["track"]: group_marginal_track(t, fams, rd) for t in tracks}
        g = list(per.values())

        def mean(fn):
            v = [fn(x) for x in g]
            v = [x for x in v if x is not None and math.isfinite(x)]
            return float(np.mean(v)) if v else None
        out[rd] = {"full": {x: mean(lambda p, x=x: p["full"][x]) for x in ("hindsight", "hindsight_micro", "causal")},
                   "removed": {k: {x: mean(lambda p, k=k, x=x: p["removed"][k][x])
                                   for x in ("hindsight", "hindsight_micro", "causal")} for k in fams},
                   "alone": {k: {x: mean(lambda p, k=k, x=x: p["alone"][k][x])
                                 for x in ("hindsight", "hindsight_micro", "causal")} for k in fams},
                   "pair": {k: mean(lambda p, k=k: p["pair"][k]) for k in g[0]["pair"]} if g else {},
                   "per_track": per}
    return out


# --- the report ------------------------------------------------------------------------------------------------------


def f3(v) -> str:
    return "-" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:+.3f}"


def cellstr(c: dict) -> str:
    if not c or c.get("mean") is None:
        return "-"
    sig = "*" if (c["lo"] > 0 or c["hi"] < 0) else " "
    return f"{c['mean']:+.3f}{sig}"


def analyse(tracks: list[dict], names, boots: int = BOOT) -> dict:
    cands = pool(names)
    out = {"own": own_rows(tracks, names), "win_map": {rd: win_map(tracks, names, rd, boots) for rd in READINGS},
           "correlation": correlations(tracks, cands, "f"), "stability": stability_table(tracks, names),
           "shifts": shift_table(tracks, names)}
    ce = {rd: [ceilings_track(t, cands, rd) for t in tracks] for rd in READINGS}
    out["ceilings"] = {rd: {"per_track": {t["track"]: c for t, c in zip(tracks, ce[rd])}} for rd in READINGS}
    for rd in READINGS:
        cs = ce[rd]
        agg = {"fold": float(np.nanmean([c["single"][BASE] for c in cs])),
               "best_single_per_track": float(np.nanmean([max((v for v in c["single"].values() if math.isfinite(v)),
                                                              default=math.nan) for c in cs])),
               "single_means": {n: float(np.nanmean([c["single"][n] for c in cs])) for n in cands},
               "hindsight": float(np.nanmean([c["hindsight"] for c in cs])),
               "oracle_mean": float(np.nanmean([c["oracle_mean"] for c in cs])),
               "fold_mean": float(np.nanmean([c["single_mean"][BASE] for c in cs])),
               "causal": {k: float(np.nanmean([c["causal"][k] for c in cs])) for k in cs[0]["causal"]},
               "hindsight_share": {n: float(np.nanmean([c["hindsight_share"][n] for c in cs])) for n in cands},
               "causal_share": {k: {n: float(np.nanmean([c["causal_share"][k][n] for c in cs])) for n in cands}
                                for k in cs[0]["causal"]}}
        agg["best_fixed"] = max(agg["single_means"], key=agg["single_means"].get)
        out["ceilings"][rd].update(agg)
    mg = {rd: [marginal_track(t, cands, rd) for t in tracks] for rd in READINGS}
    out["marginal"] = {rd: {n: {"hindsight": float(np.nanmean([m[n]["hindsight"] for m in mg[rd]])),
                                "hindsight_micro": float(np.nanmean([m[n]["hindsight_micro"] for m in mg[rd]])),
                                "causal": float(np.nanmean([m[n]["causal"] for m in mg[rd]])),
                                "per_track": {t["track"]: m[n] for t, m in zip(tracks, mg[rd])}} for n in cands}
                       for rd in READINGS}
    out["groups"] = group_rows(tracks, names)
    out["snare"] = snare_rows(tracks, names)
    out["vote"] = vote_rows(tracks, names)
    return out


def restored_rows(tracks: list[dict], names, an: dict, boots: int = BOOT) -> dict:
    """The restored structures against the current architecture: the fold (the chip) and the best current single
    feature by mean (sfold_kicks in the provisional PL run), per condition, with the cells whose interval excludes 0."""
    cur = [n for n in pool(names) if FEATURES[n].group not in ("restored", "snare memory")]
    best = max(cur, key=lambda n: an["own"][n]["own_f"])
    out = {"best_current": best}
    for n in [x for x in names if FEATURES[x].group == "restored"]:
        wm = an["win_map"]["f"][n]
        vs_best = {"all": pair_cell(tracks, n, best, lambda t: np.ones(len(t["starts"]), bool), "f", boots,
                                    tag="best")}
        for cond, lev in CONDITION_LEVELS:
            vs_best[f"{cond}: {lev}"] = pair_cell(tracks, n, best, lambda t, c=cond, v=lev: cond_mask(t, c, v), "f", boots,
                                                  tag=f"best:{cond}:{lev}")
        out[n] = {"wins_vs_fold": [k for k, c in wm.items() if c.get("mean") is not None and c["lo"] > 0],
                  "wins_vs_best": [k for k, c in vs_best.items() if c.get("mean") is not None and c["lo"] > 0],
                  "vs_best": vs_best,
                  "tracks_up_vs_fold": [k for k, v in wm["all"]["per_track"].items() if v["lo"] > 0],
                  "tracks_up_vs_best": [k for k, v in vs_best["all"]["per_track"].items() if v["lo"] > 0]}
    return out


def report(tracks: list[dict], names, an: dict, rest: dict, parity: dict) -> str:
    L: list[str] = []
    cands = pool(names)
    L.append(f"CONTRIBUTION (plan 4.28), HOST-HARNESS SCREENING: {len(tracks)} complete reviews, PL at h = 1 (rot-16ths, "
             f"micro), the harness's cycles; shifts {', '.join(f'{s:+g}' for s in tracks[0]['shifts'])} frames. A "
             "screen for the combination stage's candidates: only the chips confirm a result (owner, 2026-12-09)")
    L.append("")
    L.append("FEATURES (pool: in the ceilings, marginals and correlations; ref: scored and paired only):")
    for n in names:
        f = FEATURES[n]
        L.append(f"  {n:15s} {f.group:12s} {f.lag:9s} {'pool' if n in cands else 'ref ':4s} {f.doc}")
    L.append("")
    L.append(f"RESTORED CHECKS: {parity['summary']}")
    L.append("")
    L.append("OWN PL (mean over tracks) and against the fold (per-track deltas, verdict.summarize):")
    for n in names:
        r = an["own"][n]
        line = f"  {n:15s} own f {f3(r['own_f'])} u {f3(r['own_u'])}"
        if n != BASE:
            line += f"   vs fold f: {V.line(r['vs_fold_f'])}"
        L.append(line)
    for rd in READINGS:
        L.append("")
        L.append(f"WIN MAP (PL_{rd}): feature minus the fold per condition, mean over tracks (* : the 95% block-"
                 f"bootstrap interval excludes 0: windows resampled within each track, the 18 tracks held fixed, so "
                 f"it is narrower than the verdict's interval over tracks; tracks need {MIN_WINDOWS} windows in the "
                 f"condition)")
        keys = ["all"] + [f"{c}: {v}" for c, v in CONDITION_LEVELS]
        for k in keys:
            n_tr = [an["win_map"][rd][n][k]["n"] for n in names if n != BASE]
            L.append(f"  {k:22s} (tracks {max(n_tr) if n_tr else 0:2d}) " + " ".join(
                f"{n}={cellstr(an['win_map'][rd][n][k])}" for n in names if n != BASE))
    L.append("")
    L.append("PER TRACK (PL_f, feature minus the fold, * : the track's block-bootstrap interval excludes 0):")
    for t in tracks:
        cells = []
        for n in names:
            if n == BASE:
                continue
            v = an["win_map"]["f"][n]["all"]["per_track"].get(t["track"])
            cells.append(f"{n}={'-' if v is None else f3(v['delta']) + ('*' if v['lo'] > 0 or v['hi'] < 0 else '')}")
        L.append(f"  {t['track']:28s} " + " ".join(cells))
    L.append("")
    cr = an["correlation"]
    L.append("ERROR CORRELATION (per-window PL_f, Pearson, mean over tracks by Fisher z; windows every feature counts):")
    L.append("  " + " " * 15 + " ".join(f"{n[:7]:>7s}" for n in cr["names"]))
    for i, n in enumerate(cr["names"]):
        L.append(f"  {n:15s}" + " ".join(f"{(v if v is not None else float('nan')):7.2f}" for v in cr["r"][i]))
    for rd in READINGS:
        ce = an["ceilings"][rd]
        L.append("")
        L.append(f"CEILINGS (PL_{rd}, mean over tracks, windows every candidate counts; the oracle feature excluded):")
        L.append(f"  fold {f3(ce['fold'])}  best fixed feature {ce['best_fixed']} {f3(ce['single_means'][ce['best_fixed']])}"
                 f"  best single per track (hindsight) {f3(ce['best_single_per_track'])}")
        L.append(f"  hindsight oracle (best feature per window) {f3(ce['hindsight'])}; its own objective, the mean "
                 f"per-window PL: {f3(ce['oracle_mean'])} (the fold's {f3(ce['fold_mean'])})")
        L.append("  causal (best micro PL over the windows ended within the lookback): " +
                 "  ".join(f"{k} {f3(v)}" for k, v in ce["causal"].items()))
        L.append("  share of windows picked, hindsight (a tie goes to the feature listed first): " + ", ".join(f"{n} {v:.2f}" for n, v in
                                                                     ce["hindsight_share"].items()))
        L.append(f"  share picked, causal {MARGINAL_LOOKBACK:g}s: " + ", ".join(
            f"{n} {v:.2f}" for n, v in ce["causal_share"][f"{MARGINAL_LOOKBACK:g}s"].items()))
        L.append(f"MARGINAL (PL_{rd}: ceiling with every candidate minus without this one; hindsight (the mean "
                 f"per-window PL, >= 0) / hindsight micro (not monotone) / causal {MARGINAL_LOOKBACK:g}s (micro)):")
        for n in cands:
            m = an["marginal"][rd][n]
            L.append(f"  {n:15s} {f3(m['hindsight'])} / {f3(m['hindsight_micro'])} / {f3(m['causal'])}")
    L.append("")
    L.append("STABILITY AND REPEATABILITY (shift 0; spread = max - min of PL_f over the shifts, mean over tracks):")
    for n in names:
        s, sh = an["stability"][n], an["shifts"][n]
        L.append(f"  {n:15s} flips/min {f3(s['flips_per_min'])}  unlocked {f3(s['unlocked_mean_s'])} s "
                 f"(n {s['unlocked_n']})  tau@breaks {f3(s['tau_mean_s'])} s (n {s['boundaries']}, not locked "
                 f"{s['not_locked']})  lock share {f3(s['lock_share'])}  chip lock (K rows): locked "
                 f"{f3(s['signal_locked_share'])} flips/min {f3(s['signal_flips_per_min'])}  flicker "
                 f"{f3(s['signal_flicker'])}  spread "
                 f"{f3(sh['spread_mean'])}  PL_f by shift "
                 + " ".join(f"{k:+g}:{f3(v)}" for k, v in sh["mean_at"].items()))
    L.append("")
    L.append(f"RESTORED vs the current architecture (the fold, and the best current single feature by own PL_f: "
             f"{rest['best_current']}); conditions where the 95% interval is above 0:")
    for n, v in rest.items():
        if n == "best_current":
            continue
        L.append(f"  {n}: beats the fold in {v['wins_vs_fold'] or 'none'}; beats {rest['best_current']} in "
                 f"{v['wins_vs_best'] or 'none'}")
        L.append(f"    tracks up vs the fold: {v['tracks_up_vs_fold'] or 'none'}; vs {rest['best_current']}: "
                 f"{v['tracks_up_vs_best'] or 'none'}")
        L.append("    vs " + rest["best_current"] + ": " + " ".join(f"{k}={cellstr(c)}" for k, c in v["vs_best"].items()))
    L += report_groups(an["groups"])
    if an.get("snare"):
        L += report_snare(an["snare"])
    if an.get("vote"):
        L += report_vote(an["vote"])
    return "\n".join(L)


def report_groups(g: dict) -> list[str]:
    L = ["", "GROUP MARGINALS (plan 7 item 8; one fixed window mask per track: the windows every pool feature counts):"]
    for k, v in g["families"].items():
        L.append(f"  {k:18s} {', '.join(v)}")
    for rd in READINGS:
        x = g[rd]
        fu = x["full"]
        L.append(f"  PL_{rd}: every family: hindsight {f3(fu['hindsight'])} / micro {f3(fu['hindsight_micro'])} / causal "
                 f"{MARGINAL_LOOKBACK:g}s {f3(fu['causal'])}")
        L.append(f"  {'family':18s} {'removed: hindsight / micro / causal':38s} alone: hindsight / micro / causal")
        for k in g["families"]:
            a, b = x["removed"][k], x["alone"][k]
            L.append(f"  {k:18s} {f3(a['hindsight'])} / {f3(a['hindsight_micro'])} / {f3(a['causal'])}"
                     f"{'':16s} {f3(b['hindsight'])} / {f3(b['hindsight_micro'])} / {f3(b['causal'])}")
        L.append(f"  complementarity (PL_{rd}, hindsight: two families together less the better alone):")
        for k, v in sorted(x["pair"].items(), key=lambda kv: -(kv[1] if kv[1] is not None else -9)):
            L.append(f"    {k:40s} {f3(v)}")
    return L


def report_vote(vo: dict) -> list[str]:
    L = report_rows("THE EVIDENCE VOTE (plan 4.29; pre-registered rows, B minus A per track):", vo)
    L.append(f"  Screen rule (above K_snare on both means): to the box: {', '.join(vo['to_the_box']) or 'none'}")
    L.append("  V_share's mean weights per track (" + ", ".join(VOTE_SOURCES) + "):")
    for k, w in vo["weights"].items():
        L.append(f"    {k:28s} " + (" ".join(f"{w[s]:.2f}" for s in VOTE_SOURCES) if w else "-"))
    return L


def report_snare(sn: dict) -> list[str]:
    return report_rows("THE SNARE MEMORY BY PL (plan 4.28, 7 item 5; pre-registered rows, B minus A per track):", sn)


def report_rows(title: str, sn: dict) -> list[str]:
    L = ["", title]
    for k, r in sn["primary"].items():
        L.append(f"  {k} ({r['b']} - {r['a']}): {r['reading']}")
        for rd in READINGS:
            L.append(f"    PL_{rd}: {V.line(r[rd])}; Holm p {f3(r['adj_' + rd])}")
        L.append(f"    tracks down (PL_f; a later investigation, not a veto): {r['down'] or 'none'}; mean over the "
                 f"non-four-on-the-floor tracks {f3(r['non_4otf_mean_f'])}")
    for k, r in sn["secondary"].items():
        L.append(f"  {k} ({r['b']} - {r['a']}): PL_f {r['reading']['f']}; PL_u {r['reading']['u']}")
        L.append(f"    PL_f: {V.line(r['f'])}")
    return L


def parity_summary(tracks: list[dict], synth: list[dict]) -> dict:
    """The restored build's checks: every other output equal to today's harness (every review, every shift, the
    scenarios), and the removed fields equal to the pre-#402 firmware's while the cycles agree, with the late mutant
    caught on at least one run."""
    runs = tracks + synth
    differs = {x["track"]: x["restored_check"]["differs"] for x in runs if x.get("restored_check", {}).get("differs")}
    for t in tracks:
        for sh, chk in t.get("restored_check_shifts", {}).items():
            if chk["differs"]:
                differs[f"{t['track']} {sh:+g}"] = chk["differs"]
    s3src = {f"{t['track']} {k}": c["differs"] for t in tracks for k, c in t.get("s3_source_check", {}).items()
             if c["differs"]}
    n_s3src = sum(len(t.get("s3_source_check", {})) for t in tracks)
    n_calls = sum(x.get("restored_check", {}).get("calls", 0) for x in runs)
    pr = [x for x in runs if "pre402" in x]
    bad = {x["track"]: x["pre402"]["mismatch"][:1] for x in pr if x["pre402"]["mismatch"]}
    compared = sum(x["pre402"]["compared"] for x in pr)
    total = sum(x["pre402"]["calls"] for x in pr)
    caught = sum(x["pre402"]["mutant_late_caught"] for x in pr)
    stops: dict = {}
    for x in pr:
        for k in (x["pre402"].get("stopped") or {}).get("differs", ["end of run"]):
            stops[k] = stops.get(k, 0) + 1
    ok = not differs and not s3src and (not pr or (not bad and caught > 0 and compared > 0))
    text = (f"the restored build equals today's harness in every other output on {len(runs)} runs ({n_calls} cycle "
            f"calls)" + (f", DIFFERS on {differs}" if differs else "") + "; ")
    if n_s3src:
        text += (f"the snare memory runs (S3 on snare D or the high band, couplings replayed) move nothing else on "
                 f"{n_s3src} runs" + (f", DIFFER on {s3src}" if s3src else "") + "; ")
    if pr:
        text += (f"its removed fields equal the pre-#402 firmware's on {compared} of {total} cycle calls compared "
                 f"(until the cycles differ) over {len(pr)} runs: " + ("all equal" if not bad else f"MISMATCH on "
                 f"{sorted(bad)}") + f"; the late mutant caught on {caught}/{len(pr)} runs"
                 + ("" if caught else " (NOT CAUGHT)") + ("" if compared else " (NOTHING COMPARED)")
                 + f"; where the runs part (runs per differing input): {stops}")
    else:
        text += "pre-#402 parity not run (no --pre402-harness)"
    return {"ok": ok, "summary": text, "differs": differs, "s3_source_differs": s3src, "pre402_mismatch": bad,
            "compared": compared,
            "calls": total, "mutant_caught": caught, "stops": stops}


def public(t: dict) -> dict:
    """A track's JSON: everything but the per-window counts (those go to the npz)."""
    o = {k: v for k, v in t.items() if k != "shifts"}
    o["shifts"] = {str(s): {"end": sc["end"], "features": {n: {k: v for k, v in f.items() if k != "rec"}
                                                           for n, f in sc["features"].items()}}
                   for s, sc in t["shifts"].items()}
    return o


def save_npz(path: Path, tracks: list[dict]) -> None:
    arr = {}
    for t in tracks:
        arr[f"{t['track']}/starts"] = np.asarray(t["starts"], float)
        for c, v in t["conditions"].items():
            arr[f"{t['track']}/cond/{c}"] = np.asarray(v)
        for q, v in t.get("q", {}).items():
            arr[f"{t['track']}/q/{q}"] = np.array([math.nan if x is None else x for x in v], float)
        for n, r in recs(t).items():
            for k, v in r.items():
                arr[f"{t['track']}/{n}/{k}"] = v
    np.savez_compressed(path, **arr)


def main() -> int:
    from drum_errors_study import reviewed
    from parallel import DEFAULT_JOBS, map_tracks
    from run_tracker_eval import find_ffmpeg
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", required=True)
    ap.add_argument("--restored-harness", help="the restored build (restored_402.patch): the removed structures' C++")
    ap.add_argument("--pre402-harness", help="the harness built from e58f70e^ (before #402): the restored parity")
    ap.add_argument("--synthetic-parity", default="A1,A2,A3,A4,A5,A6,A7,A8,A9,A10,A11,A12,A13")
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--ffmpeg")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--npz", type=Path)
    ap.add_argument("--tracks", default="")
    ap.add_argument("--shifts", default=",".join(f"{s:g}" for s in SHIFTS))
    ap.add_argument("--jobs", type=int, default=DEFAULT_JOBS)
    ap.add_argument("--boot", type=int, default=BOOT)
    a = ap.parse_args()
    ffmpeg = find_ffmpeg(a.ffmpeg)
    shifts = tuple(float(s) for s in a.shifts.split(",") if s)
    if shifts[0] != 0.0:
        raise SystemExit("the first shift must be 0 (the reference run)")
    stems = [s for s in a.tracks.split(",") if s] or list(reviewed())
    names = list(FEATURES)
    if not a.restored_harness:   # without the restored build the restored and snare memory rows can't be read
        names = [n for n in names if FEATURES[n].group not in ("restored", "snare memory")]
    print(f"tracks: {len(stems)} ({', '.join(stems)}); features {len(names)}; shifts {shifts}; jobs {a.jobs}",
          flush=True)
    synth: list[dict] = []
    if a.restored_harness:
        scen = [s for s in a.synthetic_parity.split(",") if s]
        synth = list(map_tracks(functools.partial(pre402_synthetic, exe=a.harness, fps=a.fps,
                                                  restored_exe=a.restored_harness, pre402_exe=a.pre402_harness),
                                scen, a.jobs))
        for x in synth:
            print(json.dumps(x, default=str), flush=True)
    tracks = []
    for t in map_tracks(functools.partial(study_track, exe=a.harness, fps=a.fps, ffmpeg=ffmpeg, shifts=shifts,
                                          pre402_exe=a.pre402_harness, restored_exe=a.restored_harness,
                                          names=names), stems, a.jobs):
        tracks.append(t)
        print(json.dumps({"track": t["track"], "restored_check": t.get("restored_check"),
                          "pre402": {k: v for k, v in t.get("pre402", {}).items() if k != "mismatch"},
                          "PL_f": {n: f["PL"]["f"] for n, f in t["shifts"][0.0]["features"].items()}},
                         default=str), flush=True)
    add_trust(tracks)
    par = parity_summary(tracks, synth)
    print()
    print(f"RESTORED CHECKS: {par['summary']}")
    if not par["ok"]:
        print("the restored structures don't reproduce their references: nothing is reported")
        if a.json:
            a.json.write_text(json.dumps({"parity": par, "tracks": [public(t) for t in tracks],
                                          "synthetic": synth}, indent=1, default=str))
        return 1
    an = analyse(tracks, names, a.boot)
    rest = restored_rows(tracks, names, an, a.boot)
    text = report(tracks, names, an, rest, par)
    print(text)
    if a.json:
        a.json.write_text(json.dumps({"parity": par, "analysis": an, "restored": rest,
                                      "tracks": [public(t) for t in tracks], "synthetic": synth},
                                     indent=1, default=str))
    if a.npz:
        save_npz(a.npz, tracks)
    return 0


if __name__ == "__main__":
    sys.exit(main())

