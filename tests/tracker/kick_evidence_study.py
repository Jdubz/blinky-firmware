#!/usr/bin/env python3
"""L5 for the kick evidence (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.25): does the chip's percussive confirmation of each
kick event separate the human kicks from bass notes, and does memory fed only the confirmed events predict the next
cycle's kicks better? Reported only (R1): nothing here changes the chip.

Per review, one harness run at the device level with --signals-trace, --cc-dump and --ps-dump.

Events (the kick events' known lag, harness_lag.KICK_EVENT_S, places them on the label clock):
  K / B         an event with a human kick within +-50 ms / with none (ducking_study.classes, M3's classes)
  AUROC         P (the decided events' percussiveness), K against B, within track (ducking_study.two_sample_auroc)
  precision     the share of events that are K; recall: the share of human kicks with an event within +-50 ms;
                all of the chip's kick events against the confirmed ones

The what-if: S3's reference and the cycle choice's (cycle_choice_xref.Replay), and the pattern-sequence table's
(pattern_sequence_xref.Replay), driven at the chip's own cycles and lock (rhythm_xref.cycle_lock) by three streams,
each as the chip has it at the cycle call that scores a cycle (ChipView: the events up to the call's frame, the
kick-evidence decisions made by then; plan 9, "The kick-stream replay made causal", 2026-12-08):
  all           every kick event of the chip: today's evidence; it must reproduce the chip's own predictions (the
                dumps), or the what-if isn't measuring the chip (reported as `reproduces_chip`, and for the
                --no-kick-gate=1 run `reproduces_chip_ungated`)
  confirmed     the events up to the call not rejected (decided with the kick flag, or abstained), each decision read
                once made (the call + its latency); only the trace's fields decide it, never a label
  human         the human kicks, placed at the known lag: perfect evidence, the ceiling
T3 (confidence_study's, at the known lag) at h = 1, 2 and 4 for the 1x (S3's counts), the cycle choice's chosen cycle,
the fixed-bar oracle, and the table's choice. T3s: the same reference on the human snares (unchanged by construction:
kick evidence never sees snares).

Proposed bar (plan 4.25; the owner may change it): confirmed against all, chosen at h = 1: mean T3 up and no track
down by more than 0.02; the 1x and the table on the same rule, reported. The AUROC above 0.5 on most tracks with at
least 10 events of each class.

    python tests/tracker/kick_evidence_study.py --harness build/tracker_harness [--json out.json]
"""

from __future__ import annotations

import argparse
import bisect
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confidence_study as C  # noqa: E402
import cycle_choice_study as CS  # noqa: E402
import cycle_choice_xref as CX  # noqa: E402
import ducking_study as D  # noqa: E402
import harness_lag as HL  # noqa: E402
import kick_choice_whatif as W  # noqa: E402
import kick_evidence_ref as KR  # noqa: E402
import kick_evidence_xref as KX  # noqa: E402
import pattern_sequence_study as PS  # noqa: E402
import pattern_sequence_xref as PX  # noqa: E402
import rhythm_xref as X  # noqa: E402
import slot_confirmation as SL  # noqa: E402
import snare_memory_study as SM  # noqa: E402
import verdict as V  # noqa: E402

FPS = 62.5
HORIZONS = C.HORIZONS
STREAMS = ("all", "confirmed", "human")
CC_PREDICTORS = ("1x", "bar", "chosen")
PS_PREDICTORS = PS.PREDICTORS          # ("1x", "table", "chosen")
BAR_DROP = 0.02
MIN_CLASS = 10
# The label-free choice (KICK_EVIDENCE_CHOICE_RESEARCH_2026_12.md section 3), each fed every kick event of the chip:
#   choice     candidate 1: streams all / confirmed chosen by balanced agreement with P (stream_choice_ref)
#   slot       candidate 2: each event weighted by its slot's confirmation rate (slot_confirmation, mode "slot")
#   gated      candidate 2's gated variant (mode "gated")
#   pweight    the control: a fixed soft weight from P, clip((P - beta) / beta + 1/2, 0, 1) (mode "given")
#   logistic   an offline control only: a two-parameter logistic calibration of P, fitted leave-one-track-out on the
#              reviews' K/B classes (mode "given"; never a candidate for the chip)
CHOICE_STREAMS = ("choice", "slot", "gated", "pweight", "logistic")
WEIGHTED = ("slot", "gated", "pweight")
CHOICE_PREDICTORS = W.CHOICE_PREDICTORS          # ("1x", "chosen")


# --- what the chip has at a cycle call ------------------------------------------------------------------------------


class ChipView:
    """What the chip's RhythmSignals has when the cycle report at `frame` scores the cycle it ends: the events of frames
    up to the report's (onFrame runs before the cycle report within a frame, AudioTracker::processFrame, so an event of
    the report's own frame is in), and the kick-evidence decisions made by `frame` + wait.

    Until 2026-12-08 every replay here was fed the run's whole event list: a cycle cut short by a phase correction (its
    report before start + period - half a bin) scored the events after its report, which the chip doesn't have yet (and
    scores in the next cycle instead). The replay then missed the chip's own 1x on 7 of 15 reviews (plan 9, "The week's
    verdicts"). The event providers below are what `rhythm_xref`'s L3 replays (cycle_choice_xref.replay) feed S3: the
    events of the trace's onFrame calls before the cycle call.

    The decisions: each is made on the onFrame call kick_evidence_ref.DELAY frames after its event, so an event in a
    cycle's last frames is undecided when the report comes. The chip's own gate (cycle_choice_xref.Replay with the run's
    decisions) reads it as confirmed; that path doesn't use this view. The offline streams (confirmed, the candidates'
    flags and weights) wait the decision latency (wait = DELAY: learn the cycle that many frames after its report, as
    snare_memory_study.provider_of does for snare events), so every event they learn is decided, as a port would do it,
    and no decision of a later event is read.

    ke: kick_evidence_xref.ke_fields of the run's --signals-trace, one per trace line."""

    def __init__(self, run: X.Run, ke: list[tuple], wait: int = KR.DELAY):
        self.wait = wait
        if len(ke) != len(run.trace):
            raise ValueError("the kick-evidence fields and the trace differ in length")
        self.dec: list[tuple[int, int, int, bool]] = []   # (decision frame, event frame, P Q8 dB, kick), in order
        prev = 0
        for (_, ins, _), f in zip(run.trace, ke):
            if f[0] > prev:
                self.dec.append((int(ins[0]), f[3], f[4], bool(f[6])))
            prev = f[0]
        self.dframes = [d[0] for d in self.dec]
        self.index = {d[1]: k for k, d in enumerate(self.dec)}   # event frame -> its decision's index

    def made(self, frame: int) -> int:
        """How many decisions are read for the cycle call at `frame`: those made by frame + wait."""
        return bisect.bisect_right(self.dframes, frame + self.wait)

    def decided(self, e: int, frame: int) -> tuple[int, bool] | None:
        """(P, kick) of event e if read for the call at `frame` (made by frame + wait), else None."""
        k = self.index.get(e)
        return None if k is None or k >= self.made(frame) else self.dec[k][2:]

    @staticmethod
    def events(frames: list[int]) -> SM.Provider:
        """The events of frames up to the call's."""
        fr = sorted(frames)
        return lambda frame: fr[:bisect.bisect_right(fr, frame)]

    def confirmed(self, events: list[int]) -> SM.Provider:
        """The events up to the call not rejected by then (decided with the kick flag, or not decided yet)."""
        seen = self.events(events)

        def at(frame: int) -> list[int]:
            return [e for e in seen(frame) if (d := self.decided(e, frame)) is None or d[1]]
        return at

    def rejected(self, events: list[int]) -> SM.Provider:
        """The events up to the call rejected by then."""
        seen = self.events(events)

        def at(frame: int) -> list[int]:
            return [e for e in seen(frame) if (d := self.decided(e, frame)) is not None and not d[1]]
        return at


class AsOf:
    """A weighted replay's per-event (confirmed, Q8 weight) as read at a cycle call (Lockstep moves it with at(frame)):
    weigh(P, kick) for an event decided by then (ChipView.decided), (True, 1) for one not decided (the get() default
    slot_confirmation.WeightedReplay passes)."""

    def __init__(self, view: ChipView, weigh):
        self.view, self.weigh, self.frame = view, weigh, -1

    def at(self, frame: int) -> None:
        self.frame = frame

    def get(self, e: int, default: tuple[bool, int]) -> tuple[bool, int]:
        d = self.view.decided(e, self.frame)
        return default if d is None else self.weigh(*d)


def lookahead_cycles(run: X.Run, events: list[int]) -> list[float]:
    """The scored cycles (their start, s) whose span still held a kick event after the report that scored them: what
    a whole-list feed handed S3 that the chip didn't have (the cycle's window ends half a bin before start + period, so
    this counts a few cycles more than the window would)."""
    ev = sorted(events)
    out, prev = [], None
    for kind, ins, _ in run.trace:
        if kind != "C":
            continue
        frame = int(ins[0])
        if prev is not None:
            start, period = prev
            i = bisect.bisect_right(ev, frame)
            if i < len(ev) and ev[i] < start + period:
                out.append(round(start / FPS, 2))
        prev = (frame - float(ins[1]), float(ins[2]))
    return out


# --- events ----------------------------------------------------------------------------------------------------------


def kick_event_frames(run: X.Run) -> list[int]:
    """The chip's kick events: the frames where its traced kick-event count steps."""
    out, prev = [], 0
    for _, ins, o in run.f_rows:
        if o[X.O_KICKS] > prev:
            out.append(int(ins[0]))
        prev = o[X.O_KICKS]
    return out


def decisions(sig) -> dict[int, tuple[int, bool]]:
    """event frame -> (P in Q8 dB, kick), from the trace's kick-evidence fields alone (the decided total steps)."""
    out, prev = {}, 0
    for f in KX.ke_fields(sig):
        if f[0] > prev:
            out[f[3]] = (f[4], bool(f[6]))
        prev = f[0]
    return out


def confirmed_frames(events: list[int], dec: dict[int, tuple[int, bool]]) -> list[int]:
    """The events the chip didn't reject: kick flag set, or never decided."""
    return [e for e in events if e not in dec or dec[e][1]]


def streams_for(events: list[int], dec: dict, kicks_label, lag: float) -> dict[str, list[int]]:
    """The three event streams: the chip's events, the confirmed ones (the trace's fields alone), and the human kicks
    on the harness clock (label + lag)."""
    return {"all": list(events), "confirmed": confirmed_frames(events, dec),
            "human": [int(round((k + lag) * FPS)) for k in kicks_label]}


def providers(view: ChipView, events: list[int], streams: dict[str, list[int]]) -> dict[str, SM.Provider]:
    """The three streams as the chip has them at each cycle call (ChipView): the events up to the call, the ones not
    rejected by then, and the human kicks up to the call (streams["human"], on the harness clock)."""
    return {"all": view.events(events), "confirmed": view.confirmed(events), "human": view.events(streams["human"])}


def flags(events: list[int], dec: dict) -> tuple[list[int], list[int]]:
    """The P flags as frames: (confirmed, unconfirmed). Confirmed is the confirmed stream's rule (the kick flag set,
    or not decided); unconfirmed, rejected. Only the trace's fields decide it."""
    conf = confirmed_frames(events, dec)
    cs = set(conf)
    return conf, [e for e in events if e not in cs]


def p_weights(events: list[int], dec: dict) -> dict[int, tuple[bool, int]]:
    """frame -> (confirmed, the control's weight in Q8): clip((P - beta) / beta + 1/2, 0, 1); undecided events 1."""
    return {e: (e not in dec or dec[e][1], SL.p_weight_q8(dec[e][0], KR.BETA_Q8) if e in dec else SL.Q)
            for e in events}


def logistic_weights(events: list[int], dec: dict, ab: tuple[float, float]) -> dict[int, tuple[bool, int]]:
    """frame -> (confirmed, the calibrated P's weight in Q8): sigma(a + b P_dB); undecided events 1."""
    return {e: (e not in dec or dec[e][1], W.logistic_weight_q8(dec[e][0] / 256.0, ab) if e in dec else SL.Q)
            for e in events}


def logistic_data(events: list[int], dec: dict, kicks, lag: float, t_min: float, t_max: float):
    """The decided events' (P dB, K) over [t_min, t_max] on the label clock: one track's share of the leave-one-out
    fit."""
    ev = [e for e in events if e in dec and t_min <= e / FPS - lag <= t_max]
    lab = np.asarray(ev, float) / FPS - lag
    return np.array([dec[e][0] / 256.0 for e in ev]), D.classes(lab, np.asarray(kicks, float))


def human_classes(events: list[int], kicks, lag: float) -> tuple[list[int], list[int]]:
    """(K frames, B frames): an event with a human kick within +-50 ms at the known lag, or none (the bias check
    only; the choice never reads it)."""
    is_k = D.classes(np.asarray(events, float) / FPS - lag, np.asarray(kicks, float))
    return [e for e, k in zip(events, is_k) if k], [e for e, k in zip(events, is_k) if not k]


def mean_weight(log: list[tuple[int, int]], frames) -> float | None:
    fs = set(frames)
    w = [v for f, v in log if f in fs]
    return round(float(np.mean(w)) / SL.Q, 3) if w else None


def choice_whatif(run: X.Run, view: ChipView, events: list[int], beat_f: float, kicks_scored: np.ndarray,
                  starts: list[float], lag: float, truth: tuple[list[int], list[int]] | None,
                  logistic_ab: tuple[float, float] | None = None) -> dict:
    """The label-free choice's streams (CHOICE_STREAMS; the logistic only when its fit is given) over one run, with the
    lockstep's own stream 1 ("all_ls") beside them: T3 (1x and the chosen cycle, every horizon) on the windows every
    one of them covers, so each candidate is compared with stream 1 window for window; candidate 1's summary (its
    share of cycles on stream 2, the bias check's J); each weighted stream's weights per event. Every stream, flag and
    weight as the chip has it at each cycle call (view). `lockstep_matches`: the lockstep's streams all and confirmed
    predict exactly what the study's streams 1 and 2 do, call by call."""
    allp, conf, unc = view.events(events), view.confirmed(events), view.rejected(events)
    views = {"slot": AsOf(view, lambda p, k: (k, SL.Q)), "gated": AsOf(view, lambda p, k: (k, SL.Q)),
             "pweight": AsOf(view, lambda p, k: (k, SL.p_weight_q8(p, KR.BETA_Q8)))}
    if logistic_ab is not None:
        views["logistic"] = AsOf(view, lambda p, k: (k, W.logistic_weight_q8(p / 256.0, logistic_ab)))
    rp = {"all": CX.Replay(), "confirmed": CX.Replay(), "slot": SL.WeightedReplay(views["slot"], "slot"),
          "gated": SL.WeightedReplay(views["gated"], "gated"), "pweight": SL.WeightedReplay(views["pweight"], "given")}
    if logistic_ab is not None:
        rp["logistic"] = SL.WeightedReplay(views["logistic"], "given")
    frames = {k: (conf if k == "confirmed" else allp) for k in rp}
    lock = W.Lockstep(rp, frames, views)
    c1 = W.Candidate1(("all", "confirmed"), conf, unc,
                      (view.events(truth[0]), view.events(truth[1])) if truth is not None else None)
    W.drive(run, lock, beat_f, c1)
    wraps = {("all_ls" if k == "all" else k): v for k, v in lock.wraps.items() if k != "confirmed"}
    wraps["choice"] = c1.combined
    raw = {}
    for name, ws in wraps.items():
        ws = [w for w in ws if w is not None]
        raw[name] = CS.t3_table(ws, kicks_scored, starts, lag, CHOICE_PREDICTORS) if ws else {}
    n = max((len(v) for t in raw.values() for v in t.values()), default=0)
    common = np.ones(n, bool)
    for t in raw.values():
        for v in t.values():
            common &= np.isfinite(np.asarray(v, float))
    out: dict = {"T3": {}, "weights": {}, "windows": int(common.sum())}
    for name, t in raw.items():
        out["T3"][name] = {f"{p}_h{h}": mean(np.where(common, np.asarray(v, float), np.nan)) for (p, h), v in t.items()}
    for name in rp:
        if name not in ("all", "confirmed"):
            out["weights"][name] = lock.replays[name].weights_log
    out["choice"] = c1.summary()
    out["choice_log"] = [(e["start"], e["1x_chosen"], e["chosen_chosen"]) for e in c1.log]
    out["choice_causal"] = all(last is None or last < st - 0.5 for st, last in c1.used)
    ref = {"all": SM.choice_wraps(run, allp, beat_f), "confirmed": SM.choice_wraps(run, conf, beat_f)}
    out["lockstep_matches"] = all(same_wraps([w for w in lock.wraps[k] if w is not None], ref[k]) for k in ref)
    return out


def same_wraps(a: list, b: list) -> bool:
    """Two replays' predictions, call by call: the same cycles and the same predicted bins at every horizon."""
    if len(a) != len(b) or not a:
        return False
    for x, y in zip(a, b):
        if (x.start, x.nb) != (y.start, y.nb):
            return False
        if not all(np.array_equal(x.preds[p][h], y.preds[p][h]) for p in ("1x", "bar", "chosen") for h in HORIZONS):
            return False
    return True


def recall(events_label: np.ndarray, kicks: np.ndarray, tol: float = D.DRUM_TOL_SEC) -> float:
    """The share of human kicks with an event within +-tol."""
    if not len(kicks):
        return float("nan")
    return float(np.mean(D.classes(np.asarray(kicks, float), np.asarray(events_label, float), tol)))


def event_table(events: list[int], dec: dict, kicks: np.ndarray, lag: float, t_min: float, t_max: float) -> dict:
    """K/B classes, the AUROC of P, precision and recall, all events and confirmed ones, over [t_min, t_max] on the
    label clock."""
    ev = np.asarray(events, float) / FPS - lag
    keep = (ev >= t_min) & (ev <= t_max)
    evk = [e for e, k in zip(events, keep) if k]
    lab = ev[keep]
    kk = np.asarray([k for k in kicks if t_min <= k <= t_max], float)
    is_k = D.classes(lab, kk)
    conf = np.array([e not in dec or dec[e][1] for e in evk], bool)
    decided = np.array([e in dec for e in evk], bool)
    p = np.array([dec[e][0] / 256.0 if e in dec else np.nan for e in evk])
    pk, pb = p[decided & is_k], p[decided & ~is_k]
    return {
        "events": int(len(evk)), "K": int(is_k.sum()), "B": int((~is_k).sum()), "decided": int(decided.sum()),
        "confirmed_share": round(float(conf[decided].mean()), 3) if decided.any() else None,
        "K_confirmed": round(float(conf[decided & is_k].mean()), 3) if (decided & is_k).any() else None,
        "B_rejected": round(float(1 - conf[decided & ~is_k].mean()), 3) if (decided & ~is_k).any() else None,
        "auroc": round(D.two_sample_auroc(pk, pb), 3) if len(pk) and len(pb) else None,
        "auroc_spread": round(D.auroc_spread(len(pk), len(pb)), 3) if len(pk) and len(pb) else None,
        "precision_all": round(float(is_k.mean()), 3) if len(is_k) else None,
        "precision_confirmed": round(float(is_k[conf].mean()), 3) if conf.any() else None,
        "recall_all": round(recall(lab, kk), 3),
        "recall_confirmed": round(recall(lab[conf], kk), 3),
        "P_median_K_dB": round(float(np.median(pk)), 2) if len(pk) else None,
        "P_median_B_dB": round(float(np.median(pb)), 2) if len(pb) else None,
    }


# --- the what-if -----------------------------------------------------------------------------------------------------


def table_wraps(run: X.Run, frames: SM.Provider, gate: bool = False) -> list[PS.Wrap]:
    """The pattern-sequence table's reference (with S3's) driven by the events `frames` gives at each cycle call
    (ChipView) at the chip's own cycles and lock (rhythm_xref.cycle_lock, the lock S3 follows); after every cycle call,
    what it would predict for the coming cycle. gate: S3 through the kick gate on the chip's decisions (plan 4.25)."""
    rp = PX.Replay(decisions=run.decisions if gate else None)
    prev, out = None, []
    first_lock = X.first_lock_tracker()
    for i, (kind, ins, o) in enumerate(run.trace):
        fl = first_lock(kind, ins, o)
        if kind != "C":
            continue
        frame, back, period = int(ins[0]), float(ins[1]), float(ins[2])
        if prev is not None:
            rp.cycle(prev[0] - prev[1], prev[2], prev[3], frames(frame), at=i, cyc=(prev[0], prev[1]),
                     nxt=(frame, back))
        prev = (frame, back, period, X.cycle_lock(fl, frame, back, o))
        if rp.rep is None or abs(period / (rp.rep.cycle_s * FPS) - 1.0) > PS.PERIOD_TOL:
            continue
        ph = {h: p for h in HORIZONS if rp.table is not None and (p := rp.table.predict(h)) is not None}
        out.append(PS.Wrap(start=C.report_start(frame, back), period=period / FPS, nb=rp.rep.nb,
                           choice=rp.table.choice if rp.table is not None else 1, p1=rp.rep.p(), ph=ph))
    return out


def stream_t3(run: X.Run, frames: SM.Provider, beat_f: float, kicks: np.ndarray, starts: list[float],
              lag: float, gate: bool = False) -> dict:
    """T3 (per window) for every predictor and horizon, driven by one event stream, a provider of what the chip has at
    each cycle call (ChipView; gate: through the kick gate)."""
    cc = SM.choice_wraps(run, frames, beat_f, gate=gate)   # cycle_choice_study.snare_wraps with a provider
    tb = table_wraps(run, frames, gate)
    out = {}
    t = CS.t3_table(cc, kicks, starts, lag, CC_PREDICTORS) if cc else {}
    out.update({(p, h): v for (p, h), v in t.items()})
    t = PS.t3_table(tb, kicks, starts, lag) if tb else {}
    out.update({(f"table_{p}", h): v for (p, h), v in t.items() if p != "1x"})
    return out


PARITY_PREDICTORS = ("1x", "chosen")   # chip_t3's: CS.t3_table scores a window only where every predictor it is given
                                      # is finite, so both sides must be given the same ones


def replay_1x(run: X.Run, frames: SM.Provider, beat_f: float, kicks: np.ndarray, starts: list[float], lag: float,
              gate: bool) -> tuple[dict, list]:
    """The replay's cycle-choice wraps and their T3 table on chip_t3's predictors, for the parity checks. Until
    2026-12-08 reproduces() read stream_t3's table, whose window mask also needs the bar oracle finite: a window where
    the bar predicts nothing and no kick falls (amapiano 103 s, reggaeton 42 s) is nan there and 0 on the chip's
    table, with every prediction identical."""
    cc = SM.choice_wraps(run, frames, beat_f, gate=gate)
    return (CS.t3_table(cc, kicks, starts, lag, PARITY_PREDICTORS) if cc else {}), cc


def first_difference(chip: dict, stream: dict, starts: list[float]) -> list | None:
    """Where stream's 1x first differs from the chip's (h = 1): [window start (s, label clock), chip, stream]."""
    a, b = np.asarray(chip.get(("1x", 1), []), float), np.asarray(stream.get(("1x", 1), []), float)
    if len(a) != len(b):
        return ["windows", len(a), len(b)]
    d = np.flatnonzero(~np.isclose(a, b, rtol=0, atol=1e-9, equal_nan=True))
    return None if not len(d) else [round(float(starts[d[0]]), 1), round(float(a[d[0]]), 3),
                                     round(float(b[d[0]]), 3)]


def parity(run: X.Run, view: ChipView, events: list[int], chip: dict, chip_w: list, beat_f: float,
           kicks: np.ndarray, starts: list[float], lag: float, gate: bool) -> dict:
    """L3: the replay of stream "all" (through the gate if the run had it) against the chip's own predictions (its
    dumps: chip_w, and their T3 table chip), fed as the chip has the events (ChipView) and as before 2026-12-08 (the
    run's whole list: the look-ahead mutant). "causal": the 1x T3 equal window by window and every wrap equal (the same
    cycle calls, bins and 1x prediction)."""
    causal, cw = replay_1x(run, view.events(events), beat_f, kicks, starts, lag, gate)
    whole, ww = replay_1x(run, SM.constant(events), beat_f, kicks, starts, lag, gate)
    wc, wl = wrap_diff(chip_w, cw), wrap_diff(chip_w, ww)
    return {"causal": reproduces(chip, causal) and wc["equal"], "lookahead": reproduces(chip, whole) and wl["equal"],
            "first_difference": first_difference(chip, causal, starts),
            "first_difference_lookahead": first_difference(chip, whole, starts), "wraps": wc, "wraps_lookahead": wl}


def wrap_diff(chip_w: list, rep_w: list, limit: int = 4) -> dict:
    """The cycle calls (start, s) with a wrap on one side only, and those whose bins or 1x (h = 1) differ."""
    a = {round(w.start, 6): w for w in chip_w}
    b = {round(w.start, 6): w for w in rep_w}
    only = lambda x, y: [(round(k, 2), x[k].nb, round(x[k].period * FPS, 3)) for k in sorted(x) if k not in y]  # noqa
    diff = [(round(k, 2), np.flatnonzero(a[k].preds["1x"][1]).tolist(), np.flatnonzero(b[k].preds["1x"][1]).tolist())
            for k in sorted(a) if k in b and (a[k].nb != b[k].nb
                                              or not np.array_equal(a[k].preds["1x"][1], b[k].preds["1x"][1]))]
    n = (len(only(a, b)), len(only(b, a)), len(diff))
    return {"equal": n == (0, 0, 0) and bool(a), "only_chip": only(a, b)[:limit], "n_only_chip": n[0],
            "only_replay": only(b, a)[:limit], "n_only_replay": n[1], "differ": diff[:limit], "n_differ": n[2]}


def cycle_calls(run: X.Run) -> list[tuple]:
    return [tuple(ins[:3]) for kind, ins, _ in run.trace if kind == "C"]


def chip_t3(run: X.Run, ccd: Path, psd: Path, beat_f: float, kicks: np.ndarray, starts: list[float],
            lag: float, gate: bool = True, wraps_out: list | None = None) -> dict:
    """The chip's own predictions (the dumps), scored the same way: what the replay's stream must reproduce. gate:
    the run had the kick gate on (False: a --no-kick-gate=1 run)."""
    wraps, _ = CS.chip_wraps(run, CX.read_dump(ccd), PX.read_dump(psd), beat_f, gate)
    if wraps_out is not None:
        wraps_out.extend(wraps)
    out = {}
    t = CS.t3_table(wraps, kicks, starts, lag, PARITY_PREDICTORS) if wraps else {}
    out.update(t)
    tw = PS.wraps_from_dump(PX.read_dump(psd))
    t = PS.t3_table(tw, kicks, starts, lag) if tw else {}
    out.update({(f"table_{p}", h): v for (p, h), v in t.items() if p != "1x"})
    return out


def mean(v) -> float | None:
    a = np.asarray(v, float)
    return round(float(np.nanmean(a)), 3) if np.isfinite(a).any() else None


def stream_means(t3: dict) -> dict:
    """Every stream's T3 means per predictor and horizon, all on the windows every stream covers (verdict.shared): a
    stream compared with another is never scored on windows the other doesn't cover (plan section 6, 2026-12-07; a
    stream's own coverage moved a track by up to 0.036). The window-for-window checks (reproduces, gap, onchip) read
    the unmasked tables."""
    sh = V.shared(t3)
    return {s: {f"{p}_h{h}": mean(v) for (p, h), v in t.items()} for s, t in sh.items()}


def onchip(t3: dict) -> dict:
    """The kick gate on the chip's path (plan 4.25, owner 2026-12-06): the gated memory (stream "chip", which must
    reproduce the chip's own predictions) against the same memory without the gate (stream "all", today's before the
    gate), per predictor and horizon, on the windows both cover: {key: (all, chip)}."""
    out = {}
    for (p, h), v in t3["chip"].items():
        if p not in ("1x", "chosen") or (p, h) not in t3["all"]:
            continue
        a, c = np.asarray(t3["all"][(p, h)], float), np.asarray(v, float)
        both = np.isfinite(a) & np.isfinite(c)
        out[f"{p}_h{h}"] = (mean(a[both]), mean(c[both])) if both.any() else (None, None)
    return out


def chip_gate(gated: dict, ungated: dict) -> dict:
    """The kick gate on the chip itself: its own predictions (dumps) with the gate on and off (--no-kick-gate=1), per
    predictor and horizon on the windows both cover: {key: (ungated, gated)}. Only the chip's own forms (1x, chosen,
    and the table's choice from its dump)."""
    out = {}
    for (p, h), v in gated.items():
        if (p, h) not in ungated or p not in ("1x", "chosen", "table_chosen"):
            continue
        a, c = np.asarray(ungated[(p, h)], float), np.asarray(v, float)
        n = min(len(a), len(c))
        both = np.isfinite(a[:n]) & np.isfinite(c[:n])
        out[f"{p}_h{h}"] = (mean(a[:n][both]), mean(c[:n][both])) if both.any() else (None, None)
    return out


def chip_gate_bar(rows: list[dict], predictor: str = "chosen", h: int = 1) -> dict:
    """The kick gate's gain on the chip's own dumps (gate on - off), with verdict.summarize: the measurement the gate's
    verdict reads (2026-12-07), not the replay."""
    diffs = {}
    for r in rows:
        a, c = (r.get("chip_gate") or {}).get(f"{predictor}_h{h}", (None, None))
        if a is not None and c is not None:
            diffs[r["track"]] = round(c - a, 3)
    return {"per_track": diffs, "verdict": V.summarize(diffs, V.kick_noise(predictor)),
            "means_ungated_gated": (mean([r["chip_gate"][f"{predictor}_h{h}"][0] for r in rows if r["track"] in diffs]),
                                    mean([r["chip_gate"][f"{predictor}_h{h}"][1] for r in rows if r["track"] in diffs]))}


def onchip_bar(rows: list[dict], predictor: str = "chosen", h: int = 1, reproducing_only: bool = False) -> dict:
    """The plan's bar on the chip's path, by the replay: the gated memory against the ungated one, mean up and no
    track down by more than BAR_DROP. reproducing_only: only the tracks where the replay reproduces the chip in both
    runs (gated and --no-kick-gate=1); the replay's per-track numbers mean nothing elsewhere (2026-12-07)."""
    diffs = {}
    for r in rows:
        if reproducing_only and not (r.get("reproduces_chip") and r.get("reproduces_chip_ungated")):
            continue
        a, c = (r.get("onchip") or {}).get(f"{predictor}_h{h}", (None, None))
        if a is not None and c is not None:
            diffs[r["track"]] = round(c - a, 3)
    down = {k: v for k, v in diffs.items() if v < -BAR_DROP}
    m = round(float(np.mean(list(diffs.values()))), 3) if diffs else None
    means = (mean([r["onchip"][f"{predictor}_h{h}"][0] for r in rows if r["track"] in diffs]),
             mean([r["onchip"][f"{predictor}_h{h}"][1] for r in rows if r["track"] in diffs]))
    return {"mean_diff": m, "means_all_chip": means, "per_track": diffs, "down_more_than_bar": down,
            "met": bool(diffs) and m is not None and m > 0 and not down,
            "verdict": V.summarize(diffs, V.kick_noise(predictor))}


def reproduces(chip: dict, stream_all: dict) -> bool:
    """Stream "all" gives the chip's own 1x T3 (S3's counts, whose reference L3 holds exact), window by window (nan
    where nan)."""
    keys = [k for k in chip if k in stream_all and k[0] == "1x"]
    return bool(keys) and all(np.allclose(np.asarray(chip[k], float), np.asarray(stream_all[k], float),
                                          rtol=0, atol=1e-9, equal_nan=True) for k in keys)


def gap(chip: dict, stream_all: dict, prefix: str) -> float | None:
    """The largest per-window T3 difference between the chip's predictor and stream "all"'s: reported, not
    required. The cycle choice's chip and reference may take a decision differently within float precision
    (cycle_choice_xref's adopted decisions), and the table's reference is exact only while its Q8 counts are
    (pattern_sequence_xref's inexact cycles)."""
    keys = [k for k in chip if k in stream_all and k[0].startswith(prefix)]
    d = [np.nanmax(np.abs(np.asarray(chip[k], float) - np.asarray(stream_all[k], float)))
         for k in keys if np.isfinite(np.asarray(chip[k], float)).any()]
    return round(float(max(d)), 4) if d else None


# --- one track -------------------------------------------------------------------------------------------------------


@C.names_track()
def study_track(stem: str, exe: str, fps: float, ffmpeg: str, tmpd: Path) -> dict:
    from blinky_scoring import adtof_refine as AR
    from blinky_scoring.drum_scoring import load_drum_labels
    from run_tracker_eval import CORPUS, DEVICE_LEVEL_DB, WARMUP_S, decode
    pcm = tmpd / f"{stem}.pcm"
    decode(ffmpeg, CORPUS / f"{stem}.mp3", pcm, DEVICE_LEVEL_DB)
    labels = load_drum_labels(CORPUS / "drums_human" / f"{stem}.drums.json", CORPUS / f"{stem}.onsets_consensus.json")
    d = tmpd / stem
    ccd, psd = d / "ccdump.csv", d / "psdump.csv"
    files = X.harness(exe, pcm, d, [f"--cc-dump={ccd}", f"--ps-dump={psd}"], fps=fps)
    run = X.load(files)
    end = float(len(run.f_rows)) / FPS
    events = kick_event_frames(run)
    dec = decisions(files["sig"])
    kicks = np.asarray([k for k in labels.kicks if WARMUP_S <= k <= end], float)
    ev_s = np.asarray(events, float) / FPS
    chk = HL.known(ev_s[ev_s >= WARMUP_S], kicks, end - WARMUP_S, HL.KICK_EVENT_S, f"{stem} kick events")
    lag = chk.lag_s
    g = AR.track_grid(np.asarray(labels.kicks), np.asarray(labels.snares), end)
    beat_f = g["beat_s"] * FPS
    starts = PS.window_starts(end - lag)
    streams = streams_for(events, dec, labels.kicks, lag)
    view = ChipView(run, KX.ke_fields(files["sig"]))
    prov = providers(view, events, streams)
    t3 = {s: stream_t3(run, prov[s], beat_f, kicks, starts, lag) for s in STREAMS}
    # the chip's own memory since 2026-12-06: every kick event through the kick gate (plan 4.25)
    t3["chip"] = stream_t3(run, prov["all"], beat_f, kicks, starts, lag, gate=True)
    chip_w, chip0_w = [], []
    chip = chip_t3(run, ccd, psd, beat_f, kicks, starts, lag, wraps_out=chip_w)
    # The kick gate measured on the chip itself (2026-12-07): the same audio with the gate off (--no-kick-gate=1),
    # the chip's own predictions (its dumps) gated against ungated on the windows both cover. The replay of the gate
    # (onchip) mismatched the chip on 5 of 15 tracks; its per-track numbers are used only where both runs reproduce.
    ccd0, psd0 = d / "ccdump_nogate.csv", d / "psdump_nogate.csv"
    files0 = X.harness(exe, pcm, d / "nogate", [f"--cc-dump={ccd0}", f"--ps-dump={psd0}", "--no-kick-gate=1"],
                       fps=fps)
    run0 = X.load(files0)
    chip0 = chip_t3(run0, ccd0, psd0, beat_f, kicks, starts, lag, gate=False, wraps_out=chip0_w)
    events0 = kick_event_frames(run0)
    # L3 (2026-12-08): the replay of stream "all" against the chip's own predictions in both runs; the ungated replay
    # runs on the gated run's cycles, which the gate doesn't move (same_cycles_ungated)
    par = {"gated": parity(run, view, events, chip, chip_w, beat_f, kicks, starts, lag, True),
           "ungated": parity(run, view, events, chip0, chip0_w, beat_f, kicks, starts, lag, False),
           "l3_cycle_choice": CX.failures(CX.replay(run, files["sig"], ccd))}
    snares = np.asarray([s for s in labels.snares if WARMUP_S <= s <= end], float)
    snare_frames = [int(round((s + lag) * FPS)) for s in labels.snares]
    t3s = {}
    if len(snares) >= 8:
        sw = SM.choice_wraps(run, view.events(snare_frames), beat_f)
        t3s = CS.t3_table(sw, snares, starts, lag, ("1x", "chosen")) if sw else {}
    for p in list(files.values()) + list(files0.values()) + [ccd, psd, ccd0, psd0, pcm]:
        Path(p).unlink(missing_ok=True)
    keep = {"run": run, "view": view, "events": events, "dec": dec, "beat_f": beat_f, "kicks": kicks,
            "starts": starts, "lag": lag, "kicks_label": list(labels.kicks),
            "logistic": logistic_data(events, dec, labels.kicks, lag, WARMUP_S, end - lag)}
    return {
        "track": stem, **chk.as_dict(),
        "_keep": keep,
        "events": event_table(events, dec, labels.kicks, lag, WARMUP_S, end - lag),
        "streams": {s: len(fr) for s, fr in streams.items()},
        "T3": stream_means(t3),
        "T3_chip": {f"{p}_h{h}": mean(v) for (p, h), v in chip.items()},
        "reproduces_chip": par["gated"]["causal"], "chosen_gap": gap(chip, t3["chip"], "chosen"),
        "table_gap": gap(chip, t3["chip"], "table"), "onchip": onchip(t3),
        "chip_gate": chip_gate(chip, chip0), "T3_chip_ungated": {f"{p}_h{h}": mean(v) for (p, h), v in chip0.items()},
        "reproduces_chip_ungated": par["ungated"]["causal"], "same_kick_events_ungated": events0 == events,
        "same_cycles_ungated": cycle_calls(run0) == cycle_calls(run), "parity": par,
        "lookahead_cycles": lookahead_cycles(run, events),
        "T3s": {f"{p}_h{h}": mean(v) for (p, h), v in t3s.items()},
    }


def choice_pass(rows: list[dict]) -> dict:
    """The label-free choice over every review, after the harness runs: the logistic control's (a, b) per track
    fitted on every other track's decided events (leave one track out), then every choice stream of a track in one
    lockstep pass on common windows (choice_whatif). Fills each row's T3 (the streams and "all_ls"), choice,
    weights and checks; returns the fits."""
    fits = W.loto_fits({r["track"]: r["_keep"]["logistic"] for r in rows})
    for r in rows:
        k = r["_keep"]
        truth = human_classes(k["events"], k["kicks_label"], k["lag"])
        wi = choice_whatif(k["run"], k["view"], k["events"], k["beat_f"], k["kicks"], k["starts"], k["lag"], truth,
                           logistic_ab=fits[r["track"]])
        r["T3"].update(wi["T3"])
        r["choice"] = wi["choice"]
        r["choice_windows"] = wi["windows"]
        r["lockstep_matches"] = wi["lockstep_matches"]
        r["choice_causal"] = wi["choice_causal"]
        r["weights_K_B"] = {n: [mean_weight(wi["weights"][n], truth[0]), mean_weight(wi["weights"][n], truth[1])]
                            for n in WEIGHTED + ("logistic",)}
    return {t: [round(a, 4), round(b, 4)] for t, (a, b) in fits.items()}


@C.names_track("synthetic {}")
def synthetic_row(name: str, exe: str, fps: float, tmpd: Path) -> dict:
    """A synthetic scenario scored the same way against its truth."""
    import synth as S
    from run_tracker_eval import WARMUP_S
    pcm, truth = S.scenario(name)
    d = tmpd / name
    d.mkdir(parents=True, exist_ok=True)
    p = d / "in.pcm"
    pcm.tofile(p)
    ccd, psd = d / "ccdump.csv", d / "psdump.csv"
    files = X.harness(exe, p, d, [f"--cc-dump={ccd}", f"--ps-dump={psd}"], fps=fps)
    run = X.load(files)
    events = kick_event_frames(run)
    dec = decisions(files["sig"])
    kicks = np.asarray(truth.kicks, float)
    ev_s = np.asarray(events, float) / FPS
    lag = float(np.median([ev_s[np.argmin(np.abs(ev_s - k))] - k for k in kicks])) if len(ev_s) else 0.0
    end = float(len(run.f_rows)) / FPS
    starts = PS.window_starts(end - lag)
    k = kicks[kicks >= WARMUP_S]
    streams = streams_for(events, dec, truth.kicks, lag)
    view = ChipView(run, KX.ke_fields(files["sig"]))
    prov = providers(view, events, streams)
    t3 = {s: stream_t3(run, prov[s], truth.beat_s * FPS, k, starts, lag) for s in STREAMS}
    t3["chip"] = stream_t3(run, prov["all"], truth.beat_s * FPS, k, starts, lag, gate=True)
    chip_w: list = []
    chip = chip_t3(run, ccd, psd, truth.beat_s * FPS, k, starts, lag, wraps_out=chip_w)
    par = parity(run, view, events, chip, chip_w, truth.beat_s * FPS, k, starts, lag, True)
    tc = human_classes(events, truth.kicks, lag)
    wi = choice_whatif(run, view, events, truth.beat_s * FPS, k, starts, lag, tc)
    bass = truth.others.get("bass", [])
    lone = [e for e in tc[1] if bass and np.min(np.abs(np.asarray(bass) - (e / FPS - lag))) <= 1.5 / FPS]
    return {"track": f"synthetic {name}", "events": event_table(events, dec, truth.kicks, lag, WARMUP_S, end - lag),
            "T3": {**stream_means(t3), **wi["T3"]},
            "choice": wi["choice"], "lockstep_matches": wi["lockstep_matches"],
            "weights_K_bass": {n: [mean_weight(wi["weights"][n], tc[0]), mean_weight(wi["weights"][n], lone)]
                               for n in WEIGHTED},
            "_whatif": wi, "_classes": (tc[0], lone), "_run": run, "_lag": lag, "_events": events, "_dec": dec,
            "reproduces_chip": par["causal"], "chosen_gap": gap(chip, t3["chip"], "chosen"),
            "table_gap": gap(chip, t3["all"], "table"), "parity": par,
            "lookahead_cycles": lookahead_cycles(run, events)}


# --- the report ------------------------------------------------------------------------------------------------------


def bar_check(rows: list[dict], predictor: str = "chosen", h: int = 1, stream: str = "confirmed",
              base: str = "all") -> dict:
    """A stream against stream 1 (base: "all", the study's; "all_ls", the lockstep's on the choice streams' common
    windows) for one predictor: the mean up, no track down by more than BAR_DROP (the old rule, `met`); `verdict`:
    the mean gain with its uncertainty (verdict.summarize, plan section 6)."""
    diffs = {}
    for r in rows:
        a = (r["T3"].get(stream) or {}).get(f"{predictor}_h{h}")
        b = (r["T3"].get(base) or {}).get(f"{predictor}_h{h}")
        if a is not None and b is not None:
            diffs[r["track"]] = round(a - b, 3)
    down = {k: v for k, v in diffs.items() if v < -BAR_DROP}
    m = round(float(np.mean(list(diffs.values()))), 3) if diffs else None
    return {"mean_diff": m, "per_track": diffs, "down_more_than_bar": down,
            "met": bool(diffs) and m is not None and m > 0 and not down,
            "verdict": V.summarize(diffs, V.kick_noise(predictor))}


def auroc_check(rows: list[dict]) -> dict:
    judged = [r for r in rows if r["events"]["auroc"] is not None and min(r["events"]["K"], r["events"]["B"]) >= MIN_CLASS]
    above = [r["track"] for r in judged if r["events"]["auroc"] > 0.5]
    return {"judged": len(judged), "above": len(above), "met": len(above) * 2 > len(judged), "tracks_above": above}


def f3(v) -> str:
    return "-" if v is None else f"{v:.3f}"


def report(rows: list[dict]) -> str:
    L = ["EVENTS (K: a human kick within +-50 ms at the known lag; B: none)",
         "| track | K | B | AUROC (spread) | K conf | B rej | P med K / B dB | prec all -> conf | rec all -> conf |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        e = r["events"]
        L.append(f"| {r['track']} | {e['K']} | {e['B']} | {f3(e['auroc'])} ({f3(e['auroc_spread'])}) | "
                 f"{f3(e['K_confirmed'])} | {f3(e['B_rejected'])} | {e['P_median_K_dB']} / {e['P_median_B_dB']} | "
                 f"{f3(e['precision_all'])} -> {f3(e['precision_confirmed'])} | "
                 f"{f3(e['recall_all'])} -> {f3(e['recall_confirmed'])} |")
    L += ["", "T3 (h = 1): all / confirmed / human, per predictor; reproduces the chip",
          "| track | 1x | chosen | bar | table | reproduces |", "|---|---|---|---|---|---|"]
    for r in rows:
        cell = lambda p: " / ".join(f3(r["T3"][s].get(f"{p}_h1")) for s in STREAMS)  # noqa: E731
        L.append(f"| {r['track']} | {cell('1x')} | {cell('chosen')} | {cell('bar')} | {cell('table_chosen')} | "
                 f"{r['reproduces_chip']} |")
    means = {(s, p): mean([r["T3"][s].get(f"{p}_h1") for r in rows if r["T3"][s].get(f"{p}_h1") is not None])
             for s in STREAMS for p in ("1x", "chosen", "bar", "table_chosen")}
    L.append("| **mean** | " + " | ".join(" / ".join(f3(means[(s, p)]) for s in STREAMS)
                                        for p in ("1x", "chosen", "bar", "table_chosen")) + " | |")
    L += ["", "T3s (h = 1, the human snares at the chip's cycles; unchanged by kick evidence): 1x / chosen"]
    L += [f"- {r['track']}: {f3(r['T3s'].get('1x_h1'))} / {f3(r['T3s'].get('chosen_h1'))}" for r in rows]
    a = auroc_check(rows)
    L += ["", f"AUROC: above 0.5 on {a['above']} of {a['judged']} tracks with at least {MIN_CLASS} of each class; "
          f"met: {a['met']}"]
    for p in ("chosen", "1x", "table_chosen"):
        for h in HORIZONS:
            b = bar_check(rows, p, h)
            L.append(f"BAR ({p}, h = {h}): confirmed - all: {V.line(b['verdict'])}")
    for p in ("chosen", "1x"):
        for h in HORIZONS:
            cg = chip_gate_bar(rows, p, h)
            L.append(f"KICK GATE ON THE CHIP'S DUMPS ({p}, h = {h}): on - off (means off / on "
                     f"{cg['means_ungated_gated']}): {V.line(cg['verdict'])}")
            ob = onchip_bar(rows, p, h)
            L.append(f"  replay, every track (means ungated / gated {ob['means_all_chip']}): {V.line(ob['verdict'])}")
            orp = onchip_bar(rows, p, h, reproducing_only=True)
            L.append(f"  replay, only where it reproduces the chip gated and ungated: {V.line(orp['verdict'])}")
    L.append("KICK GATE ON THE CHIP'S DUMPS per track (chosen h = 1, off / on): " + "; ".join(
        f"{r['track']} {f3((r.get('chip_gate') or {}).get('chosen_h1', (None, None))[0])} / "
        f"{f3((r.get('chip_gate') or {}).get('chosen_h1', (None, None))[1])}" for r in rows))
    L.append("REPLAY REPRODUCES THE CHIP (gated / --no-kick-gate=1): " + "; ".join(
        f"{r['track']} {r.get('reproduces_chip')} / {r.get('reproduces_chip_ungated')}" for r in rows))
    L.append("ON-CHIP per track (chosen h = 1, ungated / gated): " + "; ".join(
        f"{r['track']} {f3((r.get('onchip') or {}).get('chosen_h1', (None, None))[0])} / "
        f"{f3((r.get('onchip') or {}).get('chosen_h1', (None, None))[1])}" for r in rows))
    L.append("ON-CHIP per track (1x h = 1, ungated / gated): " + "; ".join(
        f"{r['track']} {f3((r.get('onchip') or {}).get('1x_h1', (None, None))[0])} / "
        f"{f3((r.get('onchip') or {}).get('1x_h1', (None, None))[1])}" for r in rows))
    L.append("PARITY (L3: the replay's 1x against the chip's, gated / ungated; causal, and the whole-list feed before "
             "2026-12-08, the look-ahead mutant; cycles holding an event after their report): " + "; ".join(
                 f"{r['track']} {r['parity']['gated']['causal']} / {r['parity']['ungated']['causal']}, look-ahead "
                 f"{r['parity']['gated']['lookahead']} / {r['parity']['ungated']['lookahead']}, "
                 f"{len(r['lookahead_cycles'])} cycles" + ("" if r["parity"]["gated"]["causal"]
                                                           and r["parity"]["ungated"]["causal"]
                                                           else f" (first difference gated "
                                                           f"{r['parity']['gated']['first_difference']}, ungated "
                                                           f"{r['parity']['ungated']['first_difference']}; wraps gated "
                                                           f"{r['parity']['gated']['wraps']}, ungated "
                                                           f"{r['parity']['ungated']['wraps']})")
                 + f"; L3 cycle choice {r['parity']['l3_cycle_choice'] or 'exact'}"
                 for r in rows))
    L.append(f"PARITY: the causal replay reproduces the chip in both runs on "
             f"{sum(r['parity']['gated']['causal'] and r['parity']['ungated']['causal'] for r in rows)} of {len(rows)} "
             f"tracks, the look-ahead on "
             f"{sum(r['parity']['gated']['lookahead'] and r['parity']['ungated']['lookahead'] for r in rows)}; same "
             f"cycles with the gate off on {sum(r['same_cycles_ungated'] for r in rows)}")
    L.append(f"reproduces the chip's 1x on {sum(r['reproduces_chip'] for r in rows)} of {len(rows)} tracks; largest "
             f"window gap, chosen {max((r['chosen_gap'] or 0) for r in rows) if rows else None}, "
             f"table {max((r['table_gap'] or 0) for r in rows) if rows else None}")
    return "\n".join(L)


BASE = {"chosen": (0.431, 0.482), "1x": (0.440, 0.492)}   # PR #316's stream 1 and oracle means (plan 9), if reproduced


def oracle_means(rows: list[dict], predictor: str, h: int = 1) -> tuple[float | None, float | None]:
    """(stream 1's mean T3, the per-track oracle's: the better of streams 1 and 2 on each track)."""
    k = f"{predictor}_h{h}"
    a = [r["T3"]["all"].get(k) for r in rows]
    o = [max(x, r["T3"]["confirmed"].get(k)) if x is not None and r["T3"]["confirmed"].get(k) is not None else x
         for x, r in zip(a, rows)]
    return mean([x for x in a if x is not None]), mean([x for x in o if x is not None])


def baselines(rows: list[dict]) -> dict:
    """The baselines the oracle share is measured against: PR #316's if this run reproduces them (to the printed 3
    decimals), else this run's, flagged."""
    out = {}
    for p in CHOICE_PREDICTORS:
        b, o = oracle_means(rows, p)
        out[p] = {"fresh": (b, o), "recorded": BASE[p], "reproduced": (b, o) == BASE[p],
                  "used": BASE[p] if (b, o) == BASE[p] else (b, o)}
    return out


def oracle_share(rows: list[dict], stream: str, predictor: str, base: tuple) -> float | None:
    """(the stream's mean T3 - stream 1's) / (the oracle's - stream 1's), h = 1: base = (stream 1, oracle) means."""
    m = mean([r["T3"][stream].get(f"{predictor}_h1") for r in rows
              if (r["T3"].get(stream) or {}).get(f"{predictor}_h1") is not None])
    if m is None or base[0] is None or base[1] is None or base[1] == base[0]:
        return None
    return round((m - base[0]) / (base[1] - base[0]), 3)


def oracle_share_paired(rows: list[dict], stream: str, predictor: str, base: tuple) -> float | None:
    """The same with the gain measured window for window: the mean of (stream - the lockstep's stream 1) on the choice
    streams' common windows, over the oracle's gain (base)."""
    d = bar_check(rows, predictor, 1, stream=stream, base="all_ls")["mean_diff"]
    if d is None or base[0] is None or base[1] is None or base[1] == base[0]:
        return None
    return round(d / (base[1] - base[0]), 3)


def bias_check(rows: list[dict], predictor: str) -> dict:
    """Candidate 1's bias check: per track, the order of J (stream 2 against stream 1) against P's flags beside the
    same against the human classes. Judged on tracks with at least MIN_CLASS events of each human class."""
    per, differ = {}, []
    for r in rows:
        c = r.get("choice", {}).get(predictor, {})
        jf, jh = c.get("J_flags", [None, None]), c.get("J_human", [None, None])
        both = min(r["events"]["K"], r["events"]["B"]) >= MIN_CLASS
        if None in jf or None in jh:
            continue
        of, oh = np.sign(round(jf[1] - jf[0], 3)), np.sign(round(jh[1] - jh[0], 3))
        per[r["track"]] = {"J_flags": jf, "J_human": jh, "both_classes": both, "same_order": bool(of == oh)}
        if both and of != oh:
            differ.append(r["track"])
    judged = sum(v["both_classes"] for v in per.values())
    return {"per_track": per, "judged": judged, "differ": differ, "trustworthy": judged > 0 and not differ}


def choice_report(rows: list[dict]) -> str:
    base = baselines(rows)
    L = ["", "LABEL-FREE CHOICE (KICK_EVIDENCE_CHOICE_RESEARCH 3): T3 h = 1, 1x / chosen, against streams 1, 2 and the "
         "per-track oracle",
         "| track | all | confirmed | oracle | all, common windows | " + " | ".join(CHOICE_STREAMS)
         + " | choice on stream 2 (1x / ch) |",
         "|---|---|---|---|---|" + "---|" * len(CHOICE_STREAMS) + "---|"]
    for r in rows:
        def cell(stream):  # noqa: E306
            return " / ".join(f3((r["T3"].get(stream) or {}).get(f"{p}_h1")) for p in CHOICE_PREDICTORS)
        orc = " / ".join(f3(max(r["T3"]["all"].get(f"{p}_h1") or 0, r["T3"]["confirmed"].get(f"{p}_h1") or 0))
                         for p in CHOICE_PREDICTORS)
        c = r.get("choice", {})
        L.append(f"| {r['track']} | {cell('all')} | {cell('confirmed')} | {orc} | {cell('all_ls')} | "
                 + " | ".join(cell(s) for s in CHOICE_STREAMS)
                 + f" | {f3(c.get('1x', {}).get('share_stream2'))} / {f3(c.get('chosen', {}).get('share_stream2'))} |")
    def mcell(stream):  # noqa: E306
        return " / ".join(f3(mean([(r["T3"].get(stream) or {}).get(f"{p}_h1") for r in rows
                                   if (r["T3"].get(stream) or {}).get(f"{p}_h1") is not None]))
                          for p in CHOICE_PREDICTORS)
    om = " / ".join(f3(oracle_means(rows, p)[1]) for p in CHOICE_PREDICTORS)
    L.append(f"| **mean** | {mcell('all')} | {mcell('confirmed')} | {om} | {mcell('all_ls')} | "
             + " | ".join(mcell(s) for s in CHOICE_STREAMS) + " | |")
    L.append("")
    for p in CHOICE_PREDICTORS:
        b = base[p]
        L.append(f"BASELINE ({p}, h = 1): stream 1 / oracle fresh {b['fresh']}, recorded {b['recorded']}, reproduced "
                 f"{b['reproduced']}; used {b['used']}")
    for st in CHOICE_STREAMS:
        for p in CHOICE_PREDICTORS:
            for h in HORIZONS:
                bc = bar_check(rows, p, h, stream=st, base="all_ls")
                share = oracle_share(rows, st, p, base[p]["used"]) if h == 1 else None
                paired = oracle_share_paired(rows, st, p, base[p]["used"]) if h == 1 else None
                L.append(f"CHOICE BAR ({st}, {p}, h = {h}): - all (common windows): {V.line(bc['verdict'])}"
                         + (f"; oracle share {share} (window for window {paired})" if h == 1 else ""))
    L += ["", "BIAS CHECK (candidate 1): J [stream 1, stream 2] against P's flags | against the human classes; same "
          "order?"]
    for p in CHOICE_PREDICTORS:
        b = bias_check(rows, p)
        for t, v in b["per_track"].items():
            L.append(f"- {p} {t}: {v['J_flags']} | {v['J_human']}; same order {v['same_order']}"
                     + ("" if v["both_classes"] else " (not judged: under 10 of a class)"))
        L.append(f"BIAS ({p}): judged {b['judged']}; the orders differ on {b['differ'] or 'none'}; trustworthy "
                 f"{b['trustworthy']}")
    L += ["", "WEIGHTS (mean weight of K events / B events per stream)"]
    for r in rows:
        L.append(f"- {r['track']}: " + ", ".join(f"{n} {f3(v[0])} / {f3(v[1])}"
                                                 for n, v in r.get("weights_K_B", {}).items()))
    L.append(f"lockstep reproduces streams 1 and 2 (their predictions, call by call) on "
             f"{sum(r.get('lockstep_matches', False) for r in rows)} of {len(rows)} tracks; candidate 1 causal on "
             f"{sum(r.get('choice_causal', False) for r in rows)}; common windows per track "
             f"{[r.get('choice_windows') for r in rows]}")
    return "\n".join(L)


def public(r: dict) -> dict:
    return {k: v for k, v in r.items() if not k.startswith("_")}


def main() -> int:
    from drum_errors_study import reviewed
    from run_tracker_eval import find_ffmpeg
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", required=True)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--ffmpeg")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--synthetic", default="A1,A12h,A12p,A15,A15c,A16")
    a = ap.parse_args()
    ffmpeg = find_ffmpeg(a.ffmpeg)
    rows, synth_rows = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for name in [n for n in a.synthetic.split(",") if n]:
            synth_rows.append(public(synthetic_row(name, a.harness, a.fps, Path(tmp))))
            print(json.dumps(synth_rows[-1], default=str), flush=True)
        for stem in reviewed():
            rows.append(study_track(stem, a.harness, a.fps, ffmpeg, Path(tmp)))
            r = rows[-1]
            print(f"{stem}: events {r['events']} T3 {r['T3']} reproduces {r['reproduces_chip']}", flush=True)
    fits = choice_pass(rows)
    rows = [public(r) for r in rows]
    text = "\n".join([report(rows), choice_report(rows), f"LOGISTIC FITS (leave one track out, a + b P_dB): {fits}",
                       ""] + HL.summary([HL.LagCheck.from_dict(r, r["track"]) for r in rows]))
    print()
    print(text)
    print()
    print("SYNTHETIC (events; T3 at h = 1 per stream)")
    for r in synth_rows:
        print(f"- {r['track']}: {r['events']}; " + ", ".join(
            f"{s} " + " / ".join(f3(r["T3"][s].get(f"{p}_h1")) for p in ("1x", "chosen"))
            for s in STREAMS + tuple(x for x in CHOICE_STREAMS if x in r["T3"]))
              + f"; reproduces {r['reproduces_chip']} (parity {r['parity']}, {len(r['lookahead_cycles'])} look-ahead "
              f"cycles); lockstep {r['lockstep_matches']}; choice {r['choice']}; "
              f"weights K / bass {r['weights_K_bass']}")
    if a.json:
        a.json.write_text(json.dumps({"synthetic": synth_rows, "tracks": rows, "auroc": auroc_check(rows),
                                      "bars": {f"{p}_h{h}": bar_check(rows, p, h)
                                               for p in ("chosen", "1x", "table_chosen") for h in HORIZONS},
                                      "choice_bars": {f"{st}_{p}_h{h}": bar_check(rows, p, h, stream=st, base="all_ls")
                                                      for st in CHOICE_STREAMS for p in CHOICE_PREDICTORS
                                                      for h in HORIZONS},
                                      "baselines": baselines(rows), "logistic_fits": fits,
                                      "onchip_bars": {f"{p}_h{h}": onchip_bar(rows, p, h)
                                                      for p in ("chosen", "1x") for h in HORIZONS},
                                      "onchip_bars_reproducing": {f"{p}_h{h}": onchip_bar(rows, p, h, True)
                                                                  for p in ("chosen", "1x") for h in HORIZONS},
                                      "chip_gate_bars": {f"{p}_h{h}": chip_gate_bar(rows, p, h)
                                                         for p in ("chosen", "1x", "table_chosen") for h in HORIZONS},
                                      "bias": {p: bias_check(rows, p) for p in CHOICE_PREDICTORS}},
                                     indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
