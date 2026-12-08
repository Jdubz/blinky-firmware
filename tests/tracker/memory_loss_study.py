#!/usr/bin/env python3
"""Why the section memories lose to the fold, per review (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.7, 4.18, 4.24 against
the PLP fold; the paired comparison #382 added to cycle_choice_study). A diagnosis, reported only: nothing here
changes the chip, and nothing here is a bar.

cycle_choice_study measures the memories (S3's 1x, the cycle choice, the pattern-sequence table on the chosen cycle)
against the fold on the same windows. This study separates the candidate causes of a loss:

  1  EVIDENCE vs STRUCTURE (the streams). The same references (cycle_choice_xref.Replay: S3 and CycleChoiceRef;
     pattern_sequence_xref.Replay: S3's own table; cycle_choice_study.WhatIf: the table over a candidate's bars) are
     driven by an event stream at the chip's own cycles and lock (as T3s drives them with the human snares), and scored
     beside the chip's fold at the same cycles. Streams: `human` (the human kicks, the oracle), `tp` (the chip's kick
     events that match a human kick: its timing and recall at perfect precision), `events` (every chip kick event, no
     gate) and `events_gated` (the same through the kick gate: the chip's own memory, L0 checks it). Beside each, sfold:
     the fold's own rules (AudioTracker::updatePlpAnalysis: up to 12 epochs in the 792-frame buffer, recency decay 0.2
     per epoch, the Winsorized mean, the CV blend toward the mean, min-max, peaks >= 0.5) applied to the stream as an
     impulse train, its epochs ending at each cycle's start. If the memories beat the chip's fold on the human kicks,
     the chip's loss is the input; sfold against the memories on the same stream is structure against structure.
  2  ABSTENTION and COVERAGE. Per track, of the chip's cycle calls: S3 inactive, the period more than 4% off S3's cycle
     (no memory prediction: cycle_choice_study.make_wrap), compared; of the compared, how many each predictor leaves
     empty (a memory reads only bins with p >= 0.4; the fold is min-max normalised, so it always has a peak at 1); the
     replay's frozen, off-lock, reset, novelty and remap cycles; T3 on the windows where the memory predicts something
     and where it doesn't. Two controls: the chance level (each predictor's masks rotated by a random whole number of
     bins per cycle, NULL_DRAWS draws: the same number of predictions per cycle at an unrelated phase), and 1x_forced
     (S3's 1x read as today, but its most likely learned bin where today's reading is empty: the cost of abstaining).
  4  CYCLE. Each compared cycle's length in human beats (track_grid), classed to the nearest of RATIO_CLASSES within
     4%, and T3 on the windows whose cycles all sit on a class (period metrical) against the rest.

Item 3 (implementation) is read from the code and the parity tests; this study adds nothing to it beyond the counts.

Scored as cycle_choice_study scores (T3 at h = 1, the known lags, the windows every compared predictor covers).

    python tests/tracker/memory_loss_study.py --harness build/tracker_harness [--json out.json] [--tracks a,b]
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confidence_study as C  # noqa: E402
import cycle_choice_ref as R  # noqa: E402
import cycle_choice_study as CC  # noqa: E402
import cycle_choice_xref as CX  # noqa: E402
import harness_lag as HL  # noqa: E402
import pattern_sequence_xref as PX  # noqa: E402
import rhythm_xref as X  # noqa: E402
import verdict as V  # noqa: E402

FPS = CC.FPS
FOLD_EPOCHS = 12          # AudioTracker::updatePlpAnalysis's MAX_EPOCHS
FOLD_DECAY = 0.2          # plpDecayRate: epoch k weighs exp(-0.2 k)
FOLD_BUFFER = 792         # OSS_BUFFER_SIZE: the fold reads epochs inside the snapshot's 792 frames
FOLD_PEAK = C.PEAK_MIN    # T3's reading of the fold: local maxima >= 0.5
NULL_DRAWS = 20
SEED = 0
RATIO_CLASSES = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
RATIO_TOL = 0.04
CHIP = ("1x", "1x_forced", "chosen", "table_chosen", "fold")
NULLED = ("1x", "chosen", "table_chosen", "fold")
STREAM = ("1x", "bar", "chosen", "table", "sfold", "fold")
STREAMS = ("human", "tp", "events", "events_gated")   # human kicks; chip events that are kicks; all; all, gated


# --- the fold's rules on an event train ------------------------------------------------------------------------------


def impulse_train(frames, n: int) -> np.ndarray:
    """Events as a train sampled per frame, each at its nearest frame (as the chip's events and the oracle's S3 feed sit
    on whole frames). Causal with fold_pattern: its samples before a start s read frames up to floor(s) only."""
    x = np.zeros(n + 2)
    for f in np.asarray(frames, float):
        i = int(round(f))
        if 0 <= i < len(x):
            x[i] += 1.0
    return x


def fold_pattern(x: np.ndarray, start_f: float, period_f: float) -> np.ndarray:
    """The fold's pattern for the cycle starting at start_f (frames), from x before it: epoch k covers the period
    ending k periods before the start, read at int(period) evenly spaced points (np.interp), up to FOLD_EPOCHS epochs
    inside FOLD_BUFFER frames; AudioTracker's Winsorized weighted mean (the first minimum and maximum epoch dropped per
    bin from 4 epochs on), its CV blend toward the fold's mean and min-max. Empty with fewer than 2 epochs; all zero
    when flat (no peak, as the chip's)."""
    P = float(period_f)
    nb = max(2, int(P))
    pos = np.arange(nb) * (P / nb)
    idx = np.arange(len(x), dtype=float)
    vals = []
    for k in range(FOLD_EPOCHS):
        e0 = start_f - (k + 1) * P
        if e0 < 0 or e0 < start_f - FOLD_BUFFER:
            break
        vals.append(np.interp(e0 + pos, idx, x, left=0.0, right=0.0))
    if len(vals) < 2:
        return np.zeros(0)
    v = np.asarray(vals)
    w = np.exp(-FOLD_DECAY * np.arange(len(v)))
    keep = np.ones_like(v, bool)
    if len(v) >= 4:
        cols = np.arange(nb)
        keep[np.argmin(v, axis=0), cols] = False
        keep[np.argmax(v, axis=0), cols] = False
    ww = w[:, None] * keep
    tot = ww.sum(axis=0)
    mean = (ww * v).sum(axis=0) / tot
    var = np.maximum((ww * v * v).sum(axis=0) / tot - mean * mean, 0.0)
    cv = np.where(mean > 0.01, np.sqrt(var) / np.where(mean > 0.01, mean, 1.0), 1.0)
    rel = 1.0 / (1.0 + cv * cv)
    raw = mean * rel + mean.mean() * (1.0 - rel)
    rng = raw.max() - raw.min()
    return (raw - raw.min()) / rng if rng > 1e-10 else np.zeros(nb)


def fold_mask(pat: np.ndarray) -> np.ndarray:
    m = np.zeros(max(1, len(pat)), bool)
    m[C.peaks(np.asarray(pat, float), FOLD_PEAK)] = True
    return m


# --- readings and controls -------------------------------------------------------------------------------------------


def forced_read(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """S3's reading (cycle_choice_ref.read), or where it is empty its most likely learned bin (none if nothing is
    learned)."""
    m = R.read(a, b)
    learned = (np.asarray(a) + np.asarray(b)) > 0
    if m.any() or not learned.any():
        return m
    p = np.where(learned, R.prob(np.asarray(a, float), np.asarray(b, float)), -1.0)
    out = np.zeros(len(m), bool)
    out[int(np.argmax(p))] = True
    return out


def rotated(wraps: list, predictor: str, rng: np.random.Generator) -> list:
    """Copies of the wraps whose h = 1 mask of `predictor` is rotated by a uniform whole number of its bins, per wrap:
    the same predictions per cycle at a random phase (the chance level)."""
    out = []
    for w in wraps:
        m = w.preds[predictor][1]
        nw = CC.Wrap(start=w.start, period=w.period, nb=w.nb, nbs=dict(w.nbs))
        nw.preds = {predictor: {1: np.roll(m, int(rng.integers(0, len(m))))}}
        out.append(nw)
    return out


def h1_times(wraps: list, predictor: str) -> tuple[np.ndarray, tuple[float, float]]:
    """A predictor's h = 1 predicted times and their span: T3's one placement (confidence_study.place at each wrap's
    report start, horizon_predictions), as cycle_choice_study.predicted_times places them."""
    cyc = [(w.start, w.period, C.place(w.start, w.period, np.flatnonzero(w.preds[predictor][1]),
                                       w.nbs.get(predictor, w.nb))) for w in wraps]
    return C.horizon_predictions(cyc, 1)


def ratio_class(cycle_f: float, beat_f: float) -> float | None:
    """The cycle's length in human beats, classed to the nearest RATIO_CLASSES within RATIO_TOL (None: none)."""
    r = cycle_f / beat_f
    c = min(RATIO_CLASSES, key=lambda k: abs(math.log(r / k)))
    return c if abs(r / c - 1.0) <= RATIO_TOL else None


def window_masks(wraps: list, starts: list[float], lag: float, beat_f: float, predictor: str = "1x") -> dict:
    """Per window (label clock): whether `predictor` predicts anything in it at h = 1, and whether every compared cycle
    starting in it has a metrical length (ratio_class not None; windows with no cycle start: neither)."""
    pt, _ = h1_times(wraps, predictor)
    pt = pt - lag
    st = np.array([w.start - lag for w in wraps])
    met = np.array([ratio_class(w.period * FPS, beat_f) is not None for w in wraps], bool)
    pred, metr, unmetr = (np.zeros(len(starts), bool) for _ in range(3))
    for i, w0 in enumerate(starts):
        w1 = w0 + C.WIN_S
        pred[i] = bool(((pt >= w0) & (pt < w1)).any())
        inside = (st >= w0) & (st < w1)
        if inside.any():
            metr[i] = bool(met[inside].all())
            unmetr[i] = not metr[i]
    return {"predicts": pred, "metrical": metr, "unmetrical": unmetr}


def prec_rec(wraps: list, predictor: str, hits: np.ndarray, lag: float) -> dict:
    """Precision and recall of a predictor's h = 1 predictions over its whole span (T3's +-50 ms one-to-one match)."""
    pt, sp = h1_times(wraps, predictor)
    est = np.sort(pt - lag)
    act = hits[(hits >= sp[0] - lag) & (hits < sp[1] - lag)]
    m = len(C.pair_index(act, est, C.DRUM_TOL_SEC)) if len(est) and len(act) else 0
    return {"P": round(m / len(est), 3) if len(est) else None, "R": round(m / len(act), 3) if len(act) else None,
            "per_cycle": round(len(est) / max(1, len(wraps)), 3)}


def t3_h1(wraps: list, predictors, hits: np.ndarray, starts: list[float], lag: float,
          lags: dict | None = None) -> dict:
    """T3 per window at h = 1 per predictor on the windows all of them cover (cycle_choice_study.t3_table's rule)."""
    per = {}
    for pr in predictors:
        lg = (lags or {}).get(pr, lag)
        ph, sp = h1_times(wraps, pr)
        per[pr], _ = C.t3_windows(ph - lg, (sp[0] - lg, sp[1] - lg), hits, starts)
    if not per:
        return {}
    common = np.all([np.isfinite(np.asarray(v, float)) for v in per.values()], axis=0)
    return {k: np.where(common, np.asarray(v, float), np.nan) for k, v in per.items()}


def mmean(v, m: np.ndarray | None = None) -> float | None:
    a = np.asarray(v, float)
    if m is not None:
        a = a[m[: len(a)]]
    a = a[np.isfinite(a)]
    return round(float(a.mean()), 3) if a.size else None


# --- the chip's predictions, with the counts -------------------------------------------------------------------------


def chip_wraps(run: X.Run, cc_dumps: list, ps_dumps: list, beat_f: float) -> tuple[list, dict]:
    """cycle_choice_study.chip_wraps (the same loop, the same predictions), plus 1x_forced on every wrap and the
    per-call counts: calls, inactive, off_period, compared; and the replay's ended cycles by kind."""
    rp, wi = CX.Replay(decisions=run.decisions), CC.WhatIf()
    kicks: list[int] = []
    pk, prev, ci, out = 0, None, 0, []
    n = Counter()
    first_lock = X.first_lock_tracker()
    for i, (kind, ins, o) in enumerate(run.trace):
        fl = first_lock(kind, ins, o)
        if kind == "F":
            if o[X.O_KICKS] > pk:
                kicks.append(int(ins[0]))
            pk = o[X.O_KICKS]
            continue
        if kind != "C":
            continue
        frame, back, period = int(ins[0]), float(ins[1]), float(ins[2])
        if prev is not None:
            before = {k: c.ptr for k, c in enumerate(rp.cc.cands, start=1) if c is not None}
            rp.cycle(prev[0] - prev[1], prev[2], prev[3], kicks, (prev[0], prev[1]), (frame, back), at=i)
            wi.after_cycle(rp, before)
        prev = (frame, back, period, X.cycle_lock(fl, frame, back, o))
        d, ps = cc_dumps[ci], ps_dumps[ci]
        fold = CC.fold_at(run, ci, frame)
        ci += 1
        n["calls"] += 1
        if not d.active:
            n["inactive"] += 1
            continue
        cands = [(c.n, c.ptr, c.a, c.b) if c.on else None for c in d.cands]
        tables = wi.placed(rp, d.nb) if rp.rep is not None else {}
        if 1 in ps.ph:
            tables[0] = {h: (CC.mask_from_p(ps.ph[h]) if h in ps.ph else None) for h in CC.HORIZONS}
        w = CC.make_wrap(frame, period, d.nb, d.cycle, (d.s3a, d.s3b), cands, d.chosen, beat_f, tables, back=back,
                         fold=fold)
        if w is None:
            n["off_period"] += 1
            continue
        n["compared"] += 1
        f1 = forced_read(d.s3a, d.s3b)
        w.preds["1x_forced"] = {h: f1 for h in CC.HORIZONS}
        out.append(w)
    n.update(log_counts(rp.log))
    return out, dict(n)


def log_counts(log: list[dict]) -> Counter:
    n = Counter()
    for e in log:
        n["ended"] += 1
        n["off_lock"] += not e["on_lock"]
        n["frozen"] += bool(e["frozen"])
        n["formed"] += bool(e["formed"])
        n["novelty"] += bool(e["novelty"])
        n["remap"] += e.get("remap") is not None
        n["learned"] += e.get("scored") is not None
    return n


def stream_wraps(run: X.Run, frames: list[float], beat_f: float, x: np.ndarray,
                 decisions: list | None = None) -> tuple[list, dict]:
    """The references on an event stream (frames, audio clock) at the chip's cycles and lock: S3's 1x, the fixed bar,
    the reference's own choice (by its F on these events), the table on the chosen cycle (the WhatIf over a candidate's
    bars, S3's own table where the choice is 1x), and sfold, the fold's rules on x (the same events as a train); each
    wrap also carries the chip's fold at that cycle. decisions: the chip's kick-evidence decisions for the kick gate
    (None: every event confirmed, as for any stream but the chip's own kick events)."""
    rp, wi, ps = CX.Replay(decisions=decisions), CC.WhatIf(), PX.Replay(decisions=decisions)
    ev = sorted(int(round(f)) for f in frames)
    prev, ci, out = None, 0, []
    first_lock = X.first_lock_tracker()
    for i, (kind, ins, o) in enumerate(run.trace):
        fl = first_lock(kind, ins, o)
        if kind != "C":
            continue
        frame, back, period = int(ins[0]), float(ins[1]), float(ins[2])
        if prev is not None:
            before = {k: c.ptr for k, c in enumerate(rp.cc.cands, start=1) if c is not None}
            # the events heard by the call (frame): a cycle cut short by a forward phase correction ends after it,
            # and the chip has no later events (cycle_choice_xref.replay passes the same)
            heard = ev[:bisect.bisect_right(ev, frame)]
            rp.cycle(prev[0] - prev[1], prev[2], prev[3], heard, (prev[0], prev[1]), (frame, back), at=i)
            wi.after_cycle(rp, before)
            ps.cycle(prev[0] - prev[1], prev[2], prev[3], heard, at=i, cyc=(prev[0], prev[1]), nxt=(frame, back))
        prev = (frame, back, period, X.cycle_lock(fl, frame, back, o))
        fold = CC.fold_at(run, ci, frame)
        ci += 1
        if rp.rep is None:
            continue
        nb = rp.rep.nb
        cands = [(c.n, c.ptr, c.a, c.b) if c is not None else None for c in rp.cc.cands]
        tables = wi.placed(rp, nb)
        if ps.rep is not None and ps.table is not None and ps.table.bs.nb == nb:
            tables[0] = {}
            for h in CC.HORIZONS:
                p = ps.table.predict(h)
                tables[0][h] = CC.mask_from_p(p) if p is not None else None
        w = CC.make_wrap(frame, period, nb, rp.rep.cycle_s * FPS, (rp.rep.alpha, rp.rep.beta), cands, rp.cc.chosen,
                         beat_f, tables, back=back, fold=fold)
        if w is None:
            continue
        w.preds = {"1x": w.preds["1x"], "bar": w.preds["bar"], "chosen": w.preds["chosen"],
                   "table": w.preds["table_chosen"], "fold": w.preds["fold"]}
        om = fold_mask(fold_pattern(x, C.report_start(frame, back) * FPS, period))
        w.preds["sfold"] = {h: om for h in CC.HORIZONS}
        w.nbs["sfold"] = len(om)
        out.append(w)
    return out, dict(log_counts(rp.log))


def true_positives(events_s: np.ndarray, kicks: np.ndarray, lag: float) -> np.ndarray:
    """The chip's kick events (audio clock, s) matched one to one to a human kick within T3's tolerance after the lag:
    the chip's own timing and recall at perfect precision."""
    ev = np.sort(np.asarray(events_s, float))
    mi = C.pair_index(np.asarray(kicks, float), ev - lag, C.DRUM_TOL_SEC) if len(ev) and len(kicks) else []
    return np.sort(ev[[j for _, j in mi]]) if mi else np.zeros(0)


def stream_result(run: X.Run, frames, beat_f: float, kicks: np.ndarray, starts: list[float], lag: float,
                  lags: dict, decisions: list | None = None) -> dict:
    x = impulse_train(frames, len(run.f_rows) + 4)
    ws, counts = stream_wraps(run, frames, beat_f, x, decisions)
    t = t3_h1(ws, STREAM, kicks, starts, lag, lags) if ws else {}
    common = np.isfinite(t["fold"]) if t else np.zeros(len(starts), bool)
    return {"T3": {pr: mmean(t.get(pr, []), common) for pr in STREAM}, "windows": int(common.sum()),
            "wraps": len(ws), "counts": counts,
            "empty": {pr: round(float(np.mean([not w.preds[pr][1].any() for w in ws])), 3) if ws else None
                      for pr in STREAM},
            "PR": {pr: prec_rec(ws, pr, kicks, lags.get(pr, lag)) for pr in STREAM} if ws else {}}


# --- one track -------------------------------------------------------------------------------------------------------


@C.names_track()
def study_track(stem: str, exe: str, fps: float, ffmpeg: str, tmpd: Path) -> dict:
    from blinky_scoring import adtof_refine as AR
    from blinky_scoring.drum_scoring import load_drum_labels
    from pattern_sequence_study import window_starts
    from run_tracker_eval import CORPUS, DEVICE_LEVEL_DB, WARMUP_S, decode
    pcm = tmpd / f"{stem}.pcm"
    decode(ffmpeg, CORPUS / f"{stem}.mp3", pcm, DEVICE_LEVEL_DB)
    labels = load_drum_labels(CORPUS / "drums_human" / f"{stem}.drums.json", CORPUS / f"{stem}.onsets_consensus.json")
    d = tmpd / stem
    ccd, psd = d / "ccdump.csv", d / "psdump.csv"
    files = X.harness(exe, pcm, d, [f"--cc-dump={ccd}", f"--ps-dump={psd}"], fps=fps)
    run = X.load(files)
    kick_ev = X.frame_numbers(run)[X.fw_event_rows(run, X.O_KICKS)] / FPS
    end = float(len(run.f_rows)) / FPS
    kicks = np.asarray([k for k in labels.kicks if WARMUP_S <= k <= end], float)
    lag = HL.known(kick_ev[kick_ev >= WARMUP_S], kicks, end - WARMUP_S, HL.KICK_EVENT_S, f"{stem} kick events").lag_s
    g = AR.track_grid(np.asarray(labels.kicks), np.asarray(labels.snares), end)
    beat_f = g["beat_s"] * FPS
    starts = window_starts(end - lag)
    lags = {"fold": HL.ONSET_S}

    # chip: the memories on the chip's kick events, the controls
    wraps, counts = chip_wraps(run, CX.read_dump(ccd), PX.read_dump(psd), beat_f)
    t3 = t3_h1(wraps, CHIP, kicks, starts, lag, lags)
    common = np.isfinite(t3["fold"])
    rng = np.random.default_rng(SEED)
    null = {}
    for pr in NULLED:
        draws = []
        for _ in range(NULL_DRAWS):
            v = t3_h1(rotated(wraps, pr, rng), (pr,), kicks, starts, lag, lags)[pr]
            draws.append(mmean(v, common))
        null[pr] = round(float(np.mean([x for x in draws if x is not None])), 3) if any(
            x is not None for x in draws) else None
    empty = {pr: round(float(np.mean([not w.preds[pr][1].any() for w in wraps])), 3) if wraps else None
             for pr in CHIP}
    wm = {pr: window_masks(wraps, starts, lag, beat_f, pr) for pr in ("1x", "chosen")}
    where = {}
    for pr in ("1x", "chosen"):
        m = wm[pr]["predicts"] & common
        s = ~wm[pr]["predicts"] & common
        where[pr] = {"n_predicts": int(m.sum()), "n_silent": int(s.sum()),
                     "mem_predicts": mmean(t3[pr], m), "fold_predicts": mmean(t3["fold"], m),
                     "mem_silent": mmean(t3[pr], s), "fold_silent": mmean(t3["fold"], s)}
    metr = wm["1x"]["metrical"] & common
    unmetr = wm["1x"]["unmetrical"] & common
    classes = Counter(ratio_class(w.period * FPS, beat_f) for w in wraps)
    beats = np.array([w.period * FPS / beat_f for w in wraps]) if wraps else np.zeros(0)

    # the streams at the same cycles (audio clock frames): the human kicks (label + the kick events' lag); the chip's
    # kick events that match a human kick; every chip kick event without the gate; and with it (the chip's own input)
    ev_s = kick_ev
    streams = {"human": ([(k + lag) * FPS for k in labels.kicks], None),
               "tp": (list(true_positives(ev_s, np.asarray(labels.kicks, float), lag) * FPS), None),
               "events": (list(ev_s * FPS), None),
               "events_gated": (list(ev_s * FPS), run.decisions)}
    sres = {name: stream_result(run, fr, beat_f, kicks, starts, lag, lags, dec) for name, (fr, dec) in streams.items()}
    sres["tp"]["events"] = len(streams["tp"][0])
    sres["events"]["events"] = len(ev_s)
    for p in list(files.values()) + [ccd, psd, pcm]:
        Path(p).unlink(missing_ok=True)
    return {
        "track": stem, "bpm": g["bpm"], "beat_f": round(beat_f, 2), "lag_s": round(lag, 4),
        "counts": counts, "windows": int(common.sum()),
        "T3": {pr: mmean(t3[pr], common) for pr in CHIP},
        "null": null, "empty": empty, "where": where,
        "PR": {pr: prec_rec(wraps, pr, kicks, lags.get(pr, lag)) for pr in CHIP},
        "metrical": {"n": int(metr.sum()), "n_un": int(unmetr.sum()),
                     **{f"{pr}_met": mmean(t3[pr], metr) for pr in ("1x", "chosen", "table_chosen", "fold")},
                     **{f"{pr}_unmet": mmean(t3[pr], unmetr) for pr in ("1x", "chosen", "table_chosen", "fold")}},
        "classes": {str(k): round(v / max(1, len(wraps)), 3) for k, v in sorted(classes.items(), key=lambda kv: str(kv[0]))},
        "cycle_beats_median": round(float(np.median(beats)), 3) if len(beats) else None,
        "streams": sres,
    }


# --- report ----------------------------------------------------------------------------------------------------------


def f3(v) -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.3f}" if isinstance(v, float) \
        else str(v)


def diffs(rows: list[dict], key: str, a: str, b: str) -> dict:
    out = {}
    for r in rows:
        x, y = (r.get(key) or {}).get(a), (r.get(key) or {}).get(b)
        if x is not None and y is not None:
            out[r["track"]] = round(x - y, 3)
    return out


def report(rows: list[dict]) -> str:
    L = ["MEMORY LOSS DIAGNOSIS (plan 4.7, 4.18, 4.24 against the fold): T3 at h = 1", "",
         "COVERAGE (chip): cycle calls / S3 inactive / period > 4% off S3's cycle / compared; replay's ended cycles: "
         "learned / frozen / off-lock / formed (resets) / novelty / remaps", ""]
    for r in rows:
        c = r["counts"]
        L.append(f"- {r['track']}: {c.get('calls', 0)} / {c.get('inactive', 0)} / {c.get('off_period', 0)} / "
                 f"{c.get('compared', 0)}; {c.get('learned', 0)} / {c.get('frozen', 0)} / {c.get('off_lock', 0)} / "
                 f"{c.get('formed', 0)} / {c.get('novelty', 0)} / {c.get('remap', 0)} of {c.get('ended', 0)}")
    L += ["", "EMPTY PREDICTIONS (share of compared cycles with no predicted kick; chip): "
          + " / ".join(CHIP), ""]
    for r in rows:
        L.append(f"- {r['track']}: " + " / ".join(f3(r["empty"][p]) for p in CHIP))
    L += ["", "| track | windows | 1x | 1x forced | chosen | table | fold | null 1x | null chosen | null table | "
          "null fold |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['track']} | {r['windows']} | " + " | ".join(f3(r["T3"][p]) for p in CHIP) + " | "
                 + " | ".join(f3(r["null"][p]) for p in NULLED) + " |")
    L += ["", "PRECISION / RECALL / predictions per cycle (chip, h = 1, whole span)", ""]
    for r in rows:
        L.append(f"- {r['track']}: " + "; ".join(
            f"{p} {f3(r['PR'][p]['P'])}/{f3(r['PR'][p]['R'])}/{f3(r['PR'][p]['per_cycle'])}" for p in CHIP))
    L += ["", "WHERE THE MEMORY PREDICTS (windows with any predicted kick at h = 1) vs SILENT: n, memory, fold", ""]
    for r in rows:
        L.append(f"- {r['track']}: " + "; ".join(
            f"{p}: predicts {w['n_predicts']} {f3(w['mem_predicts'])} vs {f3(w['fold_predicts'])}, "
            f"silent {w['n_silent']} {f3(w['mem_silent'])} vs {f3(w['fold_silent'])}" for p, w in r["where"].items()))
    L += ["", "CYCLE: compared cycles' length in human beats (class within 4%: share), median; T3 on metrical / "
          "unmetrical windows (n; 1x, chosen, table, fold)", ""]
    for r in rows:
        m = r["metrical"]
        L.append(f"- {r['track']} (beat {r['bpm']:.1f} BPM): {r['classes']}, median {f3(r['cycle_beats_median'])}; "
                 f"metrical {m['n']}: {f3(m['1x_met'])} {f3(m['chosen_met'])} {f3(m['table_chosen_met'])} "
                 f"{f3(m['fold_met'])}; unmetrical {m['n_un']}: {f3(m['1x_unmet'])} {f3(m['chosen_unmet'])} "
                 f"{f3(m['table_chosen_unmet'])} {f3(m['fold_unmet'])}")
    for name in STREAMS:
        L += ["", f"STREAM {name} at the chip's cycles and lock: T3 h = 1 on the windows all cover (empty share: 1x / "
              "chosen / sfold)", "", "| track | windows | wraps | " + " | ".join(STREAM) + " | empty |",
              "|---|---|---|" + "---|" * (len(STREAM) + 1)]
        for r in rows:
            o = r["streams"][name]
            e = o["empty"]
            L.append(f"| {r['track']} | {o['windows']} | {o['wraps']} | " + " | ".join(f3(o["T3"][p]) for p in STREAM)
                     + f" | {f3(e.get('1x'))}/{f3(e.get('chosen'))}/{f3(e.get('sfold'))} |")
        means = {p: CC.mean([r["streams"][name]["T3"][p] for r in rows if r["streams"][name]["T3"][p] is not None])
                 for p in STREAM}
        L.append("| **mean** | | | " + " | ".join(f3(means[p]) for p in STREAM) + " | |")
    noise = V.kick_noise("chosen")
    L.append("")
    for name in STREAMS:
        sub = [{"track": r["track"], "s": r["streams"][name]["T3"]} for r in rows]
        for a, b in (("1x", "fold"), ("chosen", "fold"), ("table", "fold"), ("sfold", "fold"), ("chosen", "sfold"),
                     ("table", "sfold"), ("1x", "sfold")):
            L.append(f"PAIRED ({name}: {a} - {b}): {V.line(V.summarize(diffs(sub, 's', a, b), noise))}")
    for key, a, b in (("T3", "fold", "1x"), ("T3", "1x_forced", "1x"), ("T3", "1x_forced", "fold")):
        L.append(f"PAIRED (chip: {a} - {b}): {V.line(V.summarize(diffs(rows, key, a, b), noise))}")
    fa = {r["track"]: round(r["T3"]["fold"] - r["null"]["fold"], 3) for r in rows
          if r["T3"]["fold"] is not None and r["null"]["fold"] is not None}
    L.append(f"FOLD ABOVE ITS CHANCE LEVEL (fold - null fold): {V.line(V.summarize(fa, noise))}")
    for p in ("1x", "chosen", "table_chosen"):
        ma = {r["track"]: round(r["T3"][p] - r["null"][p], 3) for r in rows
              if r["T3"][p] is not None and r["null"][p] is not None}
        L.append(f"{p.upper()} ABOVE ITS CHANCE LEVEL ({p} - null {p}): {V.line(V.summarize(ma, noise))}")
    return "\n".join(L)


def main() -> int:
    from drum_errors_study import reviewed
    from run_tracker_eval import find_ffmpeg
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", required=True)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--ffmpeg")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--tracks", default="", help="comma-separated stems (default: every complete review)")
    a = ap.parse_args()
    ffmpeg = find_ffmpeg(a.ffmpeg)
    stems = [s for s in a.tracks.split(",") if s] or list(reviewed())
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for stem in stems:
            rows.append(study_track(stem, a.harness, a.fps, ffmpeg, Path(tmp)))
            print(json.dumps(rows[-1], default=str), flush=True)
    text = report(rows)
    print()
    print(text)
    if a.json:
        a.json.write_text(json.dumps({"tracks": rows}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
