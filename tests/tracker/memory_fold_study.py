#!/usr/bin/env python3
"""S3's 1x against the fold (docs/COUPLED_RHYTHM_PLAN_2026_12.md section 9, "The memories against the fold"): how the
chip's section memory predicts the kicks on the owner's complete reviews, beside what the chip already predicts with.
Reported only (R1): nothing here changes the chip.

Per review, one harness run at the device level with --signals-trace and --s3-dump. After every cycle call the chip
holds, for the coming cycle (its start and S3's bins; a cycle more than 4% off S3's length isn't predicted), these
predictions, each h cycles ahead:

  1x            S3's own counts (the cycle the tracker holds), the same at every horizon
  fold          the baseline every memory is compared with: what the chip already predicts with, the tracker's PLP
                pattern fold, as T3 defines it (confidence_study.tracker_cycles and cycle_predictions: the pattern
                the tracker held at the cycle's report, its peaks >= 0.5 over its own bins), at the same cycles as
                the memory (the wraps above) and the same at every horizon. Scored at the picked onsets' known lag
                (harness_lag.ONSET_S), as the fold's own T3 (confidence_study) is; fold_kl is the same predictions at
                the kick events' lag (a cross-check: the two lags differ by 2 ms)
  fold_all      the fold at every one of the tracker's cycles (confidence_study's T3 itself), on the same windows:
                a cross-check that restricting the fold to the memory's cycles changes nothing

each read as predicted kicks (repetition.read: learned circular local maxima with p >= 0.4) and placed over the coming
cycle extrapolated from this wrap (no later wrap read). Scored as the plan's T3 (section 6): F at +-50 ms against the
human kicks per 4 s window, one to one over the track, at the known lag with no offset search (since 2026-12-05; the
search is a cross-check only, confidence_study.offset_check), on the windows every predictor and horizon covers
(confidence_study.t3_windows).

  T3     at horizons 1, 2 and 4 per predictor
  T3s    the chip's memory learns kicks only; T3s is the same reference (s3_xref.Replay) driven by the human snares at
         the chip's own cycles and lock
  vs fold  1x against the fold, per track on the shared windows, at h = 1, 2 and 4, through verdict.summarize: the
         paired comparison with what the chip already predicts with. Split two ways, each on the same windows or
         spans for every predictor:
           timing  the windows where the tracker's timing is right by phase 1's definition (T1 >= 0.5, the period
                   right, and T2 > 0.2, the phase stable; confidence_study.score_track on this run) and the rest;
                   windows where T1 or T2 is undefined (T2 needs 4 human kicks) are in neither
           return  after each gap of at least GAP_BARS bars (at the human grid: track_grid's beat) between two human
                   kicks, the first RETURN_CYCLES of the compared cycles from the one holding the returning kick,
                   F pooled over a track's returns (the T3 match, counted in the segments: segment_f); and the
                   steady state, the shared windows that touch no gap and no return segment

Until 2026-12-08 this was cycle_choice_study (plan 4.24), which also scored the cycle choice's pick, the fixed-bar
oracle among its candidates and the pattern-sequence table over the chosen candidate's bars. Neither memory beat the
fold's own rule on the same kick input (plan section 9); both were removed from the chip, and their rows from here.

    python tests/tracker/memory_fold_study.py --harness build/tracker_harness [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confidence_study as C  # noqa: E402
import harness_lag as HL  # noqa: E402
import repetition as REP  # noqa: E402
import rhythm_xref as X  # noqa: E402
import s3_xref as SX  # noqa: E402
import verdict as V  # noqa: E402
from pattern_loss_study import peaks  # noqa: E402

FPS = 62.5
MEMORIES = ("1x",)
FOLD_PREDICTORS = ("fold", "fold_kl")        # the fold at the memories' cycles, at the onset lag / the kick-event lag
PREDICTORS = MEMORIES + FOLD_PREDICTORS
FOLD_ALL = "fold_all"                       # the fold at every tracker cycle (confidence_study's T3)
T1_RIGHT = 0.5      # phase 1's split (plan section 9): the period right (T1 fails < 0.5) ...
T2_STABLE = 0.2     # ... and the phase stable (T2 > 0.2): T3 0.74 there against 0.41 with the phase unstable
GAP_BARS = 4        # a gap in the human kicks this many bars (4 beats each) long: a section's return after it
RETURN_CYCLES = 8   # the cycles after a return scored apart from the steady state
SPLITS = ("T3_clean", "T3_unclean", "T3_return", "T3_steady")
HORIZONS = C.HORIZONS
PERIOD_TOL = 0.04
BAR_BEATS = 4.0     # a bar in beats (the returns' gaps)
BAR_DROP = 0.02


@dataclass
class Wrap:
    """One cycle call's predictions of the coming cycle (audio clock, s): predictor -> h -> bool mask over nb bins."""
    start: float
    period: float
    nb: int
    preds: dict = field(default_factory=dict)
    nbs: dict = field(default_factory=dict)  # predictor -> its bins per cycle where not nb (the fold's own bins)


def mask_from_p(p: np.ndarray) -> np.ndarray:
    m = np.zeros(len(p), bool)
    m[peaks(np.asarray(p, float), REP.PEAK_MIN)] = True
    return m


def make_wrap(frame: float, period_f: float, nb: int, cycle_f: float, s3: tuple, back: float = 0.0,
              fold: np.ndarray | None = None) -> Wrap | None:
    """The predictions after one cycle call. s3: (alpha, beta) of S3's counts. frame, back: the cycle call's; its start
    is confidence_study.report_start(frame, back), T3's one definition. fold: the pattern the tracker held at this
    cycle's report (confidence_study.TrackerCycle.pattern), read as T3 reads it (confidence_study.peaks over its own
    bins), the same at every horizon; None: no fold predictor."""
    if nb <= 0 or abs(period_f / cycle_f - 1.0) > PERIOD_TOL:
        return None
    one = REP.read(*s3)
    w = Wrap(start=C.report_start(frame, back), period=period_f / FPS, nb=nb)
    w.preds = {"1x": {h: one for h in HORIZONS}}
    if fold is not None:
        fm = np.zeros(max(1, len(fold)), bool)
        fm[C.peaks(np.asarray(fold, float))] = True
        for p in FOLD_PREDICTORS:
            w.preds[p] = {h: fm for h in HORIZONS}
            w.nbs[p] = len(fm)
    return w


def predicted_times(wraps: list[Wrap], predictor: str, h: int) -> tuple[np.ndarray, tuple[float, float]]:
    """Every wrap's predicted kicks for the cycle h ahead, extrapolated from the wrap by its own period (no later wrap
    is read), and the span they cover."""
    cyc = [(w.start, w.period, C.place(w.start, w.period, np.flatnonzero(w.preds[predictor][h]),
                                       w.nbs.get(predictor, w.nb))) for w in wraps]
    return C.horizon_predictions(cyc, h)   # T3's own placement and horizons


def t3_table(wraps: list[Wrap], hits: np.ndarray, starts: list[float], lag: float,
             predictors=PREDICTORS, lags: dict | None = None, extra: dict | None = None) -> dict:
    """T3 per window per predictor and horizon, on the windows every one covers. wraps on the audio clock, hits and
    starts on the label clock (audio = label + lag). Every predictor and horizon at T3's offset
    (confidence_study.T3_OFFSET_S, the known lag); the offset search at h = 1 is a cross-check only (offset_check).
    lags: predictor -> its own known lag where not `lag` (the fold's: the picked onsets'). extra: (name, h) ->
    T3 per window of a predictor scored elsewhere on the same window starts (fold_t3_all), joined into the
    shared windows."""
    per: dict = {}
    for pr in predictors:
        lg = (lags or {}).get(pr, lag)
        p1, s1 = predicted_times(wraps, pr, 1)
        C.offset_check(p1 - lg, (s1[0] - lg, s1[1] - lg), hits, f"{pr} h=1")   # the search: a cross-check only
        for h in HORIZONS:
            ph, sp = predicted_times(wraps, pr, h)
            per[(pr, h)], _ = C.t3_windows(ph - lg, (sp[0] - lg, sp[1] - lg), hits, starts)
    for k, v in (extra or {}).items():
        per[k] = list(v)
    if not per:
        return {}
    common = np.all([np.isfinite(np.asarray(v, float)) for v in per.values()], axis=0)
    return {k: [float(x) if c else float("nan") for x, c in zip(v, common)] for k, v in per.items()}


def timing_masks(starts: list[float], conf_windows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Per window start: (timing right, timing wrong) by phase 1's split, from confidence_study's windows of the same
    run (matched by start, "t0"): right = T1 >= T1_RIGHT and T2 > T2_STABLE. A window with T1 or T2 undefined, or
    not scored there, is in neither."""
    by = {round(float(w["t0"]), 2): (w.get("T1", math.nan), w.get("T2", math.nan)) for w in conf_windows}
    right, wrong = np.zeros(len(starts), bool), np.zeros(len(starts), bool)
    for i, w0 in enumerate(starts):
        t1, t2 = by.get(round(float(w0), 2), (math.nan, math.nan))
        if t1 is None or t2 is None or not (math.isfinite(t1) and math.isfinite(t2)):
            continue
        ok = t1 >= T1_RIGHT and t2 > T2_STABLE
        right[i], wrong[i] = ok, not ok
    return right, wrong


def kick_returns(kicks: np.ndarray, beat_s: float, t_from: float) -> list[tuple[float, float]]:
    """(last kick before, returning kick) for every gap of at least GAP_BARS bars of 4 beats between two consecutive
    human kicks, the return at or after t_from."""
    k = np.sort(np.asarray(kicks, float))
    thr = GAP_BARS * BAR_BEATS * beat_s
    return [(float(a), float(b)) for a, b in zip(k[:-1], k[1:]) if b - a >= thr - 1e-9 and b >= t_from]


def return_segments(returns: list[tuple[float, float]], cycle_starts: np.ndarray,
                    n: int = RETURN_CYCLES) -> list[tuple[float, float] | None]:
    """Per return, the span (label clock) of the first n compared cycles from the one holding the returning kick:
    from the return less T3's tolerance to the start of the n-th cycle after that one. None where the cycles don't
    reach that far (or none holds the return)."""
    cs = np.sort(np.asarray(cycle_starts, float))
    out = []
    for _, ret in returns:
        i = int(np.searchsorted(cs, ret, side="right")) - 1
        out.append((ret - C.DRUM_TOL_SEC, float(cs[i + n])) if i >= 0 and i + n < len(cs) else None)
    return out


def segment_f(pred: np.ndarray, span: tuple[float, float], hits: np.ndarray,
              segs: list[tuple[float, float]], tol: float = C.DRUM_TOL_SEC) -> float:
    """T3's F counted over segments instead of 4 s windows, pooled: the same one-to-one match over the track
    (confidence_study.pair_index, hits inside `span`), each pair counted at its hit, each unmatched prediction or hit
    at its own time (t3_windows' rule). nan when the segments hold nothing."""
    pred = np.sort(np.asarray(pred, float))
    act = hits[(hits >= span[0]) & (hits < span[1])]
    mi = C.pair_index(act, pred, tol)
    used_e, used_a = np.zeros(len(pred), bool), np.zeros(len(act), bool)
    for i, j in mi:
        used_a[i], used_e[j] = True, True
    pair_t = act[[i for i, _ in mi]] if mi else np.zeros(0)
    un_pred, un_act = pred[~used_e], act[~used_a]
    m = u = 0
    for a, b in segs:
        m += int(((pair_t >= a) & (pair_t < b)).sum())
        u += int(((un_pred >= a) & (un_pred < b)).sum() + ((un_act >= a) & (un_act < b)).sum())
    return 2 * m / (2 * m + u) if m + u else float("nan")


def return_table(wraps: list[Wrap], hits: np.ndarray, segs: list, lag: float, predictors=MEMORIES + ("fold",),
                 lags: dict | None = None) -> tuple[dict, int]:
    """F over the return segments per predictor and horizon, on the segments every one covers (inside each one's
    span). Returns ({(predictor, h): F}, segments scored)."""
    preds = {}
    for pr in predictors:
        lg = (lags or {}).get(pr, lag)
        for h in HORIZONS:
            ph, sp = predicted_times(wraps, pr, h)
            preds[(pr, h)] = (ph - lg, (sp[0] - lg, sp[1] - lg))
    ok = [sg for sg in segs if sg is not None and all(sp[0] <= sg[0] and sg[1] <= sp[1] for _, sp in preds.values())]
    return {k: segment_f(p, sp, hits, ok) for k, (p, sp) in preds.items()}, len(ok)


def steady_mask(starts: list[float], returns: list[tuple[float, float]], segs: list,
                fallback_s: float) -> np.ndarray:
    """The windows that touch no gap and no return segment (a return without a segment: fallback_s after it)."""
    out = np.ones(len(starts), bool)
    for (a, ret), sg in zip(returns, segs):
        b = sg[1] if sg is not None else ret + fallback_s
        for i, w0 in enumerate(starts):
            if w0 < b and w0 + C.WIN_S > a:
                out[i] = False
    return out


def masked_mean(v, m: np.ndarray) -> float | None:
    a = np.asarray(v, float)[: len(m)]
    a = a[m[: len(a)] & np.isfinite(a)]
    return round(float(a.mean()), 3) if a.size else None


def fold_t3_all(cycles: list, hits: np.ndarray, starts: list[float], lag: float) -> dict:
    """The fold's T3 at every one of the tracker's cycles (confidence_study.tracker_cycles), as confidence_study scores
    it (cycle_predictions, horizon_predictions, t3_windows at the known lag): (FOLD_ALL, h) -> T3 per window."""
    placed = [(s - lag, p, t - lag) for s, p, t in C.cycle_predictions(cycles)]
    out = {}
    for h in HORIZONS:
        ph, sp = C.horizon_predictions(placed, h)
        out[(FOLD_ALL, h)], _ = C.t3_windows(ph, sp, hits, starts)
    return out


def fold_at(run: X.Run, ci: int, frame: int) -> np.ndarray:
    """The pattern the tracker held at its ci-th cycle report (run.cycles: confidence_study.tracker_cycles, T3's), which
    must be the report at `frame` (the cycle call being read): never a later report's pattern."""
    if ci >= len(run.cycles) or run.cycles[ci].frame != frame:
        raise ValueError(f"cycle report {ci} at frame {frame} isn't run.cycles' "
                         f"({run.cycles[ci].frame if ci < len(run.cycles) else 'none'})")
    return run.cycles[ci].pattern


# --- one track ------------------------------------------------------------------------------------------------------


def chip_wraps(run: X.Run, s3_dumps: list[SX.Dump]) -> tuple[list[Wrap], dict]:
    """The chip's predictions after every cycle call, from its S3 dump (one row per cycle call, in order), with the
    fold the tracker held at each. Returns (wraps, counts: calls, inactive, off_period)."""
    out, n = [], {"calls": 0, "inactive": 0, "off_period": 0}
    ci = 0
    for kind, ins, _ in run.trace:
        if kind != "C":
            continue
        frame, back, period = int(ins[0]), float(ins[1]), float(ins[2])
        d = s3_dumps[ci]
        if d.frame != frame:
            raise ValueError(f"S3 dump row {ci} is at frame {d.frame}, the cycle call at {frame}")
        fold = fold_at(run, ci, frame)
        ci += 1
        n["calls"] += 1
        if not d.active:
            n["inactive"] += 1
            continue
        w = make_wrap(frame, period, d.nb, d.cycle, (d.s3a, d.s3b), back=back, fold=fold)
        if w is None:
            n["off_period"] += 1
            continue
        out.append(w)
    return out, n


def snare_wraps(run: X.Run, snare_frames: list[int], gate: bool = False) -> list[Wrap]:
    """S3's reference on the human snares at the chip's own cycles and lock: after every cycle call, what it would
    predict for the coming cycle. Any event stream works; gate: S3 learns through the kick gate on the chip's
    kick-evidence decisions (plan 4.25: the chip's kick memory)."""
    rp = SX.Replay(decisions=run.decisions if gate else None)
    prev, out = None, []
    first_lock = X.first_lock_tracker()
    for i, (kind, ins, o) in enumerate(run.trace):
        fl = first_lock(kind, ins, o)
        if kind != "C":
            continue
        frame, back, period = int(ins[0]), float(ins[1]), float(ins[2])
        if prev is not None:
            rp.cycle(prev[0] - prev[1], prev[2], prev[3], snare_frames, (prev[0], prev[1]), (frame, back), at=i)
        prev = (frame, back, period, X.cycle_lock(fl, frame, back, o))
        if rp.rep is None:
            continue
        w = make_wrap(frame, period, rp.rep.nb, rp.rep.cycle_s * FPS, (rp.rep.alpha, rp.rep.beta), back=back)
        if w is not None:
            out.append(w)
    return out


def mean(v) -> float | None:
    a = np.asarray(v, float)
    return round(float(np.nanmean(a)), 3) if np.isfinite(a).any() else None


@C.names_track()
def study_track(stem: str, exe: str, fps: float, ffmpeg: str, tmpd: Path) -> dict:
    from blinky_scoring import adtof_refine as AR
    from blinky_scoring.drum_scoring import load_drum_labels
    from run_tracker_eval import CORPUS, DEVICE_LEVEL_DB, WARMUP_S, decode
    pcm = tmpd / f"{stem}.pcm"
    decode(ffmpeg, CORPUS / f"{stem}.mp3", pcm, DEVICE_LEVEL_DB)
    labels = load_drum_labels(CORPUS / "drums_human" / f"{stem}.drums.json", CORPUS / f"{stem}.onsets_consensus.json")
    d = tmpd / stem
    s3d = d / "s3dump.csv"
    files = X.harness(exe, pcm, d, [f"--s3-dump={s3d}"], fps=fps)
    run = X.load(files)
    kick_ev = X.frame_numbers(run)[X.fw_event_rows(run, X.O_KICKS)] / FPS
    end = float(len(run.f_rows)) / FPS
    kicks = np.asarray([k for k in labels.kicks if WARMUP_S <= k <= end], float)
    # the kick events' known lag behind the human kicks (harness_lag; the search is the cross-check only)
    chk = HL.known(kick_ev[kick_ev >= WARMUP_S], kicks, end - WARMUP_S, HL.KICK_EVENT_S, f"{stem} kick events")
    lag = chk.lag_s
    snares = np.asarray([s for s in labels.snares if WARMUP_S <= s <= end], float)
    g = AR.track_grid(np.asarray(labels.kicks), np.asarray(labels.snares), end)
    beat_f = g["beat_s"] * FPS
    starts = C.span_window_starts(end - lag)
    wraps, st = chip_wraps(run, SX.read_dump(s3d))
    # the fold at the picked onsets' known lag, as its own T3 (confidence_study) is scored; fold_kl at the kick events'
    t3 = t3_table(wraps, kicks, starts, lag, lags={"fold": HL.ONSET_S},
                  extra=fold_t3_all(run.cycles, kicks, starts, HL.ONSET_S))
    # (a) timing: phase 1's split from confidence_study's own windows of this run (T1, T2; its T3 is the fold's)
    from drum_errors_study import edges
    rows_ = np.genfromtxt(files["rows"], delimiter=",", names=True)
    det, _ = edges(rows_)
    cw, _, _ = C.score_track(rows_, run.cycles, det, labels, g["beat_s"], float(rows_["t_ms"][-1]) / 1000.0,
                             HL.ONSET_S, f"{stem} fold (confidence_study)")
    right, wrong = timing_masks(starts, cw)
    conf_t3 = {round(float(w["t0"]), 2): w["T3"] for w in cw}
    fa = t3.get((FOLD_ALL, 1), [])
    fold_vs_conf = [abs(x - conf_t3[round(float(w0), 2)]) for w0, x in zip(starts, fa)
                    if math.isfinite(x) and math.isfinite(conf_t3.get(round(float(w0), 2), math.nan))]
    # (b) returns after gaps of GAP_BARS bars in the human kicks, at the compared cycles
    rets = kick_returns(np.asarray(labels.kicks, float), g["beat_s"], WARMUP_S)
    segs = return_segments(rets, np.array([w.start - lag for w in wraps]))
    ret_t3, n_seg = return_table(wraps, kicks, segs, lag, lags={"fold": HL.ONSET_S})
    per_s = float(np.median([w.period for w in wraps])) if wraps else 0.0
    steady = steady_mask(starts, rets, segs, RETURN_CYCLES * per_s)
    split_keys = MEMORIES + ("fold",)
    snare_frames = [int(round((s + lag) * FPS)) for s in labels.snares]
    sw = snare_wraps(run, snare_frames) if len(snares) >= 8 else []
    t3s = t3_table(sw, snares, starts, lag, MEMORIES) if sw else {}
    for p in list(files.values()) + [s3d, pcm]:
        Path(p).unlink(missing_ok=True)
    return {
        "track": stem, "bpm": g["bpm"], "grid_fit_12ms": g["fit_within_12ms"], **chk.as_dict(),
        "wraps": len(wraps), "counts": st,
        "T3": {f"{p}_h{h}": mean(t3.get((p, h), [])) for p in PREDICTORS + (FOLD_ALL,) for h in HORIZONS},
        "T3s": {f"{p}_h{h}": mean(t3s.get((p, h), [])) for p in MEMORIES for h in HORIZONS},
        "T3_clean": {f"{p}_h{h}": masked_mean(t3.get((p, h), []), right) for p in split_keys for h in HORIZONS},
        "T3_unclean": {f"{p}_h{h}": masked_mean(t3.get((p, h), []), wrong) for p in split_keys for h in HORIZONS},
        "T3_steady": {f"{p}_h{h}": masked_mean(t3.get((p, h), []), steady) for p in split_keys for h in HORIZONS},
        "T3_return": {f"{p}_h{h}": (None if not math.isfinite(v) else round(v, 3))
                      for (p, h), v in ret_t3.items()},
        "timing_windows": {"right": int(right.sum()), "wrong": int(wrong.sum()),
                           "shared": int(np.isfinite(np.asarray(t3.get(("1x", 1), []), float)).sum())},
        "returns": [{"from": round(a, 2), "at": round(b, 2), "segment": None if sg is None else [round(x, 2) for x in sg]}
                    for (a, b), sg in zip(rets, segs)],
        "return_segments_scored": n_seg,
        "fold_all_vs_confidence_max_abs": round(max(fold_vs_conf), 4) if fold_vs_conf else None,
        "windows": int(np.isfinite(np.asarray(t3.get(("1x", 1), []), float)).sum()),
    }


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
    s3d = d / "s3dump.csv"
    files = X.harness(exe, p, d, [f"--s3-dump={s3d}"], fps=fps)
    run = X.load(files)
    kick_ev = X.frame_numbers(run)[X.fw_event_rows(run, X.O_KICKS)] / FPS
    kicks = np.asarray(truth.kicks, float)
    lag = float(np.median([kick_ev[np.argmin(np.abs(kick_ev - k))] - k for k in kicks])) if len(kick_ev) else 0.0
    end = float(len(run.f_rows)) / FPS
    wraps, _ = chip_wraps(run, SX.read_dump(s3d))
    t3 = t3_table(wraps, kicks[kicks >= WARMUP_S], C.span_window_starts(end - lag), lag)
    return {"track": f"synthetic {name}", "wraps": len(wraps),
            "T3": {f"{p}_h{h}": mean(t3.get((p, h), [])) for p in PREDICTORS for h in HORIZONS}}


def bar_check(rows: list[dict], predictor: str = "1x", h: int = 1, base: str = "fold", key: str = "T3") -> dict:
    """A predictor against a base (the fold: the paired comparison with what the chip already predicts with): mean T3
    up, no track down by more than 0.02, and verdict.summarize's numbers."""
    diffs = {}
    for r in rows:
        a, b = (r.get(key) or {}).get(f"{predictor}_h{h}"), (r.get(key) or {}).get(f"{base}_h{h}")
        if a is not None and b is not None:
            diffs[r["track"]] = round(a - b, 3)
    down = {t: v for t, v in diffs.items() if v < -BAR_DROP}
    m = round(float(np.mean(list(diffs.values()))), 4) if diffs else None
    return {"diffs": diffs, "mean_diff": m, "down_more_than_bar": down, "met": m is not None and m > 0 and not down,
            "verdict": V.summarize(diffs, V.kick_noise(predictor))}


def f3(v) -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.3f}" if isinstance(v, float) else str(v)


def report(rows: list[dict]) -> str:
    L = ["S3'S 1X AGAINST THE FOLD on the complete reviews: T3 per predictor at h = 1 / 2 / 4", "",
         "| track | " + " | ".join(PREDICTORS) + " | compared / calls |", "|---|" + "---|" * (len(PREDICTORS) + 1)]
    for r in rows:
        c = r.get("counts", {})
        L.append(f"| {r['track']} | " + " | ".join(" / ".join(f3(r["T3"][f"{p}_h{h}"]) for h in HORIZONS)
                                              for p in PREDICTORS) + f" | {r['wraps']} / {c.get('calls', '-')} |")
    means = {f"{p}_h{h}": mean([r["T3"][f"{p}_h{h}"] for r in rows if r["T3"][f"{p}_h{h}"] is not None])
             for p in PREDICTORS for h in HORIZONS}
    L.append("| **mean** | " + " | ".join(" / ".join(f3(means[f"{p}_h{h}"]) for h in HORIZONS) for p in PREDICTORS)
             + " | |")
    L += ["", "T3s (the reference on the human snares at the chip's cycles), 1x h = 1 / 2 / 4", ""]
    for r in rows:
        L.append(f"- {r['track']}: " + " / ".join(f3(r["T3s"][f"1x_h{h}"]) for h in HORIZONS))
    fa = {h: mean([r["T3"].get(f"{FOLD_ALL}_h{h}") for r in rows if r["T3"].get(f"{FOLD_ALL}_h{h}") is not None])
          for h in HORIZONS}
    L += ["", "THE FOLD (what the chip already predicts with) on the same windows: at the memory's cycles h = 1 / 2 / 4 "
          + " / ".join(f3(means[f"fold_h{h}"]) for h in HORIZONS) + "; at every tracker cycle (confidence_study's T3) "
          + " / ".join(f3(fa[h]) for h in HORIZONS)]
    for pr in MEMORIES:
        for h in HORIZONS:
            L.append("")
            L.append(f"VS FOLD ({pr} - fold, h = {h}): {V.line(bar_check(rows, pr, h, base='fold')['verdict'])}")
    for h in HORIZONS:
        L.append("")
        L.append(f"VS FOLD AT THE KICK LAG (1x - fold_kl, h = {h}): "
                 f"{V.line(bar_check(rows, '1x', h, base='fold_kl')['verdict'])}")
    for h in HORIZONS:
        L.append("")
        L.append(f"FOLD CHECK (fold_all - fold, h = {h}): {V.line(bar_check(rows, FOLD_ALL, h, base='fold')['verdict'])}")
    dev = [r["fold_all_vs_confidence_max_abs"] for r in rows if r.get("fold_all_vs_confidence_max_abs") is not None]
    L += ["", f"FOLD CHECK (fold_all against confidence_study's own T3 per window): max |difference| "
          f"{f3(max(dev)) if dev else '-'} over {len(dev)} tracks"]
    tw = [r.get("timing_windows", {}) for r in rows]
    L += ["", f"TIMING SPLIT (phase 1: T1 >= {T1_RIGHT} and T2 > {T2_STABLE}): windows right {sum(t.get('right', 0) for t in tw)}, "
          f"wrong {sum(t.get('wrong', 0) for t in tw)}, of {sum(t.get('shared', 0) for t in tw)} shared; tracks with any "
          f"right window {sum(1 for t in tw if t.get('right'))}"]
    nret = sum(len(r.get("returns", [])) for r in rows)
    nseg = sum(r.get("return_segments_scored", 0) for r in rows)
    L += [f"RETURNS (gaps >= {GAP_BARS} bars in the human kicks): {nret} returns on "
          f"{sum(1 for r in rows if r.get('returns'))} tracks, {nseg} scored ({RETURN_CYCLES} cycles each)"]
    for r in rows:
        if r.get("returns"):
            L.append(f"- {r['track']}: " + ", ".join(f"{x['from']}->{x['at']} s" + ("" if x["segment"] else " (unscored)")
                                                    for x in r["returns"]))
    for key in SPLITS:
        ms = {f"{p}_h{h}": mean([r[key][f"{p}_h{h}"] for r in rows if (r.get(key) or {}).get(f"{p}_h{h}") is not None])
              for p in MEMORIES + ("fold",) for h in HORIZONS}
        L += ["", f"{key}: means h = 1 / 2 / 4: " + "; ".join(
            f"{p} " + " / ".join(f3(ms[f'{p}_h{h}']) for h in HORIZONS) for p in MEMORIES + ("fold",))]
        for pr in MEMORIES:
            for h in HORIZONS:
                L.append(f"VS FOLD, {key} ({pr} - fold, h = {h}): "
                         f"{V.line(bar_check(rows, pr, h, base='fold', key=key)['verdict'])}")
    return "\n".join(L)


def main() -> int:
    from drum_errors_study import reviewed
    from run_tracker_eval import find_ffmpeg
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", required=True)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--ffmpeg")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--synthetic", default="A1,A4,A5")
    a = ap.parse_args()
    ffmpeg = find_ffmpeg(a.ffmpeg)
    rows, synth_rows = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for name in [n for n in a.synthetic.split(",") if n]:
            synth_rows.append(synthetic_row(name, a.harness, a.fps, Path(tmp)))
            print(json.dumps(synth_rows[-1]), flush=True)
        for stem in reviewed():
            rows.append(study_track(stem, a.harness, a.fps, ffmpeg, Path(tmp)))
            r = rows[-1]
            print(f"{stem}: T3 {r['T3']} counts {r['counts']}", flush=True)
    text = "\n".join([report(rows), ""] + HL.summary([HL.LagCheck.from_dict(r, r["track"]) for r in rows]))
    print()
    print(text)
    print()
    print("SYNTHETIC (T3 at h = 1, 2, 4 per predictor)")
    for r in synth_rows:
        print(f"- {r['track']}: " + ", ".join(
            f"{p} " + " / ".join(f3(r["T3"][f"{p}_h{h}"]) for h in HORIZONS) for p in PREDICTORS))
    if a.json:
        a.json.write_text(json.dumps({"synthetic": synth_rows, "tracks": rows,
                                      "vs_fold": {f"{p}_h{h}": bar_check(rows, p, h, base="fold")
                                                  for p in MEMORIES for h in HORIZONS},
                                      "vs_fold_splits": {k: {f"{p}_h{h}": bar_check(rows, p, h, base="fold", key=k)
                                                             for p in MEMORIES for h in HORIZONS} for k in SPLITS}},
                                     indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
