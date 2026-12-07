#!/usr/bin/env python3
"""Coupled-rhythm plan phase 1: do the tracker's confidences predict being right?
(docs/COUPLED_RHYTHM_PLAN_2026_12.md section 5)

Truth is ONLY the owner's complete reviews (blinky-corpus edm/drums_human/, "complete": true). Each runs
once through the harness at device level. Windows of WIN_S with a HOP_S hop after warm-up; in each:

  T1 period   share of rows whose period is within +-4% of the human beat x {1/2, 1, 2, 4}; fails < 0.5
  T2 phase    phase-lock of the human kicks at the tracker phase (max over m = 1, 2, 4 of
              |mean exp(2 pi i m phase)|) minus the same for random times
  T3 predict  at each of the tracker's cycles (its own reports, tracker_cycles: not the pattern dump's phase
              wraps), the pattern it holds at the cycle's start, its peaks (local maxima >= 0.5) placed over
              the coming cycle against the human kicks in it, +-50 ms one-to-one, F, at the run's known lag
              (harness_lag) with no further offset (T3_OFFSET_S); fails < 0.5. Until 2026-12-05 one constant
              offset per track was searched (+-100 ms); the search is now a cross-check only (offset_check)
  T4 detect   precision of the picked onsets against human kicks + snares, and kick recall

and each signal's mean over the window. A signal is scored by AUROC (does a higher value mean success?)
for T1 and T3, pooled and per track; by the failure rate in its bottom quartile over the rest; and by
Spearman against T2, T3 and T4. The bar for a vote (plan section 6): pooled AUROC >= 0.7, the same sign on
at least ceil(9/11 n) of the n judgeable tracks (the owner's proportional bar, 2026-12-04; see track_bar),
bottom-quartile failure ratio >= 2. Windows overlap, so per-window counts are
not independent samples; the per-track signs are the robust part.

    python tests/tracker/confidence_study.py --harness build/tracker_harness [--fps 60] [--json out.json]
"""

from __future__ import annotations

import argparse
import contextvars
import functools
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness_lag as HL  # noqa: E402
import repetition as REP  # noqa: E402
from drum_errors_study import drum_hits, edges, reviewed  # noqa: E402
from run_tracker_eval import CORPUS, DEVICE_LEVEL_DB, WARMUP_S, decode, find_ffmpeg, run_harness  # noqa: E402
from blinky_scoring.drum_scoring import DRUM_TOL_SEC, load_drum_labels  # noqa: E402

WIN_S, HOP_S = 4.0, 1.0
FPS_SPECTRAL = 62.5
TOL = 0.04
PEAK_MIN = 0.5
# T3's offset at the known lag: none (owner, 2026-12-05; plan section 6). The predictions reach the label clock by the
# run's known detection lag (harness_lag), and D3 explained what the +-100 ms search used to absorb: on the tracker's
# own cycles the median residual is 0.0 ms (plan section 9). The search's one visible effect was a false maximum
# (techno-minimal-01, -76 ms), so it no longer sets T3: it is a cross-check only (offset_check), reported per track
# and flagged beyond harness_lag.DISAGREE_S.
T3_OFFSET_S = 0.0
OFFSET_SEARCH_S = np.arange(-0.100, 0.1001, 0.004)   # the cross-check's grid (t3_offset_search), never T3's offset
NULL_DRAWS = 20

ROW_SIGNALS = ["plp_conf", "rhythm", "periodicity", "acf_peak", "reliability", "nn_agree"]  # beatStability retired (phase 1)
# The firmware's coupled-rhythm signals (plan phase 3), when the harness writes them.
FW_SIGNALS = ["lock_support", "agree", "agree_lock", "rep_pred", "rep_n", "fw_peakiness", "beat_trust"]
SIGNALS = ROW_SIGNALS + ["presence", "slot_active", "peakiness"]


def read_patterns(path: Path) -> list[tuple[float, float, np.ndarray]]:
    """The harness's --pattern-dump: (row time s, period frames, pattern) at each 60 fps phase wrap. NOT T3's cycles
    (tracker_cycles): the dump's wraps miss forward phase corrections near half a cycle and add the re-crossing after a
    backward one (plan 10 item 7). Kept for the L3/L4 checks that compare the dump itself."""
    out = []
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        v = line.split(",")
        if len(v) < 3:
            continue
        n = int(v[2])
        out.append((float(v[0]) / 1000.0, float(v[1]), np.array([float(x) for x in v[3:3 + n]])))
    return out


# --- T3's cycles: the tracker's own reports (plan 4.0, 10 item 7) -------------------------------------------------


class TrackerCycle(NamedTuple):
    """One of the tracker's cycles, as it reported it to RhythmSignals (AudioTracker::signalsCycle, the harness's
    --signals-trace): a C call (frame, back = phase x period at the report, period frames) and the P call just before
    it, the pattern the coming cycle is predicted with. The tracker reports a cycle at each accent its beat counter
    counts: a phase advance across 0 (not the re-crossing after a backward correction, which it skips) and a forward
    correction across 0. `decisions`: the tempo decisions (D calls) before the report (phase2_study's S1 order)."""

    frame: int
    back: float
    period_f: float
    pattern: np.ndarray
    decisions: int = 0

    @property
    def start(self) -> float:
        """The cycle's start, s on the harness clock: report_start(frame, back)."""
        return report_start(self.frame, self.back)

    @property
    def period_s(self) -> float:
        return self.period_f / FPS_SPECTRAL


def report_start(frame: float, back: float) -> float:
    """Where a reported cycle began, s on the harness clock: `back` frames before the report's frame (the signals'
    frame clock: frame f ends at sample 256 f, so f / 62.5 s is the harness's time for it). Every T3 cycle start, in
    every study, is this (test_t3_cycles.py checks the studies' source)."""
    return (frame - back) / FPS_SPECTRAL


def tracker_cycles(sig_path: Path) -> list[TrackerCycle]:
    """T3's cycles: the tracker's cycle reports in a --signals-trace, in order, each with the pattern it held at the
    report (the P call immediately before its C call; none, an empty pattern, when the tracker had no pattern yet).

    Why these and not the pattern dump's wraps (plan 10 item 7, #298): the dump writes when the 60 fps rows' output
    phase falls by more than 0.5, so it misses forward corrections near half a cycle and adds the re-crossing after a
    backward one. Why the pattern at the report: that is the prediction the tracker makes for the cycle as it starts
    it (the pattern bias reads it from that frame on until the next analysis, and the chip's fold peakiness is taken
    from it), and it uses nothing after the start. A later pattern would score a prediction made with hindsight."""
    out, nd, pat = [], 0, None
    with open(sig_path) as fh:
        for line in fh:
            kind = line[:2]
            if kind == "C,":
                v = line.split("|", 1)[0].split(",")
                out.append(TrackerCycle(int(float(v[1])), float(v[2]), float(v[3]),
                                        pat if pat is not None else np.zeros(0), nd))
            elif kind == "D,":
                nd += 1
            pat = (np.array([float(x) for x in line.split("|", 1)[0].split(",")[1:]]) if kind == "P," else None)
    return out


def cycle_predictions(cycles: list[TrackerCycle], readings: list[tuple[np.ndarray, int]] | None = None,
                      min_peak: float = PEAK_MIN) -> list[tuple[float, float, np.ndarray]]:
    """The one placement of a T3 prediction (every study's T3, T3s and horizons come through here): per tracker cycle
    (start s, period s, the times it predicts in its own cycle), on the harness clock. By default a cycle predicts its
    own pattern's peaks (local maxima >= min_peak) at bin / bins of the cycle from its start; `readings` replaces
    that with another predictor's (predicted bins, bins per cycle) per cycle, at the same cycles (S3's counts, the
    pattern-sequence table, the cycle choice)."""
    if any(not isinstance(c, TrackerCycle) for c in cycles):
        raise TypeError("T3's cycles are the tracker's reports (tracker_cycles), not pattern-dump wraps")
    if readings is not None and len(readings) != len(cycles):
        raise ValueError(f"{len(readings)} readings for {len(cycles)} cycles")
    out = []
    for i, c in enumerate(cycles):
        pk, nb = (peaks(c.pattern, min_peak), len(c.pattern)) if readings is None else readings[i]
        out.append((c.start, c.period_s, place(c.start, c.period_s, pk, nb)))
    return out


def place(start: float, period_s: float, bins, nb: int) -> np.ndarray:
    """Predicted bins of a cycle as times: bin b of nb sits b / nb of the period after the start (bin 0 = the start,
    the accent). The one placement every T3 uses (cycle_predictions; the studies that read their own predictors at the
    tracker's cycles)."""
    return start + np.asarray(bins, float) / max(1, nb) * period_s


def peaks(pat: np.ndarray, min_peak: float = PEAK_MIN) -> np.ndarray:
    if len(pat) < 3:
        return np.zeros(0, int)
    left, right = np.roll(pat, 1), np.roll(pat, -1)
    return np.flatnonzero((pat >= left) & (pat > right) & (pat >= min_peak))


def pair_index(ref: np.ndarray, est: np.ndarray, tol: float) -> list[tuple[int, int]]:
    """A maximum one-to-one matching within tol, as (ref index, est index). `est` must be sorted. Closest pairs are
    taken first, then augmenting paths (Kuhn's, as cycle_choice_ref.max_matching) add every pair the greedy pass
    missed: closest-first alone can take a pair that leaves two others unmatched (2026-12-07, the measurement review),
    so it under-counted matches on dense or conflicting hits."""
    nbr = [list(range(np.searchsorted(est, r - tol), np.searchsorted(est, r + tol, side="right"))) for r in ref]
    for i, js in enumerate(nbr):
        js.sort(key=lambda j, r=ref[i]: abs(r - est[j]))
    cand = sorted((abs(ref[i] - est[j]), i, j) for i, js in enumerate(nbr) for j in js)
    of_ref: dict[int, int] = {}
    of_est: dict[int, int] = {}
    for _, i, j in cand:
        if i not in of_ref and j not in of_est:
            of_ref[i], of_est[j] = j, i
    for i0 in range(len(ref)):
        if i0 in of_ref or not nbr[i0]:
            continue
        # an augmenting path from i0 (iterative depth-first search; each est visited once per search)
        seen: set[int] = set()
        parent: dict[int, tuple[int, int | None]] = {}   # est -> (ref that reached it, the est that ref held)
        stack = [(i0, iter(nbr[i0]))]
        end = None
        while stack and end is None:
            i, it = stack[-1]
            for j in it:
                if j in seen:
                    continue
                seen.add(j)
                parent[j] = (i, of_ref.get(i))
                if j not in of_est:
                    end = j
                else:
                    stack.append((of_est[j], iter(nbr[of_est[j]])))
                break
            else:
                stack.pop()
        if end is None:
            continue
        j = end
        while j is not None:   # flip the path: each ref on it takes the est that reached it
            i, prev = parent[j]
            of_ref[i], of_est[j] = j, i
            j = prev if i != i0 else None
    return sorted(of_ref.items())


def pairs(ref: np.ndarray, est: np.ndarray, tol: float) -> list[tuple[float, float]]:
    """One-to-one matches, closest first, as (ref time, est time). `est` must be sorted."""
    return [(float(ref[i]), float(est[j])) for i, j in pair_index(ref, est, tol)]


def lock(ph: np.ndarray) -> float:
    return max(abs(np.exp(2j * np.pi * m * ph).mean()) for m in (1, 2, 4))


def auroc(score: np.ndarray, ok: np.ndarray) -> float:
    """P(score of a success > score of a failure); nan if either class is empty."""
    s, y = np.asarray(score, float), np.asarray(ok, bool)
    good = ~np.isnan(s)
    s, y = s[good], y[good]
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    ranks = avg_ranks(s)
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def avg_ranks(x: np.ndarray) -> np.ndarray:
    """Ranks 1..n, ties given the mean of the ranks they span (the convention Spearman's rho and the Mann-Whitney
    AUROC both need)."""
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        m = x == v
        ranks[m] = ranks[m].mean()
    return ranks


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman's rho: Pearson's correlation of the tie-averaged ranks. (Until 2026-12-04 ties got arbitrary
    distinct ranks, argsort of argsort, which biases rho on tied data such as 0/1 signals and F values.)"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    good = ~(np.isnan(a) | np.isnan(b))
    a, b = a[good], b[good]
    if len(a) < 5 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(np.corrcoef(avg_ranks(a), avg_ranks(b))[0, 1])


def low_quartile_ratio(score: np.ndarray, ok: np.ndarray) -> float:
    """The failure rate of the bottom quartile over the rest's (Holzapfel's asymmetry). The bottom quartile is by tie-
    averaged rank (avg_ranks <= n / 4): a tie group belongs to it only when its mean rank does. Until 2026-12-07 it was
    every window at or under the 25th percentile, so a tied signal (a 0/1 flag, mostly 0) put most windows "low" and
    left the rest too few to fail, and the ratio came out inf. nan when either side is empty."""
    s, y = np.asarray(score, float), np.asarray(ok, bool)
    good = ~np.isnan(s)
    s, y = s[good], y[good]
    if len(s) < 8:
        return float("nan")
    lo = avg_ranks(s) <= len(s) / 4
    if not lo.any() or lo.all():
        return float("nan")
    f_lo, f_hi = 1 - y[lo].mean(), 1 - y[~lo].mean()
    return float(f_lo / f_hi) if f_hi > 0 else float("inf") if f_lo > 0 else float("nan")


def window_starts(tl: np.ndarray, end: float) -> list[float]:
    """Window starts (label clock) from warm-up in HOP_S steps while the window fits before `end`, skipping
    windows with fewer than 10 rows. tl: the rows' times on the label clock."""
    out, w0 = [], WARMUP_S
    while w0 + WIN_S <= end:
        if (((tl >= w0) & (tl < w0 + WIN_S)).sum()) >= 10:
            out.append(w0)
        w0 += HOP_S
    return out


def t3_windows(pred: np.ndarray, span: tuple[float, float], hits: np.ndarray, starts: list[float],
               tol: float = DRUM_TOL_SEC, offset: float = T3_OFFSET_S) -> tuple[list[float], float]:
    """T3 per window: predicted hit times (label clock) against the human hits (kicks for T3, snares for T3s),
    +-tol (DRUM_TOL_SEC, 50 ms; T3_30 passes 30 ms) one-to-one, F. Only hits inside `span` (the stretch the
    predictions cover) count, and only windows inside it are scored (nan otherwise). offset: subtracted from the
    predictions; T3's is T3_OFFSET_S (the known lag already applied, no search: every study passes nothing else, a
    source check in test_t3_known_lag.py). Returns (T3 per window start, the offset used s)."""
    pred = np.sort(np.asarray(pred, float))
    act_all = hits[(hits >= span[0]) & (hits < span[1])]
    offset = float(offset)
    # Matched globally, not per cycle: per-cycle matching would drop a hit that sits on a cycle boundary into
    # the cycle that didn't predict it.
    # Each pair is counted in the window of its human hit, each unmatched hit or prediction in its own: a pair
    # that straddles a window edge then counts as one hit, not as a miss in one window and a false one in the next.
    # Unmatched predictions and hits by index, not by value: two predictions at the same time (two cycles that both
    # predict a kick there) are two predictions, and one unmatched is a false one (np.setdiff1d by value dropped it).
    est = pred - offset
    mi = pair_index(act_all, est, tol)
    pair_t = act_all[[i for i, _ in mi]] if mi else np.zeros(0)
    used_e, used_a = np.zeros(len(est), bool), np.zeros(len(act_all), bool)
    for i, j in mi:
        used_a[i], used_e[j] = True, True
    un_pred, un_act = est[~used_e], act_all[~used_a]
    out = []
    for w0 in starts:
        w1 = w0 + WIN_S
        if w0 >= span[0] and w1 <= span[1]:
            m = int(((pair_t >= w0) & (pair_t < w1)).sum())
            u = int(((un_pred >= w0) & (un_pred < w1)).sum() + ((un_act >= w0) & (un_act < w1)).sum())
            out.append(2 * m / (2 * m + u) if m + u else float("nan"))
        else:
            out.append(float("nan"))
    return out, offset


def t3_offset_search(pred: np.ndarray, span: tuple[float, float], hits: np.ndarray,
                     tol: float = DRUM_TOL_SEC) -> float | None:
    """The constant offset (s) that maximises T3's total F over the track, searched over OFFSET_SEARCH_S (+-100 ms):
    T3's offset until 2026-12-05, now the cross-check only (offset_check). F is flat over a tolerance-wide plateau:
    take its middle, then refine by the median timing error of the matched pairs (the first maximum alone would report
    the plateau's edge, not the offset). None without predictions."""
    pred = np.sort(np.asarray(pred, float))
    if not len(pred):
        return None
    act_all = hits[(hits >= span[0]) & (hits < span[1])]

    def total_f(off: float) -> float:
        n = len(act_all) + len(pred)
        return 2 * len(pairs(act_all, pred - off, tol)) / n if n else 0.0

    fs = np.array([total_f(o) for o in OFFSET_SEARCH_S])
    off0 = float(np.median(OFFSET_SEARCH_S[fs >= fs.max() - 1e-9]))
    res = [p - a for a, p in pairs(act_all, pred - off0, tol)]
    return off0 + (float(np.median(res)) if res else 0.0)


# The track a study is scoring (set at the top of its study_track / synthetic_row): offset_check names it in every
# message, so a flag from the pattern-sequence or cycle-choice tables says which track it came from (2026-12-07).
TRACK: contextvars.ContextVar[str] = contextvars.ContextVar("TRACK", default="")


def names_track(fmt: str = "{}"):
    """Decorator for a study's study_track / synthetic_row: the track (its first argument, through `fmt`) is TRACK for
    the call and reset after it, so nothing leaks into the next call or the next test."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(name, *a, **k):
            tok = TRACK.set(fmt.format(name))
            try:
                return fn(name, *a, **k)
            finally:
                TRACK.reset(tok)
        return wrapper
    return deco


def offset_check(pred: np.ndarray, span: tuple[float, float], hits: np.ndarray, what: str,
                 tol: float = DRUM_TOL_SEC) -> HL.LagCheck:
    """T3's offset cross-check: T3 is scored at T3_OFFSET_S (the known lag, no search), and the +-100 ms search
    (t3_offset_search) is set beside it as harness_lag does for the detection lag: a disagreement beyond
    harness_lag.DISAGREE_S (20 ms), or no search answer, is printed and flagged (`disagrees`). It never sets T3's
    offset. `lag_s` of the returned check is T3_OFFSET_S; D3 reads the search's offset from `search_s`."""
    track = TRACK.get()
    what = f"{track} {what}" if track and not what.startswith(track) else what
    return HL.cross_check(t3_offset_search(pred, span, hits, tol), T3_OFFSET_S, what, kind="T3 offset")


# --- Extensions for pattern prediction (plan section 6, 2026-12-04): beside T3, changing none of it ----------------

HORIZONS = (1, 2, 4)
TOL_TIGHT = 0.030          # T3 at +-30 ms beside +-50 ms (Davies & Boeck 2014)


def horizon_predictions(cycles: list[tuple[float, float, np.ndarray]],
                        h: int) -> tuple[np.ndarray, tuple[float, float]]:
    """T3 at horizon h: at each wrap, the kicks predicted for the cycle h cycles ahead. cycles: (start, period s,
    the times this wrap predicts in its own cycle) per wrap, as score_windows builds them. The cycle h ahead is this
    wrap's pattern placed by this wrap's period and phase, extrapolated (h - 1) periods from this wrap: no later wrap
    is read. h = 1 is T3. Returns (predicted times, sorted; the span they cover: from the first wrap's target cycle to
    the end of the last's)."""
    if h < 1:
        raise ValueError(f"horizon must be >= 1, not {h}")
    if not cycles:
        return np.zeros(0), (0.0, 0.0)
    pred = np.sort(np.concatenate([np.asarray(c[2], float) + (h - 1) * c[1] for c in cycles]))
    return pred, (cycles[0][0] + (h - 1) * cycles[0][1], cycles[-1][0] + h * cycles[-1][1])


def t3_tight(pred: np.ndarray, span: tuple[float, float], hits: np.ndarray, starts: list[float],
             offset: float = T3_OFFSET_S) -> list[float]:
    """T3 at +-TOL_TIGHT (30 ms) beside T3's +-50 ms, at T3's own offset (T3_OFFSET_S: the track's latency is the
    same at either tolerance)."""
    return t3_windows(pred, span, hits, starts, tol=TOL_TIGHT, offset=offset)[0]


def t3_horizons(cycles: list[tuple[float, float, np.ndarray]], hits: np.ndarray, starts: list[float],
                horizons=HORIZONS, tol: float = DRUM_TOL_SEC) -> dict:
    """T3 per window at each horizon, on the windows every horizon covers (nan elsewhere), so the horizons are
    compared on the same music. Every horizon is scored at T3's offset (T3_OFFSET_S, the known lag): a constant latency
    doesn't depend on how far ahead a prediction reaches. (Until 2026-12-05 the offset was searched once, at horizon 1,
    and kept at every horizon.) Returns {h: [T3 per window]}."""
    per = {}
    for h in horizons:
        pred, span = horizon_predictions(cycles, h)
        per[h], _ = t3_windows(pred, span, hits, starts, tol=tol)
    common = np.all([np.isfinite(np.asarray(v, float)) for v in per.values()], axis=0) if per else np.zeros(0, bool)
    return {h: [float(x) if c else float("nan") for x, c in zip(v, common)] for h, v in per.items()}


# --- the trivial baselines (plan section 6, 2026-12-07): what a feature must beat before it predicts anything --------


def trace_cycles(trace) -> list[tuple[float, float]]:
    """(start s, period s) of every cycle call in a harness signals trace (rhythm_xref.Run.trace: ("C", [frame, back,
    period], ...)), on the harness clock: the chip's own cycles, as every memory study drives them."""
    return [(report_start(float(ins[0]), float(ins[1])), float(ins[2]) / FPS_SPECTRAL)
            for kind, ins, _ in trace if kind == "C"]


def beat_baseline(cycles) -> list[tuple[float, float, np.ndarray]]:
    """The label-free trivial predictor: an accent on every beat of the tracker's own cycles, i.e. each cycle predicts
    one kick, at its start (bin 0 of one bin). cycles: (start, period) pairs, or TrackerCycle. It reads no pattern and
    no label: a memory that doesn't beat it isn't predicting the pattern, only the tracker's beat."""
    out = []
    for c in cycles:
        s, p = (c.start, c.period_s) if isinstance(c, TrackerCycle) else (float(c[0]), float(c[1]))
        out.append((s, p, place(s, p, [0], 1)))
    return out


def beat_baseline_t3(cycles, hits: np.ndarray, starts: list[float], lag: float, horizons=HORIZONS) -> dict:
    """The beat baseline's T3 per window at each horizon (cycles on the harness clock, hits and starts on the label
    clock; at the known lag, T3's own placement and horizons). {h: [T3 per window]}."""
    placed = [(s - lag, p, t - lag) for s, p, t in beat_baseline(cycles)]
    return t3_horizons(placed, hits, starts, horizons) if placed else {h: [float("nan")] * len(starts)
                                                                        for h in horizons}


def grid_beats(beat_s: float, origin_s: float, t0: float, t1: float) -> np.ndarray:
    """The human grid's beats (blinky_scoring.adtof_refine.track_grid: beat_s, origin_s) in [t0, t1), label clock."""
    k0, k1 = math.ceil((t0 - origin_s) / beat_s), math.ceil((t1 - origin_s) / beat_s)
    return origin_s + np.arange(k0, k1) * beat_s


def grid_baseline_t3(beat_s: float, origin_s: float, hits: np.ndarray, starts: list[float], end: float) -> list[float]:
    """Context, not a predictor (it reads the labels): a kick on every beat of the human grid, scored as T3 over
    [warm-up, end) on the label clock. Four-on-the-floor tracks score about 1 on it."""
    pred = grid_beats(beat_s, origin_s, WARMUP_S, end)
    return t3_windows(pred, (WARMUP_S, end), hits, starts)[0]


def baseline_t3(cycles, hits: np.ndarray, starts: list[float], lag: float, grid: dict | None = None,
                end: float | None = None) -> dict:
    """Both baselines per window, as a T3 table: beat_h1/h2/h4 (the tracker's own cycles, label-free) and grid_h1
    (the human grid, context; only with `grid`, track_grid's dict, and `end`, label clock)."""
    out = {f"beat_h{h}": v for h, v in beat_baseline_t3(cycles, hits, starts, lag).items()}
    if grid is not None and end is not None:
        out["grid_h1"] = grid_baseline_t3(grid["beat_s"], grid["origin_s"], hits, starts, end)
    return out


def brier(p_cycles: list[np.ndarray], cycles: list[tuple[float, float]], hits: np.ndarray) -> dict:
    """The probabilistic slot score (plan section 6): for a predictor that gives a hit probability per bin of each
    cycle (S3's alpha/(alpha + beta), the multi-bar memory), the mean over every bin of every cycle of (p - y)^2, y = 1
    where a human hit falls in the bin (repetition.cycle_hits: nearest bin, collected from half a bin before the
    start). No +-1-bin snap, so timing counts too. Beside it the base-rate predictor's score on the same bins (r, the
    share of bins hit, everywhere: r(1 - r)). Returns {"brier", "base", "bins"}; nan with no bins."""
    se, ys = [], []
    for p, (start, period_s) in zip(p_cycles, cycles, strict=True):
        p = np.asarray(p, float)
        y = REP.cycle_hits(np.asarray(hits, float), start, period_s, len(p)).astype(float)
        se.append((p - y) ** 2)
        ys.append(y)
    if not se:
        return {"brier": float("nan"), "base": float("nan"), "bins": 0}
    y = np.concatenate(ys)
    r = float(y.mean())
    return {"brier": float(np.concatenate(se).mean()), "base": float(((r - y) ** 2).mean()), "bins": int(len(y))}


def score_windows(rows: np.ndarray, cycles: list[TrackerCycle], kicks: np.ndarray, snares: np.ndarray,
                  det: np.ndarray, lag: float, beat_s: float, end: float,
                  what: str = "T3", origin_s: float | None = None) -> tuple[list[dict], HL.LagCheck, int]:
    """Per-window T1-T4 and signal means. cycles: the tracker's (tracker_cycles), each predicting with the pattern it
    held at its start. Clocks: rows and cycles are the harness clock (s via t_ms; the cycles' frames / 62.5),
    kicks/snares/det the label clock; harness = label + lag. T3 is scored at the known lag (T3_OFFSET_S), with the
    offset search as a cross-check (offset_check, named `what` in its message). Returns (windows, the T3 offset
    check, cycles). Beside T3, the trivial baselines (plan section 6, 2026-12-07): T3_beat, an accent on every beat of
    the same cycles (label-free), and T3_grid, a kick on every beat of the human grid (context; origin_s: track_grid's,
    nan without it)."""
    t = rows["t_ms"] / 1000.0
    beat_frames = beat_s * FPS_SPECTRAL
    hits, hcls = drum_hits(kicks, snares)
    is_kick = np.array(["kick" in c for c in hcls])

    # T1 per row
    ok_row = np.zeros(len(rows), bool)
    for m in (0.5, 1.0, 2.0, 4.0):
        ok_row |= np.abs(rows["period_f"] / (beat_frames * m) - 1.0) <= TOL

    # T3 per cycle: predicted kicks (harness clock) and the cycle span, at the tracker's own cycles. (Until 2026-12-05
    # the pattern dump's wraps, each start rebuilt as wrap row time - row phase x period: plan 10 item 7.)
    placed = cycle_predictions(cycles)

    # Predicted kicks over the whole track, matched one-to-one to the human kicks globally (t3_windows).
    pred_h = np.sort(np.concatenate([c[2] for c in placed])) if placed else np.zeros(0)
    span = (placed[0][0] - lag, placed[-1][0] + placed[-1][1] - lag) if placed else (0.0, 0.0)

    # rows' time on the label clock
    tl = t - lag
    phase = rows["phase"]
    sig_rows = {s: rows[s] for s in ROW_SIGNALS}
    names = rows.dtype.names or ()
    for s_ in FW_SIGNALS:
        col = "peakiness" if s_ == "fw_peakiness" else s_
        if col in names:
            sig_rows[s_] = rows[col]
    lock_ok = None
    if "lock_period" in names:
        # nan before the firmware's first lock (lock_period 0): no lock yet is not a wrong lock
        lp = np.where(rows["lock_period"] > 0, rows["lock_period"], np.nan)
        lock_ok = np.full(len(rows), np.nan)
        hit = np.zeros(len(rows), bool)
        for m in (0.5, 1.0, 2.0, 4.0):
            hit |= np.abs(lp / (beat_frames * m) - 1.0) <= TOL
        lock_ok[np.isfinite(lp)] = hit[np.isfinite(lp)]
    per = rows["periodicity"]
    sig_rows["presence"] = np.where(per > 1e-6, rows["rhythm"] / np.maximum(per, 1e-6), np.nan)
    sig_rows["slot_active"] = (rows["slot"] >= 0).astype(float)
    pat_t = np.array([c[0] - lag for c in placed]) if placed else np.zeros(0)
    pat_peaky = np.array([1.0 - float(c.pattern.mean()) if len(c.pattern) else np.nan for c in cycles])

    starts = window_starts(tl, end - lag)
    t3, _ = t3_windows(pred_h - lag, span, kicks, starts)
    t3chk = offset_check(pred_h - lag, span, kicks, what)   # the search: a cross-check only, never T3's offset
    # The section 6 extensions, beside T3 (which they leave unchanged): T3 at +-30 ms, and the horizons on their
    # common windows (T3_h1 is T3 on those windows); all at T3's offset.
    t3_30 = t3_tight(pred_h - lag, span, kicks, starts)
    hz = t3_horizons([(c[0] - lag, c[1], c[2] - lag) for c in placed], kicks, starts)
    t3_beat = beat_baseline_t3(cycles, kicks, starts, lag, (1,))[1]
    t3_grid = (grid_baseline_t3(beat_s, origin_s, kicks, starts, end - lag) if origin_s is not None
               else [float("nan")] * len(starts))

    # T4 likewise: detections matched to the human hits once over the track; each pair is counted in its hit's
    # window, each unmatched detection or hit in its own (per-window matching made a pair straddling an edge a miss
    # in one window and a false hit in the next).
    det = np.sort(np.asarray(det, float))
    det_t, det_m, hit_m = det.copy(), np.zeros(len(det), bool), np.zeros(len(hits), bool)
    for i, j in pair_index(hits, det, DRUM_TOL_SEC):
        det_t[j], det_m[j], hit_m[i] = hits[i], True, True

    rng = np.random.default_rng(1)
    wins = []
    for i, (w0, t3w) in enumerate(zip(starts, t3)):
        w1 = w0 + WIN_S
        rm = (tl >= w0) & (tl < w1)
        rec = {"t0": round(w0, 2)}
        rec["T1"] = float(ok_row[rm].mean())
        if lock_ok is not None:
            v = lock_ok[rm]
            rec["T1_lock"] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
        kw = kicks[(kicks >= w0) & (kicks < w1)]
        if len(kw) >= 4:
            idx = np.clip(np.searchsorted(tl, kw), 0, len(tl) - 1)
            nul = np.mean([lock(phase[rng.integers(np.flatnonzero(rm)[0], np.flatnonzero(rm)[-1] + 1, len(kw))])
                           for _ in range(NULL_DRAWS)])
            rec["T2"] = float(lock(phase[idx]) - nul)
        else:
            rec["T2"] = float("nan")
        rec["T3"] = t3w
        rec["T3_30"] = t3_30[i]
        rec["T3_beat"], rec["T3_grid"] = t3_beat[i], t3_grid[i]
        for h in HORIZONS:
            rec[f"T3_h{h}"] = hz[h][i]
        dw = (det_t >= w0) & (det_t < w1)
        hw = (hits >= w0) & (hits < w1)
        if dw.any() and hw.any():
            rec["T4_precision"] = float(det_m[dw].mean())
            kk = hw & is_kick
            rec["T4_kick_recall"] = float(hit_m[kk].mean()) if kk.any() else float("nan")
        else:
            rec["T4_precision"] = rec["T4_kick_recall"] = float("nan")
        for s, v in sig_rows.items():
            vv = v[rm]
            rec[s] = float(np.nanmean(vv)) if np.isfinite(vv).any() else float("nan")
        pm = (pat_t >= w0) & (pat_t < w1)
        rec["peakiness"] = float(np.nanmean(pat_peaky[pm])) if pm.any() else float("nan")
        wins.append(rec)
    return wins, t3chk, len(placed)


def detection_lag(det_h: np.ndarray, labels, end: float, known_s: float, what: str) -> HL.LagCheck:
    """The detections' lag (s; harness clock = label clock + lag): the known lag `known_s` (harness_lag: ONSET_S for
    the picked onsets, KICK_EVENT_S for the kick events), with blinky_scoring's search of the detections against the
    human kicks + snares after warm-up as the cross-check only (plan 10 item 7: a flat search picked -10 ms on
    techno-minimal-01)."""
    lab = labels.window(WARMUP_S, end)
    return HL.known(det_h, sorted(lab.kicks + lab.snares), end - WARMUP_S, known_s, what)


def score_track(rows: np.ndarray, cycles: list[TrackerCycle], det_h: np.ndarray, labels, beat_s: float, end: float,
                lag: float, what: str = "T3", origin_s: float | None = None) -> tuple[list[dict], HL.LagCheck, int]:
    """One track on one clock: the detections (det_h - lag), the rows and the cycles (score_windows) all moved onto
    the label clock by the known lag. Returns (windows, the T3 offset check, cycles)."""
    kicks = np.asarray([k for k in labels.kicks if WARMUP_S <= k <= end], float)
    snares = np.asarray([s for s in labels.snares if WARMUP_S <= s <= end], float)
    return score_windows(rows, cycles, kicks, snares, det_h - lag, lag, beat_s, end, what, origin_s)


def study_track(stem: str, exe: str, fps: float, ffmpeg: str, tmpd: Path) -> dict:
    from blinky_scoring import adtof_refine as R  # newer than the corpus pin: only the studies need it
    pcm = tmpd / f"{stem}.pcm"
    decode(ffmpeg, CORPUS / f"{stem}.mp3", pcm, DEVICE_LEVEL_DB)
    labels = load_drum_labels(CORPUS / "drums_human" / f"{stem}.drums.json", CORPUS / f"{stem}.onsets_consensus.json")
    st = tmpd / f"{stem}_sig.csv"
    rows = run_harness(exe, pcm, tmpd / f"{stem}.csv", fps, 0.25, 1, [f"--signals-trace={st}"])
    cycles = tracker_cycles(st)
    st.unlink()
    t = rows["t_ms"] / 1000.0
    end = float(t[-1])
    det, _ = edges(rows)
    g = R.track_grid(np.asarray(labels.kicks), np.asarray(labels.snares), end)
    chk = detection_lag(det, labels, end, HL.ONSET_S, f"{stem} onsets")
    wins, t3chk, ncycles = score_track(rows, cycles, det, labels, g["beat_s"], end, chk.lag_s, f"{stem} T3",
                                       g["origin_s"])

    def mean(k):
        v = np.array([w[k] for w in wins], float)
        return round(float(np.nanmean(v)), 3) if np.isfinite(v).any() else None

    return {"track": stem, "bpm": g["bpm"], "grid_fit_12ms": g["fit_within_12ms"], **chk.as_dict(),
            **t3_offset_dict(t3chk), "cycles": ncycles, "windows": wins,
            "T1": mean("T1"), "T2": mean("T2"), "T3": mean("T3"), "T3_beat": mean("T3_beat"), "T3_grid": mean("T3_grid"),
            "T4_precision": mean("T4_precision"), "T4_kick_recall": mean("T4_kick_recall")}


def baseline_deltas(tracks: list[dict], key: str = "T3", base: str = "T3_beat") -> dict:
    """Per track, mean(key) - mean(base) over the windows where both are scored."""
    out = {}
    for tr in tracks:
        v = np.array([[w.get(key, np.nan), w.get(base, np.nan)] for w in tr["windows"]], float).reshape(-1, 2)
        ok = np.isfinite(v).all(axis=1)
        if ok.any():
            out[tr["track"]] = round(float(v[ok, 0].mean() - v[ok, 1].mean()), 3)
    return out


def baseline_line(tracks: list[dict]) -> str:
    """The trivial baselines beside T3 (plan section 6, 2026-12-07)."""
    import verdict as V
    m = lambda k: f3(round(float(np.mean([t[k] for t in tracks if t.get(k) is not None])), 3)  # noqa: E731
                     if any(t.get(k) is not None for t in tracks) else None)
    return (f"BASELINE: mean T3 {m('T3')}; an accent on every beat of the tracker's own cycles (label-free) "
            f"{m('T3_beat')}; a kick on every human-grid beat (context) {m('T3_grid')}. T3 - beat baseline: "
            + V.line(V.summarize(baseline_deltas(tracks), V.kick_noise("1x"))))


def t3_offset_dict(chk: HL.LagCheck) -> dict:
    """A track record's T3 offset fields: the offset T3 is scored at (T3_OFFSET_S), the search's (the cross-check)
    and whether they disagree."""
    ms = lambda v: None if v is None else round(v * 1000.0, 1)  # noqa: E731
    return {"t3_offset_ms": ms(chk.lag_s), "t3_offset_search_ms": ms(chk.search_s),
            "t3_offset_disagrees": chk.disagrees}


def t3_offset_checks(tracks: list[dict]) -> list[HL.LagCheck]:
    """t3_offset_dict read back from the track records, for harness_lag.summary(..., kind="T3 offset")."""
    s = lambda v: None if v is None else v / 1000.0  # noqa: E731
    return [HL.LagCheck(what=r["track"], lag_s=r["t3_offset_ms"] / 1000.0, search_s=s(r["t3_offset_search_ms"]),
                        ambiguous=False, runner_up_s=None, disagrees=r["t3_offset_disagrees"]) for r in tracks]


def track_bar(n: int) -> int:
    """Tracks that must share a signal's sign: ceil(9/11 * n) of the n judgeable tracks (those with both right and
    wrong windows, so a defined AUROC; ties count toward n). The 9 of 11 the plan started with, kept as a share as
    reviews are added (owner, 2026-12-04). Integer arithmetic, so no float rounding at exact multiples."""
    return -(-9 * n // 11)


POOL_MIN_FIT = 0.95   # plan section 6: a track whose human grid fits below this (track_grid's share of hits within
#                       12 ms of its 16th grid) is reported per track but kept out of the pooled numbers: T1 reads that
#                       grid's beat, so a poor fit makes T1 wrong in pooled windows (pattern_loss_study's rule too)


def pooled_tracks(tracks: list[dict], min_fit: float = POOL_MIN_FIT) -> list[dict]:
    """The tracks pooled numbers use: a track without a recorded fit is kept (studies that don't record it)."""
    return [tr for tr in tracks if tr.get("grid_fit_12ms") is None or tr["grid_fit_12ms"] >= min_fit]


def evaluate(tracks: list[dict], signals: list[str] | None = None) -> list[dict]:
    """Each signal against T1 and T3. The pooled numbers (AUROC, the low-quartile ratio, Spearman) leave out tracks
    whose grid fits poorly (pooled_tracks, plan section 6); the within-track counts read every track."""
    allw = [w for tr in pooled_tracks(tracks) for w in tr["windows"]]
    col = lambda k, ws=allw: np.array([w[k] for w in ws], float)  # noqa: E731
    out = []
    for s in (signals or SIGNALS):
        r = {"signal": s, "left_out_of_pool": [tr.get("track") for tr in tracks
                                                 if tr.get("grid_fit_12ms") is not None
                                                 and tr["grid_fit_12ms"] < POOL_MIN_FIT]}
        for tgt, thr in (("T1", 0.5), ("T3", 0.5)):
            v = col(tgt)
            keep = ~np.isnan(v)
            ok = v >= thr
            r[f"{tgt}_auroc"] = auroc(col(s)[keep], ok[keep])
            r[f"{tgt}_lowq_fail_ratio"] = low_quartile_ratio(col(s)[keep], ok[keep])
            pos = neg = judge = 0
            for tr in tracks:
                tv = col(tgt, tr["windows"])
                kk = ~np.isnan(tv)
                a = auroc(col(s, tr["windows"])[kk], tv[kk] >= thr)
                if not np.isnan(a):
                    pos, neg, judge = pos + (a > 0.5), neg + (a < 0.5), judge + 1
            r[f"{tgt}_tracks_pos_neg"] = [int(pos), int(neg)]
            r[f"{tgt}_tracks_judgeable"] = int(judge)
        for tgt in ("T2", "T3", "T4_precision", "T4_kick_recall"):
            r[f"{tgt}_spearman"] = spearman(col(s), col(tgt))
        r["votes_T1"] = bool(r["T1_auroc"] >= 0.7 and r["T1_tracks_pos_neg"][0] >= track_bar(r["T1_tracks_judgeable"])
                            and r["T1_lowq_fail_ratio"] >= 2)
        r["votes_T3"] = bool(r["T3_auroc"] >= 0.7 and r["T3_tracks_pos_neg"][0] >= track_bar(r["T3_tracks_judgeable"])
                            and r["T3_lowq_fail_ratio"] >= 2)
        out.append(r)
    return out


def f3(v) -> str:
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}" if isinstance(v, float) else str(v)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", required=True)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--ffmpeg")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    ffmpeg = find_ffmpeg(a.ffmpeg)
    tracks = []
    with tempfile.TemporaryDirectory() as tmp:
        for stem in reviewed():
            tracks.append(study_track(stem, a.harness, a.fps, ffmpeg, Path(tmp)))
            r = tracks[-1]
            print(f"{stem:28s} T1 {f3(r['T1'])}  T2 {f3(r['T2'])}  T3 {f3(r['T3'])}  "
                  f"P {f3(r['T4_precision'])}  kickR {f3(r['T4_kick_recall'])}  windows {len(r['windows'])}", flush=True)
    w0 = next((tr["windows"][0] for tr in tracks if tr["windows"]), {})
    fw = [k for k in FW_SIGNALS if k in w0]
    sig = evaluate(tracks, SIGNALS + fw)
    nw = sum(len(tr["windows"]) for tr in tracks)
    lines = ["## Phase 1: do the tracker's confidences predict being right?", "",
             f"{len(tracks)} complete reviews, {nw} windows of {WIN_S:g} s (hop {HOP_S:g} s), device level, {a.fps:.0f} fps.", "",
             "### How often the tracker is right", "",
             "| track | grid fit | T1 period ok | T2 kick phase excess | T3 next-cycle kick F | T4 precision | T4 kick recall | T3 offset search ms (cross-check) |",
             "|---|---|---|---|---|---|---|---|"]
    for r in tracks:
        lines.append(f"| {r['track']} | {r['grid_fit_12ms']:.2f} | {f3(r['T1'])} | {f3(r['T2'])} | {f3(r['T3'])} | "
                     f"{f3(r['T4_precision'])} | {f3(r['T4_kick_recall'])} | {r['t3_offset_search_ms']}"
                     f"{' (disagrees)' if r['t3_offset_disagrees'] else ''} |")
    lines += ["", baseline_line(tracks)]
    lines += ["", "### Each signal against correctness", "",
              "AUROC: probability a right window has a higher value than a wrong one (0.5 = no information). "
              "Tracks +/-: tracks where the AUROC is above / below 0.5. Low-q ratio: failure rate in the "
              "bottom quartile over the rest.", "",
              "| signal | T1 AUROC | T1 tracks +/- | T1 low-q ratio | T3 AUROC | T3 tracks +/- | T3 low-q ratio | "
              "rho T2 | rho T3 | rho P | rho kickR | vote |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sig:
        vote = ", ".join(k[-2:] for k in ("votes_T1", "votes_T3") if r[k]) or "no"
        lines.append(f"| {r['signal']} | {f3(r['T1_auroc'])} | {r['T1_tracks_pos_neg'][0]}/{r['T1_tracks_pos_neg'][1]} | "
                     f"{f3(r['T1_lowq_fail_ratio'])} | {f3(r['T3_auroc'])} | {r['T3_tracks_pos_neg'][0]}/{r['T3_tracks_pos_neg'][1]} | "
                     f"{f3(r['T3_lowq_fail_ratio'])} | {f3(r['T2_spearman'])} | {f3(r['T3_spearman'])} | "
                     f"{f3(r['T4_precision_spearman'])} | {f3(r['T4_kick_recall_spearman'])} | {vote} |")
    if "T1_lock" in w0:
        lines += ["", "### The firmware's S1 lock (reported only) against today's period", "",
                  "| track | T1 today | T1 lock |", "|---|---|---|"]
        for r in tracks:
            v = np.array([w.get("T1_lock", np.nan) for w in r["windows"]], float)
            t1l = float(np.nanmean(v)) if np.isfinite(v).any() else None
            lines.append(f"| {r['track']} | {f3(r['T1'])} | {f3(t1l)} |")
    lines += [""] + HL.summary([HL.LagCheck.from_dict(r, r["track"]) for r in tracks])
    lines += [""] + HL.summary(t3_offset_checks(tracks), kind="T3 offset")
    text = "\n".join(lines)
    print("\n" + text)
    if a.json:
        a.json.write_text(json.dumps({"tracks": tracks, "signals": sig}, indent=1, default=float))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
