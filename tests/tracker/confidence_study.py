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
import math
import contextvars
import functools
import json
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
# expected_lock_windows' bound on its sweep's live states (the joint rotations of the groups alive at once). Past it
# the same expected counts come from EXACT_SAMPLED_DRAWS seeded draws of the same null (2026-12-24: dnb-liquid-jungle
# on staging, chip job e6a4825429d3, six cycles within 2 s from a run of switches: 10^7 joint rotations, the scorer
# never finished).
EXACT_MAX_STATES = 100_000
EXACT_SAMPLED_DRAWS = 4000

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
    taken first, then augmenting paths (Kuhn's, as stream_choice_ref.max_matching) add every pair the greedy pass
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


def span_window_starts(end_label: float) -> list[float]:
    """Every window start (label clock) from warm-up in HOP_S steps while the window fits before `end_label`: the
    memory studies' grid (window_starts without the row count; pattern_sequence_study's until 2026-12-08)."""
    out, w0 = [], WARMUP_S
    while w0 + WIN_S <= end_label:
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
    the plateau's edge, not the offset). With several disjoint maximal plateaus the first is taken (the median of all
    the maximising offsets could fall between them, where nothing matches). None without predictions."""
    pred = np.sort(np.asarray(pred, float))
    if not len(pred):
        return None
    act_all = hits[(hits >= span[0]) & (hits < span[1])]

    def total_f(off: float) -> float:
        n = len(act_all) + len(pred)
        return 2 * len(pairs(act_all, pred - off, tol)) / n if n else 0.0

    fs = np.array([total_f(o) for o in OFFSET_SEARCH_S])
    best = fs >= fs.max() - 1e-9
    i0 = int(np.argmax(best))
    i1 = i0
    while i1 + 1 < len(best) and best[i1 + 1]:
        i1 += 1
    off0 = float((OFFSET_SEARCH_S[i0] + OFFSET_SEARCH_S[i1]) / 2)
    if total_f(off0) < fs.max() - 1e-9:   # the middle of an even plateau is between grid points: keep its end
        off0 = float(OFFSET_SEARCH_S[i0])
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
    the end of the last's). The wraps are taken in report order, as given: one that starts before its predecessor
    predicts as reported, and "first" and "last" are the first and last reports (plan 4.26, "Cycles in report order":
    the pattern lock reads cycles as T3 does)."""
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


# --- The pattern lock score (plan 4.26, owner 2026-12-08): locking in with the music's repetition -------------------
#
# Truth is anchors, not classes: the human kicks and snares as one deduplicated set (pattern_anchors). Each predictor
# predicts at the tracker's own cycles, as T3 places and extrapolates them (place, horizon_predictions), and is scored
#   (a) by the lock F over the anchors, counted per T3 window (lock_windows) and summed over a track's windows (micro:
#       micro_f, owner 2026-12-08), read above its own chance level: PL = F - F0, F0 the same score with every
#       cycle's predictions rotated by its own uniform whole number of the music's 16ths (rot-16ths: deciding_phases,
#       grid_phases, rotate_cycles; the continuous phase and the predictor's own bins are diagnostics); windows with
#       no anchor are read two ways, counted (PL_f) and left out (PL_u); minor hits are don't-care (minor_hits);
#   (b) by the re-lock time after each boundary (relock): K consecutive matched anchors with no unmatched prediction
#       inside the run, capped;
#   (c) by the entry hit rate H_E: each boundary's first anchor, matched or not (relock's entry_hit).
# Where the plan's text is silent the rules are the ones in each function's docstring; pattern_lock_ref.py, written
# from the plan by another hand with the same rules, is the parity reference (test_pattern_lock_parity.py).

PL_TOL = DRUM_TOL_SEC      # +-50 ms one-to-one, T3's match
DEDUP_S = 0.050            # a kick and a snare in unison are one anchor: non-chaining clusters of 50 ms
BREAK_GAP_S = 6.0          # a label break: a gap of at least G = 6 s between consecutive human kicks (R5)
MERGE_S = 3.0              # a label break and an owner marker this close are one boundary (MIREX's wide window)
LOCK_K = 3                 # the lock: K consecutive matched anchors (Collins & Cross's three taps)
LOCK_KS = (2, 3, 4)        # the sensitivity check, printed, never chosen
TAU_CAP_S = 30.0           # tau's cap after the entry (also the next boundary and the end of the predictions)
W_E_FIXED = 8.0            # the entry-weighted sensitivity row's fixed weight (beside one bar's anchors)
FOTF_SHARE = 0.75          # four-on-the-floor: this share of the kick bars has a kick on each of its 4 beats
SEED = 0                   # the chance level's draws (NULL_DRAWS of them)
EPS_T = 1e-9               # time comparisons at a stated limit (50 ms, 6 s, 3 s) include the limit
GRID_FIT_FLAG = 0.90       # a track whose anchors fit its 16th grid worse than this (track_grid) is flagged: rot-16ths
#                            rotates by those 16ths (a printed flag, never a filter)


class Anchors(NamedTuple):
    """The pattern lock's truth (plan 4.26): one entry per musical event, sorted. t: the cluster's first hit (label
    clock); kick, snare: which classes the cluster holds (the class diagnostics)."""

    t: np.ndarray
    kick: np.ndarray
    snare: np.ndarray


def pattern_anchors(kicks, snares, dedup: float = DEDUP_S) -> Anchors:
    """The union of the human kicks and snares, deduplicated in non-chaining clusters: a hit starts a cluster, and each
    later hit within `dedup` of the cluster's FIRST hit joins it (a chaining merge, against the previous hit, is the
    known mutant). With one-to-one matching at +-50 ms, one prediction can't be credited with two anchors closer than
    the tolerance, hence 50 ms and not track_grid's 12 ms."""
    ev = sorted([(float(k), 0) for k in kicks] + [(float(s), 1) for s in snares])
    t: list[float] = []
    kick: list[bool] = []
    snare: list[bool] = []
    first = -np.inf
    for x, c in ev:
        if x - first <= dedup + EPS_T:      # within dedup of the cluster's first hit: the same musical event
            kick[-1] |= c == 0
            snare[-1] |= c == 1
            continue
        first = x
        t.append(x)
        kick.append(c == 0)
        snare.append(c == 1)
    return Anchors(np.asarray(t, float), np.asarray(kick, bool), np.asarray(snare, bool))


def label_breaks(kicks, gap: float = BREAK_GAP_S, t_from: float = WARMUP_S) -> list[float]:
    """The label breaks: for every gap of at least `gap` between consecutive human kicks, the returning kick (Yadati:
    a break is marked by the removal of the bass drum). The kick only places the boundary; what is scored is the
    anchors. Returns at or after t_from only."""
    k = np.sort(np.asarray(kicks, float))
    return [float(b) for a, b in zip(k[:-1], k[1:]) if b - a >= gap - EPS_T and b >= t_from]


class Boundary(NamedTuple):
    t: float
    sources: tuple[str, ...]    # "label" (a label break), "owner" (an owner section marker), or both when merged
    type: str | None            # the owner marker's type (None: a label break, or a phrase change)


def lock_boundaries(breaks: list[float], owner: list[tuple[float, str | None]] | None = None,
                    merge: float = MERGE_S) -> list[Boundary]:
    """Both boundary sources side by side (plan 4.26, open question 1): each label break, in time order, merges with
    the nearest owner marker not yet merged within `merge` s (a distance tie: the earlier marker); a merged boundary
    takes the owner's time and type. Everything else stays with its own source. Sorted by time."""
    own = sorted(owner or [], key=lambda m: m[0])
    rec = [[float(t), {"owner"}, ty] for t, ty in own]
    used: set[int] = set()
    for b in sorted(breaks):
        best = None
        for i, (t, _) in enumerate(own):
            if i in used or abs(t - b) > merge + EPS_T:
                continue
            if best is None or abs(t - b) < abs(own[best][0] - b):
                best = i
        if best is None:
            rec.append([float(b), {"label"}, None])
        else:
            used.add(best)
            rec[best][1].add("label")
    return [Boundary(t, tuple(sorted(s)), ty) for t, s, ty in sorted(rec, key=lambda r: r[0])]


def owner_markers(edm: Path, stem: str) -> list[tuple[float, str | None]] | None:
    """The owner's section markers on a track (time s, type; None: a phrase change), from a review marked
    sections_reviewed: true, read by blinky_scoring.sections (never the seeds, plan 4.20). None when the track's
    sections aren't reviewed: it has no owner boundaries."""
    from blinky_scoring.sections import load_reviewed_sections   # newer than old corpus pins: only the scorer needs it
    starts, _ = load_reviewed_sections(Path(edm))
    if stem not in starts:
        return None
    return [(float(m.time), m.type) for m in starts[stem]]


def rotate_cycles(cycles: list, phases: list[float]) -> list:
    """Each cycle's predictions rotated by its own phase (s): t -> start + ((t - start + phase) mod period). Each
    cycle keeps its count and spacing; only where they sit against the music changes. cycles: (start, period s,
    times, ...) as horizon_predictions reads them; the rest of each tuple is kept."""
    if len(phases) != len(cycles):
        raise ValueError(f"{len(phases)} phases for {len(cycles)} cycles")
    out = []
    for c, ph in zip(cycles, phases):
        s, p = c[0], c[1]
        t = np.asarray(c[2], float)
        out.append((s, p, s + np.mod(t - s + ph, p), *c[3:]))
    return out


def null_phases(cycles: list, rng: np.random.Generator) -> list[float]:
    """The chance level's draw (plan 4.26): a uniform random phase in [0, period) per cycle. Continuous, not whole
    bins: a grid on every other bin of a 32-bin cycle keeps half its score under whole-bin rotation, so that null
    would depend on the bins."""
    return [float(rng.uniform(0.0, c[1])) for c in cycles]


def bin_phases(cycles: list, rng: np.random.Generator) -> list[float]:
    """rot-bins, printed beside the null for the old rows: a uniform whole number of the cycle's own bins (cycles carry
    nb as their 4th field; memory_loss_study.rotated's chance level), as a phase. A cycle with no bins predicts
    nothing and isn't moved."""
    return [float(rng.integers(0, c[3]) * c[1] / c[3]) if c[3] > 0 else 0.0 for c in cycles]


def grid_phases(cycles: list, rng: np.random.Generator, q: float) -> list[float]:
    """rot-16ths, the deciding chance level (owner's decision 2026-12-08, plan 4.26): each cycle rotated by a uniform
    whole number k of the music's 16ths q (track_grid's beat_s / 4), k in [0, n), n = round(period / q) (at least 1).
    One null for every compared predictor, tied to the music's grid and not to any predictor's bins: a pattern on the
    16th grid at a random 16th, so a shuffled pattern sits at chance and every 16th scores 0. When the period isn't a
    whole number of 16ths the wrapped part lands wrap_remainder off the grid (a diagnostic). The continuous phase
    (null_phases) and the predictor's own bins (bin_phases) are printed beside it, never deciding."""
    if not q > 0:
        raise ValueError(f"the 16th must be > 0 s, not {q}")
    return [float(rng.integers(0, max(1, int(round(c[1] / q)))) * q) for c in cycles]


def deciding_phases(cycles: list, rng: np.random.Generator, q: float) -> list[float]:
    """The null every pattern lock row is decided on: rot-16ths (grid_phases). One switch, so the deciding null is
    named in one place (its must-fail mutant: deciding on the continuous phase)."""
    return grid_phases(cycles, rng, q)


def pair_micro(a: dict, b: dict, mask=None) -> dict:
    """Two predictors' pattern locks (pattern_lock results at one horizon) compared on the windows both score (and
    `mask`): per reading (PL_a, PL_b), each micro (lock_micro). Each predictor is charged for every prediction in those
    windows, wherever the other predicts (owner's decision 2026-12-08: no 0/0 window drops for both)."""
    both = np.asarray(a["real"]["scored"], bool) & np.asarray(b["real"]["scored"], bool)
    if mask is not None:
        both &= np.asarray(mask, bool)
    ma, mb = lock_micro(a, both), lock_micro(b, both)
    return {r: (ma[r]["PL"], mb[r]["PL"]) for r in ("f", "u")}


def bar_cycles(cycles: list, h: int, origin: float, beat_s: float) -> list:
    """The bar null's cycles (2026-12-21): the predictions at horizon h regrouped into the music's bars (track_grid's
    origin and beat, 4 beats a bar, 16 16ths), as (start, bar s, predicted times, 16) per bar that the predictions'
    span touches. Rotating these by rot-16ths (deciding_phases with q = beat_s / 4) moves each prediction by a whole
    number of 16ths within its own bar, whatever cycle it was made on: one chance level for every predictor and every
    cycle length. The per-cycle rot-16ths keeps each tracker cycle's prediction count, so on a beat-long cycle it keeps
    which beats of the bar hold the hits and scores that bar knowledge as chance; and its F0 depends on the cycle's
    length (plan 4.26, 2026-12-14). Under the bar null E[M0] = sum over bars of A_b P_b / 16 (constrained surrogates:
    Theiler et al. 1992; the window defines what the null keeps: Amarasingham et al. 2012)."""
    if not (beat_s > 0):
        raise ValueError(f"the beat must be > 0 s, not {beat_s}")
    pred, span = horizon_predictions(cycles, h)
    if not cycles or span[1] <= span[0]:
        return []
    bar = 4.0 * beat_s
    k0 = int(math.floor((span[0] - origin) / bar))
    k1 = int(math.ceil((span[1] - origin) / bar))
    out = []
    for k in range(k0, k1):
        b0 = origin + k * bar
        t = pred[(pred >= b0) & (pred < b0 + bar)]
        out.append((b0, bar, t, 16))
    return out


def wrap_remainder(period: float, q: float) -> float:
    """|P - n q|, n = round(P / q) (at least 1): how far off the 16th grid rot-16ths puts a prediction that wraps."""
    if not (period > 0 and q > 0):
        raise ValueError(f"period {period} and 16th {q} must be > 0")
    return abs(period - max(1, int(round(period / q))) * q)


def lock_match(anchors_t, pred, span: tuple[float, float], tol: float = PL_TOL, dontcare=None):
    """T3's maximum one-to-one matching (pair_index) of the anchors inside `span` against the predictions. dontcare:
    events that are real but don't count (PASCAL VOC's "difficult" objects; the owner's ghost snares, 2026-12-08):
    after the anchors, the predictions still unmatched are matched one-to-one (pair_index again) to the don't-care
    events inside the span, and those are neither hits nor false. A don't-care event is never an anchor, so missing one
    costs nothing. Returns (inside: per anchor, matched: per anchor (False outside the span), the unmatched predictions,
    sorted, the predictions matched to a don't-care event, sorted)."""
    at = np.asarray(anchors_t, float)
    inside = (at >= span[0]) & (at < span[1])
    idx = np.flatnonzero(inside)
    est = np.sort(np.asarray(pred, float))
    matched = np.zeros(len(at), bool)
    used = np.zeros(len(est), bool)
    for i, j in pair_index(at[idx], est, tol):
        matched[idx[i]] = True
        used[j] = True
    rest = est[~used]
    dc = np.sort(np.asarray([] if dontcare is None else dontcare, float))
    dc = dc[(dc >= span[0]) & (dc < span[1])]
    ign = np.zeros(len(rest), bool)
    for _, j in pair_index(dc, rest, tol):
        ign[j] = True                          # matched to a don't-care event: neither a hit nor false
    return inside, matched, rest[~ign], rest[ign]


def lock_windows(anchors_t, pred, span: tuple[float, float], starts: list[float], weights=None,
                 tol: float = PL_TOL, dontcare=None) -> dict:
    """(a) the lock F per T3 window [w0, w0 + WIN_S), scored only inside the span. Matched once over the track; each
    pair counted in its anchor's window, each unmatched anchor or prediction in its own. F_w = 2M / (2M + U_a + U_p):
    M, U_a the summed weights of the matched and missed anchors, U_p the unmatched predictions (weight 1); with every
    weight 1 it is T3's F. F_f reads a window with no anchor as T3 does (any prediction there is false; nothing at all
    is nan); F_u leaves it unscored (nan). P and R unweighted beside it. Also the match itself (lock_match's) and the
    per-window counts m, ua, up. dontcare: lock_match's; a prediction matched to a don't-care event counts nowhere
    ("ignored")."""
    at = np.asarray(anchors_t, float)
    w = np.ones(len(at)) if weights is None else np.asarray(weights, float)
    if len(w) != len(at):
        raise ValueError(f"{len(w)} weights for {len(at)} anchors")
    inside, matched, un, ign = lock_match(at, pred, span, tol, dontcare)
    nan = float("nan")
    out: dict = {"F_f": [], "F_u": [], "P": [], "R": [], "m": [], "ua": [], "up": [], "Mw": [], "Uaw": [],
                 "scored": [], "anchored": [], "inside": inside, "matched": matched, "unmatched": un, "ignored": ign,
                 "n_matches": int(matched.sum())}
    for w0 in starts:
        w1 = w0 + WIN_S
        if not (w0 >= span[0] and w1 <= span[1]):
            for k in ("F_f", "F_u", "P", "R"):
                out[k].append(nan)
            for k in ("m", "ua", "up"):
                out[k].append(0)
            for k in ("Mw", "Uaw"):
                out[k].append(0.0)
            out["scored"].append(False)
            out["anchored"].append(False)
            continue
        a = inside & (at >= w0) & (at < w1)
        mm, uu = a & matched, a & ~matched
        M, Ua = float(w[mm].sum()), float(w[uu].sum())
        m, ua = int(mm.sum()), int(uu.sum())
        up = int(((un >= w0) & (un < w1)).sum())
        den = 2 * M + Ua + up
        f = 2 * M / den if den > 0 else nan
        out["F_f"].append(f)
        out["F_u"].append(f if a.any() else nan)
        out["P"].append(m / (m + up) if m + up else nan)
        out["R"].append(m / (m + ua) if a.any() else nan)
        out["m"].append(m)
        out["ua"].append(ua)
        out["up"].append(up)
        out["Mw"].append(M)
        out["Uaw"].append(Ua)
        out["scored"].append(True)
        out["anchored"].append(bool(a.any()))
    return out


def null_groups(cycles: list, h: int) -> list:
    """The rot-16ths null's groups at horizon h: each cycle as horizon_predictions places it h - 1 periods on (start and
    times moved together), so rotating a group equals rotating the cycle and then extrapolating it."""
    return [(c[0] + (h - 1) * c[1], c[1], np.asarray(c[2], float) + (h - 1) * c[1], *c[3:]) for c in cycles]


def expected_lock_windows(groups: list, anchors_t, span: tuple[float, float], starts: list[float], q: float,
                          weights=None, tol: float = PL_TOL, dontcare=None,
                          max_states: int = EXACT_MAX_STATES, sampled_draws: int = EXACT_SAMPLED_DRAWS) -> dict:
    """lock_windows' per-window counts expected under the null, exactly: the chance level without draws (2026-12-22;
    owner: "build the exact chance level in the scorer"). groups: (start, period s, predicted times, ...) as
    rotate_cycles reads them; each is rotated by a uniform whole number k of the music's 16ths q, k in [0, n),
    n = round(period / q) (at least 1: grid_phases' draw), all groups independently. The expectation is the mean over
    every joint rotation, which no enumeration reaches on a track (n^cycles), but lock_match decides each cluster on its
    own: a run of anchors, predictions and don't-care events, each within tol of the next, is matched by pair_index
    whatever lies beyond it (closest pairs first, then augmenting paths, both inside the run; then the don't-care events
    against the run's unmatched predictions). So one sweep in time carries the distribution over the live groups'
    rotations with each state's open cluster; when the next item is more than tol past the cluster's last, the cluster
    is closed and decided by lock_match itself (its outcome cached by content), its matched anchors and unmatched
    predictions counted with the state's probability. A group is born tol before its start (no earlier item reaches its
    predictions) and leaves the state once its last prediction is in a cluster; identical states merge, so the work
    is the live groups' rotations, not their product over the track. Exact: the same matching on the same clusters.
    The work is the product of the live groups' rotation counts, so where many cycles overlap (a run of switches,
    each wrap predicting its whole next period) no sweep finishes: past max_states live states the same expectation
    is estimated instead, from sampled_draws joint rotations drawn uniformly (seeded: SEED), each matched by lock_match
    over the track; P(anchor matched) and the unmatched predictions' weights are their means over the draws, and the
    windows' counts and F come from them as from the sweep's (the same ratio of expected counts, never a mean of F).
    "null" says which: "exact", or "sampled:<draws>" with "states" the count that stopped the sweep.
    Returns lock_windows' keys for the counts (Mw, Uaw, up, m, ua; floats), F_f / F_u from them, scored, anchored."""
    if not q > 0:
        raise ValueError(f"the 16th must be > 0 s, not {q}")
    at = np.asarray(anchors_t, float)
    wt = np.ones(len(at)) if weights is None else np.asarray(weights, float)
    if len(wt) != len(at):
        raise ValueError(f"{len(wt)} weights for {len(at)} anchors")
    ins = (at >= span[0]) & (at < span[1])
    pa = np.zeros(len(at))                                    # P(anchor matched)
    dc = np.sort(np.asarray([] if dontcare is None else dontcare, float))
    dc = dc[(dc >= span[0]) & (dc < span[1])]
    rot = []                                                  # per group, per rotation k: its sorted times
    for g in groups:
        s, p, t = float(g[0]), float(g[1]), np.asarray(g[2], float)
        n = max(1, int(round(p / q)))
        rot.append([tuple(np.sort(s + np.mod(t - s + k * q, p)).tolist()) for k in range(n)])
    # the fixed items in time order: anchors (inside the span) and don't-care events; births before items at a time
    items = sorted([(float(at[i]), 1, "a", int(i)) for i in np.flatnonzero(ins)]
                   + [(float(e), 1, "c", j) for j, e in enumerate(dc)]
                   + [(float(g[0]) - tol, 0, "b", gi) for gi, g in enumerate(groups) if len(g[2])],
                   key=lambda x: (x[0], x[1], x[3]))
    up_t: list[float] = []
    up_p: list[float] = []
    cache: dict = {}

    def decide(cl: tuple, pr: float) -> None:
        """A closed cluster (anchor indices, prediction times, don't-care indices), decided as lock_match decides it."""
        ai, pt, ci = cl
        if not pt:
            return                                            # anchors alone: missed; events alone: nothing
        if len(pt) == 1 and len(ai) <= 1 and not ci:
            if ai:
                pa[ai[0]] += pr                               # one anchor, one prediction, within tol: a pair
            else:
                up_t.append(pt[0])
                up_p.append(pr)
            return
        res = cache.get(cl)
        if res is None:
            _, matched, un, _ = lock_match(at[list(ai)], np.asarray(pt), span, tol,
                                           dc[list(ci)] if ci else None)
            res = ([ai[i] for i in np.flatnonzero(matched)], [float(u) for u in un])
            cache[cl] = res
        for i in res[0]:
            pa[i] += pr
        for u in res[1]:
            up_t.append(u)
            up_p.append(pr)

    def advance(st: tuple, cl: tuple, last: float, until: float, pr: float):
        """The state's predictions before `until` joined in time order (each closing the open cluster when more than
        tol past its last item); groups whose predictions are all in leave."""
        ai, pt, ci = cl
        while True:
            nxt, slot = None, -1
            for li, (gi, k, i) in enumerate(st):
                x = rot[gi][k]
                if i < len(x) and x[i] < until and (nxt is None or x[i] < nxt):
                    nxt, slot = x[i], li
            if nxt is None:
                break
            if (ai or pt or ci) and nxt - last > tol + EPS_T:
                decide((ai, pt, ci), pr)
                ai, pt, ci = (), (), ()
            pt = pt + (nxt,)
            last = nxt
            gi, k, i = st[slot]
            st = st[:slot] + ((gi, k, i + 1),) + st[slot + 1:]
        st = tuple(g for g in st if g[2] < len(rot[g[0]][g[1]]))
        return st, (ai, pt, ci), last

    # state: (live groups as (group, k, predictions joined), open cluster, its last item's time) -> probability
    states: dict = {((), ((), (), ()), -math.inf): 1.0}
    for now, _, kind, idx in items:
        nxt: dict = {}
        for (st, cl, last), pr in states.items():
            st, cl, last = advance(st, cl, last, now, pr)
            if kind == "b":
                for k in range(len(rot[idx])):
                    key = (st + ((idx, k, 0),), cl, last)
                    nxt[key] = nxt.get(key, 0.0) + pr / len(rot[idx])
                continue
            ai, pt, ci = cl
            if (ai or pt or ci) and now - last > tol + EPS_T:
                decide(cl, pr)
                ai, pt, ci = (), (), ()
            if kind == "a":
                ai = ai + (idx,)
            else:
                ci = ci + (idx,)
            key = (st, (ai, pt, ci), now)
            nxt[key] = nxt.get(key, 0.0) + pr
        states = nxt
        if len(states) > max_states:
            too_many = len(states)
            break
    else:
        too_many = 0
    if too_many:
        pa[:] = 0.0
        up_t.clear()
        up_p.clear()
        rng = np.random.default_rng(SEED)
        aidx = np.flatnonzero(ins)
        w = 1.0 / sampled_draws
        for _ in range(sampled_draws):
            pred = [t for r in rot for t in r[int(rng.integers(0, len(r)))]]
            _, matched, un, _ = lock_match(at[aidx], np.asarray(pred, float), span, tol, dc if len(dc) else None)
            pa[aidx[matched]] += w
            up_t.extend(float(u) for u in un)
            up_p.extend([w] * len(un))
    else:
        for (st, cl, last), pr in states.items():
            st, cl, last = advance(st, cl, last, math.inf, pr)
            decide(cl, pr)
    ut, upp = np.asarray(up_t, float), np.asarray(up_p, float)
    nan = float("nan")
    out: dict = {k: [] for k in ("F_f", "F_u", "m", "ua", "up", "Mw", "Uaw", "scored", "anchored")}
    for w0 in starts:
        w1 = w0 + WIN_S
        if not (w0 >= span[0] and w1 <= span[1]):
            for k, v in (("F_f", nan), ("F_u", nan), ("m", 0.0), ("ua", 0.0), ("up", 0.0), ("Mw", 0.0),
                         ("Uaw", 0.0), ("scored", False), ("anchored", False)):
                out[k].append(v)
            continue
        a = ins & (at >= w0) & (at < w1)
        M, Ua = float((wt * pa)[a].sum()), float((wt * (1.0 - pa))[a].sum())
        up = float(upp[(ut >= w0) & (ut < w1)].sum())
        den = 2 * M + Ua + up
        f = 2 * M / den if den > 0 else nan
        out["F_f"].append(f)
        out["F_u"].append(f if a.any() else nan)
        out["m"].append(float(pa[a].sum()))
        out["ua"].append(float((1.0 - pa[a]).sum()))
        out["up"].append(up)
        out["Mw"].append(M)
        out["Uaw"].append(Ua)
        out["scored"].append(True)
        out["anchored"].append(bool(a.any()))
    out["null"] = f"sampled:{sampled_draws}" if too_many else "exact"
    out["states"] = too_many
    return out


def micro_f(rec: dict, mask=None, reading: str = "f") -> float:
    """A track's lock F from its windows' counts summed (micro), not a mean of per-window F: segment-based sound
    event detection accumulates TP, FP and FN "over the entire test data, and the metrics are calculated based on the
    overall values" (Mesaros, Heittola & Virtanen 2016, Applied Sciences 6(6):162, section 3.3). Owner's decision
    2026-12-08: it has no 0/0 window, so PL_f charges a predictor for firing in a drumless stretch whatever another
    predictor does there. rec: lock_windows' output; mask: the windows to count (None: all), always within the scored
    ones; reading "f" counts every scored window, "u" only those holding an anchor. nan when nothing is counted."""
    if reading not in ("f", "u"):
        raise ValueError(f"reading must be 'f' or 'u', not {reading!r}")
    sel = np.asarray(rec["scored"], bool)
    if mask is not None:
        mask = np.asarray(mask, bool)
        if mask.shape != sel.shape:
            raise ValueError(f"mask of {mask.shape} for {sel.shape} windows")
        sel = sel & mask
    if reading == "u":
        sel = sel & np.asarray(rec["anchored"], bool)
    M = float(np.asarray(rec["Mw"], float)[sel].sum())
    Ua = float(np.asarray(rec["Uaw"], float)[sel].sum())
    Up = float(np.asarray(rec["up"], float)[sel].sum())
    den = 2 * M + Ua + Up
    return 2 * M / den if den > 0 else float("nan")


def lock_micro(res: dict, mask=None) -> dict:
    """pattern_lock's result read by micro_f on `mask`: per reading the real F, F0 (the mean of the draws' finite
    micro F) and PL = F - F0."""
    out = {}
    for r in ("f", "u"):
        f = micro_f(res["real"], mask, r)
        d = [micro_f(x, mask, r) for x in res["draws"]]
        d = [x for x in d if math.isfinite(x)]
        f0 = float(np.mean(d)) if d else float("nan")
        out[r] = {"F": f, "F0": f0, "PL": f - f0 if math.isfinite(f) and math.isfinite(f0) else float("nan")}
    return out


def null_mean(per_draw: list, n: int) -> np.ndarray:
    """Per window, the mean over the draws of their finite values (nan where no draw is finite)."""
    if not per_draw:
        return np.full(n, np.nan)
    a = np.asarray(per_draw, float)
    fin = np.isfinite(a)
    cnt = fin.sum(axis=0)
    tot = np.where(fin, a, 0.0).sum(axis=0)
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)


def stray(un: np.ndarray, a: float, b: float) -> bool:
    """An unmatched prediction u with a <= u <= b (un sorted): continuity's period condition carried over to aperiodic
    events, a stray light between two hits."""
    i = int(np.searchsorted(un, a, side="left"))
    return i < len(un) and un[i] <= b


def lock_index(at: np.ndarray, inside: np.ndarray, matched: np.ndarray, un: np.ndarray, i0: int, k: int,
               limit: float) -> int | None:
    """The first anchor j >= i0 before `limit` that starts a run of k consecutive anchors, all inside and matched, with
    no unmatched prediction from t[j] to t[j + k - 1]; None if none."""
    for j in range(i0, len(at) - k + 1):
        if at[j] >= limit:
            break
        run = slice(j, j + k)
        if inside[run].all() and matched[run].all() and not stray(un, at[j], at[j + k - 1]):
            return j
    return None


def relock(anchors_t, inside, matched, unmatched, boundaries_t, end: float, k: int | None = None,
           cap: float = TAU_CAP_S) -> list[dict | None]:
    """(b) the re-lock after each boundary, and (c) its entry's hit. Per boundary (sorted): the entry a0 is the first
    anchor at or after it (None: no entry, or the entry outside the predictions' span: not scored). The predictor is
    locked at the first anchor a_j >= a0 that starts a run of K (LOCK_K) consecutive matched anchors with no unmatched
    prediction inside the run; tau = t(a_j) - t(a0), 0 when the lock survived the boundary. Capped: with no lock before
    the next boundary (the first after a0), `end` or a0 + cap, tau is that cap and the boundary is "not locked". The
    entry hit (H_E's) is whether a0 itself is matched."""
    k = LOCK_K if k is None else k
    at = np.asarray(anchors_t, float)
    inside, matched = np.asarray(inside, bool), np.asarray(matched, bool)
    un = np.sort(np.asarray(unmatched, float))
    bt = sorted(float(b) for b in boundaries_t)
    out: list[dict | None] = []
    for b in bt:
        i0 = int(np.searchsorted(at, b, side="left"))
        if i0 >= len(at) or not inside[i0]:
            out.append(None)
            continue
        a0 = float(at[i0])
        nxt = next((x for x in bt if x > a0), np.inf)
        limit = min(nxt, end, a0 + cap)
        j = lock_index(at, inside, matched, un, i0, k, limit)
        rec = {"entry": a0, "i0": i0, "j": j, "cap": limit - a0, "entry_hit": bool(matched[i0])}
        if j is None:
            rec.update(tau=limit - a0, before=None, locked=False)       # capped at C: not locked
        else:
            rec.update(tau=float(at[j]) - a0, before=j - i0, locked=True)
        out.append(rec)
    return out


def lock_share(anchors_t, inside, matched, unmatched, k: int | None = None) -> tuple[int, int]:
    """Continuity as CMLt: (anchors in a run of at least K consecutive matched anchors with no unmatched prediction
    between consecutive ones, anchors inside the span)."""
    k = LOCK_K if k is None else k
    at = np.asarray(anchors_t, float)
    un = np.sort(np.asarray(unmatched, float))
    idx = np.flatnonzero(np.asarray(inside, bool))
    n_in, run, prev = 0, 0, None
    for i in idx:
        if matched[i] and run and not stray(un, at[prev], at[i]):
            run += 1
        else:
            n_in += run if run >= k else 0
            run = 1 if matched[i] else 0
        prev = i
    n_in += run if run >= k else 0
    return n_in, len(idx)


def break_rate(pred, anchors_t, span: tuple[float, float], starts: list[float]) -> tuple[int, float]:
    """Predictions in the drumless stretches: the union of the scored windows that hold no anchor (the windows PL_u
    leaves out). Returns (predictions inside it, its length s); break predictions per second is their ratio."""
    at = np.asarray(anchors_t, float)
    at = at[(at >= span[0]) & (at < span[1])]
    iv = []
    for w0 in starts:
        w1 = w0 + WIN_S
        if w0 >= span[0] and w1 <= span[1] and not ((at >= w0) & (at < w1)).any():
            iv.append([w0, w1])
    merged: list[list[float]] = []
    for a, b in sorted(iv):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    p = np.asarray(pred, float)
    n = sum(int(((p >= a) & (p < b)).sum()) for a, b in merged)
    return n, float(sum(b - a for a, b in merged))


def bar_of(t, beat_s: float, origin_s: float) -> np.ndarray:
    """A time's human bar on track_grid's grid (beat_s, origin_s): its nearest 16th, 16 to a bar (adtof_refine.slot_of)."""
    return np.floor_divide(np.round((np.asarray(t, float) - origin_s) / (beat_s / 4)).astype(np.int64), 16)


def four_on_the_floor(kicks, beat_s: float, origin_s: float, tol: float = PL_TOL) -> tuple[float, bool]:
    """A label property of the track, not a predictor (plan 4.26's guard): the share of its human bars holding a kick
    that hold one within +-tol of each of their 4 beats; flagged at FOTF_SHARE. (nan, False) without kicks."""
    k = np.sort(np.asarray(kicks, float))
    if not len(k):
        return float("nan"), False
    bars = np.unique(bar_of(k, beat_s, origin_s))
    ok = 0
    for b in bars:
        beats = origin_s + (4 * b + np.arange(4)) * beat_s
        ok += all(float(np.abs(k - x).min()) <= tol + EPS_T for x in beats)
    share = ok / len(bars)
    return float(share), bool(share >= FOTF_SHARE)


def anchors_per_bar(anchors_t, beat_s: float, origin_s: float) -> float:
    """w_E of the entry-weighted sensitivity row: the mean number of anchors per human bar, over the bars that hold
    any anchor."""
    at = np.asarray(anchors_t, float)
    if not len(at):
        return float("nan")
    _, n = np.unique(bar_of(at, beat_s, origin_s), return_counts=True)
    return float(n.mean())


def entry_weights(anchors_t, entries: list[float], w_e: float) -> np.ndarray:
    """Per anchor: w_e at each boundary's entry, 1 elsewhere (the sensitivity row: missing a weighted entry costs as
    much as missing w_e ordinary anchors)."""
    at = np.asarray(anchors_t, float)
    w = np.ones(len(at))
    for e in entries:
        w[at == e] = w_e
    return w


def minor_hits(labels) -> tuple[np.ndarray, str]:
    """The owner's minor hits on a track (owner, 2026-12-08: real but not musically important, ghost snares among
    them; out of the kick and snare truth, a detection on one is neither a hit nor false, missing one is no miss): the
    don't-care set lock_match takes. labels: blinky_scoring.drum_scoring.load_drum_labels' result, which leaves the
    minor hits out of kicks and snares and returns them in minor_kicks and minor_snares. A corpus pinned before that
    loader gives an empty set, said so in the source string ("absent: ...") that every study prints, never silently."""
    if not (hasattr(labels, "minor_kicks") and hasattr(labels, "minor_snares")):
        return np.zeros(0), "absent: the pinned blinky_scoring has no minor hits (load_drum_labels' minor_kicks/snares)"
    t = np.sort(np.asarray(list(labels.minor_kicks) + list(labels.minor_snares), float))
    return t, f"load_drum_labels minor_kicks + minor_snares ({len(t)})"


REPEAT_BEATS = (1.0, 2.0, 4.0)   # unlabelled_repeats: the lags, in human beats, at which an unlabelled onset repeats


def consensus_onsets(path) -> np.ndarray:
    """The corpus's offline onset consensus for a track (<stem>.onsets_consensus.json: the detectors' agreed onsets,
    computed off the chip and the harness), sorted times in s. A missing or malformed file raises: the don't-care set
    is never silently empty."""
    data = json.loads(Path(path).read_text())
    if not isinstance(data.get("onsets"), list):
        raise ValueError(f"{path}: no 'onsets' list")
    return np.sort(np.asarray([float(o["time"]) for o in data["onsets"]], float))


def unlabelled_repeats(onsets, labelled, beat_s: float, tol: float = PL_TOL,
                       lags: tuple = REPEAT_BEATS) -> np.ndarray:
    """The real, repeating events the labels don't name (owner, 2026-12-22: "the labels only name the most important
    kick and snare events, other unlabeled repeated onsets should not be considered misses if they help improve the
    pattern lock"): the onsets (consensus_onsets) farther than tol from every labelled hit (kicks, snares and minor
    hits), each of which repeats: another onset (labelled or not) within tol of t - L or t + L, L = each of `lags`
    human beats (beat_s, the track's grid: scorer-side, as the bar null). A prediction on one is neither a hit nor
    false (lock_match's don't-care); missing one costs nothing. An isolated event (a fill, a crash) is not in it:
    only repetition earns the pass. Sorted times."""
    if not beat_s > 0:
        raise ValueError(f"beat {beat_s} must be > 0 s")
    on = np.sort(np.asarray(onsets, float))
    lab = np.sort(np.asarray(labelled, float))
    if len(on) == 0:
        return on

    def near(ref: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Per t: is some ref within tol (inclusive)."""
        if len(ref) == 0:
            return np.zeros(len(t), bool)
        i = np.clip(np.searchsorted(ref, t), 1, len(ref) - 1) if len(ref) > 1 else np.zeros(len(t), int)
        d = np.abs(ref[i] - t)
        if len(ref) > 1:
            d = np.minimum(d, np.abs(ref[i - 1] - t))
        return d <= tol + 1e-9

    cand = on[~near(lab, on)]
    every = np.sort(np.concatenate([on, lab]))
    rep = np.zeros(len(cand), bool)
    for L in lags:
        for sgn in (-1.0, 1.0):
            rep |= near(every, cand + sgn * L * beat_s)
    return cand[rep]


def dontcare_events(labels, consensus_path, beat_s: float) -> tuple[np.ndarray, str]:
    """The pattern lock's don't-care set: the owner's minor hits (minor_hits) and the unlabelled repeats
    (unlabelled_repeats, against every labelled kick, snare and minor hit). The source string says what each part
    holds, for every study to print. consensus_path None: an input with no consensus (a synthetic track), minor hits
    only, said so in the source string."""
    minor, msrc = minor_hits(labels)
    if consensus_path is None:
        return minor, f"{msrc}; no onset consensus for this input: no unlabelled repeats"
    labelled = np.concatenate([np.asarray(labels.kicks, float), np.asarray(labels.snares, float), minor])
    rep = unlabelled_repeats(consensus_onsets(consensus_path), labelled, beat_s)
    t = np.sort(np.concatenate([minor, rep]))
    return t, f"{msrc}; unlabelled repeats of the onset consensus at {'/'.join(f'{x:g}' for x in REPEAT_BEATS)} beats ({len(rep)})"


def without(a, b) -> np.ndarray:
    """a (sorted) with each value of b removed once."""
    a = list(np.sort(np.asarray(a, float)))
    for x in np.asarray(b, float):
        a.remove(x)
    return np.asarray(a, float)


def pattern_lock(cycles: list, anchors_t, boundaries_t, starts: list[float], end: float, h: int,
                 phases_list: list[list[float]], weights=None, k: int | None = None,
                 cap: float = TAU_CAP_S, dontcare=None, null_cycles: list | None = None,
                 exact_q: float | None = None) -> dict:
    """One predictor's pattern lock at horizon h. cycles: (start, period s, predicted times[, nb]) per tracker cycle,
    on the label clock (an empty cycle abstains: no false predictions, and its anchors are misses). The chance level:
    the same score after rotate_cycles by each draw's phases (the caller's: deciding_phases for every row that
    decides), the mean over the draws (the rotation of an empty cycle is empty, so an abstainer's PL is 0, never
    below). "micro": the track's PL per reading (lock_micro, what the rows read); PL_f, PL_u = F - F0 per window
    (diagnostics).
    null_cycles: the cycles the draws rotate instead of `cycles` (bar_cycles: the bar null), already at horizon h,
    scored on the real predictions' span; phases_list then holds their phases. None: the per-cycle null.
    dontcare: events that are neither anchors nor false (lock_match). At h = 1 also the re-lock per boundary (relock, real and per draw; `end` is its cap at the end of the track, which
    the caller sets no later than the predictions' span), the lock share and the break predictions.
    exact_q: the music's 16th (s): the chance level from the null's exact expected counts (expected_lock_windows,
    2026-12-22) instead of draws. F0 is then F of the expected counts, where the draws gave the mean of each draw's F
    (a ratio of expectations against an expectation of ratios): on the 18 reviews they agree within 0.0006 per track
    (micro) and 0.005 per window (mean; p95 0.012), about a 2,000-draw Monte Carlo's own error. Its one "draw" is the
    expected counts (so lock_micro, record and every reader of the draws
    take it unchanged); phases_list then feeds only the re-lock's null (relock_null), and may be empty."""
    pred, span = horizon_predictions(cycles, h)
    real = lock_windows(anchors_t, pred, span, starts, weights, dontcare=dontcare)
    draws = []
    for ph in phases_list:
        if null_cycles is None:
            p0, s0 = horizon_predictions(rotate_cycles(cycles, ph), h)
        else:
            p0, s0 = horizon_predictions(rotate_cycles(null_cycles, ph), 1)[0], span
        draws.append(lock_windows(anchors_t, p0, s0, starts, weights, dontcare=dontcare))
    out: dict = {"real": real, "pred": pred, "span": span, "draws": draws}
    if exact_q is not None:
        groups = null_groups(cycles, h) if null_cycles is None else null_cycles
        out["draws"] = [expected_lock_windows(groups, anchors_t, span, starts, exact_q, weights, dontcare=dontcare)]
    out["micro"] = lock_micro(out)
    for r in ("f", "u"):
        f0 = null_mean([d[f"F_{r}"] for d in out["draws"]], len(starts))
        out[f"F0_{r}"] = f0
        out[f"PL_{r}"] = np.asarray(real[f"F_{r}"], float) - f0
    if h == 1:
        out["relock"] = relock(anchors_t, real["inside"], real["matched"], real["unmatched"], boundaries_t, end, k, cap)
        out["relock_null"] = [relock(anchors_t, d["inside"], d["matched"], d["unmatched"], boundaries_t, end, k, cap)
                              for d in draws]   # the draws' own matches (the exact chance level has none)
        out["lock_share"] = lock_share(anchors_t, real["inside"], real["matched"], real["unmatched"], k)
        out["break"] = break_rate(without(pred, real["ignored"]), anchors_t, span, starts)
    return out


def score_windows(rows: np.ndarray, cycles: list[TrackerCycle], kicks: np.ndarray, snares: np.ndarray,
                  det: np.ndarray, lag: float, beat_s: float, end: float,
                  what: str = "T3") -> tuple[list[dict], HL.LagCheck, int]:
    """Per-window T1-T4 and signal means. cycles: the tracker's (tracker_cycles), each predicting with the pattern it
    held at its start. Clocks: rows and cycles are the harness clock (s via t_ms; the cycles' frames / 62.5),
    kicks/snares/det the label clock; harness = label + lag. T3 is scored at the known lag (T3_OFFSET_S), with the
    offset search as a cross-check (offset_check, named `what` in its message). Returns (windows, the T3 offset
    check, cycles)."""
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
        for h in HORIZONS:
            rec[f"T3_h{h}"] = hz[h][i]
        # each metric is undefined only when its own denominator is empty: detections with no human hit near them
        # are precision 0, kicks with no detection kick recall 0
        dw = (det_t >= w0) & (det_t < w1)
        kk = (hits >= w0) & (hits < w1) & is_kick
        rec["T4_precision"] = float(det_m[dw].mean()) if dw.any() else float("nan")
        rec["T4_kick_recall"] = float(hit_m[kk].mean()) if kk.any() else float("nan")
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
                lag: float, what: str = "T3") -> tuple[list[dict], HL.LagCheck, int]:
    """One track on one clock: the detections (det_h - lag), the rows and the cycles (score_windows) all moved onto
    the label clock by the known lag. Returns (windows, the T3 offset check, cycles)."""
    kicks = np.asarray([k for k in labels.kicks if WARMUP_S <= k <= end], float)
    snares = np.asarray([s for s in labels.snares if WARMUP_S <= s <= end], float)
    return score_windows(rows, cycles, kicks, snares, det_h - lag, lag, beat_s, end, what)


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
    wins, t3chk, ncycles = score_track(rows, cycles, det, labels, g["beat_s"], end, chk.lag_s, f"{stem} T3")

    def mean(k):
        v = np.array([w[k] for w in wins], float)
        return round(float(np.nanmean(v)), 3) if np.isfinite(v).any() else None

    return {"track": stem, "bpm": g["bpm"], "grid_fit_12ms": g["fit_within_12ms"], **chk.as_dict(),
            **t3_offset_dict(t3chk), "cycles": ncycles, "windows": wins,
            "T1": mean("T1"), "T2": mean("T2"), "T3": mean("T3"),
            "T4_precision": mean("T4_precision"), "T4_kick_recall": mean("T4_kick_recall")}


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
