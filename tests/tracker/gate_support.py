"""Temporary glue for the Python CI gates written before the C++-only rule (CLAUDE.md, "C++ Only for Audio Logic and
Studies"; tests/tracker/PYTHON_GATES.txt).

It holds only what those gates read: harness runs and their dumps, the signals trace's parser, the byte-identity (L4)
and bias (R3) checks, the what-if harness runs, and the scorer and matchers that judge the firmware's own outputs
against synthetic truth or the reviews. None of it is chip logic: every value it checks comes from the C++ through the
host harness. Nothing may be added here; it shrinks as each gate is rewritten in C++ and is deleted with the last of
them.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_tracker_eval import CORPUS, WARMUP_S  # noqa: E402  (also puts the corpus's blinky_scoring on the path)
import harness_lag as HL  # noqa: E402
from blinky_scoring.drum_scoring import DRUM_TOL_SEC  # noqa: E402

FPS = 62.5   # spectral frames per second (RhythmSignals' clock)


# --- the period families (R5) --------------------------------------------------------------------------------------------


FAMILY = (1.0, 2.0, 4.0, 8.0)


FAMILY_TOL = 0.04


def within(x: float, y: float, tol: float = FAMILY_TOL) -> bool:
    """x within tol of y (y > 0), inclusive, cross-multiplied: |x - y| <= tol * y. Plan 4.5: an exact 4% (integer lags
    26 and 25) is in, and this form computes it exactly in single and double precision alike (|x / y - 1| <= tol
    doesn't: 26/25 rounds below 1.04 in float and above it in double), so the chip and the references agree on it."""
    return abs(x - y) <= tol * y


def family_ratio(a: float, b: float, tol: float = FAMILY_TOL) -> float | None:
    """The family multiple (1, 2, 4 or 8) relating two periods, or None if they are not in one family."""
    if not (a > 0 and b > 0):
        return None
    hi, lo = max(a, b), min(a, b)
    for m in FAMILY:
        if within(hi, m * lo, tol):
            return m
    return None


def same_family(a: float, b: float, tol: float = FAMILY_TOL) -> bool:
    return family_ratio(a, b, tol) is not None


# --- the reviews and the matcher -----------------------------------------------------------------------------------------


SAME_HIT_S = 0.030  # a kick and a snare this close are one drum hit to a detector (one onset)


def reviewed() -> list[str]:
    out = []
    for f in sorted((CORPUS / "drums_human").glob("*.drums.json")):
        if json.loads(f.read_text()).get("complete") is True:
            out.append(f.name[: -len(".drums.json")])
    if not out:
        raise SystemExit(f"no complete human reviews under {CORPUS / 'drums_human'}: check out blinky-corpus main")
    return out


def edges(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Onset edges after warm-up: their times and the onset strength the harness reports."""
    t = rows["t_ms"] / 1000.0
    on = rows["onset"] > 0
    e = on & ~np.concatenate([[False], on[:-1]]) & (t >= WARMUP_S)
    return t[e], rows["onset"][e]


def drum_hits(kicks: np.ndarray, snares: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Kicks and snares as drum hits: a kick and a snare within SAME_HIT_S are one hit ("kick+snare")."""
    ev = sorted([(float(k), "kick") for k in kicks] + [(float(x), "snare") for x in snares])
    times: list[float] = []
    cls: list[str] = []
    for t, c in ev:
        if times and t - times[-1] <= SAME_HIT_S and c not in cls[-1].split("+"):
            cls[-1] = "kick+snare"
            continue
        times.append(t)
        cls.append(c)
    return np.array(times), cls


def match(ref: np.ndarray, est: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one maximum matching within tol (pair_index: closest pairs first, then augmenting
    paths): (ref matched mask, est matched mask). `est` must be sorted. Until 2026-12-08 this was closest-first alone,
    which can take a pair that leaves two others unmatched (hits 10.000/10.060, detections 9.960/10.015: one match,
    not two) and so under-counted matches in dense passages."""
    rm, em = np.zeros(len(ref), bool), np.zeros(len(est), bool)
    for i, j in pair_index(np.asarray(ref, float), np.asarray(est, float), tol):
        rm[i] = em[j] = True
    return rm, em


# --- the scorer (T1-T4) and the tracker's cycles -------------------------------------------------------------------------


WIN_S, HOP_S = 4.0, 1.0


FPS_SPECTRAL = 62.5


TOL = 0.04


# T3's offset at the known lag: none (owner, 2026-12-05; plan section 6). The predictions reach the label clock by the
# run's known detection lag (harness_lag), and D3 explained what the +-100 ms search used to absorb: on the tracker's
# own cycles the median residual is 0.0 ms (plan section 9). The search's one visible effect was a false maximum
# (techno-minimal-01, -76 ms), so it no longer sets T3: it is a cross-check only (offset_check), reported per track
# and flagged beyond harness_lag.DISAGREE_S.
T3_OFFSET_S = 0.0


OFFSET_SEARCH_S = np.arange(-0.100, 0.1001, 0.004)   # the cross-check's grid (t3_offset_search), never T3's offset


NULL_DRAWS = 20


ROW_SIGNALS = ["plp_conf", "rhythm", "periodicity", "acf_peak"]  # beatStability retired (phase 1)


# The firmware's coupled-rhythm signals (plan phase 3), when the harness writes them.
FW_SIGNALS = ["lock_support", "agree", "agree_lock", "rep_pred", "rep_n", "fw_peakiness", "beat_trust"]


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


class TrackerCycle(NamedTuple):
    """One of the tracker's cycles, as it reported it to RhythmSignals (AudioTracker::signalsCycle, the harness's
    --signals-trace): a C call (frame, back = phase x period at the report, period frames) and the P call just before
    it, the pattern the coming cycle is predicted with. The tracker reports a cycle at each accent its beat counter
    counts: a phase advance across 0 (not the re-crossing after a backward correction, which it skips) and a forward
    correction across 0. `decisions`: the tempo decisions (D calls) before the report."""

    frame: int
    back: float
    period_f: float
    pattern: np.ndarray
    decisions: int = 0
    bins: np.ndarray | None = None   # the lock's predictions, shares of the cycle from its start (--pl-dump); None: not read

    @property
    def start(self) -> float:
        """The cycle's start, s on the harness clock: report_start(frame, back)."""
        return report_start(self.frame, self.back)

    @property
    def period_s(self) -> float:
        return self.period_f / FPS_SPECTRAL


def report_start(frame: float, back: float) -> float:
    """Where a reported cycle began, s on the harness clock: `back` frames before the report's frame (the signals'
    frame clock: frame f ends at sample 256 f, so f / 62.5 s is the harness's time for it). Every T3 cycle start is
    this."""
    return (frame - back) / FPS_SPECTRAL


def tracker_cycles(sig_path: Path, pl_path: Path | None = None) -> list[TrackerCycle]:
    """T3's cycles: the tracker's cycle reports in a --signals-trace, in order, each with the pattern it held at the
    report (the P call immediately before its C call; none, an empty pattern, when the tracker had no pattern yet).

    Why these and not the pattern dump's wraps (plan 10 item 7, #298): the dump writes when the 60 fps rows' output
    phase falls by more than 0.5, so it misses forward corrections near half a cycle and adds the re-crossing after a
    backward one. Why the pattern at the report: that is the prediction the tracker makes for the cycle as it starts
    it (the pattern bias reads it from that frame on until the next analysis, and the chip's fold peakiness is taken
    from it), and it uses nothing after the start. A later pattern would score a prediction made with hindsight.
    pl_path: the same run's --pl-dump, for the bins the lock predicts (T3 needs them)."""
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
    if pl_path is None:
        return out
    bins = lock_bins(pl_path)
    if [f for f, _ in bins] != [c.frame for c in out]:
        raise ValueError(f"{pl_path}: not the same cycle reports as {sig_path}")
    return [c._replace(bins=(t - c.start) / c.period_s) for c, (_, t) in zip(out, bins)]


def cycle_predictions(cycles: list[TrackerCycle]) -> list[tuple[float, float, np.ndarray]]:
    """T3's predictions (T3 and its horizons come through here): per tracker cycle (start s, period s, the times it
    predicts), on the harness clock: the chip's own predicted bins (the pattern lock's mask, --pl-dump), placed by
    lock_bins. Read, not worked out again from the pattern: the lock folds the bar's bins onto
    the cycle's circle, and a second copy of that rule here counted a beat at a cycle's end twice (2026-12-31)."""
    if any(not isinstance(c, TrackerCycle) or c.bins is None for c in cycles):
        raise TypeError("T3's cycles are the tracker's reports with the lock's bins (tracker_cycles with a --pl-dump)")
    return [(c.start, c.period_s, c.start + c.bins * c.period_s) for c in cycles]


def lock_bins(pl_path: Path) -> list[tuple[int, np.ndarray]]:
    """Every line of a --pl-dump: the report's frame and the times (s, harness clock) its cycle predicts. Its bins start
    after the accent (PatternLockSignal::SEAM), so the dump's own start places them, not the tracker's."""
    out = []
    for line in Path(pl_path).read_text().splitlines():
        head, bins = line.split("|")
        h = head.split(",")
        b = np.array([int(b) for b in bins.split(",") if b], float)
        out.append((int(h[0]), report_start(int(h[0]), float(h[1])) + b / int(h[3]) * float(h[2]) / FPS_SPECTRAL))
    return out


def pair_index(ref: np.ndarray, est: np.ndarray, tol: float) -> list[tuple[int, int]]:
    """A maximum one-to-one matching within tol, as (ref index, est index). `est` must be sorted. Closest pairs are
    taken first, then augmenting paths (Kuhn's) add every pair the greedy pass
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
    predictions; T3's is T3_OFFSET_S (the known lag already applied, no search). Returns (T3 per window start, the offset used s)."""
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


def offset_check(pred: np.ndarray, span: tuple[float, float], hits: np.ndarray, what: str,
                 tol: float = DRUM_TOL_SEC) -> HL.LagCheck:
    """T3's offset cross-check: T3 is scored at T3_OFFSET_S (the known lag, no search), and the +-100 ms search
    (t3_offset_search) is set beside it as harness_lag does for the detection lag: a disagreement beyond
    harness_lag.DISAGREE_S (20 ms), or no search answer, is printed and flagged (`disagrees`). It never sets T3's
    offset. `lag_s` of the returned check is T3_OFFSET_S; D3 reads the search's offset from `search_s`."""
    return HL.cross_check(t3_offset_search(pred, span, hits, tol), T3_OFFSET_S, what, kind="T3 offset")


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


# --- the signals trace ---------------------------------------------------------------------------------------------------


def parse_trace(path):
    """[(kind, inputs, logged outputs)] from --signals-trace."""
    out = []
    for line in open(path):
        head, tail = line.rstrip("\n").split("|")
        parts = head.split(",")
        kind, ins = parts[0], [float(x) for x in parts[1:]]
        o = tail.split(",")
        outs = (float(o[0]), int(o[1]), float(o[2]), float(o[3]), float(o[4]), float(o[5]), float(o[6]), float(o[7]),
                int(o[8]), int(o[9]), float(o[10]), int(o[11]))
        out.append((kind, ins, outs))
    return out


# --- harness runs, the R3 and L4 checks ----------------------------------------------------------------------------------


# trace output columns (parse_trace)
O_L, O_LOCKED, O_SUP, O_AGREE, O_AGREE_L, O_REP, O_REPN, O_PEAK, O_SW, O_KICKS, O_TRUST, O_HIGHS = range(12)


@dataclass
class Run:
    """One harness run's outputs, read back."""
    trace: list                    # parse_trace
    frames: np.ndarray             # --frame-features
    acf: np.ndarray                # --acf-trace
    pats: list                     # --pattern-dump (t s, period frames, pattern): the dump's wraps, for its L3 check
    rows_path: Path
    files: dict = field(default_factory=dict)
    cycles: list = field(default_factory=list)   # tracker_cycles: the tracker's cycles (T3's)
    decisions: list = field(default_factory=list)   # kick_decisions: the kick evidence's decisions (the kick gate)

    @property
    def f_rows(self) -> list[tuple[int, list, tuple]]:
        """(trace index, inputs, outputs) of every onFrame call."""
        return [(i, ins, out) for i, (k, ins, out) in enumerate(self.trace) if k == "F"]


# These gates state what the picker and the estimators do, and that switching a signal off changes nothing else. The vote
# (on by default) reads those signals to choose what goes out, so it is off here; vote_check.cpp and corpus_gate.cpp
# cover the default output.
PICKER_ONLY = "--verifier-vote=off"


def harness(exe: str, pcm: Path, d: Path, extra=(), fps: float = 60.0, seed: int = 1) -> dict[str, Path]:
    """Run the harness with every dump this module reads; returns the file paths. seed: the harness's loop-jitter
    seed (1 unless a study measures run to run)."""
    d.mkdir(parents=True, exist_ok=True)
    f = {k: d / f"{k}.csv" for k in ("rows", "pat", "frames", "acf", "sig", "pl")}
    subprocess.run([exe, str(pcm), str(f["rows"]), str(fps), "0.25", str(seed), f"--pattern-dump={f['pat']}",
                    f"--frame-features={f['frames']}", f"--acf-trace={f['acf']}", f"--signals-trace={f['sig']}",
                    f"--pl-dump={f['pl']}", PICKER_ONLY, *extra], check=True)
    return f


def load(files: dict[str, Path]) -> Run:
    return Run(trace=parse_trace(files["sig"]),
               frames=np.genfromtxt(files["frames"], delimiter=",", names=True),
               acf=np.atleast_1d(np.genfromtxt(files["acf"], delimiter=",", names=True)),
               pats=read_patterns(files["pat"]), rows_path=files["rows"], files=dict(files),
               cycles=tracker_cycles(files["sig"], files["pl"]), decisions=kick_decisions(files["sig"]))


KE_AT = 12   # the kick evidence's 8 trace fields follow the 12 outputs: decided total, ..., event frame, P, n, kick


def kick_decisions(sig: Path) -> list[tuple[int, int, bool]]:
    """(trace index, event frame, kick) of every kick-evidence decision in a --signals-trace, in order: the line where
    the decided total steps. The kick gate's input (plan 4.25): S3 reads an event as confirmed unless the kick evidence
    rejected it by the time the cycle is learned."""
    out, prev = [], 0
    for i, line in enumerate(Path(sig).read_text().splitlines()):
        o = line.split("|")[1].split(",")
        if len(o) < KE_AT + 7:
            raise ValueError(f"trace line without the kick evidence's fields: {line[:80]}")
        d = int(o[KE_AT])
        if d > prev:
            out.append((i, int(o[KE_AT + 3]), bool(int(o[KE_AT + 6]))))
        prev = d
    return out


def fw_event_rows(run: Run, col: int = O_KICKS) -> np.ndarray:
    """Indices (into the onFrame calls) where the firmware's traced event count steps: its events."""
    out, prev = [], 0
    for n, (_, _, o) in enumerate(run.f_rows):
        if o[col] > prev:
            out.append(n)
        prev = o[col]
    return np.asarray(out, int)


def r3_check(base: dict[str, Path], bias0: dict[str, Path]) -> dict:
    """R3 (plan 4.4): the firmware's kick and high-band events, and every input RhythmSignals reads per frame, are
    byte-identical with the pattern bias at 0.3 (base) and 0. `bias_changed_onsets` says whether the bias changed
    the delivered onsets at all (the frame dump's pulse column), so a pass isn't vacuous where it is true."""
    fa, fb = _f_lines(base["sig"]), _f_lines(bias0["sig"])
    ev = lambda lines: [ln.split("|")[1].split(",")[O_KICKS] + "," + ln.split("|")[1].split(",")[O_HIGHS] for ln in lines]  # noqa: E731
    pa = np.genfromtxt(base["frames"], delimiter=",", names=True)["pulse"] > 0
    pb = np.genfromtxt(bias0["frames"], delimiter=",", names=True)["pulse"] > 0
    first_ev = next((i for i, (x, y) in enumerate(zip(ev(fa), ev(fb))) if x != y), None)
    return {"frames": len(fa), "inputs_identical": [ln.split("|")[0] for ln in fa] == [ln.split("|")[0] for ln in fb],
            "events_identical": ev(fa) == ev(fb), "first_event_difference": first_ev,
            "bias_changed_onsets": bool(len(pa) != len(pb) or np.any(pa != pb))}


def _f_lines(path: Path) -> list[str]:
    return [ln for ln in path.read_text().splitlines() if ln.startswith("F")]


# What shows the pattern lock's pattern, its lock or its evidence (the one pattern, 2026-12-31), by design changed by
# every signal that feeds the lock. The picks read it too, as their bias: the L4 checks run with the bias at 0, so that
# everything else, the picks included, must be byte-identical. PATTERN_TRACE: the trace's peakiness and trust.
PATTERN_COLUMNS = ("plp_pulse", "plp_value", "plp_conf", "pattern_len", "peakiness", "beat_trust", "sync", "sync_dph",
                   "pl_lock", "pl_hits", "pl_n", "pl_next", "pl_nmask")
PATTERN_TRACE = frozenset({7, 10})
L4_BIAS = "--onset-pattern-bias=0"
SIGNAL_COLUMNS_FROM = "lock_period"   # the first of RhythmSignals' own columns


def l4_check(on: dict[str, Path], off: dict[str, Path]) -> dict:
    """L4 (plan 3.1): with RhythmSignals switched off (--no-rhythm-signals=1) and the bias at 0 (L4_BIAS) every output
    that isn't RhythmSignals' or the pattern's is byte-identical: the harness rows' columns before its own, without
    PATTERN_COLUMNS, the frame dump (the picks included) and the acf trace."""
    def kept(path):  # noqa: E306
        head = path.read_text().split("\n", 1)[0].split(",")
        return rows_without(path, {*PATTERN_COLUMNS, *head[head.index(SIGNAL_COLUMNS_FROM):]})
    out = {"rows_identical": kept(on["rows"]) == kept(off["rows"])}
    for k in ("frames", "acf"):
        out[f"{k}_identical"] = on[k].read_bytes() == off[k].read_bytes()
    out["rows"] = len(kept(on["rows"]))
    return out


# The kick gate's L4 (plan 4.25, owner 2026-12-06): what it may change, and nothing else. S3's outputs (repPred, repN),
# the trust Q that reads repPred (reported; the LEDs read it only with beatgatetrust on, off by default). The trace's
# first fields are (L, locked, support, agree, agree_lock, rep_pred, rep_n, peakiness, switches, kick_total, trust,
# high_total). (The pattern-sequence table and the cycle choice, which read S3 too, were removed 2026-12-08.)
# The pattern lock signal's columns (plan 4.27, reported only): it folds and checks the gated kick events, so the
# gate and the kick evidence that feeds it change them by design. Nothing reads them.
PL_COLUMNS = ("pl_lock", "pl_hits", "pl_n", "pl_next", "pl_nmask")


GATE_COLUMNS = ("rep_pred", "rep_n", "beat_trust", *PL_COLUMNS)


GATE_TRACE = frozenset({5, 6, 10})


def gate_l4_check(on: dict[str, Path], off: dict[str, Path]) -> dict:
    """With the kick gate off (--no-kick-gate=1) every output outside GATE_COLUMNS / GATE_TRACE is byte-identical: the
    harness rows without those columns, every trace line without those fields (inputs included), the pattern, frame
    and acf dumps. Reports where the allowed outputs differ (the gate acting)."""
    def rows(path):  # noqa: E306
        lines = Path(path).read_text().splitlines()
        keep = [i for i, c in enumerate(lines[0].split(",")) if c not in GATE_COLUMNS]
        return [",".join(ln.split(",")[i] for i in keep) for ln in lines]

    def trace(path, allowed):  # noqa: E306
        out = []
        for ln in Path(path).read_text().splitlines():
            head, tail = ln.split("|")
            out.append(head + "|" + ",".join(x for i, x in enumerate(tail.split(",")) if (i in GATE_TRACE) == allowed))
        return out
    r = {"rows_identical": rows(on["rows"]) == rows(off["rows"]),
         "trace_identical": trace(on["sig"], False) == trace(off["sig"], False)}
    for k in ("pat", "frames", "acf"):
        r[f"{k}_identical"] = Path(on[k]).read_bytes() == Path(off[k]).read_bytes()
    a, b = trace(on["sig"], True), trace(off["sig"], True)
    r["gate_lines_differ"] = sum(x != y for x, y in zip(a, b))
    return r


def gate_l4_failures(r: dict) -> list[str]:
    return [k for k in ("rows_identical", "trace_identical", "pat_identical", "frames_identical", "acf_identical")
            if not r[k]]


def _pulse_event_trace(run: dict[str, Path]) -> dict[str, Path]:
    """The run with its trace's kick counter rebuilt from the picked onsets: on each F line, the number of frames up
    to that line's frame (the frame dump's sframe, RhythmSignals' clock) whose pulse is > 0. Written beside the
    trace; the other files are the run's own."""
    fr = np.genfromtxt(run["frames"], delimiter=",", names=True)
    picked = np.sort(fr["sframe"][fr["pulse"] > 0])
    lines = []
    for ln in run["sig"].read_text().splitlines():
        if ln.startswith("F"):
            head, tail = ln.split("|")
            o = tail.split(",")
            o[O_KICKS] = str(int(np.searchsorted(picked, float(head.split(",")[1]), side="right")))
            ln = head + "|" + ",".join(o)
        lines.append(ln)
    sig = run["sig"].with_name(run["sig"].name + ".pulse_events")
    sig.write_text("\n".join(lines) + "\n")
    return {**run, "sig": sig}


def r3_mutant_check(base: dict[str, Path], bias0: dict[str, Path]) -> bool:
    """R3's mutation (plan 4.4): events taken from the picked onsets (the frame dump's pulse column, which the
    pattern bias shapes) instead of the un-biased pickers. Both runs' traces get kick counters built from their
    picks and go through r3_check itself; True when it catches them (events_identical is False)."""
    return not r3_check(_pulse_event_trace(base), _pulse_event_trace(bias0))["events_identical"]


# --- the kick evidence's trace fields, its L4 and R3 ---------------------------------------------------------------------


KE_N = 8


KE_COLUMNS = ("kick_conf_share", "kick_p_db")


def ke_fields(sig: Path) -> list[tuple]:
    """The 8 kick-evidence fields of every trace line (kcf nan before the first decision)."""
    out = []
    for line in Path(sig).read_text().splitlines():
        o = line.split("|")[1].split(",")
        if len(o) < KE_AT + KE_N:
            raise ValueError(f"trace line without the kick evidence's fields: {line[:80]}")
        f = o[KE_AT:KE_AT + KE_N]
        out.append((int(f[0]), int(f[1]), int(f[2]), int(f[3]), int(f[4]), int(f[5]), int(f[6]), float(f[7])))
    return out


def ke_l4_check(on: dict[str, Path], off: dict[str, Path], dumps: tuple | None = None) -> dict:
    """With the kick evidence off (--no-kick-evidence=1) every other output is byte-identical: the harness rows
    without its 2 columns and the pattern's (the lock reads the gated kick events), the trace without its 8 fields and
    the pattern's (inputs included), the pattern, frame and acf dumps, and any (on, off) dump pairs given. Runs at
    L4_BIAS: the bias reads the lock."""
    def rows(path):  # noqa: E306
        lines = Path(path).read_text().splitlines()
        head = lines[0].split(",")
        keep = [i for i, c in enumerate(head) if c not in KE_COLUMNS + PATTERN_COLUMNS]
        return [",".join(ln.split(",")[i] for i in keep) for ln in lines]

    def trace(path):  # noqa: E306
        out = []
        for ln in Path(path).read_text().splitlines():
            head, tail = ln.split("|")
            t = tail.split(",")
            t = [x for i, x in enumerate(t[:KE_AT]) if i not in PATTERN_TRACE] + t[KE_AT + KE_N:]
            out.append(head + "|" + ",".join(t))
        return out
    r = {"rows_identical": rows(on["rows"]) == rows(off["rows"]),
         "trace_identical": trace(on["sig"]) == trace(off["sig"])}
    for k in ("pat", "frames", "acf"):
        r[f"{k}_identical"] = Path(on[k]).read_bytes() == Path(off[k]).read_bytes()
    for i, (a, b) in enumerate(dumps or ()):
        r[f"dump{i}_identical"] = Path(a).read_bytes() == Path(b).read_bytes()
    f_on, f_off = ke_fields(on["sig"]), ke_fields(off["sig"])
    r["evidence_on"] = bool(f_on) and f_on[-1][0] > 0
    r["evidence_off"] = all(f[:3] == (0, 0, 0) and f[3] == -1 and math.isnan(f[7]) for f in f_off)
    return r


def ke_r3_check(base: dict[str, Path], bias0: dict[str, Path]) -> dict:
    """R3 (plan 4.4, 4.25): the kick evidence's fields on every onFrame line are byte-identical with the pattern bias
    at 0.3 (base) and at 0, as the events and the inputs are (r3_check)."""
    def fl(path):  # noqa: E306
        return [ln.split("|")[1].split(",")[KE_AT:KE_AT + KE_N] for ln in _f_lines(path)]
    a, b = fl(base["sig"]), fl(bias0["sig"])
    return {"kick_evidence_identical": a == b,
            "first_difference": next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)}


# --- the snare score's runs, R3 and L4 -----------------------------------------------------------------------------------


REPO = Path(__file__).resolve().parents[2]


HEADER = REPO / "blinky-things" / "audio" / "SnareWeights.h"


# ver_p is the onset verifier's: SnareScore::pHit carried to each pick (2026-12-24), so it follows the score by design
SNARE_COLUMNS = ("snare_decided", "snare_events", "snare_p", "ver_p")


def header_sources(header: Path = HEADER) -> dict[str, Path]:
    """The weights files the generated header was written from: {"s3": path, "nrf": path, "hit": path}."""
    m = re.search(r"^// Sources: --s3 (\S+) --nrf (\S+) --hit (\S+)$", header.read_text(), re.M)
    if not m:
        raise ValueError(f"{header}: no Sources line")
    return {"s3": REPO / m.group(1), "nrf": REPO / m.group(2), "hit": REPO / m.group(3)}


def snare_harness(exe: str, pcm: Path, d: Path, extra=(), fps: float = 60.0) -> dict[str, Path]:
    """A run with the exact frame dump and both snare dumps (plus `extra`)."""
    d.mkdir(parents=True, exist_ok=True)
    f = {k: d / f"{k}.csv" for k in ("rows", "frames", "snare", "snare_full", "restarts")}
    subprocess.run([exe, str(pcm), str(f["rows"]), str(fps), "0.25", "1", f"--frame-features={f['frames']}",
                    "--frame-features-exact=1", f"--snare-dump={f['snare']}", f"--snare-full-dump={f['snare_full']}",
                    f"--snare-restarts={f['restarts']}", PICKER_ONLY, *extra], check=True)
    return f


def snare_read_dump(path: Path) -> np.ndarray:
    a = np.genfromtxt(path, delimiter=",", names=True)
    return np.atleast_1d(a) if a.size else np.zeros(0, dtype=a.dtype)


def snare_r3_check(a: dict[str, Path], b: dict[str, Path]) -> dict:
    """R3: every snare output is byte-identical with the pattern bias at 0.3 (a) and 0 (b); at 0 the shadow's strength
    equals the main picker's pulse on every frame, and the shadow's strength is the same at both biases (both frame
    dumps exact). `bias_changed_onsets`: the bias changed the main picks at all."""
    fa, fb = snare_read_dump(a["frames"]), snare_read_dump(b["frames"])
    return {"snare_identical": a["snare"].read_bytes() == b["snare"].read_bytes(),
            "snare_full_identical": a["snare_full"].read_bytes() == b["snare_full"].read_bytes(),
            "shadow_is_pulse_at_0": bool(np.array_equal(fb["upulse"], fb["pulse"])),
            "upulse_identical": bool(np.array_equal(fa["upulse"], fb["upulse"])),
            "bias_changed_onsets": bool(np.any((fa["pulse"] > 0) != (fb["pulse"] > 0)))}


def rows_without(path: Path, drop=SNARE_COLUMNS) -> list[str]:
    lines = Path(path).read_text().splitlines()
    keep = [i for i, c in enumerate(lines[0].split(",")) if c not in drop]
    return [",".join(ln.split(",")[i] for i in keep) for ln in lines]


def trace_without_pattern(path: Path) -> list[str]:
    """The signals trace without what shows the pattern: its P lines (a cycle with a pattern) and PATTERN_TRACE."""
    out = []
    for ln in Path(path).read_text().splitlines():
        head, tail = ln.split("|")
        if not head.startswith("P"):
            out.append(head + "|" + ",".join(x for i, x in enumerate(tail.split(",")) if i not in PATTERN_TRACE))
    return out


def snare_l4_check(on: dict[str, Path], off: dict[str, Path], also=()) -> dict:
    """L4: with the snare score off (--no-snare=1; no scored candidate, so no pattern) and the bias at 0 (L4_BIAS) the
    harness rows without the snare columns and the pattern's, the signals trace without the pattern's, and every other
    file both runs wrote (pairs in `also`), are byte-identical; the score ran in one run and not in the other."""
    drop = (*SNARE_COLUMNS, *PATTERN_COLUMNS)
    out = {"rows_identical": rows_without(on["rows"], drop) == rows_without(off["rows"], drop),
           "trace_identical": trace_without_pattern(on["sig"]) == trace_without_pattern(off["sig"])}
    for k, (a, b) in enumerate(also):
        out[f"also{k}_identical"] = Path(a).read_bytes() == Path(b).read_bytes()
    ron, roff = np.genfromtxt(on["rows"], delimiter=",", names=True), np.genfromtxt(off["rows"], delimiter=",", names=True)
    out["score_ran"] = bool(ron["snare_decided"][-1] > 0) and bool(roff["snare_decided"][-1] == 0)
    return out


# --- event scoring -------------------------------------------------------------------------------------------------------


EVENT_TOL = 0.050


def event_score(events: np.ndarray, kicks: np.ndarray) -> dict:
    """Recall/precision of events against kicks after removing the median latency (events sit at flux peaks)."""
    events = np.asarray(events, float)
    if not len(events) or not len(kicks):
        return {"recall": 0.0, "precision": 0.0, "f": 0.0, "latency_ms": None}
    near = [e - kicks[np.argmin(abs(kicks - e))] for e in events]
    near = [x for x in near if -0.05 <= x <= 0.12]
    lat = float(np.median(near)) if near else 0.0
    km, em = match(kicks, np.sort(events - lat), EVENT_TOL)
    r, p = float(km.mean()), float(em.mean())
    return {"recall": round(r, 3), "precision": round(p, 3), "f": round(2 * p * r / (p + r), 3) if p + r else 0.0,
            "latency_ms": round(lat * 1000, 1)}


# --- time offsets --------------------------------------------------------------------------------------------------------


def nearest_offset(t: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Signed offset of each t from its nearest ref (t - ref)."""
    t, ref = np.asarray(t, float), np.sort(np.asarray(ref, float))
    if not len(ref):
        raise ValueError("no reference times")
    i = np.clip(np.searchsorted(ref, t), 1, len(ref) - 1) if len(ref) > 1 else np.zeros(len(t), int)
    lo, hi = ref[np.maximum(i - 1, 0)], ref[i]
    return np.where(np.abs(t - lo) <= np.abs(t - hi), t - lo, t - hi)


# --- the snare-role kit's ranking ----------------------------------------------------------------------------------------


KIT_TOL = 0.040               # synthetic: a candidate is a class's hit within +-40 ms of it


SNARE_LIKE = ("snare", "clap+snare")


NOT_SNARE = ("hat", "tom", "bass")


def kit_ranking(p: np.ndarray, cls: np.ndarray) -> dict:
    """Per class: count and median score; whether every snare-like class's median is above every not-snare class's;
    AUROC of snare-like against not-snare candidates."""
    med = {c: float(np.median(p[cls == c])) if (cls == c).any() else float("nan") for c in set(cls)}
    cnt = {c: int((cls == c).sum()) for c in set(cls)}
    pos = np.isin(cls, SNARE_LIKE)
    neg = np.isin(cls, NOT_SNARE)
    have = all(cnt.get(c, 0) for c in SNARE_LIKE + NOT_SNARE)
    ranked = have and min(med[c] for c in SNARE_LIKE) > max(med[c] for c in NOT_SNARE)
    return {"median": med, "count": cnt, "ranked": bool(ranked),
            "auroc": auroc(p[pos | neg], pos[pos | neg]) if pos.any() and neg.any() else float("nan")}


# --- the rhythm oracle ---------------------------------------------------------------------------------------------------


PEAK_SEARCH_S = 0.100


def bassflux_delay(frames: np.ndarray, kicks_h: np.ndarray) -> float:
    """Median delay (s) from each kick (harness clock) to the bass-flux maximum within PEAK_SEARCH_S after it."""
    ft = frames["t"].astype(float)
    bf = frames["bassflux"].astype(float)
    d = []
    for k in kicks_h:
        m = (ft >= k) & (ft <= k + PEAK_SEARCH_S)
        if m.sum() >= 2:
            d.append(float(ft[m][np.argmax(bf[m])] - k))
    return float(np.median(d)) if d else float("nan")


def oracle_times(kicks_h: np.ndarray, delay: float) -> np.ndarray:
    """Pulse times for --rhythm-oracle: each kick moved to where its bass-flux peak lands, to the microsecond (the
    file's precision, so oracle_frames of these is what the harness reads)."""
    return np.round(np.sort(np.asarray(kicks_h, float) + delay), 6)


def oracle_frames(times: np.ndarray) -> np.ndarray:
    """The spectral frame (frame-end sample / 256) the harness puts each --rhythm-oracle pulse in: the nearest frame
    end, round(t * 62.5), half up as the harness's lround. `delay` (bassflux_delay) is measured to frame-end times, so
    for a kick at k this is round((k + delay) * 62.5), the frame its real bass-flux peak lands in. (Until 2026-12-04
    the harness took the frame holding t, ceil(t * 62.5): with the median delay that put about half the pulses one
    frame late.)"""
    return np.floor(np.asarray(times, float) * 62.5 + 0.5).astype(int)


# --- the S3 switches' runs -----------------------------------------------------------------------------------------------


def same_bytes(a: Path, b: Path) -> bool:
    return Path(a).read_bytes() == Path(b).read_bytes()


def base_args(d: Path) -> tuple[list[str], dict]:
    """The S3 switches' base harness options with their dump paths under d, and those paths by name: S2's vote per
    decision and S3's couplings to S1 and the snare score (--s3-couple-from replays them)."""
    p = {"s3": d / "s3dump.csv", "snare": d / "snare.csv", "phase_trace": d / "phase.csv", "pl": d / "pl.csv",
         "vote": d / "vote.csv", "couple": d / "couple.txt", "pump": d / "pump.csv"}
    return ([f"--s3-dump={p['s3']}", f"--snare-dump={p['snare']}", f"--phase-trace={p['phase_trace']}",
             f"--pl-dump={p['pl']}", "--frame-features-exact=1", f"--vote-dump={p['vote']}",
             f"--s3-couple-dump={p['couple']}", f"--pumping-dump={p['pump']}"], p)


# --- the phase trace -----------------------------------------------------------------------------------------------------


def read_phase_trace(path: Path) -> list[tuple]:
    """--phase-trace lines in order: ("F", frame, phase, periodF, kicks), ("D", frame, target, periodF, jump),
    ("A", frame, bin0, frames, pattern)."""
    out = []
    for line in Path(path).read_text().splitlines():
        v = line.split(",")
        k, f = v[0], int(v[1])
        if k == "F":
            out.append(("F", f, float(v[2]), float(v[3]), int(v[4])))
        elif k == "D":
            out.append(("D", f, float(v[2]), float(v[3]), float(v[4]) != 0.0))
        elif k == "A":
            n = int(v[4])
            out.append(("A", f, float(v[2]), float(v[3]), np.array(v[5:5 + n], float)))
        else:
            raise ValueError(f"unknown phase-trace line: {line[:40]}")
    return out


# --- the phase trace's pattern -------------------------------------------------------------------------------------------


def pattern_check(run: Run, phase: list) -> dict:
    """The phase trace's patterns (its A lines, in order) against the signals trace's: each P call and the C call of the
    same cycle. An A line is right when its pattern is the P call's, its bin 0 the cycle's start (frame - back) and its
    frames a whole number of the cycle's periods: {"cycles", "patterns", "mismatches", "first"}."""
    want, prev, cycles = [], None, 0
    for kind, ins, _ in run.trace:
        if kind == "C":
            cycles += 1
            if prev is not None:
                want.append((ins[0] - ins[1], ins[2], prev))
        prev = np.asarray(ins, float) if kind == "P" else None
    got = [r for r in phase if r[0] == "A"]
    bad, first = abs(len(want) - len(got)), None
    for (start, period, p), (_, f, bin0, frames, q) in zip(want, got):
        n = round(frames / period)
        if not (len(p) == len(q) and np.array_equal(np.float32(p), np.float32(q)) and abs(bin0 - start) < 1e-3
                and n >= 1 and abs(frames - n * period) < 1e-2):
            bad += 1
            first = f if first is None else first
    return {"cycles": cycles, "patterns": len(got), "mismatches": bad, "first": first}


# --- the hi-hat grid's harness runs (--tatum-filter) ---------------------------------------------------------------------


H1, H2 = 1, 2


TATUM_MODES = {"off": 0, "H1": H1, "H2": H2, "both": H1 | H2}


TATUM_WINDOW = 256        # Tatum::WINDOW: tau is absent until it is full


REDUCE_MAX = 80.0         # Tatum::REDUCE_MAX


@dataclass
class TatumVariant:
    mode: int | None
    run: Run
    filt: np.ndarray | None     # the filter dump (structured), None with the hook off
    sframe: np.ndarray          # the frames of the chip's tau (RhythmSignals' clock)
    tau: np.ndarray             # its tau per frame, nan where absent
    dec: np.ndarray             # per decision: frame, g, tau, tatum_ok, agree, agree_t (nan where not measured)


def tatum_run_variant(exe: str, pcm: Path, d: Path, mode: int | None, extra=(), fps: float = 60.0) -> TatumVariant:
    """One harness run with every dump harness() writes (frame dump exact) and the chip's tatum dumps; with a mode,
    the filter hook on at it (0: installed, filtering nothing: the L4 check)."""
    d.mkdir(parents=True, exist_ok=True)
    td, dd = d / "tau.csv", d / "tatum_dec.csv"
    args = ["--frame-features-exact=1", f"--tatum-dump={td}", f"--tatum-decisions={dd}", *extra]
    fd = None
    if mode is not None:
        fd = d / "filter.csv"
        args += [f"--tatum-filter={mode}", f"--tatum-filter-dump={fd}"]
    files = harness(exe, pcm, d, args, fps=fps)
    filt = None
    if fd is not None:
        filt = np.atleast_1d(np.genfromtxt(fd, delimiter=",", names=True, dtype=None, encoding="utf-8"))
    t = np.atleast_1d(np.genfromtxt(td, delimiter=",", names=True))
    tau = np.where(t["tau"] > 0, t["tau"], np.nan)
    dec = np.atleast_1d(np.genfromtxt(dd, delimiter=",", names=True))
    return TatumVariant(mode, load(files), filt, np.asarray(t["sframe"], int), tau, dec)


def tatum_whatif(exe: str, pcm: Path, d: Path, modes=("H1", "H2", "both"), extra=(), fps: float = 60.0) -> dict:
    """The hook off and each filter: {"off": TatumVariant, "sframe", "tau" (the hook-off run's), mode: TatumVariant}."""
    d.mkdir(parents=True, exist_ok=True)
    out = {"off": tatum_run_variant(exe, pcm, d / "off", None, extra, fps)}
    out.update(sframe=out["off"].sframe, tau=out["off"].tau)
    for m in modes:
        out[m] = tatum_run_variant(exe, pcm, d / m, TATUM_MODES[m], extra, fps)
    return out


def reduce_period(p: float) -> float:
    """Halved until it is at most REDUCE_MAX (Tatum::reduce; exact in float)."""
    while p > REDUCE_MAX:
        p = p / 2.0
    return p


def decisions(run: Run) -> np.ndarray:
    """(frame, period) of every tempo decision (the signals trace's D calls; period 0 = no candidate)."""
    return np.array([(int(ins[0]), float(ins[1])) for kind, ins, _ in run.trace if kind == "D"], float).reshape(-1, 2)


def in_beat_family(period: float, beat_f: float) -> bool:
    """The decision's period in the beat's x2/x4 family after the reduction (R5; against the human beat: analysis)."""
    return period > 0 and same_family(reduce_period(period), reduce_period(beat_f))


def tatum_actions(v: TatumVariant) -> dict[str, int]:
    """Decisions per filter action (one per decision: the dump has a row per candidate)."""
    if v.filt is None or not len(v.filt):
        return {}
    first = v.filt[v.filt["i"] == 0]
    return {a: int((first["action"] == a).sum()) for a in ("off", "absent", "abstain", "filter")}


# --- the period family filter's harness runs (--family-filter) -----------------------------------------------------------


# The pre-registered variants (plan 4.5, item 8): name -> (series source, filter mode)
PERIOD_VARIANTS = {"S1": ("S1", 1), "S1_exact": ("S1", 2), "vote": ("vote", 1)}


def s1_series(trace: list) -> list[tuple[int, float]]:
    """(decision frame, S1's lock after it, 0 = not locked) per D call of a signals trace (parse_trace)."""
    return [(int(ins[0]), float(out[0]) if int(out[1]) else 0.0) for kind, ins, out in trace if kind == "D"]


def vote_series(vote_dump: Path, trace: list) -> list[tuple[int, float]]:
    """(decision frame, S2's kick+snare vote at it, 0 = absent) per D call: the harness's --vote-dump, written by the
    chip's own C++ after each decision (RhythmSignals::kickHighVote, with hasEvidence as S2's gate: a kick event at most
    2 s back). The dump's frames must be the trace's decisions, one for one."""
    rows = np.atleast_1d(np.genfromtxt(vote_dump, delimiter=",", names=True))
    dec = [int(ins[0]) for kind, ins, _ in trace if kind == "D"]
    got = [int(r["frame"]) for r in rows] if len(rows) and rows.dtype.names else []
    if got != dec:
        raise ValueError(f"{vote_dump}: {len(got)} vote lines for {len(dec)} decisions in the trace, or other frames")
    return [(int(r["frame"]), float(r["vote"]) if int(r["evidence"]) and float(r["vote"]) > 0 else 0.0) for r in rows]


def per_frame(series: list[tuple[int, float]], n_frames: int) -> np.ndarray:
    """The series as a value per frame 0..n_frames-1: at frame f, the value of the newest decision with frame < f (0
    before the first)."""
    out = np.zeros(n_frames, np.float32)
    fr = np.array([s[0] for s in series], int)
    val = np.array([s[1] for s in series], np.float32)
    for k in range(len(series)):
        a = fr[k] + 1
        b = fr[k + 1] + 1 if k + 1 < len(series) else n_frames
        if a < n_frames:
            out[a:max(a, min(b, n_frames))] = val[k]
    return out


def write_family_file(path: Path, values: np.ndarray) -> None:
    """One "sframe,period" line per frame (float32 at 9 significant digits: the harness reads back the same float)."""
    with open(path, "w") as fh:
        for f, v in enumerate(values):
            fh.write(f"{f},{float(v):.9g}\n")


@dataclass
class PeriodVariant:
    name: str
    run: Run
    filt: np.ndarray | None     # the filter dump (structured), None with the hook off


def period_run_variant(exe: str, pcm: Path, d: Path, name: str, family_file: Path | None, mode: int, extra=(),
                       fps: float = 60.0) -> PeriodVariant:
    """One harness run with every dump harness() writes; with family_file, the hook on at `mode`."""
    d.mkdir(parents=True, exist_ok=True)
    args = list(extra) + [f"--vote-dump={d / 'vote.csv'}"]
    fd = None
    if family_file is not None:
        fd = d / "filter.csv"
        args += [f"--family={family_file}", f"--family-filter={mode}", f"--family-filter-dump={fd}"]
    run = load(harness(exe, pcm, d, args, fps=fps))
    filt = None
    if fd is not None:
        filt = np.atleast_1d(np.genfromtxt(fd, delimiter=",", names=True, dtype=None, encoding="utf-8"))
    return PeriodVariant(name, run, filt)


def period_whatif(exe: str, pcm: Path, d: Path, variants=tuple(PERIOD_VARIANTS), extra=(), fps: float = 60.0) -> dict:
    """The hook off, then each variant: {"off": PeriodVariant, "series": {"S1": per-frame, "vote": per-frame},
    variant name: PeriodVariant}."""
    d.mkdir(parents=True, exist_ok=True)
    off = period_run_variant(exe, pcm, d / "off", "off", None, 0, extra, fps)
    n = int(max(int(ins[0]) for k, ins, _ in off.run.trace if k == "F")) + 2
    series = {"S1": per_frame(s1_series(off.run.trace), n),
              "vote": per_frame(vote_series(d / "off" / "vote.csv", off.run.trace), n)}
    out = {"off": off, "series": series}
    for name in variants:
        src, mode = PERIOD_VARIANTS[name]
        ff = d / f"{src}.txt"
        if not ff.exists():
            write_family_file(ff, series[src])
        out[name] = period_run_variant(exe, pcm, d / name, name, ff, mode, extra, fps)
    return out


def stability(run: Run) -> dict:
    """The applied period's stability (plan 4.5, item 8's secondary rows): family flips per minute (consecutive valid
    decisions in different x1/x2/x4 families, phase 2's flips) and multiple changes per minute (consecutive valid
    decisions more than 10% apart: the tracker's own period jump, which snaps the phase), over the decisions' span."""
    d = decisions(run)
    d = d[d[:, 1] > 0]
    if len(d) < 2:
        return {"family_flips_per_min": None, "jumps_per_min": None, "decisions": int(len(d))}
    minutes = (d[-1, 0] - d[0, 0]) / FPS / 60.0
    fam = sum(not same_family(a, b) for a, b in zip(d[:-1, 1], d[1:, 1]))
    jump = sum(abs(b - a) > a / 10.0 for a, b in zip(d[:-1, 1], d[1:, 1]))
    return {"family_flips_per_min": fam / minutes if minutes > 0 else None,
            "jumps_per_min": jump / minutes if minutes > 0 else None, "decisions": int(len(d))}


def period_actions(filt: np.ndarray | None) -> dict:
    """The share of decisions by the filter's action (one per decision: its first candidate row)."""
    if filt is None or not len(filt):
        return {}
    first = {}
    for r in filt:
        first.setdefault(int(r["sframe"]), str(r["action"]))
    vals = list(first.values())
    return {a: round(vals.count(a) / len(vals), 4) for a in sorted(set(vals))}


# --- RhythmSignals' L2 checks on the firmware's own outputs --------------------------------------------------------------
# Each check takes plain series (series(): the firmware's own outputs from the signals trace), so a test can also feed
# it the firmware's series edited into a named wrong variant and require that it fails. Times: kick events at the frame
# dump's frame-end time (seconds of audio); decisions and cycles at their audio-clock frame / 62.5.


FRAME_S = 1.0 / FPS


@dataclass
class Series:
    kicks: np.ndarray            # kick-event times (s)
    highs: np.ndarray            # high-band event times (s)
    dec: list                    # per decision: (t, g, L, locked, agree, agree_lock, switches)
    cyc: list                    # per cycle scored: (cycle start t, repPred or nan, repN or nan, switches, period)
    peak: list                   # per cycle start: (t, peakiness or nan, pattern length)


def series(run: Run) -> Series:
    t = run.frames["t"].astype(float)
    dec, cyc, peak = [], [], []
    plen, last_peak = 0, math.nan
    prev_c = None
    for kind, ins, o in run.trace:
        if kind == "D":
            dec.append((ins[0] / FPS, ins[1], o[O_L], bool(o[O_LOCKED]), o[O_AGREE], o[O_AGREE_L], o[O_SW]))
        elif kind == "P":
            plen, last_peak = len(ins), o[O_PEAK]
        elif kind == "C":
            peak.append((ins[0] / FPS, last_peak, plen))
            if prev_c is not None:
                cyc.append(((prev_c[0] - prev_c[1]) / FPS, o[O_REP], o[O_REPN], o[O_SW], prev_c[2]))
            prev_c = (ins[0], ins[1], ins[2])
    return Series(kicks=t[fw_event_rows(run, O_KICKS)], highs=t[fw_event_rows(run, O_HIGHS)],
                  dec=dec, cyc=cyc, peak=peak)


class Fail(AssertionError):
    pass


def _need(cond: bool, msg: str) -> None:
    if not cond:
        raise Fail(msg)


MATCH_S = 0.050


def kick_errors(events: np.ndarray, kicks: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(per kick: matched?, per event: matched?, per matched kick: nearest event - kick, s). One-to-one, closest
    first, within MATCH_S (match)."""
    ev = np.sort(np.asarray(events, float))
    km, em = match(np.asarray(kicks, float), ev, MATCH_S)
    err = np.asarray([float(ev[np.argmin(np.abs(ev - k))] - k) for k, ok in zip(kicks, km) if ok])
    return km, em, err


def check_kick_events(events: np.ndarray, kicks: np.ndarray, recall: float = 0.98, precise: bool = True) -> dict:
    """Plan 4.4 L2 (A1, A2; A10 recall only): recall >= 0.98; the timing within one frame: the events' median
    latency after the kick is 0..1 frame (an online picker fires on the frame whose end follows the onset) and every
    event sits within one frame of that median (no jitter beyond the frame grid); with `precise`, no event without a
    kick within 50 ms."""
    kicks = np.asarray([k for k in kicks if k >= 0.1])   # the picker needs 100 ms of history
    km, em, err = kick_errors(events, kicks)
    r = float(km.mean()) if len(km) else 0.0
    med = float(np.median(err)) if len(err) else math.nan
    spread = float(np.max(np.abs(err - med))) if len(err) else math.nan
    out = {"recall": round(r, 4), "median_latency_ms": round(med * 1000, 1), "max_jitter_ms": round(spread * 1000, 1),
           "events": len(events), "kicks": len(kicks), "unmatched_events": int((~em).sum()) if len(em) else 0}
    _need(r >= recall, f"kick recall {r:.3f} < {recall}: {out}")
    _need(0.0 <= med <= FRAME_S + 1e-6, f"median latency {med * 1000:.1f} ms outside 0..1 frame: {out}")
    _need(spread <= FRAME_S + 1e-6, f"an event {spread * 1000:.1f} ms off the median latency: {out}")
    if precise:
        _need(out["unmatched_events"] == 0, f"events without a kick within 50 ms: {out}")
    return out


def check_bass_leak(events: np.ndarray, kicks: np.ndarray, bass: list[float]) -> dict:
    """A12 (a moving bass line under A1's kicks): the kick events still find the kicks (recall >= 0.95) but bass notes
    fire them too: precision under 0.9 and at least 20% of the bass notes away from a kick picked (the precision loss
    phase 2 measured on reggaeton, amapiano and dnb-liquid). If this stopped holding, the scenario would no longer
    exercise that failure (or the picker would have learned to tell bass from kicks)."""
    kicks = np.asarray([k for k in kicks if k >= 0.1])
    km, em, err = kick_errors(events, kicks)
    lat = float(np.median(err)) if len(err) else 0.0
    lone = [b for b in bass if np.min(np.abs(kicks - b)) > MATCH_S]
    hit = [b for b in lone if len(events) and np.min(np.abs(np.asarray(events) - lat - b)) <= MATCH_S]
    out = {"recall": round(float(km.mean()), 3), "precision": round(float(em.mean()), 3) if len(em) else None,
           "bass_notes_picked": f"{len(hit)}/{len(lone)}"}
    _need(km.mean() >= 0.95, f"kick recall under 0.95: {out}")
    _need(len(em) and em.mean() < 0.9, f"no bass leak (precision >= 0.9): {out}")
    _need(len(hit) >= 0.2 * len(lone), f"bass notes don't fire the picker: {out}")
    return out


def check_sparse_kicks_hold_the_family(dec: list, beat_s: float, after_s: float = 15.0) -> dict:
    """A13 (sparse breakbeat kicks): after 15 s the decision is in the beat's family at least 90% of the time and S1
    locks that family and holds it (at most one switch). Until 2026-12-07 this checked the opposite, the stably wrong
    case (decision and lock off the family): the kick train's ACF peaks at 1.5 beats, and with the rounded parabola
    vertex that peak's lag came out at 32 frames (true 32.7), so the syncopation-derived bar (#166: b = 2L/3, 4b)
    landed at 84 against the true 87.2 and folded poorly. With the exact peak lag (33) the derived bar is 88: ACF 0.88,
    and it wins (score 0.09 against the 1.5-beat 0.05; plan 11)."""
    beat_f = beat_s * FPS
    late = [d for d in dec if d[0] > after_s]
    g_ok = [same_family(d[1], beat_f) for d in late if d[1] > 0]
    L_ok = [same_family(d[2], beat_f) for d in late if d[2] > 0 and d[3]]
    out = {"g_in_family": round(float(np.mean(g_ok)), 3) if g_ok else None,
           "lock_in_family": round(float(np.mean(L_ok)), 3) if L_ok else None, "switches": dec[-1][6]}
    _need(g_ok and np.mean(g_ok) >= 0.9, f"the decision is off the beat's family: {out}")
    _need(L_ok and np.mean(L_ok) >= 0.9, f"the lock is off the beat's family: {out}")
    _need(dec[-1][6] <= 1, f"the lock didn't hold: {out}")
    return out


def check_few_events(events: np.ndarray, duration_s: float, per_10s: float) -> dict:
    """A8 (hats only): zero; A9 (noise): fewer than 1 per 10 s."""
    n = len(events)
    _need(n < max(1e-9, per_10s * duration_s / 10.0) or (per_10s == 0 and n == 0),
          f"{n} kick events in {duration_s:.0f} s (allowed {per_10s} per 10 s)")
    return {"events": n}


def _locked(dec, after_s=0.0):
    return [d for d in dec if d[3] and d[0] >= after_s]


def check_holds(dec: list, beat_s: float | None = None) -> dict:
    """A1, A3, A4, A6, A11: once locked, zero switches and the lock never leaves the ratio-1 neighbourhood of its first
    value (the held multiple doesn't flip: L moves only by tracking g at ratio 1); with beat_s, the lock is in the beat's
    family (A6: a half-time feel whose held multiple is a beat multiple)."""
    lk = _locked(dec)
    _need(bool(lk), "never locked")
    L0 = lk[0][2]
    sw = dec[-1][6]
    far = [(round(d[0], 2), round(d[2], 3)) for d in lk if not family_ratio(d[2], L0) == 1.0]
    out = {"lock_at_s": round(lk[0][0], 2), "first_lock": round(L0, 3), "switches": sw, "left_ratio_1": far[:5]}
    _need(sw == 0, f"{sw} switch(es) after the lock: {out}")
    _need(not far, f"the lock left its multiple: {out}")
    if beat_s:
        _need(same_family(L0, beat_s * FPS), f"lock {L0:.2f} not in the beat's family ({beat_s * FPS:.2f}): {out}")
    return out


def check_holds_switches(dec: list) -> dict:
    """A3: zero switches once locked (through the breakdown)."""
    lk = _locked(dec)
    _need(bool(lk), "never locked")
    out = {"lock_at_s": round(lk[0][0], 2), "switches": dec[-1][6]}
    _need(dec[-1][6] == 0, f"switched: {out}")
    return out


def check_tracks_step(dec: list, step_s: float, bpm_before: float, bpm_after: float) -> dict:
    """A2: L follows 128 -> 132 BPM at ratio 1, with zero switches. 132/128 is 3.1%, inside the family's 4%, so
    same_family can't tell the two apart (the phase 2 test couldn't fail): each lock value must be within 1% of the
    tempo in force and more than 2% from the other tempo's, both at the one family multiple the first lock holds (a
    x2 or x4 jump with no switch would be a multiple per decision, not ratio 1)."""
    lk = _locked(dec)
    _need(bool(lk), "never locked")
    mults = (0.5, 1.0, 2.0, 4.0)
    beat = lambda bpm: 60.0 / bpm * FPS  # noqa: E731
    first_bpm = bpm_before if lk[0][0] < step_s else bpm_after
    m = min(mults, key=lambda k: abs(lk[0][2] / (beat(first_bpm) * k) - 1.0))

    def near(L, bpm, tol):  # noqa: E306
        return abs(L / (beat(bpm) * m) - 1.0) <= tol
    before = [d for d in lk if d[0] < step_s]
    after = [d for d in _locked(dec, step_s + 15.0)]   # T_switch-free: tracking needs the 4.5 s window plus slack
    sw = dec[-1][6]
    bad_b = [(round(d[0], 1), round(d[2], 3)) for d in before if not (near(d[2], bpm_before, 0.01) and not near(d[2], bpm_after, 0.02))]
    bad_a = [(round(d[0], 1), round(d[2], 3)) for d in after if not (near(d[2], bpm_after, 0.01) and not near(d[2], bpm_before, 0.02))]
    out = {"switches": sw, "multiple": m, "before": len(before), "after": len(after), "off_before": bad_b[:5],
           "off_after": bad_a[:5]}
    _need(sw == 0, f"switched: {out}")
    _need(before and after, f"no locked decisions on one side of the step: {out}")
    _need(not bad_b and not bad_a, f"the lock didn't follow the tempo at ratio 1: {out}")
    return out


def check_agree_one(dec: list, settle_s: float = 8.0) -> dict:
    """A1: agree = 1 after the lock (every vote in the family of the period in force), once the 8 s inter-event
    window has filled after it."""
    lk = _locked(dec)
    _need(bool(lk), "never locked")
    t0 = max(lk[0][0], 0.0) + settle_s
    vals = [d[4] for d in dec if d[0] >= t0]
    bad = [(round(d[0], 2), d[4]) for d in dec if d[0] >= t0 and not d[4] == 1.0]
    out = {"from_s": round(t0, 2), "decisions": len(vals), "not_one": bad[:5], "n_not_one": len(bad)}
    _need(vals and not bad, f"agree != 1 after the lock: {out}")
    return out


def check_agree_undefined(dec: list, after_s: float = 5.0) -> dict:
    """A9 (noise): no votes with evidence, so agree is undefined (nan: hasAgree false), not 0 and not 1."""
    defined = [(round(d[0], 2), round(d[4], 3)) for d in dec if d[0] >= after_s and not math.isnan(d[4])]
    out = {"defined": len(defined), "first": defined[:5]}
    _need(not defined, f"agree defined on noise: {out}")
    return out


def _scored(cyc, lo, hi):
    return [(round(c[0], 2), c[1]) for c in cyc if lo <= c[0] < hi and not math.isnan(c[1])]


def check_rep_at_least(cyc: list, after_s: float, thr: float, end_s: float = 1e9) -> dict:
    """A1 (>= 0.9 after 8 bars), A10 (stays above 0.5 with 20% of the kicks dropped): every scored cycle starting
    after `after_s` is at least thr."""
    sc = _scored(cyc, after_s, end_s)
    low = [x for x in sc if x[1] < thr]
    out = {"scored": len(sc), "min": round(min((x[1] for x in sc), default=math.nan), 3), "below": low[:5]}
    _need(len(sc) >= 5, f"too few scored cycles: {out}")
    _need(not low, f"repPred below {thr}: {out}")
    return out


def check_rep_back_after_breakdown(cyc: list, stop_s: float, back_s: float, bar_s: float, thr: float = 0.8) -> dict:
    """A3: the memory is kept through the 15 s breakdown and repPred is back above 0.8 within 2 bars of the drums
    returning: every cycle scored in those 2 bars is above thr (there is at least one), and the first count after the
    return (repN) is at least half the last one before the breakdown (the counts themselves survived)."""
    sc = _scored(cyc, back_s, back_s + 2 * bar_s)
    before = [c[2] for c in cyc if c[0] < stop_s and not math.isnan(c[2])]
    after = [c[2] for c in cyc if back_s <= c[0] and not math.isnan(c[1])]
    out = {"scored": sc[:6], "repN_before": before[-1] if before else None, "repN_after": after[0] if after else None}
    _need(sc and all(v > thr for _, v in sc), f"repPred within 2 bars of the return: {out}")
    _need(before and after and after[0] >= 0.5 * before[-1], f"the counts didn't survive the breakdown: {out}")
    return out


RECOVERY_MEAN = 0.15   # A4: the last 10 s's mean repPred (S3 on A4: 0.23; without the novelty reset: 0.01)


def check_rep_drop_and_recovery(cyc: list, change_s: float, bar_s: float, end_s: float) -> dict:
    """A4: repPred drops below 0 within 2 bars of the section change, then recovers: over the last 10 s its mean is at
    least RECOVERY_MEAN (the new section predicted better than its overall hit rate) and 0.5 above the drop. S3
    follows S1's lock, a beat here, and the breakbeat repeats per bar, so beat-cycle bins can't reach A1's level: the
    bar is recovery, not the old level. The variant that keeps the old section's counts (no novelty partial reset)
    stays at 0.01."""
    drop = _scored(cyc, change_s, change_s + 2 * bar_s)
    late = [v for _, v in _scored(cyc, end_s - 10.0, end_s)]
    lo = min((v for _, v in drop), default=math.nan)
    m = float(np.mean(late)) if late else math.nan
    out = {"drop_min": round(lo, 3), "late_mean": round(m, 3), "late_n": len(late)}
    _need(drop and lo < 0.0, f"no drop below 0 at the change: {out}")
    _need(late and m >= RECOVERY_MEAN and m >= lo + 0.5, f"no recovery: {out}")
    return out


def check_no_reset_at_fills(cyc: list, fills_s: list[float], bar_s: float, excuse_lock_change: bool) -> dict:
    """A5: a fill bar (one different bar in 8) doesn't reset S3's counts or fire its novelty partial reset: repN (the
    mean count per bin) doesn't fall by more than a third across a fill (from a bar before it to two after). Where the
    cycle changed length within the family (x2 or x4 either way, within the 4% family tolerance) the exact remap
    rescales repN per bin by the inverse of that factor, so the drop is judged against the rescaled count; a change
    across families is a reset, never excused by the length change alone. With excuse_lock_change, a drop within two
    cycles after S1's lock changed is allowed too (the reset across families that a switch does by design, plan 4.7):
    that is the novelty-only form."""
    bad = []
    for f in fills_s:
        idx = [i for i, c in enumerate(cyc) if f - bar_s <= c[0] < f + 2 * bar_s and not math.isnan(c[2])]
        for i, j in zip(idx, idx[1:]):
            a, b = cyc[i], cyc[j]
            r = b[4] / a[4]
            k = next((k for k in (1.0, 2.0, 4.0, 0.5, 0.25) if abs(r / k - 1.0) <= 0.04), None)
            switched = any(cyc[k_][3] != cyc[max(0, k_ - 1)][3] for k_ in range(max(0, i - 1), j + 1))
            expected = a[2] / k if k else a[2]   # across families nothing excuses the drop but a switch
            if b[2] < expected * (2.0 / 3.0) and not (excuse_lock_change and switched):
                bad.append((round(f, 2), round(a[0], 2), round(a[2], 2), round(b[2], 2), int(b[3])))
    out = {"fills": len(fills_s), "drops (fill, cycle, repN, next repN, switches)": bad[:5]}
    _need(not bad, f"S3 counts fell at a fill: {out}")
    return out


def check_peakiness(peak: list, after_s: float, lo: float) -> dict:
    """Fold peakiness at each cycle start: always in its known range [0, 1 - 1/len] (plan 4.10 L1: a single spike is
    1 - 1/len, a flat pattern 0), and on steady four-on-the-floor (A1) at least `lo` once the fold has built up."""
    vals = [(round(t, 2), v, n) for t, v, n in peak if not math.isnan(v) and n > 0]
    out_of_range = [x for x in vals if not (0.0 <= x[1] <= 1.0 - 1.0 / x[2] + 1e-6)]
    late = [v for t, v, _ in vals if t >= after_s]
    out = {"n": len(vals), "out_of_range": out_of_range[:5], "late_min": round(min(late, default=math.nan), 3)}
    _need(not out_of_range, f"peakiness outside [0, 1 - 1/len]: {out}")
    _need(late and min(late) >= lo, f"peakiness below {lo} on steady material: {out}")
    return out

