#!/usr/bin/env python3
"""Coupled-rhythm plan M1: the ceiling decomposition, labels only (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.13).

Even the human labels predict the next bar's kicks only to repPred ~0.7 (phase 0). How much of the gap is two-bar
patterns folded on one bar, how much is fills, and where in the phrase do the bars that break the pattern fall?

Input: the human kicks and snares of each complete review (blinky-corpus edm/drums_human/, "complete": true), each
class on its own, at the human bar (4 beats of blinky_scoring.adtof_refine.track_grid), as phase 0. No harness, no
firmware. Predictors, each predicting the next bar from past bars only:

  P1  S3's section memory (repetition.Repetition, no forgetting: phase2_study.section_memory without a lock) on
      cycles of 1 bar, phase 0's setting
  P2  the same on cycles of 2 bars: bar n + 1 from bars n - 1, n - 3, ...
  P4  ... of 4 bars: bar n + 1 from bars n - 3, n - 7, ...
  PS  a bar-sequence model: the track's bars clustered online into at most PS_CLUSTERS (4, Dixon 2004's k) stored
      patterns, and a 4 x 4 count table of which stored bar follows which; the next bar is the table's mixture of the
      stored patterns after the last bar's

Scores per predicted bar (the same bars for every predictor): kick F at +-50 ms (T3's one-to-one matching,
confidence_study.pair_index; no offset search: the labels share one clock), repPred (P1, P2, P4: repetition.score on
the bar's counts) and the Brier slot score (plan section 6). A probability pattern is read as predicted hits where it
is a local maximum >= PEAK_MIN, 0.4 (pattern_loss_study.peaks on the probabilities themselves): about as likely as
not, and read the same whichever bar of an every-other-bar hit came first (PEAK_MIN's comment). P1 and P2 also at horizons 1, 2 and 4 bars (plan section 6): bar n + h - 1 from the memory as it stands at
bar n's start. The same for snares.

Phrase position: bar index mod 8 and mod 16, counted from the latest reviewed section marker (every marker is a phrase
boundary in the corpus's format). A bar "breaks" the pattern when P1's prediction of it scores F < 0.5 (T3's fail
mark). Section starts come only from markers with "sections_reviewed": true, read by the corpus's reader
(blinky_scoring.sections, plan 4.20); a track without them is listed as waiting, never scored.

    python tests/tracker/ceiling_study.py [--json out.json]

--harness and --fps are accepted and ignored (tracker-study.yml passes them to every study).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confidence_study as C  # noqa: E402
import repetition as REP  # noqa: E402
from drum_errors_study import reviewed  # noqa: E402
from pattern_loss_study import peaks  # noqa: E402
from run_tracker_eval import CORPUS  # noqa: E402
from blinky_scoring.drum_scoring import DRUM_TOL_SEC, load_drum_labels  # noqa: E402

CYCLES = {"P1": 1, "P2": 2, "P4": 4}     # the section-memory predictors: cycle length in bars
PREDICTORS = ["P1", "P2", "P4", "PS"]
HORIZON_PREDICTORS = ["P1", "P2"]
WARMUP_BARS = 4             # phase 0's (repetition_labels_study.WARMUP_BARS): scoring starts at the 5th active bar
PEAK_MIN = 0.4              # a predicted hit: a local maximum of the hit probability at or above this. Not 0.5: a
                            # bin hit every other bar sits within one count of 0.5 (Jeffreys: 0.5 or 0.5 - 0.5/(n + 1)),
                            # and at 0.5 it was predicted in alternate bars in lockstep with the pattern (F near 0 or
                            # near 1 by which bar came first). At 0.4 it is predicted in every bar from the 5th seen.
BREAK_F = 0.5               # T3's fail mark: a bar P1 predicts below it breaks the pattern
PHRASES = (8, 16)
MIN_BREAKS = 4              # tracks with fewer breaks are reported, not counted (research section 5)
GAIN_MARGIN = 0.05          # D4's margin: P2 or PS beats P1 by more than this F on a track
PS_CLUSTERS = 4             # Dixon 2004's k
PS_SIM_NEW = 0.8            # a bar founds a new stored pattern when its F against every stored one is below this
PS_PRIOR = 0.5              # Jeffreys, per cell of the table row (as S3's per-bin prior)
POOL_MIN_FIT = 0.95         # plan section 6: pooled means leave out tracks whose human grid fits below this


# --- the section-memory predictors (P1, P2, P4) ---------------------------------------------------------------------


class CycleMemory:
    """S3's section memory (repetition.Repetition, t_half None) over cycles of m bars from bar `first` to `last`. As
    phase2_study.SectionMemory with a fixed period (create, then each cycle: the counts before it, then step), so the
    prediction for a cycle is the counts before it. A bar's slot is its position in its cycle; its bins are that slot's
    share of the cycle's bins (n_bins(m bars) is a multiple of 4, so of m). The memory at bar n's start is the counts
    after every cycle that ended by then: the counts before n's own cycle."""

    def __init__(self, times: np.ndarray, origin: float, bar_s: float, first: int, last: int, m: int):
        self.origin, self.bar_s, self.first, self.m = origin, bar_s, first, m
        self.nb = REP.n_bins(m * bar_s)
        self.k = self.nb // m                       # bins per bar
        rep = REP.Repetition(self.nb, m * bar_s, None)
        self.alpha, self.beta, self.hits = [], [], []
        for c in range((last - first) // m + 1):
            start = origin + (first + c * m) * bar_s
            self.alpha.append(rep.alpha.copy())
            self.beta.append(rep.beta.copy())
            h = REP.cycle_hits(np.asarray(times, float), start, m * bar_s, self.nb)
            self.hits.append(h)
            rep.step(h)

    def _slot(self, n: int) -> slice:
        j = (n - self.first) % self.m
        return slice(j * self.k, (j + 1) * self.k)

    def counts(self, at: int, target: int) -> tuple[np.ndarray, np.ndarray]:
        """The counts for bar `target`'s slot in the memory as it stands at bar `at`'s start."""
        c = (at - self.first) // self.m
        return self.alpha[c][self._slot(target)], self.beta[c][self._slot(target)]

    def p(self, n: int, h: int = 1) -> np.ndarray:
        """The hit probability per bin of bar n + h - 1, predicted at bar n's start."""
        a, b = self.counts(n, n + h - 1)
        return (a + REP.PRIOR) / (a + b + 2 * REP.PRIOR)

    def bar_hits(self, n: int) -> np.ndarray:
        return self.hits[(n - self.first) // self.m][self._slot(n)]

    def rep_pred(self, n: int) -> float:
        """repPred of bar n under the counts before it (repetition.score; nan with no counts or no hits): for m = 1
        exactly what Repetition.step scores."""
        a, b = self.counts(n, n)
        hits = self.bar_hits(n)
        if a.sum() + b.sum() == 0 or not hits.any():
            return float("nan")
        return REP.score(a, b, hits)[0]


# --- PS: the bar-sequence model -----------------------------------------------------------------------------------


def bin_f(hits: np.ndarray, pred: np.ndarray) -> float:
    """F between two bin sets (bool masks of one length) with +-1 bin inside the bar (not circular: its first and last
    bins are a bar apart; 2026-12-07), one-to-one; 1 when both are empty."""
    hb, pb = list(np.flatnonzero(hits)), set(int(x) for x in np.flatnonzero(pred))
    if not hb and not pb:
        return 1.0
    n, used, m = len(hits), set(), 0
    for b in hb:
        for d in (0, -1, 1):
            q = b + d
            if 0 <= q < n and q in pb and q not in used:
                used.add(q)
                m += 1
                break
    return 2 * m / (len(hb) + len(pb))


PS_OUTLIERS = PS_CLUSTERS   # outlier bars held (DenStream's outlier buffer, Cao et al. 2006): K, so any sequence of up
                            # to K distinct bars founds them all
PS_ADMIT = True             # found only what was seen twice (False: any outlier founds while there is room; before
                            # 2026-12-07, kept as a mutant)
PS_EVICT = True             # with every slot full, a pattern seen twice replaces the one matched least recently
                            # (False: never)
PS_STALE = 32               # ... only if that one has gone unmatched at least this many learned bars (until then the
                            # pattern seen twice stays held): 32, a 16 s memory on beat cycles at 120 BPM (the cycle
                            # choice's tau); set on synthetic alternations with false events and a section change


def _segment_snap_dest(hits: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """S3's snap (repetition.snap) inside the bar, padded with a bin never hit and never expecting a hit on each side so
    nothing moves across the bar's ends; with each raw hit's destination (repetition.snap_dest_from)."""
    hp, qp = np.r_[False, hits, False], np.r_[0.0, p, 0.0]
    out, dest = REP.snap_dest_from(hp, REP.snap(hp, qp), qp)
    return out[1:-1], np.where(dest[1:-1] >= 0, dest[1:-1] - 1, -1)


class BarSequence:
    """The track's bars clustered online into at most PS_CLUSTERS stored patterns (Dixon 2004 clusters bar patterns
    with k = 4; here online, one pass), each a Beta count per bin as S3's (with S3's snap inside the bar), and a count
    table of which stored bar follows which. A bar joins the stored pattern it matches best (bin_f against the
    pattern's predicted bins) at PS_SIM_NEW or more. Below that against every stored pattern it is an outlier
    (revised 2026-12-07, after DenStream's outlier micro-clusters and fading weights, Cao, Ester, Qian & Zhou, SDM
    2006): it founds a pattern only when it matches one of the last PS_OUTLIERS outliers at PS_SIM_NEW (the pattern
    seen twice), in a free slot or replacing the stored pattern matched least recently once that one has gone PS_STALE
    learned bars unmatched (learned bars since its last match, saturating at 255; ties to the lower index; its table
    row and column cleared; DenStream deletes a micro-cluster whose faded weight falls below a floor; by faded weight a
    new pattern, whose weight is always the lowest, starved). A lone outlier is held and the bar joins
    its nearest stored pattern (none: not learned, the chain broken) without counting as a match.
    Until 2026-12-07 any outlier founded a pattern while there was room, so noise filled the slots in the first bars
    and none was ever replaced. keep (the kick gate's verdicts, plan 4.25): the assignment and the outliers read the
    kept hits; a dropped hit still takes part in the snap and is learned as a miss. The prediction after a bar of
    pattern i is sum_j w_j p_j, w the table's row i with a PS_PRIOR per cell over the patterns stored so far. S3's
    silence clock (Repetition.silence: 2 s without hits freezes, 30 s more resets) governs learning, as for P1."""

    def __init__(self, nb: int, bar_s: float, k: int = PS_CLUSTERS, sim_new: float = PS_SIM_NEW):
        self.nb, self.bar_s, self.kmax, self.sim_new = nb, bar_s, k, sim_new
        self.clock = REP.Repetition(nb, bar_s, None)    # only its silence clock is used
        self.reset()

    def reset(self) -> None:
        self.alpha: list[np.ndarray] = []
        self.beta: list[np.ndarray] = []
        self.table = np.zeros((self.kmax, self.kmax))
        self.prev: int | None = None
        self.age: list[int] = []                 # learned bars since each stored pattern last matched (saturating)
        self.buf: list[np.ndarray] = []          # the held outliers' kept hits, oldest first

    def protos(self) -> list[np.ndarray]:
        return [(a + REP.PRIOR) / (a + b + 2 * REP.PRIOR) for a, b in zip(self.alpha, self.beta)]

    def next_probs(self) -> np.ndarray | None:
        """P(next stored pattern | the last bar's), over the patterns stored so far; None before any bar."""
        if self.prev is None:
            return None
        K = len(self.alpha)
        row = self.table[self.prev, :K]
        return (row + PS_PRIOR) / (row.sum() + PS_PRIOR * K)

    def predict(self) -> np.ndarray | None:
        w = self.next_probs()
        if w is None:
            return None
        return np.sum([wj * pj for wj, pj in zip(w, self.protos())], axis=0)

    def nearest(self, kept: np.ndarray) -> tuple[int | None, float]:
        """The stored pattern the bar's kept hits match best (first maximum), and that F."""
        ps = self.protos()
        if not ps:
            return None, 0.0
        sims = [bin_f(kept, np.isin(np.arange(self.nb), peaks(p, PEAK_MIN))) for p in ps]
        best = int(np.argmax(sims))
        return best, sims[best]

    def _found(self, o: int) -> int:
        mask = self.buf.pop(o)
        if len(self.alpha) < self.kmax:
            j = len(self.alpha)
            self.alpha.append(np.zeros(self.nb))
            self.beta.append(np.zeros(self.nb))
            self.age.append(0)
        else:
            j = int(np.argmax(self.age))          # first maximum: ties to the lower index
            self.table[j, :] = 0.0
            self.table[:, j] = 0.0
            if self.prev == j:
                self.prev = None
        self.alpha[j] = mask.astype(float)
        self.beta[j] = (~mask).astype(float)
        self.age[j] = 0
        return j

    def learn(self, hits: np.ndarray, keep: np.ndarray | None = None) -> int | None:
        q = self.clock.silence(bool(hits.any()), self.bar_s)
        if q == "reset":
            self.reset()
        if q:
            return None
        hits = np.asarray(hits, bool)
        kept = hits if keep is None else hits & np.asarray(keep, bool)
        best, f = self.nearest(kept)
        j = best
        matched = best is not None and f >= self.sim_new
        if not matched:
            o = next((b for b, m in enumerate(self.buf) if bin_f(kept, m) >= self.sim_new), None)
            if not PS_ADMIT and len(self.alpha) < self.kmax:   # the mutant: found at once while there is room
                self.alpha.append(np.zeros(self.nb))
                self.beta.append(np.zeros(self.nb))
                self.age.append(0)
                j, o, matched = len(self.alpha) - 1, -1, True
            elif not PS_ADMIT:
                o = None
            room = len(self.alpha) < self.kmax or (PS_EVICT and max(self.age) >= PS_STALE)
            if o is not None and o >= 0 and room:
                j = self._found(o)
                matched = True
            elif o is None or o >= 0:
                if PS_ADMIT:
                    self.buf.append(kept.copy())
                    if len(self.buf) > PS_OUTLIERS:
                        self.buf.pop(0)
                else:
                    self.buf = []
                if best is None:
                    self.prev = None
                    return None
        h, dest = _segment_snap_dest(hits, self.protos()[j])
        if keep is not None:
            k = np.zeros(self.nb, bool)
            for b in np.flatnonzero(hits):
                k[dest[b]] = bool(kept[b])
            h = h & k
        self.alpha[j] = self.alpha[j] + h
        self.beta[j] = self.beta[j] + ~h
        self.age = [min(a + 1, 255) for a in self.age]
        if matched:
            self.age[j] = 0
        if self.prev is not None:
            self.table[self.prev, j] += 1
        self.prev = j
        return j


def ps_step(model: BarSequence, hits: np.ndarray) -> np.ndarray | None:
    """One bar: the prediction made before it, then learn it."""
    p = model.predict()
    model.learn(hits)
    return p


def ps_predictions(times: np.ndarray, origin: float, bar_s: float, first: int, last: int) -> dict[int, np.ndarray]:
    """PS's prediction of every bar first..last (bins of n_bins(bar_s), P1's grid); bars it can't predict are absent."""
    nb = REP.n_bins(bar_s)
    model, out = BarSequence(nb, bar_s), {}
    for n in range(first, last + 1):
        p = ps_step(model, REP.cycle_hits(np.asarray(times, float), origin + n * bar_s, bar_s, nb))
        if p is not None:
            out[n] = p
    return out


# --- scoring ------------------------------------------------------------------------------------------------------


def bar_of(t, origin: float, bar_s: float) -> np.ndarray:
    """The bar each time is collected in: P1's collection window (repetition.cycle_hits: from half a bin before the
    bar's start to half a bin before its end), for every predictor."""
    half = bar_s / REP.n_bins(bar_s) / 2
    return np.floor((np.asarray(t, float) - origin + half) / bar_s).astype(int)


def first_last(times: np.ndarray, origin: float, bar_s: float, end: float) -> tuple[int, int]:
    """Phase 0's range (repetition_labels_study.run_class): from the bar of the class's first hit to the bar of end."""
    return int(math.floor((min(times) - origin) / bar_s)), int(math.floor((end - origin) / bar_s))


def scored_bars(times: np.ndarray, origin: float, bar_s: float, first: int, last: int) -> list[int]:
    """The bars every predictor is scored on: from phase 0's warm-up on (the bar where more than WARMUP_BARS bars with
    hits have been seen, counting it; never before first + 4, so P4 has seen a whole cycle), each bar that holds a hit
    or is a one-bar drop-out (no hit, with hits in the bars either side: everything predicted there is missed). Longer
    gaps are breakdowns and the bars after the music ends are not music: neither is scored (the window rule of D4,
    S3's freeze)."""
    has = np.zeros(last - first + 1, bool)
    b = bar_of(times, origin, bar_s) - first
    has[b[(b >= 0) & (b < len(has))]] = True
    out, active = [], 0
    for i in range(len(has)):
        active += int(has[i])
        drop_out = 0 < i < len(has) - 1 and has[i - 1] and has[i + 1]
        if active > WARMUP_BARS and i >= 4 and (has[i] or drop_out):
            out.append(first + i)
    return out


def predicted_times(n: int, p: np.ndarray, origin: float, bar_s: float) -> np.ndarray:
    return origin + n * bar_s + peaks(p, PEAK_MIN) / len(p) * bar_s


def bar_f(pred: dict[int, np.ndarray], times: np.ndarray, origin: float, bar_s: float, bars: list[int],
          tol: float = DRUM_TOL_SEC) -> dict[int, float]:
    """F per bar. Predictions (times per predicted bar) and the hits in those bars are matched once, globally, one to
    one, closest first (confidence_study.pair_index, T3's rule), so a hit just across a bar line still meets its
    prediction. A pair counts in its prediction's bar, an unmatched prediction in its own, an unmatched hit in the bar
    that collects it. A scored bar without a prediction scores F 0 if it holds hits (nan if it holds none)."""
    bars_set = set(bars)
    t = np.sort(np.asarray(times, float))
    tb = bar_of(t, origin, bar_s)
    hits = t[np.isin(tb, list(bars_set))]
    hb = bar_of(hits, origin, bar_s)
    pt, pbar = [], []
    for n in bars:
        for x in pred.get(n, np.zeros(0)):
            pt.append(x)
            pbar.append(n)
    order = np.argsort(pt, kind="mergesort")
    pt, pbar = np.asarray(pt, float)[order], np.asarray(pbar, int)[order]
    m = {n: 0 for n in bars}
    u = {n: 0 for n in bars}
    pm, hm = np.zeros(len(pt), bool), np.zeros(len(hits), bool)
    for i, j in C.pair_index(hits, pt, tol):
        pm[j] = hm[i] = True
        m[int(pbar[j])] += 1
    for j in np.flatnonzero(~pm):
        u[int(pbar[j])] += 1
    for i in np.flatnonzero(~hm):
        u[int(hb[i])] += 1
    return {n: (2 * m[n] / (2 * m[n] + u[n]) if m[n] + u[n] else float("nan")) for n in bars}


def predictions(times: np.ndarray, origin: float, bar_s: float, first: int, last: int,
                cycles: dict[str, int] | None = None) -> tuple[dict[str, dict[int, np.ndarray]], dict[str, CycleMemory]]:
    """Every predictor's hit probabilities per bar (horizon 1): {name: {bar: p}}, and the cycle memories."""
    cycles = CYCLES if cycles is None else cycles
    mem = {name: CycleMemory(times, origin, bar_s, first, last, m) for name, m in cycles.items()}
    out = {name: {n: mem[name].p(n) for n in range(first, last + 1)} for name in cycles}
    out["PS"] = ps_predictions(times, origin, bar_s, first, last)
    return out, mem


def score_class(times: np.ndarray, origin: float, bar_s: float, end: float, cycles: dict[str, int] | None = None,
                tol: float = DRUM_TOL_SEC) -> dict:
    """M1 on one class of one track. Returns per predictor the mean F, repPred and Brier over the scored bars, the F
    per bar, the horizons for P1 and P2, and P1's breaks (bars with F < BREAK_F)."""
    times = np.sort(np.asarray(times, float))
    first, last = first_last(times, origin, bar_s, end)
    bars = scored_bars(times, origin, bar_s, first, last)
    probs, mem = predictions(times, origin, bar_s, first, last, cycles)
    out: dict = {"first": first, "last": last, "bars_scored": len(bars)}
    for name in [p for p in PREDICTORS if p in probs]:
        pr = probs[name]
        f = bar_f({n: predicted_times(n, pr[n], origin, bar_s) for n in bars if n in pr}, times, origin, bar_s, bars,
                  tol)
        fv = np.array([f[n] for n in bars], float)
        rec = {"f": float(np.nanmean(fv)) if np.isfinite(fv).any() else None, "f_bar": f}
        if name in mem:
            rp = np.array([mem[name].rep_pred(n) for n in bars], float)
            rec["rep"] = float(np.nanmean(rp)) if np.isfinite(rp).any() else None
        have = [n for n in bars if n in pr]
        if have:
            b = C.brier([pr[n] for n in have], [(origin + n * bar_s, bar_s) for n in have], times)
            rec["brier"], rec["brier_base"] = b["brier"], b["base"]
        out[name] = rec
    # Horizons (plan section 6): bar T from the memory at bar T - h + 1, on the bars every horizon reaches from a
    # warmed memory (T - 3 at or after the first scored bar).
    hz_bars = [n for n in bars if bars and n - (max(C.HORIZONS) - 1) >= bars[0]]
    out["horizon_bars"] = len(hz_bars)
    for name in HORIZON_PREDICTORS:
        if name not in mem:
            continue
        hz = {}
        for h in C.HORIZONS:
            f = bar_f({T: predicted_times(T, mem[name].p(T - h + 1, h), origin, bar_s) for T in hz_bars}, times,
                      origin, bar_s, hz_bars, tol)
            v = np.array([f[T] for T in hz_bars], float)
            hz[h] = float(np.nanmean(v)) if np.isfinite(v).any() else None
        out[name]["horizons"] = hz
    out["breaks"] = [n for n in bars if out["P1"]["f_bar"][n] < BREAK_F]
    return out


# --- phrase position (waits for reviewed section markers) -------------------------------------------------------


def read_sections(path: Path) -> tuple[bool, list[float]]:
    """(reviewed, marker times) from a human label file, through the corpus's reader
    (blinky_scoring.sections.reviewed_starts, plan 4.20): markers count only with "sections_reviewed": true, typed or
    not; seeds are never read. A file that isn't the label checks' shape raises."""
    from blinky_scoring.sections import reviewed_starts  # newer than the corpus pin: only the studies need it
    got = reviewed_starts(json.loads(Path(path).read_text()), Path(path).name)
    return (False, []) if got is None else (True, [s.time for s in got])


def phrase_origin(origin: float, beat_s: float, first_marker: float) -> float:
    """The bar grid re-phased to start on the first marker's beat: markers sit on bar lines (the reviewer snaps them to
    its fitted grid's bars), and track_grid's origin is on a beat, not necessarily the same downbeat."""
    return origin + (int(round((first_marker - origin) / beat_s)) % 4) * beat_s


def marker_bars(markers: list[float], origin: float, bar_s: float) -> tuple[list[int], list[float]]:
    """Each marker's bar (the nearest bar line) and its distance from that line in bars (reported: a marker far off a
    bar line means the grid and the marker disagree)."""
    idx = [int(round((t - origin) / bar_s)) for t in markers]
    off = [abs((t - origin) / bar_s - i) for t, i in zip(markers, idx)]
    return idx, off


def phrase_anchor(n: int, anchors: list[int]) -> int | None:
    """The latest marker bar at or before bar n (the count restarts at every marker), None before the first."""
    a = [m for m in anchors if m <= n]
    return max(a) if a else None


def phrase_position(n: int, anchor: int, mod: int) -> int:
    """0-based: the marker's bar is position 0, the last bar of an 8-bar phrase position 7."""
    return (n - anchor) % mod


def phrase_histogram(break_bars: list[int], scored: list[int], anchors: list[int], mod: int) -> dict:
    """Breaks and scored bars per phrase position (bars before the first marker are not counted)."""
    br, sc = np.zeros(mod, int), np.zeros(mod, int)
    for n in scored:
        a = phrase_anchor(n, anchors)
        if a is None:
            continue
        pos = phrase_position(n, a, mod)
        sc[pos] += 1
        if n in break_bars:
            br[pos] += 1
    total = int(br.sum())
    share = (br / total).tolist() if total else [float("nan")] * mod
    return {"breaks": br.tolist(), "scored": sc.tolist(), "share": share, "total": total,
            "last_share": share[mod - 1], "met": bool(total >= MIN_BREAKS and share[mod - 1] >= 2.0 / mod),
            "counted": bool(total >= MIN_BREAKS)}


def phrase_part(times: np.ndarray, origin: float, beat_s: float, end: float, markers: list[float]) -> dict:
    """P1's breaks on bars phased at the first marker, and their phrase positions mod 8 and 16."""
    bar_s = 4 * beat_s
    o = phrase_origin(origin, beat_s, markers[0])
    r = score_class(times, o, bar_s, end, cycles={"P1": 1})
    anchors, off = marker_bars(markers, o, bar_s)
    scored = sorted(r["P1"]["f_bar"])
    return {"breaks": r["breaks"], "markers": len(markers), "markers_off_bar": int(sum(x > 0.125 for x in off)),
            **{f"mod{m}": phrase_histogram(r["breaks"], scored, anchors, m) for m in PHRASES}}


# --- the study ------------------------------------------------------------------------------------------------------


def study_track(stem: str) -> dict:
    from blinky_scoring import adtof_refine as R  # newer than the corpus pin: only the studies need it
    path = CORPUS / "drums_human" / f"{stem}.drums.json"
    labels = load_drum_labels(path, CORPUS / f"{stem}.onsets_consensus.json")
    kicks, snares = np.asarray(labels.kicks, float), np.asarray(labels.snares, float)
    end = float(max(kicks.max() if len(kicks) else 0, snares.max() if len(snares) else 0)) + 1.0
    g = R.track_grid(kicks, snares, end)
    beat_s, origin = g["beat_s"], g["origin_s"]
    reviewed_sections, markers = read_sections(path)
    out = {"track": stem, "bpm": g["bpm"], "grid_fit_12ms": g["fit_within_12ms"], "bar_s": round(4 * beat_s, 4),
           "kicks": int(len(kicks)), "snares": int(len(snares)),
           "sections": "reviewed" if reviewed_sections and markers else "waiting"}
    for cls, times in (("kick", kicks), ("snare", snares)):
        if len(times) < 8:
            out[cls] = None
            continue
        r = score_class(times, origin, 4 * beat_s, end)
        for name in PREDICTORS:
            r[name].pop("f_bar")
        if out["sections"] == "reviewed":
            r["phrase"] = phrase_part(times, origin, beat_s, end, markers)
        out[cls] = r
    return out


def f3(v) -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.3f}" if isinstance(v, float) else str(v)


def gains(r: dict) -> tuple[float | None, float | None]:
    if not r or r["P1"]["f"] is None:
        return None, None
    return (None if r["P2"]["f"] is None else r["P2"]["f"] - r["P1"]["f"],
            None if r["PS"]["f"] is None else r["PS"]["f"] - r["P1"]["f"])


def report(rows: list[dict]) -> str:
    L = ["## M1: the ceiling decomposition (labels only)", "",
         f"{len(rows)} complete reviews. Each class on its own at the human bar; every predictor scored on the same "
         f"bars (after {WARMUP_BARS} active bars). F: +-50 ms one to one, no offset search; a predicted hit is a local "
         f"maximum of the hit probability >= {PEAK_MIN}. repPred: S3's score (P1 is phase 0's no-forgetting value).", ""]
    for cls in ("kick", "snare"):
        L += [f"### {cls.capitalize()}s", "",
              "| track | grid fit | bars | F P1 | F P2 | F P4 | F PS | P2 - P1 | PS - P1 | repPred P1 | P2 | P4 | "
              "Brier P1 | P2 | PS | base |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            c = r[cls]
            if not c:
                L.append(f"| {r['track']} | {r['grid_fit_12ms']:.2f} | too few {cls}s |" + " |" * 13)
                continue
            g2, gs = gains(c)
            L.append(f"| {r['track']} | {r['grid_fit_12ms']:.2f} | {c['bars_scored']} | "
                     + " | ".join(f3(c[p]["f"]) for p in PREDICTORS) + f" | {f3(g2)} | {f3(gs)} | "
                     + " | ".join(f3(c[p].get("rep")) for p in ("P1", "P2", "P4")) + " | "
                     + " | ".join(f3(c[p].get("brier")) for p in ("P1", "P2", "PS")) + f" | {f3(c['P1'].get('brier_base'))} |")
        pool = [r for r in rows if r[cls] and r["grid_fit_12ms"] >= POOL_MIN_FIT]

        def mean(key, sub, rs):
            v = [r[cls][key][sub] for r in rs if r[cls] and r[cls][key].get(sub) is not None]
            return float(np.mean(v)) if v else None
        for label, rs in (("**mean**", pool), ("mean, all tracks", [r for r in rows if r[cls]])):
            L.append(f"| {label} | | | " + " | ".join(f3(mean(p, "f", rs)) for p in PREDICTORS) + " | | | "
                     + " | ".join(f3(mean(p, "rep", rs)) for p in ("P1", "P2", "P4")) + " | | | | |")
        L += ["", f"Horizons ({cls}s): F of bar n + h - 1 from the memory at bar n's start, on the bars every horizon "
              "reaches.", "", "| track | P1 h1 | h2 | h4 | P2 h1 | h2 | h4 |", "|---|---|---|---|---|---|---|"]
        for r in rows:
            c = r[cls]
            if c:
                L.append(f"| {r['track']} | " + " | ".join(f3(c[p]["horizons"][h]) for p in HORIZON_PREDICTORS
                                                          for h in C.HORIZONS) + " |")
        win2 = [r["track"] for r in rows if r[cls] and (gains(r[cls])[0] or -1) > GAIN_MARGIN]
        wins = [r["track"] for r in rows if r[cls] and (gains(r[cls])[1] or -1) > GAIN_MARGIN]
        L += ["", f"P2 beats P1 by more than {GAIN_MARGIN} F ({cls}s): " + (", ".join(win2) or "no track") + ".",
              f"PS beats P1 by more than {GAIN_MARGIN} F ({cls}s): " + (", ".join(wins) or "no track") + ".", ""]
    waiting = [r["track"] for r in rows if r["sections"] != "reviewed"]
    done = [r for r in rows if r["sections"] == "reviewed"]
    L += ["### Phrase position (P1's breaks, F < 0.5)", ""]
    if not done:
        L.append("Waiting: no track has reviewed section markers (\"sections_reviewed\": true). Nothing is scored.")
    else:
        L += ["| track | class | breaks | markers off a bar line | share at bar 8 (mod 8) | met | share at bar 16 "
              "(mod 16) | met |", "|---|---|---|---|---|---|---|---|"]
        for r in done:
            for cls in ("kick", "snare"):
                ph = r[cls] and r[cls].get("phrase")
                if ph:
                    v = {m: (ph[f"mod{m}"]["met"] if ph[f"mod{m}"]["counted"] else "not counted") for m in PHRASES}
                    L.append(f"| {r['track']} | {cls} | {len(ph['breaks'])} | {ph['markers_off_bar']} | "
                             f"{f3(ph['mod8']['last_share'])} | {v[8]} | {f3(ph['mod16']['last_share'])} | {v[16]} |")
    L += ["", "Waiting for reviewed section markers: " + (", ".join(waiting) or "none") + "."]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness")
    ap.add_argument("--fps")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    rows = [study_track(s) for s in reviewed()]
    text = report(rows)
    print(text)
    if a.json:
        a.json.write_text(json.dumps({"tracks": rows}, indent=1, default=float))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
