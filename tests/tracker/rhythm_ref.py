"""Reference implementations of the coupled-rhythm signals (docs/COUPLED_RHYTHM_PLAN_2026_12.md section 4).

Python, offline, reported only. Each is what a firmware port must match (L3 parity, phase 3):

  pick_events      4.4  un-biased Böck online picker on the bass flux (kick events) or a high band
  same_family      R5   periods related by x1, x2 or x4 (within +-4%) agree; x3 and x3/2 do not
  Supervisor       4.5  S1: a lock under the memoryless decision, switches only on held disagreement, at cycle
                        boundaries; re-opened when repetition collapses or the votes disagree
  ioi_period       4.6  the event period: mode of consecutive inter-event intervals over a window
  agreement        4.6  S2: share of votes with evidence in the lock's family
  Synchrony        4.8  S5: Large & Jones synchrony of events against predicted kick positions, capped, plus
                        the running mean signed timing error (dPhaseMs)
  peakiness        4.10 1 - mean of the normalized PLP pattern

Times are seconds on the audio clock; periods are spectral frames (62.5 per second) unless named _s.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

FPS = 62.5
FAMILY = (1.0, 2.0, 4.0)
FAMILY_TOL = 0.04

# --- 4.4 un-biased event picker -----------------------------------------------------------------------

PRE_MAX = 2   # frames looked back for the maximum (30 ms)
PRE_AVG = 6   # frames averaged for the threshold (100 ms)
MIN_GAP = 3   # frames between events (50 ms)


def pick_events(x: np.ndarray, delta: float, pre_max: int = PRE_MAX, pre_avg: int = PRE_AVG,
                min_gap: int = MIN_GAP) -> np.ndarray:
    """Frame indices where x is the maximum of the last pre_max+1 frames, at least delta above their
    pre_avg+1-frame mean, and min_gap frames after the previous event. Causal: frame n uses n and earlier."""
    x = np.asarray(x, float)
    out, last = [], -10 ** 9
    for n in range(len(x)):
        a, b = max(0, n - pre_max), max(0, n - pre_avg)
        if x[n] < x[a:n + 1].max():
            continue
        if x[n] < x[b:n + 1].mean() + delta:
            continue
        if n - last < min_gap:
            continue
        out.append(n)
        last = n
    return np.asarray(out, int)


# --- R5 period families -------------------------------------------------------------------------------


def family_ratio(a: float, b: float, tol: float = FAMILY_TOL) -> float | None:
    """The family multiple (1, 2 or 4) relating two periods, or None if they are not in one family."""
    if not (a > 0 and b > 0):
        return None
    r = max(a, b) / min(a, b)
    for m in FAMILY:
        if abs(r / m - 1.0) <= tol:
            return m
    return None


def same_family(a: float, b: float, tol: float = FAMILY_TOL) -> bool:
    return family_ratio(a, b, tol) is not None


# --- 4.5 S1 period supervisor -------------------------------------------------------------------------


@dataclass
class Supervisor:
    t_switch: float = 4.5
    t_support: float = 8.0
    L: float | None = None
    challenger: float | None = None
    ch_since: float = 0.0
    vote_challenger: float | None = None
    vote_since: float = 0.0
    pending: float | None = None
    switches: int = 0
    history: deque = field(default_factory=deque)   # (t, agrees with L)

    def decide(self, t: float, g: float | None, reopen: bool = False, vote: float | None = None,
               evidence: bool = True) -> float | None:
        """One decision. g: today's period (None = no candidate). reopen: repetition collapsed with events
        present (halves T_switch). vote: the agreement majority's period, if any (the stably-wrong rule).
        evidence: kick events in the last 2 s. A decision without evidence (a silent ACF window) neither
        tracks nor counts toward a challenger: the lock holds through breakdowns (phase 2, A3)."""
        if g is None or not g > 0:
            return self.L
        if self.L is not None and not evidence:
            self.challenger = self.vote_challenger = None
            return self.L
        if self.L is None:
            self.L = g
            return self.L
        need = self.t_switch / 2 if reopen else self.t_switch
        m = family_ratio(g, self.L)
        self.history.append((t, m is not None))
        while self.history and self.history[0][0] < t - self.t_support:
            self.history.popleft()
        if m is not None:
            if m == 1.0:
                self.L = g                      # track the tempo within the family
            self.challenger = None
        else:
            if self.challenger is None or not same_family(g, self.challenger):
                self.challenger, self.ch_since = g, t
            else:
                self.challenger = g
            if t - self.ch_since >= need:
                self.pending = self.challenger
        if vote is not None and vote > 0 and not same_family(vote, self.L):
            if self.vote_challenger is None or not same_family(vote, self.vote_challenger):
                self.vote_challenger, self.vote_since = vote, t
            else:
                self.vote_challenger = vote
            if t - self.vote_since >= need and self.pending is None:
                self.pending = self.vote_challenger
        else:
            self.vote_challenger = None
        return self.L

    def boundary(self) -> bool:
        """A cycle boundary: apply a pending switch. Returns True if the lock changed family."""
        if self.pending is None:
            return False
        self.L, self.pending = self.pending, None
        self.challenger = self.vote_challenger = None
        self.switches += 1
        return True

    def lock_support(self) -> float:
        if not self.history:
            return float("nan")
        return sum(1 for _, a in self.history if a) / len(self.history)


# --- 4.6 S2 agreement ---------------------------------------------------------------------------------

IOI_WINDOW_S = 8.0
IOI_BIN_S = 0.016
IOI_MIN_S, IOI_MAX_S = 0.10, 1.024     # 58 bins of 16 ms
IOI_MIN_COUNT = 4


def ioi_period(event_t: np.ndarray, t: float, window: float = IOI_WINDOW_S) -> float | None:
    """The event period (s) at time t: the mode of consecutive inter-event intervals in (t - window, t],
    refined by the mean of the intervals in the modal bin. None with fewer than IOI_MIN_COUNT intervals."""
    e = np.asarray(event_t, float)
    e = e[(e > t - window) & (e <= t)]
    if len(e) < IOI_MIN_COUNT + 1:
        return None
    d = np.diff(e)
    d = d[(d >= IOI_MIN_S) & (d < IOI_MAX_S)]
    if len(d) < IOI_MIN_COUNT:
        return None
    bins = ((d - IOI_MIN_S) / IOI_BIN_S).astype(int)
    counts = np.bincount(bins)
    top = int(np.argmax(counts))
    return float(d[bins == top].mean())


def agreement(L: float | None, votes: list[float | None]) -> float:
    """Share of votes with evidence (not None) in L's family; nan when there is no lock or no evidence."""
    v = [x for x in votes if x is not None and x > 0]
    if L is None or not v:
        return float("nan")
    return sum(same_family(x, L) for x in v) / len(v)


def majority(votes: list[float | None]) -> float | None:
    """The period of the largest family among the votes (ties: the first), if it holds more than half."""
    v = [x for x in votes if x is not None and x > 0]
    if not v:
        return None
    best, size = None, 0
    for x in v:
        n = sum(same_family(x, y) for y in v)
        if n > size:
            best, size = x, n
    return best if size * 2 > len(v) else None


# --- 4.8 S5 synchrony ---------------------------------------------------------------------------------

SYNC_ETA = 0.2
SYNC_CAP = 0.95
SYNC_CLAMP_S = 0.100


@dataclass
class Synchrony:
    eta: float = SYNC_ETA
    s: float = 0.0
    d_ms: float = 0.0
    n: int = 0

    def update(self, delta_s: float) -> None:
        """One event, delta_s = event - nearest predicted kick position (s)."""
        u = max(-1.0, min(1.0, delta_s / SYNC_CLAMP_S))
        self.s = min(SYNC_CAP, self.s - self.eta * (self.s - math.cos(math.pi * u)))
        if abs(delta_s) <= SYNC_CLAMP_S:
            self.d_ms += self.eta * (delta_s * 1000.0 - self.d_ms)
        self.n += 1


def nearest_offset(e: float, positions: np.ndarray) -> float | None:
    if len(positions) == 0:
        return None
    i = int(np.argmin(abs(positions - e)))
    return float(e - positions[i])


# --- 4.10 fold peakiness ------------------------------------------------------------------------------


def peakiness(pattern: np.ndarray) -> float:
    """(max - mean) / max: 1 - mean for the tracker's min-max normalized pattern; 0 for a flat one."""
    p = np.asarray(pattern, float)
    if not len(p):
        return float("nan")
    top = float(p.max())
    return 0.0 if top <= 0 or float(p.min()) == top else float((top - p.mean()) / top)
