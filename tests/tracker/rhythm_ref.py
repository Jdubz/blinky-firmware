"""Reference implementations of the coupled-rhythm signals (docs/COUPLED_RHYTHM_PLAN_2026_12.md section 4).

Python, offline, reported only. Each is what a firmware port must match (L3 parity, phase 3):

  pick_events      4.4  un-biased Böck online picker on the bass flux (kick events) or a high band
  same_family      R5   periods related by x1, x2 or x4 (within +-4%) agree; x3 and x3/2 do not
  Supervisor       4.5  S1: a lock under the memoryless decision, switches only on held disagreement, at cycle
                        boundaries; re-opened when repetition collapses or the votes disagree
  ioi_period       4.6  the event period: mode of consecutive inter-event intervals over a window (seconds);
  ioi_period_frames     the same on integer frames, the newest EVENT_RING events (what S2 votes with)
  best_beat_lag    4.6  an ACF source's vote: the lag in 20-80 frames where its normalized autocorrelation peaks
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


KICK_PEAK_WEIGHT, KICK_PEAK_TAU = 0.4, 4.0 * 62.5   # RhythmSignals.h: the share of the recent peak; 4 s in frames


def peak_delta(x: np.ndarray, floor: float) -> np.ndarray:
    """The kick picker's delta per frame: KICK_PEAK_WEIGHT times the largest value before the frame, each aged by exp(-age / tau)
    from the frame after it (OnsetPeakLevel.h: delta[t] = weight * v[t-1]), at least floor. Written as that maximum, not as the chip's recursion."""
    x = np.asarray(x, float)
    n, tau = np.arange(len(x)), KICK_PEAK_TAU
    logs = np.where(x > 0, np.log(np.maximum(x, 1e-300)), -np.inf) + n / tau
    best = np.concatenate([[-np.inf], np.maximum.accumulate(logs)[:-1]]) if len(x) else logs
    return np.maximum(floor, KICK_PEAK_WEIGHT * np.exp(best - (n - 1) / tau))


def pick_events(x: np.ndarray, delta, pre_max: int = PRE_MAX, pre_avg: int = PRE_AVG,
                min_gap: int = MIN_GAP) -> np.ndarray:
    """Frame indices where x is the maximum of the last pre_max+1 frames, at least delta above their
    pre_avg+1-frame mean, and min_gap frames after the previous event. Causal: frame n uses n and earlier.
    delta: one value, or one per frame (peak_delta)."""
    x = np.asarray(x, float)
    delta = np.broadcast_to(np.asarray(delta, float), x.shape)
    out, last = [], -10 ** 9
    for n in range(len(x)):
        a, b = max(0, n - pre_max), max(0, n - pre_avg)
        if x[n] < x[a:n + 1].max():
            continue
        if x[n] < x[b:n + 1].mean() + delta[n]:
            continue
        if n - last < min_gap:
            continue
        out.append(n)
        last = n
    return np.asarray(out, int)


# --- R5 period families -------------------------------------------------------------------------------


def within(x: float, y: float, tol: float = FAMILY_TOL) -> bool:
    """x within tol of y (y > 0), inclusive, cross-multiplied: |x - y| <= tol * y. Plan 4.5: an exact 4% (integer lags
    26 and 25) is in, and this form computes it exactly in single and double precision alike (|x / y - 1| <= tol
    doesn't: 26/25 rounds below 1.04 in float and above it in double), so the chip and the references agree on it."""
    return abs(x - y) <= tol * y


def family_ratio(a: float, b: float, tol: float = FAMILY_TOL) -> float | None:
    """The family multiple (1, 2 or 4) relating two periods, or None if they are not in one family."""
    if not (a > 0 and b > 0):
        return None
    hi, lo = max(a, b), min(a, b)
    for m in FAMILY:
        if within(hi, m * lo, tol):
            return m
    return None


def same_family(a: float, b: float, tol: float = FAMILY_TOL) -> bool:
    return family_ratio(a, b, tol) is not None


def fold_to(g: float, c: float, tol: float = FAMILY_TOL) -> float | None:
    """g moved by x1, x2 or x4 (either way) to the value nearest c, if that is within tol of c (within()); else None.
    Equal distances: the first of x1, x2, x1/2, x4, x1/4."""
    best = None
    for f in (1.0, 2.0, 0.5, 4.0, 0.25):
        v = g * f
        if within(v, c, tol) and (best is None or abs(v - c) < abs(best - c)):
            best = v
    return best


# --- 4.5 S1 period supervisor -------------------------------------------------------------------------


LOCK_SHARE = 0.6        # a family holding this share of the window's decisions may lock or take over
LOCK_LOSE = 0.2         # ... once the locked family has fallen below this share
# The shares as exact integer tests (plan 4.5): n of N holds LOCK_SHARE when 5n >= 3N (an exact 60% does) and is
# below LOCK_LOSE when 5n < N. The chip's 0.6f * N rounded above 3k for some N = 5k, so 27 of 45 didn't lock there.
SHARE_Q, LOSE_Q = (3, 5), (1, 5)
MIN_GAP_S = 5.5 / FPS   # S1 reads a decision at least 6 frames (96 ms) after the last one it read (> 5.5 frames)
FULL_TOL_S = 0.15       # the window is full once its run of entries has lasted span - 0.15 s


def holds(n: int, total: int, q: tuple[int, int] = SHARE_Q) -> bool:
    return n * q[1] >= q[0] * total


def below(n: int, total: int, q: tuple[int, int] = LOSE_Q) -> bool:
    return n * q[1] < q[0] * total


@dataclass
class Supervisor:
    """S1. Today's decision is the memoryless general estimate g (one every 100 ms). The lock L changes family
    only when, over the last T_switch seconds of decisions with evidence, another family holds LOCK_SHARE and L's
    family has fallen below LOCK_LOSE; the switch applies at the next cycle boundary. Within L's family L tracks
    g's tempo at its own multiple: g at ratio 1, g moved by x2 or x4 onto L at ratio 2 or 4 (until 2026-12-08 it held
    its value there and went stale as the tempo drifted). Until the first lock, L follows g.

    Davies & Plumbley's rule (switch when the new period is outside the lock's band and consistent for 3 frames)
    was written for 1.5 s decisions. Ours come every 100 ms and flip family 8-89 times a minute on the reviews
    (phase 2), so a consecutive streak almost never survives T_switch and a wrong first lock stays stuck: the
    share over the window is the same rule, robust to that flipping.

    The window (plan 4.5, 2026-12-04): the decisions S1 read in the last T_switch, at most one per 96 ms (MIN_GAP_S:
    every decision at the default 100 ms; every other one at acfPeriodMs 50). A re-open halves the span the shares
    are taken over; the older entries stay and count again when it ends. The window is full once its run of entries
    has lasted span - 0.15 s, a run starting at an entry that finds no other in the span. Until 2026-12-04 "full"
    needed an entry within 0.15 s of the span's start, which decision spacings of 15, 18, 19, 22 frames ... never give
    (S1 never locked at those acfPeriodMs), and a re-open dropped the older entries for good."""

    t_switch: float = 4.5
    t_support: float = 8.0
    L: float | None = None
    locked: bool = False
    pending: float | None = None
    switches: int = 0
    window: deque = field(default_factory=deque)    # (t, g) read, over the last T_switch
    run_start: float = 0.0                          # the first entry of the window's current run
    history: deque = field(default_factory=deque)   # (t, agrees with L), over the last T_support
    votes: deque = field(default_factory=deque)     # (t, vote), over the last T_switch

    @staticmethod
    def _families(gs: list[float]) -> list[tuple[float, int, float]]:
        """(representative, count, centroid) per family, largest first (ties: first seen). Each family keeps a centroid; a value
        joins if, moved by x1, x2 or x4 either way, it is within FAMILY_TOL of the centroid (fold_to). Tempo jitter
        stays one family, and x2 steps can't chain one past x4 (240 is x8 of a 30 centroid). The representative is
        the latest member."""
        out: list[list] = []   # [centroid, latest, count]
        for g in gs:
            for f in out:
                v = fold_to(g, f[0])
                if v is not None:
                    f[0] = (f[0] * f[2] + v) / (f[2] + 1)
                    f[1], f[2] = g, f[2] + 1
                    break
            else:
                out.append([g, g, 1])
        return sorted(((f[1], f[2], f[0]) for f in out), key=lambda x: -x[1])

    def _takeover(self, items: list[float]) -> float | None:
        """The top family's latest member, if it should take the lock: it holds LOCK_SHARE of the window, the lock
        doesn't fold onto its centroid, and fewer than LOCK_LOSE of the window fold onto the lock."""
        if not items:
            return None
        top, n, cent = self._families(items)[0]
        if self.L is not None and fold_to(self.L, cent) is not None:
            return None
        mine = sum(1 for x in items if self.L is not None and fold_to(x, self.L) is not None)
        if holds(n, len(items)) and below(mine, len(items)):
            return top
        return None

    def decide(self, t: float, g: float | None, reopen: bool = False, vote: float | None = None,
               evidence: bool = True) -> float | None:
        """One decision. g: today's period (None = no candidate). reopen: repetition collapsed with events
        present (halves T_switch). vote: recorded only. A vote takeover (the stably-wrong rule) ping-ponged
        against the decisions and was mixed on the reviews (phase 2: reggaeton fixed, trap broken), so a stably
        wrong lock is flagged by S2's agreement, not acted on. evidence: kick events in the last 2 s; a decision
        without them (a silent ACF window) is ignored, so the lock holds through breakdowns (phase 2, A3)."""
        span = self.t_switch / 2 if reopen else self.t_switch
        if g is None or not g > 0 or not evidence:
            return self.L
        if self.window and t - self.window[-1][0] <= MIN_GAP_S:
            return self.L                   # S1 reads at most one decision per 96 ms
        if not self.window or t - self.window[-1][0] > span:
            self.run_start = t              # no entry in the span: a new run
        self.window.append((t, g))
        while self.window and self.window[0][0] < t - self.t_switch:
            self.window.popleft()
        if vote is not None and vote > 0:
            self.votes.append((t, vote))
        while self.votes and self.votes[0][0] < t - self.t_switch:
            self.votes.popleft()
        view = [x for tx, x in self.window if tx >= t - span]
        full = t - self.run_start >= span - FULL_TOL_S
        if not self.locked:
            self.L = g
            fams = self._families(view)
            if full and holds(fams[0][1], len(view)):
                self.L = g if fold_to(g, fams[0][2]) is not None else fams[0][0]
                self.locked = True
            return self.L
        m = family_ratio(g, self.L)
        self.history.append((t, m is not None))
        while self.history and self.history[0][0] < t - self.t_support:
            self.history.popleft()
        v = fold_to(g, self.L) if m is not None else None
        if v is not None:
            self.L = v                      # track the tempo within the family, at L's own multiple
        if full and self.pending is None:
            self.pending = self._takeover(view)
        return self.L

    def boundary(self) -> bool:
        """A cycle boundary: apply a pending switch. Returns True if the lock changed family."""
        if self.pending is None:
            return False
        self.L, self.pending = self.pending, None
        self.switches += 1
        return True

    def lock_support(self) -> float:
        if not self.history:
            return float("nan")
        return sum(1 for _, a in self.history if a) / len(self.history)


# --- 4.6 S2 agreement ---------------------------------------------------------------------------------

IOI_WINDOW_S = 8.0
IOI_BIN_S = 0.016
IOI_MIN_S, IOI_MAX_S = 0.10, 1.28      # 74 bins of 16 ms, up to the ACF votes' longest beat lag (80 frames)
IOI_MIN_COUNT = 4
# On integer frames (what the chip and the study have): events less than 500 frames old, intervals in [6.25, 80)
# frames, bins of 1 frame from 6.25. Every boundary is then exact: an event exactly 8 s old is out, an interval of
# exactly 80 frames is out, and no integer interval sits on a bin edge. (Until 2026-12-08 the range ended at 64 frames,
# 1.024 s: a kick every two beats below 117 BPM didn't vote.)
IOI_WINDOW_F, IOI_MIN_F, IOI_MAX_F, IOI_BIN_F = 500, 6.25, 80.0, 1.0
EVENT_RING = 96        # each vote reads at most the newest 96 kick (and 96 high-band) events: 8 s at 12 a second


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


def ioi_period_frames(events, now: int, ring: int | None = EVENT_RING) -> float | None:
    """The event period (frames) at frame `now` from integer event frames: ioi_period's rule on the events less than
    IOI_WINDOW_F frames old, of the newest `ring` events at or before now (None: all). Plan 4.6: the chip keeps the
    newest EVENT_RING of each kind, and so does this. A merged vote passes the union of the two rings (one per frame)."""
    e = np.asarray(sorted(set(int(x) for x in events if int(x) <= now)), np.int64)
    if ring is not None:
        e = e[-ring:]
    e = e[now - e < IOI_WINDOW_F]
    if len(e) < IOI_MIN_COUNT + 1:
        return None
    d = np.diff(e).astype(float)
    d = d[(d >= IOI_MIN_F) & (d < IOI_MAX_F)]
    if len(d) < IOI_MIN_COUNT:
        return None
    bins = ((d - IOI_MIN_F) / IOI_BIN_F).astype(int)
    top = int(np.argmax(np.bincount(bins)))
    return float(d[bins == top].mean())


def merged_ring(kicks, highs, now: int, ring: int = EVENT_RING) -> list[int]:
    """The union (one event per frame) of the newest `ring` kick and the newest `ring` high-band events at or before
    now: the events the merged vote reads."""
    k = sorted(int(x) for x in kicks if int(x) <= now)[-ring:]
    h = sorted(int(x) for x in highs if int(x) <= now)[-ring:]
    return sorted(set(k) | set(h))


ACF_MIN_LAG, ACF_MAX_LAG = 20, 80
ZERO_LAG_MIN = 1e-10


def best_beat_lag(x) -> tuple[int, float]:
    """An ACF source's S2 vote (plan 4.6): the lag in ACF_MIN_LAG..ACF_MAX_LAG (every lag, below len(x)) where the
    mean-subtracted autocorrelation sum_i x_i x_{i+lag} over its zero-lag value is largest (the shorter lag on equal
    values), and that value. (0, 0.0) when no lag is above 0 or the source is silent or constant (zero-lag energy
    below 1e-10). x: the source's snapshot, mean-subtracted (as the tracker holds it). It votes when the value is
    above 0.05."""
    x = np.asarray(x, float)
    e0 = float(x @ x)
    best, lag = 0.0, 0
    if e0 < ZERO_LAG_MIN:
        return 0, 0.0
    for k in range(ACF_MIN_LAG, min(ACF_MAX_LAG, len(x) - 1) + 1):
        r = float(x[:-k] @ x[k:]) / e0
        if r > best:
            best, lag = r, k
    return lag, best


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
        """One event, delta_s = event - nearest predicted kick position (s), clamped to +-SYNC_CLAMP_S for both
        averages (plan 4.8): an event beyond the clamp moves the signed average by the clamp, not by nothing (until
        2026-12-08 it was skipped, so consistently late events left dPhaseMs at 0)."""
        u = max(-1.0, min(1.0, delta_s / SYNC_CLAMP_S))
        self.s = min(SYNC_CAP, self.s - self.eta * (self.s - math.cos(math.pi * u)))
        self.d_ms += self.eta * (u * SYNC_CLAMP_S * 1000.0 - self.d_ms)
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
