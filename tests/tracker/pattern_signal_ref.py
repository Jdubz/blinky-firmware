"""RETIREMENT (owner, 2026-12-09: one implementation of chip logic, the C++): this module's candidate rules (the folds,
the hold, the lock series) re-implement in Python what blinky-things/audio/PatternLockSignal.h now computes. It drove
plan 4.27's first measurement only; don't extend it. The follow-up cleanup removes it once the studies read the
harness's pl_* columns and --pl-dump instead.

The pattern lock signal: the independent reference (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.27).

Written from plan 4.27 alone, by a different hand from the study's mirror (pattern_signal_study.py), for the L1 parity
test: plain loops and the standard library only, a maximum matching by augmenting paths, the impulse train read as a
sum of triangles instead of an interpolated array. Malformed input raises ValueError.

Frames are spectral frames (62.5 a second) on the chip's audio clock; seconds only where stated.

  fold          the fold's rule (AudioTracker::updatePlpAnalysis as memory_loss_study states it) on an event train:
                the train's value at time t is the sum over the events e of max(0, 1 - |t - e|) (each event on its
                whole frame), computed as the linear interpolation between frames floor(t) and floor(t) + 1 does it.
                nb = max(2, int(P)) bins at j * (P / nb); epoch k (k = 0, 1, ...) starts at s - (k + 1) P; the epochs
                taken are the newest ones with a start >= 0 and >= s - BUFFER, at most EPOCHS of them. With freeze
                (candidate K-freeze), an epoch is skipped (it isn't taken and doesn't count toward EPOCHS) when no
                event lies in [e0 - 1, e0 + P + 1] and the silence around it is a break: the newest event before
                e0 - 1 exists and the first event after e0 + P + 1 (or s, if none comes before s) is at least FREEZE
                frames after it (events at or after s are never read); the skipped epochs don't count toward BUFFER
                (the reach is BUFFER plus the skipped epochs' frames, at most FREEZE_BACK), so without a break
                K-freeze is K. Fewer than 2 epochs: no pattern. Per bin, with 4 or more
                epochs the first epoch holding the bin's minimum and the first holding its maximum are left out (one
                epoch when they are the same); weights exp(-DECAY r), r the epoch's rank among those taken (0 the
                newest); the weighted mean and variance; cv = sqrt(var) / mean where mean > 0.01, else 1;
                rel = 1 / (1 + cv^2); raw = mean rel + (mean over bins of the means) (1 - rel); min-max normalised
                (all zero when the range is not above 1e-10). The mask: bins j (nb >= 3) with p[j] >= p[j - 1],
                p[j] > p[j + 1] (circular) and p[j] >= PEAK.
  hold          candidate K-hold: the mask reported for cycle c is K's mask m_c, except that a mask differing from the
                last reported one is taken only once it has come twice in a row: when cycle c has the same bins as
                cycle c - 1 and a period within RATIO_TOL of it (|x - y| <= RATIO_TOL * min), and m_c is not the same
                pattern as the mask reported for c - 1 nor as m_{c - 1}, the report keeps the mask reported for c - 1.
                Two masks are the same pattern when every set bin of each has a set bin of the other within
                HOLD_BINS bins (circular); two empty masks are the same.
  outcomes      the lock's evidence (plan 4.27, "Lock state"): at each cycle report c >= 1 the cycle before it,
                [s_{c-1}, s_c), is checked: its predictions (s_{c-1} + j P_{c-1} / nb_{c-1} for its mask's bins j)
                against the events known at report c with a frame in [s_{c-1} - TOL, s_c - TOL), one to one within
                TOL (|e - t| <= TOL), by the pattern lock's matching rule (closest pairs first,
                then augmenting paths: pattern_lock_ref's, the events as its anchors), so that which event of two a
                prediction takes is defined. Outcomes in time order (a pair at its event's time; at an
                equal time a hit before a miss): 1 for a pair, 0 for an unmatched prediction or event.
  lock          a 16-outcome history: locked once the last LOCK_ON (3) outcomes are all 1, unlocked once the last
                LOCK_OFF (8) are all 0, unchanged otherwise (the state after a report is the state after its last
                outcome). The confidence is the share of 1s among the last HIST outcomes (none: undefined).
  flips         changes of the lock state at reports at or after t_from (frames), per minute of [t_from, t_end].
  flicker       consecutive cycles with the same bins and a period within RATIO_TOL whose masks are not the same
                pattern (hold's test), as a share of such pairs (none: undefined).
  agreement     two runs' predicted times (s), each inside the common span: 2 matches / (n_a + n_b), one to one
                within tol (seconds); undefined when both are empty.
  lock_agreement  each run's lock state as a step function of time (s; unlocked before its first report), sampled
                on a grid: the share of the grid's points where the two are equal.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import pattern_lock_ref as PLR   # the pattern lock's matching rule, the independent reference's (plan 4.26)

EPOCHS = 12
DECAY = 0.2
BUFFER = 792
FREEZE = 125.0           # 2 s: S3's freeze (RhythmSignals::FREEZE)
FREEZE_BACK = 1875.0     # 30 s: S3's FREEZE_MAX
PEAK = 0.5
TOL = 0.050 * 62.5       # the pattern lock's +-50 ms, in frames
LOCK_ON = 3
LOCK_OFF = 8             # IBT's agent is lost after 8 consecutive predictions outside its window
LOCK_OFF_SENS = 3        # a printed sensitivity only (Davies & Plumbley's 3)
HIST = 16
HOLD_BINS = 1
RATIO_TOL = 0.04


def _check_events(events: Sequence[float]) -> list[float]:
    out = []
    for e in events:
        x = float(e)
        if not math.isfinite(x):
            raise ValueError(f"event {e!r} is not finite")
        out.append(float(round(x)))
    out.sort()
    return out


def _train_at(t: float, frames: dict) -> float:
    """The train's value at t, as linear interpolation between whole frames: x[i] + (t - i)(x[i + 1] - x[i])."""
    i = math.floor(t)
    a = frames.get(i, 0.0)
    b = frames.get(i + 1, 0.0)
    if a == b:
        return a
    return (b - a) * (t - i) + a


def fold(events: Sequence[float], start: float, period: float, freeze: bool = False) -> tuple[list[float], list[bool]]:
    """(pattern, mask) of the fold at a cycle starting at `start` with period `period` (frames). Events after the start
    are never read (a caller passes only the events known then)."""
    s, P = float(start), float(period)
    if not (math.isfinite(s) and math.isfinite(P) and P > 0):
        raise ValueError(f"start {start!r} and period {period!r} must be finite, period > 0")
    ev = _check_events(events)
    frames: dict = {}
    for e in ev:
        frames[int(e)] = frames.get(int(e), 0.0) + 1.0
    nb = max(2, int(P))
    step = P / nb
    epochs: list[list[float]] = []
    k = 0
    skipped = 0
    while len(epochs) < EPOCHS:
        e0 = s - (k + 1) * P
        k += 1
        back = min(BUFFER + skipped * P, FREEZE_BACK) if freeze else BUFFER
        if e0 < 0 or e0 < s - back:
            break
        if freeze and _in_break(ev, e0, P, s):
            skipped += 1
            continue
        epochs.append([_train_at(e0 + j * step, frames) for j in range(nb)])
    if len(epochs) < 2:
        return [], [False]
    E = len(epochs)
    w = [math.exp(-DECAY * r) for r in range(E)]
    means, vars_ = [], []
    for j in range(nb):
        col = [epochs[r][j] for r in range(E)]
        drop = set()
        if E >= 4:
            lo = hi = 0
            for r in range(1, E):
                if col[r] < col[lo]:
                    lo = r
                if col[r] > col[hi]:
                    hi = r
            drop = {lo, hi}
        tot = sm = sq = 0.0
        for r in range(E):
            if r in drop:
                continue
            tot += w[r]
            sm += w[r] * col[r]
            sq += w[r] * col[r] * col[r]
        m = sm / tot
        means.append(m)
        vars_.append(max(sq / tot - m * m, 0.0))
    fm = sum(means) / nb
    raw = []
    for j in range(nb):
        m = means[j]
        cv = math.sqrt(vars_[j]) / m if m > 0.01 else 1.0
        rel = 1.0 / (1.0 + cv * cv)
        raw.append(m * rel + fm * (1.0 - rel))
    lo, hi = min(raw), max(raw)
    rng = hi - lo
    pat = [(x - lo) / rng for x in raw] if rng > 1e-10 else [0.0] * nb
    return pat, mask_of(pat)


def _in_break(ev: list[float], e0: float, P: float, s: float) -> bool:
    """Whether the epoch [e0, e0 + P) is skipped by the freeze: no event in [e0 - 1, e0 + P + 1], and the newest event
    before it and the first after it (or the start s) are at least FREEZE apart."""
    before = None
    after = None
    for e in ev:
        if e >= s:
            break                      # events at or after the start are never read
        if e0 - 1 <= e <= e0 + P + 1:
            return False
        if e < e0 - 1:
            before = e
        elif after is None:
            after = e
    if before is None:
        return False
    end = after if after is not None else s
    return end - before >= FREEZE


def mask_of(pat: Sequence[float]) -> list[bool]:
    n = len(pat)
    if n < 3:
        return [False] * max(1, n)
    return [pat[j] >= pat[j - 1] and pat[j] > pat[(j + 1) % n] and pat[j] >= PEAK for j in range(n)]


def same_pattern(a: Sequence[bool], b: Sequence[bool], tol: int = HOLD_BINS) -> bool:
    """Every set bin of each mask has a set bin of the other within tol bins (circular); both empty is the same.
    The masks must have the same length."""
    if len(a) != len(b):
        raise ValueError(f"masks of {len(a)} and {len(b)} bins")
    n = len(a)
    sa = [j for j in range(n) if a[j]]
    sb = [j for j in range(n) if b[j]]
    if not sa and not sb:
        return True
    if not sa or not sb:
        return False

    def near(x: int, ys: list[int]) -> bool:
        return any(min((x - y) % n, (y - x) % n) <= tol for y in ys)

    return all(near(x, sb) for x in sa) and all(near(y, sa) for y in sb)


def _ratio_one(x: float, y: float) -> bool:
    lo, hi = min(x, y), max(x, y)
    return hi - lo <= RATIO_TOL * lo


def hold(seq: Sequence[tuple[float, Sequence[bool]]]) -> list[list[bool]]:
    """K-hold's reported masks from K's (period, mask) per cycle, in report order."""
    out: list[list[bool]] = []
    for c, (P, m) in enumerate(seq):
        m = list(m)
        if c == 0:
            out.append(m)
            continue
        Pp, mp = seq[c - 1]
        rp = out[-1]
        comparable = len(mp) == len(m) and len(rp) == len(m) and _ratio_one(float(P), float(Pp))
        if comparable and not same_pattern(m, rp) and not same_pattern(m, list(mp)):
            out.append(list(rp))
        else:
            out.append(m)
    return out


def flicker(seq: Sequence[tuple[float, Sequence[bool]]]) -> Optional[float]:
    n = changed = 0
    for c in range(1, len(seq)):
        (Pp, mp), (P, m) = seq[c - 1], seq[c]
        if len(mp) != len(m) or not _ratio_one(float(P), float(Pp)):
            continue
        n += 1
        if not same_pattern(list(m), list(mp)):
            changed += 1
    return changed / n if n else None


def _max_matching(ref: list[float], est: list[float], tol: float) -> list[tuple[int, int]]:
    """A maximum one-to-one matching of ref against est within tol: Kuhn's augmenting paths, refs in order."""
    adj = [[j for j in range(len(est)) if abs(est[j] - r) <= tol] for r in ref]
    owner = [-1] * len(est)

    def augment(i: int, seen: list[bool]) -> bool:
        for j in adj[i]:
            if seen[j]:
                continue
            seen[j] = True
            if owner[j] < 0 or augment(owner[j], seen):
                owner[j] = i
                return True
        return False

    for i in range(len(ref)):
        augment(i, [False] * len(est))
    return sorted((owner[j], j) for j in range(len(est)) if owner[j] >= 0)


def outcomes(pred: Sequence[float], events: Sequence[float], tol: float = TOL) -> list[int]:
    """One checked cycle's outcomes, in time order: 1 per pair (at its event's time), 0 per unmatched prediction or
    event; at an equal time a 1 comes before a 0."""
    p = sorted(float(x) for x in pred)
    e = sorted(float(x) for x in events)
    match_e, match_p = PLR._match(e, [True] * len(e), p, tol)
    items = [(e[i], 0, 1) for i in range(len(e)) if match_e[i] >= 0]
    items += [(p[j], 1, 0) for j in range(len(p)) if match_p[j] < 0]
    items += [(e[i], 1, 0) for i in range(len(e)) if match_e[i] < 0]
    items.sort()
    return [x[2] for x in items]


def lock_series(cycles: Sequence[tuple[float, float, float, Sequence[bool]]],
                known: Sequence[Sequence[float]], off: int = LOCK_OFF) -> list[dict]:
    """Per cycle report (report frame, start, period, mask) with the events known at it (`known[c]`): the outcomes of
    the cycle before it, then the lock state, the history's length and its share of 1s after them."""
    if len(known) != len(cycles):
        raise ValueError(f"{len(known)} event lists for {len(cycles)} cycles")
    hist: list[int] = []
    locked = False
    out = []
    for c, (_rf, s, _P, _m) in enumerate(cycles):
        oc: list[int] = []
        if c >= 1:
            _, sp, Pp, mp = cycles[c - 1]
            nb = len(mp)
            pred = [float(sp) + j * (float(Pp) / nb) for j in range(nb) if mp[j]]
            ev = [float(round(float(x))) for x in known[c]]
            ev = [x for x in ev if float(sp) - TOL <= x < float(s) - TOL]
            oc = outcomes(pred, ev)
        for o in oc:
            hist.append(o)
            if len(hist) > HIST:
                hist.pop(0)
            if len(hist) >= LOCK_ON and all(x == 1 for x in hist[-LOCK_ON:]):
                locked = True
            elif len(hist) >= off and all(x == 0 for x in hist[-off:]):
                locked = False
        out.append({"outcomes": oc, "locked": locked, "n": len(hist),
                    "conf": (sum(hist) / len(hist)) if hist else None})
    return out


def flips(report_frames: Sequence[float], locked: Sequence[bool], t_from: float, t_end: float) -> Optional[float]:
    """Lock changes per minute over [t_from, t_end] (frames): a change at a report at or after t_from."""
    if len(report_frames) != len(locked):
        raise ValueError("one state per report")
    minutes = (float(t_end) - float(t_from)) / 62.5 / 60.0
    if minutes <= 0:
        return None
    n = 0
    prev = None
    for f, s in zip(report_frames, locked):
        if prev is not None and s != prev and float(f) >= float(t_from):
            n += 1
        prev = s
    return n / minutes


def agreement(a: Sequence[float], b: Sequence[float], span: tuple[float, float], tol: float) -> Optional[float]:
    lo, hi = float(span[0]), float(span[1])
    aa = sorted(float(x) for x in a if lo <= float(x) < hi)
    bb = sorted(float(x) for x in b if lo <= float(x) < hi)
    if not aa and not bb:
        return None
    return 2 * len(_max_matching(aa, bb, tol)) / (len(aa) + len(bb))


def _state_at(times: list[float], states: list[bool], t: float) -> bool:
    s = False
    for x, v in zip(times, states):
        if x <= t:
            s = v
        else:
            break
    return s


def lock_agreement(ta: Sequence[float], sa: Sequence[bool], tb: Sequence[float], sb: Sequence[bool],
                   grid: Sequence[float]) -> Optional[float]:
    if not len(grid):
        return None
    ta, tb = [float(x) for x in ta], [float(x) for x in tb]
    eq = sum(_state_at(ta, list(sa), float(g)) == _state_at(tb, list(sb), float(g)) for g in grid)
    return eq / len(grid)
