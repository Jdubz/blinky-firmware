"""Pattern lock: the independent reference (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.26).

Written from plan 4.26 alone, by a different hand from the confidence_study mirror, for the L1 parity test: plain
loops, the standard library only, a maximum matching by augmenting paths, runs counted anchor by anchor. Where 4.26 is
silent, the rules shared by both implementations are used (below). Malformed input raises ValueError; nothing is
clamped or silently defaulted.

Times are seconds on one clock; TOL = 0.050, WIN = 4.0.

  anchors          the kick and snare union, deduplicated: sorted (kick before snare at an equal time), a hit joins
                   the cluster when t - t_first <= dedup + 1e-9 (non-chaining, t_first is the cluster's first hit);
                   an anchor is (t_first, has kick, has snare)
  label_breaks     consecutive sorted kicks a, b with b - a >= gap - 1e-9 and b >= t_from: the boundary is b
  boundaries       each label break, in time order, merges with the nearest unmerged owner marker within merge + 1e-9
                   (distance tie: the earlier marker); merged = (owner t, ("label", "owner"), type), unmerged break =
                   (t, ("label",), None), unmerged marker = (t, ("owner",), type); sorted by time
  cycles           in report order, as T3 reads the tracker's reports: a start may lie before the previous cycle's,
                   and that cycle is kept as reported (not reordered, dropped or clipped; 4.26, "Cycles in report
                   order"); "first" and "last" below are the first and last reports
  predictions      horizon h: every time moved by (h - 1) * its cycle's period, sorted; span = (first start + (h - 1)
                   first period, last start + h * last period)
  rotate           the chance level: t -> s + ((t - s + phase) % p), one phase per cycle
  match            in-span anchors (span0 <= t < span1) against all predictions, pair iff r - tol <= e <= r + tol;
                   greedy closest pairs first (|r - e|, anchor index, prediction index), then one Kuhn augmenting-path
                   search per still-free anchor in index order, its predictions nearest first (ties: lower index),
                   each prediction visited at most once per search
  score            per window [w0, w0 + win), scored only if w0 >= span0 and w0 + win <= span1: a pair counts in its
                   anchor's window, an unmatched anchor or prediction in its own; F_f = 2M / (2M + Ua + Up), F_u = F_f
                   where the window holds an in-span anchor, P = m / (m + Up), R = m / (m + ua); nan where undefined
                   score also gives per window Mw and Uaw (summed weights of matched and unmatched in-span anchors),
                   "scored" and "anchored" (scored and holding an in-span anchor); 0 / False where unscored
  dontcare         (score, pattern_lock) a sorted don't-care set, as PASCAL VOC's "difficult" objects, never anchors:
                   after the anchor matching, the still-unmatched predictions (sorted, indexed among themselves) are
                   matched one-to-one against the in-span don't-care times by the same procedure; those predictions
                   are neither hits nor false ("ignored"): out of "unmatched", Up, P, R, F, runs and locks. A missed
                   don't-care time is no miss. None or [] changes nothing. break_rate in pattern_lock gets the real
                   predictions minus the ignored ones (each removed once)
  micro            one F per track (Mesaros, Heittola & Virtanen 2016, segment-based, owner 2026-12-08): M, Ua and
                   Up summed over the scored windows (and the mask; reading "u": anchored ones only), then
                   2M / (2M + Ua + Up), nan at a zero denominator; pattern_lock's "micro" gives F, F0 (the draws'
                   finite mean) and PL for both readings
  wrap_remainder   |period - n q| with n = max(1, round(period / q))
  lock_share       anchors in runs of >= k consecutive matched in-span anchors with no unmatched prediction u in
                   [t_i, t_i+1] (inclusive) for any consecutive pair of the run, and the in-span anchor count
  relock           per sorted boundary: the entry is the first anchor at or after it (None if absent or out of span);
                   limit = min(next boundary after the entry, end, entry + cap); the lock is the first j with
                   t[j] < limit starting k inside, matched anchors with no unmatched prediction in [t[j], t[j+k-1]]
  break_rate       predictions inside the union of the scored windows that hold no in-span anchor, and its length
  four_on_the_floor  a bar (16 sixteenths from origin_s) with a kick passes when all 4 beats have a kick within
                   tol + 1e-9; flagged at a passing share >= 0.75
  anchors_per_bar  the mean anchor count over the bars that hold an anchor
  pattern_lock     the real score, the rotated draws' mean of finite values (F0), PL = F - F0 per window; at h = 1
                   also the re-lock (real and per draw), the lock share and the break rate
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

TOL = 0.050
WIN = 4.0
EPS = 1e-9
NAN = float("nan")


# ----------------------------------------------------------------------------------------------------------------
# Input checks (no silent fallbacks)
# ----------------------------------------------------------------------------------------------------------------

def _num(name: str, x: Any) -> float:
    if isinstance(x, (str, bytes, bool)):
        raise ValueError(f"{name}: not a number: {x!r}")
    try:
        v = float(x)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{name}: not a number: {x!r}") from e
    if not math.isfinite(v):
        raise ValueError(f"{name}: not finite: {x!r}")
    return v


def _nums(name: str, xs: Any) -> list[float]:
    if xs is None or isinstance(xs, (str, bytes)):
        raise ValueError(f"{name}: not a sequence: {xs!r}")
    out = []
    for i, x in enumerate(xs):
        out.append(_num(f"{name}[{i}]", x))
    return out


def _sorted_nums(name: str, xs: Any) -> list[float]:
    out = _nums(name, xs)
    for i in range(1, len(out)):
        if out[i] < out[i - 1]:
            raise ValueError(f"{name}: not sorted at index {i}: {out[i - 1]} > {out[i]}")
    return out


def _flags(name: str, xs: Any, n: int) -> list[bool]:
    if xs is None or isinstance(xs, (str, bytes)):
        raise ValueError(f"{name}: not a sequence: {xs!r}")
    out = []
    for i, x in enumerate(xs):
        if x is None or isinstance(x, (str, bytes)) or x not in (True, False):
            raise ValueError(f"{name}[{i}]: not a bool: {x!r}")
        out.append(bool(x))
    if len(out) != n:
        raise ValueError(f"{name}: length {len(out)} != {n} anchors")
    return out


def _positive(name: str, x: Any) -> float:
    v = _num(name, x)
    if v <= 0.0:
        raise ValueError(f"{name}: must be > 0, got {x!r}")
    return v


def _non_negative(name: str, x: Any) -> float:
    v = _num(name, x)
    if v < 0.0:
        raise ValueError(f"{name}: must be >= 0, got {x!r}")
    return v


def _int_at_least(name: str, x: Any, low: int) -> int:
    v = _num(name, x)
    if not v.is_integer():
        raise ValueError(f"{name}: not an integer: {x!r}")
    n = int(v)
    if n < low:
        raise ValueError(f"{name}: must be >= {low}, got {x!r}")
    return n


def _span(span: Any) -> tuple[float, float]:
    if span is None or isinstance(span, (str, bytes)) or len(span) != 2:
        raise ValueError(f"span: expected (start, end), got {span!r}")
    s0 = _num("span[0]", span[0])
    s1 = _num("span[1]", span[1])
    if s1 < s0:
        raise ValueError(f"span: end {s1} before start {s0}")
    return s0, s1


def _cycles(cycles: Any) -> list[tuple[float, float, list[float]]]:
    if cycles is None or isinstance(cycles, (str, bytes)):
        raise ValueError(f"cycles: not a sequence: {cycles!r}")
    out = []
    for c, cyc in enumerate(cycles):
        if cyc is None or isinstance(cyc, (str, bytes)) or len(cyc) != 3:
            raise ValueError(f"cycles[{c}]: expected (start, period, times), got {cyc!r}")
        s = _num(f"cycles[{c}].start", cyc[0])
        p = _positive(f"cycles[{c}].period", cyc[1])
        times = _nums(f"cycles[{c}].times", cyc[2])
        for i, t in enumerate(times):
            # The end is inclusive here only because Python's float % can return the period itself for a tiny
            # negative argument, so rotate() can legitimately place a time at s + p (and s + (x % p) can round up).
            if t < s or t > s + p:
                raise ValueError(f"cycles[{c}].times[{i}] = {t} outside [{s}, {s + p})")
        # A start before the previous cycle's is kept as reported (4.26, "Cycles in report order": T3's rule).
        out.append((s, p, times))
    return out


# ----------------------------------------------------------------------------------------------------------------
# Truth: anchors and boundaries
# ----------------------------------------------------------------------------------------------------------------

def anchors(kicks: Sequence[float], snares: Sequence[float], dedup: float = 0.050) -> list[tuple[float, bool, bool]]:
    """The deduplicated kick and snare union: non-chaining clusters, each anchored at its first hit."""
    dedup = _non_negative("dedup", dedup)
    hits = []
    for t in _nums("kicks", kicks):
        hits.append((t, 0))
    for t in _nums("snares", snares):
        hits.append((t, 1))
    hits.sort()  # by time, a kick (0) before a snare (1) at an equal time

    out: list[tuple[float, bool, bool]] = []
    t_first = 0.0
    has_kick = False
    has_snare = False
    open_cluster = False
    for t, cls in hits:
        if open_cluster and t - t_first <= dedup + EPS:
            if cls == 0:
                has_kick = True
            else:
                has_snare = True
            continue
        if open_cluster:
            out.append((t_first, has_kick, has_snare))
        t_first = t
        has_kick = cls == 0
        has_snare = cls == 1
        open_cluster = True
    if open_cluster:
        out.append((t_first, has_kick, has_snare))
    return out


def label_breaks(kicks: Sequence[float], gap: float = 6.0, t_from: float = 10.0) -> list[float]:
    """A gap of at least `gap` between consecutive kicks; the boundary is the returning kick."""
    gap = _positive("gap", gap)
    t_from = _num("t_from", t_from)
    ks = sorted(_nums("kicks", kicks))
    out = []
    for i in range(1, len(ks)):
        a = ks[i - 1]
        b = ks[i]
        if b - a >= gap - EPS and b >= t_from:
            out.append(b)
    return out


def boundaries(breaks: Sequence[float], owner: Sequence[tuple[float, Optional[str]]],
               merge: float = 3.0) -> list[tuple[float, tuple[str, ...], Optional[str]]]:
    """Label breaks and owner markers side by side; a break within `merge` of a marker is one boundary."""
    merge = _non_negative("merge", merge)
    brk = sorted(_nums("breaks", breaks))
    if owner is None or isinstance(owner, (str, bytes)):
        raise ValueError(f"owner: not a sequence: {owner!r}")
    own_t: list[float] = []
    own_type: list[Optional[str]] = []
    for i, m in enumerate(owner):
        if m is None or isinstance(m, (str, bytes)) or len(m) != 2:
            raise ValueError(f"owner[{i}]: expected (time, type), got {m!r}")
        t = _num(f"owner[{i}].time", m[0])
        typ = m[1]
        if typ is not None and not isinstance(typ, str):
            raise ValueError(f"owner[{i}].type: expected str or None, got {typ!r}")
        if own_t and t < own_t[-1]:
            raise ValueError(f"owner: not sorted by time at index {i}: {own_t[-1]} > {t}")
        own_t.append(t)
        own_type.append(typ)

    merged = [False] * len(own_t)
    out: list[tuple[float, tuple[str, ...], Optional[str]]] = []
    for b in brk:
        best = -1
        best_d = 0.0
        for i in range(len(own_t)):
            if merged[i]:
                continue
            d = abs(own_t[i] - b)
            if d > merge + EPS:
                continue
            if best < 0 or d < best_d:  # strict: on a tie the earlier marker stays
                best = i
                best_d = d
        if best >= 0:
            merged[best] = True
            out.append((own_t[best], ("label", "owner"), own_type[best]))
        else:
            out.append((b, ("label",), None))
    for i in range(len(own_t)):
        if not merged[i]:
            out.append((own_t[i], ("owner",), own_type[i]))
    out.sort(key=lambda e: e[0])  # stable: equal times keep breaks (in order) before unmerged markers
    return out


# ----------------------------------------------------------------------------------------------------------------
# Predictions and the chance level
# ----------------------------------------------------------------------------------------------------------------

def predictions(cycles: Sequence[tuple[float, float, Sequence[float]]],
                h: int) -> tuple[list[float], tuple[float, float]]:
    """Horizon h: each cycle's pattern extrapolated h - 1 of its own periods; sorted, with the span it covers."""
    h = _int_at_least("h", h, 1)
    cyc = _cycles(cycles)
    if not cyc:
        return [], (0.0, 0.0)
    out = []
    for s, p, times in cyc:
        for t in times:
            out.append(t + (h - 1) * p)
    out.sort()
    s0, p0, _ = cyc[0]
    s1, p1, _ = cyc[-1]
    return out, (s0 + (h - 1) * p0, s1 + h * p1)


def rotate(cycles: Sequence[tuple[float, float, Sequence[float]]],
           phases: Sequence[float]) -> list[tuple[float, float, list[float]]]:
    """Each cycle's predictions rotated by its own phase, wrapping inside the cycle; start and period kept."""
    cyc = _cycles(cycles)
    ph = _nums("phases", phases)
    if len(ph) != len(cyc):
        raise ValueError(f"phases: {len(ph)} phases for {len(cyc)} cycles")
    out = []
    for c in range(len(cyc)):
        s, p, times = cyc[c]
        phase = ph[c]
        moved = []
        for t in times:
            moved.append(s + ((t - s + phase) % p))
        out.append((s, p, moved))
    return out


# ----------------------------------------------------------------------------------------------------------------
# Matching: greedy closest pairs, then augmenting paths (Kuhn)
# ----------------------------------------------------------------------------------------------------------------

def _match(anchor_t: list[float], inside: list[bool], pred: list[float],
           tol: float) -> tuple[list[int], list[int]]:
    """A maximum one-to-one matching; returns (anchor -> prediction index or -1, prediction -> anchor or -1)."""
    n_a = len(anchor_t)
    n_p = len(pred)
    adj: list[list[tuple[float, int]]] = [[] for _ in range(n_a)]
    triples: list[tuple[float, int, int]] = []
    first = 0  # predictions are sorted and so are the anchors: the window's left edge only moves right
    for a in range(n_a):
        if not inside[a]:
            continue
        r = anchor_t[a]
        lo = r - tol
        hi = r + tol
        while first < n_p and pred[first] < lo:
            first += 1
        j = first
        while j < n_p and pred[j] <= hi:
            e = pred[j]
            if lo <= e <= hi:
                d = abs(r - e)
                adj[a].append((d, j))
                triples.append((d, a, j))
            j += 1
    for a in range(n_a):
        adj[a].sort()  # nearest first, distance ties: lower prediction index
    triples.sort()

    match_a = [-1] * n_a
    match_p = [-1] * n_p
    for _, a, j in triples:
        if match_a[a] < 0 and match_p[j] < 0:
            match_a[a] = j
            match_p[j] = a

    for a0 in range(n_a):
        if not inside[a0] or match_a[a0] >= 0 or not adj[a0]:
            continue
        # One depth-first search from a0, written iteratively in the exact order of the recursive form.
        visited = [False] * n_p
        stack_a = [a0]
        stack_pos = [0]
        chosen: list[int] = []
        found = False
        while stack_a and not found:
            a = stack_a[-1]
            pos = stack_pos[-1]
            nbrs = adj[a]
            descended = False
            while pos < len(nbrs):
                j = nbrs[pos][1]
                pos += 1
                if visited[j]:
                    continue
                visited[j] = True
                stack_pos[-1] = pos
                chosen.append(j)
                if match_p[j] < 0:
                    found = True
                else:
                    stack_a.append(match_p[j])
                    stack_pos.append(0)
                    descended = True
                break
            if found or descended:
                continue
            stack_a.pop()
            stack_pos.pop()
            if chosen:
                chosen.pop()
        if found:
            for level in range(len(stack_a)):
                a = stack_a[level]
                j = chosen[level]
                match_a[a] = j
                match_p[j] = a
    return match_a, match_p


# ----------------------------------------------------------------------------------------------------------------
# Window scores
# ----------------------------------------------------------------------------------------------------------------

def _ratio(num: float, den: float) -> float:
    return num / den if den > 0 else NAN


def score(anchor_t: Sequence[float], weights: Optional[Sequence[float]], pred: Sequence[float],
          span: tuple[float, float], starts: Sequence[float], tol: float = 0.05, win: float = 4.0,
          dontcare: Optional[Sequence[float]] = None) -> dict:
    """Lock F per window (F_f: drumless predictions false; F_u: windows with no anchor unscored), P and R."""
    at = _sorted_nums("anchor_t", anchor_t)
    pr = _sorted_nums("pred", pred)
    dc = [] if dontcare is None else _sorted_nums("dontcare", dontcare)
    s0, s1 = _span(span)
    st = _nums("starts", starts)
    tol = _non_negative("tol", tol)
    win = _positive("win", win)
    n_a = len(at)
    if weights is None:
        w = [1.0] * n_a
    else:
        w = _nums("weights", weights)
        if len(w) != n_a:
            raise ValueError(f"weights: length {len(w)} != {n_a} anchors")
        for i, x in enumerate(w):
            if x < 0.0:
                raise ValueError(f"weights[{i}]: negative: {x}")

    inside = []
    for t in at:
        inside.append(s0 <= t < s1)
    match_a, match_p = _match(at, inside, pr, tol)
    matched = []
    n_matches = 0
    for a in range(n_a):
        matched.append(match_a[a] >= 0)
        if match_a[a] >= 0:
            n_matches += 1
    still = []
    for j in range(len(pr)):
        if match_p[j] < 0:
            still.append(pr[j])
    # The don't-care pass: the same procedure, don't-care times as the refs, the still-unmatched predictions
    # (sorted, indexed among themselves) as the estimates.
    dc_inside = []
    for t in dc:
        dc_inside.append(s0 <= t < s1)
    _, dc_match_p = _match(dc, dc_inside, still, tol)
    unmatched = []
    ignored = []
    for j in range(len(still)):
        if dc_match_p[j] >= 0:
            ignored.append(still[j])
        else:
            unmatched.append(still[j])

    out_ff: list[float] = []
    out_fu: list[float] = []
    out_p: list[float] = []
    out_r: list[float] = []
    out_m: list[int] = []
    out_ua: list[int] = []
    out_up: list[int] = []
    out_mw: list[float] = []
    out_uaw: list[float] = []
    out_scored: list[bool] = []
    out_anchored: list[bool] = []
    for w0 in st:
        w1 = w0 + win
        if not (w0 >= s0 and w1 <= s1):
            out_ff.append(NAN)
            out_fu.append(NAN)
            out_p.append(NAN)
            out_r.append(NAN)
            out_m.append(0)
            out_ua.append(0)
            out_up.append(0)
            out_mw.append(0.0)
            out_uaw.append(0.0)
            out_scored.append(False)
            out_anchored.append(False)
            continue
        big_m = 0.0
        big_ua = 0.0
        m = 0
        ua = 0
        for a in range(n_a):
            t = at[a]
            if not inside[a] or not (w0 <= t < w1):
                continue
            if matched[a]:
                big_m += w[a]
                m += 1
            else:
                big_ua += w[a]
                ua += 1
        up = 0
        for u in unmatched:
            if w0 <= u < w1:
                up += 1
        f = _ratio(2.0 * big_m, 2.0 * big_m + big_ua + up)
        has_anchor = m + ua > 0
        out_ff.append(f)
        out_fu.append(f if has_anchor else NAN)
        out_p.append(_ratio(m, m + up))
        out_r.append(_ratio(m, m + ua) if has_anchor else NAN)
        out_m.append(m)
        out_ua.append(ua)
        out_up.append(up)
        out_mw.append(big_m)
        out_uaw.append(big_ua)
        out_scored.append(True)
        out_anchored.append(has_anchor)

    return {
        "inside": inside,
        "matched": matched,
        "unmatched": unmatched,
        "ignored": ignored,
        "n_matches": n_matches,
        "F_f": out_ff,
        "F_u": out_fu,
        "P": out_p,
        "R": out_r,
        "m": out_m,
        "ua": out_ua,
        "up": out_up,
        "Mw": out_mw,
        "Uaw": out_uaw,
        "scored": out_scored,
        "anchored": out_anchored,
    }


def micro(sc: dict, mask: Optional[Sequence[bool]], reading: str) -> float:
    """One F over a track's windows (Mesaros 2016's segment-based micro average): counts summed, then F."""
    if reading not in ("f", "u"):
        raise ValueError(f"reading: expected 'f' or 'u', got {reading!r}")
    for key in ("scored", "anchored", "Mw", "Uaw", "up"):
        if key not in sc:
            raise ValueError(f"sc: missing key {key!r}")
    n_w = len(sc["scored"])
    for key in ("anchored", "Mw", "Uaw", "up"):
        if len(sc[key]) != n_w:
            raise ValueError(f"sc[{key!r}]: length {len(sc[key])} != {n_w} windows")
    scored = _flags("sc['scored']", sc["scored"], n_w)
    anchored = _flags("sc['anchored']", sc["anchored"], n_w)
    keep = None if mask is None else _flags("mask", mask, n_w)
    big_m = 0.0
    big_ua = 0.0
    up = 0.0
    for i in range(n_w):
        if not scored[i]:
            continue
        if keep is not None and not keep[i]:
            continue
        if reading == "u" and not anchored[i]:
            continue
        big_m += _num(f"sc['Mw'][{i}]", sc["Mw"][i])
        big_ua += _num(f"sc['Uaw'][{i}]", sc["Uaw"][i])
        up += _num(f"sc['up'][{i}]", sc["up"][i])
    return _ratio(2.0 * big_m, 2.0 * big_m + big_ua + up)


def wrap_remainder(period: float, q: float) -> float:
    """|period - n q|, n = max(1, round(period / q)): how far a period is from a whole number of q."""
    period = _positive("period", period)
    q = _positive("q", q)
    n = max(1, round(period / q))
    return abs(period - n * q)


# ----------------------------------------------------------------------------------------------------------------
# Continuity: lock share and re-lock
# ----------------------------------------------------------------------------------------------------------------

def _stray_between(unmatched: list[float], lo: float, hi: float) -> bool:
    for u in unmatched:
        if lo <= u <= hi:
            return True
    return False


def _run_inputs(anchor_t: Any, inside: Any, matched: Any,
                unmatched: Any) -> tuple[list[float], list[bool], list[bool], list[float]]:
    at = _sorted_nums("anchor_t", anchor_t)
    ins = _flags("inside", inside, len(at))
    mat = _flags("matched", matched, len(at))
    for i in range(len(at)):
        if mat[i] and not ins[i]:
            raise ValueError(f"matched[{i}] is True for an anchor outside the span")
    un = _nums("unmatched", unmatched)
    return at, ins, mat, un


def lock_share(anchor_t: Sequence[float], inside: Sequence[bool], matched: Sequence[bool],
               unmatched: Sequence[float], k: int = 3) -> tuple[int, int]:
    """(anchors in runs of >= k consecutive matched in-span anchors with no stray inside, in-span anchors)."""
    k = _int_at_least("k", k, 1)
    at, ins, mat, un = _run_inputs(anchor_t, inside, matched, unmatched)
    in_runs = 0
    n_inside = 0
    run = 0
    prev_t = 0.0
    for i in range(len(at)):
        if not ins[i]:
            continue
        n_inside += 1
        if not mat[i]:
            if run >= k:
                in_runs += run
            run = 0
            continue
        if run > 0 and not _stray_between(un, prev_t, at[i]):
            run += 1
        else:
            if run >= k:
                in_runs += run
            run = 1
        prev_t = at[i]
    if run >= k:
        in_runs += run
    return in_runs, n_inside


def relock(anchor_t: Sequence[float], inside: Sequence[bool], matched: Sequence[bool], unmatched: Sequence[float],
           boundaries_t: Sequence[float], end: float, k: int = 3, cap: float = 30.0) -> list[Optional[dict]]:
    """Per boundary (sorted): the time from the entry anchor to the first k-anchor lock, capped."""
    k = _int_at_least("k", k, 1)
    cap = _positive("cap", cap)
    end = _num("end", end)
    at, ins, mat, un = _run_inputs(anchor_t, inside, matched, unmatched)
    bt = sorted(_nums("boundaries_t", boundaries_t))
    n = len(at)

    out: list[Optional[dict]] = []
    for b in bt:
        i0 = -1
        for i in range(n):
            if at[i] >= b:
                i0 = i
                break
        if i0 < 0 or not ins[i0]:
            out.append(None)
            continue
        a0 = at[i0]
        nxt = math.inf
        for x in bt:
            if x > a0:
                nxt = x
                break
        limit = min(nxt, end, a0 + cap)

        lock_j = -1
        j = i0
        while j < n and at[j] < limit:
            last = j + k - 1
            ok = last < n
            if ok:
                for q in range(j, last + 1):
                    if not ins[q] or not mat[q]:
                        ok = False
                        break
            if ok and _stray_between(un, at[j], at[last]):
                ok = False
            if ok:
                lock_j = j
                break
            j += 1

        if lock_j >= 0:
            out.append({"entry": a0, "i0": i0, "j": lock_j, "tau": at[lock_j] - a0, "before": lock_j - i0,
                        "locked": True, "cap": limit - a0, "entry_hit": mat[i0]})
        else:
            out.append({"entry": a0, "i0": i0, "j": None, "tau": limit - a0, "before": None,
                        "locked": False, "cap": limit - a0, "entry_hit": mat[i0]})
    return out


# ----------------------------------------------------------------------------------------------------------------
# Break predictions
# ----------------------------------------------------------------------------------------------------------------

def break_rate(pred: Sequence[float], anchor_t: Sequence[float], span: tuple[float, float],
               starts: Sequence[float], win: float = 4.0) -> tuple[int, float]:
    """(predictions inside the union of the scored windows holding no in-span anchor, the union's length in s)."""
    pr = _nums("pred", pred)
    at = _sorted_nums("anchor_t", anchor_t)
    s0, s1 = _span(span)
    st = _nums("starts", starts)
    win = _positive("win", win)

    intervals: list[tuple[float, float]] = []
    for w0 in st:
        w1 = w0 + win
        if not (w0 >= s0 and w1 <= s1):
            continue
        empty = True
        for t in at:
            if s0 <= t < s1 and w0 <= t < w1:
                empty = False
                break
        if empty:
            intervals.append((w0, w1))
    intervals.sort()

    union: list[list[float]] = []
    for lo, hi in intervals:
        if union and lo <= union[-1][1]:
            if hi > union[-1][1]:
                union[-1][1] = hi
        else:
            union.append([lo, hi])

    length = 0.0
    for lo, hi in union:
        length += hi - lo
    count = 0
    for p in pr:
        for lo, hi in union:
            if lo <= p < hi:
                count += 1
                break
    return count, length


# ----------------------------------------------------------------------------------------------------------------
# Label properties of a track
# ----------------------------------------------------------------------------------------------------------------

def _bar(t: float, beat_s: float, origin_s: float) -> int:
    return math.floor(round((t - origin_s) / (beat_s / 4)) / 16)


def four_on_the_floor(kicks: Sequence[float], beat_s: float, origin_s: float,
                      tol: float = 0.05) -> tuple[float, bool]:
    """(share of the bars with a kick that have a kick on each of their 4 beats, share >= 0.75)."""
    ks = _nums("kicks", kicks)
    beat_s = _positive("beat_s", beat_s)
    origin_s = _num("origin_s", origin_s)
    tol = _non_negative("tol", tol)
    bars: dict[int, bool] = {}
    for t in ks:
        bars[_bar(t, beat_s, origin_s)] = True
    if not bars:
        return NAN, False
    passing = 0
    for bar in sorted(bars):
        ok = True
        for j in range(4):
            beat = origin_s + (4 * bar + j) * beat_s
            hit = False
            for kt in ks:
                if abs(kt - beat) <= tol + EPS:
                    hit = True
                    break
            if not hit:
                ok = False
                break
        if ok:
            passing += 1
    share = passing / len(bars)
    return share, share >= 0.75


def anchors_per_bar(anchor_t: Sequence[float], beat_s: float, origin_s: float) -> float:
    """The mean number of anchors over the bars that hold at least one."""
    at = _nums("anchor_t", anchor_t)
    beat_s = _positive("beat_s", beat_s)
    origin_s = _num("origin_s", origin_s)
    counts: dict[int, int] = {}
    for t in at:
        b = _bar(t, beat_s, origin_s)
        counts[b] = counts.get(b, 0) + 1
    if not counts:
        return NAN
    total = 0
    for b in sorted(counts):
        total += counts[b]
    return total / len(counts)


# ----------------------------------------------------------------------------------------------------------------
# The whole score
# ----------------------------------------------------------------------------------------------------------------

def _finite_mean(values: list[float]) -> float:
    total = 0.0
    n = 0
    for v in values:
        if math.isfinite(v):
            total += v
            n += 1
    return total / n if n > 0 else NAN


def _minus(a: float, b: float) -> float:
    if math.isnan(a) or math.isnan(b):
        return NAN
    return a - b


def pattern_lock(cycles: Sequence[tuple[float, float, Sequence[float]]], anchor_t: Sequence[float],
                 boundaries_t: Sequence[float], starts: Sequence[float], end: float, h: int,
                 phases_list: Sequence[Sequence[float]], weights: Optional[Sequence[float]] = None,
                 k: int = 3, cap: float = 30.0, dontcare: Optional[Sequence[float]] = None) -> dict:
    """PL = F - F0 per window at horizon h, F0 the mean over the rotated draws; at h = 1 also re-lock and break."""
    h = _int_at_least("h", h, 1)
    if phases_list is None or isinstance(phases_list, (str, bytes)):
        raise ValueError(f"phases_list: not a sequence: {phases_list!r}")
    pred, span = predictions(cycles, h)
    real = score(anchor_t, weights, pred, span, starts, dontcare=dontcare)

    draws = []
    for phases in phases_list:
        d_pred, d_span = predictions(rotate(cycles, phases), h)
        draws.append(score(anchor_t, weights, d_pred, d_span, starts, dontcare=dontcare))

    n_w = len(real["F_f"])
    f0_f: list[float] = []
    f0_u: list[float] = []
    pl_f: list[float] = []
    pl_u: list[float] = []
    for i in range(n_w):
        vf = []
        vu = []
        for d in draws:
            vf.append(d["F_f"][i])
            vu.append(d["F_u"][i])
        mf = _finite_mean(vf)
        mu = _finite_mean(vu)
        f0_f.append(mf)
        f0_u.append(mu)
        pl_f.append(_minus(real["F_f"][i], mf))
        pl_u.append(_minus(real["F_u"][i], mu))

    out: dict[str, Any] = {"real": real, "F0_f": f0_f, "F0_u": f0_u, "PL_f": pl_f, "PL_u": pl_u, "draws": draws}
    micro_out: dict[str, dict[str, float]] = {}
    for r in ("f", "u"):
        f_real = micro(real, None, r)
        vals = []
        for d in draws:
            vals.append(micro(d, None, r))
        f0 = _finite_mean(vals)
        micro_out[r] = {"F": f_real, "F0": f0, "PL": _minus(f_real, f0)}
    out["micro"] = micro_out
    if h == 1:
        out["relock"] = relock(anchor_t, real["inside"], real["matched"], real["unmatched"], boundaries_t, end,
                               k=k, cap=cap)
        relock_null = []
        for d in draws:
            relock_null.append(relock(anchor_t, d["inside"], d["matched"], d["unmatched"], boundaries_t, end,
                                      k=k, cap=cap))
        out["relock_null"] = relock_null
        out["lock_share"] = lock_share(anchor_t, real["inside"], real["matched"], real["unmatched"], k=k)
        kept = list(pred)
        for t in real["ignored"]:  # each ignored time removed once
            for i in range(len(kept)):
                if kept[i] == t:
                    del kept[i]
                    break
            else:
                raise ValueError(f"ignored prediction {t} not among the predictions")
        out["break"] = break_rate(kept, anchor_t, span, starts)
    return out
