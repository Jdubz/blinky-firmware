"""L1 for the phase filter (plan 4.17): the reference on synthetic event sequences and patterns at a known period, no
harness. Expectations are derived here; each must-fail mutant runs the real reference with one rule changed.

  Bayes           the event and no-event moments equal the exact posterior's (quadrature), within 1e-9
  on the slots    phi within 0.1 frame of the truth after 8 cycles; V falls from V0 and settles
  a missing hit   the absence moves phi back before the slot and forward after it (the sign the no-event shift gives);
                  V is larger at the next slot than with the hit
  a 40 ms step    4f's stability rule: residual within 1 frame from the 5th event, overshoot at most 1 frame
  random events   V's median at least twice its settled value on the slots (a fit measure, not a lock detector)
  the bound       no events for 300 s: V stops at P^2 / 12
  a far event     beyond 4 sd of every slot: phi moves by under 0.1 frame
  a 10 s gap      V grows; events back 4 frames off the old grid: within 1 frame by the 2nd cycle
  re-anchoring    the same pattern rotated: no predicted slot time moves by more than 0.15 frame
  A7's fold       the fold's peak moving inside the template (emulated): the stability rule still holds
  cycles          a forward crossing reports once, a backward one skips the next, a restart sets phi and V and drops
                  the old period's template
  the template    peaks >= 0.5 on the circle, the 16 highest
  causality       changing events after frame f changes nothing at or before f
  the trace       every line kind parses back
  size            the state a port would hold: 36 B (88 B with a cached template)
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import phase_filter_ref as R

P = 29.296875               # 128 BPM in frames
NB = 29                     # the pattern's bins at that period (the integer period)


def one_slot(nb: int = NB) -> np.ndarray:
    p = np.zeros(nb)
    p[0] = 1.0
    return p


def started(pattern=None, period: float = P, target: float = 0.0, **kw) -> R.PhaseFilter:
    """A filter restarted at `target` by a jump decision at frame 0, with `pattern` (one slot at bin 0 by default)."""
    pf = R.PhaseFilter(**kw)
    pf.decision(0, target, period, True)
    pf.set_pattern(0, one_slot() if pattern is None else pattern)
    return pf


def drive(pf: R.PhaseFilter, events, n_frames: int, start: int = 1, patterns: dict | None = None):
    """Frames start..start+n_frames-1, an event on each frame in `events`; patterns: {frame: (pattern, moved frames)}
    applied after that frame. Returns (phi per frame, V per frame, residuals at events: (frame, nearest slot distance
    before the update))."""
    ev = set(int(e) for e in events)
    phi, var, res = [], [], []
    for f in range(start, start + n_frames):
        if f in ev:
            ph = pf.phi + 1.0 / pf.period
            res.append((f, R.nearest_slot(ph - math.floor(ph), pf.u, pf.period)))
        pf.frame(f, 1, f in ev)
        if patterns and f in patterns:
            pat, moved = patterns[f]
            pf.set_pattern(f, pat, moved)
        phi.append(pf.phi)
        var.append(pf.V)
    return np.array(phi), np.array(var), np.array(res).reshape(-1, 2)


def grid_events(n_cycles: int, offset: float = 0.0, period: float = P, first: int = 1, drop=()) -> list[int]:
    """Event frames on the grid k * period (+ offset), rounded to frames, for k = first..n_cycles."""
    return [int(round(k * period + offset)) for k in range(first, n_cycles + 1) if k not in drop]


def stable(res: np.ndarray, t_step: int, sign: float) -> tuple[float, float]:
    """4f's stability rule on residuals after a step at frame t_step of the given sign: (worst |residual| from the 5th
    event after the step, the worst residual of the opposite sign after the step)."""
    after = res[res[:, 0] > t_step, 1]
    return float(np.abs(after[4:]).max()), float(max(0.0, -sign * after.min() if sign > 0 else after.max()))


# --- the update is Bayes -----------------------------------------------------------------------------------------------


def quadrature(V, d, lam, event, lam0=R.LAMBDA0, v=R.V_SLOT):
    """The exact posterior's mean and variance: prior N(0, V) times the frame's likelihood, by the trapezoid rule on a
    fine grid. A true phase x frames past the mean puts slot i (at offset d_i) d_i - x from it."""
    x = np.linspace(-14 * math.sqrt(V), 14 * math.sqrt(V), 200001)
    prior = np.exp(-0.5 * x * x / V)
    h = lam0 + sum(l * np.exp(-0.5 * (di - x) ** 2 / v) / math.sqrt(2 * math.pi * v) for di, l in zip(d, lam))
    post = prior * (h if event else 1.0 - h)
    z = np.trapezoid(post, x)
    m = np.trapezoid(post * x, x) / z
    return m, np.trapezoid(post * (x - m) ** 2, x) / z


CASES = [
    (0.3, [0.4], [1.0]),
    (2.0, [-1.5], [0.8]),
    (0.8, [0.0], [1.0]),
    (1.2, [1.0, 3.5, -2.0], [1.0, 0.6, 0.7]),
    (4.0, [29.0, 0.7, -28.6], [1.0, 1.0, 1.0]),   # copies across the wrap
    (0.5, [], []),                                 # the background alone
]


@pytest.mark.parametrize("V,d,lam", CASES)
@pytest.mark.parametrize("event", [True, False])
def test_update_is_bayes(V, d, lam, event):
    m = R.observe(V, np.array(d, float), np.array(lam, float), event)
    qm, qv = quadrature(V, d, lam, event)
    assert m.shift == pytest.approx(qm, abs=1e-9)
    assert m.var == pytest.approx(qv, abs=1e-9)


def test_mutant_euler_step_fails_bayes():
    """Cannon's Euler step at dt = 1 frame leaves out 1 / (1 - Lambda): off where the hazard is large."""
    V, d, lam = 0.8, np.array([0.6]), np.array([1.0])
    m = R.observe(V, d, lam, False, euler=True)
    qm, _ = quadrature(V, d, lam, False)
    assert m.hazard > 0.2
    assert abs(m.shift - qm) > 1e-3


def test_no_event_shift_signs():
    """Derived: the no-event shift is -sum Lam_i gain d_i / (1 - Lam): a slot ahead (d > 0) pushes the phase back, one
    behind pushes it forward, one at the mean doesn't move it but widens it."""
    V, lam = 0.5, np.array([1.0])
    assert R.observe(V, np.array([1.0]), lam, False).shift < 0
    assert R.observe(V, np.array([-1.0]), lam, False).shift > 0
    at = R.observe(V, np.array([0.0]), lam, False)
    assert at.shift == 0.0 and at.var > V


# --- on the slots, a missing hit, a step --------------------------------------------------------------------------------


def test_events_on_the_slots_lock_and_settle():
    """Events on the grid, the filter started 3 frames late: phi within 0.1 frame of the truth after 8 cycles (the
    frame grid's rounding sets the floor), and V falls from V0 and settles (the last cycles' post-event V within 10%: the events' rounding to frames)."""
    pf = started(target=-3.0 / P)
    ev = grid_events(40)
    phi, var, res = drive(pf, ev, 40 * int(P) + 40)
    assert np.abs(res[8:, 1]).max() < 0.6     # the frame grid: events land within half a frame of the true times
    # the phase against the truth (phi 0 at k * P): mean residual over cycles 8+ within 0.1 frame
    assert abs(float(np.mean(res[8:, 1]))) < 0.1
    post = [var[e - 1] for e in ev[-5:]]       # V just after each of the last events (index = frame - 1)
    assert max(post) < R.V0 / 4
    assert (max(post) - min(post)) / max(post) < 0.1   # the events' frame rounding moves it a little


def test_missing_hit_moves_the_phase_and_widens_it():
    """One beat-1 event dropped (cycle 20): the absence moves phi (its per-frame steps differ from 1 / P around the slot,
    back before it, forward after it), and V at the next slot is larger than with the hit."""
    with_hit, without = started(), started()
    ev = grid_events(30)
    drop = grid_events(30, drop=[20])
    phi_w, var_w, _ = drive(with_hit, ev, 30 * int(P) + 40)
    phi_o, var_o, _ = drive(without, drop, 30 * int(P) + 40)
    e20 = int(round(20 * P))
    step = np.diff(phi_o)
    step[step < -0.5] += 1.0
    around = step[e20 - 4:e20 + 4] - 1.0 / P   # index i is the step into frame i + 2
    assert around.min() < -1e-3 and around.max() > 1e-3
    e21 = int(round(21 * P))
    assert var_o[e21 - 2] > var_w[e21 - 2]


def test_mutant_without_absences_fails_the_missing_hit():
    pf = started(absences=False)
    drop = grid_events(30, drop=[20])
    phi, _, _ = drive(pf, drop, 30 * int(P) + 40)
    e20 = int(round(20 * P))
    step = np.diff(phi)
    step[step < -0.5] += 1.0
    assert np.abs(step[e20 - 4:e20 + 4] - 1.0 / P).max() < 1e-9   # nothing learnt from the absence


@pytest.mark.parametrize("shift", [2.5, -2.5])
def test_a_40_ms_step_is_followed_without_overshoot(shift):
    """Events 2.5 frames (40 ms) off the grid from cycle 20: 4f's stability rule."""
    pf = started()
    ev = grid_events(19) + grid_events(50, offset=shift, first=20)
    _, _, res = drive(pf, ev, 50 * int(P) + 40)
    t = int(round(20 * P)) - 1
    worst, over = stable(res, t, math.copysign(1.0, shift))
    assert worst <= 1.0 and over <= 1.0, (worst, over, res[res[:, 0] > t, 1][:8])


def test_mutant_fixed_gain_fails_v_falls():
    pf = started(fixed_gain=0.3)
    _, var, _ = drive(pf, grid_events(20), 20 * int(P))
    assert var[-1] >= R.V0     # no variance: never surer than at the start


# --- random events, the bound, a far event, a gap -----------------------------------------------------------------------


def test_random_events_keep_v_up():
    rng = np.random.default_rng(0)
    n = int(60 * R.FPS)
    ev = np.flatnonzero(rng.random(n) < 7.5 / R.FPS) + 1
    pf = started()
    _, var, _ = drive(pf, ev, n)
    locked = started()
    _, var_l, _ = drive(locked, grid_events(int(n / P) - 1), n)
    assert np.median(var[1000:]) >= 2.0 * np.median(var_l[1000:])


@pytest.mark.parametrize("cap", [True, False])
def test_v_stops_at_its_bound(cap):
    """No template and no events for 300 s: V reaches P^2 / 12 and stops there. The mutant without the cap passes it."""
    pf = R.PhaseFilter(cap=cap)
    pf.decision(0, 0.0, P, True)
    _, var, _ = drive(pf, [], int(300 * R.FPS))
    if cap:
        assert var.max() == pytest.approx(P * P / 12.0) and var[-1] == pytest.approx(P * P / 12.0)
    else:
        assert var[-1] > P * P / 12.0


@pytest.mark.parametrize("lam0", [R.LAMBDA0, 0.0])
def test_a_far_event_is_background(lam0):
    """After 20 locked cycles, one extra event more than 4 sd from every slot moves phi by under 0.1 frame. Without the
    background (the mutant, lam0 = 0) the nearest slot takes it."""
    pf, ref = started(lam0=lam0), started(lam0=lam0)
    ev = grid_events(20)
    drive(pf, ev, 20 * int(P) + 4)
    drive(ref, ev, 20 * int(P) + 4)   # both up to frame 20 P + 4
    f = int(round(20 * P)) + 14                 # mid-cycle
    for g in range(20 * int(P) + 5, f):
        pf.frame(g, 1, False)
        ref.frame(g, 1, False)
    ph = pf.phi + 1.0 / P
    d = (ph - round(ph)) * P
    sd = math.sqrt(pf.V + pf.v_slot + R.SIGMA2)
    assert abs(d) > 4 * sd, (d, sd)
    pf.frame(f, 1, True)
    ref.frame(f, 1, False)
    moved = abs(pf.phi - ref.phi) * P
    if lam0 > 0:
        assert moved < 0.1
    else:
        assert moved > 0.5


def test_after_a_10_s_gap_events_back_off_the_grid_are_followed():
    """20 cycles, 10 s without events (V grows), then events 4 frames (64 ms) off the old grid: within 1 frame of them by
    the 2nd cycle."""
    pf = started()
    gap = int(round(10 * R.FPS / P))
    ev = grid_events(20) + grid_events(60, offset=4.0, first=21 + gap)
    _, var, res = drive(pf, ev, 60 * int(P) + 40)
    back = int(round((21 + gap) * P))
    assert var[back - 2] > var[int(round(20 * P))] + 2.0
    after = res[res[:, 0] >= back, 1]
    assert np.abs(after[1:6]).max() <= 1.0, after[:6]


def test_mutant_without_copies_misses_an_event_before_the_wrap():
    """An event a frame before bin 0 pulls phi forward toward the slot across the wrap; held on one cycle only (the
    mutant) the slot is a cycle away and the event is background."""
    out = {}
    for name, cp in (("ok", R.COPIES), ("mutant", (0,))):
        pf = started(copies=cp)
        drive(pf, grid_events(10), 10 * int(P) + 10)
        f = int(round(11 * P)) - 2
        while (pf.phi + 1.0 / P) % 1.0 < 0.9:
            pf.frame(f, 1, False)
            f += 1
        before = pf.phi + 1.0 / P
        pf.frame(f, 1, True)
        moved = (pf.phi - before) % 1.0
        out[name] = moved if moved < 0.5 else moved - 1.0
    assert out["ok"] * P > 0.2
    assert abs(out["mutant"]) * P < 0.05


# --- re-anchoring -------------------------------------------------------------------------------------------------------


def next_slot_time(pf: R.PhaseFilter, frame: int) -> float:
    """The absolute frame of the next slot the filter predicts after `frame`."""
    ahead = ((pf.u - pf.phi) % 1.0) * pf.period
    return frame + float(ahead.min())


@pytest.mark.parametrize("reanchor", [True, False])
def test_rotation_moves_no_prediction(reanchor):
    """Two slots (bins 0 and 11); the pattern rotated by 5 bins (bin 0 moved 5 frames, the rotation's move) with no new
    events: every predicted slot time stays within 0.15 frame (the alignment's 0.1-frame grid, laid over events the
    filter places about 0.1 frame early: the absences' own pull, plan 4.17). Without re-anchoring (the mutant) they
    move."""
    per = float(NB)                       # an integer period: the events sit exactly on the slots
    pat = np.zeros(NB)
    pat[0], pat[11] = 1.0, 0.8
    pf = started(pattern=pat, period=per, reanchor=reanchor)
    drive(pf, sorted(grid_events(12, period=per) + grid_events(12, offset=11.0, period=per)), 12 * NB + 3)
    f = 12 * NB + 3
    before = sorted(((pf.u - pf.phi) % 1.0) * per)
    pf.set_pattern(f, np.roll(pat, -5), 5.0)
    after = sorted(((pf.u - pf.phi) % 1.0) * per)
    if reanchor:
        assert np.allclose(before, after, atol=0.15), (before, after)
    else:
        assert not np.allclose(before, after, atol=0.5)


def winsorized_fold(n: int, new_bin: int, nb: int = NB) -> tuple[np.ndarray, bool]:
    """The tracker's pattern fold (updatePlpAnalysis) over 12 epochs n cycles after A7's step, emulated on clean
    epochs: a kick at bin 0 in the older epochs, at new_bin in the newest n; recency weights exp(-0.2 k), the most extreme
    epoch dropped each way per bin (Winsorized), the CV blend toward the fold mean, min-max normalized. And whether the
    accent fold (the same epochs, weighted, not Winsorized) has its peak at new_bin yet. Its new peak stays under 0.5
    for 2 cycles and the rotation follows at the 4th: by then the filter has taken most of the step from the events."""
    w = np.exp(-0.2 * np.arange(12))
    ep = np.zeros((12, nb))
    for k in range(12):
        ep[k, new_bin if k < n else 0] = 1.0
    mean, var = np.zeros(nb), np.zeros(nb)
    for j in range(nb):
        v = ep[:, j]
        keep = np.ones(12, bool)
        keep[int(np.argmin(v))] = False
        keep[int(np.argmax(v))] = False
        if int(np.argmin(v)) == int(np.argmax(v)):
            keep[:] = True
            keep[int(np.argmin(v))] = False
        mean[j] = (v[keep] * w[keep]).sum() / w[keep].sum()
        var[j] = max(0.0, (v[keep] ** 2 * w[keep]).sum() / w[keep].sum() - mean[j] ** 2)
    cv = np.where(mean > 0.01, np.sqrt(var) / np.maximum(mean, 1e-12), 1.0)
    rel = 1.0 / (1.0 + cv * cv)
    p = mean * rel + mean.mean() * (1.0 - rel)
    return (p - p.min()) / (p.max() - p.min()), bool(w[:n].sum() > w[n:].sum())


def fold_patterns(t_step: int, n_cycles: int, new_bin: int = 3, nb: int = NB) -> dict:
    """A7's patterns, emulated (winsorized_fold): one every 6 frames from the step, rotated to the accent (bin 0 at
    new_bin once the accent fold moves there). {frame: (pattern, the rotation's move of bin 0, frames)}."""
    out, rotated = {}, False
    for f in range(t_step, t_step + int(n_cycles * P), 6):
        p, acc_new = winsorized_fold(min(12, int((f - t_step) / P) + 1), new_bin, nb)
        moved = 0.0
        if acc_new and not rotated:
            rotated, moved = True, new_bin * P / nb
        out[f] = (np.roll(p, -new_bin) if rotated else p, moved)
    return out


@pytest.mark.parametrize("align", [True, False])
def test_the_fold_moving_inside_the_template_is_not_counted_twice(align):
    """Events 2.5 frames late from cycle 20 while the template follows the emulated fold: the stability rule holds when
    each new template is laid over the recent events; re-anchored by the rotation alone (the mutant) it overshoots."""
    t = int(round(20 * P)) - 1
    pats = fold_patterns(t, 30)
    off = 2.5                    # A7's 40 ms; the fold's bins are whole frames, so its new peak is at 3 (A7's run: 2.9)
    pf = started(align=align)
    ev = grid_events(19) + grid_events(50, offset=off, first=20)
    _, _, res = drive(pf, ev, 50 * int(P) + 40, patterns=pats)
    worst, over = stable(res, t, 1.0)
    if align:
        assert worst <= 1.0 and over <= 1.0, (worst, over, res[res[:, 0] > t, 1][:10])
    else:
        assert worst > 1.0 or over > 1.0, (worst, over)


# --- cycles, restarts, the template, causality, the trace ---------------------------------------------------------------


def test_cycles_report_forward_crossings_once_and_skip_after_a_backward_one():
    pf = started(target=0.9)
    pf.frame(1, 3, False)                  # 0.9 + 3 / P crosses 1: one report
    assert len(pf.reports) == 1
    r = pf.reports[0]
    assert r.frame == 1 and r.back == pytest.approx(((0.9 + 3 / P) - 1.0) * P) and r.period == P
    pf._move(2, -0.2)                      # back across 0: skip the next forward crossing
    assert pf.skip
    pf._move(3, 0.3)
    assert len(pf.reports) == 1 and not pf.skip
    pf._move(4, 1.0)
    assert len(pf.reports) == 2


def test_mutant_without_the_skip_double_reports():
    class NoSkip(R.PhaseFilter):
        def _move(self, frame, dphi):
            super()._move(frame, dphi)
            self.skip = False
    pf = NoSkip()
    pf.decision(0, 0.05, P, True)
    pf.set_pattern(0, one_slot())
    pf._move(1, -0.1)
    pf._move(2, 0.2)
    assert len(pf.reports) == 1            # the reference reports none here: the mutant reports the re-crossing


def test_a_jump_restarts_at_the_target():
    pf = started()
    drive(pf, grid_events(10), 10 * int(P))
    pf.decision(400, 0.37, 2 * P, True)
    assert pf.phi == pytest.approx(0.37) and pf.V == R.V0 and pf.period == 2 * P and pf.fresh and pf.recent == []
    assert len(pf.u) == 0 and len(pf.pattern) == NB
    pf.decision(406, 0.9, 2 * P * 1.01, False)
    assert pf.phi == pytest.approx(0.37) and pf.period == pytest.approx(2 * P * 1.01)


@pytest.mark.parametrize("drop", [True, False])
def test_a_jump_drops_the_old_periods_template(drop):
    """A bar-long pattern (176 bins, 16 peaks) at a bar period, then a jump to a beat: until the next pattern the filter
    holds no template (the old one's 16 slots in one beat would overlap past a probability). The mutant keeps it."""
    bar = np.zeros(176)
    bar[::11] = np.linspace(1.0, 0.6, 16)
    pf = started(pattern=bar, period=176.0, drop_on_jump=drop)
    drive(pf, grid_events(3, period=176.0), 3 * 176)
    pf.decision(3 * 176 + 1, 0.0, 11.0, True)
    assert len(pf.pattern) == 176                      # the reports keep the tracker's pattern
    if drop:
        assert len(pf.u) == 0
        drive(pf, [], 30, start=3 * 176 + 2)
    else:
        with pytest.raises(ValueError):
            drive(pf, [], 30, start=3 * 176 + 2)


def test_template_slots():
    p = np.array([1.0, 0.2, 0.6, 0.6, 0.1, 0.49, 0.3, 0.55, 0.9])
    u, lam = R.slots(p)
    # local maxima >= 0.5 on the circle: bin 0 (1.0 > 0.9 and > 0.2), bin 3 (0.6 >= 0.6, > 0.1), bin 8? (0.9 > 0.55
    # but 0.9 < 1.0 on its right: not a peak); bin 2 ties with bin 3 to its right (not > it)
    assert list(np.round(u * len(p)).astype(int)) == [0, 3]
    assert list(lam) == [1.0, 0.6]
    many = np.zeros(80)
    many[::4] = np.linspace(0.5, 1.0, 20)
    u, lam = R.slots(many)
    assert len(u) == R.MAX_SLOTS and lam.min() == pytest.approx(many[::4][4])


def test_causality():
    ev = grid_events(30)
    a, b = started(), started()
    phi_a, var_a, _ = drive(a, ev, 30 * int(P))
    late = [e for e in ev if e <= 600] + [e + 3 for e in ev if e > 600]
    phi_b, var_b, _ = drive(b, late, 30 * int(P))
    k = 600 - 1
    assert np.array_equal(phi_a[:k], phi_b[:k]) and np.array_equal(var_a[:k], var_b[:k])
    assert not np.array_equal(phi_a, phi_b)


def test_trace_parses(tmp_path):
    p = tmp_path / "pt.csv"
    p.write_text("D,164,0.57980978488922119,29.216068267822266,1\n"
                 "A,165,145.20000000000002,1,4,1,0.5,0.25,0\n"
                 "F,165,0.6,29.216068,3\n"
                 "S,165,3,1,0,0.7\n")
    tr = R.read_phase_trace(p)
    assert tr[0] == ("D", 164, 0.57980978488922119, 29.216068267822266, True)
    assert tr[1][:4] == ("A", 165, 145.20000000000002, True) and list(tr[1][4]) == [1, 0.5, 0.25, 0]
    assert tr[2] == ("F", 165, 0.6, 29.216068, 3)
    assert tr[3][:2] == ("S", 165) and list(tr[3][2]) == [1, 0, 0.7]
    p.write_text("X,1,2\n")
    with pytest.raises(ValueError):
        R.read_phase_trace(p)


def test_state_size():
    """The derived size a port would add to rsBytes (plan 4.17): 36 B reading the template from plpPattern_, 88 B with
    a cached 16-slot template."""
    assert R.struct_bytes(R.STATE) == 36
    assert R.struct_bytes(R.STATE + R.TEMPLATE_CACHE) == 88
