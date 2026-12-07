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
  re-anchoring    the same pattern rotated: no predicted slot time moves by more than 0.05 frame (the grid's step)
  A7's fold       the fold's peak moving inside the template (emulated): the stability rule still holds
  precision 0.25  three random events per kick, the template re-supplied every analysis (6 frames): the phase error's
                  sd within the events' own timing sd (review 2026-12-07; aligning every pattern fails it)
  the rates       lam_i from S3 on the same events (S3Timeline's reading, known answers); a fold peak the kick events
                  don't fill costs at most 15% of the phase error's sd (the fold's heights as lam fail it); lambda_0
                  online within 10% of the background rate outside the slots
  a period change without a jump keeps the frames since bin 0: the next residual equals the settled one
  the fold's grid  patterns sampled on whole frames that slide against a fractional period, rotated by a noisy accent
                  estimate: the residuals' sd within 10% of an exact estimate's (anchoring at the trace's bin0 fails it)
  cycles          a forward crossing reports once, a backward one skips the next, a restart sets phi and V and drops
                  the old period's template
  the template    peaks >= 0.5 on the circle, the 16 highest
  causality       changing events after frame f changes nothing at or before f
  the trace       every line kind parses back
  size            the state a port would hold: 44 B (96 B with a cached template)
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import phase_filter_ref as R
import repetition as REP

P = 29.296875               # 128 BPM in frames
NB = 29                     # the pattern's bins at that period (the integer period)


def one_slot(nb: int = NB) -> np.ndarray:
    p = np.zeros(nb)
    p[0] = 1.0
    return p


def started(pattern=None, period: float = P, target: float = 0.0, **kw) -> R.PhaseFilter:
    """A filter restarted at `target` by a jump decision at frame 0, with `pattern` (one slot at bin 0 by default). The
    synthetic events come on every pass of every slot, so each slot's rate is 1 (lam_fixed; S3 would learn it)."""
    kw.setdefault("lam_fixed", 1.0)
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
    """Two slots (bins 0 and 11); the pattern rotated by 5 bins (bin 0 moved 5 frames, a whole-bin move, so the new
    template is laid over the recent events) with no new events: every predicted slot time stays within 0.05 frame
    (the alignment's grid; the events, kept in the filter's current frame, sit on the slots). Without re-anchoring (the
    mutant) they move."""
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
        assert np.allclose(before, after, atol=0.05), (before, after)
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


FOLD_VARIANTS = {"ok": {}, "rotation alone": {"align": False}, "arrival phases": {"recent_follow": False},
                 "align always": {"align_always": True}}


@pytest.mark.parametrize("variant", FOLD_VARIANTS)
def test_the_fold_moving_inside_the_template_is_not_counted_twice(variant):
    """Events 2.5 frames late from cycle 20 while the template follows the emulated fold: the stability rule holds when
    the template the rotation moves by whole bins is laid over the recent events, as the filter now places them. Must
    fail: re-anchored by the rotation alone (it overshoots); the events kept at their arrival phases (moved by re-anchors
    only, as first built: the alignment double-counts the filter's own corrections); every pattern aligned."""
    t = int(round(20 * P)) - 1
    pats = fold_patterns(t, 30)
    off = 2.5                    # A7's 40 ms; the fold's bins are whole frames, so its new peak is at 3 (A7's run: 2.9)
    pf = started(**FOLD_VARIANTS[variant])
    ev = grid_events(19) + grid_events(50, offset=off, first=20)
    _, _, res = drive(pf, ev, 50 * int(P) + 40, patterns=pats)
    worst, over = stable(res, t, 1.0)
    print(variant, f"worst {worst:.2f}, overshoot {over:.2f}")
    if variant == "ok":
        assert worst <= 1.0 and over <= 1.0, (worst, over, res[res[:, 0] > t, 1][:10])
    else:
        assert worst > 1.0 or over > 1.0, (worst, over)


def fold_trace(f: int, A: float, rng, noise: float, nb: int = NB, width: float = 0.8):
    """The tracker's A line at frame f, emulated for kicks at A + k P (P fractional): the fold sampled at whole frames of
    the newest epoch (bins f - (nb - 1) + j), the accent's sub-bin estimate (the parabola's vertex, plus uniform noise of
    +-noise frames), the pattern rotated circularly by the estimate's whole bins, and bin0 = the snapshot's frame less
    the bins plus the estimate (updatePlpAnalysis's hook). Returns (bin0, the rotated pattern)."""
    x = f - (nb - 1) + np.arange(nb)
    k = np.round((x - A) / P)
    pat = np.exp(-0.5 * ((x - (A + k * P)) / width) ** 2)
    j = int(np.argmax(pat))
    a, b, c = pat[j - 1], pat[j], pat[(j + 1) % nb]
    acc = j + 0.5 * (a - c) / (a - 2 * b + c) + rng.uniform(-noise, noise)
    shift = int(acc + 0.5) % nb
    return f - (nb - 1) + acc, np.roll(pat, -shift)


def slide_residuals(seed: int, noise: float, n: int = 120, A: float = 0.37, **kw) -> np.ndarray:
    """Residuals at kick events (on frames: the kicks rounded) with the tracker's A lines emulated every 6 frames."""
    rng = np.random.default_rng(seed)
    ev = {int(round(A + k * P)) for k in range(1, n + 1)}
    pf = started(**kw)
    res = []
    for f in range(1, int(n * P)):
        if f in ev:
            ph = pf.phi + 1.0 / pf.period
            res.append(R.nearest_slot(ph - math.floor(ph), pf.u, pf.period))
        pf.frame(f, 1, f in ev)
        if f % 6 == 0 and f > 2 * P:
            pf.analysis(f, *fold_trace(f, A, rng, noise))
    return np.asarray(res[len(res) // 4:])


@pytest.mark.parametrize("whole", [True, False])
def test_the_folds_grid_and_the_accents_noise_dont_move_the_phase(whole):
    """Kicks at a fractional phase of a fractional period (128 BPM); the analyses' patterns are the fold sampled on the
    newest epoch's whole frames (a grid that slides against the music by the period's fraction every epoch), rotated by
    the accent estimate's whole bins, with the estimate's sub-bin noise (+-0.3 frame, the bin0 moves measured on A7 when
    the accent doesn't move). The residuals' sd is at most 10% above the run with an exact estimate (the events' own
    rounding to frames). Anchored at the trace's bin0 with whole-bin slots (the mutant, as first built) every analysis
    moves the phase by the estimate's noise: more than 25% above."""
    sd0 = np.mean([np.std(slide_residuals(s, 0.0, whole_bins=whole)) for s in range(4)])
    sd = np.mean([np.std(slide_residuals(s, 0.3, whole_bins=whole)) for s in range(4)])
    print(f"whole bins {whole}: residual sd {sd:.3f} with the noise, {sd0:.3f} without")
    if whole:
        assert sd <= 1.10 * sd0
    else:
        assert sd > 1.25 * sd0


# --- events of low precision, the rates -----------------------------------------------------------------------------------


JITTER = 0.5
NOISE_SD = math.sqrt(JITTER ** 2 + 1.0 / 12.0)   # the events' own timing sd: the jitter and the frame grid's rounding


def s3_on(events, period: float, n_cycles: int) -> R.S3Timeline:
    """S3 (repetition.Repetition) learnt causally on `events` over cycles at k * period, k = 1..n_cycles: the state
    after each cycle, read from its end on (the chip's S3 runs on the tracker's cycles; here the truth's)."""
    nb = REP.n_bins(period / R.FPS)
    rep = REP.Repetition(nb, period / R.FPS, None)
    e = np.asarray(sorted(events), float) / R.FPS
    out = []
    for k in range(1, n_cycles):
        rep.step(REP.cycle_hits(e, k * period / R.FPS, period / R.FPS, nb))
        out.append(R.S3State(int(math.ceil((k + 1) * period - 0.5 * period / nb)), (k + 1) * period, period,
                             rep.p().copy()))
    return R.S3Timeline(out)


def noisy_stream(seed: int, per_kick: float, n: int = 200, jitter: float = JITTER) -> list[int]:
    """Kicks on the grid k * P with Gaussian jitter (sd `jitter` frames), plus per_kick uniformly random events per kick
    (precision 1 / (1 + per_kick), as techno-minimal-01's kick events, 0.25)."""
    rng = np.random.default_rng(seed)
    ev = {int(round(k * P + rng.normal(0.0, jitter))) for k in range(1, n + 1)}
    ev |= {int(x) for x in rng.uniform(P, n * P, int(per_kick * n))}
    return sorted(ev)


def phase_error(pf: R.PhaseFilter, ev, pattern, n: int = 200) -> np.ndarray:
    """The filter's phase against the truth (bin 0 at k * P), frames, over the last three quarters, with the pattern
    re-supplied every 6 frames (an analysis about 10 times a second, the rotation's move 0)."""
    pats = {f: (pattern, 0.0) for f in range(6, n * int(P), 6)}
    phi, _, _ = drive(pf, ev, n * int(P), patterns=pats)
    f = np.arange(1, 1 + len(phi))
    d = phi - (f / P) % 1.0
    d -= np.floor(d + 0.5)
    return d[len(d) // 4:] * P


@pytest.mark.parametrize("seed", range(4))
def test_events_of_precision_a_quarter(seed):
    """Three random events per kick (precision 0.25), the kicks jittered by half a frame, one slot, the template
    re-supplied every analysis and lam from S3 on the same events: the phase error's sd is within the events' own
    timing sd (NOISE_SD, 0.58 frame)."""
    ev = noisy_stream(seed, 3.0)
    pf = started(lam_fixed=None, lam_source=s3_on(ev, P, 200))
    sd = float(np.std(phase_error(pf, ev, one_slot())))
    print(f"seed {seed}: phase error sd {sd:.2f} frames (bar {NOISE_SD:.2f}); lam {np.round(pf.lam, 2)}, "
          f"lambda_0 {pf.lam0_now() * R.FPS:.2f}/s, aligned {pf.aligned}")
    assert sd <= NOISE_SD


def test_mutant_aligning_every_pattern_fails_precision_a_quarter():
    """Aligning every pattern (as first built: a second phase estimator re-fit to the last 8 events about 10 times a
    second, moving phi by the whole fit regardless of V; review 2026-12-07: 3.8 frames) fails the bar: the mean sd over
    the four seeds is above it."""
    sds = []
    for seed in range(4):
        ev = noisy_stream(seed, 3.0)
        pf = started(lam_fixed=None, lam_source=s3_on(ev, P, 200), align_always=True)
        sds.append(float(np.std(phase_error(pf, ev, one_slot()))))
    print("align always: sd", np.round(sds, 2))
    assert np.mean(sds) > NOISE_SD, sds


@pytest.mark.parametrize("heights", [False, True])
def test_a_fold_peak_the_kicks_dont_fill(heights):
    """The fold (bass flux) peaks at bin 10 as high as at the kicks' bin 0, but only the random events (three per kick)
    come there. With lam from S3 on the events (about 0.4 there: the random events' own rate per pass) the phase
    error's sd is at most 15% above the one-slot template's on the same stream. The fold's heights as lam (the mutant,
    as first built: 1 at both) let every random event near bin 10 pull the phase as a kick would."""
    pat = one_slot()
    pat[10] = 1.0
    two, one = [], []
    for seed in range(4):
        ev = noisy_stream(seed, 3.0)
        tl = s3_on(ev, P, 200)
        kw = {"lam_heights": True} if heights else {"lam_fixed": None, "lam_source": tl}
        two.append(float(np.std(phase_error(started(pattern=pat, **kw), ev, pat))))
        one.append(float(np.std(phase_error(started(lam_fixed=None, lam_source=tl), ev, one_slot()))))
    ratio = np.mean(two) / np.mean(one)
    print(f"lam from {'the heights' if heights else 'S3'}: sd {np.mean(two):.3f} against one slot's {np.mean(one):.3f}"
          f" ({ratio:.2f}x)")
    if heights:
        assert ratio > 1.15
    else:
        assert ratio <= 1.15


@pytest.mark.parametrize("online", [True, False])
def test_lambda0_is_the_background_rate(online):
    """Events on the slot every pass plus uniformly random ones at 4 a second: after 60 s lambda_0 is within 10% of
    the random events' rate per frame (the half-life's prior weight is about 5%). Held at its prior (the mutant) it
    stays at one in 2 s."""
    rng = np.random.default_rng(3)
    n = int(60 * R.FPS / P)
    rate = 4.0 / R.FPS
    rnd = set(np.flatnonzero(rng.random(n * int(P)) < rate) + 1)
    ev = sorted(set(grid_events(n)) | rnd)
    pf = started(lam0_online=online)
    drive(pf, ev, n * int(P))
    # the random events per frame actually drawn (a frame holds at most one event)
    want = len(rnd) / (n * int(P))
    got = pf.lam0_now()
    print(f"lambda_0 {got * R.FPS:.2f}/s against {want * R.FPS:.2f}/s")
    if online:
        assert abs(got / want - 1.0) <= 0.10
    else:
        assert got == R.LAMBDA0


def test_s3_reading_known_answers():
    """S3Timeline.lam: the state in force (the last at or before the frame); a slot reads S3's p with the +-1-bin
    tolerance at its bin (bins centred at start + b cycle / nb); a template twice S3's cycle reads one position per
    pass, an S3 cycle twice the template's the mean of its two; outside the family, or before any state, nothing."""
    p = np.full(8, 0.1)
    p[2], p[6] = 0.9, 0.5
    tl = R.S3Timeline([R.S3State(100, 96.0, 16.0, p), R.S3State(200, 192.0, 16.0, np.full(8, 0.3))])
    assert tl.index(99) == -1 and tl.index(100) == 0 and tl.index(199) == 0 and tl.index(200) == 1
    assert tl.lam(-1, np.array([0.0]), 16.0) is None
    at = 96.0 + np.array([4.0, 6.0, 8.0, 10.0, 12.0, 3.0, 96.0 + 4.0])   # bins 2, 3, 4, 5, 6, 1.5 -> 2, 2 (6 cycles on)
    assert list(tl.lam(0, at, 16.0)) == [0.9, 0.9, 0.1, 0.5, 0.5, 0.9, 0.9]
    assert list(tl.lam(0, 96.0 + np.array([0.0, 4.0]), 32.0)) == [0.1, 0.9]      # the template: two S3 cycles
    assert list(tl.lam(0, 96.0 + np.array([0.0, 4.0]), 8.0)) == [0.1, 0.7]       # S3: two template cycles (bins 0, 4; 2, 6)
    assert tl.lam(0, np.array([96.0]), 24.0) is None                            # x1.5: outside the family
    assert list(tl.lam(1, np.array([200.0]), 16.0)) == [0.3]


def test_lam_follows_s3_and_its_prior():
    """A filter reads lam from S3 at its template's slots (placed at the tracker's anchor), re-reads it when S3 learns
    a cycle, and uses S3's prior (0.5) before S3 has a state."""
    p = np.full(8, 0.1)
    p[0] = 0.8
    tl = R.S3Timeline([R.S3State(50, 48.0, 16.0, p), R.S3State(80, 80.0, 16.0, np.full(8, 0.2))])
    pf = R.PhaseFilter(lam_source=tl)
    pf.decision(0, 0.0, 16.0, True)
    pf.analysis(10, 0.0, one_slot(16))
    assert list(pf.lam) == [R.LAM_PRIOR]
    drive(pf, [], 45, start=11)                         # to frame 55: the first state is in force
    assert list(pf.lam) == [0.8]
    drive(pf, [], 30, start=56)
    assert list(pf.lam) == [0.2]


@pytest.mark.parametrize("keep", [True, False])
def test_a_period_change_without_a_jump_keeps_the_frames_since_bin_0(keep):
    """Events on a 29-frame grid, then (half a cycle after the 20th) the period becomes 30 frames without a jump and the
    events follow it; the analyses re-supply the pattern with bin 0 on the events. The next event's residual equals
    the settled one within 0.05 frame. Keeping phi as a fraction (the mutant, as first built) moves bin 0 by
    phi (P - P') = 0.5 frame at the change, and the re-anchor is off by it."""
    per, per2 = 29.0, 30.0
    pf = started(period=per, keep_frames=keep)
    last = 20 * per
    ev = [int(k * per) for k in range(1, 21)] + [int(last + k * per2) for k in range(1, 30)]
    change = int(last + 0.5 * per)
    res = []
    for f in range(1, int(last + 25 * per2)):
        if f in ev:
            ph = pf.phi + 1.0 / pf.period
            res.append((f, R.nearest_slot(ph - math.floor(ph), pf.u, pf.period)))
        pf.frame(f, 1, f in ev)
        if f == change:
            pf.decision(f, 0.0, per2, False)
        if f % 6 == 0:
            b0 = math.floor(f / per) * per if f < last else last + math.floor((f - last) / per2) * per2
            pf.analysis(f, b0, one_slot(int(per)))
    res = np.array(res)
    settled = res[res[:, 0] <= change, 1][-1]
    nxt = res[res[:, 0] > change, 1][0]
    print(f"keep {keep}: settled {settled:.3f}, next {nxt:.3f}")
    if keep:
        assert abs(nxt - settled) <= 0.05
    else:
        assert abs(nxt - settled) > 0.25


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
    pf.decision(406, 0.9, 2 * P * 1.01, False)      # no jump: the frames since bin 0 are kept (phi P), not phi
    assert pf.phi == pytest.approx(0.37 / 1.01) and pf.period == pytest.approx(2 * P * 1.01)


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
    """The derived size a port would add to rsBytes (plan 4.17): 44 B reading the template from plpPattern_ and lam from
    S3's counts, 96 B with a cached 16-slot template."""
    assert R.struct_bytes(R.STATE) == 44
    assert R.struct_bytes(R.STATE + R.TEMPLATE_CACHE) == 96
