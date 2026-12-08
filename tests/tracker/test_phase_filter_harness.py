"""L2 and L4 for the phase filter's what-if (plan 4.17): the full harness on synthetic audio with --phase-trace, the
shadow phase from the reference on that trace (phase_filter_whatif).

Asserted:
  L4            --phase-trace leaves the rows, signals trace, pattern dump, frame dump and ACF trace byte-identical (A1, A7)
  the trace     at every cycle call the phase trace's pattern equals the signals trace's P call (A1, A5, A7, A12); each
                shadow cycle predicts with the tracker's pattern then; on A1 the kick events sit on the A lines' bin 0
  the T3 path   the snare memory's T3s on today's cycles re-inserted through shadow_run equals snare_memory_study.t3s (A5)
  A1            pfDiffMs within 16 ms on 95% of frames after 10 s; the mean residual within 0.25 frame
  A7            4f's stability rule on the shadow (today's is reported: it fails)
  A3            after the breakdown, every residual within 1 frame from the 13th kick event of the return (the
                tracker re-acquires its period over 3 bars), and no worse than today's over the first 12
  A10           every residual within 1 frame after 10 s; pfDiffMs within 16 ms on 95% of frames
  A5, A12       the share of kick events within 1 frame of a slot not more than 0.05 below today's
  A9            no kick events reach the filter; its median V at least 4 times A1's
  R3            the phase trace is identical with the pattern bias at 0.3 and at 0 (A1 with graded ghost hats); the
                picked onsets as the events (the mutant) differ
  T3            against the synthetic truth on A1 and A7, the shadow's at least today's - 0.02
  the rates     the slots' lam is the chip's S3 on its kick events (s3_timeline's p equals the snare memory study's
                replay of the chip's kick memory, A1, A12); on A1 after 16 s the kick slot's lam is at least 0.9 and
                lambda_0 under one event in 2 s; on A12 (bass notes in the kick band) lambda_0 is above A1's

Needs the host harness: TRACKER_HARNESS=build/tracker_harness. Each test prints what it measured.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

import confidence_study as C
import harness_lag as HL
import phase_filter_ref as R
import phase_filter_whatif as W
import repetition as REP
import s3_xref as S3X
import snare_memory_study as SM
import snare_xref as SX
import synth as S

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
FPS = 62.5
_cache: dict = {}


def scen(name, tmp_path_factory, snare=False):
    if name not in _cache:
        pcm, truth = S.scenario(name)
        d = tmp_path_factory.mktemp(f"pf_{name}")
        p = d / f"{name}.pcm"
        pcm.tofile(p)
        _cache[name] = (W.run_track(EXE, p, d / "run", snare=snare), truth, p, d)
    return _cache[name]


def residuals(tk: W.Track, after_s: float = 0.0):
    er = tk.shadow.event_res
    return er[er[:, 0] / FPS > after_s]


def stability(er: np.ndarray, t0: float, t1: float, col: int) -> tuple[float, float]:
    """(worst |residual| from the 5th event after each transition, the worst opposite-sign residual after it)."""
    t = er[:, 0] / FPS
    step = er[(t > t0) & (t < t1), col]
    end = er[(t > t1) & (t < t1 + 7.0), col]
    worst = max(np.abs(step[4:]).max(), np.abs(end[4:]).max())
    over = max(0.0, -step.min(), end.max())
    return float(worst), float(over)


def t3_truth(tk: W.Track, truth, cycles) -> float:
    rows = np.genfromtxt(tk.run.rows_path, delimiter=",", names=True)
    end = float(rows["t_ms"][-1]) / 1000.0
    kicks = np.asarray([k for k in truth.kicks if C.WARMUP_S <= k <= end], float)
    wins, _, _ = C.score_windows(rows, cycles, kicks, np.zeros(0), np.zeros(0), HL.ONSET_S, truth.beat_s, end)
    return float(np.nanmean([w["T3"] for w in wins]))


# --- L4 and the trace ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["A1", "A7"])
def test_l4_the_phase_trace_changes_no_output(name, tmp_path_factory):
    tk, _, pcm, d = scen(name, tmp_path_factory)
    off = d / "off"
    off.mkdir(exist_ok=True)
    f = {k: off / f"{k}.csv" for k in ("rows", "pat", "frames", "acf", "sig")}
    subprocess.run([EXE, str(pcm), str(f["rows"]), "60", "0.25", "1", f"--pattern-dump={f['pat']}",
                    f"--frame-features={f['frames']}", f"--acf-trace={f['acf']}", f"--signals-trace={f['sig']}"],
                   check=True)
    for k, p in f.items():
        assert Path(tk.run.files[k]).read_bytes() == p.read_bytes(), k


@pytest.mark.parametrize("name", ["A1", "A5", "A7", "A12"])
def test_the_phase_trace_holds_the_trackers_pattern(name, tmp_path_factory):
    tk, *_ = scen(name, tmp_path_factory, snare=name == "A5")
    chk = W.pattern_check(tk.run, tk.phase)
    print(name, chk)
    assert chk["cycles"] > 50 and chk["mismatches"] == 0


@pytest.mark.parametrize("name", ["A1", "A7", "A12"])
def test_each_shadow_cycle_predicts_with_the_trackers_pattern_then(name, tmp_path_factory):
    """A shadow cycle reported at frame f holds the pattern of the last A or S line before f, or of one at f (a cycle a
    re-anchor at f's analysis began)."""
    tk, *_ = scen(name, tmp_path_factory)
    lines = [(r[1], r[4] if r[0] == "A" else r[2]) for r in tk.phase if r[0] in ("A", "S")]
    assert tk.shadow.reports
    for rep in tk.shadow.reports:
        before = [p for f, p in lines if f < rep.frame]
        at = [p for f, p in lines if f == rep.frame]
        ok = [p for p in ([before[-1]] if before else [np.zeros(0)]) + at]
        assert any(len(p) == len(rep.pattern) and np.array_equal(p, rep.pattern) for p in ok), rep.frame


def test_the_anchor_is_the_accent(tmp_path_factory):
    """A1 after lock: each kick event within 1.5 frames of a frame where the current pattern's bin 0 sits (the A line's
    bin 0 plus whole periods)."""
    tk, *_ = scen("A1", tmp_path_factory)
    anchors = [(r[1], r[2]) for r in tk.phase if r[0] == "A" and r[3]]
    per = {r[1]: r[3] for r in tk.phase if r[0] == "F"}
    far = []
    for e in tk.shadow.events:
        if e / FPS < 8.0:
            continue
        a = [b for f, b in anchors if f < e]
        p = per[e]
        d = (e - a[-1]) / p
        far.append(abs(d - round(d)) * p)
    print("A1 kick events from bin 0: median %.2f, max %.2f frames" % (np.median(far), max(far)))
    assert max(far) <= 1.5


def test_t3s_path_is_the_snare_memorys(tmp_path_factory):
    """Today's cycles re-inserted through shadow_run give snare_memory_study.t3s's numbers exactly (A5: snares)."""
    tk, truth, _, d = scen("A5", tmp_path_factory, snare=True)
    end = float(len(tk.run.f_rows)) / FPS
    sn = np.asarray([s for s in truth.snares if C.WARMUP_S <= s <= end], float)
    ev = SM.chip_events(SX.read_dump(d / "run" / "snare.csv"))
    st = C.span_window_starts(end - HL.ONSET_S)
    a = SM.t3s(tk.run, SM.provider_of(ev), sn, st, HL.ONSET_S)
    b = SM.t3s(W.shadow_run(tk.run, W.today_reports(tk.run)), SM.provider_of(ev), sn, st, HL.ONSET_S)
    print("A5 T3s today", a)
    assert a == b


# --- scenarios ----------------------------------------------------------------------------------------------------------


def test_a1_agrees_with_today(tmp_path_factory):
    tk, *_ = scen("A1", tmp_path_factory)
    d = R.phase_diff_ms(tk.shadow)
    m = tk.shadow.frames / FPS > 10.0
    share = float(np.mean(np.abs(d[m]) <= 16.0))
    er = residuals(tk, 10.0)
    print("A1 pfDiffMs median %.1f ms, within 16 ms %.3f; residual mean %.2f (today %.2f) frames"
          % (np.median(d[m]), share, er[:, 1].mean(), er[:, 2].mean()))
    assert share >= 0.95 and abs(er[:, 1].mean()) <= 0.25


def test_a7_the_step_settles_without_overshoot(tmp_path_factory):
    tk, truth, *_ = scen("A7", tmp_path_factory)
    t0, t1 = truth.sections
    er = tk.shadow.event_res
    worst, over = stability(er, t0, t1, 1)
    tw, to = stability(er, t0, t1, 2)
    print(f"A7 shadow: worst from the 5th event {worst:.2f}, overshoot {over:.2f} frames; today {tw:.2f}, {to:.2f}")
    assert worst <= 1.0 and over <= 1.0


def test_a3_back_after_the_breakdown(tmp_path_factory):
    tk, truth, *_ = scen("A3", tmp_path_factory)
    _, back = truth.sections
    er = tk.shadow.event_res
    after = er[er[:, 0] / FPS > back - 0.05]
    print("A3 return residuals", np.round(after[:12, 1], 2), "today", np.round(after[:12, 2], 2))
    # The tracker re-acquires its period over the first 3 bars back (two period jumps restart the shadow at 45.6 and
    # 45.8 s; until the period settles every third event lands 1-2 frames late on both phases): from the 13th event every
    # residual within 1 frame, and over the first 12 no worse than today's on average.
    assert np.abs(after[12:, 1]).max() <= 1.0
    assert np.abs(after[:12, 1]).mean() <= np.abs(after[:12, 2]).mean()


def test_a10_random_drops_dont_drag_it(tmp_path_factory):
    tk, *_ = scen("A10", tmp_path_factory)
    er = residuals(tk, 10.0)
    d = R.phase_diff_ms(tk.shadow)
    m = tk.shadow.frames / FPS > 10.0
    share = float(np.mean(np.abs(d[m]) <= 16.0))
    print("A10 worst residual %.2f (today %.2f), pfDiffMs within 16 ms %.3f"
          % (np.abs(er[:, 1]).max(), np.abs(er[:, 2]).max(), share))
    assert np.abs(er[:, 1]).max() <= 1.0 and share >= 0.95


@pytest.mark.parametrize("name", ["A5", "A12"])
def test_fills_and_bass_notes_no_worse_than_today(name, tmp_path_factory):
    tk, *_ = scen(name, tmp_path_factory, snare=name == "A5")
    er = residuals(tk, 10.0)
    sh, td = float(np.nanmean(np.abs(er[:, 1]) <= 1.0)), float(np.nanmean(np.abs(er[:, 2]) <= 1.0))
    print(f"{name}: kick events within 1 frame of a slot, shadow {sh:.3f}, today {td:.3f}")
    assert sh >= td - 0.05


def test_a9_no_events_no_confidence(tmp_path_factory):
    tk, *_ = scen("A9", tmp_path_factory)
    a1, *_ = scen("A1", tmp_path_factory)
    m, m1 = tk.shadow.frames / FPS > 10.0, a1.shadow.frames / FPS > 10.0
    v, v1 = np.nanmedian(tk.shadow.var[m]), np.nanmedian(a1.shadow.var[m1])
    print(f"A9 median V {v:.2f} frames^2 (A1 {v1:.2f}); kick events {len(tk.shadow.events)}")
    assert len(tk.shadow.events) == 0 and v >= 4.0 * v1


# --- R3 -----------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ghosts(tmp_path_factory):
    """A1 plus graded off-pattern ghost hats (test_tatum_harness.ghosts' construction), where the bias moves picks."""
    tr = S.Track(60, seed=0)
    tr.bars(S.FOUR_FLOOR, 128, 0.0, 32)
    rng = np.random.default_rng(5)
    step = 60 / 128 / 4
    for b in range(32):
        for s in rng.choice([1, 3, 5, 7, 9, 11, 13, 15], 2, replace=False):
            tr.hit("H", b * 16 * step + s * step, float(10 ** rng.uniform(-1.5, 0.0)))
    d = tmp_path_factory.mktemp("pf_ghosts")
    p = d / "g.pcm"
    tr.render().tofile(p)
    on = W.run_track(EXE, p, d / "on", ["--onset-pattern-bias=0.3"])
    off = W.run_track(EXE, p, d / "off", ["--onset-pattern-bias=0"])
    return on, off


def test_r3_the_shadows_inputs_are_unbiased(ghosts):
    on, off = ghosts
    assert Path(on.run.files["phase"]).read_bytes() == Path(off.run.files["phase"]).read_bytes()
    assert np.array_equal(on.shadow.phi, off.shadow.phi, equal_nan=True)


def test_mutant_picked_onsets_as_events_fail_r3(ghosts):
    on, off = ghosts

    def picks(tk):
        pulse = np.asarray(tk.run.frames["pulse"], float)
        fr = np.asarray(tk.run.frames["sframe"], int)
        return set(fr[pulse > 0].tolist())
    assert picks(on) != picks(off)        # the bias moved picks: the test can see it
    a, b = R.run(on.phase, events=picks(on)), R.run(off.phase, events=picks(off))
    assert not np.array_equal(a.phi, b.phi, equal_nan=True)


# --- T3 against the synthetic truth -------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["A1", "A7"])
def test_t3_no_worse_than_today(name, tmp_path_factory):
    tk, truth, *_ = scen(name, tmp_path_factory)
    today = t3_truth(tk, truth, tk.run.cycles)
    shadow = t3_truth(tk, truth, W.shadow_cycles(tk.shadow))
    print(f"{name} T3 against the truth: today {today:.3f}, shadow {shadow:.3f}")
    assert shadow >= today - 0.02


# --- the rates ------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["A1", "A12"])
def test_lam_is_the_chips_s3(name, tmp_path_factory):
    """s3_timeline's states equal the chip's S3 (its --s3-dump: the counts after every cycle call) at every cycle call
    where it is active: the same cycles, lock and kick gate."""
    pcm, _ = S.scenario(name)
    d = tmp_path_factory.mktemp(f"pf_s3_{name}")
    p = d / f"{name}.pcm"
    pcm.tofile(p)
    dump = d / "s3.csv"
    tk = W.run_track(EXE, p, d / "run", extra=(f"--s3-dump={dump}",))
    chip = {x.frame: x for x in S3X.read_dump(dump)}
    tl = W.s3_timeline(tk.run)
    for st in tl.states:
        c = chip[st.frame]
        assert c.active and np.array_equal(REP.prob(c.s3a, c.s3b), st.p), st.frame
    print(f"{name}: {len(tl.states)} S3 states compared")
    assert len(tl.states) > 30 and len(tl.states) == sum(x.active for x in chip.values())


def test_a1_lam_and_lambda0(tmp_path_factory):
    """A1 after 16 s: the kick slot's lam (S3's p there) at least 0.9 at every kick event the shadow holds a template
    for, and lambda_0 under its prior (no events off the slots); A12's lambda_0 (bass notes as kick events) above A1's."""
    seen = []

    class Rec(R.PhaseFilter):
        def frame(self, frame, elapsed, event):
            super().frame(frame, elapsed, event)
            if event and frame / FPS > 16.0 and len(self.u):
                seen.append(float(self.lam.max()))
    tk, *_ = scen("A1", tmp_path_factory)
    a12, *_ = scen("A12", tmp_path_factory)
    pf = Rec(lam_source=W.s3_timeline(tk.run))
    R.run(tk.phase, pf)
    pf12 = R.PhaseFilter(lam_source=W.s3_timeline(a12.run))
    R.run(a12.phase, pf12)
    print(f"A1 kick slot's lam after 16 s: min {min(seen):.2f} over {len(seen)} events; lambda_0 "
          f"{pf.lam0_now() * FPS:.2f}/s; A12 lambda_0 {pf12.lam0_now() * FPS:.2f}/s")
    assert len(seen) > 50 and min(seen) >= 0.9 and pf.lam0_now() < R.LAMBDA0
    assert pf12.lam0_now() > pf.lam0_now()
