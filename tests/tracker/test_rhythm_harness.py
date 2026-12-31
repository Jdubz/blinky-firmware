"""L2 tests: the harness's coupled-rhythm hooks and diagnostics on synthetic audio with known truth
(docs/COUPLED_RHYTHM_PLAN_2026_12.md 3.1, 4.1-4.3). Needs the host harness: TRACKER_HARNESS=build/tracker_harness.
"""

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

import gate_support as G
import synth as S

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")


def run(tmp: Path, pcm: np.ndarray, tag: str, extra=()):
    """(rows, the tracker's cycles (T3's: gate_support.tracker_cycles), the frame dump, the rows' bytes). The
    pattern dump is written too, for the clock check (dump_of)."""
    p = tmp / "in.pcm"
    pcm.tofile(p)
    out, pd, ff, st = tmp / f"{tag}.csv", tmp / f"{tag}_pat.csv", tmp / f"{tag}_frames.csv", tmp / f"{tag}_sig.csv"
    pl = tmp / f"{tag}_pl.csv"
    subprocess.run([EXE, str(p), str(out), "60", "0.25", "1", f"--pattern-dump={pd}", f"--frame-features={ff}",
                    f"--signals-trace={st}", f"--pl-dump={pl}", G.PICKER_ONLY, *extra], check=True)
    return (np.genfromtxt(out, delimiter=",", names=True), G.tracker_cycles(st, pl),
            np.genfromtxt(ff, delimiter=",", names=True), out.read_bytes())


def dump_of(tmp: Path, tag: str) -> list:
    return G.read_patterns(tmp / f"{tag}_pat.csv")


def lag_of(det, kicks):
    near = [d - kicks[np.argmin(abs(kicks - d))] for d in det]
    near = [x for x in near if abs(x) < 0.1]
    return float(np.median(near)) if near else 0.0


def scored(rows, cycles, truth, extra_lag=None):
    det, _ = G.edges(rows)
    k = np.asarray(truth.kicks)
    lag = lag_of(det, k) if extra_lag is None else extra_lag
    end = float(rows["t_ms"][-1] / 1000.0)
    return G.score_windows(rows, cycles, k, np.asarray(truth.snares), det - lag, lag, truth.beat_s, end), lag


@pytest.fixture(scope="module")
def a1(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("a1")
    pcm, truth = S.scenario("A1+room")   # T3 reads the pattern lock's pattern: a scene the hit score can read (synth.room)
    return tmp, pcm, truth, run(tmp, pcm, "base")


def test_harness_is_deterministic(a1):
    tmp, pcm, _, base = a1
    assert run(tmp, pcm, "again")[3] == base[3]


def test_oracle_hook_passthrough_is_byte_identical(a1):
    """The hook installed but overriding no source changes nothing: the same build with the hook not installed (no
    --rhythm-oracle) and installed as a passthrough. A build without the hook compiled in can't be made: the hook
    sits under BLINKY_HOST_HARNESS, which also selects the plain DFT and the NN stub the harness needs; device builds
    compile without it (the #ifdef in AudioTracker.cpp)."""
    tmp, pcm, truth, base = a1
    of = tmp / "o.txt"
    np.savetxt(of, np.asarray(truth.kicks), fmt="%.6f")
    assert run(tmp, pcm, "pass", [f"--rhythm-oracle={of}", "--rhythm-oracle-sources="])[3] == base[3]


def test_a1_baseline_tracker_is_right(a1):
    """A steady four-on-the-floor at 128 BPM: the plan's baseline that must be right."""
    _, _, truth, (rows, cycles, _, _) = a1
    (wins, _, _), _ = scored(rows, cycles, truth)
    assert np.nanmean([w["T1"] for w in wins]) >= 0.9
    assert np.nanmean([w["T3"] for w in wins]) >= 0.7


def t2_ceiling(truth) -> float:
    """T2's ceiling on a scenario: 1 minus the random-time null for the kicks a 4 s window holds (the scorer's
    lock; about 0.6 at 8-9 kicks, plan 4.0)."""
    k = np.asarray(truth.kicks)
    starts = np.arange(G.WARMUP_S, k.max() - G.WIN_S, G.HOP_S)
    n = [int(((k >= w) & (k < w + G.WIN_S)).sum()) for w in starts]
    rng = np.random.default_rng(0)
    return 1.0 - float(np.mean([G.lock(rng.random(m)) for m in n for _ in range(200)]))


@pytest.fixture(scope="module")
def oracle_run(a1):
    """A1 with the oracle on its true kicks: (its windows, the baseline's lag)."""
    tmp, pcm, truth, (rows, _, frames, _) = a1
    k = np.asarray(truth.kicks)
    lag = lag_of(G.edges(rows)[0], k)
    of = tmp / "o2.txt"
    np.savetxt(of, G.oracle_times(k, G.bassflux_delay(frames, k)), fmt="%.6f")
    r, p, _, _ = run(tmp, pcm, "o2", [f"--rhythm-oracle={of}", "--rhythm-oracle-sources=012"])
    return scored(r, p, truth, extra_lag=lag)[0][0]


def test_oracle_on_true_kicks_locks(a1, oracle_run):
    """Plan 4.1 L2: with the oracle on A1, T1 = 1 and T2 within 0.05 of its ceiling (1 minus the random null, about
    0.6 here; the plan's old "T2 >= 0.8" was above what T2 can reach)."""
    t1, t2 = (np.nanmean([w[k] for w in oracle_run]) for k in ("T1", "T2"))
    ceil = t2_ceiling(a1[2])
    assert 0.55 < ceil < 0.65
    assert t1 == 1.0, (t1, t2)
    assert t2 >= ceil - 0.05, (t2, ceil)


@pytest.mark.xfail(strict=True, reason="the lock predicts each cycle on its own circle: a hit within a bin of the accent "
                   "lands on the first bin in one cycle and the last in the next, so it is predicted twice or not at all")
def test_a_hit_on_the_accent_is_predicted_once(oracle_run):
    """The oracle puts the accent on the kicks: T3 >= 0.9 (plan 4.1 L2; about 0.75 since T3 reads the lock's bins)."""
    assert np.nanmean([w["T3"] for w in oracle_run]) >= 0.9


def start_offset(cycles, kicks) -> float:
    """The median offset of the tracker's cycle starts from the nearest kick, s (from 15 s on)."""
    return float(np.median([c.start - kicks[np.argmin(np.abs(kicks - c.start))] for c in cycles if c.start > 15.0]))


def test_oracle_pulses_land_in_the_frames_oracle_frames_names(a1):
    """Plan 4.1 L0 through the harness: every pulse reads 1.0 in frame round((t + delay) * 62.5) and 0.5 in the next,
    as gate_support.oracle_frames says (the ceil placement put about half of them a frame late)."""
    tmp, pcm, truth, (_, _, frames, _) = a1
    k = np.asarray(truth.kicks)
    delay = G.bassflux_delay(frames, k)
    times = G.oracle_times(k, delay)
    of, dump = tmp / "o_place.txt", tmp / "o_place_dump.csv"
    np.savetxt(of, times, fmt="%.6f")
    run(tmp, pcm, "o_place", [f"--rhythm-oracle={of}", "--rhythm-oracle-sources=012", f"--rhythm-oracle-dump={dump}"])
    got = np.atleast_2d(np.loadtxt(dump, delimiter=","))
    last = int(frames["t"][-1] * 62.5 + 0.5)
    want = G.oracle_frames(times)
    want = want[want <= last]
    ones, halves = got[got[:, 1] == 1.0, 0].astype(int), got[got[:, 1] == 0.5, 0].astype(int)
    assert list(ones) == list(want)
    assert set(halves) == set(want + 1) - set(want) - {last + 1}
    # and the old placement would differ for a good share of them
    assert (np.ceil(times * 62.5).astype(int)[: len(want)] != want).mean() > 0.2


def test_the_oracle_moves_the_phase_and_not_the_predictions(a1):
    """Plan 4.1 mutation: the tracker's cycle starts follow the oracle's pulses: an oracle without the kick -> bass-flux
    delay puts them `delay` early, one 40 ms late puts them 40 ms late. The predicted hits stay on the kicks within a
    frame: the lock folds the heard hits, so its pattern takes up the phase's error. (Until 2026-12-31 both read T3's
    offset: the old pattern was a fold of the oracle's own source.)"""
    tmp, pcm, truth, (rows, _, frames, _) = a1
    k = np.asarray(truth.kicks)
    lag = lag_of(G.edges(rows)[0], k)
    delay = G.bassflux_delay(frames, k)
    start, pred = {}, {}
    for name, shift, d in (("with", 0.0, delay), ("without", 0.0, 0.0), ("late", 0.040, delay)):
        of = tmp / f"olat_{name}.txt"
        np.savetxt(of, G.oracle_times(k + shift, d), fmt="%.6f")
        r, p, _, _ = run(tmp, pcm, f"olat_{name}", [f"--rhythm-oracle={of}", "--rhythm-oracle-sources=012"])
        start[name] = start_offset(p, k)
        pred[name] = scored(r, p, truth, extra_lag=lag)[0][1].search_s
    # A1's delay is under a frame (13.6 ms), so the pulses move by 0 or 1 frame each; the tracker's phase follows
    # their mean. Half the delay as tolerance, so an oracle that moved nothing would fail.
    assert delay > 0.008, delay
    assert start["with"] - start["without"] == pytest.approx(delay, abs=delay / 2), (start, delay)
    assert start["late"] - start["with"] == pytest.approx(0.040, abs=0.008), start
    assert max(pred.values()) - min(pred.values()) <= 0.016, pred


def test_offset_decomposition_on_a1(a1):
    """D3's arithmetic: the T3 offset search's answer (the cross-check) ~= kick->bass-flux delay - detection lag,
    within a frame."""
    _, _, truth, (rows, cycles, frames, _) = a1
    (_, chk, _), lag = scored(rows, cycles, truth)
    off = chk.search_s
    delay = G.bassflux_delay(frames, np.asarray(truth.kicks))  # audio clock, shared by harness and truth
    assert off == pytest.approx(delay - lag, abs=0.016), f"offset {off:.4f} delay {delay:.4f} lag {lag:.4f}"




@pytest.fixture(scope="module")
def ghosts(tmp_path_factory):
    """synth.ghost_hats with the bias on and off."""
    tmp = tmp_path_factory.mktemp("ghosts")
    tr = S.ghost_hats()
    pcm = tr.render()
    rows_on = run(tmp, pcm, "on", ["--onset-pattern-bias=0.3"])[0]
    rows_off = run(tmp, pcm, "off", ["--onset-pattern-bias=0"])[0]
    return tr.truth, rows_on, rows_off


def at_rows(rows, times, col):
    t = rows["t_ms"] / 1000.0
    return rows[col][np.clip(np.searchsorted(t, times), 0, len(t) - 1)]


def frames_apart(rows, times, others):
    """Per time, the spectral frames to the nearest of `others` (both runs share their rows' clock). Counted, not timed:
    one frame's step is one loop row, up to about 33 ms here (60 fps with 25% jitter)."""
    if not len(others):
        return np.full(len(times), np.inf)
    n = np.cumsum(rows["frames"])
    a, b = at_rows({"t_ms": rows["t_ms"], "n": n}, times, "n"), at_rows({"t_ms": rows["t_ms"], "n": n}, others, "n")
    return np.min(np.abs(a[:, None] - b[None, :]), axis=1)


def test_bias_only_removes_detections(ghosts):
    """Plan 4.2 L2 (A1 with ghost hats): at least 99% of the bias-on detections have a bias-off detection within one
    frame, every exception is listed with its pattern value, and the bias did remove something (else the test tests
    nothing)."""
    _, rows_on, rows_off = ghosts
    on, _ = G.edges(rows_on)
    off, _ = G.edges(rows_off)
    near = frames_apart(rows_on, on, off) <= 1
    exceptions = [(round(float(t), 3), round(float(v), 3)) for t, v in zip(on[~near], at_rows(rows_on, on[~near], "plp_value"))]
    assert len(on) < len(off), (len(on), len(off))
    assert near.mean() >= 0.99, {"exceptions (t, pattern value)": exceptions}


def test_bias_removes_off_pattern_detections_only(ghosts):
    """Plan 4.2 L2 (A1 with ghost hats): the detections the bias removed sit where the pattern is low (median value
    below 0.5), and no detection of a true kick is removed."""
    truth, rows_on, rows_off = ghosts
    on, _ = G.edges(rows_on)
    off, _ = G.edges(rows_off)
    removed = off[frames_apart(rows_off, off, on) > 1]
    assert len(removed), "the bias removed nothing"
    vals = at_rows(rows_off, removed, "plp_value")
    assert np.median(vals) < 0.5, list(zip(np.round(removed, 3), np.round(vals, 3)))
    k = np.asarray(truth.kicks)
    lag = lag_of(off, k)
    kick_dets = np.array([d for d in off if np.min(np.abs(k - (d - lag))) <= 0.05])
    lost = np.round(kick_dets[frames_apart(rows_off, kick_dets, on) > 1], 3).tolist()   # one frame later is not lost
    assert not lost, lost


# --- D3: the internal phase column and A7 -------------------------------------------------------------------------


def test_plp_phase_is_the_internal_phase(a1):
    """Plan 4.3: the plp_phase column is plpPhase_ as of the last frame; the phase column extrapolates it along the
    samples heard since (PhaseClock::outputPhase: + samples / 256 / period, at most 4 frames, held at 0.9999 below
    an accent). So wherever the output isn't held, 0 <= phase - plp_phase <= 4 / period_f, and the extrapolation is
    not always 0 (or the column would be the output phase under another name)."""
    _, _, _, (rows, _, _, _) = a1
    ok = (rows["period_f"] > 1) & (rows["phase"] < 0.9999) & (rows["t_ms"] > 5000)
    d = np.mod(rows["phase"][ok] - rows["plp_phase"][ok] + 0.5, 1.0) - 0.5   # wrap-safe difference
    lim = 4.0 / rows["period_f"][ok]
    bad = np.flatnonzero((d < -2e-5) | (d > lim + 2e-5))
    assert not len(bad), [(float(rows["t_ms"][ok][i]), float(d[i]), float(lim[i])) for i in bad[:10]]
    assert d.max() > 1e-3, d.max()


def test_tracker_cycles_are_on_the_audio_clock(a1):
    """Plan 4.3 / 10 item 7 L2 on A1: T3's cycles (the tracker's reports: (frame - back) / 62.5) are on the audio
    clock, and the pattern dump's starts were behind it by the row's latency. Every dump wrap on steady A1 is a report,
    and its start rebuilt from the row (row time - row phase x period, as T3 did until 2026-12-06) is the report's plus
    exactly the row's lag behind the audio it has processed: row time - the end of its last frame (the cumulative
    `frames` / 62.5) - the output phase's extrapolation x the period, within 1.5 ms (t_ms is printed to the
    microsecond, phase to 1e-5). In the harness the PDM blocks are delivered at loop time, so the extrapolation sees
    none of that lag: the dump's starts were 0-17 ms late (one 60 fps loop), the median about 7 ms (CI 2026-12-05).
    (Until 2026-12-06 this compared T3's offsets from the output and internal phases, when T3 read the dump.)"""
    tmp, _, _, (rows, cycles, _, _) = a1
    pats = dump_of(tmp, "base")
    t = rows["t_ms"] / 1000.0
    idx = np.clip(np.searchsorted(t, [tw for tw, _, _ in pats]), 0, len(t) - 1)
    per_s = np.array([pf for _, pf, _ in pats]) / 62.5
    dump_start = t[idx] - rows["phase"][idx] * per_s
    rep_start = np.array([c.start for c in cycles])
    near = np.array([rep_start[np.argmin(np.abs(rep_start - s))] for s in dump_start])
    frame_end = np.cumsum(rows["frames"])[idx] / 62.5
    ext = (np.mod(rows["phase"][idx] - rows["plp_phase"][idx] + 0.5, 1.0) - 0.5) * per_s
    row_lag = t[idx] - frame_end - ext
    resid = dump_start - near - row_lag
    assert len(pats) >= 100 and len(cycles) >= len(pats)
    assert np.abs(resid).max() <= 0.0015, np.round(np.sort(np.abs(resid))[-10:] * 1000, 2)
    assert np.all(row_lag >= -0.0015) and np.all(row_lag <= 1 / 60 + 0.003), np.round(row_lag * 1000, 1)
    assert np.median(row_lag) > 0.002                     # the dump's starts really were late: the case tests something


def test_a7_offset_moves_by_the_displacement(tmp_path_factory):
    """Plan 4.3 L2 on A7: kicks move 40 ms late for 16 bars. Against the undisplaced grid, T3's offset (the search's
    answer, the cross-check D3 reads) moves by 40 ms
    once the tracker has followed them (the last 18 s of the displaced section; it hunts for several seconds first,
    phase 2 section 9); against the kicks themselves it stays put. (Until 2026-12-06 this ran with the output and the
    internal phase in turn; T3's cycles no longer read the rows' phase.)"""
    tmp = tmp_path_factory.mktemp("a7")
    pcm, truth = S.scenario("A7+room")
    rows, cycles, _, _ = run(tmp, pcm, "a7")
    k = np.asarray(truth.kicks)
    t0, t1 = truth.sections
    grid = np.where((k >= t0) & (k < t1), k - 0.040, k)
    det, _ = G.edges(rows)
    lag = lag_of(det, k)
    end = float(rows["t_ms"][-1] / 1000.0)

    def offset(lo, hi, ref):
        sub = [c for c in cycles if lo <= c.start < hi]
        return G.score_windows(rows, sub, ref, np.zeros(0), det - lag, lag, truth.beat_s, end)[1].search_s   # D3's

    before_g, during_g = offset(12.0, t0 - 1.0, grid), offset(t1 - 18.0, t1, grid)
    before_k, during_k = offset(12.0, t0 - 1.0, k), offset(t1 - 18.0, t1, k)
    assert during_g - before_g == pytest.approx(0.040, abs=0.008), (before_g, during_g)
    assert during_k - before_k == pytest.approx(0.0, abs=0.008), (before_k, during_k)


def test_no_rhythm_outputs_before_the_first_onset(tmp_path):
    """Rhythm needs hits (AudioTracker::synthesizeOutputs): before the first onset the rhythm outputs are 0. A tone
    whose level swings at 2 Hz gives the ACF periodicity (source 2 is the level) while SuperFlux,
    its log gain 0, stays 0 and the picker fires nothing. Until 2026-12-08 boot counted as an onset, so rhythm and
    plp_pulse ran on it for 2-4 s."""
    t = np.arange(5 * S.SR) / S.SR
    x = np.clip(t / 1.5, 0, 1) ** 2 * 0.05 * (0.5 + 0.5 * np.sin(2 * np.pi * 2.0 * t)) * np.sin(2 * np.pi * 150 * t)
    p, out = tmp_path / "am.pcm", tmp_path / "am.csv"
    np.round(x * 32767).astype("<i2").tofile(p)
    subprocess.run([EXE, str(p), str(out), "60", "0.25", "1", "--flux-lambda=0"], check=True)
    rows = np.genfromtxt(out, delimiter=",", names=True)
    assert not (rows["onset"] > 0).any()
    assert rows["rhythm"].max() == 0 and rows["plp_pulse"].max() == 0 and rows["beat_trust"].max() == 0


def test_every_counted_beat_starts_a_cycle_through_overruns(tmp_path):
    """A1 with the loop stalled 0.7 s at a time (about 1.5 beats at 128 BPM): the overruns cross several accents in one
    frame, and each one beat_count counts starts a cycle for RhythmSignals (AudioTracker::advancePlpPhase). Until
    2026-12-08 only the last did: 94 cycles against 133 beats. The harness exits 3 here (the mic ring's overrun
    asserts, the point of the stall); its outputs are complete."""
    pcm, _ = S.scenario("A1")
    p, out, sig = tmp_path / "in.pcm", tmp_path / "o.csv", tmp_path / "sig.csv"
    pcm.tofile(p)
    r = subprocess.run([EXE, str(p), str(out), "60", "0.25", "1", f"--signals-trace={sig}",
                        "--render-cost-us=700000"], capture_output=True, text=True)
    assert r.returncode in (0, 3), r.stderr
    rows = np.genfromtxt(out, delimiter=",", names=True)
    assert rows["frames"].max() > 60 / 128 * 62.5 / 4   # the stalls did overrun (a row spans several frames)
    cycles = sum(1 for line in open(sig) if line.startswith("C,"))
    assert cycles == int(rows["beat_count"][-1]) > 100
