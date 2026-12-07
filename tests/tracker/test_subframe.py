"""L1 for the section memories' robustness to sub-frame cycle starts (docs/COUPLED_RHYTHM_PLAN_2026_12.md section 10
item 7, found by the phase filter's L5, #346): a shift of every cycle start by a fraction of a frame moves nothing
audible, so with perfect evidence it must not move what the memories predict.

The mechanism (derived here, and the test below fails on the code before the fix): events sit on whole 16 ms frames,
cycle starts are fractional and S3's bins are about 1.6 frames, so an event's bin, round((frame - start) / bin), lands
on either side of a bin edge from cycle to cycle whenever its slot sits within half a frame of one (about 60% of
positions). The snap joins the two halves only into a neighbour that expects a hit more; until the fix it also
required p > 1/2 there, so a slot hit on half the cycles or fewer (a backbeat on a beat cycle) never joined: both
halves stayed near 1/4, below the reading's 0.4, and the prediction came and went with the cycle starts' sub-frame
position.

Expected values come from the inputs: a slot hit every other cycle, learned in one bin, alternates hit and miss from a
hit, so its p is (j + 1/2) / (2j + 1) or (j + 1/2) / 2j: at least 1/2, read as a prediction (>= 0.4) within +-1 bin of
the slot; and T3 of a beat-cycle memory predicting it every cycle is 2 x 1 / (1 + 2) = 2/3 (every hit matched, half the
predictions false).
"""

from __future__ import annotations

import contextlib
import io
import math

import numpy as np
import pytest

import cycle_choice_ref as R
import pattern_sequence_study as PS
import repetition as REP
import rhythm_xref as X
import snare_memory_study as M
import subframe_study as SF

FPS = 62.5
PERIODS = (25.86, 29.3, 31.25)        # 145, 128 and 120 BPM beat cycles (frames): 16 bins of 1.6, 1.8 and 2.0 frames
OFFSETS = tuple(round(x, 1) for x in np.arange(-1.0, 1.01, 0.1))   # the slot's sub-frame position, frames
S0 = 100.37                           # the first cycle start (frames): fractional, as the tracker's


def floor_snap(hits, p):
    """The snap before the fix (the mutant): a neighbour must also expect a hit, p > 1/2."""
    out = hits.copy()
    nb = len(hits)
    for b in np.flatnonzero(hits):
        best, pb = b, p[b]
        for nbr in ((b - 1) % nb, (b + 1) % nb):
            if not hits[nbr] and not out[nbr] and p[nbr] > 0.5 and p[nbr] > pb:
                best, pb = nbr, p[nbr]
        if best != b:
            out[b], out[best] = False, True
    return out


@contextlib.contextmanager
def patched(mod, name, value):
    orig = getattr(mod, name)
    setattr(mod, name, value)
    try:
        yield
    finally:
        setattr(mod, name, orig)


def circ(a: float, b: float, n: int) -> float:
    return abs(((a - b + n / 2) % n) - n / 2)


# --- S3's 1x: one slot, every sub-frame position -----------------------------------------------------------------------


def learn_backbeat(period_f: float, x: float, n: int = 120) -> REP.Repetition:
    """S3 over n steady cycles of period_f frames from S0, an event every other cycle x frames after the start, on the
    chip's whole frames (round), binned as the chip bins it (cycle_hits)."""
    nb = REP.n_bins(period_f / FPS)
    rep = REP.Repetition(nb, period_f / FPS, None)
    for i in range(n):
        s = S0 + i * period_f
        ev = [round(s + x)] if i % 2 == 0 else []
        rep.step(REP.cycle_hits(np.asarray(ev, float) / FPS, s / FPS, period_f / FPS, nb))
    return rep


def backbeat_failures() -> list:
    bad = []
    for P in PERIODS:
        for off in OFFSETS:
            x = 5.0 + off
            rep = learn_backbeat(P, x)
            pred = np.flatnonzero(R.read(rep.alpha, rep.beta))
            slot = x / P * rep.nb
            if not (len(pred) == 1 and circ(pred[0], slot, rep.nb) <= 1.0 and rep.p()[pred[0]] >= 0.5):
                bad.append((P, off, pred.tolist(), round(slot, 2)))
    return bad


def test_a_backbeat_is_predicted_at_every_sub_frame_position():
    """At every sub-frame position of the slot, on three beat cycles: one predicted bin, within +-1 bin of the slot,
    at p >= 1/2 (the backbeat learned in one bin)."""
    assert backbeat_failures() == []


def test_mutant_floor_on_the_snap_splits_the_backbeat():
    """The snap before the fix: on many positions the backbeat splits (29 of the 63), and on most of those nothing is
    predicted at all."""
    with patched(REP, "snap", floor_snap):
        bad = backbeat_failures()
    assert len(bad) >= 20 and sum(b[2] == [] for b in bad) >= 10


def test_jitter_joins_the_bin_that_expects_more_whatever_its_rate():
    """The rule itself: a hit beside a bin that expects a hit more moves there at any p (0.3 here); a tie stays; a hit
    two bins away doesn't move."""
    p = np.full(8, 0.1)
    p[3] = 0.3
    assert np.flatnonzero(REP.snap(np.eye(8, dtype=bool)[4], p)).tolist() == [3]
    assert np.flatnonzero(REP.snap(np.eye(8, dtype=bool)[5], p)).tolist() == [5]
    q = np.full(8, 0.3)
    assert np.flatnonzero(REP.snap(np.eye(8, dtype=bool)[4], q)).tolist() == [4]
    with patched(REP, "snap", floor_snap):
        assert np.flatnonzero(REP.snap(np.eye(8, dtype=bool)[4], p)).tolist() == [4]


# --- the study's memories over a steady tracker: T3s against a sub-frame shift of every cycle start --------------------


def steady_run(period_f: float, n: int) -> X.Run:
    """A steady tracker: S1 locked at the beat, n cycle calls at the first frame after each start (back in [0, 1))."""
    o = (period_f, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    tr = [("D", [0.0], o)]
    for i in range(n):
        s = S0 + i * period_f
        f = math.ceil(s)
        tr.append(("C", [float(f), f - s, period_f], o))
    return X.Run(trace=tr, frames=None, acf=None, pats=[], rows_path=None)


def shift_curve(period_f: float, phi: float, n: int = 250, forms=("1x", "chosen", "bar")) -> dict:
    """T3s per form at h = 1 at every shift of subframe_study.SHIFTS: a backbeat (every other cycle) at phi of the cycle
    after its start, perfect evidence on whole frames (lag 0)."""
    run = steady_run(period_f, n)
    t = np.asarray([S0 + i * period_f + phi * period_f for i in range(1, n, 2)])
    frames = [int(round(x)) for x in t]
    end = (S0 + n * period_f) / FPS
    streams = {"s": (M.constant(frames), t / FPS, 0.0, PS.window_starts(end), False)}
    with contextlib.redirect_stdout(io.StringIO()):
        sw = SF.sweep(run, streams, period_f)["s"]
    return {f: [sw[d][f] for d in SF.SHIFTS] for f in forms}


SPREAD = 0.02     # T3s may move by at most this over the shifts (perfect evidence, steady tracker)


@pytest.mark.parametrize("period_f", PERIODS)
@pytest.mark.parametrize("phi", (0.3, 0.5))
def test_a_sub_frame_shift_of_the_cycle_starts_moves_no_t3s(period_f, phi):
    """Perfect backbeat evidence on a steady tracker, every cycle start moved by -1 .. +1 frame in 0.1 steps: the 1x
    form's T3s stays at 2/3 (it predicts the slot every cycle) and the cycle choice's and the bar's at 1 within
    SPREAD."""
    c = shift_curve(period_f, phi)
    assert all(v is not None and abs(v - 2 / 3) <= SPREAD for v in c["1x"]), c["1x"]
    for f in ("chosen", "bar"):
        assert all(v is not None and v >= 1 - SPREAD for v in c[f]), (f, c[f])


def test_mutant_floor_on_the_snap_moves_t3s():
    """The snap before the fix: the same shifts take the 1x form's T3s from 2/3 to 0 (the finding of #346)."""
    with patched(REP, "snap", floor_snap):
        c = shift_curve(31.25, 0.3)
    assert max(c["1x"]) - min(c["1x"]) > 0.5


def test_shift_run_moves_only_the_cycle_starts():
    run = steady_run(25.86, 5)
    sh = SF.shift_run(run, 0.4)
    for (k, a, o), (k2, b, o2) in zip(run.trace, sh.trace):
        assert k == k2 and o == o2 and a[0] == b[0]
        assert b == ([a[0], a[1] - 0.4, *a[2:]] if k == "C" else a)
    assert SF.shift_run(run, 0.0) is run
    assert 0.0 in SF.SHIFTS and len(SF.SHIFTS) == 21


# --- the snap's destinations (the kick gate's per-event verdicts read them) ------------------------------------------


def test_snap_dest_reads_the_snaps_own_choice():
    """A hit with both neighbours free and expecting more takes the one that expects it most, and the other neighbour
    is taken by a later hit: snap_dest must read the snap's choice, not the first held neighbour (with no floor on p
    this case is common; the reconstruction before the fix raised on it). Brute force against the rule written out."""
    h = np.array([0, 1, 0, 1, 0, 1, 1, 0, 1], bool)
    p = np.array([0.6, 0.1, 0.8, 0.8, 0.2, 0.9, 0.1, 0.3, 0.2])
    _, dest = REP.snap_dest(h, p)
    assert dest[[1, 3, 5, 6, 8]].tolist() == [2, 3, 5, 7, 0]
    rng = np.random.default_rng(7)
    for _ in range(3000):
        nb = int(rng.integers(3, 12))
        h = rng.random(nb) < 0.4
        p = np.round(rng.random(nb), 1)
        _, dest = REP.snap_dest(h, p)
        o, want = h.copy(), {}
        for b in np.flatnonzero(h):
            best, pb = b, p[b]
            for nbr in ((b - 1) % nb, (b + 1) % nb):
                if not h[nbr] and not o[nbr] and p[nbr] > pb:
                    best, pb = nbr, p[nbr]
            if best != b:
                o[b], o[best] = False, True
            want[b] = best
        assert all(dest[b] == d for b, d in want.items())


def test_mutant_first_neighbour_reconstruction_misreads():
    """The reconstruction before the fix (the first held neighbour) on the same case raises."""
    def first(hits, out, p):
        nb, dest, taken = len(hits), np.full(len(hits), -1, int), set()
        for b in np.flatnonzero(hits):
            if out[b]:
                dest[b] = b
                continue
            for nbr in ((b - 1) % nb, (b + 1) % nb):
                if out[nbr] and not hits[nbr] and nbr not in taken:
                    dest[b] = nbr
                    taken.add(nbr)
                    break
            if dest[b] < 0:
                raise AssertionError("more than one bin")
        return out, dest
    h = np.array([0, 1, 0, 1, 0, 1, 1, 0, 1], bool)
    p = np.array([0.6, 0.1, 0.8, 0.8, 0.2, 0.9, 0.1, 0.3, 0.2])
    with patched(REP, "snap_dest_from", first):
        with pytest.raises(AssertionError):
            REP.snap_dest(h, p)


# --- events decided late (the snare score's 2 frames): the memory waits for its window -------------------------------


def late_curve(period_f: float, offset_f: float, provider, n: int = 250) -> dict:
    """T3s per form at h = 1 at every shift: an on-beat backbeat `offset_f` frames from the start of every other cycle,
    as chip events (candidate frame, decided DECISION_FRAMES later) read through `provider`."""
    run = steady_run(period_f, n)
    t = np.asarray([S0 + i * period_f + offset_f for i in range(1, n, 2)])
    ev = [(int(round(x)), int(round(x)) + M.DECISION_FRAMES) for x in t]
    end = (S0 + n * period_f) / FPS
    streams = {"s": (provider(ev), t / FPS, 0.0, PS.window_starts(end), False)}
    with contextlib.redirect_stdout(io.StringIO()):
        sw = SF.sweep(run, streams, period_f)["s"]
    return {f: [sw[d][f] for d in SF.SHIFTS] for f in ("1x", "chosen")}


def test_late_decided_events_on_the_beat_survive_any_shift():
    """The snare score's events, on the beat (0.3 frame before the start): with the memory scoring each cycle once its
    window is decided, the 1x form's T3s stays at 2/3 at every shift, as with whole-frame evidence known at once."""
    c = late_curve(29.3, -0.3, M.provider_of)
    assert all(v is not None and abs(v - 2 / 3) <= SPREAD for v in c["1x"]), c["1x"]


def test_mutant_scored_at_the_report_loses_the_events_at_the_window_end():
    """Read at the report (no wait): from the shift that puts the beat in the previous cycle's last frame, the events
    are decided after their cycle is scored and never counted; the 1x form loses its prediction (the cliff found on
    techno-deep-ambience)."""
    c = late_curve(29.3, -0.3, lambda ev: (lambda frame: M.causal_events(ev, frame)))
    assert min(v or 0.0 for v in c["1x"]) < 0.2
