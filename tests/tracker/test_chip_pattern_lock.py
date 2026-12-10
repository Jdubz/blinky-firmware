"""chip_pattern_lock.py, every layer before a real chip's number (plan R9): the predicted hits rebuilt from a stream that
follows PatternLockSignal::nextHit exactly (lines at their own times, printed after their frame), the cycles, the lock
rows, the repeatability rows, mutants that must break the rebuild, and the whole report on a real review with
predictions on its anchors (PL far above chance) and on a random grid (PL near chance)."""

from __future__ import annotations

import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chip_pattern_lock as CP  # noqa: E402
import confidence_study as C  # noqa: E402

FR = CP.FRAME_S


# --- a chip stream, as PatternLockSignal and the console print it ------------------------------------------------------


class Cycle:
    def __init__(self, frame: int, back: float, period: float, bins: list[int]):
        self.frame, self.back, self.period, self.nb, self.bins = frame, back, period, int(period), sorted(bins)

    def next_hit(self, f: int) -> float | None:
        """PatternLockSignal::nextHit: frames from the end of frame f to the next predicted hit, the cycle's bins and
        then the same pattern a period later (3 repetitions), or None."""
        now = f - self.frame
        for rep in range(3):
            for j in self.bins:
                t = -self.back + rep * self.period + j * self.period / self.nb
                if t >= now:
                    return t - now
        return None


def stream(cycles: list[Cycle], t_end_s: float, seed: int = 0, delay=(0.002, 0.010), gap=(0.006, 0.012)):
    """Lines (host time s, pln, ph) from frame cycles[0].frame on: each at its own time, about every 6-12 ms, printed
    after its frame by 2-10 ms (the loop and the serial link), pln rounded to 0.1 frame as the console prints it. The
    lines come in frame order (one loop prints them), and a frame can print twice (the stream's 10 ms against the
    16 ms frames)."""
    rng = np.random.default_rng(seed)
    out = []
    h = (cycles[0].frame + 1) * FR
    last = cycles[0].frame
    while h < t_end_s:
        f = max(last, int(math.floor((h - rng.uniform(*delay)) / FR)))
        last = f
        k = max(i for i, c in enumerate(cycles) if c.frame <= f) if f >= cycles[0].frame else None
        if k is not None:
            c = cycles[k]
            n = c.next_hit(f)
            ph = ((f - c.frame + c.back) / c.period) % 1.0
            out.append((h, None if n is None else round(n, 1), round(ph, 2)))
        h += rng.uniform(*gap)
    return out


def truth(cycles: list[Cycle], t_end_s: float) -> np.ndarray:
    """The hits each cycle stands by: every target of its nextHit at or after its report frame and before the next
    report (as frame-end times: frame f ends at f * FRAME_S)."""
    out = []
    for k, c in enumerate(cycles):
        nxt = cycles[k + 1].frame if k + 1 < len(cycles) else t_end_s / FR - 1
        for rep in range(3):
            for j in c.bins:
                T = c.frame - c.back + rep * c.period + j * c.period / c.nb
                if c.frame <= T < nxt:
                    out.append(T * FR)
    return np.sort(np.asarray(out))


def steady(n: int = 40, period: float = 29.3, bins=(0, 7, 15, 22), first: int = 100) -> list[Cycle]:
    cyc, s = [], first - 0.4
    for _ in range(n):
        f = int(math.ceil(s))
        cyc.append(Cycle(f, f - s, period, list(bins)))
        s += period
    return cyc


def rebuilt(lines) -> tuple[np.ndarray, int]:
    tau = np.asarray([x[0] for x in lines])
    return CP.predicted_hits(tau, [x[1] for x in lines])


def assert_same(got: np.ndarray, want: np.ndarray, until: float | None = None) -> None:
    """One to one within 30 ms, every hit on both sides, each estimate late by at most 26 ms (the earliest line's
    print delay, up to 10 ms, plus its frame's age, under a frame). ``until``: compared up to this time (the stream's last
    100 ms decides only whether its final hit was reached)."""
    if until is not None:
        got, want = got[got < until], want[want < until]
    pairs = C.pair_index(want, got, 0.030)
    assert len(pairs) == len(want) == len(got), (len(pairs), len(want), len(got))
    err = np.asarray([got[j] - want[i] for i, j in pairs])
    assert err.min() >= -1e-9 and err.max() <= 0.026, (err.min(), err.max())


# --- the rebuild -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_steady_pattern_is_rebuilt_hit_for_hit(seed: int) -> None:
    cyc = steady()
    end = (cyc[-1].frame + 20) * FR
    got, withdrawn = rebuilt(stream(cyc, end, seed))
    assert_same(got, truth(cyc, end), end - 0.1)
    # bin 0 of each cycle is before its report: what the stream shows there is the previous cycle's bin 0 a period
    # later, the same hit for an unchanged pattern
    assert withdrawn <= 1


def test_a_changed_pattern_and_period_are_followed() -> None:
    a = steady(15, 29.3, (0, 7, 15, 22))
    s = a[-1].frame - a[-1].back + 29.3
    b = []
    for _ in range(15):  # a new pattern at a new period (a bar-long cycle)
        f = int(math.ceil(s))
        b.append(Cycle(f, f - s, 58.0, [0, 14, 22, 43]))
        s += 58.0
    cyc = a + b
    end = (cyc[-1].frame + 20) * FR
    got, withdrawn = rebuilt(stream(cyc, end, 3))
    assert_same(got, truth(cyc, end), end - 0.1)


def test_a_withdrawn_hit_is_counted_and_left_out() -> None:
    """A report that moves the next hit before it comes: the old target is withdrawn, not a hit."""
    c1 = Cycle(100, 0.2, 30.0, [0, 20])
    c2 = Cycle(112, 0.1, 30.0, [5])      # an early report (a phase correction) at frame 112: bin 20 at ~120 dropped
    end = 200 * FR
    got, withdrawn = rebuilt(stream([c1, c2], end, 4))
    assert withdrawn >= 1
    assert not np.any(np.abs(got - (100 - 0.2 + 20) * FR) < 0.025)
    assert_same(got, truth([c1, c2], end), end - 0.1)


def test_no_prediction_is_no_hit() -> None:
    lines = [(i * 0.01, None, 0.1) for i in range(100)]
    got, withdrawn = rebuilt(lines)
    assert len(got) == 0 and withdrawn == 0


@pytest.mark.parametrize(
    ("name", "value"),
    [("FRAME_S", 0.008), ("GROUP_S", 0.004), ("REACHED_FRAMES", 0.05), ("RISE_FRAMES", 99.0)],
)
def test_mutants_break_the_rebuild(name: str, value: float, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each must fail the exact rebuild: pln in half frames, one hit split into many, reached hits dropped, and a
    passed hit not noticed (bins 3 frames apart: the next hit's estimate can sit within GROUP_S of the last line's,
    each line late by its own print delay and frame age; seed 2 has such a pair)."""
    cyc = steady(bins=(0, 3, 15, 22))
    end = (cyc[-1].frame + 20) * FR
    lines = stream(cyc, end, 2)
    want = truth(cyc, end)
    assert_same(rebuilt(lines)[0], want, end - 0.1)  # the real rule passes this stream
    monkeypatch.setattr(CP, name, value)
    with pytest.raises(AssertionError):
        assert_same(rebuilt(lines)[0], want, end - 0.1)


def test_the_cycles_are_the_phase_wraps() -> None:
    cyc = steady(10)
    end = (cyc[-1].frame + 20) * FR
    lines = stream(cyc, end, 6)
    tau = np.asarray([x[0] for x in lines])
    hits, _ = CP.predicted_hits(tau, [x[1] for x in lines])
    out = CP.phase_cycles(tau, [x[2] for x in lines], [29] * len(lines), hits)
    starts = np.asarray([c[0] for c in out])
    want = np.asarray([c.frame * FR for c in cyc[1:]])     # the first wrap is the 2nd report
    assert len(out) == len(cyc) - 1
    assert np.abs(starts - want).max() < 0.025            # the first line after the report: up to a gap and a delay late
    assert all(abs(p - 29.3 * FR) < 0.02 for _, p, _, _ in out[:-1])
    assert sum(len(c[2]) for c in out) == int(((hits >= starts[0]) & (hits < out[-1][0] + out[-1][1])).sum())


# --- the lock rows ---------------------------------------------------------------------------------------------------


def test_lock_share_and_flips() -> None:
    tau = np.arange(0.0, 60.0, 0.01)
    plk = [int(10 <= t < 40) for t in tau]          # on 30 s of the 60, one flip on and one off
    r = CP.lock_rows(tau, plk, 0.0, 60.0)
    assert r["lock"] == pytest.approx(0.5, abs=0.01) and r["flips"] == pytest.approx(2.0)
    r = CP.lock_rows(tau, plk, 20.0, 60.0)          # after warm-up only
    assert r["lock"] == pytest.approx(0.5, abs=0.01) and r["flips"] == pytest.approx(1.5)


def test_relock_after_a_boundary() -> None:
    tau = np.arange(0.0, 100.0, 0.01)
    plk = [int(not (40 <= t < 47.5)) for t in tau]  # off at the break, on again 2.5 s after the entry at 45
    anchors = np.arange(0.5, 100, 0.5)
    anchors = anchors[(anchors < 38) | (anchors >= 45)]
    r = CP.plk_relock(tau, plk, anchors, [44.0, 80.0], 100.0)
    assert r[0]["entry"] == 45.0 and r[0]["locked"] and r[0]["tau"] == pytest.approx(2.5, abs=0.02)
    assert r[1]["tau"] == 0.0                         # on through the second
    never = CP.plk_relock(tau, [0] * len(tau), anchors, [44.0], 100.0)
    assert not never[0]["locked"] and never[0]["tau"] == pytest.approx(C.TAU_CAP_S)


def test_repeatability_rows() -> None:
    def run(pl: float, pred, lock) -> dict:
        t = np.arange(0.0, 50.0, 0.05)
        return {"PL": {"f": pl, "u": pl}, "span": [10.0, 50.0], "pred": list(pred), "plk_t": t.tolist(),
                "plk": [int(lock(x)) for x in t]}
    base = np.arange(10.0, 50.0, 0.5)
    a = run(0.30, base, lambda x: x >= 20)
    b = run(0.25, base + 0.010, lambda x: x >= 30)    # every hit 10 ms later; locked 10 s later
    r = CP.repeatability([a, b])
    assert r["spread"] == pytest.approx(0.05)
    assert r["agree"] == pytest.approx(1.0)
    assert r["lock_agree"] == pytest.approx(0.75, abs=0.01)
    c = run(0.30, base + 0.030, lambda x: x >= 20)    # beyond 25 ms: no agreement
    assert CP.repeatability([a, c])["agree"] == pytest.approx(0.0)
    assert CP.repeatability([a])["spread"] is None


# --- the whole report on a real review ---------------------------------------------------------------------------------


def record(stem: str, variant: int, run: int, hits: np.ndarray, seek: float, dur: float, lag_ms: float,
           track_s: float) -> dict:
    """A run record as the box publishes it, whose chip predicts `hits` (track clock) through a steady cycle grid."""
    lag = lag_ms / 1000.0
    period = 0.5
    t = np.arange(0.0, dur, 0.01)
    track_t = t - lag + seek
    pln, ph = [], []
    hits = np.sort(hits)
    for x in track_t:
        i = int(np.searchsorted(hits, x + 1e-9))
        pln.append(None if i >= len(hits) else round((hits[i] - x) / FR, 1))
        ph.append(round(((x - seek) / period) % 1.0, 2))
    cap = {"audio_start": {"lag_ms": lag_ms}, "clock": {"drift_ms": 0.0},
           "music": {"t": t.round(4).tolist(), "fields": {"pln": pln, "ph": ph, "per": [31] * len(t),
                                                          "plk": [int(x > seek + 15) for x in track_t]}}}
    return {"schema": CP.SCHEMA, "job": "j", "sha": "s", "version": "b0", "unit": {"track": stem, "variant": variant,
            "run": run}, "seek_s": seek, "duration_ms": dur * 1000, "track_s": track_s,
            "chips": {"nrf52840": {"capture": cap, "score": None}}, "_file": f"{variant}-{run}.json.gz"}


def test_the_report_on_a_review(tmp_path: Path) -> None:
    from drum_errors_study import reviewed
    from run_tracker_eval import CORPUS
    stem = reviewed()[0]
    truth_ = CP.Truth(stem, CORPUS, 120.0)
    at = truth_.anchors.t
    seek, dur = 5.0, 90.0
    on = at[(at > seek) & (at < seek + dur)]
    rng = np.random.default_rng(0)
    off = np.sort(rng.uniform(seek, seek + dur, len(on)))
    recs = [record(stem, 0, r, on + 0.003 * r, seek, dur, 230.0, 120.0) for r in (1, 2)]
    recs += [record(stem, 3, r, off, seek, dur, 230.0, 120.0) for r in (1, 2)]
    for i, rec in enumerate(recs):
        (tmp_path / f"{i:03d}.json.gz").write_bytes(gzip.compress(json.dumps(rec).encode()))
    out = tmp_path.parent / f"{tmp_path.name}-out.json"
    assert CP.main(["--captures", str(tmp_path), "--json", str(out), "--no-lag-search"]) == 0
    rep = json.loads(out.read_text())
    k, ks = rep["chips"]["nrf52840"]["K"], rep["chips"]["nrf52840"]["K_snare"]
    assert k["PL_f"]["mean"] > 0.3 and abs(ks["PL_f"]["mean"]) < 0.1, (k["PL_f"], ks["PL_f"])
    assert k["agree"] == pytest.approx(1.0) and k["spread"] < 0.05 and k["lock_agree"] == pytest.approx(1.0)
    assert k["lag_ms"] == pytest.approx(230.0)
    assert ks["minus_K_f"]["mean"] < -0.25
    # the lag search finds the measured lag: the predictions sit on the anchors at offset 0
    rec = CP.load_captures(tmp_path)[0]
    s = CP.lag_search(rec, "nrf52840", truth_)
    assert abs(s["best_offset_ms"]) <= 8 and s["F_best"] == pytest.approx(s["F_at_0"], abs=0.02)


def test_a_record_of_another_schema_is_refused(tmp_path: Path) -> None:
    (tmp_path / "x.json").write_text(json.dumps({"schema": "other"}))
    with pytest.raises(ValueError, match="schema"):
        CP.load_captures(tmp_path)
