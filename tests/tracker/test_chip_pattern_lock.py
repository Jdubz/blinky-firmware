"""chip_pattern_lock.py, every layer before a real chip's number (plan R9): the predicted hits rebuilt from a stream that
follows PatternLockSignal::nextHit exactly (lines at their own times, printed after their frame), the cycles, the lock
rows, the repeatability rows, mutants that must break the rebuild, and the whole report on a real review with
predictions on its anchors (PL far above chance) and on a random grid (PL near chance).

The cycle record (blinky-firmware#454): the masks read bit for bit (PatternLockSignal::writeRecord's text), the chip's
frame clock recovered from sf through print delays and a crystal's drift (and refused when the frames jump), each
cycle placed as the host places it, lost records and a wrong variant refused, and the whole report with records: a
signal on the anchors against a fold off them reads gain at h = 1, 2 and 4 (and the reverse loss), the flips from
the records' lock bits, the phase 4 conditions; mutants (the masks read high bit first, the clock from the mean
delay) break it."""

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



# --- the cycle record ------------------------------------------------------------------------------------------------


def hexmask(bins: list[int], n: int) -> str:
    """PatternLockSignal::writeRecord's mask: ceil(n / 8) bytes, bin j at byte j / 8, bit j % 8."""
    raw = bytearray((n + 7) // 8)
    for j in bins:
        raw[j >> 3] |= 1 << (j & 7)
    return raw.hex()


def test_masks_read_as_the_chip_writes_them() -> None:
    # the unit test's known text: bins 0, 4 and 11 of 12 are "1108"
    assert hexmask([0, 4, 11], 12) == "1108"
    assert CP.mask_bins("1108", 12) == [0, 4, 11]
    assert CP.mask_bins("", 0) == [] and CP.mask_bins("00", 1) == []
    r = CP.Record([7, 3, 1234, -5, 2162688, 1, 12, "1108", 0, "", 0], 0)
    assert r.start == pytest.approx(1234 + 5 / 65536) and r.period == pytest.approx(33.0) and r.fbins == []
    for bad, n in (("11", 12), ("1108", 4), ("zz", 8)):
        with pytest.raises(ValueError):
            CP.mask_bins(bad, n)
    with pytest.raises(ValueError):
        CP.Record([1, 0, 10, 0, 0, 0, 1, "00", 0, "", 0], 0)   # a period of 0


class Chip:
    """A chip's frame clock against the host's: frame f ends at host time c + f FRAME_S (1 + drift)."""

    def __init__(self, c: float = 0.137, drift: float = 40e-6):
        self.c, self.k = c, FR * (1.0 + drift)

    def frame_at(self, h: float) -> float:
        return (h - self.c) / self.k

    def host(self, f: float) -> float:
        return self.c + f * self.k


def rec_stream(chip: Chip, cycles: list[tuple[float, float, list[int], int, list[int], int, int, int]], dur: float,
               variant: int = 0, seed: int = 0, delay=(0.002, 0.010), gap=(0.006, 0.012)) -> dict:
    """A capture's music columns: lines at their own host times (each frame printed 2-10 ms after it ends), sf on each,
    and each cycle's record on the first line whose frame is at or past its report. cycles: (start host s, period host
    s, sig bins, n, fold bins, fn, lock, fold lock)."""
    rng = np.random.default_rng(seed)
    reps = []
    for k, (hs, hp, bins, n, fb, fn, lk, fl) in enumerate(cycles):
        start = chip.frame_at(hs)
        frame = int(math.ceil(start))
        back = frame - start
        reps.append((frame, [k + 1, variant, frame, int(round(back * CP.Q16)), int(round(hp / chip.k * CP.Q16)), lk, n,
                             hexmask(bins, n), fn, hexmask(fb, fn), fl]))
    t, sf, plr = [], [], []
    h, nxt, last = chip.c + 0.02, 0, 0      # the stream from the chip's first frame on
    while h < dur:
        f = max(last, int(math.floor(chip.frame_at(h - rng.uniform(*delay)))))
        last = f
        t.append(round(h, 4))
        sf.append(f)
        if nxt < len(reps) and f >= reps[nxt][0]:
            plr.append(reps[nxt][1])
            nxt += 1
        else:
            plr.append(None)
        h += rng.uniform(*gap)
    return {"t": t, "fields": {"sf": sf, "plr": plr}}


def test_the_frame_clock_through_delays_and_drift() -> None:
    chip = Chip()
    cols = rec_stream(chip, [], 120.0)
    c0, c1, res = CP.frame_clock(np.asarray(cols["t"]), cols["fields"]["sf"])
    # T(f) is the frame's end plus the shortest print delay (2 ms) and frame age: within 3 ms of 2 ms late
    for f in (1000, 4000, 7000):
        late = (c0 + (1 + c1) * f * FR) - chip.host(f)
        assert 0.0 <= late <= 0.004, late
    assert abs(c1 - 40e-6) < 15e-6 and res < 0.004


def test_the_frame_clock_refuses_a_jump() -> None:
    cols = rec_stream(Chip(), [], 120.0)
    sf = [f + (300 if i > len(cols["t"]) // 2 else 0) for i, f in enumerate(cols["fields"]["sf"])]
    with pytest.raises(ValueError, match="strays"):
        CP.frame_clock(np.asarray(cols["t"]), sf)
    with pytest.raises(ValueError, match="too few"):
        CP.frame_clock(np.asarray(cols["t"][:10]), cols["fields"]["sf"][:10])


def steady_records(n: int = 30, start: float = 2.0, period: float = 0.5, bins=(0, 16, 40), nb: int = 64,
                   fold=(8,), fn: int = 32) -> list:
    return [(start + k * period, period, list(bins), nb, list(fold), fn, int(k >= 3), 0) for k in range(n)]


def test_each_cycle_is_placed_as_the_host_places_it() -> None:
    chip = Chip(drift=0.0)
    cyc = steady_records()
    cols = rec_stream(chip, cyc, 20.0)
    cap = {"music": cols}
    recs = CP.records(cap)
    assert [r.cycle for r in recs] == list(range(1, 31))
    clock = CP.frame_clock(np.asarray(cols["t"]), cols["fields"]["sf"])
    out = CP.record_cycles(recs, clock)
    for k, (hs, hp, bins, nb, fb, fn, _, _) in enumerate(cyc):
        s, p, times, n = out["sig"][k]
        assert abs(s - hs) <= 0.004 and abs(p - hp) < 2e-5 and n == nb   # the slope: a few ppm of 0.5 s
        assert np.allclose(times - s, np.asarray(bins) / nb * hp, atol=1e-9)
        s2, p2, ft, n2 = out["fold"][k]
        assert s2 == s and n2 == fn and np.allclose(ft - s, np.asarray(fb) / fn * hp, atol=1e-9)
    # the records' lock bits: on from the 4th report, never off again: one flip
    fl = CP.record_flips(recs, clock, "lock", 0.0, 20.0)
    assert fl["flips"] == pytest.approx(3.0) and 0.0 < fl["lock"] < 1.0
    assert CP.record_flips(recs, clock, "flock", 0.0, 20.0)["flips"] == 0.0


def test_a_record_sent_again_is_read_once() -> None:
    cols = rec_stream(Chip(), steady_records(5), 6.0)
    i = next(k for k, v in enumerate(cols["fields"]["plr"]) if v is not None)
    cols["fields"]["plr"][i + 1] = cols["fields"]["plr"][i]       # the stream re-armed on the same cycle
    assert len(CP.records({"music": cols})) == 5


def rec_record(stem: str, variant: int, run: int, sig_t: np.ndarray, fold_t: np.ndarray, seek: float, dur: float,
               lag_ms: float, track_s: float, unit_variant: int | None = None, drop: int = 0,
               locks=None, drop_at: int = 10) -> dict:
    """A run record whose chip's records predict sig_t (signal) and fold_t (fold) on the track clock, through cycles
    of 0.5 s (64 bins, about 8 ms each) from the run's start, its lines carrying sf and plr. drop: cycle records lost,
    from the drop_at-th on.
    locks(k) -> (lock, fold lock) per cycle."""
    lag = lag_ms / 1000.0
    chip = Chip()
    P, nb = 0.5, 64
    cyc = []
    for k in range(int(dur / P) - 1):
        hs = 0.05 + k * P                       # host time of the cycle's start
        ts = hs - lag + seek                    # its track time
        sb = sorted({int(round((x - ts) / P * nb)) % nb for x in sig_t if ts <= x < ts + P})
        fb = sorted({int(round((x - ts) / P * nb)) % nb for x in fold_t if ts <= x < ts + P})
        lk, fl = locks(k) if locks else (1, 0)
        cyc.append((hs, P, sb, nb, fb, nb, lk, fl))
    cols = rec_stream(chip, cyc, dur, variant if unit_variant is None else unit_variant, seed=run)
    if drop:
        idx = [i for i, v in enumerate(cols["fields"]["plr"]) if v is not None]
        for i in idx[drop_at:drop_at + drop]:
            cols["fields"]["plr"][i] = None
    tau = np.asarray(cols["t"]) - lag + seek
    hits = np.sort(sig_t)
    pln, ph = [], []
    for x in tau:
        i = int(np.searchsorted(hits, x + 1e-9))
        pln.append(None if i >= len(hits) else round((hits[i] - x) / FR, 1))
        ph.append(round(((x - seek) / P) % 1.0, 2))
    cols["fields"].update(pln=pln, ph=ph, per=[31] * len(tau), plk=[1] * len(tau))
    cap = {"audio_start": {"lag_ms": lag_ms}, "clock": {"drift_ms": 0.0}, "music": cols}
    return {"schema": CP.SCHEMA, "job": "j", "sha": "s", "version": "b0", "unit": {"track": stem, "variant": variant,
            "run": run}, "seek_s": seek, "duration_ms": dur * 1000, "track_s": track_s,
            "chips": {"esp32s3": {"capture": cap, "score": None}}, "_file": f"{variant}-{run}.json.gz"}


def review_setup():
    from drum_errors_study import reviewed
    from run_tracker_eval import CORPUS
    stem = reviewed()[0]
    truth_ = CP.Truth(stem, CORPUS, 120.0)
    at = truth_.anchors.t
    seek, dur = 5.0, 90.0
    on = at[(at > seek) & (at < seek + dur)]
    off = np.sort(np.random.default_rng(0).uniform(seek, seek + dur, len(on)))
    return stem, truth_, seek, dur, on, off


def report_with_records(tmp_path: Path, locks_k=None) -> dict:
    stem, _truth, seek, dur, on, off = review_setup()
    recs = [rec_record(stem, 0, r, on, off, seek, dur, 230.0, 120.0, locks=locks_k) for r in (1, 2)]
    recs += [rec_record(stem, 3, r, off, on, seek, dur, 230.0, 120.0) for r in (1, 2)]
    for i, rec in enumerate(recs):
        (tmp_path / f"{i:03d}.json.gz").write_bytes(gzip.compress(json.dumps(rec).encode()))
    out = tmp_path.parent / f"{tmp_path.name}-out.json"
    assert CP.main(["--captures", str(tmp_path), "--json", str(out), "--no-lag-search"]) == 0
    return json.loads(out.read_text())["chips"]["esp32s3"]


def test_the_fold_row_from_the_records(tmp_path: Path) -> None:
    # K: the signal on the anchors, the fold off them, its lock changing every 8 cycles (4 s), the fold's never.
    # K_snare: the reverse.
    rows = report_with_records(tmp_path, locks_k=lambda k: (int((k // 8) % 2 == 0), 0))
    k, ks = rows["K"]["record"], rows["K_snare"]["record"]
    assert k["minus_fold_h1_f"]["mean"] > 0.3 and k["minus_fold_h1_u"]["mean"] > 0.3
    assert ks["minus_fold_h1_f"]["mean"] < -0.3
    # h = 2 and 4 extrapolate each cycle's pattern 1 and 3 periods on: the anchors only roughly repeat at 0.5 s, so
    # less is left, still above the fold's
    assert k["minus_fold_h2_f"]["mean"] > 0.1 and k["minus_fold_h4_f"]["mean"] > 0.0
    assert all("bh_q" in k[f"minus_fold_h{h}_{r}"] for h in (2, 4) for r in ("f", "u"))
    assert k["own"]["sig_h1_f"]["mean"] > 0.3 and abs(k["own"]["fold_h1_f"]["mean"]) < 0.1
    # one track: no test can decide it (Holm's family of 2, sign-flip on one value): within noise, never gain
    assert k["reading"].startswith("within noise") and k["phase4"]["1_gain_over_fold"] is False
    # the lock flips every 8 cycles of 0.5 s: 15 a minute; the fold's never
    assert k["flips_per_min"]["sig"] == pytest.approx(15.0, abs=1.0) and k["flips_per_min"]["fold"] == 0.0
    assert k["phase4"]["3_flips_within_fold"] is False and ks["phase4"]["3_flips_within_fold"] is True
    assert k["spread"]["sig"] < 0.05 and k["phase4"]["2_spread_within_fold"] is True
    assert k["records_lost"] == 0 and k["clock_ms_max"] < 4.0
    # the record's h = 1 hits and pln's are the same hits
    assert k["rec_vs_pln_agree"] > 0.9
    assert rows["K"]["agree_record"] == pytest.approx(1.0, abs=0.02)


def test_lost_records_and_a_wrong_variant_fail_the_run(tmp_path: Path) -> None:
    stem, truth_, seek, dur, on, off = review_setup()
    # 178 cycle records: 10 lost (5.6%) is past the box's 5%, so the run fails
    lost = CP.score_run(rec_record(stem, 0, 1, on, off, seek, dur, 230.0, 120.0, drop=10, drop_at=60), "esp32s3",
                        truth_)
    assert "lost" in lost["error"]
    wrong = CP.score_run(rec_record(stem, 3, 1, on, off, seek, dur, 230.0, 120.0, unit_variant=0), "esp32s3", truth_)
    assert "another variant" in wrong["error"]
    ok = CP.score_run(rec_record(stem, 0, 1, on, off, seek, dur, 230.0, 120.0, drop=1), "esp32s3", truth_)
    assert "error" not in ok and ok["record"]["records_lost"] == 1


def test_lost_records_skip_their_span_not_the_run() -> None:
    """Records lost after the warm-up (4 cycles of 0.5 s at 30 s): the run is scored, the anchors in the lost span are
    neither hits nor misses, so a signal on every anchor keeps its PL; the fold (off the anchors) keeps its own."""
    stem, truth_, seek, dur, on, off = review_setup()
    full = CP.score_run(rec_record(stem, 0, 1, on, off, seek, dur, 230.0, 120.0), "esp32s3", truth_)
    gap = CP.score_run(rec_record(stem, 0, 1, on, off, seek, dur, 230.0, 120.0, drop=4, drop_at=60), "esp32s3",
                       truth_)
    assert "error" not in gap, gap.get("error")
    r = gap["record"]
    assert r["records_lost"] == 4 and r["lost_s"] == pytest.approx(2.0, abs=0.05) and r["anchors_skipped"] >= 2
    for p in ("sig_h1", "fold_h1"):
        for rd in ("f", "u"):
            assert r["PL"][p][rd] == pytest.approx(full["record"]["PL"][p][rd], abs=0.008), (p, rd)
    assert r["diag"]["sig"]["R"] == pytest.approx(full["record"]["diag"]["sig"]["R"], abs=0.005)


def test_lost_spans_and_in_spans() -> None:
    class R:
        def __init__(self, cycle, frame, period):
            self.cycle, self.frame, self.back, self.period = cycle, frame, 0.0, period
            self.start = frame
    recs = [R(1, 0, 10), R(2, 10, 10), R(5, 40, 10), R(6, 50, 10)]
    spans = CP.lost_spans(recs, (1.0, 0.0, 0.0))
    assert spans == [pytest.approx((1.0 + 20 * CP.FRAME_S, 1.0 + 40 * CP.FRAME_S))]
    t = np.array([1.0 + 19 * CP.FRAME_S, 1.0 + 20 * CP.FRAME_S, 1.0 + 39.9 * CP.FRAME_S, 1.0 + 40 * CP.FRAME_S])
    assert CP.in_spans(t, spans).tolist() == [False, True, True, False]
    assert CP.lost_spans(recs[:2], (1.0, 0.0, 0.0)) == []


def test_mutants_break_the_record_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The masks read high bit first, and the frame clock from the mean print delay (not the earliest): each must fail
    a test above."""
    real = CP.mask_bins

    def msb_first(h: str, n: int) -> list[int]:
        raw = bytes.fromhex(h)
        return [j for j in range(8 * len(raw)) if (raw[j >> 3] >> (7 - (j & 7))) & 1 and j < n]

    monkeypatch.setattr(CP, "mask_bins", msb_first)
    with pytest.raises(AssertionError):
        test_masks_read_as_the_chip_writes_them()
    monkeypatch.setattr(CP, "mask_bins", real)

    real_clock = CP.frame_clock

    def mean_clock(tau, sf):
        ok = [x is not None for x in sf]
        t = np.asarray(tau, float)[ok]
        x = np.asarray([float(v) for v in sf if v is not None]) * FR
        c1, c0 = np.polyfit(x, t - x, 1)
        return float(c0), float(c1), 0.0

    monkeypatch.setattr(CP, "frame_clock", mean_clock)
    with pytest.raises(AssertionError):
        test_the_frame_clock_through_delays_and_drift()
    monkeypatch.setattr(CP, "frame_clock", real_clock)

    # the lost cycles' anchors counted as misses (the span not skipped): the signal's PL falls with the lost records
    real_spans = CP.in_spans
    monkeypatch.setattr(CP, "in_spans", lambda t, spans: np.zeros(len(np.asarray(t)), bool))
    with pytest.raises(AssertionError):
        test_lost_records_skip_their_span_not_the_run()
    monkeypatch.setattr(CP, "in_spans", real_spans)


# --- where a predictor wins or loses (diagnostics) ---------------------------------------------------------------------


def test_near_duplicates_on_the_cycle_circle() -> None:
    P = 0.5
    cyc = [(10.0, P, np.array([10.10, 10.13]), 64),      # 30 ms apart: one match window
           (10.5, P, np.array([10.60, 10.80]), 64),      # 200 ms apart
           (11.0, P, np.array([11.02, 11.49]), 64),      # 470 ms apart, but 30 ms across the cycle's end
           (11.5, P, np.zeros(0), 64),                   # abstains: not counted
           (9.0, P, np.array([9.10, 9.12]), 64)]         # before t_from: not counted
    assert CP.near_duplicate_share(cyc, 10.0) == pytest.approx(2 / 3)
    assert CP.near_duplicate_share(cyc[3:4], 10.0) is None


def test_false_predictions_on_the_beat_grid() -> None:
    grid = {"origin_s": 1.0, "beat_s": 0.5}
    # the beat, its 16th after, the 8th off-beat; each up to 20 ms early or late (half a 16th is 62.5 ms here)
    t = np.array([1.0, 3.0 - 0.02, 1.125, 2.125 + 0.02, 1.25, 4.25 - 0.02])
    assert CP.grid_16ths(t, grid) == pytest.approx([1 / 3, 1 / 3, 1 / 3, 0.0], abs=1e-4)
    assert CP.grid_16ths(np.zeros(0), grid) is None


def test_lock_validity_splits_the_windows_by_the_lock() -> None:
    starts = [float(w) for w in range(0, 20)]                      # 4 s windows, 1 s hop
    at = np.array([0.0, 10.0])
    lock = np.array([1, 0])                                       # on until 10 s, off after
    f_win = [0.9 if w + C.WIN_S / 2 <= 10.0 else 0.4 for w in starts]
    v = CP.lock_validity(at, lock, starts, f_win)
    assert v == pytest.approx(0.5)
    # a window with the lock on for exactly half of it counts as on
    assert CP.lock_validity(np.array([0.0, 2.0]), np.array([1, 0]), [0.0] * 3 + [10.0] * 3,
                            [1.0] * 3 + [0.0] * 3) == pytest.approx(1.0)
    # too few windows on one side: not measured
    assert CP.lock_validity(at, lock, starts[:8], f_win[:8]) is None
    # unscored windows (nan) are left out
    assert CP.lock_validity(at, lock, starts, [float("nan")] * 4 + f_win[4:]) == pytest.approx(0.5)


def test_the_diagnostics_through_the_records(tmp_path: Path) -> None:
    """The signal on the anchors plus false hits on the 8th off-beat, the fold on the anchors only; the signal's lock
    on for 4 s while it is right and off for 4 s while it is random."""
    stem, truth_, seek, dur, on, off = review_setup()
    g, at = truth_.grid, truth_.anchors.t
    k = np.arange(math.ceil((seek - g["origin_s"]) / g["beat_s"]), (seek + dur - g["origin_s"]) / g["beat_s"])
    off8 = g["origin_s"] + (k + 0.5) * g["beat_s"]
    off8 = off8[np.min(np.abs(off8[:, None] - at[None, :]), axis=1) > 0.06]
    # false hits land on nothing: not on a don't-care event either (the unlabelled repeats, 2026-12-22: an off-beat hat
    # is a real, repeating event, so a prediction on it is neither a hit nor false)
    if len(truth_.minor):
        off8 = off8[np.min(np.abs(off8[:, None] - np.asarray(truth_.minor)[None, :]), axis=1) > 0.06]
    assert len(off8) > 20, "too few off-beat 8ths left with nothing on them"
    run = CP.score_run(rec_record(stem, 0, 1, np.sort(np.concatenate([on, off8])), on, seek, dur, 230.0, 120.0),
                       "esp32s3", truth_)
    d = run["record"]["diag"]
    n_on = ((on > seek + CP.WARMUP_S)).sum()
    n_off = ((off8 > seek + CP.WARMUP_S) & (off8 < seek + dur - 0.23)).sum()
    assert d["sig"]["P"] == pytest.approx(n_on / (n_on + n_off), abs=0.08)
    assert d["sig"]["R"] > 0.9 and d["fold"]["R"] > 0.9 and d["fold"]["P"] > 0.9
    assert d["sig"]["fp_16ths"][2] > 0.9
    # one more prediction per cycle for each off-beat hit: n_off over the cycles after the warm-up (0.5 s each)
    n_cyc = (dur - 0.23 - CP.WARMUP_S) / 0.5
    assert d["sig"]["bins_per_cycle"] - d["fold"]["bins_per_cycle"] == pytest.approx(n_off / n_cyc, abs=0.08)
    assert d["fold"]["near_dup"] < 0.1
    assert run["input"] == {"transients_per_s": 0.0, "kick_r50": None, "snare_r50": None, "drum_f": None}

    # validity: right while locked, random while not
    seg = lambda x: ((x - seek) // 4.0) % 2 == 0             # noqa: E731
    sig = np.sort(np.concatenate([on[seg(on)], off[~seg(off)]]))
    locks = lambda c: (int(((0.05 + c * 0.5) // 4.0) % 2 == 0), 1)  # noqa: E731
    v = CP.score_run(rec_record(stem, 0, 1, sig, on, seek, dur, 230.0, 120.0, locks=locks), "esp32s3", truth_)
    assert v["record"]["diag"]["sig"]["validity"] > 0.3
    assert v["record"]["diag"]["sig"]["lock"] == pytest.approx(0.5, abs=0.1)
    assert v["record"]["diag"]["fold"]["validity"] is None       # the fold's lock never off: no split


def test_the_diagnostics_in_the_report(tmp_path: Path) -> None:
    rows = report_with_records(tmp_path)
    d = rows["K"]["record"]["diag"]
    # K: the signal on the anchors, the fold off them
    assert d["sig_minus_fold"]["P"]["mean"] > 0.5 and d["sig_minus_fold"]["R"]["mean"] > 0.5
    assert set(d["sig"]) >= set(CP.DIAG_SCALARS) | {"fp_16ths"}
    md = CP.markdown(json.loads((tmp_path.parent / f"{tmp_path.name}-out.json").read_text()))
    assert "Where the signal wins or loses against the fold" in md and "K: per track" in md
    assert "### What each chip heard" in md


def test_mutants_break_the_diagnostics(monkeypatch: pytest.MonkeyPatch) -> None:
    """A beat grid read by floor (an early hit falls a 16th back), a validity split the wrong way round, and the
    near-duplicate gaps without the wrap across the cycle's end: each must fail a test above."""
    real16 = CP.grid_16ths

    def floor16(times, grid):
        t = np.asarray(times, float)
        if not len(t):
            return None
        k = np.floor((t - grid["origin_s"]) / grid["beat_s"] * 4).astype(int) % 4
        return [round(float(x), 4) for x in np.bincount(k, minlength=4) / len(t)]

    monkeypatch.setattr(CP, "grid_16ths", floor16)
    with pytest.raises(AssertionError):
        test_false_predictions_on_the_beat_grid()
    monkeypatch.setattr(CP, "grid_16ths", real16)

    realv = CP.lock_validity

    def reversed_split(at, lock, starts, f_win, min_windows=CP.VALIDITY_MIN_WINDOWS):
        v = realv(at, lock, starts, f_win, min_windows)
        return None if v is None else -v

    monkeypatch.setattr(CP, "lock_validity", reversed_split)
    with pytest.raises(AssertionError):
        test_lock_validity_splits_the_windows_by_the_lock()
    monkeypatch.setattr(CP, "lock_validity", realv)

    def no_wrap(cycles, t_from, tol=C.PL_TOL):
        n = k = 0
        for c in cycles:
            t = np.sort(np.asarray(c[2], float))
            if c[0] < t_from or not len(t):
                continue
            n += 1
            k += bool(len(t) > 1 and np.diff(t).min() < tol)
        return k / n if n else None

    monkeypatch.setattr(CP, "near_duplicate_share", no_wrap)
    with pytest.raises(AssertionError):
        test_near_duplicates_on_the_cycle_circle()


# --- the picker's margin at the kicks (plan §7 item 7a) ---------------------------------------------------------------


def margin_scene():
    """Lines every frame for 30 s, mean 3 throughout and odf 2 between the hits. Kicks every 0.5 s from 2 s, peaking
    30 ms after each: r = 1.5 and 0.75 in turn from 10 s on (100 before it: the warm-up, left out), with a decoy of
    50 at 40 ms before and 100 ms after each (outside the window). Snares 250 ms after each kick, odf 20 within 90 ms
    of them (left out of between). A transient 10 ms after every other kick (the clear ones)."""
    tau = np.arange(0.0, 30.0, FR)
    kicks = np.arange(2.0, 30.0, 0.5)
    snares = kicks + 0.25
    odf = np.full(len(tau), 2.0)
    for sn in snares:
        odf[np.abs(tau - sn) < 0.09] = 20.0
    trans = []
    for n, k in enumerate(kicks):
        for dt, v in ((-0.040, 50.0), (0.100, 50.0)):
            odf[int(np.argmin(np.abs(tau - (k + dt))))] = v
        clear = n % 2 == 0
        odf[int(np.argmin(np.abs(tau - (k + 0.030))))] = 100.0 if k < 10 else (3 + 8 * (1.5 if clear else 0.75))
        if clear:
            trans.append(k + 0.010)
    pkf = [[round(float(o), 1), 3.0] for o in odf]
    return tau, pkf, kicks, snares, np.asarray(trans)


def test_the_margin_at_the_kicks() -> None:
    tau, pkf, kicks, snares, trans = margin_scene()
    m = CP.picker_margin(tau, pkf, kicks, snares, trans, 10.0, 30.0)
    assert m["kicks"] == 40
    assert m["odf_kick"] == pytest.approx(12.0) and m["mean_kick"] == pytest.approx(3.0)
    assert m["clear"] == pytest.approx(0.5) and m["near"] == pytest.approx(0.5)
    assert m["detected"] == pytest.approx(0.5) and m["r_median"] == pytest.approx(1.125)
    assert m["odf_between"] == pytest.approx(2.0)
    # lines without pkf (older firmware) read as no margin at all
    assert CP.picker_margin(tau, [None] * len(tau), kicks, snares, trans, 10.0, 30.0) is None


def margin_input(lower_nrf: int, split_yes: int) -> dict:
    """Two chips on 18 tracks: the nRF52840's odf at the kicks lower on `lower_nrf`, and on `split_yes` of the 7
    split tracks the lower-recall chip (the S3 on techno-minimal-01, the nRF52840 on the rest) more near misses."""
    tracks = sorted(set(CP.PKF_SPLIT_TRACKS) | set(f"t{i:02d}" for i in range(18 - len(CP.PKF_SPLIT_TRACKS))))
    inp = {c: {"kick_r50": {}, "margin": {}} for c in ("nrf52840", "esp32s3")}
    split = list(CP.PKF_SPLIT_TRACKS)
    for i, t in enumerate(tracks):
        s3_low = t == "techno-minimal-01"
        inp["nrf52840"]["kick_r50"][t], inp["esp32s3"]["kick_r50"][t] = (0.9, 0.6) if s3_low else (0.4, 0.9)
        yes = t in split and split.index(t) < split_yes
        lo_near, hi_near = (0.4, 0.1) if yes else (0.1, 0.4)
        n_near, s_near = (hi_near, lo_near) if s3_low else (lo_near, hi_near)
        inp["nrf52840"]["margin"][t] = {"odf_kick": 5.0 if i < lower_nrf else 9.0, "near": n_near}
        inp["esp32s3"]["margin"][t] = {"odf_kick": 7.0, "near": s_near}
    return inp


def test_the_margin_verdict_is_the_fixed_test() -> None:
    v = CP.margin_verdict(margin_input(14, 5))
    assert v["holds"] and v["i"]["yes"] == 5 and v["i"]["of"] == 7 and v["ii"] == {"yes": 14, "of": 18, "need": 14}
    lo = {x["track"]: x["lower"] for x in v["i"]["tracks"]}
    assert lo["techno-minimal-01"] == "esp32s3" and lo["dubstep-edm-halftime"] == "nrf52840"
    assert not CP.margin_verdict(margin_input(13, 7))["holds"]
    assert not CP.margin_verdict(margin_input(18, 4))["holds"]
    assert "error" in CP.margin_verdict({"nrf52840": {}})


def test_the_margin_through_the_report(tmp_path: Path) -> None:
    from drum_errors_study import reviewed
    from run_tracker_eval import CORPUS
    stem = reviewed()[0]
    truth_ = CP.Truth(stem, CORPUS, 120.0)
    seek, dur, lag = 5.0, 90.0, 0.230
    rec = record(stem, 3, 1, truth_.anchors.t, seek, dur, lag * 1000, 120.0)
    cap = rec["chips"]["nrf52840"]["capture"]
    tau = np.asarray(cap["music"]["t"]) - lag + seek
    kk = truth_.kicks
    near_kick = np.array([bool(len(kk)) and np.min(np.abs(kk - x)) < 0.012 for x in tau + 0.02])
    cap["music"]["fields"]["pkf"] = [[20.0, 3.0] if k else [2.0, 3.0] for k in near_kick]
    cap["transients"] = [{"t": round(float(k + lag - seek), 4), "strength": 1.0} for k in kk
                         if seek < k < seek + dur]
    (tmp_path / "000.json.gz").write_bytes(gzip.compress(json.dumps(rec).encode()))
    out = tmp_path.parent / f"{tmp_path.name}-out.json"
    assert CP.main(["--captures", str(tmp_path), "--json", str(out), "--no-lag-search"]) == 0
    rep = json.loads(out.read_text())
    m = rep["input"]["nrf52840"]["margin"][stem]
    assert m["odf_kick"] == pytest.approx(20.0) and m["clear"] == pytest.approx(1.0)
    assert m["detected"] == pytest.approx(1.0) and m["odf_between"] == pytest.approx(2.0)
    assert "error" in rep["margin_verdict"]          # one chip: the fixed test needs both
    md = CP.markdown(rep)
    assert "The picker's margin at the kicks" in md and "needs both chips" in md


def test_mutants_break_the_margin(monkeypatch: pytest.MonkeyPatch) -> None:
    """The window turned round (reaching the decoy before each kick), no tolerance for a detection, and between the
    hits measured from the kicks alone (the snares' lines counted): each must fail the margin's test."""
    for name, value in (("PKF_WIN", (-0.080, 0.020)), ("PKF_DETECT_S", 0.0)):
        with monkeypatch.context() as mp:
            mp.setattr(CP, name, value)
            with pytest.raises(AssertionError):
                test_the_margin_at_the_kicks()
    real = CP.picker_margin

    def kicks_only(tau, pkf, kicks, snares, trans, t_from, end):
        return real(tau, pkf, kicks, np.empty(0), trans, t_from, end)

    monkeypatch.setattr(CP, "picker_margin", kicks_only)
    with pytest.raises(AssertionError):
        test_the_margin_at_the_kicks()


# --- plan 7a's picker comparison -----------------------------------------------------------------------------------


def picker_rep(kick_n: float = 0.8, n: int = 18, **delta: float) -> dict:
    """A report as evaluate() makes it: two runs a track on both chips; delta: "<chip prefix>_<metric>" -> the shift
    from the base values (a small per-track spread, so no two tracks are equal)."""
    runs: dict = {}
    for chip, pre in (("nrf52840", "n"), ("esp32s3", "s")):
        by_t = {}
        for i in range(n):
            def val(k: str, base: float) -> float:
                return base + 0.001 * i + delta.get(f"{pre}_{k}", 0.0)
            pl = {f"{p}_h1": {"f": val(f"pl_{p}", 0.5) + 0.1, "u": val(f"pl_{p}", 0.5) - 0.1} for p in ("sig", "fold")}
            by_t[f"t{i:02d}"] = [
                {"input": {"kick_r50": val("kick_r50", kick_n) + e, "snare_r50": val("snare_r50", 0.8) + e,
                           "drum_f": val("drum_f", 0.6) + e, "transients_per_s": 4.0}, "record": {"PL": pl}}
                for e in (-0.01, 0.01)]
        runs[chip] = {"K_snare": by_t}
    return {"runs": runs, "meta": {"jobs": ["x"], "versions": ["b1"]}}


# The rule as pre-registered (plan 7a), not read from the code under test.
GUARDS = {"drum_f": -0.02, "pl_fold": -0.02, "pl_sig": -0.02, "kick_r50": -0.05, "snare_r50": -0.05}


def test_the_picker_rule() -> None:
    old = picker_rep()
    v = CP.picker_verdict(picker_rep(n_kick_r50=0.08), old)
    assert v["adopt"] and v["primary"] and not v["guards_broken"]
    row = v["rows"]["nrf52840"]["kick_r50"]
    assert row["mean"] == pytest.approx(0.08) and row["n"] == 18 and row["old"] == pytest.approx(0.8085)
    assert v["rows"]["nrf52840"]["pl_fold"]["old"] == pytest.approx(0.5085)      # the mean of the two readings
    # no gain, a loss, or the gain on the other chip: not adopted
    assert not CP.picker_verdict(old, old)["adopt"]
    assert not CP.picker_verdict(picker_rep(n_kick_r50=-0.08), old)["primary"]
    assert not CP.picker_verdict(picker_rep(s_kick_r50=0.08), old)["primary"]
    # every guard, on each chip: just inside passes, just outside blocks, and names itself
    for pre, chip in (("n", "nrf52840"), ("s", "esp32s3")):
        for k, g in GUARDS.items():
            if (pre, k) == ("n", "kick_r50"):
                continue                                            # the primary's own row
            ok = CP.picker_verdict(picker_rep(n_kick_r50=0.08, **{f"{pre}_{k}": g + 0.004}), old)
            bad = CP.picker_verdict(picker_rep(n_kick_r50=0.08, **{f"{pre}_{k}": g - 0.004}), old)
            assert ok["adopt"], (chip, k)
            assert not bad["adopt"] and len(bad["guards_broken"]) == 1, (chip, k)
            assert bad["guards_broken"][0].startswith(f"{chip} {k}:")
    assert "**Adopt:** yes" in CP.picker_markdown(v, picker_rep(), old)


def test_the_picker_rule_refuses_a_smaller_comparison() -> None:
    old, new = picker_rep(), picker_rep(n_kick_r50=0.08)
    assert "error" in CP.picker_verdict(picker_rep(n=17, n_kick_r50=0.08), old)
    del new["runs"]["esp32s3"]
    assert "error" in CP.picker_verdict(new, old)
    lost = picker_rep(n_kick_r50=0.08)
    for r in lost["runs"]["nrf52840"]["K_snare"]["t03"]:
        r["record"] = {}                                            # both runs of one track without a record
    v = CP.picker_verdict(lost, old)
    assert "error" in v and "No verdict" in CP.picker_markdown(v, lost, old)


def test_mutants_break_the_picker_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    """No guards; an alpha nothing can meet; one reading of the pattern lock only; old minus new."""
    with monkeypatch.context() as mp:
        mp.setattr(CP, "PICKER_GUARDS", {k: -9.0 for k in CP.PICKER_GUARDS})
        with pytest.raises(AssertionError):
            test_the_picker_rule()
    with monkeypatch.context() as mp:
        mp.setattr(CP, "PICKER_ALPHA", 0.0)
        with pytest.raises(AssertionError):
            test_the_picker_rule()
    with monkeypatch.context() as mp:
        mp.setattr(CP, "READINGS", ("f",))
        with pytest.raises(AssertionError):
            test_the_picker_rule()
    real = CP.picker_verdict
    with monkeypatch.context() as mp:
        mp.setattr(CP, "picker_verdict", lambda new, old: real(old, new))
        with pytest.raises(AssertionError):
            test_the_picker_rule()
