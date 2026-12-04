"""L2 tests of the phase 2 reference signals on synthetic audio with known truth
(docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.4-4.8). Needs the host harness: TRACKER_HARNESS=build/tracker_harness.
"""

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

import confidence_study as C
import phase2_study as P
import rhythm_ref as RR
import synth as S

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
_cache: dict = {}


def ghost_hats(seed: int = 0):
    """A1 plus off-pattern ghost hats, two per bar on odd 16ths at levels over 30 dB: onsets near the picker's
    threshold, off the pattern, where the pattern bias acts. On A1 itself it changes nothing (test_rhythm_harness.py),
    so an R3 test there can't tell biased picks from un-biased events."""
    tr = S.Track(60, seed=seed)
    tr.bars(S.FOUR_FLOOR, 128, 0.0, 32)
    rng = np.random.default_rng(5)
    step = 60 / 128 / 4
    for b in range(32):
        for st in rng.choice([1, 3, 5, 7, 9, 11, 13, 15], 2, replace=False):
            tr.hit("H", b * 16 * step + st * step, float(10 ** rng.uniform(-1.5, 0.0)))
    return tr.render(), tr.truth


def outputs(name, tmp_path_factory, extra=()):
    key = (name, tuple(extra))
    if key not in _cache:
        tmp = tmp_path_factory.mktemp(name.replace(":", "_"))
        pcm, truth = ghost_hats() if name == "ghosts" else S.scenario(name)
        p = tmp / "in.pcm"
        pcm.tofile(p)
        rows, pats, frames, acf = P.harness_outputs(EXE, p, tmp, "run", extra=extra)
        _cache[key] = (truth, rows, pats, frames, acf, P.run_signals(rows, pats, frames, acf))
    return _cache[key]


# --- 4.4 kick events -------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["A1", "A2", "A10"])
def test_kick_events_find_the_kicks(name, tmp_path_factory):
    truth, _, _, frames, _, sig = outputs(name, tmp_path_factory)
    # A kick in the first 0.1 s can't be picked: the picker's threshold needs 100 ms of history.
    sc = P.event_score(sig["ek"], np.asarray([k for k in truth.kicks if k >= 0.1]))
    assert sc["recall"] >= 0.98 and sc["precision"] >= 0.98, sc


def test_no_kick_events_on_hats_only(tmp_path_factory):
    _, _, _, _, _, sig = outputs("A8", tmp_path_factory)
    assert len(sig["ek"]) == 0


def test_few_kick_events_on_noise(tmp_path_factory):
    _, _, _, _, _, sig = outputs("A9", tmp_path_factory)
    assert len(sig["ek"]) < 6  # fewer than 1 per 10 s


def biased_picks(sig, rows):
    """The R3 mutant's input: the picked onsets (which the pattern bias shapes) in place of the un-biased events."""
    return C.edges(rows)[0]


@pytest.mark.parametrize("name", ["A1", "ghosts"])
def test_kick_events_are_unbiased(name, tmp_path_factory):
    """R3: the pattern bias (0.3 vs 0) must not change the kick or high-band events."""
    on = outputs(name, tmp_path_factory, extra=("--onset-pattern-bias=0.3",))[5]
    off = outputs(name, tmp_path_factory, extra=("--onset-pattern-bias=0",))[5]
    assert np.array_equal(on["ek"], off["ek"]) and np.array_equal(on["eh"], off["eh"])


def test_r3_mutant_reading_the_biased_picks_fails(tmp_path_factory):
    """Plan 4.4/4.8 mutation: events taken from the picked onsets differ between bias 0.3 and 0 on the ghost-hat
    scenario, so the R3 test above would fail on them (on A1 the bias changes no pick, so A1 alone couldn't tell)."""
    on = outputs("ghosts", tmp_path_factory, extra=("--onset-pattern-bias=0.3",))
    off = outputs("ghosts", tmp_path_factory, extra=("--onset-pattern-bias=0",))
    a, b = biased_picks(on[5], on[1]), biased_picks(off[5], off[1])
    assert not np.array_equal(a, b), (len(a), len(b))


def reviewed_or_skip() -> list[str]:
    from drum_errors_study import reviewed
    try:
        return reviewed()
    except SystemExit:
        pytest.skip("no complete human reviews in this corpus checkout (tracker-study.yml reads corpus main)")


def r3_track(stem: str) -> tuple[str, bool, bool, int]:
    from run_tracker_eval import CORPUS, DEVICE_LEVEL_DB, decode, find_ffmpeg
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        pcm = tmp / "in.pcm"
        decode(find_ffmpeg(None), CORPUS / f"{stem}.mp3", pcm, DEVICE_LEVEL_DB)
        sig = {}
        for bias in ("0.3", "0"):
            rows, pats, frames, acf = P.harness_outputs(EXE, pcm, tmp, f"b{bias}", extra=(f"--onset-pattern-bias={bias}",))
            sig[bias] = (P.kick_events(frames, P.DEFAULT_DELTA_K), P.high_events(frames, P.DEFAULT_DELTA_H),
                         C.edges(rows)[0])
    (k1, h1, p1), (k0, h0, p0) = sig["0.3"], sig["0"]
    return stem, bool(np.array_equal(k1, k0) and np.array_equal(h1, h0)), bool(np.array_equal(p1, p0)), len(k1)


def test_kick_events_are_unbiased_on_every_reviewed_track():
    """Plan 4.4's key R3 test: on every complete review, the kick and high-band events are byte-identical with the
    pattern bias at 0.3 and at 0. Needs corpus main (tracker-study.yml's test gate); the picks, which the bias does
    shape, differ on at least one track, so the comparison can see a difference."""
    import parallel
    res = list(parallel.map_tracks(r3_track, reviewed_or_skip()))
    assert all(n > 0 for *_, n in res), res
    assert all(same for _, same, _, _ in res), [r for r in res if not r[1]]
    assert any(not picks_same for _, _, picks_same, _ in res), "the bias changed no pick on any track"


@pytest.mark.parametrize("name", ["A4", "A5", "A6"])
def test_high_events_find_the_snares(name, tmp_path_factory):
    """4.6's high-band events on the chip's signal (getHighFlux) at the chip's delta land on the snares. Hats share
    the band, so only recall is asked. Until 2026-12-03 the delta was the kick one (0.02) and they never fired."""
    truth, _, _, _, _, sig = outputs(name, tmp_path_factory)
    sc = P.event_score(sig["eh"], np.asarray([s for s in truth.snares if s >= 0.1]))
    assert len(sig["eh"]) > 0 and sc["recall"] >= 0.9, sc


# --- 4.5 S1 ----------------------------------------------------------------------------------------------


def switch_report(sig):
    """Around each switch: the decisions (t, g, L, re-open) from 6 s before to 1 s after."""
    out, prev = [], None
    for i, d in enumerate(sig["dec"]):
        if prev is not None and d["L"] and prev and not RR.same_family(d["L"], prev):
            out.append([(round(x["t"], 1), round(x["g"], 1) if x["g"] else None, round(x["L"], 1) if x["L"] else None,
                         int(x["reopen"])) for x in sig["dec"] if d["t"] - 6 <= x["t"] <= d["t"] + 1][::3])
        prev = d["L"]
    return out


@pytest.mark.parametrize("name", ["A1", "A2", "A3", "A4", "A6"])
def test_supervisor_holds_steady_material(name, tmp_path_factory):
    _, _, _, _, _, sig = outputs(name, tmp_path_factory)
    assert sig["switches"] == 0, switch_report(sig)


def test_supervisor_tracks_the_tempo_step(tmp_path_factory):
    """A2: 128 -> 132 BPM at 30 s, a 3.1% step inside the family. The lock follows at ratio 1: before, within 1% of
    128's beat; after, within 1% of 132's (a lock held at 128, or at a multiple, is more than 1% off)."""
    truth, _, _, _, _, sig = outputs("A2", tmp_path_factory)
    early = [d["L"] for d in sig["dec"] if 15 < d["t"] < 29 and d["L"]]
    late = [d["L"] for d in sig["dec"] if d["t"] > 45 and d["L"]]
    a, b = 60 / 128 * RR.FPS, 60 / 132 * RR.FPS
    assert early and late
    assert abs(np.median(early) / a - 1) <= 0.01, np.median(early)
    assert abs(np.median(late) / b - 1) <= 0.01, np.median(late)
    assert sig["switches"] == 0


# --- 4.6 S2 ----------------------------------------------------------------------------------------------


def test_agreement_is_one_on_steady_material(tmp_path_factory):
    """A1: after lock every vote with evidence is in the family of the period in force."""
    _, _, _, _, _, sig = outputs("A1", tmp_path_factory)
    late = [d["agree"] for d in sig["dec"] if d["t"] > 15 and np.isfinite(d["agree"])]
    assert late and min(late) == 1.0, sorted(late)[:10]


def test_agreement_is_undefined_on_noise(tmp_path_factory):
    """A9: no votes with evidence (or no period in force), so agree is nan, never 0 or 1."""
    _, _, _, _, _, sig = outputs("A9", tmp_path_factory)
    vals = [d["agree"] for d in sig["dec"]]
    assert vals and all(np.isnan(v) for v in vals), [v for v in vals if not np.isnan(v)][:10]


# --- 4.8 S5 ----------------------------------------------------------------------------------------------


def test_synchrony_high_on_steady(tmp_path_factory):
    _, _, _, _, _, sig = outputs("A1", tmp_path_factory)
    late = [x[1] for x in sig["s5"] if x[0] > 15]
    assert np.mean(late) >= 0.9


def test_dphase_follows_the_displacement_until_the_tracker_does(tmp_path_factory):
    """A7 on dPhaseMs (plan 4.8 L2): the running mean signed error moves toward +40 ms when the kicks move late,
    until the tracker's phase follows them (within a few events, so it reaches only part of the step), sees the
    tracker's overshoot as a negative excursion, and is back near its earlier level before the section ends."""
    truth, _, _, _, _, sig = outputs("A7", tmp_path_factory)
    t0, t1 = truth.sections
    d = [(x[0], x[2]) for x in sig["s5"]]
    before = np.median([v for t, v in d if t0 - 8 < t < t0])
    first = [v for t, v in d if t0 < t < t0 + 1.5]
    hunting = [v for t, v in d if t0 + 1 < t < t0 + 10]
    settled = np.median([v for t, v in d if t1 - 6 < t < t1])
    assert max(first) - before >= 10.0, (before, first)
    assert min(hunting) - before <= -5.0, (before, hunting)
    assert abs(settled - before) <= 8.0, (before, settled)


def test_synchrony_holds_through_the_breakdown(tmp_path_factory):
    """A3 (plan 4.8 L2): no S5 update in the 15 s without drums, and the first update after them continues from the
    state the last one before left (high, since A1's material locks)."""
    truth, _, _, _, _, sig = outputs("A3", tmp_path_factory)
    start, back = truth.sections
    s5 = sig["s5"]
    assert not [x for x in s5 if start + 1.0 < x[0] < back - 0.1]
    i = next(j for j, x in enumerate(s5) if x[0] >= back - 0.1)
    (_, s_b, d_b, _), (_, s_a, d_a, delta) = s5[i - 1], s5[i]
    ref = RR.Synchrony(s=s_b, d_ms=d_b)
    ref.update(delta)
    assert s_b >= 0.8 and (s_a, d_a) == pytest.approx((ref.s, ref.d_ms), abs=1e-12)


def test_synchrony_sees_displaced_kicks_and_the_tracker_realigns(tmp_path_factory):
    """Kicks move 40 ms late at t0. The first kick events after t0 land about 40 ms after their predicted
    positions (S5's raw delta); the tracker's phase then follows them, so within a few seconds the raw delta is
    back near its earlier level. (dPhaseMs, an event average at eta 0.2, only reaches a fraction of a step that
    the tracker corrects this fast: phase 2, section 9.)"""
    truth, _, _, _, _, sig = outputs("A7", tmp_path_factory)
    t0, t1 = truth.sections
    raw = [(x[0], x[3] * 1000) for x in sig["s5"]]
    before = np.median([d for t, d in raw if t0 - 8 < t < t0])
    first = [d for t, d in raw if t0 < t < t0 + 1.0]
    hunting = [d for t, d in raw if t0 + 1 < t < t0 + 8]
    settled = np.median([d for t, d in raw if t1 - 6 < t < t1])
    assert max(first) - before >= 30.0, (before, first)
    # The tracker's phase then overshoots and hunts (20-60 ms early for several seconds, phase 2 section 9):
    # S5 must see it ...
    assert max(abs(d) for d in hunting) >= 20.0, hunting
    # ... and see it settle before the displaced section ends.
    assert abs(settled - before) <= 12.0, (before, settled)


# --- 4.7 S3 ----------------------------------------------------------------------------------------------


def reps(sig, lo, hi):
    return [x["rep"] for x in sig["s3"] if lo <= x["t"] < hi and np.isfinite(x["rep"])]


def test_repetition_high_on_steady(tmp_path_factory):
    """A1: repPred >= 0.9 on every scored cycle after 8 bars of learning. With no forgetting it rises with the counts
    (0.898 on the cycle at 15.0 s, 0.902 on the next: CI 2026-12-04); S3's first cycle is at the first lock, about
    1 s in, so 8 bars of learning end near 16 s."""
    _, _, _, _, _, sig = outputs("A1", tmp_path_factory)
    r = reps(sig, 16, 60)
    assert r and min(r) >= 0.9, sorted(r)[:10]


def test_repetition_remembers_through_a_breakdown(tmp_path_factory):
    truth, _, _, _, _, sig = outputs("A3", tmp_path_factory)
    back = truth.sections[1]
    near = [(round(x["t"], 2), round(x["period_f"], 2), x["remap"], round(x["rep"], 2) if np.isfinite(x["rep"]) else None)
            for x in sig["s3"] if back - 4 <= x["t"] < back + 6]
    fold = []  # the fold's own prediction after the return: does the tracker's phase still fit the kicks?
    k = np.asarray(truth.kicks)
    for start, period_s, pred, _, _ in sig["cycles"]:
        if back <= start < back + 4 and len(pred):
            fold.append(round(float(np.median(np.min(abs(k[:, None] - pred[None, :]), axis=0))), 3))
    bar = 4 * truth.beat_s
    r = [(x["t"], x["rep"]) for x in sig["s3"] if back <= x["t"] < back + 8 and np.isfinite(x["rep"])]
    first_high = next((t for t, v in r if v > 0.8), None)
    assert first_high is not None and first_high <= back + 2 * bar, {"cycles": near, "fold_nearest_kick_s": fold}


def test_repetition_drops_at_a_section_change_then_recovers(tmp_path_factory):
    """A4: repPred drops below 0 at the change to breakbeat, then recovers above 0 (better than the hit rate), but
    not to A1's level: the locked cycle is a beat (the tracker's period range ends at 80 frames, below a bar at any
    tempo over 94 BPM), and on a beat cycle a one-bar breakbeat (kicks on steps 0, 6, 10) is four different beats.
    S3 can't learn a bar-long pattern on a beat-long cycle (CI 2026-12-04: about 0.1-0.2 over the last 10 s)."""
    truth, _, _, _, _, sig = outputs("A4", tmp_path_factory)
    ch = truth.sections[0]
    assert min(reps(sig, ch, ch + 4)) < 0.0
    late = reps(sig, 50, 60)
    assert late and np.mean(late) > 0.05, late


def test_fills_do_not_reset(tmp_path_factory):
    _, _, _, _, _, sig = outputs("A5", tmp_path_factory)
    assert not any(x["reset"] for x in sig["s3"])


def test_repetition_survives_dropped_kicks(tmp_path_factory):
    """A10: with 20% of the kicks dropped, repPred stays above 0.5 (every scored cycle after 8 bars)."""
    _, _, _, _, _, sig = outputs("A10", tmp_path_factory)
    r = reps(sig, 15, 60)
    assert r and min(r) > 0.5, sorted(r)[:10]


# --- 4.9 S4 novelty --------------------------------------------------------------------------------------


def novelty_times(sig, lo=12.0):
    return [x["t"] for x in sig["s3"] if x["novelty"] and x["t"] >= lo]


def test_novelty_fires_at_the_section_change(tmp_path_factory):
    """A4: S4 fires within 2 bars of the change to breakbeat."""
    truth, _, _, _, _, sig = outputs("A4", tmp_path_factory)
    ch, bar = truth.sections[0], 4 * truth.beat_s
    assert [t for t in novelty_times(sig) if ch <= t <= ch + 2 * bar], novelty_times(sig)


@pytest.mark.parametrize("name", ["A5", "A10"])
def test_novelty_silent_on_fills_and_drops(name, tmp_path_factory):
    """A5 (a fill every 8 bars) and A10 (20% of kicks dropped): no novelty after warm-up."""
    _, _, _, _, _, sig = outputs(name, tmp_path_factory)
    assert not novelty_times(sig), novelty_times(sig)
