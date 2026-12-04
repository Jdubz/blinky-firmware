"""L0 tests of M2, swing offsets per track (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.14), on synthetic hit lists with known
answers, and its mutation checks (plan 3.3). Expected offsets are derived here from the tempo and the swing."""

import numpy as np
import pytest

import swing_study as M

BPM = 128.0
BEAT = 60.0 / BPM
STEP = BEAT / 4                    # 117.1875 ms


def sixteenths(n_beats=128, origin=0.0, off_delay=0.0, on_delay=0.0, jitter=0.0, seed=0, odd_every=1):
    """Hits on every 16th of n_beats beats (odd ones only every odd_every-th), off-16ths delayed off_delay s, on-16ths
    on_delay s, plus uniform jitter of +-jitter s."""
    t, rng = [], np.random.default_rng(seed)
    for k in range(4 * n_beats):
        if k % 2 and (k // 2) % odd_every:
            continue
        x = origin + k * STEP + (off_delay if k % 2 else on_delay)
        if jitter:
            x += rng.uniform(-jitter, jitter)
        t.append(x)
    return np.asarray(t)


def test_straight_sixteenths():
    r = M.swing(sixteenths(), BEAT, 0.0)
    assert r["off_median_ms"] == pytest.approx(0.0, abs=1.0) and r["on_median_ms"] == pytest.approx(0.0, abs=1.0)
    assert r["off_hits"] == r["on_hits"] == 256
    assert not r["origin_flag"] and not r["swing_bar_met"]


def test_off_sixteenths_30ms_late():
    r = M.swing(sixteenths(off_delay=0.030), BEAT, 0.0)
    assert r["off_median_ms"] == pytest.approx(30.0, abs=1.0)
    assert r["on_median_ms"] == pytest.approx(0.0, abs=1.0)
    assert r["diff_ms"] == pytest.approx(30.0, abs=1.0)
    assert r["swing_bar_met"]                              # above 25 ms with 256 off-16th hits
    assert r["per_position_ms"][1] == pytest.approx(30.0, abs=1.0) and r["per_position_ms"][2] == pytest.approx(0.0)


def test_triplet_swing_at_128_bpm():
    """Triplet swing puts the off-16th at 2/3 of the 8th: 2/3 x 234.375 = 156.25 ms after the 8th, against 117.1875
    straight: 39.06 ms late."""
    eighth = BEAT / 2
    late = 2 / 3 * eighth - STEP
    assert late * 1000 == pytest.approx(39.06, abs=0.01)
    r = M.swing(sixteenths(off_delay=late), BEAT, 0.0)
    assert r["off_median_ms"] == pytest.approx(39.06, abs=1.0)
    assert r["diff_ms"] == pytest.approx(39.06, abs=1.0)


@pytest.mark.parametrize("off_delay", [0.0, 0.030])
def test_jitter_10ms_moves_the_medians_by_under_2ms(off_delay):
    r = M.swing(sixteenths(n_beats=256, off_delay=off_delay, jitter=0.010, seed=4), BEAT, 0.0)
    assert r["off_hits"] >= 200 and r["on_hits"] >= 200
    assert r["off_median_ms"] == pytest.approx(off_delay * 1000, abs=2.0)
    assert r["on_median_ms"] == pytest.approx(0.0, abs=2.0)


def test_grid_origin_20ms_off_is_flagged_and_cancels():
    """Hits on a straight grid, the grid's origin 20 ms early: both medians read +20, the difference 0, and the on-16th
    median (more than one frame off) flags the origin."""
    r = M.swing(sixteenths(), BEAT, -0.020)
    assert r["off_median_ms"] == pytest.approx(20.0, abs=1.0) and r["on_median_ms"] == pytest.approx(20.0, abs=1.0)
    assert r["diff_ms"] == pytest.approx(0.0, abs=1.0)
    assert r["origin_flag"]


def outlier_case():
    """A straight track with 10% of its off-16th hits 50 ms late."""
    t = sixteenths()
    k = np.round(t / STEP).astype(int)
    odd = np.flatnonzero(k % 2)
    t[odd[::10]] += 0.050
    return t


def test_ten_percent_of_off_sixteenths_late_dont_move_the_median():
    r = M.swing(outlier_case(), BEAT, 0.0)
    assert r["off_median_ms"] == pytest.approx(0.0, abs=2.0)


def test_assignment_is_to_the_nearest_position_deterministically():
    origin = 0.3
    for k in (0, 5, 17):
        t = np.array([origin + (k + 0.49) * STEP, origin + (k - 0.49) * STEP])
        assert list(M.assign(t, origin, STEP)) == [k, k]
    assert list(M.assign(np.array([origin + 2.5 * STEP]), origin, STEP)) == [3]   # an exact half goes up, always


# --- mutation checks ---------------------------------------------------------------------------------------------------


def test_mutant_nearest_eighth_fails_the_30ms_case(monkeypatch):
    monkeypatch.setattr(M, "assign", lambda t, origin, step: 2 * np.floor((np.asarray(t) - origin) / (2 * step) + 0.5)
                        .astype(np.int64))
    r = M.swing(sixteenths(off_delay=0.030), BEAT, 0.0)
    assert r["off_median_ms"] is None or r["off_median_ms"] != pytest.approx(30.0, abs=1.0)


def test_mutant_mean_fails_the_outlier_case(monkeypatch):
    monkeypatch.setattr(M, "center", lambda x: float(np.mean(x)))
    r = M.swing(outlier_case(), BEAT, 0.0)
    assert r["off_median_ms"] != pytest.approx(0.0, abs=2.0)


def test_mutant_no_on_sixteenth_control_fails_the_origin_case(monkeypatch):
    monkeypatch.setattr(M, "swing_diff", lambda off, on: off)
    r = M.swing(sixteenths(), BEAT, -0.020)
    assert r["diff_ms"] != pytest.approx(0.0, abs=1.0)


# --- the whole path, with the grid fitted (needs blinky_scoring.adtof_refine, on corpus main) --------------------------

try:
    from blinky_scoring import adtof_refine as R
except ImportError:
    R = None


def groove(off_delay, odd=((11, "k"), (15, "s")), n_bars=48, origin=0.25):
    """Breakbeat kicks (0, 6, 10) and backbeat snares (4, 12) on even 16ths, plus `odd` hits on off-16ths (by default
    a kick on 11 and a ghost snare on 15: two in seven), the off-16ths delayed off_delay."""
    bar = 4 * BEAT
    kicks, snares = [], []
    for b in range(n_bars):
        for s, cls in ((0, "k"), (6, "k"), (10, "k"), (4, "s"), (12, "s")) + tuple(odd):
            t = origin + b * bar + s * STEP + (off_delay if s % 2 else 0.0)
            (kicks if cls == "k" else snares).append(t)
    return np.asarray(kicks), np.asarray(snares)


ODD = {"one": ((11, "k"),), "two": ((11, "k"), (15, "s")), "four": ((3, "k"), (7, "s"), (11, "k"), (15, "s"))}


@pytest.mark.skipif(R is None, reason="needs blinky_scoring.adtof_refine (blinky-corpus main)")
@pytest.mark.parametrize("odd", ["one", "two"])
@pytest.mark.parametrize("off_delay", [0.0, 0.020, 0.030, 0.039])
def test_fitted_grid_recovers_the_swing(off_delay, odd):
    """The whole path: track_grid, the swing check, the offsets. The difference (off less on) recovers the swing within
    2 ms at the true tempo."""
    k, s = groove(off_delay, ODD[odd])
    t = np.concatenate([k, s])
    g = R.track_grid(k, s, float(t.max()) + 1.0)
    beat, origin, _ = M.swing_grid(t, g["beat_s"], g["origin_s"])
    assert beat == pytest.approx(BEAT, rel=1e-3)
    assert M.swing(t, beat, origin)["diff_ms"] == pytest.approx(off_delay * 1000, abs=2.0)


@pytest.mark.skipif(R is None, reason="needs blinky_scoring.adtof_refine (blinky-corpus main)")
def test_track_grid_alone_keeps_the_true_tempo_of_a_swung_groove():
    """On the two-in-seven groove 30 ms late, track_grid before blinky-corpus#57 fitted 3/2 the tempo and the swing read
    near 0 (why swing_grid exists). Since #57 its own 3/2 check at the bar keeps 128, and the swing reads at its grid."""
    k, s = groove(0.030)
    t = np.concatenate([k, s])
    g = R.track_grid(k, s, float(t.max()) + 1.0)
    assert g["beat_s"] == pytest.approx(BEAT, rel=1e-3)
    assert M.swing(t, g["beat_s"], g["origin_s"])["diff_ms"] == pytest.approx(30.0, abs=2.0)


@pytest.mark.skipif(R is None, reason="needs blinky_scoring.adtof_refine (blinky-corpus main)")
def test_heavy_triplet_swing_is_settled_by_track_grids_bar_check():
    """Every off-16th of the beat's last 16th swung to the triplet (four of nine hits). The 3/2 tempo's beats hold as
    many hits as the true tempo's (3 a bar each), so the beats alone can't tell 128 BPM swung from 192 straight, and
    swing_grid keeps whatever it is given. The bar can: the pattern repeats every 4 beats at 128 and every 6 at 192.
    track_grid (blinky-corpus#57) checks that and gives 128, and M2 reads the 39 ms."""
    k, s = groove(0.039, ODD["four"])
    t = np.concatenate([k, s])
    assert M.beat_fit(t, BEAT, M.beat_origin(t, BEAT)) == pytest.approx(
        M.beat_fit(t, BEAT * 2 / 3, M.beat_origin(t, BEAT * 2 / 3)))
    g = R.track_grid(k, s, float(t.max()) + 1.0)
    assert g["beat_s"] == pytest.approx(BEAT, rel=1e-3)
    beat, origin, which = M.swing_grid(t, g["beat_s"], g["origin_s"])
    assert which == "track_grid"
    assert M.swing(t, beat, origin)["diff_ms"] == pytest.approx(39.06, abs=2.0)


def unison_groove():
    """edm-trap-electro's pattern: kick on 1, a kick and a clap together on the a-of-1, the clap on 3, a kick on the
    and-of-3, a clap on the e-of-4, and a kick on the a-of-2 every other bar. Counting hits, the a-of-each-beat phase
    holds more (the unison counts twice); counting onsets, the beats do."""
    kicks, snares = [], []
    for b in range(48):
        for sl in (0, 3, 10) + ((7,) if b % 2 == 0 else ()):
            kicks.append(0.25 + b * 4 * BEAT + sl * STEP)
        for sl in (3, 8, 13):
            snares.append(0.25 + b * 4 * BEAT + sl * STEP)
    return np.concatenate([kicks, snares])


def test_beat_origin_counts_a_kick_and_clap_together_once():
    origin = M.beat_origin(unison_groove(), BEAT)
    ph = ((origin - 0.25) / BEAT) % 1
    assert min(ph, 1 - ph) * BEAT < 0.001


def test_mutant_counting_hits_puts_the_beat_on_the_unison(monkeypatch):
    monkeypatch.setattr(M, "onsets", lambda t: np.sort(np.asarray(t, float)))
    origin = M.beat_origin(unison_groove(), BEAT)
    ph = ((origin - 0.25) / BEAT) % 1
    assert min(ph, 1 - ph) * BEAT > 0.05


def test_swing_grid_keeps_a_straight_grid():
    """Straight hits at the true tempo: neither alternative fits the beats better, the tempo is kept, the origin on
    the beat."""
    beat, origin, which = M.swing_grid(sixteenths(), BEAT, 0.0)
    assert which == "track_grid" and beat == BEAT and origin == pytest.approx(0.0, abs=1e-9)


def test_an_incumbent_origin_off_the_beat_keeps_its_tempo_and_moves_to_the_beat():
    """track_grid's origin one 16th off the beat (on its 16th grid, as track_grid gives it): scored at that origin the
    true tempo would look worse than a wrong one. Every candidate is scored at its searched origin, so the true tempo
    stays, the origin moves back to the beat (3 16ths after the given origin, the next beat's), and the swing reads
    right."""
    k, s = groove(0.030)
    t = np.concatenate([k, s])
    beat, origin, which = M.swing_grid(t, BEAT, 0.25 + STEP)
    assert which == "track_grid" and beat == BEAT
    ph = ((origin - 0.25) / BEAT) % 1
    assert min(ph, 1 - ph) * BEAT < 0.001
    assert M.shift_16ths(origin, 0.25 + STEP, BEAT) == 3
    assert M.swing(t, beat, origin)["diff_ms"] == pytest.approx(30.0, abs=1.0)


def test_mutant_incumbent_scored_at_its_given_origin_fails(monkeypatch):
    """The bug the review of #279 found: the incumbent scored at track_grid's origin while the alternatives get the
    search. With the origin a 16th off the beat, a wrong tempo wins."""
    orig = M.beat_origin
    calls = {"n": 0}

    def first_call_keeps_the_given_origin(t, beat_s):
        calls["n"] += 1
        return 0.25 + STEP if calls["n"] == 1 else orig(t, beat_s)
    monkeypatch.setattr(M, "beat_origin", first_call_keeps_the_given_origin)
    k, s = groove(0.030)
    t = np.concatenate([k, s])
    beat, _, which = M.swing_grid(t, BEAT, 0.25 + STEP)
    assert which != "track_grid" or beat != BEAT


def test_mutant_without_the_swing_check_fails(monkeypatch):
    """swing_grid that keeps track_grid's grid whatever the beats say: the 3/2 lock stands."""
    monkeypatch.setattr(M, "BEAT_MARGIN", 2.0)
    k, s = groove(0.030)
    t = np.concatenate([k, s])
    beat, _, which = M.swing_grid(t, BEAT * 2 / 3, 0.25)
    assert which == "track_grid" and beat != pytest.approx(BEAT, rel=1e-3)


def test_swing_grid_undoes_a_three_halves_lock():
    """Given the 3/2-tempo grid track_grid fitted, the check finds the true tempo and an origin on its beat grid."""
    k, s = groove(0.030)
    t = np.concatenate([k, s])
    beat, origin, which = M.swing_grid(t, BEAT * 2 / 3, 0.25)
    assert which == "x2/3 tempo" and beat == pytest.approx(BEAT)
    ph = ((origin - 0.25) / BEAT) % 1
    assert min(ph, 1 - ph) * BEAT < 0.001
    assert M.swing(t, beat, origin)["diff_ms"] == pytest.approx(30.0, abs=1.0)


def test_report_lists_every_track_and_the_bar():
    rows = [{"track": "a", "bpm": 128.0, "sixteenth_ms": 117.2, "grid_fit_12ms": 0.6,
             **M.swing(sixteenths(off_delay=0.030), BEAT, 0.0)},
            {"track": "b", "bpm": 128.0, "sixteenth_ms": 117.2, "grid_fit_12ms": 0.99, **M.swing(sixteenths(), BEAT, 0.0)}]
    text = M.report(rows)
    assert "| a |" in text and "| b |" in text
    assert text.rstrip().endswith("a.")
