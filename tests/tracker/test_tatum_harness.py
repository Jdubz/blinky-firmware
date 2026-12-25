"""L2 and L4 for the hi-hat grid (plan 4.16): the full harness on synthetic audio, tau from the chip's own Tatum
(RhythmSignals, --tatum-dump and --tatum-decisions; gate_support.tatum_whatif), the filters applied through
--tatum-filter.

Asserted:
  A5, A6, A8     hats on 8ths: tau within 2% of the 8th; present on every frame once the window has filled (A5: but
                 while the window holds a fill, where the 8th can lose its harmonic support)
  A1, A9, A13    no tatum (off-beat quarter hats, room noise, no hats): tau absent on every frame, every decision's
                 filter reads "absent", and the run with both filters on equals the hook off
  A13h           tau within 2% of the 16th; the hook-off decisions in the beat's family (90%; until 2026-12-22 they
                 held x1.5) and H1 keeps them there; H2 and both put every decision after 8 s in the beat's family,
                 and T3 against the truth kicks doesn't fall (it rose while the hook-off run held x1.5)
  A6             the period right and tau present: every filter leaves the decisions unchanged (no loss)
  every run      the filter's tau at each snapshot is the chip's per-frame tau at that frame; its actions follow the
                 abstain rule; tau, the high flux and the frame clock are identical with the hook on and off (tau stays
                 valid). At each decision the chip's tau is its per-frame tau, tatumOk is present exactly where tau and
                 a period are, and agree_t equals agree where tau is absent (the reported outputs)
  L4             --tatum-filter=0: rows, signals trace, pattern, ACF and frame dumps byte-identical to no hook
  R3             tau (present: 8th hats) is identical with the pattern bias at 0.3 and at 0 with graded ghost hats; the
                 chip's tatum fed the picked onsets instead (--rs-driver with the frame dump's pulse as its high flux)
                 differs (the mutant)
The L1 known answers, and Tatum::ok's and the vote family's, are tests/unit/test_tatum.cpp's (C++, with mutants).
Reported: A5's decisions (today mostly x1.5; H2 moves them into the family) and A13h's shares with the hook off.

Needs the host harness: TRACKER_HARNESS=build/tracker_harness. Each test prints what it measured.
"""

from __future__ import annotations

import os
from pathlib import Path

import subprocess

import numpy as np
import pytest

import gate_support as G
import harness_lag as HL
import synth as S

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
FPS = 62.5
SETTLED = 300            # frames: the window (256) full, plus margin
AFTER_S = 8.0            # decisions after the tracker's warm-up
_cache: dict = {}


def wi(name, tmp_path_factory, modes=("H1", "H2", "both")):
    key = (name, modes)
    if key not in _cache:
        pcm, truth = S.scenario(name)
        d = tmp_path_factory.mktemp(f"tat_{name}")
        p = d / f"{name}.pcm"
        pcm.tofile(p)
        _cache[key] = (G.tatum_whatif(EXE, p, d, modes), truth, p)
    return _cache[key]


def multiples(v: G.TatumVariant, beat_f: float) -> np.ndarray:
    dd = G.decisions(v.run)
    m = dd[(dd[:, 0] / FPS > AFTER_S) & (dd[:, 1] > 0)]
    return m[:, 1] / beat_f


def shares(m: np.ndarray) -> dict:
    q = np.round(m * 4) / 4
    u, c = np.unique(q, return_counts=True)
    return {float(a): round(float(b) / len(m), 3) for a, b in sorted(zip(u, c), key=lambda x: -x[1])[:5]}


def t3_truth(v: G.TatumVariant, truth) -> float:
    rows = np.genfromtxt(v.run.rows_path, delimiter=",", names=True)
    end = float(rows["t_ms"][-1]) / 1000.0
    kicks = np.asarray([k for k in truth.kicks if G.WARMUP_S <= k <= end], float)
    wins, _, _ = G.score_windows(rows, v.run.cycles, kicks, np.zeros(0), np.zeros(0), HL.ONSET_S, truth.beat_s, end)
    return float(np.nanmean([w["T3"] for w in wins]))


# --- tau on audio ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["A5", "A6", "A8"])
def test_8th_hats_read_the_8th(name, tmp_path_factory):
    r, truth, _ = wi(name, tmp_path_factory)
    tau = r["tau"][SETTLED:]
    want = truth.beat_s * FPS / 2
    print(f"\n{name}: tau median {np.nanmedian(tau):.3f} (8th {want:.3f}), present {np.isfinite(tau).mean():.3f}")
    if name == "A5":
        # A5's fill (every 8th bar) breaks the hats' regularity: while the 4.1 s window holds one, 2 tau or 4 tau can lose
        # its support and tau reads absent (harmonic support, review 2026-12-07). Everywhere else it is present.
        bar = 4 * 60 / 174
        t = r["sframe"][SETTLED:][~np.isfinite(tau)] / FPS
        fill_start = (np.floor(t / bar / 8) * 8 + 7) * bar
        fill_start = np.where(fill_start > t, fill_start - 8 * bar, fill_start)
        assert np.isfinite(tau).mean() >= 0.98
        assert np.all(t - fill_start <= G.TATUM_WINDOW / FPS + bar), t
    else:
        assert np.isfinite(tau).all()
    assert np.nanmax(np.abs(tau / want - 1)) <= 0.02


@pytest.mark.parametrize("name", ["A1", "A9", "A13"])
def test_no_tatum_reads_absent_and_changes_nothing(name, tmp_path_factory):
    r, _, _ = wi(name, tmp_path_factory, ("both",))
    assert not np.isfinite(r["tau"]).any()
    acts = G.tatum_actions(r["both"])
    print(f"\n{name}: actions {acts}")
    assert acts["absent"] > 0 and acts["absent"] == sum(acts.values())
    assert Path(r["both"].run.rows_path).read_bytes() == Path(r["off"].run.rows_path).read_bytes()


def test_a13h_tau_at_the_16th(tmp_path_factory):
    r, truth, _ = wi("A13h", tmp_path_factory)
    tau = r["tau"][SETTLED:]
    want = truth.beat_s * FPS / 4
    print(f"\nA13h: tau median {np.nanmedian(tau):.3f} (16th {want:.3f})")
    assert np.isfinite(tau).all() and np.abs(tau / want - 1).max() <= 0.02


def test_a13h_h1_keeps_the_decisions(tmp_path_factory):
    """Until 2026-12-22 the hook-off decisions held x1.5 on A13h (over 20%), and H1 kept them (six 16ths pass its
    grid). Since the bar candidates' own evidence (plan section 9) the hook-off decisions are in the beat's family, and
    H1, which removes only candidates off the tatum's grid, keeps them there."""
    r, truth, _ = wi("A13h", tmp_path_factory)
    beat = truth.beat_s * FPS
    off, h1 = multiples(r["off"], beat), multiples(r["H1"], beat)
    print(f"\nA13h decisions after {AFTER_S:g} s, multiple of the beat: off {shares(off)}; H1 {shares(h1)}")
    fam = lambda m: float(np.mean([G.in_beat_family(x * beat, beat) for x in m]))  # noqa: E731
    assert fam(off) >= 0.9
    assert abs(fam(h1) - fam(off)) <= 0.02


@pytest.mark.parametrize("mode", ["H2", "both"])
def test_a13h_h2_puts_every_decision_in_the_family_and_t3_rises(mode, tmp_path_factory):
    r, truth, _ = wi("A13h", tmp_path_factory)
    beat = truth.beat_s * FPS
    dd = G.decisions(r[mode].run)
    late = dd[(dd[:, 0] / FPS > AFTER_S) & (dd[:, 1] > 0)]
    fam = np.array([G.in_beat_family(p, beat) for p in late[:, 1]])
    t_off, t_on = t3_truth(r["off"], truth), t3_truth(r[mode], truth)
    print(f"\nA13h {mode}: {shares(late[:, 1] / beat)}; in family {fam.mean():.3f}; T3 off {t_off:.3f} -> {t_on:.3f}")
    assert fam.all()
    assert t_on >= t_off   # rose while the hook-off run held x1.5 (until 2026-12-22); never falls now it is right


@pytest.mark.parametrize("mode", ["H1", "H2", "both"])
def test_a6_no_loss_where_the_period_is_right(mode, tmp_path_factory):
    r, truth, _ = wi("A6", tmp_path_factory)
    beat = truth.beat_s * FPS
    off = G.decisions(r["off"].run)
    assert all(G.in_beat_family(p, beat) for p in off[off[:, 0] / FPS > AFTER_S, 1] if p > 0)
    assert np.array_equal(G.decisions(r[mode].run), off)


def test_a5_reported(tmp_path_factory):
    r, truth, _ = wi("A5", tmp_path_factory)
    beat = truth.beat_s * FPS
    for m in ("off", "H1", "H2", "both"):
        print(f"\nA5 {m}: {shares(multiples(r[m], beat))} {G.tatum_actions(r[m])} T3 {t3_truth(r[m], truth):.3f}")


# --- the filter reads the chip's tau; tau stays valid; the reported outputs -------------------------------------------


@pytest.mark.parametrize("name", ["A5", "A6", "A13h"])
def test_filter_reads_the_chips_tau_and_input_identity(name, tmp_path_factory):
    r, _, _ = wi(name, tmp_path_factory)
    tau_by = dict(zip(r["sframe"].tolist(), r["tau"].tolist()))
    off = r["off"]
    for m in ("H1", "H2", "both"):
        v = r[m]
        # the tatum's input (the high flux on RhythmSignals' clock) and tau itself are the same with the filter on:
        # the picks and everything after the decision may move, the spectral front end doesn't
        for col in ("t", "sframe", "highflux"):
            assert np.array_equal(v.run.frames[col], off.run.frames[col]), col
        assert np.array_equal(v.sframe, off.sframe) and np.array_equal(v.tau, off.tau, equal_nan=True)
        f = v.filt
        bad = 0
        for sf in np.unique(f["sframe"]):
            rows = f[f["sframe"] == sf]
            tau = tau_by[int(sf)]
            want = np.float32(tau) if np.isfinite(tau) else np.float32(0.0)
            bad += int(not all(np.float32(t) == want for t in rows["tau"]))   # %.9g of a float32: exact
            act, keep = rows["action"][0], rows["keep"].astype(bool)
            assert all(a == act for a in rows["action"])
            if act in ("absent", "abstain"):
                assert keep.all() and ((act == "absent") == (want == 0))
            else:
                assert act == "filter" and keep.any() and want > 0
        print(f"\n{name} {m}: {len(np.unique(f['sframe']))} decisions, tau differs from the per-frame dump on {bad}; "
              f"{G.tatum_actions(v)}")
        assert bad == 0


@pytest.mark.parametrize("name", ["A5", "A13h", "A1"])
def test_reported_outputs_at_each_decision(name, tmp_path_factory):
    r, _, _ = wi(name, tmp_path_factory, ("both",))
    off = r["off"]
    dec = off.dec
    tau_by = dict(zip(off.sframe.tolist(), off.tau.tolist()))
    assert len(dec) > 100
    for row in dec:
        tau = tau_by[int(row["frame"])]
        assert np.array_equal(row["tau"], np.float32(tau), equal_nan=True) or np.float32(row["tau"]) == np.float32(tau)
        assert np.isnan(row["tatum_ok"]) == (not np.isfinite(tau) or not row["g"] > 0)
        if not np.isfinite(tau):
            assert np.array_equal(row["agree_t"], row["agree"], equal_nan=True)
        assert np.isnan(row["agree_t"]) == np.isnan(row["agree"])   # both need the same evidence
    present = np.isfinite(dec["tau"])
    print(f"\n{name}: {len(dec)} decisions, tau present {present.mean():.3f}, tatumOk true "
          f"{np.nanmean(dec['tatum_ok']) if present.any() else float('nan'):.3f}, agree_t > agree on "
          f"{np.mean(dec['agree_t'] > dec['agree']):.3f}")
    # the rows carry the last decision's values: their tatum column is one of the decisions' (or nan before the first)
    rows = np.genfromtxt(off.run.rows_path, delimiter=",", names=True)
    seen = set(np.float32(dec["tau"][present]).tolist())
    rt = rows["tatum"][np.isfinite(rows["tatum"])]
    assert all(any(abs(x - y) <= 1e-5 for y in seen) for x in np.unique(np.round(rt, 5)))


# --- L4 -----------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["A5", "A13h"])
def test_l4_hook_off_is_byte_identical(name, tmp_path_factory):
    r, _, p = wi(name, tmp_path_factory)
    d = tmp_path_factory.mktemp(f"tat_l4_{name}")
    v = G.tatum_run_variant(EXE, p, d, 0)
    acts = G.tatum_actions(v)
    assert acts["off"] > 0 and acts["off"] == sum(acts.values())
    for k in ("rows", "sig", "pat", "acf", "frames"):
        assert Path(v.run.files[k]).read_bytes() == Path(r["off"].run.files[k]).read_bytes(), k


def test_mutant_filter_on_by_default_fails_l4(tmp_path_factory):
    """A filter that acts with --tatum-filter=0 (here: mode 3 standing in) changes the rows on A13h."""
    r, _, p = wi("A13h", tmp_path_factory)
    d = tmp_path_factory.mktemp("tat_l4m")
    v = G.tatum_run_variant(EXE, p, d, 3)
    assert Path(v.run.files["rows"]).read_bytes() != Path(r["off"].run.files["rows"]).read_bytes()


# --- R3: the tatum reads the high flux, never the picks -----------------------------------------------------------------


@pytest.fixture(scope="module")
def ghosts(tmp_path_factory):
    """Four on the floor with closed hats on every 8th (a tatum the high flux carries: A1's off-beat hats read absent,
    which made the R3 identity vacuous until 2026-12-24), plus graded off-pattern ghost hats on odd 16ths
    (test_rhythm_harness.ghosts' construction), where the bias moves picks."""
    tr = S.Track(60, seed=0)
    tr.bars({"K": [0, 4, 8, 12], "S": [], "H": [0, 2, 4, 6, 8, 10, 12, 14]}, 128, 0.0, 32)
    rng = np.random.default_rng(5)
    step = 60 / 128 / 4
    for b in range(32):
        for s in rng.choice([1, 3, 5, 7, 9, 11, 13, 15], 2, replace=False):
            tr.hit("H", b * 16 * step + s * step, float(10 ** rng.uniform(-1.5, 0.0)))
    d = tmp_path_factory.mktemp("tat_ghosts")
    p = d / "g.pcm"
    tr.render().tofile(p)
    on = G.tatum_run_variant(EXE, p, d / "on", None, ["--onset-pattern-bias=0.3"])
    off = G.tatum_run_variant(EXE, p, d / "off", None, ["--onset-pattern-bias=0"])
    return on, off


def r3_same(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.array_equal(a, b, equal_nan=True))


def test_r3_tau_is_unbiased(ghosts):
    on, off = ghosts
    assert np.isfinite(on.tau).any()      # the scene has a tatum: the test can see a change
    assert r3_same(on.tau, off.tau)


def tau_from_picks(v: G.TatumVariant, d: Path) -> np.ndarray:
    """The mutant: the chip's tatum (RhythmSignals through --rs-driver) fed the frame dump's picks as its high flux."""
    d.mkdir(parents=True, exist_ok=True)
    fr = v.run.frames
    pulse = np.clip(np.asarray(fr["pulse"], np.float32), 0, 1)
    zeros = ",0" * 11
    calls = "".join(f"F,{int(f)},0,{float(x):.9g},0{zeros}\n" for f, x in zip(fr["sframe"], pulse))
    subprocess.run([EXE, f"--rs-driver={d}"], input=calls, text=True, check=True, capture_output=True)
    t = np.genfromtxt(d / "tatum.csv", delimiter=",", names=True)
    return np.where(t["tau"] > 0, t["tau"], np.nan)


def test_mutant_tatum_from_picks_fails_r3(ghosts, tmp_path):
    on, off = ghosts
    assert not np.array_equal(on.run.frames["pulse"], off.run.frames["pulse"])   # the bias moved picks: visible
    a, b = tau_from_picks(on, tmp_path / "on"), tau_from_picks(off, tmp_path / "off")
    print(f"\nfrom picks: tau present {np.isfinite(a).mean():.3f} / {np.isfinite(b).mean():.3f}")
    assert not r3_same(a, b)
