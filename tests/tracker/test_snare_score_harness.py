"""The snare score in the full harness (SNARE_DETECTION_RESEARCH_2026_12.md section 9, D.8):

  L3  both configurations (the nRF52840's, RhythmSignals' instance on the host; the ESP32-S3's full one, standalone)
      against the stage D reference on the harness's exact frame dump, on A1-A13 and the snare-role kit at -60, -50
      and -40 dB: candidates identical, features, z, logit and p within tolerance, events identical but for ties
      at tau; chip-side mutants on the recorded output must fail it
  R3  every snare output byte-identical at pattern bias 0 and 0.3; at 0 the shadow equals the main picker
  L4  with the score off (--no-snare=1) every other output is byte-identical
  L2  the kit from the chip's own p (both configurations): snares and clap+snares above hats, toms, bass and kicks
      at every level; the lone clap's p is printed (reported, not asserted: the score reads sound, not role); A8 (hats
      only) and A9 (room noise) record their events; A4-A6's snares are recorded with the events near them
  and the generated header equals the generator's output, the C++ unit test's RAM constants equal the reference's.

Needs the host harness for all but the last two: TRACKER_HARNESS=build/tracker_harness.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import rhythm_xref as X
import snare_stage_b_study as B
import snare_stage_d_ref as R
import snare_xref as SX
import synth as S

EXE = os.environ.get("TRACKER_HARNESS")
needs_harness = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
SCENARIOS = [f"A{i}" for i in range(1, 14)]
LEVELS = (-60.0, -50.0, -40.0)
_cache: dict = {}


def pcm_of(name: str, tmp: Path) -> tuple[Path, object]:
    if name.startswith("kit"):
        tr = S.kit_track()
        pcm, truth = tr.render(float(name[3:])), tr.truth
    else:
        pcm, truth = S.scenario(name)
    p = tmp / "in.pcm"
    pcm.tofile(p)
    return p, truth


def runs(name, tmp_path_factory):
    """(on at bias 0.3, at bias 0, off, X-run on, X-run off, truth) for a scenario or a kit level ("kit-50")."""
    if name not in _cache:
        tmp = tmp_path_factory.mktemp(f"sn_{name}")
        p, truth = pcm_of(name, tmp)
        on = SX.harness(EXE, p, tmp / "on", ["--onset-pattern-bias=0.3"])
        b0 = SX.harness(EXE, p, tmp / "b0", ["--onset-pattern-bias=0"])
        # L4 on K, the pattern lock rule that reads no snare event: under the default (K_gate) the pattern lock
        # columns follow the score by design (plan §9, "K_gate on the chips"); everything else must not.
        xon = X.harness(EXE, p, tmp / "xon", ["--onset-pattern-bias=0.3", "--pl-variant=K"])
        xoff = X.harness(EXE, p, tmp / "xoff", ["--onset-pattern-bias=0.3", "--no-snare=1", "--pl-variant=K"])
        _cache[name] = (on, b0, xon, xoff, truth)
    return _cache[name]


ALL = SCENARIOS + [f"kit{int(x)}" for x in LEVELS]


@needs_harness
@pytest.mark.parametrize("name", ALL)
def test_chip_matches_the_reference(name, tmp_path_factory):
    on = runs(name, tmp_path_factory)[0]
    res = SX.check_run(on)
    for tag, r in res.items():
        print(name, tag, {k: v for k, v in r.items() if k != "failures"})
        assert r["failures"] == [], (tag, r["failures"])
        assert r["degenerate_z"] <= max(1, r["candidates"] // 100), (tag, r["degenerate_z"])


@needs_harness
@pytest.mark.parametrize("name", ALL)
def test_bias_changes_no_snare_output(name, tmp_path_factory):
    on, b0 = runs(name, tmp_path_factory)[:2]
    r = SX.r3_check(on, b0)
    assert r["snare_identical"] and r["snare_full_identical"] and r["shadow_is_pulse_at_0"] and r["upulse_identical"], r


@needs_harness
def test_r3_is_not_vacuous(tmp_path_factory):
    """The bias changed the main picks somewhere, so the identity above means something."""
    assert any(SX.r3_check(*runs(n, tmp_path_factory)[:2])["bias_changed_onsets"] for n in SCENARIOS)


@needs_harness
@pytest.mark.parametrize("name", ALL)
def test_score_off_changes_nothing_else(name, tmp_path_factory):
    _, _, xon, xoff, _ = runs(name, tmp_path_factory)
    also = [(xon[k], xoff[k]) for k in ("pat", "frames", "acf", "sig")]
    r = SX.l4_check(xon, xoff, also)
    assert all(v for k, v in r.items() if k.endswith("_identical")), r
    if name.startswith("kit") or name in ("A4", "A5", "A6"):
        assert r["score_ran"], r


# --- chip-side mutants: the comparison must be able to fail ------------------------------------------------------------


def _mutate_dump(src: Path, dst: Path, how: str) -> None:
    lines = src.read_text().splitlines()
    head, rows = lines[0], [ln.split(",") for ln in lines[1:]]
    cols = head.split(",")
    ip = cols.index("p")
    if how == "late":        # each candidate reports the previous one's p (a z one candidate late)
        ps = [r[ip] for r in rows]
        for k in range(1, len(rows)):
            rows[k][ip] = ps[k - 1]
    elif how == "feature":   # one feature 1 dB off on every candidate
        j = cols.index(f"x{R.BASE_FEATURES.index('noise_attack1')}")
        for r in rows:
            r[j] = repr(float(r[j]) + 1.0)
    dst.write_text("\n".join([head] + [",".join(r) for r in rows]) + "\n")


@needs_harness
@pytest.mark.parametrize("how", ["late", "feature"])
def test_chip_side_mutant_fails(how, tmp_path_factory):
    on = runs("kit-50", tmp_path_factory)[0]
    bad = Path(str(on["snare_full"]) + f".{how}")
    _mutate_dump(on["snare_full"], bad, how)
    w, v = SX.weights_and_variant(SX.header_sources()["s3"])
    r = SX.compare(SX.read_dump(on["frames"]), SX.read_dump(bad), w, v)
    assert r["failures"], how


@needs_harness
def test_hit_score_checked(tmp_path_factory):
    """phit is checked: the logit formula reproduces stage D's own logit, and a shifted hit weight fails."""
    on = runs("kit-50", tmp_path_factory)[0]
    frames = SX.read_dump(on["frames"])
    w, v = SX.weights_and_variant(SX.header_sources()["nrf"])
    ref = R.run(frames, w, v, pulse="upulse")
    scored = [o for o in ref if o["scored"]]
    assert scored and max(abs(SX.logit_of(w, o) - o["logit"]) for o in scored) < 1e-6
    hit, _ = SX.weights_and_variant(SX.header_sources()["hit"])
    good = SX.compare(frames, SX.read_dump(on["snare"]), w, v, hit=hit)
    assert good["failures"] == [] and good["max_dphit"] < SX.P_TOL, good
    bad = {**hit, "w": [hit["w"][0]] + hit["w"][2:] + [hit["w"][1]]}
    assert SX.compare(frames, SX.read_dump(on["snare"]), w, v, hit=bad)["failures"]


@needs_harness
def test_reference_with_a_shifted_weight_fails(tmp_path_factory):
    on = runs("kit-50", tmp_path_factory)[0]
    w, v = SX.weights_and_variant(SX.header_sources()["s3"])
    w = {**w, "w": [w["w"][0]] + w["w"][2:] + [w["w"][1]]}   # the weight table one entry shifted
    r = SX.compare(SX.read_dump(on["frames"]), SX.read_dump(on["snare_full"]), w, v)
    assert r["failures"]


# --- L2 ------------------------------------------------------------------------------------------------------------


def kit_classes(chip: np.ndarray, frames: np.ndarray, truth) -> tuple[np.ndarray, np.ndarray]:
    """The chip's scored candidates' p and their kit class (B.kit_candidates' rule: the truth event within 40 ms after
    removing the median latency)."""
    sframe = frames["sframe"].astype(np.int64)
    t_of = dict(zip(sframe.tolist(), frames["t"].astype(float).tolist()))
    sc = chip[chip["scored"] > 0]
    t = np.array([t_of[int(f)] for f in sc["frame"]])
    tr = [("kick", x) for x in truth.kicks] + [("hat", x) for x in truth.hats] + \
        [(S.KIT_CLASSES[k], x) for k, v in truth.others.items() for x in v]
    tt = np.array([x for _, x in tr])
    order = np.argsort(tt)
    tt, lab = tt[order], [tr[i][0] for i in order]
    import snare_stage_a_study as SA
    off = SA.nearest_offset(t, tt)
    lag = float(np.median(off[np.abs(off) < 0.1]))
    off = SA.nearest_offset(t - lag, tt)
    j = np.searchsorted(tt, t - lag - off - 1e-9)
    cls = np.array([lab[min(k, len(lab) - 1)] if abs(o) <= B.KIT_TOL else "none" for k, o in zip(j, off)])
    keep = t - lag >= 2.0
    return sc["p"][keep], cls[keep]


@needs_harness
@pytest.mark.parametrize("level", LEVELS)
def test_kit_ranks_snares_above_the_rest(level, tmp_path_factory):
    on, _, _, _, truth = runs(f"kit{int(level)}", tmp_path_factory)
    frames = SX.read_dump(on["frames"])
    for tag in ("snare_full", "snare"):
        p, cls = kit_classes(SX.read_dump(on[tag]), frames, truth)
        rk = B.kit_ranking(p, cls)
        claps = np.round(p[cls == "clap"], 3).tolist()
        print(f"kit {level:.0f} dB {tag}: medians {rk['median']} AUROC {rk['auroc']:.3f}; lone clap p {claps}")
        assert rk["ranked"] and rk["auroc"] > 0.95, (tag, rk)


@needs_harness
@pytest.mark.parametrize("name", ["A8", "A9", "A4", "A5", "A6"])
def test_scenarios_record_their_snare_events(name, tmp_path_factory):
    """Recorded, not asserted beyond sanity: A8 (hats only) and A9 (room noise) give few or no candidates; on A4-A6 the
    events near the truth's snares."""
    on, _, _, _, truth = runs(name, tmp_path_factory)
    frames = SX.read_dump(on["frames"])
    chip = SX.read_dump(on["snare_full"])
    t_of = dict(zip(frames["sframe"].astype(np.int64).tolist(), frames["t"].astype(float).tolist()))
    ev = np.array([t_of[int(f)] for f in chip["frame"][chip["event"] > 0]]) if len(chip) else np.zeros(0)
    sn = np.asarray(truth.snares, float)
    near = int(sum(np.any(np.abs(ev - s - 0.025) <= 0.05) for s in sn)) if len(ev) else 0
    print(f"{name}: candidates {len(chip)}, events {len(ev)}, truth snares {len(sn)}, snares with an event {near}")
    if name == "A9":
        assert len(ev) == 0


# --- the header and the RAM constants (no harness) ----------------------------------------------------------------------


def test_header_is_the_generators_output(tmp_path):
    src = SX.header_sources()
    out = tmp_path / "h.h"
    subprocess.run([sys.executable, str(SX.REPO / "tools" / "gen_snare_weights.py"), "--s3", str(src["s3"]),
                    "--nrf", str(src["nrf"]), "--hit", str(src["hit"]), "--out", str(out)], check=True)
    assert out.read_text() == SX.HEADER.read_text(), "regenerate blinky-things/audio/SnareWeights.h"


def test_cpp_ram_constants_are_the_references():
    cpp = (SX.REPO / "tests" / "unit" / "test_snare_score.cpp").read_text()
    for name in ("BYTES_FIXED", "BYTES_PER_RING_FRAME", "BYTES_PER_Z"):
        m = re.search(rf"constexpr int {name} = (\d+);", cpp)
        assert m and int(m.group(1)) == getattr(R, name), name


def test_header_configs_match_their_weights_files():
    """Each configuration's column count and normalised count are its weights file's variant's."""
    text = SX.HEADER.read_text()
    for tag, struct in (("s3", "SnareCfgS3"), ("nrf", "SnareCfgNrf")):
        w, v = SX.weights_and_variant(SX.header_sources()[tag])
        body = text[text.index(f"struct {struct} {{"):]
        assert int(re.search(r"NZ = (\d+);", body).group(1)) == len(v.z_names())
        assert int(re.search(r"K = (\d+);", body).group(1)) == v.k
        assert w["feature_names"] == v.columns()


# --- D.8's two lone-clap kits (built 2026-12-07): what each model does with a lone clap, and the memory's verdict ------


_clap_cache: dict = {}


def clap_run(kind, tmp_path_factory):
    if kind not in _clap_cache:
        import rhythm_xref as XR
        tmp = tmp_path_factory.mktemp(f"clap_{kind}")
        tr = S.clap_kit_track(kind)
        p = tmp / "in.pcm"
        tr.render(-50.0).tofile(p)
        sn, snf = tmp / "snare.csv", tmp / "snare_full.csv"
        files = XR.harness(EXE, p, tmp / "r", ["--onset-pattern-bias=0.3", f"--snare-dump={sn}",
                                                f"--snare-full-dump={snf}", "--frame-features-exact=1"])
        _clap_cache[kind] = (XR.load(files), tr.truth, SX.read_dump(files["frames"]),
                             {"nrf": SX.read_dump(sn), "s3": SX.read_dump(snf)})
    return _clap_cache[kind]


LEARNED_S = 20.0     # the verdict is read after half the 40 s kit: 10 bars, 40 beat cycles, past the choice's warm-up


@needs_harness
@pytest.mark.parametrize("kind", ["slot", "random"])
def test_clap_kits_role_verdict(kind, tmp_path_factory):
    """D.1's role verdict on D.8's two kits, at -50 dB on the chip's own cycles.

    The memory (S3's 1x over the chip's cycles, snare_memory_study.memory_wraps; the cycle choice's pick until its
    removal, 2026-12-08) is fed the claps as perfect sound (the truth's times at the frame clock's lag), so the verdict
    tests role alone:
      slot    a clap on 2 and 4 of every bar is hit on every other beat of a beat cycle (p about 1/2), every cycle of a
              two-beat cycle: once S3 holds those bins (p >= 0.4 after a few bars), every clap after LEARNED_S is in
              pattern but for the chip's irregular cycles: at least half
      random  2 claps a bar at random among 14 steps hit any one step on about 1 bar in 7 (p about 0.14 on a bar cycle,
              below the 0.4 a prediction needs): in pattern only by chance, at most a quarter
    What each model does with the lone clap (its p and whether it fires, both chip configurations) and the verdict on the
    chip's own events are printed, not asserted: the score reads sound (D.1), and the trimmed models scored a lone clap
    0.013-0.033 on the kit (D.10)."""
    import snare_memory_study as M
    run, truth, frames, dumps = clap_run(kind, tmp_path_factory)
    claps = np.asarray(truth.others["C"], float)
    lag = M.HL.CANDIDATE_S
    wraps = M.memory_wraps(run, M.constant([int(round((c + lag) * 62.5)) for c in claps]))
    pred, _ = M.CS.predicted_times(wraps, "1x", 1)
    late = claps[claps >= LEARNED_S]
    share = float(M.in_pattern(late + lag, pred).mean())
    for tag, dump in dumps.items():
        p, cls = kit_classes(dump, frames, truth)
        ev = M.chip_events(dump)
        ev_t = np.asarray([n / 62.5 for n, _ in ev], float)
        w = M.memory_wraps(run, M.provider_of(ev))
        pe, _ = M.CS.predicted_times(w, "1x", 1)
        chip_share = float(M.in_pattern(ev_t[ev_t >= LEARNED_S], pe).mean()) if (ev_t >= LEARNED_S).any() else None
        on_clap = int(sum(np.any(np.abs(ev_t - lag - c) <= 0.05) for c in claps))
        print(f"clap kit {kind} {tag}: lone clap p median {np.median(p[cls == 'clap']) if (cls == 'clap').any() else None}"
              f" (n {(cls == 'clap').sum()}), events {len(ev)}, on claps {on_clap} of {len(claps)}; the memory's "
              f"in-pattern share of the chip's events after {LEARNED_S:.0f} s {chip_share}")
    print(f"clap kit {kind}: perfect-sound claps in pattern after {LEARNED_S:.0f} s: {share:.3f} ({len(late)} claps)")
    if kind == "slot":
        assert share >= 0.5, share
    else:
        assert share <= 0.25, share


# --- the normaliser across tracks (2026-12-07): S3's new-track reset restarts it on both chips --------------------------


def new_track_pcm(tmp: Path) -> Path:
    """Two tracks with 37.5 s between them that hold hats only (no kick event: A8): 16 bars of kicks, snares and hats at
    128 BPM, 20 bars of hats, 12 bars of the first pattern. S3's silence clock freezes after 2 s and resets 30 s later,
    inside the hats, so the snare normaliser restarts before the second track's candidates."""
    tr = S.Track(90.0, seed=5)
    full = {"K": [0, 4, 8, 12], "S": [4, 12], "H": [2, 6, 10, 14]}
    t = tr.bars(full, 128.0, 0.0, 16)
    t = tr.bars({"H": [2, 6, 10, 14]}, 128.0, t, 20)
    tr.bars(full, 128.0, t, 12)
    p = tmp / "in.pcm"
    tr.render().tofile(p)
    return p


@needs_harness
def test_new_track_restarts_the_snare_normaliser_on_both_configurations(tmp_path_factory):
    """One new-track signal, inside the hats; both configurations equal the reference given it (L3), and the reference
    without it does not (the restart changed the scores that followed: the mutant that ignores it)."""
    tmp = tmp_path_factory.mktemp("newtrack")
    files = SX.harness(EXE, new_track_pcm(tmp), tmp / "run", ["--onset-pattern-bias=0.3"])
    restarts = SX.read_restarts(files["restarts"])
    print("new-track signals at frames", restarts)
    assert len(restarts) == 1 and 16 * 1.875 * 62.5 + 30 * 62.5 < restarts[0] < 36 * 1.875 * 62.5
    res = SX.check_run(files)
    for tag, r in res.items():
        assert r["failures"] == [] and r["restarts"] == 1, (tag, r["failures"][:5])
    frames = SX.read_dump(files["frames"])
    w, v = SX.weights_and_variant(SX.header_sources()["s3"])
    ignored = SX.compare(frames, SX.read_dump(files["snare_full"]), w, v, restarts=())
    assert ignored["failures"], "the restart changed nothing after it"
