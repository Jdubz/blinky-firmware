"""The snare score in the full harness (SNARE_DETECTION_RESEARCH_2026_12.md section 9, D.8):

  R3  every snare output of both configurations (the nRF52840's, RhythmSignals' instance on the host; the ESP32-S3's
      full one, standalone) byte-identical at pattern bias 0 and 0.3, on A1-A13 and the snare-role kit at -60, -50
      and -40 dB; at 0 the shadow equals the main picker
  L4  with the score off (--no-snare=1) every other output is byte-identical
  L2  the kit from the chip's own p (both configurations): snares and clap+snares above hats, toms, bass and kicks
      at every level; the lone clap's p is printed (reported, not asserted: the score reads sound, not role); A8 (hats
      only) and A9 (room noise) record their events; A4-A6's snares are recorded with the events near them
  and the generated header equals the generator's output.

Needs the host harness for all but the last: TRACKER_HARNESS=build/tracker_harness.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import gate_support as G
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
    """(snare runs at bias 0.3 and 0, the full-dump runs with the score on and off, truth) for a scenario or a kit
    level ("kit-50")."""
    if name not in _cache:
        tmp = tmp_path_factory.mktemp(f"sn_{name}")
        p, truth = pcm_of(name, tmp)
        on = G.snare_harness(EXE, p, tmp / "on", ["--onset-pattern-bias=0.3"])
        b0 = G.snare_harness(EXE, p, tmp / "b0", ["--onset-pattern-bias=0"])
        # L4 on K, the pattern lock rule that reads no snare event: under the default (K_gate) the pattern lock
        # columns follow the score by design (plan §9, "K_gate on the chips"); everything else must not.
        xon = G.harness(EXE, p, tmp / "xon", ["--onset-pattern-bias=0.3", "--pl-variant=K"])
        xoff = G.harness(EXE, p, tmp / "xoff", ["--onset-pattern-bias=0.3", "--no-snare=1", "--pl-variant=K"])
        _cache[name] = (on, b0, xon, xoff, truth)
    return _cache[name]


ALL = SCENARIOS + [f"kit{int(x)}" for x in LEVELS]


@needs_harness
@pytest.mark.parametrize("name", ALL)
def test_bias_changes_no_snare_output(name, tmp_path_factory):
    on, b0 = runs(name, tmp_path_factory)[:2]
    r = G.snare_r3_check(on, b0)
    assert r["snare_identical"] and r["snare_full_identical"] and r["shadow_is_pulse_at_0"] and r["upulse_identical"], r


@needs_harness
def test_r3_is_not_vacuous(tmp_path_factory):
    """The bias changed the main picks somewhere, so the identity above means something."""
    assert any(G.snare_r3_check(*runs(n, tmp_path_factory)[:2])["bias_changed_onsets"] for n in SCENARIOS)


@needs_harness
@pytest.mark.parametrize("name", ALL)
def test_score_off_changes_nothing_else(name, tmp_path_factory):
    _, _, xon, xoff, _ = runs(name, tmp_path_factory)
    also = [(xon[k], xoff[k]) for k in ("pat", "frames", "acf", "sig")]
    r = G.snare_l4_check(xon, xoff, also)
    assert all(v for k, v in r.items() if k.endswith("_identical")), r
    if name.startswith("kit") or name in ("A4", "A5", "A6"):
        assert r["score_ran"], r


# --- L2 ------------------------------------------------------------------------------------------------------------


def kit_classes(chip: np.ndarray, frames: np.ndarray, truth) -> tuple[np.ndarray, np.ndarray]:
    """The chip's scored candidates' p and their kit class: the truth event within KIT_TOL (40 ms) after removing the
    median latency."""
    sframe = frames["sframe"].astype(np.int64)
    t_of = dict(zip(sframe.tolist(), frames["t"].astype(float).tolist()))
    sc = chip[chip["scored"] > 0]
    t = np.array([t_of[int(f)] for f in sc["frame"]])
    tr = [("kick", x) for x in truth.kicks] + [("hat", x) for x in truth.hats] + \
        [(S.KIT_CLASSES[k], x) for k, v in truth.others.items() for x in v]
    tt = np.array([x for _, x in tr])
    order = np.argsort(tt)
    tt, lab = tt[order], [tr[i][0] for i in order]
    off = G.nearest_offset(t, tt)
    lag = float(np.median(off[np.abs(off) < 0.1]))
    off = G.nearest_offset(t - lag, tt)
    j = np.searchsorted(tt, t - lag - off - 1e-9)
    cls = np.array([lab[min(k, len(lab) - 1)] if abs(o) <= G.KIT_TOL else "none" for k, o in zip(j, off)])
    keep = t - lag >= 2.0
    return sc["p"][keep], cls[keep]


@needs_harness
@pytest.mark.parametrize("level", LEVELS)
def test_kit_ranks_snares_above_the_rest(level, tmp_path_factory):
    on, _, _, _, truth = runs(f"kit{int(level)}", tmp_path_factory)
    frames = G.snare_read_dump(on["frames"])
    for tag in ("snare_full", "snare"):
        p, cls = kit_classes(G.snare_read_dump(on[tag]), frames, truth)
        rk = G.kit_ranking(p, cls)
        claps = np.round(p[cls == "clap"], 3).tolist()
        print(f"kit {level:.0f} dB {tag}: medians {rk['median']} AUROC {rk['auroc']:.3f}; lone clap p {claps}")
        assert rk["ranked"] and rk["auroc"] > 0.95, (tag, rk)


@needs_harness
@pytest.mark.parametrize("name", ["A8", "A9", "A4", "A5", "A6"])
def test_scenarios_record_their_snare_events(name, tmp_path_factory):
    """Recorded, not asserted beyond sanity: A8 (hats only) and A9 (room noise) give few or no candidates; on A4-A6 the
    events near the truth's snares."""
    on, _, _, _, truth = runs(name, tmp_path_factory)
    frames = G.snare_read_dump(on["frames"])
    chip = G.snare_read_dump(on["snare_full"])
    t_of = dict(zip(frames["sframe"].astype(np.int64).tolist(), frames["t"].astype(float).tolist()))
    ev = np.array([t_of[int(f)] for f in chip["frame"][chip["event"] > 0]]) if len(chip) else np.zeros(0)
    sn = np.asarray(truth.snares, float)
    near = int(sum(np.any(np.abs(ev - s - 0.025) <= 0.05) for s in sn)) if len(ev) else 0
    print(f"{name}: candidates {len(chip)}, events {len(ev)}, truth snares {len(sn)}, snares with an event {near}")
    if name == "A9":
        assert len(ev) == 0


# --- the header (no harness) --------------------------------------------------------------------------------------------


def test_header_is_the_generators_output(tmp_path):
    src = G.header_sources()
    out = tmp_path / "h.h"
    subprocess.run([sys.executable, str(G.REPO / "tools" / "gen_snare_weights.py"), "--s3", str(src["s3"]),
                    "--nrf", str(src["nrf"]), "--hit", str(src["hit"]), "--out", str(out)], check=True)
    assert out.read_text() == G.HEADER.read_text(), "regenerate blinky-things/audio/SnareWeights.h"
