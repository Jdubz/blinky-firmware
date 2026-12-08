"""The kick gate measured on the chip's own dumps (measurement review item 4, 2026-12-07): gate on against the
harness's --no-kick-gate=1, the chip's own predictions paired on the windows both cover; the replay's per-track numbers
only where the replay reproduces the chip in both runs. Known answers on synthetic per-window tables; the harness run
itself is exercised by the study in CI (tracker-study.yml, study kick_evidence)."""

import inspect

import numpy as np
import pytest

import kick_evidence_study as KS

NAN = float("nan")


def test_chip_gate_pairs_on_common_windows():
    on = {("1x", 1): [0.0, 0.6, 0.6, NAN], ("1x", 2): [0.5, 0.5, 0.5, 0.5], ("fold", 1): [1.0] * 4}
    off = {("1x", 1): [NAN, 0.4, 0.4, 1.0], ("1x", 2): [0.5, 0.5, 0.5, 0.5], ("fold", 1): [0.0] * 4}
    g = KS.chip_gate(on, off)
    assert g["1x_h1"] == (0.4, 0.6)                # windows 1-2 only: the 0.0 (on only) and 1.0 (off only) are out
    assert g["1x_h2"] == (0.5, 0.5)
    assert "fold_h1" not in g                      # the chip's memory only


def test_chip_gate_bar_reads_the_dumps():
    rows = [{"track": t, "chip_gate": {"1x_h1": (a, b)}} for t, a, b in
            (("x", 0.40, 0.45), ("y", 0.50, 0.49), ("z", 0.30, 0.36))]
    b = KS.chip_gate_bar(rows)
    assert b["per_track"] == {"x": 0.05, "y": -0.01, "z": 0.06}
    assert b["verdict"]["up"] == 2 and b["verdict"]["loo_top"] == "z"


def test_replay_bar_only_where_it_reproduces():
    rows = [{"track": "ok", "onchip": {"1x_h1": (0.4, 0.5)}, "reproduces_chip": True,
             "reproduces_chip_ungated": True},
            {"track": "bad", "onchip": {"1x_h1": (0.4, 0.1)}, "reproduces_chip": True,
             "reproduces_chip_ungated": False}]
    assert KS.onchip_bar(rows)["per_track"] == {"ok": 0.1, "bad": -0.3}
    assert KS.onchip_bar(rows, reproducing_only=True)["per_track"] == {"ok": 0.1}


def test_study_runs_the_gate_off_on_the_chip():
    src = inspect.getsource(KS.study_track)
    assert '"--no-kick-gate=1"' in src and "chip_gate(chip, chip0)" in src
    assert "parity(run, view, events, chip0, chip0_w" in src and "par[\"ungated\"][\"causal\"]" in src


def test_mutant_unpaired_chip_gate_fails(monkeypatch):
    src = inspect.getsource(KS.chip_gate).replace("a[:n][both]", "a[np.isfinite(a)]").replace(
        "c[:n][both]", "c[np.isfinite(c)]")
    ns = dict(vars(KS))
    exec(compile(src, "<mutant>", "exec"), ns)
    on = {("1x", 1): [0.0, 0.6, 0.6, NAN]}
    off = {("1x", 1): [NAN, 0.4, 0.4, 1.0]}
    assert ns["chip_gate"](on, off)["1x_h1"] != (0.4, 0.6)
