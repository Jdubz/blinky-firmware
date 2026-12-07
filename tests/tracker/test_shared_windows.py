"""Every compared pair of T3 streams is scored on the windows both cover (plan section 6, 2026-12-07).

Until 2026-12-07 the kick evidence study, the snare memory study (and its section reset), the pumping study, the phase
filter, the hi-hat grid and the sub-frame study's gate gain scored each stream on its own windows, so a stream that
started predicting later was averaged over different music than the one it was compared with (up to 0.036 on a track).
Each case here gives two streams different coverage, with the windows only one covers scored very differently, and
requires the compared means to be the intersection's. The must-fail mutant is each study's own per-stream mean."""

import inspect

import numpy as np
import pytest

import kick_evidence_study as KS
import phase_filter_study as PF
import pumping_study as PU
import snare_memory_study as SM
import subframe_study as SF
import tatum_study as TS
import verdict as V

NAN = float("nan")
# stream a scores windows 0-3, stream b windows 1-4; window 0 (a only) is 0.0 and window 4 (b only) is 1.0
A = [0.0, 0.5, 0.5, 0.5, NAN]
B = [NAN, 0.6, 0.6, 0.6, 1.0]


def test_kick_evidence_streams_on_common_windows():
    m = KS.stream_means({"all": {("chosen", 1): A}, "confirmed": {("chosen", 1): B}})
    assert m["all"]["chosen_h1"] == 0.5 and m["confirmed"]["chosen_h1"] == 0.6
    # the per-stream means it replaced: 0.375 and 0.7, a delta of 0.325 where the paired one is 0.1
    assert KS.mean(A) == 0.375 and KS.mean(B) == 0.7


def test_snare_memory_shared_means():
    m = SM.shared_means({"today": {"chosen_h1": A}, "reset": {"chosen_h1": B}})
    assert m["today"]["chosen_h1"] == 0.5 and m["reset"]["chosen_h1"] == 0.6


def test_shared_snare_means_pairs_variants_per_evidence():
    m = SM.shared_snare_means({"today": {"nrf": {1: A, 2: A, 4: A}}, "shadow": {"nrf": {1: B, 2: B, 4: B}}})
    assert m["today"]["nrf"][1] == 0.5 and m["shadow"]["nrf"][1] == 0.6
    assert SM.shared_snare_means({"today": {}, "shadow": {}}) == {"today": {}, "shadow": {}}


def test_subframe_gate_gain_is_paired_at_every_shift(monkeypatch):
    """The sweep's kick family (gated, ungated) on shared windows at each shift."""
    def fake(run, prov, truth, starts, lag, beat_f, gate=False):
        w = A if gate else B
        return {f: list(w) for f in SF.FORMS}
    monkeypatch.setattr(SF, "t3_forms", fake)
    monkeypatch.setattr(SF, "shift_run", lambda run, d: run)
    streams = {"chip_kick": (None, None, 0.0, [], True), "chip_kick_ungated": (None, None, 0.0, [], False)}
    out = SF.sweep(None, streams, 1.0, shifts=(0.0, 0.5))
    for d in (0.0, 0.5):
        assert out["chip_kick"][d]["chosen"] == 0.5 and out["chip_kick_ungated"][d]["chosen"] == 0.6


@pytest.mark.parametrize("mod,uses", [
    (KS, ["stream_means(t3)"]),
    (SM, ["V.shared(sw)", "shared_means("]),
    (PU, ["M.shared_means("]),
    (PF, ["V.shared_records(", "SM.shared_snare_means("]),
    (TS, ["V.shared_records(", "SM.shared_snare_means("]),
])
def test_study_track_compares_on_shared_windows(mod, uses):
    # the snare memory study compares its streams once every pass is in (finish_row, since 2026-12-07)
    src = inspect.getsource(getattr(mod, "finish_row", mod.study_track))
    for u in uses:
        assert u in src, f"{mod.__name__}.study_track does not use {u}"


@pytest.mark.parametrize("mod", [KS, SM, PU, PF, TS, SF])
def test_no_study_compares_per_stream_means(mod):
    """The per-stream mean (snare_memory_study.t3s) is for one stream alone: no study that compares streams uses it."""
    src = inspect.getsource(mod)
    assert "M.t3s(" not in src.replace("SM.t3s_windows(", "").replace("M.t3s_windows(", "")


# --- must-fail mutant: the shared mask taken per stream (what the studies did) -------------------------------------


def test_mutant_per_stream_windows_fails(monkeypatch):
    monkeypatch.setattr(V, "shared", lambda t: t)
    m = KS.stream_means({"all": {("chosen", 1): A}, "confirmed": {("chosen", 1): B}})
    assert not (m["all"]["chosen_h1"] == 0.5 and m["confirmed"]["chosen_h1"] == 0.6)
    s = SM.shared_means({"today": {"chosen_h1": A}, "reset": {"chosen_h1": B}})
    assert not (s["today"]["chosen_h1"] == 0.5 and s["reset"]["chosen_h1"] == 0.6)
    assert np.isclose(KS.mean(A), 0.375)
