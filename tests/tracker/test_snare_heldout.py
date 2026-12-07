"""The snare memory's evidence held out (measurement review item 5, 2026-12-07): the chip's SnareWeights.h was fitted
on all 15 reviews, so T3s on its events is in-sample (event F 0.697 against 0.637 held out). The study now runs the
chip's snare score (snare_stage_d_ref.SnareRef) with each track's leave-one-track-out weights on the run's exact frame
dump (upulse, pattern bias 0.3) and reads its verdict from those events. The fits and the harness run are exercised
in CI (study snare_memory); here, the plumbing's known answers and the in-sample mutant."""

import inspect

import numpy as np

import snare_memory_study as M


def test_the_held_out_track_never_reaches_its_fold(monkeypatch):
    import snare_stage_d_study as SD
    seen = {}

    def fake(rows, v):
        names = sorted(r["track"] for r in rows)
        return {"tau": 0.3, "fit_on": names}
    monkeypatch.setattr(SD, "final_weights", fake)
    rows = [{"track": t} for t in ("a", "b", "c")]
    folds = M.heldout_folds(rows, "nrf-variant")
    for t, w in folds.items():
        seen[t] = w["fit_on"]
    assert seen == {"a": ["b", "c"], "b": ["a", "c"], "c": ["a", "b"]}


def test_heldout_events_map_rows_to_frames(monkeypatch):
    import snare_stage_d_ref as DR
    frames = np.zeros(6, dtype=[("sframe", float)])
    frames["sframe"] = [100, 101, 102, 103, 104, 105]
    calls = {}

    def fake_run(fr, weights, variant, pulse="pulse"):
        calls["pulse"], calls["weights"], calls["variant"] = pulse, weights, variant
        return [{"n": 1, "event": True}, {"n": 3, "event": False}, {"n": 4, "event": True}]
    monkeypatch.setattr(DR, "run", fake_run)
    ev = M.heldout_events(frames, ({"w": 1}, "v"))
    assert ev == [(101, 101 + M.DECISION_FRAMES), (104, 104 + M.DECISION_FRAMES)]
    assert calls == {"pulse": "upulse", "weights": {"w": 1}, "variant": "v"}    # the chip's shadow picker's pulses


def test_the_verdict_reads_the_held_out_events():
    src = inspect.getsource(M.report)
    assert 'bar_check(rows, h, ev="nrf_heldout")' in src
    assert 'ev: str = "nrf_heldout"' in inspect.getsource(M.reset_bar)
    main = inspect.getsource(M.main)
    assert "heldout_folds(rows_d, variant)" in main and "SD.one_track" in main
    st = inspect.getsource(M.study_track)
    assert '"--frame-features-exact=1"' in st and '"--onset-pattern-bias=0.3"' in st
    assert "--frame-features=" not in st          # X.harness writes the frame dump; a second flag would move it


def test_mutant_folds_fitted_on_every_track_fails(monkeypatch):
    import snare_stage_d_study as SD
    monkeypatch.setattr(SD, "final_weights", lambda rows, v: {"fit_on": sorted(r["track"] for r in rows)})
    src = inspect.getsource(M.heldout_folds).replace('[x for x in rows_d if x["track"] != r["track"]]', "rows_d")
    ns = dict(vars(M))
    exec(compile(src, "<mutant>", "exec"), ns)
    folds = ns["heldout_folds"]([{"track": t} for t in ("a", "b")], None)
    assert "a" in folds["a"]["fit_on"]              # the in-sample fit: what the test above refuses
