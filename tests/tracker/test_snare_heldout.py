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
    """Each scored candidate's frame and its decision row's frame (an overrun between them moves the decision by more
    than 2 frames: rows 4 -> 6 here span frames 104 -> 109); the fold's tau decides; unscored candidates never count."""
    import snare_stage_d_ref as DR
    frames = np.zeros(8, dtype=[("sframe", float)])
    frames["sframe"] = [100, 101, 102, 103, 104, 105, 109, 110]
    calls = {}

    def fake_run(fr, weights, variant, pulse="pulse", restarts=()):
        calls["pulse"], calls["weights"], calls["variant"] = pulse, weights, variant
        return [{"n": 1, "decided": 3, "scored": True, "p": 0.6}, {"n": 2, "decided": 4, "scored": True, "p": 0.2},
                {"n": 4, "decided": 6, "scored": True, "p": 0.9}, {"n": 5, "decided": 7, "scored": False, "p": 1.0}]
    monkeypatch.setattr(DR, "run", fake_run)
    w = {"w": 1, "tau": 0.5}
    assert M.heldout_scores(frames, (w, "v")) == [(101, 103, 0.6), (102, 104, 0.2), (104, 109, 0.9)]
    assert M.heldout_events(frames, (w, "v")) == [(101, 103), (104, 109)]
    assert M.events_at(M.heldout_scores(frames, (w, "v")), 0.15) == [(101, 103), (102, 104), (104, 109)]
    assert calls == {"pulse": "upulse", "weights": w, "variant": "v"}    # the chip's shadow picker's pulses


def test_loto_tau_never_reads_its_own_track():
    """Each track's tau is the best mean over the other tracks (ties to the lower tau). Mutant: the mean over every
    track picks a's own best for a."""
    sweeps = {"a": {0.2: 0.9, 0.4: 0.1}, "b": {0.2: 0.3, 0.4: 0.5}, "c": {0.2: 0.3, 0.4: 0.5}}
    assert M.loto_tau(sweeps) == {"a": 0.4, "b": 0.2, "c": 0.2}
    every = {k: max(sorted(s), key=lambda t: np.mean([x[t] for x in sweeps.values()])) for k, s in sweeps.items()}
    assert every["a"] == 0.2 != M.loto_tau(sweeps)["a"]
    assert M.loto_tau({"a": {0.2: 0.5, 0.4: 0.5}, "b": {0.2: 0.5, 0.4: 0.5}}) == {"a": 0.2, "b": 0.2}
    assert M.TAUS == tuple(float(x) for x in __import__("snare_stage_a_study").TAUS)


def test_the_verdict_reads_the_held_out_events():
    """The verdict reads the held-out events at the tau the other tracks' T3s chose (nrf_tau); the fold's F tau and the
    in-sample events are printed as history. The run is the chip's at the default bias, on the exact dump."""
    assert M.VERDICT_EV == "nrf_tau"
    assert inspect.signature(M.bar_check).parameters["ev"].default == M.VERDICT_EV
    assert inspect.signature(M.reset_bar).parameters["ev"].default == M.VERDICT_EV
    main = inspect.getsource(M.main)
    assert "heldout_folds(rows_d, variant)" in main and "SD.one_track" in main and "loto_tau(sweeps)" in main
    st = inspect.getsource(M.run_review)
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
