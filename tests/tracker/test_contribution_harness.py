"""L2 for the feature contribution study (plan 4.28) through the harness on synthetic audio: its features at the
chip's cycles are the pattern lock study's where they overlap, the restored structures' S3 is the chip's own, every
feature gives one prediction per cycle call of the run it reads, the audio shift moves the music the way the lags assume,
and one whole track (two shifts) runs end to end with its conditions."""

from __future__ import annotations

import os

import numpy as np
import pytest

import contribution_study as CS
import harness_lag as HL
import pattern_lock_study as PS
import rhythm_xref as X
import s3_xref as SX
import snare_memory_study as SM
import snare_stage_a_study as SA
import snare_xref as SNX
import synth as S

EXE = os.environ.get("TRACKER_HARNESS")
RESTORED = os.environ.get("TRACKER_RESTORED_HARNESS")   # the restored build (restored_402.patch)
harness = pytest.mark.skipif(not (EXE and RESTORED), reason="TRACKER_HARNESS or TRACKER_RESTORED_HARNESS not set")
FPS = 62.5


def base_ctx(name: str, tmp_path, shift_samples: int = 0):
    pcm, truth = S.scenario(name)
    tmp_path.mkdir(parents=True, exist_ok=True)
    p0 = tmp_path / "in0.pcm"
    pcm.tofile(p0)
    p = tmp_path / "in.pcm"
    CS.shift_pcm(p0, p, shift_samples)
    args, extra = CS.base_args(tmp_path / "run")
    files = X.harness(EXE, p, tmp_path / "run", args)
    files.update(extra)
    run = X.load(files)
    ctx = CS.Ctx(EXE, p, tmp_path, 60.0, run, files, SX.read_dump(extra["s3"]), HL.KICK_EVENT_S,
                 anchor_frames=(np.asarray(truth.kicks) + HL.KICK_EVENT_S) * FPS, restored_exe=RESTORED)
    return ctx, truth


@harness
def test_features_are_the_pattern_lock_studys(tmp_path):
    """fold, 1x, sfold on the gated kicks, on the onsets and on snare D, and the oracle: the same masks as
    pattern_lock_study.chip_masks on the same run."""
    ctx, _ = base_ctx("A17", tmp_path)
    run = ctx.run
    fr = run.frames
    streams = {"kicks": ctx.kick_events(), "onsets": np.asarray(fr["sframe"], float)[SA.candidate_frames(fr["upulse"])],
               "snareD": SM.chip_events(SNX.read_dump(ctx.files["snare"])), "oracle": ctx.anchor_frames}
    want = PS.chip_masks(run, ctx.s3, streams)
    for mine, theirs in (("fold", "fold"), ("1x", "1x"), ("sfold_kicks", "sfold_kicks"),
                         ("sfold_onsets", "sfold_onsets"), ("sfold_snareD", "sfold_snareD"), ("oracle", "oracle")):
        got = CS.FEATURES[mine].fn(ctx)
        assert len(got) == len(want[theirs])
        for (s, p, m), (s2, p2, m2) in zip(got, want[theirs]):
            assert (s, p) == (s2, p2) and np.array_equal(m, m2), mine


@harness
def test_every_feature_predicts_at_every_cycle_call(tmp_path):
    ctx, _ = base_ctx("A4", tmp_path)
    n = len(ctx.calls())
    for name, f in CS.FEATURES.items():
        out = f.fn(ctx)
        if name.endswith("_H2"):
            want = len(ctx.calls(CS.h2_run(ctx)[0]))
        elif name == "fold_int":
            want = len(ctx.calls(ctx.variant("int", ["--frame-features-exact=1", "--plp-fold-integer=1"])[0]))
        elif name in ("fold_S1", "fold_S1_exact", "fold_vote"):
            want = len(CS.period_run(ctx, name[len("fold_"):]).cycles)     # the what-if run's own cycles
            assert want > 0
        elif name == "fold_pf":
            want = len(out)          # the shadow's own cycles
            assert want > 0
        else:
            want = n
        assert len(out) == want, name
        for s, p, m in out:
            assert np.isfinite(s) and p > 0 and m.dtype == bool and len(m) >= 1, name


@harness
@pytest.mark.parametrize("name", ["A4", "A11"])
def test_restored_build_moves_nothing_else(name, tmp_path):
    """The restored build (the cycle choice and the table back from their C++) gives today's harness's every other
    output byte for byte, a dump line per cycle call, and the structures predict (not vacuous)."""
    ctx, _ = base_ctx(name, tmp_path)
    rest = CS.restored(ctx)
    assert not rest["check"]["differs"], rest["check"]
    assert rest["check"]["calls"] == len(ctx.calls())
    for n in CS.RESTORED:
        assert len(rest["masks"][n]) == len(ctx.calls())
    assert any(m.any() for _, _, m in rest["masks"]["cc_chosen"]) and any(m.any() for _, _, m in rest["masks"]["ps_table"])


@harness
def test_the_shift_moves_the_music_later(tmp_path):
    """Half a frame of zeros in front: the chip's kick events come about half a frame later on average (whole frames,
    so 0 or 1 frame each)."""
    a, _ = base_ctx("A1", tmp_path / "a")
    b, _ = base_ctx("A1", tmp_path / "b", CS.shift_samples(0.5))
    ka, kb = a.kick_events(), b.kick_events()
    pairs = [(x, kb[np.argmin(np.abs(kb - x))]) for x in ka]
    d = np.array([y - x for x, y in pairs if abs(y - x) <= 2])
    assert len(d) > 0.8 * len(ka)
    assert 0.1 < d.mean() < 0.9


@harness
def test_one_track_end_to_end(tmp_path):
    t = CS.run_input(CS.synthetic_input("A3"), EXE, 60.0, tmp_path, shifts=(0.0, 0.5), restored_exe=RESTORED)
    assert set(t["shifts"]) == {0.0, 0.5}
    f0 = t["shifts"][0.0]["features"]
    assert set(f0) == set(CS.FEATURES)
    assert np.isfinite(f0["fold"]["PL"]["f"]) and np.isfinite(f0["oracle"]["PL"]["f"])
    n = len(t["starts"])
    for c, v in t["conditions"].items():
        assert len(v) == n, c
    levels = {lev for _, lev in CS.CONDITION_LEVELS} | {""}
    assert all(x in levels for v in t["conditions"].values() for x in v)
    assert "drumless" in t["conditions"]["relock"]           # A3's 15 s breakdown
    assert t["restored_check"]["calls"] > 0 and not t["restored_check"]["differs"]
    assert not t["restored_check_shifts"][0.5]["differs"]
    for name, f in f0.items():
        assert f["rec"]["cnt"].shape[1] == n, name
    q = t["q"][CS.Q_COMPILED]                                # the chip's trust Q, from its trace
    assert len(q) == n and any(x is not None for x in q) and all(x is None or 0.0 <= x <= 1.0 for x in q)
    tw = t["trust_windows"]
    assert len(tw) == n and all({"peakiness", "rep_pred", "T3", "PL_f", "PL_u"} <= set(w) for w in tw)
    t2 = {**t, "track": "A3 again", "conditions": dict(t["conditions"]), "q": dict(t["q"]),
          "trust_windows": [dict(w, track="A3 again") for w in tw]}
    t = {**t, "conditions": dict(t["conditions"]), "q": dict(t["q"])}
    CS.add_trust([t, t2])                                    # each fitted on the other: the refits as columns
    for x in (t, t2):
        assert "trust_windows" not in x
        for qn in CS.Q_REFITS:
            assert len(x["conditions"][qn]) == n and len(x["q"][qn]) == n
    an = CS.analyse([t, t2], list(CS.FEATURES), boots=20)
    assert np.isfinite(an["ceilings"]["f"]["hindsight"]) and np.isfinite(an["ceilings"]["u"]["causal"]["16s"])
    assert set(an["marginal"]["f"]) == set(CS.pool(CS.FEATURES))
    assert set(t["s3_source_check"]) == {f"{ev} {sh:+g}" for ev in CS.S3_SOURCES for sh in (0.0, 0.5)}
    assert all(c["calls"] > 0 and not c["differs"] for c in t["s3_source_check"].values())
    g = an["groups"]
    assert set(g["families"]) == set(CS.FAMILIES)
    for rd in CS.READINGS:
        assert set(g[rd]["removed"]) == set(CS.FAMILIES) and len(g[rd]["pair"]) == 21
        assert all(v["hindsight"] is None or v["hindsight"] >= -1e-12 for v in g[rd]["removed"].values())
    assert set(an["snare"]["primary"]) == set(CS.SNARE_PRIMARY)
    assert "THE SNARE MEMORY BY PL" in CS.report([t, t2], list(CS.FEATURES), an,
                                                 CS.restored_rows([t, t2], list(CS.FEATURES), an, boots=20),
                                                 CS.parity_summary([t, t2], []))


@harness
def test_a_short_run_scores_as_the_full_one(tmp_path):
    """Fewer features and one shift (--features, --shifts 0) change no score, and the study still analyses and reports."""
    names = CS.selected("K_snare", False)
    full = CS.run_input(CS.synthetic_input("A4"), EXE, 60.0, tmp_path / "full", shifts=(0.0, 0.5),
                        names=CS.selected("", False))
    t = CS.run_input(CS.synthetic_input("A4"), EXE, 60.0, tmp_path / "short", shifts=(0.0,), names=names)
    f, s = full["shifts"][0.0]["features"], t["shifts"][0.0]["features"]
    assert list(s) == names == ["fold", "K_snare"]
    for n in names:
        assert s[n]["PL"] == f[n]["PL"], n
    tracks = [t, {**t, "track": "A4 again"}]
    CS.add_trust(tracks)
    an = CS.analyse(tracks, names, boots=20)
    text = CS.report(tracks, names, an, CS.restored_rows(tracks, names, an, boots=20), CS.parity_summary(tracks, []))
    assert "K_snare" in text and an["snare"] is None


@harness
def test_lock_signal_rows_are_the_chips(tmp_path):
    """K, K_freeze, K_hold, K_snare come from the chip's C++ (--pl-dump): one cycle per base cycle call, at the call's
    report start and period; the default variant is the base run's own dump; on A1 (steady, no break) K_freeze and
    K_hold give K's predictions after 10 s (test_pattern_lock_signal_harness's known answer); the chip's lock goes to
    the K rows' signal columns and no other feature's."""
    ctx, _ = base_ctx("A1", tmp_path)
    calls = ctx.calls()
    k = CS.FEATURES["K"].fn(ctx)
    assert len(k) == len(calls)
    for (s, p, _), (_, f, back, per) in zip(k, calls):
        assert s == pytest.approx(CS.C.report_start(f, back)) and p == pytest.approx(per / FPS)
    late = [m.tolist() for s, _, m in k if s >= 10.0]
    assert any(any(x) for x in late)
    for v in ("K_freeze", "K_hold"):
        assert [m.tolist() for s, _, m in CS.FEATURES[v].fn(ctx) if s >= 10.0] == late, v
    col = CS.signal_columns(ctx, "K", k)
    lk = [c["lock"] for c in CS.pl_cycles(ctx, "K")]
    assert col["locked_share"] == pytest.approx(float(np.mean(lk)))
    assert np.mean([c["lock"] for c in CS.pl_cycles(ctx, "K") if c["frame"] >= 10 * FPS]) >= 0.9   # A1 locks
    other = CS.signal_columns(ctx, "fold", CS.FEATURES["fold"].fn(ctx))
    assert other["locked_share"] is None and other["flips_per_min"] is None and other["flicker"] is not None


@harness
def test_item8_variants_are_period_whatifs(tmp_path):
    """fold_S1, fold_S1_exact, fold_vote: the same masks as period_whatif.variant_masks on its own what-if runs (its
    family series from its hook-off run; the study reads them from the base run's trace)."""
    import period_whatif as PW
    ctx, _ = base_ctx("A2", tmp_path / "study")
    ref = PW.whatif(EXE, ctx.pcm, tmp_path / "ref")
    for name in PW.VARIANTS:
        got, want = CS.FEATURES[f"fold_{name}"].fn(ctx), PW.variant_masks(ref[name].run)
        assert len(got) == len(want), name
        for (s, p, m), (s2, p2, m2) in zip(got, want):
            assert (s, p) == (s2, p2) and np.array_equal(m, m2), name
