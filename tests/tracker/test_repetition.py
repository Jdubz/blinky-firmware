"""Tests for the repetition tracker reference (tests/tracker/repetition.py)."""

import math

import numpy as np
import pytest

import repetition as R


def mask(nb, idx):
    m = np.zeros(nb, bool)
    m[list(idx)] = True
    return m


def test_cycle_hits_nearest_bin_and_cycle_edges():
    nb = R.n_bins(0.5)  # 16 bins of ~31 ms
    m = R.cycle_hits(np.array([0.0, 0.124, 0.492]), 0.0, 0.5, nb)
    assert m[0] and m[4]
    assert m.sum() == 2   # 0.492 s is within half a bin of the next start: the next cycle's
    nxt = R.cycle_hits(np.array([0.492]), 0.5, 0.5, nb)
    assert nxt[0] and nxt.sum() == 1
    early = R.cycle_hits(np.array([-0.008]), 0.0, 0.5, nb)
    assert early[0]      # a kick just before this start is this cycle's bin 0


def test_repeating_pattern_is_predicted_and_a_change_is_not():
    nb = 16
    rep = R.Repetition(nb, 0.5, t_half_s=8.0)
    pat = mask(nb, [0, 8])
    reps = [rep.step(pat)["rep"] for _ in range(20)]
    assert reps[-1] > 0.8
    assert reps[-1] > reps[2]
    changed = rep.step(mask(nb, [4, 12]))["rep"]
    assert changed < 0


def test_missing_expected_hit_lowers_prediction():
    nb = 16
    full, part = R.Repetition(nb, 0.5, 8.0), R.Repetition(nb, 0.5, 8.0)
    pat = mask(nb, [0, 4, 8, 12])
    for _ in range(20):
        full.step(pat)
        part.step(pat)
    assert part.step(mask(nb, [0, 4, 8]))["rep"] < full.step(pat)["rep"]


def test_one_bin_tolerance():
    nb = 16
    a, b = R.Repetition(nb, 0.5, 8.0), R.Repetition(nb, 0.5, 8.0)
    for _ in range(20):
        a.step(mask(nb, [0, 8]))
        b.step(mask(nb, [0, 8]))
    on, off = a.step(mask(nb, [0, 8]))["rep"], b.step(mask(nb, [0, 9]))["rep"]
    assert off > 0.5 and abs(on - off) < 0.35


def test_counts_are_capped_by_forgetting():
    nb, cyc, th = 16, 0.5, 4.0
    rep = R.Repetition(nb, cyc, th)
    for _ in range(500):
        rep.step(mask(nb, [0]))
    cap = 1.0 / (1.0 - 0.5 ** (cyc / th))
    assert (rep.alpha + rep.beta).max() <= cap + 1e-6
    p = (rep.alpha + R.PRIOR) / (rep.alpha + rep.beta + 2 * R.PRIOR)
    assert p.max() < 1.0 and p.min() > 0.0


def test_breakdown_freezes_then_pattern_returns_predicted():
    nb = 16
    rep = R.Repetition(nb, 0.5, 4.0)
    pat = mask(nb, [0, 8])
    for _ in range(20):
        rep.step(pat)
    before = rep.alpha.copy()
    outs = [rep.step(np.zeros(nb, bool)) for _ in range(16)]  # 8 s of silence
    assert not any(o["frozen"] for o in outs[:3]) and all(o["frozen"] for o in outs[3:])
    assert np.allclose(rep.alpha, before * rep.lam ** 3)  # only the cycles before the 2 s mark decayed
    assert rep.step(pat)["rep"] > 0.7


def test_novelty_fires_on_a_sustained_change_and_partially_resets():
    nb = 16
    rep = R.Repetition(nb, 0.5, 8.0)
    for _ in range(30):
        rep.step(mask(nb, [0, 8]))
    fired = [rep.step(mask(nb, [3, 11]))["novelty"] for _ in range(4)]
    assert any(fired)


def test_no_forgetting_option():
    rep = R.Repetition(16, 0.5, None)
    assert rep.lam == 1.0
    for _ in range(5):
        rep.step(mask(16, [0]))
    assert math.isclose(rep.alpha[0], 5.0)


# --- section memory (plan 4.7, revised after phase 0) ----------------------------------------------------


def test_count_ceiling_keeps_p_and_bounds_counts():
    """10,000 cycles: no count above the ceiling. Halving keeps each bin's count ratio alpha / (alpha + beta) exactly;
    p, the posterior mean with the Jeffreys prior, (alpha + 0.5) / (alpha + beta + 1), moves by the prior's doubled
    weight: at most 0.5 / (n + 1) with n >= COUNT_CEIL / 2 after a halving, about 5e-3. So "p equal to the unbounded p
    within 1e-6" (the plan's first wording) can't hold for any ceiling; the ratio is what the ceiling preserves."""
    nb = 16
    rep = R.Repetition(nb, 0.5, None)
    free = R.Repetition(nb, 0.5, None)
    pat = mask(nb, [0, 4, 8, 12])
    halved = 0
    orig = R.COUNT_CEIL
    for i in range(10000):
        before = (rep.alpha + rep.beta).copy()
        rep.step(pat)
        if (rep.alpha + rep.beta).max() < before.max():
            halved += 1
        R.COUNT_CEIL = float("inf")
        try:
            free.step(pat)
        finally:
            R.COUNT_CEIL = orig
    assert halved > 0
    n = rep.alpha + rep.beta
    assert n.max() <= R.COUNT_CEIL + 1
    ratio, free_ratio = rep.alpha / n, free.alpha / (free.alpha + free.beta)
    assert np.allclose(ratio, free_ratio, atol=1e-12, rtol=0)            # 1 at the hit bins, 0 elsewhere
    bound = R.PRIOR / (R.COUNT_CEIL / 2 + 1)
    assert np.abs(rep.p() - free.p()).max() <= bound + 1e-12
    assert rep.p()[0] == pytest.approx(free.p()[0], abs=5e-3) and rep.p()[1] < 0.01


def test_count_ceiling_keeps_a_mixed_bins_ratio():
    """A bin hit in 3 of every 4 cycles: halving keeps its ratio, so it stays within one cycle's evidence of 0.75."""
    nb = 16
    rep = R.Repetition(nb, 0.5, None)
    for i in range(4000):
        rep.step(mask(nb, [0] if i % 4 else [8]))      # bin 0 hit 3 cycles in 4 (bin 8 keeps the cycle scored)
        n = rep.alpha[0] + rep.beta[0]
        assert n <= R.COUNT_CEIL + 1
    assert rep.alpha[0] / (rep.alpha[0] + rep.beta[0]) == pytest.approx(0.75, abs=2.0 / (R.COUNT_CEIL / 2))


def test_alternate_empty_cycles_count_as_misses():
    """Kicks on every other beat, on a beat cycle: the empty cycles are misses (0.5 s is no breakdown), so bin 0's p
    settles near 0.5. A tracker that froze on each empty cycle would push it toward 1 (plan 3.3's named mutant)."""
    nb = 16
    rep = R.Repetition(nb, 0.5, None, tol=0)
    for i in range(200):
        rep.step(mask(nb, [0]) if i % 2 == 0 else np.zeros(nb, bool))
    assert rep.p()[0] == pytest.approx(0.5, abs=0.05)


def test_mutant_per_cycle_freeze_fails(monkeypatch):
    monkeypatch.setattr(R, "FREEZE_S", 1e-9)       # freezes on any empty cycle
    with pytest.raises(AssertionError):
        test_alternate_empty_cycles_count_as_misses()


def test_mutant_without_the_scoring_tolerance_fails(monkeypatch):
    """The +-1-bin tolerance in score() removed (the hit must sit in the very bin): test_one_bin_tolerance fails."""
    real = R.score
    monkeypatch.setattr(R, "score", lambda a, b, h, tol=1: real(a, b, h, 0))
    with pytest.raises(AssertionError):
        test_one_bin_tolerance()


def test_silence_beyond_30s_resets_and_shorter_freezes():
    nb = 16
    rep = R.Repetition(nb, 0.5, None)
    for _ in range(20):
        rep.step(mask(nb, [0, 8]))
    for _ in range(40):                 # 20 s of silence: frozen, kept
        rep.step(np.zeros(nb, bool))
    assert rep.alpha.sum() > 0
    outs = [rep.step(np.zeros(nb, bool)) for _ in range(30)]  # past 30 s in all
    assert any(o["reset"] for o in outs) and rep.alpha.sum() == 0


def test_remap_beat_to_bar_predicts_like_a_bar_tracker():
    beat, bar = 0.5, 2.0
    nb_beat, nb_bar = R.n_bins(beat), R.n_bins(bar)
    b = R.Repetition(nb_beat, beat, None)
    w = R.Repetition(nb_bar, bar, None)
    for _ in range(32):
        b.step(mask(nb_beat, [0]))
    quarters = [int(x) for x in np.round(nb_bar * np.arange(4) / 4)]  # where real quarter-bar hits land
    for _ in range(8):
        w.step(mask(nb_bar, quarters))
    assert b.remap(bar) == "remap"
    nxt = mask(nb_bar, quarters)
    assert b.step(nxt)["rep"] == pytest.approx(w.step(nxt)["rep"], abs=0.1)


def test_remap_bar_to_beat_averages():
    bar = 2.0
    nb_bar = R.n_bins(bar)
    w = R.Repetition(nb_bar, bar, None)
    for _ in range(16):
        w.step(mask(nb_bar, [0, int(np.round(nb_bar / 2))]))   # kicks on 1 and 3: every second beat
    assert w.remap(0.5) == "remap"
    assert w.p()[0] == pytest.approx(0.5, abs=0.05)


@pytest.mark.parametrize("cls", [R.Repetition, R.Q8Repetition])
def test_remap_to_a_shorter_cycle_keeps_the_ceiling(cls):
    """2 s -> 0.5 s sums four bins: at 180 a bin that is 720. The remap halves a summed bin until it is under
    COUNT_CEIL, p unchanged (as RhythmSignals does), in the float reference as in the Q8 one: one halving at the next
    step would leave it at 360."""
    nb = R.n_bins(2.0)
    rep = cls(nb, 2.0, None)
    rep.alpha, rep.beta = np.full(nb, 90.0), np.full(nb, 90.0)
    p0 = rep.p().copy()
    assert rep.remap(0.5) == "remap"
    n = rep.alpha + rep.beta
    assert n.max() <= R.COUNT_CEIL and np.allclose(n, 180.0)       # 720 -> 360 -> 180
    assert np.allclose(rep.p(), p0[: rep.nb])


def test_cross_family_change_resets():
    rep = R.Repetition(16, 0.5, None)
    for _ in range(20):
        rep.step(mask(16, [0]))
    assert rep.remap(0.75) == "reset" and rep.alpha.sum() == 0


def lock_drift(sw_after: int):
    """A beat memory set against S1's lock at 30 frames (switch count 0), then the lock drifts with its decisions: the
    cycle at 29.4 on a lock at 29.4 (same switch count), then 30.6 on a lock at 30.6 with switch count sw_after (4.1% off
    the 29.4 that the remap recorded). Returns the two remaps and the counts left."""
    fps = 62.5
    rep = R.Repetition(16, 30 / fps, None)
    for _ in range(20):
        rep.step(mask(16, [0]))
    rep.follow_lock(R.Lock(30.0, 0) / fps)
    a = rep.remap(29.4 / fps, lock_s=R.Lock(29.4, 0) / fps)
    b = rep.remap(30.6 / fps, lock_s=R.Lock(30.6, sw_after) / fps)
    return a, b, float(rep.alpha.sum())


def test_s3_keeps_its_counts_while_s1_keeps_its_lock():
    """S3's same lock is S1's (no switch since), not a value within 4% of the one recorded (2026-12-08): S1's lock follows
    its in-family decisions, so its value drifts with no lock change, and the record moved with every remap. Without a
    switch the drift keeps the counts; after one (a lock change) the cycle is compared with S3's own, 30.6 against
    29.4 is 4.1% off, and the counts reset. A plain value (no identity) keeps the value rule. Reggaeton-fuego-lento's
    breakdown reset its counts so (19.58 recorded, then 20.38 frames with no switch; plan 4.7)."""
    assert lock_drift(0) == ("same", "same", 20.0)
    a, b, n = lock_drift(1)
    assert (a, b, n) == ("same", "reset", 0.0)
    fps = 62.5
    rep = R.Repetition(16, 30 / fps, None)
    rep.follow_lock(30.0 / fps)
    rep.remap(29.4 / fps, lock_s=29.4 / fps)
    assert rep.remap(30.6 / fps, lock_s=30.6 / fps) == "reset"


def test_mutant_same_lock_by_value_fails(monkeypatch):
    """The rule until 2026-12-08: the same lock is a value within the tolerance of the one recorded."""
    monkeypatch.setattr(R, "SAME_LOCK_BY_ID", False)
    with pytest.raises(AssertionError):
        test_s3_keeps_its_counts_while_s1_keeps_its_lock()


def test_a_fill_lowers_one_bar_without_reset():
    nb = 64
    rep = R.Repetition(nb, 2.0, None)
    groove = mask(nb, [0, 16, 32, 48])
    reps = []
    for i in range(64):
        o = rep.step(mask(nb, [0, 8, 24, 40, 44, 56, 60]) if i % 8 == 7 else groove)
        reps.append(o)
    fills = [o["rep"] for i, o in enumerate(reps) if i % 8 == 7 and i > 16]
    grooves = [o["rep"] for i, o in enumerate(reps) if i % 8 == 0 and i > 16]
    assert max(fills) < min(grooves)
    assert not any(o["novelty"] or o["reset"] for o in reps)


def test_one_bin_jitter_snaps_to_the_established_bin():
    """Plan 4g exposed it: a kick near a bin edge alternates between neighbours; it must not split into two ~50%
    bins."""
    nb = 16
    rep = R.Repetition(nb, 0.5, None)
    for _ in range(10):
        rep.step(mask(nb, [4]))
    reps = [rep.step(mask(nb, [4] if i % 2 else [5]))["rep"] for i in range(30)]
    assert rep.p()[4] > 0.9 and rep.p()[5] < 0.1
    assert np.mean(reps[10:]) > 0.85


def test_a_pattern_moved_two_bins_migrates():
    nb = 16
    rep = R.Repetition(nb, 0.5, None)
    for _ in range(10):
        rep.step(mask(nb, [4]))
    for _ in range(30):
        rep.step(mask(nb, [6]))
    assert rep.p()[6] > 0.5


def test_mutant_without_snap_splits_the_bin():
    nb = 16
    orig = R.snap
    R.snap = lambda hits, p: hits
    try:
        rep = R.Repetition(nb, 0.5, None)
        for _ in range(10):
            rep.step(mask(nb, [4]))
        for i in range(30):
            rep.step(mask(nb, [4] if i % 2 else [5]))
        assert rep.p()[5] > 0.3   # without snapping the hit splits: the jitter test above catches it
    finally:
        R.snap = orig


def phase0_means(ceil: float) -> dict:
    """Phase 0's no-forgetting mean repPred per class over the complete reviews, with the count ceiling at `ceil`
    (skips without corpus main: the reviews and blinky_scoring.adtof_refine)."""
    RL = pytest.importorskip("repetition_labels_study", reason="corpus pin predates blinky_scoring.adtof_refine",
                             exc_type=ImportError)
    from blinky_scoring import adtof_refine as AR
    from blinky_scoring.drum_scoring import load_drum_labels
    try:
        stems = RL.reviewed()
    except SystemExit:
        pytest.skip("no complete human reviews in this corpus checkout")
    orig = R.COUNT_CEIL
    R.COUNT_CEIL = ceil
    try:
        per = {"kick": [], "snare": []}
        for stem in stems:
            lab = load_drum_labels(RL.CORPUS / "drums_human" / f"{stem}.drums.json",
                                   RL.CORPUS / f"{stem}.onsets_consensus.json")
            k, s = np.asarray(lab.kicks, float), np.asarray(lab.snares, float)
            end = float(max(k.max() if len(k) else 0, s.max() if len(s) else 0)) + 1.0
            g = AR.track_grid(k, s, end)
            for cls, times in (("kick", k), ("snare", s)):
                if len(times) >= 8:
                    r = RL.run_class(times, g["origin_s"], 4 * g["beat_s"], end, None)
                    if r["rep_mean"] is not None:
                        per[cls].append(r["rep_mean"])
    finally:
        R.COUNT_CEIL = orig
    return {c: float(np.mean(v)) for c, v in per.items()}


@pytest.mark.parametrize("ceil,must_pass", [(R.COUNT_CEIL, True), (20.0, False)], ids=["design", "mutant_ceiling_20"])
def test_phase0_build_up_reproduces_no_forgetting(ceil, must_pass):
    """Plan 4.7 L1 regression, on the owner's labels (corpus main): phase 0's no-forgetting run with the
    section-memory design's count ceiling gives the same mean repPred per class as without a ceiling, within 0.01: the
    check that "build up" is "no forgetting" on this music. At one count per bar the ceiling's 200 is reached only
    after 200 bars, longer than most reviewed tracks, so the two are nearly identical; a ceiling of 20 (the mutant)
    is not (kick 0.711 vs 0.758 on 15 reviews, 2026-12-04)."""
    free, capped = phase0_means(float("inf")), phase0_means(ceil)
    close = all(abs(capped[c] - free[c]) <= 0.01 for c in ("kick", "snare"))
    assert close == must_pass, (capped, free)


# --- a cycle cut short by the next start (plan 4.7, 2026-12-08, a code review) ------------------------------------


def cut_cycle():
    """16 bins of 0.5 s / 16; 20 cycles with a kick at bin 0 and one at bin 12, then a cycle the next start cuts at
    11.6 bins (a forward phase correction), with a kick at bin 0, one at 10.8 bins (collected: before 11.6 - 1/2 bins;
    its bin is 11) and one at 12.2 bins (after the next start less half a bin: the next cycle's). Heard: bins 0-11
    (b < 11.6). Returns (heard, the hit mask, each bin's alpha + beta change, alpha's, repPred and the repPred of the
    same hits over the heard bins by hand)."""
    nb, T = 16, 0.5
    w = T / nb
    rep = R.Repetition(nb, T, None)
    for _ in range(20):
        rep.step(mask(nb, [0, 12]))
    span = 11.6 * w
    nh = R.heard_bins(span, T, nb)
    hits = R.cycle_hits(np.array([0.0, 10.8 * w, 12.2 * w]), 0.0, T, nb, span, nh)
    a, b, p = rep.alpha.copy(), rep.beta.copy(), rep.p()
    r = (a.sum() + 0.5) / (a.sum() + b.sum() + 1)
    # hits at 0 and 11 (10.8 rounds to 11); the hit at 11 scores against max p over 10-12, so 12's p; misses: heard
    # bins not within a bin of a hit (2-9)
    ic = -np.log2(max(p[15], p[0], p[1])) - np.log2(max(p[10], p[11], p[12])) - np.log2(1 - p[2:10]).sum()
    ic0 = -2 * np.log2(r) - 8 * np.log2(1 - r)
    o = rep.step(hits, None, nh)
    return nh, np.flatnonzero(hits).tolist(), (rep.alpha + rep.beta - a - b).tolist(), (rep.alpha - a).tolist(), \
        o["rep"], 1 - ic / ic0


def test_a_cycle_cut_short_learns_only_its_heard_bins():
    nh, hits, dn, da, rep, want = cut_cycle()
    assert nh == 12 and hits == [0, 11]
    # the hit at 11 doesn't snap into bin 12, which expects it more but lies after the next start
    assert dn == [1.0] * 12 + [0.0] * 4 and da == [1.0] + [0.0] * 10 + [1.0] + [0.0] * 4
    assert abs(rep - want) < 1e-12


def test_heard_bins_known_answers():
    assert R.heard_bins(0.5, 0.5, 16) == 16 and R.heard_bins(0.6, 0.5, 16) == 16
    assert R.heard_bins(15.5 * 0.5 / 16, 0.5, 16) == 16    # under a bin short: every bin centred before the next start
    assert R.heard_bins(11.6 * 0.5 / 16, 0.5, 16) == 12
    assert R.heard_bins(0.0, 0.5, 16) == 0


def test_mutant_whole_window_fails(monkeypatch):
    monkeypatch.setattr(R, "HEARD_ONLY", False)
    with pytest.raises(AssertionError):
        test_a_cycle_cut_short_learns_only_its_heard_bins()


def test_mutant_snap_past_the_next_start_fails(monkeypatch):
    orig = R.snap
    monkeypatch.setattr(R, "snap", lambda hits, p, nh=None: orig(hits, p))
    with pytest.raises(AssertionError):
        test_a_cycle_cut_short_learns_only_its_heard_bins()
