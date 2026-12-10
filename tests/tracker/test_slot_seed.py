"""L0 and L1 for 4b's slot cache (plan phase 4 step 4b, "Slot-cache seeding"): the mirror's SlotSeed
(rhythm_signals_ref) against its reference (slot_seed_ref) and known answers, each rule with a must-fail mutant. No
harness (test_slot_seed_harness.py is L2 and L4)."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pytest

import rhythm_signals_ref as RS
import slot_seed_ref as R

ROOT = Path(__file__).resolve().parents[2]
H = (ROOT / "blinky-things" / "audio" / "AudioTracker.h").read_text()
CPP = (ROOT / "blinky-things" / "audio" / "AudioTracker.cpp").read_text()

A = [1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0, 0, 0, 0]          # a pattern at the cycle start (16 bins here)
B = [0, 0, 1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0, 0]          # orthogonal to A
PA = [0.9 if x else 0.1 for x in A]                                    # S3's posterior on A, on B
PB = [0.9 if x else 0.1 for x in B]


# --- L0: the constants and helpers are the chip's -------------------------------------------------------------------


def test_constants_are_the_chips():
    def h(name):
        return float(re.search(rf"{name}\s*=\s*([0-9.]+)f", H).group(1))
    assert RS.SLOT_SWITCH == np.float32(h("slotSwitchThreshold")) and R.SWITCH == h("slotSwitchThreshold")
    assert RS.SLOT_NEW == np.float32(h("slotNewThreshold")) and R.NEW == h("slotNewThreshold")
    assert RS.SLOT_RATE == np.float32(h("slotUpdateRate")) and R.RATE == h("slotUpdateRate")
    assert RS.SLOT_COUNT == R.COUNT == int(re.search(r"SLOT_COUNT = (\d+)", H).group(1))
    assert RS.SLOT_BINS == R.BINS == int(re.search(r"SLOT_BINS = (\d+)", H).group(1))
    qx = re.search(r"QX\[4\] = \{([^}]*)\}", CPP).group(1).split(",")
    assert RS.SLOT_Q_SAVE == np.float32(float(qx[2].strip().rstrip("f"))) and R.Q_SAVE == float(qx[2].strip().rstrip("f"))
    assert RS.SLOT_N0 == R.N0 == 2


def test_resample_and_cosine_known_answers():
    src = [0.0, 1.0, 2.0, 3.0]
    assert [float(x) for x in RS.resample(src, 8)] == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 1.5]   # wraps to bin 0
    assert R.digest(src, 8) == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 1.5]
    assert float(RS.cosine(A, A)) == pytest.approx(1.0) and float(RS.cosine(A, B)) == 0.0
    assert float(RS.cosine([0] * 4, [1] * 4)) == 0.0 and R.cos([0] * 4, [1] * 4) == 0.0
    assert float(RS.cosine([1, 1, 0, 0], [1, 0, 0, 0])) == pytest.approx(1 / math.sqrt(2))


# --- the mirror driven directly ---------------------------------------------------------------------------------------


def s3(rs, post, cycles=4, nb=None):
    """S3 active on `post`'s bins with `cycles` whole cycles of counts at that posterior's peaks."""
    nb = nb or len(post)
    rs.s3_active, rs.nb = True, nb
    rs.alpha, rs.beta = [0] * RS.MAX_BINS, [0] * RS.MAX_BINS
    for i in range(nb):
        hit = post[i % len(post)] > 0.5
        rs.alpha[i] = cycles * 256 if hit else 0
        rs.beta[i] = 0 if hit else cycles * 256


def check(rs, pattern, q=0.8, frame=0):
    rs.last_pattern = [np.float32(x) for x in pattern]
    rs.trust = np.float32(q)
    rs.slot_seed.check(rs, frame)
    return rs.slot_seed.log[-1]


def new_rs(mode="replace"):
    rs = RS.RhythmSignals()
    rs.enable_slots(mode)
    return rs


def test_a_b_a_recalls_a_and_seeds_its_posterior():
    rs = new_rs()
    s3(rs, PA)
    assert check(rs, A)["action"] == "new"
    assert check(rs, A)["action"] == "reinforce"
    s3(rs, PB)
    assert check(rs, B)["action"] == "new"
    post_a = list(rs.slot_seed.slots[0].post)
    e = check(rs, A)
    assert e["action"] == "recall" and e["best"] == 0 and e["seeded"]
    want = [int(round(float(p) * 512)) for p in post_a]
    assert rs.alpha[:16] == want and [a + b for a, b in zip(rs.alpha[:16], rs.beta[:16])] == [512] * 16
    # the 1x now reads A's peaks
    import repetition as REP
    assert list(np.flatnonzero(REP.read(np.array(rs.alpha[:16]) / 256, np.array(rs.beta[:16]) / 256))) == [0, 4, 8, 12]


def test_the_same_slot_seeds_only_after_s3_was_weakened():
    rs = new_rs()
    s3(rs, PA)
    check(rs, A)
    s3(rs, PB, cycles=1)                    # S3 holds something else, but wasn't reset: no seed
    assert not check(rs, A)["seeded"]
    s3(rs, [0.5] * 16, cycles=0)
    rs.s3_weakened = True                   # reset (or a novelty quarter) since the last check
    e = check(rs, A, q=0.1)                 # Q under the save gate: the seed doesn't need it
    assert e["seeded"] and e["action"] == "recall" and rs.alpha[0] > 256 and rs.s3_weakened is False


def test_the_save_gate_is_q():
    rs = new_rs()
    s3(rs, PA)
    assert check(rs, A, q=0.46)["action"] == "none" and all(s is None for s in rs.slot_seed.slots)
    assert check(rs, A, q=float("nan"))["action"] == "none"
    assert check(rs, A, q=0.462)["action"] == "new"


def test_a_lock_change_clears_the_slots():
    rs = new_rs()
    s3(rs, PA)
    check(rs, A)
    s3(rs, PB)
    check(rs, B)
    rs.switches += 1
    e = check(rs, A)
    assert e.get("cleared") and e["action"] == "new" and not e["seeded"]
    assert sum(s is not None for s in rs.slot_seed.slots) == 1


def test_a_weak_s3_saves_no_posterior_and_a_seed_isnt_saved_back():
    rs = new_rs()
    s3(rs, PA, cycles=1)                    # under N0 cycles per bin: the key only
    check(rs, A)
    assert rs.slot_seed.slots[0].nb == 0
    s3(rs, PA, cycles=3)
    check(rs, A)
    assert rs.slot_seed.slots[0].nb == 16
    saved = list(rs.slot_seed.slots[0].post)
    s3(rs, [0.5] * 16, cycles=0)
    rs.s3_weakened = True
    e = check(rs, A)
    assert e["seeded"] and e["action"] == "reinforce" and rs.slot_seed.slots[0].post == saved


def test_bin_counts_tile_average_or_refuse():
    rs = new_rs()
    s3(rs, PA)
    check(rs, A)
    s3(rs, PB)
    check(rs, B)
    s3(rs, PB * 2, nb=32)                   # S3 at twice the bins: A's posterior tiled
    assert check(rs, A)["seeded"]
    assert [rs.alpha[i] for i in (0, 4, 16, 20)] == [rs.alpha[0]] * 4 and rs.alpha[0] > 400
    check(rs, B)
    s3(rs, [0.5] * 24, nb=24)               # 24 bins against 16: no seed
    e = check(rs, A)
    assert e["seeded"] is False and e["action"] == "recall"
    assert R.onto([1, 2, 3, 4], 2) == [2.0, 3.0] and R.onto([1, 2], 8) == [1, 2] * 4 and R.onto([1, 2, 3], 4) is None


def test_add_mode_adds_and_halves_at_the_ceiling():
    rs = new_rs("add")
    s3(rs, PA)
    check(rs, A)
    s3(rs, PB)
    check(rs, B)
    s3(rs, PB, cycles=199)
    before = rs.alpha[:16], rs.beta[:16]
    assert check(rs, A)["seeded"]
    a, b = R.seed_counts(before[0], before[1], rs.slot_seed.slots[0].post, "add")
    assert rs.alpha[:16] == a and rs.beta[:16] == b and max(x + y for x, y in zip(a, b)) <= R.CEIL


def test_off_by_default_and_the_replay_is_unchanged():
    rs = RS.RhythmSignals()
    assert rs.slot_seed is None
    with pytest.raises(ValueError):
        rs.enable_slots("boost")


# --- the mirror against the reference --------------------------------------------------------------------------------


def random_run(seed, n=400, mode="replace"):
    """The mirror on a random sequence of checks (patterns from 3 sections plus noise, Q, rare S1 switches, S3 resets
    and bin counts), and the reference stepped on the mirror's logged inputs."""
    rng = np.random.default_rng(seed)
    secs = [A, B, [1.0 if i in (0, 6, 10) else 0.0 for i in range(16)]]
    posts = [PA, PB, [0.9 if i in (0, 6, 10) else 0.1 for i in range(16)]]
    rs = new_rs(mode)
    k = 0
    for i in range(n):
        if rng.random() < 0.08:
            k = int(rng.integers(3))
        if rng.random() < 0.01:
            rs.switches += 1
        nb = int(rng.choice([16, 16, 16, 32, 8, 24]))
        if rng.random() < 0.05:
            s3(rs, [0.5] * nb, cycles=0, nb=nb)
            rs.s3_weakened = True
        else:
            s3(rs, [posts[k][j % 16] for j in range(nb)], cycles=int(rng.integers(0, 6)), nb=nb)
        if rng.random() < 0.03:
            rs.s3_active = False
        pat = [x + float(rng.random()) * 0.3 for x in secs[k]]
        check(rs, pat, q=float(rng.random()), frame=i)
    return rs.slot_seed.log


def compare(log, mode="replace", ref=R):
    c = ref.Cache(mode)
    bad = 0
    for e in log:
        post = None if e["s3"] is None else [float(x) for x in e["s3"]]
        o = c.step([float(x) for x in e["pattern"]], e["q"], e["switches"], e["weakened"], post, e["mean_count"])
        seeded = bool(e["seeded"])
        same = o["action"] == e["action"] and o["best"] == e["best"] and (o["seed_post"] is not None) == seeded
        if same and seeded:
            a, b = ref.seed_counts(e["counts"][0], e["counts"][1], o["seed_post"], mode)
            same = (max(abs(x - y) for x, y in zip(a, e["after"][0])) <= 1
                    and max(abs(x - y) for x, y in zip(b, e["after"][1])) <= 1)
        bad += int(not same)
    return bad


@pytest.mark.parametrize("mode", ["replace", "add"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_mirror_equals_reference_decision_for_decision(mode, seed):
    log = random_run(seed, mode=mode)
    acts = {a: sum(e["action"] == a for e in log) for a in ("new", "reinforce", "recall", "none")}
    n_seed = sum(bool(e["seeded"]) for e in log)
    print(f"\nseed {seed} {mode}: {acts}, {n_seed} seeds, {sum(bool(e.get('cleared')) for e in log)} clears")
    assert acts["recall"] > 5 and n_seed > 5 and acts["new"] > 3 and acts["reinforce"] > 20
    assert compare(log, mode) == 0


@pytest.mark.parametrize("mutant", ["switch_0.95", "no_lock_reset", "seed_on_every_match", "no_q_gate"])
def test_reference_mutants_disagree_with_the_mirror(mutant, monkeypatch):
    log = random_run(0)
    if mutant == "switch_0.95":
        monkeypatch.setattr(R, "SWITCH", 0.95)
    elif mutant == "no_lock_reset":
        orig = R.Cache.step
        monkeypatch.setattr(R.Cache, "step", lambda self, p, q, sw, w, post, mc: orig(self, p, q, 0, w, post, mc))
    elif mutant == "seed_on_every_match":
        orig = R.Cache.step
        monkeypatch.setattr(R.Cache, "step", lambda self, p, q, sw, w, post, mc: orig(self, p, q, sw, True, post, mc))
    else:
        monkeypatch.setattr(R, "Q_SAVE", -1.0)
    assert compare(log) > 0


# --- the study's rows and report on made-up tracks (no harness) ------------------------------------------------------


def _row(name, d):
    import slot_seed_study as SS
    pair = (0.5 + d, 0.5)
    brk = {"t": 40.0, "windows": 12, **{p: {"PL15_f": pair, "PL15_u": pair, "tau": (1.0 - d, 1.0), "hit": (True, False),
                                            "seeds_in": 1} for p in SS.VARIANTS}}
    whole = {p: {**{f"PL_{r}_h{h}": pair for r in "fu" for h in (1, 2, 4)}, "PL15_f": pair, "PL15_u": pair,
                 "lock_share": (0.6, 0.5)} for p in SS.VARIANTS}
    return {"track": name, "cycle_calls": 100, "breaks": [brk, {**brk, "t": 80.0}], "whole": whole,
            "after_seed": {p: {"windows": 5, "PL_f": pair, "PL_u": pair} for p in SS.VARIANTS},
            "actions": {p: {"new": 1, "seeded": 1} for p in SS.VARIANTS}}


def test_study_primary_reads_breaks_and_the_report_renders():
    import slot_seed_study as SS
    rows = [_row(f"t{i}", 0.05 + 0.01 * i) for i in range(6)]
    pr = SS.primary(rows)
    for p in SS.VARIANTS:
        assert pr[p]["PL15_f"]["n"] == 12 and pr[p]["PL15_f"]["mean"] > 0 and pr[p]["reading"].startswith("gain")
        assert pr[p]["tau"]["mean"] < 0 and pr[p]["tau_reading"] == "faster"
    text = SS.report(rows)
    assert "PRIMARY" in text and "t5" in text and "12 breaks on 6 tracks" in text
    assert SS.after_mask([10.0, 11.0, 20.0, 22.0], [10.0]).tolist() == [True, True, True, False]
