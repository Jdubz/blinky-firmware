"""The kick evidence in the full harness (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.25):

  L3  the firmware against the reference (kick_evidence_xref.replay: the mirror's picker for the events, the reference
      on the traced band means) after every onFrame call, exact; the chip-side mutants must fail it
  L4  with the kick evidence off (--no-kick-evidence=1) every other output is byte-identical, the pattern-sequence and
      cycle-choice dumps included
  R3  its decisions are byte-identical with the pattern bias at 0.3 and at 0 on A1 with graded ghost hats (where the
      bias moves picks); a reference fed the picked onsets differs, so it would fail
  L2  per scenario, the decisions against the truth: A1 (kicks confirmed at -60, -50 and -40 dB), A12h and A12p
      (kicks confirmed, lone bass notes rejected, AUROC; bass notes under a hat reported), A12 (lone bass notes
      rejected), the kit (bass rejected, kick confirmed; snares, claps and the tom reported), the scale (A12h at -60
      and -40 dB, on the events decided at both), and the fields' ranges everywhere

Needs the host harness: TRACKER_HARNESS=build/tracker_harness.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

import kick_evidence_ref as R
import kick_evidence_xref as KX
import rhythm_xref as X
import synth as S

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
FPS = 62.5
SCENARIOS = [f"A{i}" for i in range(1, 14)] + ["A12h", "A12p", "kit"]
TOL = 1.5 / FPS          # an event's class: a truth onset within 1.5 frames, after the run's lag
_cache: dict = {}


def audio(name: str, level_db: float = S.DEVICE_LEVEL_DB):
    if name == "kit":
        tr = S.kit_track()
        return tr.render(level_db), tr.truth
    pcm, truth = S.scenario(name)
    if level_db != S.DEVICE_LEVEL_DB:   # the same audio at another level
        x = pcm.astype(float) * 10 ** ((level_db - S.DEVICE_LEVEL_DB) / 20)
        pcm = np.clip(np.round(x), -32768, 32767).astype("<i2")
    return pcm, truth


def runs(name, tmp_path_factory, level_db: float = S.DEVICE_LEVEL_DB):
    """(files on, files off, the four dumps (ps on, ps off, cc on, cc off), truth) for a scenario at a level."""
    key = (name, level_db)
    if key not in _cache:
        tmp = tmp_path_factory.mktemp(f"ke_{name}_{int(-level_db)}")
        pcm, truth = audio(name, level_db)
        p = tmp / "in.pcm"
        pcm.tofile(p)
        dumps = tuple(tmp / f for f in ("ps_on.csv", "ps_off.csv", "cc_on.csv", "cc_off.csv"))
        # Both runs with the kick gate off (plan 4.25, 2026-12-06): S3 and the cycle choice read the kick evidence
        # through the gate, so its L4 is "nothing else changes" with the gate's reading of it removed; the gate's own L4
        # is test_kick_gate_harness.py. The kick evidence's own outputs don't depend on the gate.
        on = X.harness(EXE, p, tmp / "on", [f"--ps-dump={dumps[0]}", f"--cc-dump={dumps[2]}", "--no-kick-gate=1"])
        off = None
        if level_db == S.DEVICE_LEVEL_DB:
            off = X.harness(EXE, p, tmp / "off", ["--no-kick-evidence=1", f"--ps-dump={dumps[1]}",
                                                   f"--cc-dump={dumps[3]}", "--no-kick-gate=1"])
        _cache[key] = (on, off, dumps, truth)
    return _cache[key]


def decisions(sig) -> list[tuple[int, int, int, int]]:
    """(event frame, P, n, kick) of every decided event, from the trace (the decided total steps)."""
    out, prev = [], 0
    for f in KX.ke_fields(sig):
        if f[0] > prev:
            out.append((f[3], f[4], f[5], f[6]))
        prev = f[0]
    return out


def classify(dec, truth) -> dict[str, list]:
    """Each decided event's class by the nearest truth onset within TOL after the run's lag (the median offset of the
    events nearest a kick): kick first, then the other classes in the truth."""
    t = np.array([d[0] for d in dec], float) / FPS
    kicks = np.asarray(truth.kicks, float)
    near = np.array([np.min(np.abs(kicks - x)) for x in t]) if len(kicks) else np.full(len(t), np.inf)
    off = np.array([x - kicks[np.argmin(np.abs(kicks - x))] for x in t[near < 0.05]]) if len(kicks) else []
    lag = float(np.median(off)) if len(off) else 0.0
    classes = {"kick": kicks, "hat": np.asarray(truth.hats, float), "snare": np.asarray(truth.snares, float)}
    classes.update({k: np.asarray(v, float) for k, v in truth.others.items()})
    out: dict[str, list] = {}
    for d, x in zip(dec, t - lag):
        hit = [c for c, ts in classes.items() if len(ts) and np.min(np.abs(ts - x)) <= TOL]
        out.setdefault("+".join(sorted(hit)) if hit else "none", []).append(d)
    return out


def share_kick(ds) -> float:
    return float(np.mean([d[3] for d in ds])) if ds else float("nan")


def auroc(pos, neg) -> float:
    a, b = np.asarray(pos, float), np.asarray(neg, float)
    gt = (a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean()
    return float(gt)


# --- L3, L4 ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", SCENARIOS)
def test_firmware_matches_the_reference(name, tmp_path_factory):
    on, _, _, _ = runs(name, tmp_path_factory)
    x = KX.replay(on["sig"])
    assert KX.failures(x) == [], KX.failures(x)


@pytest.mark.parametrize("name", SCENARIOS)
def test_kick_evidence_off_changes_nothing_else(name, tmp_path_factory):
    on, off, dumps, _ = runs(name, tmp_path_factory)
    r = KX.l4_check(on, off, ((dumps[0], dumps[1]), (dumps[2], dumps[3])))
    assert all(v for k, v in r.items() if k.endswith("_identical")) and r["evidence_off"], r


def test_kick_evidence_is_on(tmp_path_factory):
    """L3 and L4 aren't vacuous: events are decided on every scenario with kicks, and some are confirmed."""
    for name in ("A1", "A12h", "kit"):
        x = KX.replay(runs(name, tmp_path_factory)[0]["sig"])
        assert x["decided"] > 20 and 0 < x["confirmed"], (name, x)


@pytest.mark.parametrize("mutant", KX.CHIP_MUTANTS)
def test_chip_mutant_is_caught(mutant, tmp_path_factory, tmp_path):
    on, _, _, _ = runs("A12h", tmp_path_factory)
    assert KX.chip_mutant_failures(on["sig"], tmp_path, mutant)


# --- R3 --------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ghosts(tmp_path_factory):
    """A1 plus graded off-pattern ghost hats (test_rhythm_harness.ghosts' construction), where the bias moves picks."""
    tmp = tmp_path_factory.mktemp("ke_ghosts")
    tr = S.Track(60, seed=0)
    tr.bars(S.FOUR_FLOOR, 128, 0.0, 32)
    rng = np.random.default_rng(5)
    step = 60 / 128 / 4
    for b in range(32):
        for s in rng.choice([1, 3, 5, 7, 9, 11, 13, 15], 2, replace=False):
            tr.hit("H", b * 16 * step + s * step, float(10 ** rng.uniform(-1.5, 0.0)))
    p = tmp / "in.pcm"
    tr.render().tofile(p)
    base = X.harness(EXE, p, tmp / "base", ["--onset-pattern-bias=0.3"])
    bias0 = X.harness(EXE, p, tmp / "bias0", ["--onset-pattern-bias=0"])
    return base, bias0


def test_decisions_are_unbiased(ghosts):
    base, bias0 = ghosts
    assert X.r3_check(base, bias0)["bias_changed_onsets"]          # the comparison can see a difference
    r = KX.r3_check(base, bias0)
    assert r["kick_evidence_identical"], r


def test_r3_mutant_is_caught(ghosts):
    """Scoring the picked (biased) onsets instead of the un-biased kick events changes the decisions with the bias."""
    assert KX.r3_mutant_check(*ghosts)


# --- L2 --------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("level", [-60.0, -50.0, -40.0])
def test_a1_kicks_confirmed(level, tmp_path_factory):
    c = classify(decisions(runs("A1", tmp_path_factory, level)[0]["sig"]), audio("A1")[1])
    k = [d for cls, ds in c.items() if cls.startswith("kick") for d in ds]
    assert len(k) > 50 and share_kick(k) >= 0.95, {cls: (len(ds), share_kick(ds)) for cls, ds in c.items()}


def kick_and_bass(name, tmp_path_factory, level=S.DEVICE_LEVEL_DB):
    c = classify(decisions(runs(name, tmp_path_factory, level)[0]["sig"]), audio(name)[1])
    kick = [d for cls, ds in c.items() if "kick" in cls.split("+") for d in ds]
    bass = [d for cls, ds in c.items() if "bass" in cls.split("+") and "kick" not in cls.split("+") for d in ds]
    return c, kick, bass


@pytest.mark.parametrize("name", ["A12h", "A12p"])
def test_kicks_confirmed_bass_notes_rejected(name, tmp_path_factory):
    """Kicks (alone or on a bass note) confirmed; bass notes with nothing else on them rejected; P separates the two.
    Bass notes with a hat on them are reported, not asserted: the hat's onset splatters across the otherwise empty
    mid bands, a percussive column by the design's definition (plan 4.25, "What the tests found")."""
    c, kick, _ = kick_and_bass(name, tmp_path_factory)
    alone = c.get("bass", [])
    info = {cls: (len(ds), share_kick(ds)) for cls, ds in c.items()}
    print(f"{name} classes (n, confirmed share):", info)
    assert len(kick) > 50 and len(alone) > 25, info
    assert share_kick(kick) >= 0.95, info
    assert 1.0 - share_kick(alone) >= 0.90, info
    assert auroc([d[1] for d in kick], [d[1] for d in alone]) >= 0.95, info


def test_a12_bass_notes_alone_rejected(tmp_path_factory):
    """A12 as it is: bass notes with nothing else on them (steps 3 and 13) are rejected. Steps 6 and 10 carry the
    fixture's broadband hat (synth.hat, about 18 dB down at 875 Hz), which on A12's empty upper bands reads as a
    percussive column: reported, not asserted (plan 4.25)."""
    c, _, _ = kick_and_bass("A12", tmp_path_factory)
    alone = c.get("bass", [])
    assert len(alone) > 30 and 1.0 - share_kick(alone) >= 0.90, {cls: (len(ds), share_kick(ds)) for cls, ds in c.items()}


def test_kit_bass_rejected_kick_confirmed(tmp_path_factory):
    """The kit: kick events at the lone bass note (N) rejected, at the kick confirmed. Kick events at snares (B), claps
    (C), clap+snares (CS) and the tom (T, an abrupt sine onset that splatters broadband) are reported: percussive
    columns, expected confirmed (plan 4.25: the score tells percussive from harmonic, not kick from other drums)."""
    c = classify(decisions(runs("kit", tmp_path_factory)[0]["sig"]), audio("kit")[1])
    info = {cls: (len(ds), share_kick(ds)) for cls, ds in c.items()}
    print("kit classes (n, confirmed share):", info)
    assert len(c.get("N", [])) >= 8 and 1.0 - share_kick(c["N"]) >= 0.90, info
    assert len(c.get("kick", [])) >= 8 and share_kick(c["kick"]) >= 0.95, info


# The decisions' agreement with -50 dB required at each level: at -40 dB the levels are scale-free in fact; at -60 dB
# the int16 audio's rounding noise sits 10 dB closer under the synthetic kick's weak click (plan 4.25, "What the
# harness tests found", item 3), so a few decisions move: a floor that would catch a collapse, not a target.
SCALE_AGREE = {-40.0: 0.98, -60.0: 0.85}


def test_scale_a12h(tmp_path_factory):
    """A12h at -60 and -40 dB against -50 dB, on the kick and lone-bass-note events decided at all three levels
    (matched by frame; at least 50). The kick events themselves differ by level (the picker's delta is absolute), so
    only common events are compared. Events under a hat (the known limit) are reported."""
    dec = decisions(runs("A12h", tmp_path_factory)[0]["sig"])
    c = classify(dec, audio("A12h")[1])
    asserted = {d[0] for cls, ds in c.items() if "kick" in cls.split("+") or cls == "bass" for d in ds}
    base = {d[0]: d[3] for d in dec}
    got = {}
    for level in SCALE_AGREE:
        other = {d[0]: d[3] for d in decisions(runs("A12h", tmp_path_factory, level)[0]["sig"])}
        both = sorted(set(base) & set(other))
        mine = [f for f in both if f in asserted]
        agree_all = float(np.mean([base[f] == other[f] for f in both])) if both else 0.0
        agree = float(np.mean([base[f] == other[f] for f in mine])) if mine else 0.0
        print(f"A12h at {level} dB: {len(both)} common events of {len(base)} (agreement {agree_all:.3f}); "
              f"kick and lone bass {len(mine)} (agreement {agree:.3f})")
        got[level] = (len(mine), agree)
    assert all(n >= 50 and a >= SCALE_AGREE[lv] for lv, (n, a) in got.items()), got


@pytest.mark.parametrize("name", SCENARIOS)
def test_fields_in_range(name, tmp_path_factory):
    for f in KX.ke_fields(runs(name, tmp_path_factory)[0]["sig"]):
        dec, conf_n, ab, frame, p, n, kick, conf = f
        assert 0 <= conf_n <= dec and ab >= 0 and -R.CLAMP_Q8 * 2 <= p <= R.CLAMP_Q8 * 2 and 0 <= n <= 8
        assert kick in (0, 1) and (np.isnan(conf) if dec == 0 else 0.0 <= conf <= 1.0)
        assert (frame == -1) == (dec == 0)
