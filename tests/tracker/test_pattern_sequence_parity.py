"""L3 for the pattern-sequence table (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.18): the chip's PatternSequence.h,
driven directly (tracker_harness --ps-driver), against the reference (pattern_sequence_ref.TableRef: M1's
BarSequence with S3's rules) on the same cycles; and, on the owner's complete reviews, the chip's table against M1's
PS itself (ceiling_study.ps_predictions) on the labels at the human bar, so "the chip's table" and "M1's PS" in the
L5 comparison are the same model.

Integers (the pattern each cycle joins, the patterns stored, the chain) must be identical; probabilities within
1e-5 (float32 against float64) while the Q8 counts are exact, within rhythm_xref.Q8_TOL after.

Needs the host harness: TRACKER_HARNESS=build/tracker_harness.
"""

from __future__ import annotations

import math
import os
import subprocess

import numpy as np
import pytest

import pattern_sequence_ref as R
import repetition as REP
import rhythm_xref as X

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
P_TOL = 1e-5
SCORE_TOL = 1e-4


def cycle_s(nb: int) -> float:
    """A cycle length whose S3 bin count is nb (n_bins rounds the cycle over 4 bins of 32 ms up)."""
    s = (nb - 0.5) * REP.BIN_S
    assert REP.n_bins(s) == nb
    return s


def bits(m: np.ndarray) -> str:
    return "".join("1" if x else "0" for x in m)


def run_driver(cmds: list[str]) -> list[str]:
    r = subprocess.run([EXE, "--ps-driver"], input="\n".join(cmds) + "\n", capture_output=True, text=True, check=True)
    out = r.stdout.splitlines()
    assert len(out) == len(cmds), (len(out), len(cmds), r.stderr[-500:])
    return out


def exact(t: R.TableRef) -> bool:
    """Every count a multiple of 1/256 (the chip's Q8 is then exact: it truncates only where the reference's halving
    leaves a finer fraction). rtol 0: allclose's default relative tolerance hid half a Q8 step on counts near 200.
    The callers keep it sticky until a reset: once the chip has truncated, its halvings can fall a cycle apart from the
    reference's, and the reference can come back to a multiple of 1/256 while the two still differ."""
    def q8(x):
        x = np.asarray(x, float) * 256
        return bool(np.all(np.abs(x - np.round(x)) < 1e-6))
    return all(q8(a) and q8(b) for a, b in zip(t.bs.alpha, t.bs.beta)) and q8(t.bs.table)


class Stream:
    """Builds a command stream and the reference's expected answer to each command, side by side."""

    def __init__(self, nb: int):
        self.nb = nb
        self.t = R.TableRef(nb, cycle_s(nb))
        self.cmds: list[str] = []
        self.want: list = []        # per command: None ("ok"), ("pred", array|None, exact), ("score", x), ("learn", tuple)
        self.diverged = False       # the chip's Q8 has truncated since the last reset: sticky (see exact)
        self.cmds.append(f"R {nb}")
        self.want.append(None)

    def reset(self, nb: int) -> None:
        self.nb = nb
        self.diverged = False
        self.t.reset(nb, self.t.bs.bar_s)   # a remap can leave a bin count n_bins doesn't give (88 / 4 = 22)
        self.cmds.append(f"R {nb}")
        self.want.append(None)

    def remap(self, k: int, longer: bool) -> None:
        old = self.nb
        new_s = self.t.bs.bar_s * k if longer else self.t.bs.bar_s / k
        self.t.remap(new_s)
        self.nb = self.t.bs.nb
        assert self.nb == (old * k if longer else old // k)
        self.cmds.append(f"M {old} {k} {1 if longer else 0}")
        self.want.append(None)

    def brk(self) -> None:
        self.t.break_chain()
        self.cmds.append("B")
        self.want.append(None)

    def cycle(self, hits: np.ndarray, r: float) -> None:
        self.diverged = self.diverged or not exact(self.t)
        ex = not self.diverged
        for h in R.HORIZONS:
            self.cmds.append(f"P {h} {self.nb}")
            self.want.append(("pred", self.t.predict(h), ex))
        r32 = float(np.float32(r))
        self.cmds.append(f"S {r32:.9g} {bits(hits)}")
        self.want.append(("score", self.t.score(hits, r32), ex))
        j = self.t.learn(hits)
        self.cmds.append(f"L {bits(hits)}")
        self.want.append(("learn", (j, self.t.stored, self.t.last)))

    def check(self) -> list[str]:
        got = run_driver(self.cmds)
        bad = []
        for i, (c, w, g) in enumerate(zip(self.cmds, self.want, got)):
            if w is None:
                ok = g == "ok"
            elif w[0] == "pred":
                if w[1] is None:
                    ok = g == "-"
                else:
                    v = np.array([float(x) for x in g.split(",")]) if g != "-" else None
                    ok = v is not None and np.allclose(v, w[1], atol=P_TOL if w[2] else X.Q8_TOL, rtol=0)
            elif w[0] == "score":
                v = float(g)
                ok = (math.isnan(v) and math.isnan(w[1])) or abs(v - w[1]) <= (SCORE_TOL if w[2] else X.Q8_TOL)
            else:
                ok = tuple(int(x) for x in g.split(",")) == w[1]
            if not ok:
                bad.append(f"command {i} ({c[:24]}): chip {g[:60]!r}, reference {w if w is None else str(w[1])[:60]}")
        return bad


def noisy(rng, base: np.ndarray, p_drop: float, p_add: float) -> np.ndarray:
    h = base.copy()
    h[base & (rng.random(len(base)) < p_drop)] = False
    h[~base & (rng.random(len(base)) < p_add)] = True
    return h


def pool(rng, nb: int, n: int) -> list[np.ndarray]:
    out = []
    for _ in range(n):
        m = np.zeros(nb, bool)
        m[rng.choice(nb, size=int(rng.integers(1, 6)), replace=False)] = True
        out.append(m)
    return out


@pytest.mark.parametrize("seed", range(6))
def test_random_streams(seed):
    """Random cycles over 2-6 base patterns with dropped and added hits (clusters form, collide and overflow K),
    random base rates, breaks, remaps x2 and x4 either way where the bins allow, and resets."""
    rng = np.random.default_rng(seed)
    nb = int(rng.choice([16, 32, 64, 88]))
    st = Stream(nb)
    pats = pool(rng, nb, int(rng.integers(2, 7)))
    for i in range(600):
        u = rng.random()
        if u < 0.01:
            st.brk()
        elif u < 0.02:
            ks = [(k, lg) for k in (2, 4) for lg in (True, False)
                  if (lg and st.nb * k <= 88) or (not lg and st.nb % k == 0 and st.nb // k >= 4)]
            if ks:
                k, lg = ks[int(rng.integers(len(ks)))]
                st.remap(k, lg)
                pats = [np.tile(p, k) if lg else p.reshape(k, -1).any(axis=0) for p in pats]
        elif u < 0.025:
            st.reset(st.nb)
        else:
            base = pats[int(rng.integers(len(pats)))] if rng.random() < 0.9 else np.zeros(st.nb, bool)
            st.cycle(noisy(rng, base, 0.1, 0.02), float(rng.uniform(0.02, 0.4)))
    bad = st.check()
    assert not bad, bad[:5]


def test_the_ceiling_over_10000_cycles():
    """A B A B ... with one noisy bin for 10,000 cycles: the stored patterns' counts and the table rows halve many
    times. The patterns are far apart, so every cycle joins the same pattern on both sides however the Q8 truncation
    rounds."""
    nb = 64
    a, b = np.zeros(nb, bool), np.zeros(nb, bool)
    a[[0, 32, 40]] = True
    b[[0, 12, 32]] = True
    st = Stream(nb)
    for i in range(10000):
        h = (a if i % 2 == 0 else b).copy()
        if i % 4 == 3:
            h[48] = True
        st.cycle(h, 0.05)
    bad = st.check()
    assert not bad, bad[:5]


def test_driver_mutants_are_caught():
    """Plan 3.3 on the parity itself: a reference that founds patterns at F 0.7, or reads predicted hits at 0.5, or
    doesn't snap, disagrees with the chip on the random streams."""
    import ceiling_study as CS
    variants = {
        "sim_new_0.7": (X._patch(CS.BarSequence.__init__, "__defaults__", (CS.PS_CLUSTERS, 0.7)),),
        "peak_min_0.5": (X._patch(CS, "PEAK_MIN", 0.5),),
        "no_snap": (X._patch(REP, "snap", X._no_snap),),
    }
    for name, patches in variants.items():
        caught = False
        for seed in range(6):
            for p in patches:
                p.__enter__()
            try:
                rng = np.random.default_rng(seed)
                nb = int(rng.choice([16, 32, 64, 88]))
                st = Stream(nb)
                pats = pool(rng, nb, int(rng.integers(2, 7)))
                for i in range(600):
                    base = pats[int(rng.integers(len(pats)))]
                    st.cycle(noisy(rng, base, 0.1, 0.02), 0.1)
            finally:
                for p in patches:
                    p.__exit__()
            if st.check():
                caught = True
                break
        assert caught, f"{name} passed parity on every stream"


# --- the chip's table against M1's PS on the labels ---------------------------------------------------------------


def _reviews():
    try:
        import repetition_labels_study as RL
        return RL.reviewed()
    except (ImportError, SystemExit):
        return []


REVIEWS = _reviews()


@pytest.mark.skipif(not REVIEWS, reason="needs blinky-corpus main (complete reviews and adtof_refine)")
def test_chip_table_is_m1s_ps_on_the_labels():
    """On every complete review, kicks and snares at the human bar (M1's bars and grid): the chip's prediction of
    every bar equals M1's PS's (ceiling_study.ps_predictions) within float precision, so its F per bar is M1's PS F.
    BarSequence's own silence clock decides which bars are learned (freeze: skipped; reset: reset), and the chip is
    given the same decisions (on the chip S3's clock, the same rule, decides them)."""
    import ceiling_study as CS
    from blinky_scoring import adtof_refine as AR
    from blinky_scoring.drum_scoring import load_drum_labels
    checked = 0
    for stem in REVIEWS:
        path = CS.CORPUS / "drums_human" / f"{stem}.drums.json"
        labels = load_drum_labels(path, CS.CORPUS / f"{stem}.onsets_consensus.json")
        kicks, snares = np.asarray(labels.kicks, float), np.asarray(labels.snares, float)
        end = float(max(kicks.max() if len(kicks) else 0, snares.max() if len(snares) else 0)) + 1.0
        g = AR.track_grid(kicks, snares, end)
        bar_s, origin = 4 * g["beat_s"], g["origin_s"]
        for times in (kicks, snares):
            if len(times) < 8:
                continue
            times = np.sort(times)
            first, last = CS.first_last(times, origin, bar_s, end)
            want = CS.ps_predictions(times, origin, bar_s, first, last)
            nb = REP.n_bins(bar_s)
            clock = REP.Repetition(nb, bar_s, None)
            cmds, order = [f"R {nb}"], []
            for n in range(first, last + 1):
                h = REP.cycle_hits(times, origin + n * bar_s, bar_s, nb)
                cmds.append(f"P 1 {nb}")
                order.append(n)
                q = clock.silence(bool(h.any()), bar_s)
                if q == "reset":
                    cmds.append("R")
                    order.append(None)
                if not q:
                    cmds.append(f"L {bits(h)}")
                    order.append(None)
            got = run_driver(cmds)[1:]
            for n, g_ in zip(order, got):
                if n is None:
                    continue
                w = want.get(n)
                if w is None:
                    assert g_ == "-", (stem, n, g_[:40])
                else:
                    v = np.array([float(x) for x in g_.split(",")])
                    assert np.allclose(v, w, atol=P_TOL, rtol=0), (stem, n, float(np.abs(v - w).max()))
                    checked += 1
    assert checked > 1000
