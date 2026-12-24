"""Plan 4g, the accent fold at the fractional period: an independent L3 (fold_reference.py).

L1: the reference fold on known answers: a pulse train at a fractional period folds to its pulse position at the
fractional period, and to a position drifted by the predicted amount at the integer one.
L3: the firmware's accent (the harness's --acf-snapshots) equals the reference's on each snapshot, on synthetic
tempos whose beat is far from a whole number of frames; the pre-4g fold (--plp-fold-integer=1) must fail it, and
the reference's own integer variant must disagree with the firmware (so the comparison can tell them apart).
Needs the host harness for L3: TRACKER_HARNESS=build/tracker_harness.
"""

import os
import subprocess

import numpy as np
import pytest

import fold_reference as F
import synth as S

EXE = os.environ.get("TRACKER_HARNESS")
FPS = 62.5


def pulse_train(n: int, period_f: float, pos: float, width: float = 1.5) -> np.ndarray:
    """Gaussian pulses (sigma = width frames) at pos + k * period_f, sampled at the integer frames 0..n-1."""
    t = np.arange(n, dtype=float)
    x = np.zeros(n)
    c = pos % period_f
    while c < n + 4 * width:
        x += np.exp(-0.5 * ((t - c) / width) ** 2)
        c += period_f
    return x


@pytest.mark.parametrize("period_f", [29.297, 26.786, 21.552, 33.5])
def test_fractional_fold_finds_the_pulse(period_f):
    """The newest epoch starts at n - P; a pulse there at bin a folds to a at the fractional period, within 0.05
    bin, whatever the period's fraction."""
    n, P = 360, int(period_f)
    a = 7.3
    x = pulse_train(n, period_f, (n - P) + a)
    f, ep = F.fold(x, P, period_f, 0.2)
    assert ep >= 10
    assert F.circ(F.accent(f, ep), a, P) <= 0.05, F.accent(f, ep)


@pytest.mark.parametrize("period_f", [29.297, 26.786, 21.552])
def test_integer_fold_drifts_by_the_predicted_amount(period_f):
    """At the integer period epoch k reads the pulse k * (periodF - P) frames late: the fold's peak moves toward the
    recency-weighted mean drift (the pre-4g bug, plan 9 D3). Must-fail check of the test above: the integer fold is
    more than 0.3 bin off at these fractions."""
    n, P, decay = 360, int(period_f), 0.2
    a = 7.3
    x = pulse_train(n, period_f, (n - P) + a)
    f, ep = F.fold(x, P, period_f, decay, fractional=False)
    w = np.exp(-decay * np.arange(ep))
    drift = float((w * np.arange(ep) * (period_f - P)).sum() / w.sum())
    got = F.accent(f, ep)
    assert F.circ(got, a, P) > 0.3, (got, a)
    # the peak sits between the newest epoch's position and the weighted mean drift (a smeared sum of Gaussians)
    assert 0.3 < F.circ(got, a, P) <= drift + 0.5, (got, a, drift)


def test_fold_is_the_definition():
    """np.interp fold == the definition written out sample by sample, on random data."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=300)
    P, pf, decay = 31, 31.37, 0.2
    f, ep = F.fold(x, P, pf, decay)
    g = np.zeros(P)
    k = 0
    while (300 - P) - k * pf >= 0:
        for j in range(P):
            t = (300 - P) - k * pf + j
            i = int(np.floor(t))
            fr = t - i
            v = x[i] if fr == 0 else x[i] + fr * (x[i + 1] - x[i])
            g[j] += np.exp(-decay * k) * v
        k += 1
    assert k == ep and np.allclose(f, g, atol=1e-12)


def test_compare_counts_a_non_finite_firmware_accent_as_a_difference():
    """A nan or infinite firmware accent can't match: circ() is nan there and nan > tol is false, so compare() must
    reject it explicitly rather than count the snapshot as compared and agreeing."""
    n, P, pf = 360, 29, 29.297
    x = pulse_train(n, pf, (n - P) + 7.3)
    good = F.accent(*F.fold(x, P, pf, 0.2))
    snaps = [{"snap": i, "period": P, "period_f": pf, "accent": acc, "decay": 0.2, "x": x}
             for i, acc in enumerate((good, float("nan"), float("inf")))]
    r = F.compare(snaps)
    assert r["compared"] == 3 and [d["snap"] for d in r["differ"]] == [1, 2], r


# --- L3: the firmware against the reference ---------------------------------------------------------------

TEMPOS = ["steady:128", "steady:133", "steady:141", "steady:174", "A1", "A5"]   # beats 29.30, 28.20, 26.60, 21.55 frames


def snapshots(name, tmp, extra=()):
    """The firmware's accent snapshots. With the accent's continuity prior off (--no-phase-prior=1): these tests read
    the fold (its fractional epochs, plan 4g), and the reference takes the fold's largest value; the prior's choice
    between peaks is checked against acf_reference.h by acf_equivalence.py (its accent bins) and by
    test_phase_prior_harness.py."""
    extra = ("--no-phase-prior=1", *extra)
    pcm, _ = S.scenario(name)
    p = tmp / "in.pcm"
    pcm.tofile(p)
    snap = tmp / "snap.csv"
    subprocess.run([EXE, str(p), str(tmp / "rows.csv"), "60", "0.25", "1", f"--acf-snapshots={snap}", *extra],
                   check=True)
    return F.read_snapshots(snap)


@pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
@pytest.mark.parametrize("name", TEMPOS)
def test_firmware_accent_equals_the_reference_fold(name, tmp_path):
    snaps = snapshots(name, tmp_path)
    frac = [s for s in snaps if abs(s["period_f"] - round(s["period_f"])) > 0.1]
    r = F.compare(snaps)
    assert r["compared"] >= 100 and len(frac) >= 50, (r["compared"], len(frac))
    assert not r["differ"], r["differ"][:10]
    # the comparison can tell the folds apart: the reference's integer fold disagrees with the firmware
    assert F.compare(snaps, fractional=False)["differ"], "integer and fractional folds agree: the test can't tell"


@pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
def test_pre_4g_firmware_fold_fails_the_reference(tmp_path):
    """Must-fail: the firmware's integer fold (--plp-fold-integer=1) against the fractional reference."""
    r = F.compare(snapshots("steady:133", tmp_path, ("--plp-fold-integer=1",)))
    assert r["compared"] >= 100 and len(r["differ"]) >= 10, (r["compared"], len(r["differ"]))
