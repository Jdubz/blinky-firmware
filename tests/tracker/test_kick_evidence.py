"""L1 for the kick evidence's reference (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.25): known answers on synthetic band
levels, and the must-fail mutants (plan 3.3), each running the real reference with one rule changed.

Expected values are derived here from the inputs, not read from the reference. The decision takes integer Q8 levels,
so most cases build those directly: a margin is a difference of the levels written in the case, the harmonic estimate
is the 5th smallest of the 9 frames written, and P is the 5th largest of the 8 margins. The end-to-end cases (push)
use magnitudes that are powers of two, whose Q8 levels are k * 20 log10(2) * 256, rounded (q8_pow2 below): the
table log2 is exact at powers of two.
"""

from __future__ import annotations

import math
from contextlib import contextmanager

import numpy as np
import pytest

import kick_evidence_ref as R

F = np.float32
K, RING, NU = 4, 9, 8
DB20 = 20 * 256                 # 20 dB in Q8
BG = -30 * 256                  # an upper-band background level (Q8)
LOUD = 0                        # the loudest band (band 0) at 0 dB


def q8_pow2(k: int) -> int:
    """The Q8 level of a magnitude 2^k: 256 * 20 log10(2^k), rounded (none of the k used here sits near a half)."""
    return round(k * 20 * math.log10(2) * 256)


def window(upper=None, loud=None):
    """RING rows of 8 upper-band levels (all BG) and RING loudest levels (all LOUD), as lists to edit."""
    up = [[BG] * NU for _ in range(RING)] if upper is None else upper
    ld = [LOUD] * RING if loud is None else loud
    return up, ld


def with_impulse(rows, frame_idx, bands, rise):
    for b in bands:
        rows[frame_idx][b] += rise
    return rows


# --- known answers on the decision -----------------------------------------------------------------------------------


def check_impulse_all_bands():
    up, ld = window()
    with_impulse(up, K, range(NU), DB20)            # +20 dB at t in all 8 bands
    return R.decide(up, ld) == (DB20, 8, True)


def check_beta_edge():
    """A margin of 1542 (6.0234 dB, the first Q8 step at or above 20 log10 2 = 6.0206 dB) is a kick; 1541 (6.0195 dB,
    below beta: the truncated constant until 2026-12-07 confirmed it) and 1536 (6.00 dB) are not."""
    out = []
    for rise, want in ((1542, True), (1541, False), (1536, False)):
        up, ld = window()
        with_impulse(up, K, range(NU), rise)
        out.append(R.decide(up, ld) == (rise, 8 if want else 0, want))
    return all(out)


def check_sustained_note():
    """A step of +20 dB at t lasting 5 frames (t..t+4): 4 frames at BG and 5 at the step, so the time median is the
    step and every margin 0. After silence (the floor) and after another level alike."""
    ok = []
    for before in (BG, BG + 3 * 256):
        up, ld = window()
        for i in range(RING):
            for b in range(NU):
                up[i][b] = before if i < K else BG + DB20
        ok.append(R.decide(up, ld) == (0, 0, False))
    return all(ok)


def check_short_note():
    """The documented limit of K = 4: a step lasting 4 frames (t..t+3) leaves 5 frames at BG, so the median is BG
    and the step reads percussive."""
    up, ld = window()
    for i in range(K, K + 4):
        for b in range(NU):
            up[i][b] = BG + DB20
    return R.decide(up, ld) == (DB20, 8, True)


def check_majority():
    """+30 dB impulses in 4 of the 8 bands: margins [0]*4 + [X]*4, the 5th largest is 0. In 5 of the 8: X."""
    x = 30 * 256
    up, ld = window()
    with_impulse(up, K, range(4), x)
    four = R.decide(up, ld)
    up, ld = window()
    with_impulse(up, K, range(5), x)
    five = R.decide(up, ld)
    return four == (0, 4, False) and five == (x, 5, True)


def check_floor_per_event():
    """A lone loud frame at t (band 0 at 0 dB; -100 dB elsewhere and in every other frame) whose upper bands rise by
    30 dB but stay below the event's floor (0 - 60 dB): every upper level is raised to -60 dB, so P = 0. (A floor per
    frame would leave the quiet frames at -100 dB and read a 40 dB margin.)"""
    q = -100 * 256
    up = [[q] * NU for _ in range(RING)]
    ld = [q] * RING
    ld[K] = 0
    for b in range(NU):
        up[K][b] = -70 * 256
    return R.decide(up, ld) == (0, 0, False)


def check_click_a_frame_off():
    """The attack window is t-1..t+1: an impulse at t-1 or t+1 counts in full, at t-2 or t+2 not at all (the median
    of 9 ignores a single frame)."""
    res = {}
    for off in (-2, -1, 1, 2):
        up, ld = window()
        with_impulse(up, K + off, range(NU), DB20)
        res[off] = R.decide(up, ld)[0]
    return res == {-2: 0, -1: DB20, 1: DB20, 2: 0}


# --- known answers through the online state ---------------------------------------------------------------------------


def frames_db(n, upper_db=-30.0, loud_db=0.0):
    """n frames of 11 band levels in dB: bands 0-2 at loud_db, 3-10 at upper_db."""
    a = np.full((n, 11), upper_db)
    a[:, :3] = loud_db
    return a


def run(db, events, scale_db=0.0):
    """Push frames (dB levels -> magnitudes) with kick events at the listed frame indices; the decisions, with the
    index of the call each was returned on."""
    ke = R.KickEvidence()
    out = []
    for i, row in enumerate(db):
        mags = np.asarray(10 ** ((row + scale_db) / 20), dtype=F)
        for d in ke.push(i, mags, i in events):
            out.append((i, d))
    return ke, out


def check_pow2_end_to_end():
    """Magnitudes 2^-5 (upper background), 2^0 (loud bands) and an impulse to 2^-2 at t in every upper band: the
    margin is q8_pow2(-2) - q8_pow2(-5), decided on call t + 4."""
    t = 20
    mags = np.ones((40, 11), F)
    mags[:, 3:] = F(2.0 ** -5)
    mags[t, 3:] = F(2.0 ** -2)
    ke = R.KickEvidence()
    got = []
    for i in range(40):
        got += [(i, d) for d in ke.push(i, mags[i], i == t)]
    want = q8_pow2(-2) - q8_pow2(-5)
    return len(got) == 1 and got[0][0] == t + K and (got[0][1].frame, got[0][1].p, got[0][1].kick) == (t, want, True)


def check_delay_and_causality():
    """The decision comes on call t + 4 and reads nothing after it: a 4-frame note (t..t+3) reads percussive; making
    frame t+4 loud too turns it harmonic (inside the window); making frame t+5 loud changes nothing."""
    t = 20
    base = frames_db(40)
    base[t:t + 4, 3:] = -10.0
    plus4, plus5 = base.copy(), base.copy()
    plus4[t + 4, 3:] = -10.0
    plus5[t + 5, 3:] = -10.0
    _, a = run(base, {t})
    _, b = run(plus4, {t})
    _, c = run(plus5, {t})
    ok_call = [i for i, _ in a] == [t + K]
    return ok_call and a[0][1].kick and not b[0][1].kick and (a[0][1].p, a[0][1].n) == (c[0][1].p, c[0][1].n)


def check_start_abstains():
    """An event decided with fewer than 9 frames held is abstained: at index 3 (decided on call 7, 8 frames held);
    at index 4 (call 8, 9 frames) it is scored."""
    ke, out = run(frames_db(20), {3})
    ke2, out2 = run(frames_db(20), {4})
    return (ke.abstained, ke.decided, out) == (1, 0, []) and (ke2.abstained, ke2.decided, len(out2)) == (0, 1, 1)


def check_two_events_min_gap():
    """Events at t and t+3 (the picker's minimum gap) with an impulse at t only: decided in order on calls t+4 and
    t+7; the first sees the impulse, the second's attack window (t+2..t+4) doesn't."""
    t = 20
    db = frames_db(40)
    db[t, 3:] = -10.0
    _, out = run(db, {t, t + 3})
    return [(i, d.frame, d.kick) for i, d in out] == [(t + K, t, True), (t + 3 + K, t + 3, False)]


def check_scale_invariance():
    """Every band 20 dB lower or higher: the same decisions, P within 1 Q8 LSB (the log's rounding). Levels that
    aren't powers of two, so the rounding is exercised."""
    rng = np.random.default_rng(7)
    db = frames_db(200, upper_db=-31.3) + rng.normal(0, 2.0, (200, 11))
    for t in range(12, 190, 9):
        db[t, 3:] += rng.uniform(0, 25)
    ev = set(range(12, 190, 9)) | set(range(16, 190, 23))
    _, a = run(db, ev)
    ok = True
    for s in (-20.0, 20.0):
        _, b = run(db, ev, scale_db=s)
        ok &= len(a) == len(b) and all(x[1].frame == y[1].frame and abs(x[1].p - y[1].p) <= 1
                                       and (x[1].kick == y[1].kick or abs(x[1].p - R.BETA_Q8) <= 1)
                                       for x, y in zip(a, b))
    return ok and len(a) > 20


def check_reset():
    ke, _ = run(frames_db(20), {10})
    ke.push(20, np.ones(11, F), True)
    ke.reset()
    return (ke.levels, ke.loud, ke.pending, ke.decided, ke.held, ke.have_conf) == ([], [], [], 0, 0, False)


def check_band_means():
    mags = np.arange(128, dtype=F)
    want = [np.mean(np.arange(R.EDGES[b], R.EDGES[b + 1])) for b in range(11)]
    return np.allclose(R.band_means(mags), want, rtol=0, atol=1e-4)


def check_q8_db():
    return (R.q8_db(1.0), R.q8_db(2.0), R.q8_db(0.5), R.q8_db(0.0), R.q8_db(-1.0), R.q8_db(2.0 ** 25),
            R.q8_db(1e-40)) == (0, q8_pow2(1), q8_pow2(-1), -127 * 256, -127 * 256, 127 * 256, -127 * 256)


def check_q8_db_accuracy():
    """The table log2 is within 1 Q8 step (1/256 dB) of 256 * 20 log10(m) over 12 decades (its error is about a
    quarter of a step, plus the rounding)."""
    m = np.float32(10.0) ** np.random.default_rng(3).uniform(-6, 6, 20000).astype(F)
    err = [R.q8_db(x) - 256 * 20 * math.log10(float(x)) for x in m]
    return max(abs(e) for e in err) <= 0.5 + 0.30


def check_conf_average():
    """kcf: the first decision sets it to its flag; then x += (1 - exp(-dt / 500)) (flag - x), dt in frames."""
    t1, t2 = 20, 60
    db = frames_db(100)
    db[t1, 3:] = -10.0                       # a kick at t1; t2 is not
    ke = R.KickEvidence()
    seen = []
    for i, row in enumerate(db):
        for d in ke.push(i, np.asarray(10 ** (row / 20), F), i in (t1, t2)):
            seen.append((d.kick, ke.conf))
    a = 1 - math.exp(-((t2 + K) - (t1 + K)) / 500.0)
    return [k for k, _ in seen] == [True, False] and seen[0][1] == 1.0 and abs(seen[1][1] - (1 - a)) < 1e-6


CHECKS = {name[6:]: fn for name, fn in dict(globals()).items() if name.startswith("check_")}


def _checks() -> dict[str, bool]:
    return {name: bool(fn()) for name, fn in CHECKS.items()}


@pytest.mark.parametrize("name", sorted(CHECKS))
def test_known_answer(name):
    assert CHECKS[name]()


# --- mutants (plan 3.3) ----------------------------------------------------------------------------------------------


@contextmanager
def _patch(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


def _floored_per_frame(levels, loud):
    return [[max(v, loud[i] - R.FLOOR_Q8) for v in row] for i, row in enumerate(levels)]


MUTANTS = {
    # the harmonic estimate from the past only (t-4..t): a note's onset after silence reads percussive
    "causal_only_median": lambda: _patch(R, "harmonic", lambda col: sorted(col[:K + 1])[K // 2]),
    # no harmonic estimate: the rise over the frame before the attack window
    "attack_rise_only": lambda: _patch(R, "harmonic", lambda col: col[K - 2]),
    "mean_over_bands": lambda: _patch(R, "combine", lambda m: int(sum(m) / len(m))),
    "floor_per_frame": lambda: _patch(R, "floored", _floored_per_frame),
    "peak_at_t_only": lambda: _patch(R, "PEAK", 0),
    "decided_a_frame_early": lambda: _patch(R, "DELAY", K - 1),
    "beta_as_6_00_db": lambda: _patch(R, "BETA_Q8", 6 * 256),
    "beta_truncated_1541": lambda: _patch(R, "BETA_Q8", 1541),
}


def test_all_checks_pass_unmutated():
    res = _checks()
    assert all(res.values()), res


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_mutant_fails(name):
    with MUTANTS[name]():
        res = _checks()
    assert not all(res.values()), f"{name} passed every check: {res}"
