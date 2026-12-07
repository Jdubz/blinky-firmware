"""L3 for the cycle choice (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.24): the chip's CycleChoice.h driven directly
(tracker_harness --cc-driver) against the reference (cycle_choice_ref.CycleChoiceRef) on random command streams:
formation at several bin counts, learned cycles with random hits and random S3 counts (the 1x's reading), freezes
and off-lock advances (A), S3's cycle changing under the candidates (dormancy and waking), novelty (N), re-formation
(F) and resets (X), and a 10,000-cycle run past the ceiling. After every command: the choice, the challenger, the
lead, every sum, and every candidate's length, pointer and counts.

Counts must be identical on every state (the reference truncates to Q8 after each division as the chip does, so it
never leaves the Q8 grid; a state off the grid fails); sums within 1e-4 (relative);
the choice and lead too, except that a decision the chip takes the other way is accepted when it is one of the
reference's float-precision alternatives (float32 on the chip, float64 here; counted, at most 3 per stream). Mutants
of the reference must fail it.

Needs the host harness: TRACKER_HARNESS=build/tracker_harness.
"""

from __future__ import annotations

import math
import os
import subprocess

import numpy as np
import pytest

import cycle_choice_ref as R

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")


def parse_state(line: str) -> dict:
    parts = line.strip().split("|")
    h = parts[0].split(",")
    st = {"chosen": int(h[0]), "challenger": int(h[1]), "lead": float(h[2]), "M": [float(h[3])], "D": [float(h[4])],
          "leads": [float(h[5])], "cands": []}
    for p in parts[1:]:
        head, a, b = p.split(";")
        on, mult, n, ptr, M, D, L = head.split(",")
        st["M"].append(float(M))
        st["D"].append(float(D))
        st["leads"].append(float(L))
        ints = (lambda s: np.array([int(x) for x in s.split(",")], float) / 256.0 if s else np.zeros(0))  # noqa: E731
        st["cands"].append({"on": on == "1", "n": int(n), "ptr": int(ptr), "a": ints(a), "b": ints(b)})
    return st


def run_driver(cmds: list[str]) -> list[str]:
    r = subprocess.run([EXE, "--cc-driver"], input="\n".join(cmds) + "\n", capture_output=True, text=True, check=True)
    return r.stdout.splitlines()


def exact(ref: R.CycleChoiceRef) -> bool:
    for c in ref.cands:
        if c is None:
            continue
        for v in (c.a, c.b):
            if not np.all(np.abs(v * 256 - np.round(v * 256)) < 1e-6):
                return False
    return True


def compare(ref: R.CycleChoiceRef, st: dict) -> list:
    bad = []
    for k, (c, rc) in enumerate(zip(st["cands"], ref.cands)):
        if c["on"] != (rc is not None):
            bad.append(("on", k))
            continue
        if rc is None:
            continue
        if c["n"] != rc.n or c["ptr"] != rc.ptr:
            bad.append(("n/ptr", k, (c["n"], c["ptr"]), (rc.n, rc.ptr)))
        if not (np.array_equal(c["a"], rc.a) and np.array_equal(c["b"], rc.b)):
            bad.append(("counts", k))
    for k in range(4):
        for x, y in ((st["M"][k], ref.M[k]), (st["D"][k], ref.D[k])):
            if abs(x - y) > 1e-4 * max(1.0, abs(x), abs(y)):
                bad.append(("sums", k, x, y))
    if (st["chosen"] != ref.chosen or st["challenger"] != ref.challenger
            or any(abs(x - y) > 1e-4 * max(1.0, y) for x, y in zip(st["leads"], ref.leads))):
        bad.append(("choice", (st["chosen"], st["leads"]), (ref.chosen, ref.leads)))
    return bad


def random_stream(seed: int, n: int = 600) -> list[tuple]:
    """(command, args) tuples: the same stream for the chip and the reference."""
    rng = np.random.default_rng(seed)
    out = []
    nb0 = int(rng.choice([12, 16, 24, 32, 56]))
    out.append(("F", nb0))
    nb = nb0
    # a structured pattern (so candidates predict) with noise, and S3 counts that drift
    period_bars = int(rng.choice([1, 2, 3, 4]))
    pat = rng.random((period_bars, 88)) < 0.08
    s3a = rng.integers(0, 40, 88) * 256
    s3n = s3a + rng.integers(0, 40, 88) * 256
    for t in range(n):
        u = rng.random()
        if u < 0.015:
            out.append(("A", int(rng.integers(-2, 3 * nb))))
            continue
        if u < 0.03:   # a cycle S3 doesn't learn, its cycle possibly changed (the dormancy rule on skipped cycles)
            nb = int(rng.choice([nb0 // 2 if nb0 % 8 == 0 else nb0, nb0, 2 * nb0, 4 * nb0]))
            nb = min(nb, 88)
            out.append(("K", nb, int(rng.integers(nb - 3, nb + 4))))
            continue
        if u < 0.035:
            out.append(("N",))
            continue
        if u < 0.042:
            nb0 = int(rng.choice([12, 16, 24, 32]))
            nb = nb0
            out.append(("F", nb0))
            continue
        if u < 0.044:
            out.append(("X",))
            out.append(("F", nb0))
            continue
        if u < 0.06:   # S3's cycle moves within the family (x2, x1/2): candidates sleep or wake
            nb = int(rng.choice([nb0 // 2 if nb0 % 8 == 0 else nb0, nb0, 2 * nb0]))
            nb = min(nb, 88)
        hits = pat[t % period_bars][:nb] ^ (rng.random(nb) < 0.03)
        period = float(rng.uniform(20, 90))
        novel = int(rng.random() < 0.004)
        a1 = s3a[:nb].copy()
        b1 = (s3n[:nb] - s3a[:nb]).copy()
        nxt = nb + int(rng.choice([0, 0, 0, 0, -3, 2, 5]))   # contiguous mostly; phase corrections either way
        # the kick gate's verdicts on half the cycles (plan 4.25: scoring and learning read the kept hits)
        keep = (rng.random(nb) < 0.7) if rng.random() < 0.5 else None
        # the candidates' segment on the bar clock (2026-12-08) on most cycles: as long as the step mostly, now and
        # then empty or longer than a candidate, up to SEG_MAX
        if rng.random() < 0.8:
            L = min(R.SEG_MAX, int(rng.choice([max(nxt, 0), max(nxt, 0), max(nxt, 0), 0, nb + 1, 2 * nb + 3])))
            seg = np.resize(pat[t % period_bars], L) ^ (rng.random(L) < 0.03) if L else np.zeros(0, bool)
            seg_keep = (rng.random(L) < 0.7) if rng.random() < 0.5 else None
            out.append(("C", nb, period, novel, hits, a1, b1, nxt, keep, seg, seg_keep))
        else:
            out.append(("C", nb, period, novel, hits, a1, b1, nxt, keep))
        s3a[:nb] += hits * 256
        s3n[:nb] += 256
        over = s3n > 200 * 256
        s3a[over] //= 2
        s3n[over] //= 2
    return out


def to_cmd(c: tuple) -> str:
    if c[0] in ("F", "A"):
        return f"{c[0]} {c[1]}"
    if c[0] == "K":
        return f"K {c[1]} {c[2]}"
    if c[0] in ("N", "X"):
        return c[0]
    _, nb, period, novel, hits, a1, b1, nxt, *rest = c
    keep = rest[0] if rest else None
    bits = "".join("1" if h else "0" for h in hits)
    b01 = lambda v: "".join("1" if k else "0" for k in v)   # noqa: E731
    # the float32 value's float64 repr: parsed back into a float it is the same float32
    tail = (f"{nb} {float(np.float32(period))!r} {novel} {nxt} {bits} " + ",".join(str(int(x)) for x in a1) + " "
            + ",".join(str(int(x)) for x in b1))
    if len(rest) > 1:   # the candidates' segment (G)
        seg, seg_keep = rest[1], rest[2]
        return (f"G {tail} {'-' if keep is None else b01(keep)} {b01(seg) if len(seg) else 'e'} "
                f"{'-' if seg_keep is None or not len(seg_keep) else b01(seg_keep)}")
    return f"C {tail}" if keep is None else f"C {tail} {b01(keep)}"


def apply(ref: R.CycleChoiceRef, c: tuple) -> None:
    if c[0] == "F":
        ref.form(c[1])
    elif c[0] == "A":
        ref.advance(c[1])
    elif c[0] == "K":
        ref.skip(c[1], c[2])
    elif c[0] == "N":
        ref.novelty()
    elif c[0] == "X":
        ref.reset()
    else:
        _, nb, period, novel, hits, a1, b1, nxt, *rest = c
        keep = rest[0] if rest else None
        seg, seg_keep = (rest[1], rest[2]) if len(rest) > 1 else (None, None)
        ref.cycle(np.asarray(hits, bool), a1 / 256.0, b1 / 256.0, float(np.float32(period)), bool(novel), nxt, keep,
                  seg, seg_keep)


def check_stream(stream: list[tuple]) -> dict:
    """The chip and the reference on one stream, compared after every command. A choice that differs is accepted only
    as one of the reference's float-precision alternatives (CycleChoiceRef.choose, .adopt), and counted."""
    lines = run_driver([to_cmd(c) for c in stream])
    assert len(lines) == len(stream)
    ref = R.CycleChoiceRef()
    out = {"compared": 0, "inexact": 0, "adopted": 0, "bad": [], "chosen_bar": 0}
    for c, line in zip(stream, lines):
        apply(ref, c)
        st = parse_state(line)
        if not exact(ref):
            out["inexact"] += 1   # can't happen with the Q8 step: counted, and the tests require 0
        if (c[0] == "C" and ref.close and R.CycleChoiceRef._key(st["chosen"], st["leads"])
                != R.CycleChoiceRef._key(ref.chosen, ref.leads) and ref.adopt(st["chosen"], st["leads"])):
            out["adopted"] += 1
        out["compared"] += 1
        out["chosen_bar"] += st["chosen"] != 0
        bad = compare(ref, st)
        if bad:
            out["bad"].append((c[0], bad[:3]))
    return out


@pytest.mark.parametrize("seed", range(8))
def test_random_streams_match(seed):
    x = check_stream(random_stream(seed))
    assert not x["bad"], x["bad"][:3]
    assert x["inexact"] == 0 and x["adopted"] <= 3, x


def test_streams_exercise_the_choice():
    """Not vacuous: across the streams a candidate is chosen on many states."""
    assert sum(check_stream(random_stream(s))["chosen_bar"] for s in range(8)) > 200


def tie_stream(n: int = 60) -> list[tuple]:
    """Four empty cycles, then a kick on every other beat (bin 0 of a 16-bin beat cycle), S3's counts as S3 keeps
    them. After the empty cycles x2 and x4 score alike on every cycle (x2's even slot and x4's slots 0 and 2 each
    first predict the kick at p = 0.5, from cycle 8 and 10 alike; the odd slots never), so their sums are equal: an
    exact tie the choice must break to the shorter, x2, once they lead the 1x (F 2/3: p near 1/2 every beat). Random
    streams almost never tie exactly, so this one carries the tie rule."""
    out = [("F", 16)]
    a1, n1 = np.zeros(16, int), np.zeros(16, int)
    for t in range(n):
        h = np.zeros(16, bool)
        h[0] = t >= 4 and t % 2 == 0
        out.append(("C", 16, 31.25, 0, h, a1.copy(), (n1 - a1).copy(), 16))
        a1 += h * 256
        n1 += 256
    return out


def test_tie_stream_matches_and_breaks_to_the_shorter():
    stream = tie_stream()
    x = check_stream(stream)
    assert not x["bad"] and x["compared"] == len(stream), x
    st = parse_state(run_driver([to_cmd(c) for c in stream])[-1])
    assert st["chosen"] == 2 and st["M"][1] == st["M"][2] and st["D"][1] == st["D"][2]


def test_ceiling_10000_cycles_match():
    hits = np.zeros(16, bool)
    stream = [("F", 16)]
    a1, b1 = np.zeros(16, int), np.zeros(16, int)
    for t in range(10000):
        h = hits.copy()
        h[0] = t % 4 == 0
        stream.append(("C", 16, 31.25, 0, h, a1, b1, 16))
    x = check_stream(stream)
    # the x4 bars' bins pass the ceiling at their 201st learning (cycle 804) and halve every 100 after; the
    # reference's Q8 step (cycle_choice_ref.q8) truncates as the chip does, so every state compares exactly
    assert not x["bad"] and x["compared"] == len(stream) and x["inexact"] == 0, x


def test_segment_reads_match():
    """The P command (a candidate's predicted bits over any segment) against the reference's reading."""
    stream = random_stream(11, 300)
    cmds = [to_cmd(c) for c in stream]
    ref = R.CycleChoiceRef()
    for c in stream:
        apply(ref, c)
    probes = [(k, f, nb) for k in range(3) if ref.cands[k] is not None for f in (0, 5, 17) for nb in (8, 16, 30)]
    out = run_driver(cmds + [f"P {k} {f} {nb}" for k, f, nb in probes])[len(cmds):]
    for (k, f, nb), bits in zip(probes, out):
        c = ref.cands[k]
        want = R.read(c.a, c.b)[(f + np.arange(nb)) % c.n]
        assert bits == "".join("1" if w else "0" for w in want), (k, f, nb)


def test_streams_carry_segments():
    """Not vacuous: most learned cycles carry a segment, some empty, some longer than a candidate or SEG_MAX."""
    st = [c for s_ in range(8) for c in random_stream(s_) if c[0] == "C"]
    segs = [len(c[9]) for c in st if len(c) > 9]
    assert len(segs) > 0.7 * len(st) and 0 in segs and max(segs) >= R.SEG_MAX


# --- the bar clock (2026-12-08): BarClock against cycle_choice_ref.BarClock, exactly --------------------------------


def clock_stream(seed: int, n: int = 400, reanchor: float = 0.03) -> list[tuple]:
    """("A", frame, b8, cq, nb, fresh) / ("S", frame, b8, cq, nb) / ("P", frame) commands: a tracker's starts with
    jitter, a stored-cycle bias, phase steps, off-lock cycles of 1.5, re-anchors (carried, within the family, and
    fresh), and events around each segment."""
    rng = np.random.default_rng(seed)
    out = []
    per = float(rng.uniform(20.0, 45.0))                  # frames: the true start spacing
    nb = 4 * math.ceil(per / 8.0)                         # S3's bins of about 2 frames (repetition.n_bins)
    cq = int(round(per * (1 + rng.uniform(-0.004, 0.004)) * 256))
    t = float(rng.uniform(100.0, 5000.0))

    def fb(x):
        f = int(math.ceil(x))
        return f, int(R.REP.round_half_away(np.float32(f - x) * np.float32(256.0)))
    out.append(("A",) + fb(t) + (cq, nb, 1))
    jit = float(rng.choice([0.0, 0.6, 1.3]))
    for _ in range(n):
        u = rng.random()
        if u < 0.01:   # a phase step that stays
            t += float(rng.uniform(-0.4, 0.4)) * per
        step = per * (1.5 if u > 0.97 else 1.0)
        t += step
        x = t + float(rng.uniform(-jit, jit))
        if 0.03 <= u < 0.03 + reanchor:   # a re-anchor at this start: S3's cycle changed (carried), or the candidates re-formed
            fresh = int(rng.random() < 0.3)
            k = int(rng.choice([1, 2])) if nb <= 44 else 1
            per_new = per * (k if rng.random() < 0.5 else 1)
            nb = nb * k if per_new != per else nb
            per = per_new
            cq = int(round(per * (1 + rng.uniform(-0.004, 0.004)) * 256))
            out.append(("A",) + fb(x) + (cq, nb, fresh))
            continue
        out.append(("S",) + fb(x) + (cq, nb))
        for _e in range(int(rng.integers(0, 4))):
            out.append(("P", int(math.floor(x - rng.uniform(-per / 2, 1.5 * per)))))
    return out


def clock_cmd(c: tuple) -> str:
    return f"Q{c[0]} " + " ".join(str(int(v)) for v in c[1:])


def check_clock_stream(stream: list[tuple]) -> list:
    lines = run_driver([clock_cmd(c) for c in stream])
    assert len(lines) == len(stream)
    ref, seg, bad = R.BarClock(), None, []
    for c, line in zip(stream, lines):
        head, state = (line.split("|") + [""])[:2] if "|" in line else ("", line)
        if c[0] == "A":
            ref.anchor(c[1] * 256 - c[2], c[3], c[4], bool(c[5]))
            got = None
        elif c[0] == "S":
            step, seg = ref.step(c[1] * 256 - c[2])
            got = [int(v) for v in head.split(",")] != [step, seg[0], seg[1], seg[2], seg[3]]
        else:
            b = ref.place(c[1] * 256, seg)
            got = int(head) != (-1 if b is None else b)
        pos, edge, n, af, ab = (int(v) for v in state.split(","))
        if got or [pos, edge, n] != [ref.pos, ref.edge, ref.n] or af * 256 - ab != ref.a:
            bad.append((c, line, (ref.pos, ref.edge, ref.n, ref.a)))
    return bad


@pytest.mark.parametrize("seed", range(8))
def test_clock_streams_match(seed):
    bad = check_clock_stream(clock_stream(seed))
    assert not bad, bad[:3]


def test_clock_streams_exercise_the_fit():
    """Not vacuous: the fit takes most starts, refuses the phase steps and off-lock starts, and events land in and out
    of their segments."""
    ref, fitted, refused, placed, outside, seg = R.BarClock(), 0, 0, 0, 0, None
    for c in [x for s_ in range(8) for x in clock_stream(s_)]:
        if c[0] == "A":
            ref.anchor(c[1] * 256 - c[2], c[3], c[4], bool(c[5]))
        elif c[0] == "S":
            n0 = ref.n
            _, seg = ref.step(c[1] * 256 - c[2])
            fitted += ref.n > n0
            refused += ref.n == n0
        else:
            b = ref.place(c[1] * 256, seg)
            placed += b is not None
            outside += b is None
    assert fitted > 1000 and refused > 50 and placed > 500 and outside > 500, (fitted, refused, placed, outside)


# --- mutants: the same comparison must fail -------------------------------------------------------------------------


def _mutated(name):
    import test_cycle_choice as T
    return T.MUTANTS[name]()


@pytest.mark.parametrize("name", ["non_causal", "not_phase_aligned", "snap_wraps_the_cycle", "circular_matching",
                                  "no_hysteresis", "ties_to_longer", "dormancy_on_learned_cycles_only",
                                  "scores_every_hit", "one_lead_timer", "wrap_counted_pointer"])
def test_mutants_fail_parity(name):
    def bad_of(st):  # noqa: E306
        try:
            return len(check_stream(st)["bad"])
        except AssertionError:   # the snap wrapping the cycle breaks the keep mask's destinations: the reference fails
            return 1
    with _mutated(name):
        bad = sum(bad_of(st) for st in [random_stream(s) for s in range(4)] + [tie_stream()])
    assert bad, f"{name} matched the chip on every stream"


@pytest.mark.parametrize("name,patch", [("no_fit", ("FIT_GATE", 0)), ("gate_1_bin", ("FIT_GATE", 2)),
                                        ("prior_64", ("FIT_W0", 64)), ("fit_max_512", ("FIT_MAX", 512))])
def test_clock_mutants_fail_parity(name, patch):
    old = getattr(R, patch[0])
    setattr(R, patch[0], patch[1])
    try:
        bad = sum(len(check_clock_stream(clock_stream(s_, 1200, reanchor=0.0))) for s_ in range(4))
    finally:
        setattr(R, patch[0], old)
    assert bad, f"{name} matched the chip's clock on every stream"


def test_clock_edge_not_carried_fails_parity():
    orig = R.BarClock.anchor
    R.BarClock.anchor = lambda self, q, cq, nb, fresh: orig(self, q, cq, nb, True)
    try:
        bad = sum(len(check_clock_stream(clock_stream(s_))) for s_ in range(4))
    finally:
        R.BarClock.anchor = orig
    assert bad


def test_float_repr():
    assert to_cmd(("C", 2, 31.25, 0, np.array([True, False]), np.array([0, 256]), np.array([256, 0]), 3)) == \
        "C 2 31.25 0 3 10 0,256 256,0"
