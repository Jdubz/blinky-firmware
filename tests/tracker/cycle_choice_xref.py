"""The chip's cycle choice against its reference on a harness run (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.24, L3), its
L4 check and its mutants, and the --cc-dump reader the study uses.

The harness traces every RhythmSignals call (--signals-trace; the choice's three fields follow the table's four) and
dumps the choice's whole state after every cycle call (--cc-dump: exact Q8 counts). This module replays the same
cycles with S3's reference (repetition.Repetition, driven as rhythm_xref drives it: the firmware's cycles, lock and
kick events) and the cycle choice's reference (cycle_choice_ref.CycleChoiceRef), in RhythmSignals::scoreCycle's
order, and compares after every cycle call: the choice, every predictor's lead, every predictor's sums, every
candidate's length, pointer and counts, and the traced fields.

Exact, with no state taken from the chip: both references model the chip's Q8 storage as a separate rounding step
after each division (cycle_choice_ref.q8 for the candidates; Q8Repetition here for S3: its remap's division and
ceiling, its novelty quarter and its ceiling's halving, each truncating to whole 1/256ths as the chip's integer
divisions do). So counts and pointers must be identical on every cycle, sums within SUM_TOL, and the traced fields
equal. Only the choice can differ by float precision (float32 sums on the chip, float64 here): when the chip's
outcome of a decision differs from the reference's, it is accepted only if it is one of the outcomes the reference
gets with one F, the margin or the dwell moved by cycle_choice_ref.PRECISION (2e-4, about 200 times the float32
difference), and the reference then carries on from it. Such a decision needs a gap within 1e-6 of a boundary: at F
steps of about 1e-2 per cycle that is about 1 cycle in 10^4, so ADOPT_MAX per run is generous; above it, or any
other difference, fails.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import cycle_choice_ref as R
import repetition as REP
import rhythm_ref as RR
import rhythm_xref as X

FPS = 62.5
TRACE_AT = 16           # the choice's 3 trace fields after the mirror's 12 and the table's 4
SUM_TOL = 1e-4          # relative: float32 sums of a few hundred decayed terms
CC_COLUMNS = ("cc_mult", "cc_f", "cc_f1")
ADOPT_MAX = 3      # decisions per run where the chip's outcome is a float-precision alternative (module docstring)


def cc_fields(sig: Path) -> list[tuple]:
    """(ccm, ccf or nan, cc1 or nan) of every trace line."""
    out = []
    for line in Path(sig).read_text().splitlines():
        o = line.split("|")[1].split(",")
        if len(o) < TRACE_AT + 3:
            raise ValueError(f"trace line without the cycle choice's fields: {line[:80]}")
        out.append((float(o[TRACE_AT]), float(o[TRACE_AT + 1]), float(o[TRACE_AT + 2])))
    return out


@dataclass
class Cand:
    on: bool
    mult: int
    n: int
    ptr: int
    M: float
    D: float
    a: np.ndarray       # Q8 / 256: whole cycles
    b: np.ndarray
    L: float = 0.0      # its lead time (s)


@dataclass
class Dump:
    frame: int
    back: float
    period: float
    active: bool
    nb: int
    cycle: float
    chosen: int
    challenger: int
    lead: float
    M0: float
    D0: float
    s3a: np.ndarray
    s3b: np.ndarray
    cands: list = field(default_factory=list)
    L0: float = 0.0     # the 1x's lead time (s)

    @property
    def leads(self) -> list[float]:
        """Every predictor's lead time: the 1x's, then each candidate slot's."""
        return [self.L0] + [c.L for c in self.cands]

    @property
    def start(self) -> float:
        return self.frame - self.back


def _counts(part: str) -> tuple[np.ndarray, np.ndarray]:
    a, b = part.split(";")
    f = (lambda s: np.array([int(x) for x in s.split(",")], float) / 256.0 if s else np.zeros(0))  # noqa: E731
    return f(a), f(b)


def read_dump(path: Path) -> list[Dump]:
    out = []
    for line in Path(path).read_text().splitlines():
        parts = line.split("|")
        h = parts[0].split(",")
        s3a, s3b = _counts(parts[1])
        d = Dump(frame=int(float(h[0])), back=float(h[1]), period=float(h[2]), active=h[3] == "1", nb=int(h[4]),
                 cycle=float(h[5]), chosen=int(h[6]), challenger=int(h[7]), lead=float(h[8]), M0=float(h[9]),
                 D0=float(h[10]), s3a=s3a, s3b=s3b, L0=float(h[11]))
        for p in parts[2:]:
            head, ca, cb = p.split(";")
            on, mult, n, ptr, M, D, L = head.split(",")
            a, b = _counts(f"{ca};{cb}")
            d.cands.append(Cand(on == "1", int(mult), int(n), int(ptr), float(M), float(D), a, b, float(L)))
        out.append(d)
    return out


def lround(x: float) -> int:
    """C's lroundf (half away from zero)."""
    return int(math.floor(x + 0.5)) if x >= 0 else -int(math.floor(-x + 0.5))


def lroundf(x) -> int:
    """C's lroundf on a float32 value (half away from zero)."""
    return lround(float(np.float32(x)))


def carried_step(carry: int, cyc: tuple, nxt: tuple, nb: int, ref_f: float) -> tuple[int, int]:
    """RhythmSignals::toNextBins (plan 4.24, revised 2026-12-08) in the chip's integers: the time from this cycle's start
    (frame, back) to the next one's, in Q8 frames, x nb / ref_f (Q8) in Q16 bins rounded half up in magnitude, added to
    the carry (Q16) and rounded half away from zero to whole bins. Returns (step, new carry)."""
    f = np.float32
    e = int(np.int32(np.uint32(nxt[0] - cyc[0]))) * 256 + lroundf(f(f(cyc[1]) - f(nxt[1])) * f(256.0))
    c = lroundf(f(ref_f) * f(256.0))
    num = e * nb * 65536
    inc = (2 * abs(num) + c) // (2 * c)
    tot = carry + (-inc if num < 0 else inc)
    mag = (2 * abs(tot) + 65536) // (2 * 65536)
    step = -mag if tot < 0 else mag
    return step, tot - step * 65536


def anchored_pos(anchor: tuple, now: int, next_back: float, nb: int, cycle_f: float) -> int:
    """RhythmSignals::toNextBins' position (plan 4.24, revised 2026-12-07): the next cycle's start (now - next_back)
    relative to the anchor (frame, back), in S3's bins, rounded half away from zero, in the chip's integers: the elapsed
    time in Q8 frames, cycle_ in Q8."""
    f = np.float32
    e = int(np.int32(np.uint32(now - anchor[0]))) * 256 + lroundf(f(f(anchor[1]) - f(next_back)) * f(256.0))
    c = lroundf(f(cycle_f) * f(256.0))
    num = e * nb
    mag = (2 * abs(num) + c) // (2 * c)
    return -mag if num < 0 else mag


Q8Repetition = R.Q8Repetition   # S3 with the chip's Q8 storage (moved to cycle_choice_ref so phase2_study can use it)


class Replay:
    """S3 (Repetition) and the cycle choice (CycleChoiceRef) over the firmware's cycles, as RhythmSignals::scoreCycle
    orders them. rep None = S3 inactive."""

    def __init__(self, new_slot: bool = False, decisions: list | None = None):
        self.rep: REP.Repetition | None = None
        self.cc = R.CycleChoiceRef()
        self.new_slot = new_slot    # S3 with the section reset on a new slot (repetition.Repetition; offline only)
        # The kick gate (plan 4.25): the chip's kick-evidence decisions (rhythm_xref.kick_decisions of its trace); each
        # cycle() then names its C call's trace index (`at`), and an event is confirmed unless rejected by then. None:
        # every event confirmed (the gate keeps every bin: today's S3 before the gate, and any non-kick stream).
        self.rej = X.Rejections(decisions) if decisions is not None else None
        self.quiet = (0.0, 0.0)
        self.cycle_f = 0.0          # S3's cycle_ (frames, float32 as on the chip): set where the chip sets it
        self.anchor = None          # the "anchored" mutant's anchor (frame, back), None: re-anchor
        self.pos = 0                # the bins from it to the last start stepped to (the "anchored" mutant)
        self.carry = 0              # the carried remainder, Q16 bins (RhythmSignals::ccCarry_)
        self.log: list[dict] = []

    def _form(self) -> None:
        self.cc.form(self.rep.nb)
        self.anchor = None          # the bars start at this cycle's start (RhythmSignals::s3Reset)
        self.carry = 0

    def _step(self, cyc: tuple, nxt: tuple, ref_f: float) -> int:
        """The pointers' step (RhythmSignals::toNextBins): ref_f the cycle's own period on the lock, S3's cycle_ off it.
        cycle_choice_ref.POINTER "anchored" replays the rule of 2026-12-07 (a mutant now)."""
        if R.POINTER == "carried":
            step, self.carry = carried_step(self.carry, cyc, nxt, self.rep.nb, ref_f)
            return step
        if self.anchor is None or not R.ANCHORED:      # not anchored: the per-step rounding (the mutant), as before
            self.anchor, self.pos = cyc, 0
        p = anchored_pos(self.anchor, nxt[0], nxt[1], self.rep.nb, self.cycle_f)
        step, self.pos = p - self.pos, p
        return step

    def _activate(self, nb: int, period_s: float, old: REP.Repetition | None = None) -> None:
        self.rep = Q8Repetition(nb, period_s, None, new_slot=self.new_slot)
        self.rep.quiet_s, self.rep.frozen_s = (old.quiet_s, old.frozen_s) if old is not None else self.quiet
        self._form()

    def cycle(self, start_f: float, period_f: float, lock: float, kicks: list[int], cyc: tuple = None,
              nxt: tuple = None, at: int | None = None) -> None:
        """One ended cycle: start (frames), period, the lock at its start, the kick event frames; cyc = (its start
        frame, back) and nxt = (the next cycle's call frame, back), for the pointer step; at = the C call's trace index
        (the kick gate, when decisions were given)."""
        rejected = None
        if self.rej is not None:
            if at is None:
                raise ValueError("the kick gate needs the C call's trace index (at)")
            rejected = self.rej.upto(at)
        whole = nxt is None   # no next report given: a whole cycle (contiguous)
        if cyc is None:
            cyc = (int(round(start_f)), float(round(start_f) - start_f))
        if nxt is None:
            nxt = (cyc[0] + int(round(period_f)), cyc[1] + round(period_f) - period_f)
        period_s = period_f / FPS
        ev = {"start": start_f, "period": period_f, "on_lock": True, "frozen": False, "novelty": False,
              "formed": False, "scored": None, "hits": None}
        self.log.append(ev)
        if lock > 0 and not RR.same_family(period_f, lock):
            ev["on_lock"] = False
            if self.rep is not None:
                hit = bool(REP.cycle_hits(np.asarray(kicks, float) / FPS, start_f / FPS, period_s,
                                          REP.n_bins(period_s)).any())
                if self.rep.silence(hit, period_s) == "reset":
                    self._form()
                    ev["formed"] = True
                self.cc.skip(self.rep.nb, self._step(cyc, nxt, self.cycle_f))   # off the lock: S3's cycle_
            return
        lock_s = lock / FPS if lock > 0 else None   # S3 follows the lock (Repetition.remap, RhythmSignals::followLock)
        if self.rep is None:
            nb = REP.n_bins(period_s)
            if nb > X.MAX_BINS:
                return
            self.cycle_f = period_f
            self._activate(nb, period_s)
            self.rep.follow_lock(lock_s)
            ev["formed"] = True
        elif abs(np.float32(period_f) / np.float32(self.cycle_f) - np.float32(1.0)) > np.float32(1e-3):
            self.cycle_f = period_f
            self.anchor = None      # S3's bins change: the pointers re-anchor (RhythmSignals::s3Remap)
            how = self.rep.remap(period_s, lock_s=lock_s)
            ev["remap"] = how
            if self.rep.nb > X.MAX_BINS:
                nb = REP.n_bins(period_s)
                if how == "reset" or nb > X.MAX_BINS:
                    self.quiet = (self.rep.quiet_s, self.rep.frozen_s)
                    self.rep = None
                    self.cc.reset()
                    return
                self._activate(nb, period_s, self.rep)
                self.rep.follow_lock(lock_s)
                ev["formed"] = True
            elif how == "reset":
                self._form()
                ev["formed"] = True
        rep = self.rep
        # a cycle cut short by the next start learns its heard bins only (RhythmSignals::heardBins, plan 4.7)
        end_f, nh = X.heard_window(cyc, None if whole else nxt, period_f, rep.nb)
        in_cycle, hits = X.cycle_window(kicks, start_f, period_f, rep.nb, end_f, nh)
        a, b = rep.alpha.copy(), rep.beta.copy()
        if rejected is None:
            o = rep.step(hits, None, nh=nh)
        else:
            conf = REP.cycle_conf(np.asarray(in_cycle, float) / FPS, [k not in rejected for k in in_cycle],
                                  start_f / FPS, period_s, rep.nb, end_f / FPS, nh)
            o = rep.step(hits, conf, nh=nh)
        ev.update(novelty=o["novelty"], frozen=o["frozen"], hits=hits, new_slot=o["new_slot"], keep=o.get("keep"),
                  nh=nh)
        if o["reset"]:
            self._form()
            ev["formed"] = True
        if o["frozen"]:
            self.cc.skip(rep.nb, self._step(cyc, nxt, period_f))
            return
        if o["new_slot"]:
            a, b = np.zeros_like(a), np.zeros_like(b)   # a new section from this cycle: nothing predicted it
        ev["scored"] = self.cc.cycle(hits, a, b, period_f, o["novelty"], self._step(cyc, nxt, period_f), o.get("keep"),
                                     nh)
        ev["close"] = self.cc.close


def _exact(cc: R.CycleChoiceRef) -> bool:
    for c in cc.cands:
        if c is None:
            continue
        for v in (c.a, c.b):
            q = v * 256.0
            if not np.all(np.abs(q - np.round(q)) < 1e-6):
                return False
    return True


def _rel(a: float, b: float, tol: float = SUM_TOL) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def _nan_eq(a: float, b: float, tol: float = SUM_TOL) -> bool:
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return _rel(a, b, tol)


def compare_state(d: Dump, rp: Replay) -> list:
    """The dumped state against the reference's after the same cycle call (counts exact)."""
    bad = []
    cc = rp.cc
    active = rp.rep is not None
    if d.active != active:
        return [("active", d.active, active)]
    if not active:
        return bad
    if d.nb != rp.rep.nb:
        return [("nb", d.nb, rp.rep.nb)]
    for k, (c, rc) in enumerate(zip(d.cands, cc.cands)):
        if c.on != (rc is not None):
            bad.append((f"cand{k} on", c.on, rc is not None))
            continue
        if rc is None:
            continue
        if c.n != rc.n or c.ptr != rc.ptr:
            bad.append((f"cand{k} n/ptr", (c.n, c.ptr), (rc.n, rc.ptr)))
        if not (np.array_equal(c.a, rc.a) and np.array_equal(c.b, rc.b)):
            i = int(np.flatnonzero((c.a != rc.a) | (c.b != rc.b))[0])
            bad.append((f"cand{k} counts", i, (c.a[i], c.b[i]), (rc.a[i], rc.b[i])))
        if not (_rel(c.M, cc.M[k + 1]) and _rel(c.D, cc.D[k + 1])):
            bad.append((f"cand{k} sums", (c.M, c.D), (cc.M[k + 1], cc.D[k + 1])))
    if not (_rel(d.M0, cc.M[0]) and _rel(d.D0, cc.D[0])):
        bad.append(("1x sums", (d.M0, d.D0), (cc.M[0], cc.D[0])))
    if d.chosen != cc.chosen or d.challenger != cc.challenger or not all(_rel(x, y) for x, y in zip(d.leads, cc.leads)):
        bad.append(("choice", (d.chosen, d.leads), (cc.chosen, cc.leads)))
    return bad


def replay(run: X.Run, sig: Path, dump_path: Path) -> dict:
    fields = cc_fields(sig)
    dumps = read_dump(dump_path)
    rp = Replay(decisions=run.decisions)
    kicks: list[int] = []
    pk = 0
    prev = None
    out = {"cycles": 0, "compared": 0, "inexact": 0, "adopted": 0, "mismatch": [], "field_mismatch": [],
           "chosen_bar": 0, "formed": 0, "dumps": len(dumps), "log": rp.log}
    ci = 0
    first_lock = X.first_lock_tracker()   # S3's lock for a cycle: S1's lock in force at its start (rhythm_xref)
    for i, ((kind, ins, o), fw) in enumerate(zip(run.trace, fields, strict=True)):
        fl = first_lock(kind, ins, o)
        if kind == "F":
            if o[X.O_KICKS] > pk:
                kicks.append(int(ins[0]))
            pk = o[X.O_KICKS]
            continue
        if kind != "C":
            continue
        frame, back, period = int(ins[0]), float(ins[1]), float(ins[2])
        if prev is not None:
            out["cycles"] += 1
            rp.cycle(prev[0] - prev[1], prev[2], prev[3], kicks, (prev[0], prev[1]), (frame, back), at=i)
        prev = (frame, back, period, X.cycle_lock(fl, frame, back, o))
        d = dumps[ci]
        ci += 1
        if d.frame != frame:
            out["mismatch"].append((i, "dump frame", d.frame, frame))
            continue
        out["chosen_bar"] += d.chosen != 0
        if not (_exact(rp.cc) and (rp.rep is None or X._q8_exact(rp.rep))):
            out["inexact"] += 1      # can't happen with the Q8 step; a failure if it does
        out["compared"] += 1
        ev = rp.log[-1] if rp.log else {}
        if (ev.get("close") and rp.rep is not None and d.active
                and R.CycleChoiceRef._key(d.chosen, d.leads) != R.CycleChoiceRef._key(rp.cc.chosen, rp.cc.leads)
                and rp.cc.adopt(d.chosen, d.leads)):
            out["adopted"] += 1
        bad = compare_state(d, rp)
        if bad:
            out["mismatch"].append((i, frame, bad[:3]))
        # the traced fields: ccm from the chosen candidate; the Fs from the sums
        nb = rp.rep.nb if rp.rep is not None else 0
        want = (rp.cc.chosen_mult(nb) if rp.rep is not None else 1.0, rp.cc.f(rp.cc.chosen), rp.cc.f(0))
        if not (_rel(fw[0], want[0], 1e-6) and _nan_eq(fw[1], want[1]) and _nan_eq(fw[2], want[2])):
            out["field_mismatch"].append((i, frame, fw, want))
    if ci != len(dumps):
        out["mismatch"].append(("dump rows", ci, len(dumps)))
    out["formed"] = sum(e["formed"] for e in rp.log)
    return out


def failures(x: dict) -> list[str]:
    f = []
    if x["mismatch"]:
        f.append(f"cycle choice differs from the reference ({len(x['mismatch'])}): {x['mismatch'][:3]}")
    if x["field_mismatch"]:
        f.append(f"traced fields differ ({len(x['field_mismatch'])}): {x['field_mismatch'][:3]}")
    if x["inexact"]:
        f.append(f"the reference's counts left the Q8 grid on {x['inexact']} cycles")
    if x["adopted"] > ADOPT_MAX:
        f.append(f"the chip's choice was a float-precision alternative on {x['adopted']} decisions (> {ADOPT_MAX})")
    return f


# --- L4 ------------------------------------------------------------------------------------------------------------


def l4_check(on: dict[str, Path], off: dict[str, Path], ps_dump: tuple[Path, Path] | None = None) -> dict:
    """With the cycle choice off (--no-cycle-choice=1) every other output is byte-identical: the harness rows without
    its 3 columns, the trace without its 3 fields, the pattern dump, the frame dump, the acf trace (and the
    pattern-sequence dump when given)."""
    def rows(path):  # noqa: E306
        lines = Path(path).read_text().splitlines()
        head = lines[0].split(",")
        keep = [i for i, c in enumerate(head) if c not in CC_COLUMNS]
        return [",".join(ln.split(",")[i] for i in keep) for ln in lines]

    def trace(path):  # noqa: E306
        out = []
        for ln in Path(path).read_text().splitlines():
            head, tail = ln.split("|")
            t = tail.split(",")
            out.append(head + "|" + ",".join(t[:TRACE_AT] + t[TRACE_AT + 3:]))
        return out
    r = {"rows_identical": rows(on["rows"]) == rows(off["rows"]),
         "trace_identical": trace(on["sig"]) == trace(off["sig"])}
    for k in ("pat", "frames", "acf"):
        r[f"{k}_identical"] = Path(on[k]).read_bytes() == Path(off[k]).read_bytes()
    if ps_dump is not None:
        r["psdump_identical"] = ps_dump[0].read_bytes() == ps_dump[1].read_bytes()
    r["choice_on"] = any(not math.isnan(f[2]) for f in cc_fields(on["sig"]))
    r["choice_off"] = all(f[0] == 1.0 and math.isnan(f[1]) and math.isnan(f[2]) for f in cc_fields(off["sig"]))
    return r


# --- mutants (plan 3.3): wrong variants of the reference that the replay must catch ---------------------------------


class _patch(X._patch):
    pass


def mutant_failures(run: X.Run, sig: Path, dump_path: Path, name: str) -> list[str]:
    if name == "no_snap":
        with _patch(R, "segment_snap", lambda h, p: h.copy()):
            return failures(replay(run, sig, dump_path))
    if name == "frozen_not_advanced":
        orig = Replay.cycle

        def cyc(self, *a, **k):
            adv = self.cc.advance
            self.cc.advance = lambda bins: None
            try:
                return orig(self, *a, **k)
            finally:
                self.cc.advance = adv
        with _patch(Replay, "cycle", cyc):
            return failures(replay(run, sig, dump_path))
    if name == "peak_min_0.5":
        with _patch(R, "PEAK_MIN", 0.5):
            return failures(replay(run, sig, dump_path))
    if name == "tau_8s":
        with _patch(R, "TAU_S", 8.0):
            return failures(replay(run, sig, dump_path))
    if name == "pointer_rounds_each_step":
        with _patch(R, "POINTER", "anchored"), _patch(R, "ANCHORED", False):
            return failures(replay(run, sig, dump_path))
    if name == "pointer_anchored":
        with _patch(R, "POINTER", "anchored"):
            return failures(replay(run, sig, dump_path))
    if name == "scores_every_hit":
        with _patch(R, "SCORE_KEPT", False):
            return failures(replay(run, sig, dump_path))
    if name == "learns_unheard_bins":
        with _patch(REP, "HEARD_ONLY", False):
            return failures(replay(run, sig, dump_path))
    raise KeyError(name)


MUTANTS = {
    "no_snap": "no +-1-bin snap before a candidate learns",
    "frozen_not_advanced": "the pointers don't move on frozen or off-lock cycles",
    "peak_min_0.5": "predicted hits read at p >= 0.5, not 0.4",
    "tau_8s": "the F sums decay with 8 s, not 16 s",
    "pointer_rounds_each_step": "the pointer step rounded on its own, no carry (before 2026-12-07)",
    "pointer_anchored": "the pointer from an anchor re-set at every change of S3's cycle (2026-12-07 to 12-08)",
    "scores_every_hit": "the choice scores the hits the kick gate dropped too (before 2026-12-07)",
    "learns_unheard_bins": "a cycle cut short by the next start learns its whole window (before 2026-12-08)",
}
