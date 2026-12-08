"""The chip's S3 (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.7, the section memory; with the kick gate, 4.25) against its
reference on a harness run, bin for bin (L3), its mutants, and the --s3-dump reader the studies use.

The harness dumps S3's state after every cycle call (--s3-dump: whether it is active, its bins, its cycle and every
bin's exact Q8 counts). This module replays the same cycles with S3's reference (repetition.Q8Repetition, driven as
rhythm_xref drives it: the firmware's cycles, lock and kick events, and the kick gate on the chip's kick-evidence
decisions as of each cycle call) in RhythmSignals::scoreCycle's order, and compares after every cycle call: active,
the bin count and every count, exactly. rhythm_xref.replay_section_memory compares the traced repPred and repN; this
compares the state they come from.

Exact, with no state taken from the chip: Q8Repetition floors after every division as the chip's integer counts do,
so every count equals the chip's. Firmware-only by design, as for S3 (rhythm_xref): single precision, the 88-bin cap.

Until 2026-12-08 this was cycle_choice_xref (S3 beside the cycle choice, from --cc-dump) and pattern_sequence_xref
(S3 beside the pattern-sequence table, from --ps-dump); both structures were removed then (plan section 9).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

import repetition as REP
import rhythm_ref as RR
import rhythm_xref as X

FPS = 62.5


@dataclass
class Dump:
    frame: int
    back: float
    period: float
    active: bool
    nb: int
    cycle: float
    s3a: np.ndarray     # Q8 / 256: whole cycles
    s3b: np.ndarray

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
        head, counts = line.split("|")
        h = head.split(",")
        a, b = _counts(counts)
        out.append(Dump(frame=int(float(h[0])), back=float(h[1]), period=float(h[2]), active=h[3] == "1",
                        nb=int(h[4]), cycle=float(h[5]), s3a=a, s3b=b))
    return out


class Replay:
    """S3 (Q8Repetition) over the firmware's cycles, as RhythmSignals::scoreCycle orders them. rep None = S3 inactive.
    log: per ended cycle, what happened (on the lock, formed, remap, frozen, novelty, new slot, the hits, the kick
    gate's verdicts, the heard bins, repPred)."""

    def __init__(self, new_slot: bool = False, decisions: list | None = None):
        self.rep: REP.Repetition | None = None
        self.new_slot = new_slot    # S3 with the section reset on a new slot (repetition.Repetition; offline only)
        # The kick gate (plan 4.25): the chip's kick-evidence decisions (rhythm_xref.kick_decisions of its trace); each
        # cycle() then names its C call's trace index (`at`), and an event is confirmed unless rejected by then. None:
        # every event confirmed (the gate keeps every bin: S3 before the gate, and any non-kick stream).
        self.rej = X.Rejections(decisions) if decisions is not None else None
        self.quiet = (0.0, 0.0)
        self.cycle_f = 0.0          # S3's cycle_ (frames, float32 as on the chip): set where the chip sets it
        self.log: list[dict] = []

    def _activate(self, nb: int, period_s: float, old: REP.Repetition | None = None) -> None:
        self.rep = REP.Q8Repetition(nb, period_s, None, new_slot=self.new_slot)
        self.rep.quiet_s, self.rep.frozen_s = (old.quiet_s, old.frozen_s) if old is not None else self.quiet

    def cycle(self, start_f: float, period_f: float, lock: float, kicks: list[int], cyc: tuple | None = None,
              nxt: tuple | None = None, at: int | None = None) -> None:
        """One ended cycle: start (frames), period, the lock at its start, the kick event frames; cyc = (its start
        frame, back) and nxt = (the next cycle's call frame, back), the next start ending it (a cycle cut short by it
        learns its heard bins only: RhythmSignals::heardBins, plan 4.7; None: a whole cycle); at = the C call's trace
        index (the kick gate, when decisions were given)."""
        rejected = None
        if self.rej is not None:
            if at is None:
                raise ValueError("the kick gate needs the C call's trace index (at)")
            rejected = self.rej.upto(at)
        if cyc is None:
            cyc = (int(round(start_f)), float(round(start_f) - start_f))
        period_s = period_f / FPS
        ev = {"start": start_f, "period": period_f, "on_lock": True, "frozen": False, "novelty": False,
              "formed": False, "remap": None, "hits": None, "rep": float("nan")}
        self.log.append(ev)
        if lock > 0 and not RR.same_family(period_f, lock):
            ev["on_lock"] = False
            if self.rep is not None:
                hit = bool(REP.cycle_hits(np.asarray(kicks, float) / FPS, start_f / FPS, period_s,
                                          REP.n_bins(period_s)).any())
                ev["formed"] = self.rep.silence(hit, period_s) == "reset"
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
            how = self.rep.remap(period_s, lock_s=lock_s)
            ev["remap"] = how
            if self.rep.nb > X.MAX_BINS:
                nb = REP.n_bins(period_s)
                if how == "reset" or nb > X.MAX_BINS:
                    self.quiet = (self.rep.quiet_s, self.rep.frozen_s)
                    self.rep = None
                    return
                self._activate(nb, period_s, self.rep)
                self.rep.follow_lock(lock_s)
                ev["formed"] = True
            elif how == "reset":
                ev["formed"] = True
        rep = self.rep
        end_f, nh = X.heard_window(cyc, nxt, period_f, rep.nb)
        in_cycle, hits = X.cycle_window(kicks, start_f, period_f, rep.nb, end_f, nh)
        if rejected is None:
            o = rep.step(hits, None, nh=nh)
        else:
            conf = REP.cycle_conf(np.asarray(in_cycle, float) / FPS, [k not in rejected for k in in_cycle],
                                  start_f / FPS, period_s, rep.nb, end_f / FPS, nh)
            o = rep.step(hits, conf, nh=nh)
        ev.update(novelty=o["novelty"], frozen=o["frozen"], hits=hits, new_slot=o["new_slot"], keep=o.get("keep"),
                  nh=nh, rep=o["rep"])
        if o["reset"]:
            ev["formed"] = True


def compare_state(d: Dump, rp: Replay) -> list:
    """The dumped state against the reference's after the same cycle call (counts exact)."""
    active = rp.rep is not None
    if d.active != active:
        return [("active", d.active, active)]
    if not active:
        return []
    if d.nb != rp.rep.nb:
        return [("nb", d.nb, rp.rep.nb)]
    if not (np.array_equal(d.s3a, rp.rep.alpha) and np.array_equal(d.s3b, rp.rep.beta)):
        i = int(np.flatnonzero((d.s3a != rp.rep.alpha) | (d.s3b != rp.rep.beta))[0])
        return [("counts", i, (d.s3a[i], d.s3b[i]), (rp.rep.alpha[i], rp.rep.beta[i]))]
    return []


def replay(run: X.Run, dump_path: Path) -> dict:
    """Replay a harness run (rhythm_xref.load) against its --s3-dump. Returns counts and the first mismatches."""
    dumps = read_dump(dump_path)
    rp = Replay(decisions=run.decisions)
    kicks: list[int] = []
    pk = 0
    prev = None
    out = {"cycles": 0, "compared": 0, "active": 0, "inexact": 0, "mismatch": [], "dumps": len(dumps), "log": rp.log}
    ci = 0
    first_lock = X.first_lock_tracker()   # S3's lock for a cycle: S1's lock in force at its start (rhythm_xref)
    for i, (kind, ins, o) in enumerate(run.trace):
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
        if ci >= len(dumps):
            out["mismatch"].append((i, "dump rows", ci, len(dumps)))
            break
        d = dumps[ci]
        ci += 1
        if d.frame != frame:
            out["mismatch"].append((i, "dump frame", d.frame, frame))
            continue
        if rp.rep is not None and not X._q8_exact(rp.rep):
            out["inexact"] += 1      # can't happen with the Q8 step; a failure if it does
        out["compared"] += 1
        out["active"] += d.active
        bad = compare_state(d, rp)
        if bad:
            out["mismatch"].append((i, frame, bad[:3]))
    if ci != len(dumps):
        out["mismatch"].append(("dump rows", ci, len(dumps)))
    return out


def failures(x: dict) -> list[str]:
    f = []
    if x["mismatch"]:
        f.append(f"S3 differs from the reference ({len(x['mismatch'])}): {x['mismatch'][:3]}")
    if x["inexact"]:
        f.append(f"the reference's counts left the Q8 grid on {x['inexact']} cycles")
    return f


# --- mutants (plan 3.3): wrong variants of the reference that the replay must catch ---------------------------------


class _patch(X._patch):
    pass


def mutant_failures(run: X.Run, dump_path: Path, name: str) -> list[str]:
    if name == "no_snap":
        with _patch(REP, "snap", X._no_snap):
            return failures(replay(run, dump_path))
    if name == "learns_unheard_bins":
        with _patch(REP, "HEARD_ONLY", False):
            return failures(replay(run, dump_path))
    if name == "float_counts":
        with _patch(REP, "q8", lambda x: np.asarray(x, float)):
            return failures(replay(run, dump_path))
    raise KeyError(name)


MUTANTS = {
    "no_snap": "no +-1-bin snap before learning",
    "learns_unheard_bins": "a cycle cut short by the next start learns its whole window (before 2026-12-08)",
    "float_counts": "counts kept in float, not floored to the chip's Q8 after each division",
}
