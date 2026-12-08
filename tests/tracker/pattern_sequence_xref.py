"""The chip's pattern-sequence table against its reference on a harness run (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.18,
L3), and its L4 check.

The harness traces every call into RhythmSignals (--signals-trace; the table's fields follow the 12 the mirror reads)
and dumps, after every cycle call, S3's 1x p and the table's predictions at horizons 1, 2 and 4 (--ps-dump). This
module replays the same cycles with the reference (pattern_sequence_ref.TableRef: M1's BarSequence with S3's rules)
beside S3's own reference (repetition.Repetition, driven as rhythm_xref.replay_section_memory drives it: the
firmware's cycles, lock and kick events), and compares after every cycle call: the table's repPred, the choice, the
patterns stored, the last cycle's pattern, and every dumped prediction.

Exact (2026-12-07): S3 is cycle_choice_ref.Q8Repetition and the table's reference floors after every division as the
chip's integer counts do (pattern_sequence_ref's q8 step), so every count equals the chip's and the fields and dumped
probabilities compare within PRED_TOL (float32 against float64) on every cycle; a count off the Q8 grid fails. Until then
the reference halved and divided in float and the comparison relaxed to Q8_TOL (0.02) after the first such division.
Firmware-only by design, as for S3 (rhythm_xref): single precision, the 88-bin cap.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import cycle_choice_ref as CR
import pattern_sequence_ref as R
import repetition as REP
import rhythm_ref as RR
import rhythm_xref as X

FPS = 62.5
N_PS_FIELDS = 4      # trace: ps_pred, choice, stored, last (after the mirror's 12)
PRED_TOL = 1e-4      # a dumped probability or repPred, float32 against float64, counts exact in Q8


def ps_fields(sig: Path) -> list[tuple]:
    """The table's fields of every trace line: (ps_pred or nan, choice, stored, last)."""
    out = []
    for line in Path(sig).read_text().splitlines():
        o = line.split("|")[1].split(",")
        if len(o) < 12 + N_PS_FIELDS:
            raise ValueError(f"trace line without the table's fields: {line[:80]}")
        out.append((float(o[12]), int(o[13]), int(o[14]), int(o[15])))
    return out


@dataclass
class Dump:
    frame: int
    back: float
    period: float
    active: bool
    nb: int
    cycle: float
    choice: int
    stored: int
    last: int
    p1: np.ndarray
    ph: dict = field(default_factory=dict)     # h -> p (absent: no prediction)


def read_dump(path: Path) -> list[Dump]:
    out = []
    for line in Path(path).read_text().splitlines():
        parts = line.split("|")
        h = parts[0].split(",")
        vec = [np.array([float(x) for x in p.split(",")]) if p else None for p in parts[1:]]
        d = Dump(frame=int(float(h[0])), back=float(h[1]), period=float(h[2]), active=h[3] == "1", nb=int(h[4]),
                 cycle=float(h[5]), choice=int(h[6]), stored=int(h[7]), last=int(h[8]),
                 p1=vec[0] if vec[0] is not None else np.zeros(0))
        for hz, v in zip(R.HORIZONS, vec[1:]):
            if v is not None:
                d.ph[hz] = v
        out.append(d)
    return out


def _close(a: float, b: float, tol: float) -> bool:
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= tol * max(1.0, abs(a))


class Replay:
    """S3 (Repetition) and the table (TableRef) over the firmware's cycles, as RhythmSignals::scoreCycle orders them.
    State mirrors what the chip holds: rep None = S3 inactive; the table object survives a deactivation (the chip's
    is untouched until S3's reset at the reactivation)."""

    def __init__(self, new_slot: bool = False, decisions: list | None = None):
        self.rep: REP.Repetition | None = None
        self.table: R.TableRef | None = None
        self.new_slot = new_slot    # S3 with the section reset on a new slot (repetition.Repetition; offline only)
        # the kick gate (plan 4.25; cycle_choice_xref.Replay's): the chip's kick-evidence decisions, or None (every
        # event confirmed)
        self.rej = X.Rejections(decisions) if decisions is not None else None
        self.quiet = (0.0, 0.0)
        self.ps = math.nan
        self.log: list[dict] = []   # per ended cycle: start (frames), period, what happened

    def fields(self) -> tuple:
        t = self.table
        return (self.ps, 1 if t is None else t.choice, 0 if t is None else t.stored, -1 if t is None else t.last)

    def _activate(self, nb: int, period_s: float, old: REP.Repetition | None = None) -> None:
        self.rep = CR.Q8Repetition(nb, period_s, None, new_slot=self.new_slot)
        self.rep.quiet_s, self.rep.frozen_s = (old.quiet_s, old.frozen_s) if old is not None else self.quiet
        self.table = R.TableRef(nb, period_s)      # S3's reset resets the table

    def cycle(self, start_f: float, period_f: float, lock: float, kicks: list[int], at: int | None = None,
              cyc: tuple | None = None, nxt: tuple | None = None) -> None:
        """Score and learn one ended cycle (at: the C call's trace index, for the kick gate; cyc, nxt: this cycle's and
        the next one's reports (frame, back), the next start ending it: a cycle cut short by it learns its heard bins
        only, and the table skips it (RhythmSignals::heardBins, plan 4.7); None: a whole cycle)."""
        rejected = None
        if self.rej is not None:
            if at is None:
                raise ValueError("the kick gate needs the C call's trace index (at)")
            rejected = self.rej.upto(at)
        self.ps = math.nan
        period_s = period_f / FPS
        ev = {"start": start_f, "period": period_f, "on_lock": True, "scored": False, "novelty": False,
              "reset": False, "remap": None, "rep": math.nan, "ps": math.nan, "j": None}
        self.log.append(ev)
        if lock > 0 and not RR.same_family(period_f, lock):
            ev["on_lock"] = False
            if self.rep is not None:
                self.rep.silence(bool(REP.cycle_hits(np.asarray(kicks, float) / FPS, start_f / FPS, period_s,
                                                     REP.n_bins(period_s)).any()), period_s)
            if self.table is not None:
                self.table.break_chain()
            return
        lock_s = lock / FPS if lock > 0 else None   # S3 follows the lock (Repetition.remap, RhythmSignals::followLock)
        if self.rep is None:
            nb = REP.n_bins(period_s)
            if nb > X.MAX_BINS:
                return
            self._activate(nb, period_s)
            self.rep.follow_lock(lock_s)
        elif abs(period_f / (self.rep.cycle_s * FPS) - 1.0) > 1e-3:
            old_nb, old_s = self.rep.nb, self.rep.cycle_s
            how = self.rep.remap(period_s, lock_s=lock_s)
            ev["remap"] = how
            if self.rep.nb > X.MAX_BINS:
                nb = REP.n_bins(period_s)
                if how == "reset" or nb > X.MAX_BINS:
                    self.quiet = (self.rep.quiet_s, self.rep.frozen_s)
                    self.rep = None              # deactivated: the chip's table keeps its state until reactivation
                    return
                self._activate(nb, period_s, self.rep)
                self.rep.follow_lock(lock_s)
            elif how == "remap":
                # S3's cycle length drifts within 4% between remaps (Repetition.remap's "same" keeps the new
                # length, as RhythmSignals::s3Remap does): the table remaps from S3's length, as the chip's does
                assert self.table.bs.nb == old_nb, (self.table.bs.nb, old_nb)
                self.table.bs.bar_s = old_s
                self.table.remap(period_s, self.rep.nb)
            elif how == "reset":
                self.table.reset(self.rep.nb, period_s)
        rep = self.rep
        if cyc is None:
            cyc = (int(round(start_f)), float(round(start_f) - start_f))
        end_f, nh = X.heard_window(cyc, nxt, period_f, rep.nb)
        in_cycle, hits = X.cycle_window(kicks, start_f, period_f, rep.nb, end_f, nh)
        r = R.base_rate(rep)
        if rejected is None:
            o = rep.step(hits, None, nh)
        else:
            o = rep.step(hits, REP.cycle_conf(np.asarray(in_cycle, float) / FPS, [k not in rejected for k in in_cycle],
                                              start_f / FPS, period_s, rep.nb, end_f / FPS, nh), nh)
        ev.update(reset=o["reset"], novelty=o["novelty"], scored=o["scored"], rep=o["rep"], nh=nh)
        if o["reset"]:
            self.table.reset(rep.nb, rep.cycle_s)
        if o["frozen"]:
            return
        # the table's patterns count whole cycles: a truncated one is neither scored nor learned there, and the chain
        # breaks (RhythmSignals::scoreCycle, 2026-12-08)
        whole = nh >= rep.nb or not REP.HEARD_ONLY
        if o["scored"] and whole:
            self.ps = self.table.score(o["score_hits"], r)   # the kept hits S3 was scored on
        ev["ps"] = self.ps
        self.table.choose(o["rep"], self.ps, o["novelty"])
        if not whole:
            self.table.break_chain()
            return
        ev["j"] = self.table.learn(hits, o["keep"] if rejected is not None else None)


def replay(run: X.Run, sig: Path, dump_path: Path | None) -> dict:
    """Replay a harness run (rhythm_xref.load) and compare. Returns counts and the first mismatches."""
    fields = ps_fields(sig)
    dumps = read_dump(dump_path) if dump_path else None
    rp = Replay(decisions=run.decisions)
    kicks: list[int] = []
    pk = 0
    prev = None
    out = {"cycles": 0, "scored_fw": 0, "scored_ref": 0, "field_mismatch": [], "pred_mismatch": [],
           "inexact_cycles": 0, "chosen_table": 0, "max_stored": 0, "dumps": 0, "log": rp.log}
    ci = 0
    diverged, life = False, None   # sticky per table lifetime (a reset makes a new BarSequence): see the parity test
    first_lock = X.first_lock_tracker()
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
            rp.cycle(prev[0] - prev[1], prev[2], prev[3], kicks, at=i, cyc=(prev[0], prev[1]), nxt=(frame, back))
        prev = (frame, back, period, X.cycle_lock(fl, frame, back, o))
        if rp.table is not None and id(rp.table.bs) != life:
            life, diverged = id(rp.table.bs), False
        diverged = not (all(X._q8_exact(_as_rep(a, b)) for a, b in _counts(rp))
                        and (rp.rep is None or X._q8_exact(rp.rep)))
        exact = not diverged
        out["inexact_cycles"] += not exact       # a failure (the q8 step keeps every count on the grid)
        tol = PRED_TOL
        ref = rp.fields()
        out["scored_fw"] += not math.isnan(fw[0])
        out["scored_ref"] += not math.isnan(ref[0])
        out["chosen_table"] += fw[1] == 2
        out["max_stored"] = max(out["max_stored"], fw[2])
        if not (_close(fw[0], ref[0], tol) and tuple(fw[1:]) == tuple(ref[1:])):
            out["field_mismatch"].append((i, frame, fw, ref, exact))
        if dumps is not None:
            d = dumps[ci]
            ci += 1
            out["dumps"] += 1
            out["pred_mismatch"] += _compare_dump(d, rp, frame, tol)
    if dumps is not None and ci != len(dumps):
        out["pred_mismatch"].append(("dump rows", ci, len(dumps)))
    return out


def _counts(rp: Replay):
    t = rp.table
    return [] if t is None else list(zip(t.bs.alpha, t.bs.beta))


def _as_rep(a, b):
    r = REP.Repetition(len(a), 1.0, None)
    r.alpha, r.beta = a, b
    return r


def _compare_dump(d: Dump, rp: Replay, frame: int, tol: float) -> list:
    bad = []
    active = rp.rep is not None
    if d.frame != frame or d.active != active:
        return [(frame, "frame/active", d.frame, d.active, active)]
    if not active:
        return bad
    if d.nb != rp.rep.nb:
        return [(frame, "nb", d.nb, rp.rep.nb)]
    if not np.allclose(d.p1, rp.rep.p(), atol=tol, rtol=0):
        bad.append((frame, "1x p", float(np.abs(d.p1 - rp.rep.p()).max())))
    for h in R.HORIZONS:
        want = rp.table.predict(h) if rp.table is not None else None
        got = d.ph.get(h)
        if (want is None) != (got is None):
            bad.append((frame, f"h{h} presence", got is not None, want is not None))
        elif want is not None and not np.allclose(got, want, atol=tol, rtol=0):
            bad.append((frame, f"h{h}", float(np.abs(got - want).max())))
    return bad


def failures(x: dict) -> list[str]:
    f = []
    if x["field_mismatch"]:
        f.append(f"table fields differ from the reference ({len(x['field_mismatch'])}): {x['field_mismatch'][:3]}")
    if x["scored_fw"] != x["scored_ref"]:
        f.append(f"table scored {x['scored_fw']} cycles, the reference {x['scored_ref']}")
    if x["pred_mismatch"]:
        f.append(f"predictions differ ({len(x['pred_mismatch'])}): {x['pred_mismatch'][:3]}")
    if x["inexact_cycles"]:
        f.append(f"the references' counts left the Q8 grid on {x['inexact_cycles']} cycles")
    return f


# --- L4 -----------------------------------------------------------------------------------------------------------


def l4_check(on: dict[str, Path], off: dict[str, Path]) -> dict:
    """With the table off (--no-pattern-sequence=1) every other output is byte-identical: the harness rows but the
    table's 2 columns, the trace but the table's 4 fields, the pattern dump, the frame dump and the acf trace."""
    def rows(path):  # noqa: E306
        lines = Path(path).read_text().splitlines()
        drop = {i for i, c in enumerate(lines[0].split(",")) if c in ("ps_pred", "ps_choice")}
        return [",".join(v for i, v in enumerate(ln.split(",")) if i not in drop) for ln in lines]

    def trace(path):  # noqa: E306
        out = []
        for ln in Path(path).read_text().splitlines():
            head, tail = ln.split("|")
            out.append(head + "|" + ",".join(tail.split(",")[:12]))
        return out
    r = {"rows_identical": rows(on["rows"]) == rows(off["rows"]),
         "trace_identical": trace(on["sig"]) == trace(off["sig"])}
    for k in ("pat", "frames", "acf"):
        r[f"{k}_identical"] = Path(on[k]).read_bytes() == Path(off[k]).read_bytes()
    r["rows"] = len(rows(on["rows"]))
    # and the table really was on in one run and off in the other
    r["table_on"] = any(not math.isnan(f[0]) for f in ps_fields(on["sig"]))
    r["table_off"] = all(math.isnan(f[0]) and f[2] == 0 for f in ps_fields(off["sig"]))
    return r


# --- mutants (plan 3.3): wrong variants of the reference that the replay must catch -----------------------------


class _patch(X._patch):
    pass


def mutant_failures(run: X.Run, sig: Path, dump_path: Path | None, name: str) -> list[str]:
    import ceiling_study as CS
    if name == "sim_new_0.95":
        with _patch(CS.BarSequence.__init__, "__defaults__", (CS.PS_CLUSTERS, 0.95)):
            return failures(replay(run, sig, dump_path))
    if name == "peak_min_0.2":
        with _patch(CS, "PEAK_MIN", 0.2):
            return failures(replay(run, sig, dump_path))
    if name == "no_snap":
        with _patch(REP, "snap", X._no_snap):
            return failures(replay(run, sig, dump_path))
    if name == "chain_kept_off_lock":
        with _patch(R.TableRef, "break_chain", lambda self: None):
            return failures(replay(run, sig, dump_path))
    if name == "learns_unheard_bins":
        with _patch(REP, "HEARD_ONLY", False):
            return failures(replay(run, sig, dump_path))
    raise KeyError(name)


MUTANTS = {
    "sim_new_0.95": "a cycle founds a new pattern below F 0.95, not M1's 0.8 (0.7 changed nothing on A1-A13; the "
                    "driver parity test catches it)",
    "peak_min_0.2": "a stored pattern's hits read at p >= 0.2, not M1's 0.4 (few A1-A13 cycles hold a stored p near "
                    "a threshold: 0.5 changed nothing once a cut cycle learned only its heard bins and 0.6 nothing once "
                    "source 2 was each frame's level, 2026-12-08; 0.2 changes A4, A11, A12 and A13; the driver parity "
                    "test catches 0.5)",
    "no_snap": "no +-1-bin snap before learning (S3's and BarSequence's)",
    "chain_kept_off_lock": "a cycle off the lock doesn't break the chain",
    "learns_unheard_bins": "a cycle cut short by the next start is learned over its whole window, the table's too "
                           "(before 2026-12-08)",
}
