"""The chip's kick evidence against its reference on a harness run (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.25, L3), its
L4 check, R3 on its fields, and the chip-side mutants.

The harness traces every RhythmSignals call (--signals-trace). The onFrame line's inputs carry the 11 band means
after the four the mirror reads, and its outputs carry the kick evidence's 8 fields after the mirror's 12:
decided, confirmed and abstained totals, the last decided event's frame (-1 before one), P (Q8 dB), n, the flag and
kcf. This module replays the onFrame calls:
- the kick events come from the mirror's own picker (rhythm_signals_ref, whose events L3 already holds to the chip's);
- the levels and decisions come from kick_evidence_ref, on the traced band means.
After every call it compares exactly: every integer, and kcf within 1e-6. No state is taken from the chip.
"""

from __future__ import annotations

import math
from pathlib import Path

import kick_evidence_ref as R
import rhythm_signals_ref as M
import rhythm_xref as X

KE_AT = 12            # the kick evidence's 8 trace fields: after the mirror's 12 (the table's 4 and the choice's 3
                     # sat between until 2026-12-08)
KE_N = 8
KE_COLUMNS = ("kick_conf_share", "kick_p_db")
CONF_TOL = 1e-6
NAMES = ("decided", "confirmed", "abstained", "last_frame", "p", "n", "kick", "conf")


def ke_fields(sig: Path) -> list[tuple]:
    """The 8 kick-evidence fields of every trace line (kcf nan before the first decision)."""
    out = []
    for line in Path(sig).read_text().splitlines():
        o = line.split("|")[1].split(",")
        if len(o) < KE_AT + KE_N:
            raise ValueError(f"trace line without the kick evidence's fields: {line[:80]}")
        f = o[KE_AT:KE_AT + KE_N]
        out.append((int(f[0]), int(f[1]), int(f[2]), int(f[3]), int(f[4]), int(f[5]), int(f[6]), float(f[7])))
    return out


def _state(ke: R.KickEvidence) -> tuple:
    d = ke.last
    return (ke.decided, ke.confirmed, ke.abstained, d.frame if d else -1, d.p if d else 0, d.n if d else 0,
            int(d.kick) if d else 0, float(ke.conf) if ke.have_conf else math.nan)


def _same(a, b) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        return abs(a - b) <= CONF_TOL
    return a == b


def replay(sig: Path) -> dict:
    """Replay a trace's onFrame calls through the mirror's picker and the reference; compare after every call."""
    trace = M.parse_trace(sig)
    fields = ke_fields(sig)
    mirror, ke = M.RhythmSignals(), R.KickEvidence()
    bad = {n: 0 for n in NAMES}
    first: dict = {}
    calls = events = 0
    for k, ((kind, ins, _), chip) in enumerate(zip(trace, fields)):
        if kind != "F":
            continue
        if len(ins) != 4 + R.NB:
            raise ValueError(f"onFrame line {k} has {len(ins)} inputs, not {4 + R.NB}")
        before = mirror.kick_total
        mirror.on_frame(int(ins[0]), ins[1], ins[2], ins[3])
        ev = mirror.kick_total > before
        events += ev
        ke.push(int(ins[0]), ins[4:4 + R.NB], ev)
        calls += 1
        for n, a, b in zip(NAMES, chip, _state(ke)):
            if not _same(a, b):
                bad[n] += 1
                first.setdefault(n, (k, a, b))
    return {"calls": calls, "events": events, "decided": ke.decided, "confirmed": ke.confirmed,
            "abstained": ke.abstained, "mismatches": bad, "first": first}


def failures(x: dict) -> list[str]:
    out = [f"{n}: {c} calls differ, first {x['first'][n]}" for n, c in x["mismatches"].items() if c]
    if x["calls"] == 0:
        out.append("no onFrame calls")
    return out


def l4_check(on: dict[str, Path], off: dict[str, Path], dumps: tuple | None = None) -> dict:
    """With the kick evidence off (--no-kick-evidence=1) every other output is byte-identical: the harness rows
    without its 2 columns and the pattern lock signal's (plan 4.27: it reads the gated kick events), the trace without its 8 fields (inputs included), the pattern, frame and acf dumps, and
    any (on, off) dump pairs given."""
    def rows(path):  # noqa: E306
        lines = Path(path).read_text().splitlines()
        head = lines[0].split(",")
        keep = [i for i, c in enumerate(head) if c not in KE_COLUMNS + X.PL_COLUMNS]   # the lock reads gated kicks
        return [",".join(ln.split(",")[i] for i in keep) for ln in lines]

    def trace(path):  # noqa: E306
        out = []
        for ln in Path(path).read_text().splitlines():
            head, tail = ln.split("|")
            t = tail.split(",")
            out.append(head + "|" + ",".join(t[:KE_AT] + t[KE_AT + KE_N:]))
        return out
    r = {"rows_identical": rows(on["rows"]) == rows(off["rows"]),
         "trace_identical": trace(on["sig"]) == trace(off["sig"])}
    for k in ("pat", "frames", "acf"):
        r[f"{k}_identical"] = Path(on[k]).read_bytes() == Path(off[k]).read_bytes()
    for i, (a, b) in enumerate(dumps or ()):
        r[f"dump{i}_identical"] = Path(a).read_bytes() == Path(b).read_bytes()
    f_on, f_off = ke_fields(on["sig"]), ke_fields(off["sig"])
    r["evidence_on"] = bool(f_on) and f_on[-1][0] > 0
    r["evidence_off"] = all(f[:3] == (0, 0, 0) and f[3] == -1 and math.isnan(f[7]) for f in f_off)
    return r


def r3_check(base: dict[str, Path], bias0: dict[str, Path]) -> dict:
    """R3 (plan 4.4, 4.25): the kick evidence's fields on every onFrame line are byte-identical with the pattern bias
    at 0.3 (base) and at 0, as the events and the inputs are (rhythm_xref.r3_check)."""
    def fl(path):  # noqa: E306
        return [ln.split("|")[1].split(",")[KE_AT:KE_AT + KE_N] for ln in X._f_lines(path)]
    a, b = fl(base["sig"]), fl(bias0["sig"])
    return {"kick_evidence_identical": a == b,
            "first_difference": next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)}


# --- chip-side mutants: the recorded output corrupted, the replay must catch it --------------------------------------


def _corrupt(sig: Path, dst: Path, how: str) -> Path:
    """A copy of the trace with the first decided event's P one step off ("p_off_by_one") or its flag inverted
    ("flag_inverted"), on that line and every later line that still reports it."""
    lines = Path(sig).read_text().splitlines()
    target = None
    out = []
    for ln in lines:
        head, tail = ln.split("|")
        t = tail.split(",")
        if target is None and int(t[KE_AT]) > 0:
            target = t[KE_AT + 3]
        if target is not None and t[KE_AT + 3] == target:
            if how == "p_off_by_one":
                t[KE_AT + 4] = str(int(t[KE_AT + 4]) + 1)
            elif how == "flag_inverted":
                t[KE_AT + 6] = str(1 - int(t[KE_AT + 6]))
            else:
                raise KeyError(how)
        out.append(head + "|" + ",".join(t))
    Path(dst).write_text("\n".join(out) + "\n")
    return Path(dst)


CHIP_MUTANTS = ("p_off_by_one", "flag_inverted")


def chip_mutant_failures(sig: Path, tmp: Path, how: str) -> list[str]:
    return failures(replay(_corrupt(sig, Path(tmp) / f"sig_{how}.csv", how)))


def picked_decisions(files: dict[str, Path]) -> list[tuple]:
    """The R3 mutant: the reference fed the delivered (pattern-biased) onsets, the frame dump's pulse column, as its
    events, on the traced band means. Its decisions (frame, P, n, kick)."""
    import numpy as np
    pulse = np.genfromtxt(files["frames"], delimiter=",", names=True)["pulse"] > 0
    f = [(k, ins) for k, ins, _ in M.parse_trace(files["sig"]) if k == "F"]
    if len(f) != len(pulse):
        raise ValueError(f"{len(f)} onFrame calls against {len(pulse)} frame-dump rows")
    ke, out = R.KickEvidence(), []
    for (_, ins), ev in zip(f, pulse):
        out += [(d.frame, d.p, d.n, d.kick) for d in ke.push(int(ins[0]), ins[4:4 + R.NB], bool(ev))]
    return out


def r3_mutant_check(base: dict[str, Path], bias0: dict[str, Path]) -> bool:
    """True when the mutant that scores the picked onsets gives different decisions with the bias at 0.3 and at 0,
    so it fails R3."""
    return picked_decisions(base) != picked_decisions(bias0)
