"""The hi-hat grid's what-if (plan 4.16): the tracker re-run with its period candidates filtered by the chip's tatum.

Every run dumps the chip's own tau per frame (--tatum-dump: RhythmSignals' Tatum, Tatum.h) and its values at each
decision (--tatum-decisions: tau, tatumOk, agree, agree_t). With a mode, the harness filters the period candidates by
that tau at each snapshot (--tatum-filter: H1 = 1, H2 = 2, both = 3; Tatum::ok and Tatum::inVoteFamily). The high flux
is computed before any decision, so tau is the same in every run (test_tatum_harness checks it). Harness only: device
builds have no hook. Until 2026-12-24 tau came from the Python reference (tatum_ref, retired for the C++ port).

Used by the L2 tests (test_tatum_harness.py) and the L5 study (tatum_study.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

import rhythm_ref as RR
import rhythm_xref as X

FPS = 62.5
H1, H2 = 1, 2
MODES = {"off": 0, "H1": H1, "H2": H2, "both": H1 | H2}
WINDOW = 256              # Tatum::WINDOW: tau is absent until it is full
REDUCE_MAX = 80.0         # Tatum::REDUCE_MAX


@dataclass
class Variant:
    mode: int | None
    run: X.Run
    filt: np.ndarray | None     # the filter dump (structured), None with the hook off
    sframe: np.ndarray          # the frames of the chip's tau (RhythmSignals' clock)
    tau: np.ndarray             # its tau per frame, nan where absent
    dec: np.ndarray             # per decision: frame, g, tau, tatum_ok, agree, agree_t (nan where not measured)


def run_variant(exe: str, pcm: Path, d: Path, mode: int | None, extra=(), fps: float = 60.0,
                snare: bool = False) -> Variant:
    """One harness run with every dump rhythm_xref reads (frame dump exact) and the chip's tatum dumps; with a mode,
    the filter hook on at it (0: installed, filtering nothing: the L4 check); snare: also the nRF52840 configuration's
    snare dump (d/snare.csv, the chip's snare events for T3s)."""
    d.mkdir(parents=True, exist_ok=True)
    td, dd = d / "tau.csv", d / "tatum_dec.csv"
    args = ["--frame-features-exact=1", f"--tatum-dump={td}", f"--tatum-decisions={dd}", *extra]
    if snare:
        args.append(f"--snare-dump={d / 'snare.csv'}")
    fd = None
    if mode is not None:
        fd = d / "filter.csv"
        args += [f"--tatum-filter={mode}", f"--tatum-filter-dump={fd}"]
    files = X.harness(exe, pcm, d, args, fps=fps)
    filt = None
    if fd is not None:
        filt = np.atleast_1d(np.genfromtxt(fd, delimiter=",", names=True, dtype=None, encoding="utf-8"))
    t = np.atleast_1d(np.genfromtxt(td, delimiter=",", names=True))
    tau = np.where(t["tau"] > 0, t["tau"], np.nan)
    dec = np.atleast_1d(np.genfromtxt(dd, delimiter=",", names=True))
    return Variant(mode, X.load(files), filt, np.asarray(t["sframe"], int), tau, dec)


def whatif(exe: str, pcm: Path, d: Path, modes=("H1", "H2", "both"), extra=(), fps: float = 60.0,
           snare: bool = False) -> dict:
    """The hook off and each filter: {"off": Variant, "sframe", "tau" (the hook-off run's), mode name: Variant}."""
    d.mkdir(parents=True, exist_ok=True)
    out = {"off": run_variant(exe, pcm, d / "off", None, extra, fps, snare)}
    out.update(sframe=out["off"].sframe, tau=out["off"].tau)
    for m in modes:
        out[m] = run_variant(exe, pcm, d / m, MODES[m], extra, fps, snare)
    return out


def reduce_period(p: float) -> float:
    """Halved until it is at most REDUCE_MAX (Tatum::reduce; exact in float)."""
    while p > REDUCE_MAX:
        p = p / 2.0
    return p


def decisions(run: X.Run) -> np.ndarray:
    """(frame, period) of every tempo decision (the signals trace's D calls; period 0 = no candidate)."""
    return np.array([(int(ins[0]), float(ins[1])) for kind, ins, _ in run.trace if kind == "D"], float).reshape(-1, 2)


def in_beat_family(period: float, beat_f: float) -> bool:
    """The decision's period in the beat's x2/x4 family after the reduction (R5; against the human beat: analysis)."""
    return period > 0 and RR.same_family(reduce_period(period), reduce_period(beat_f))


def actions(v: Variant) -> dict[str, int]:
    """Decisions per filter action (one per decision: the dump has a row per candidate)."""
    if v.filt is None or not len(v.filt):
        return {}
    first = v.filt[v.filt["i"] == 0]
    return {a: int((first["action"] == a).sum()) for a in ("off", "absent", "abstain", "filter")}
