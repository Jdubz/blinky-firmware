"""The hi-hat grid's what-if (plan 4.16): the tracker re-run with its period candidates filtered by the tatum.

One run with the hook off gives the frame dump (float32 high flux, --frame-features-exact=1); the reference
(tatum_ref) computes tau per frame from it, causally; the harness re-runs with --tatum (that tau) and --tatum-filter
(H1 = 1, H2 = 2, both = 3). The high flux is computed before any decision, so tau from the first run is tau for every
run (test_tatum_harness checks the frame dumps are byte-identical). Harness only: device builds have no hook.

Used by the L2 tests (test_tatum_harness.py) and the L5 study (tatum_study.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

import rhythm_xref as X
import tatum_ref as T

FPS = 62.5
MODES = {"off": 0, "H1": T.H1, "H2": T.H2, "both": T.H1 | T.H2}


@dataclass
class Variant:
    mode: int
    run: X.Run
    filt: np.ndarray | None     # the filter dump (structured), None with the hook off


def run_variant(exe: str, pcm: Path, d: Path, mode: int, tau_file: Path | None, extra=(), fps: float = 60.0,
                snare: bool = False) -> Variant:
    """One harness run with every dump rhythm_xref reads (frame dump exact); with tau_file, the hook on at `mode`;
    snare: also the nRF52840 configuration's snare dump (d/snare.csv, the chip's snare events for T3s)."""
    d.mkdir(parents=True, exist_ok=True)
    args = ["--frame-features-exact=1", *extra]
    if snare:
        args.append(f"--snare-dump={d / 'snare.csv'}")
    fd = None
    if tau_file is not None:
        fd = d / "filter.csv"
        args += [f"--tatum={tau_file}", f"--tatum-filter={mode}", f"--tatum-filter-dump={fd}"]
    files = X.harness(exe, pcm, d, args, fps=fps)
    filt = None
    if fd is not None:
        filt = np.atleast_1d(np.genfromtxt(fd, delimiter=",", names=True, dtype=None, encoding="utf-8"))
    return Variant(mode, X.load(files), filt)


def tatum_of(run: X.Run) -> tuple[np.ndarray, np.ndarray]:
    """(sframe, tau) per frame of a run's frame dump, tau from the reference (nan: absent)."""
    fr = run.frames
    return np.asarray(fr["sframe"], int), T.tatum_series(np.asarray(fr["highflux"], np.float32))


def whatif(exe: str, pcm: Path, d: Path, modes=("H1", "H2", "both"), extra=(), fps: float = 60.0,
           snare: bool = False) -> dict:
    """The hook off, tau, and each filter: {"off": Variant, "sframe", "tau", "tau_file", mode name: Variant}."""
    d.mkdir(parents=True, exist_ok=True)
    out = {"off": run_variant(exe, pcm, d / "off", 0, None, extra, fps, snare)}
    sf, tau = tatum_of(out["off"].run)
    tf = d / "tau.txt"
    T.write_tatum_file(tf, sf, tau)
    out.update(sframe=sf, tau=tau, tau_file=tf)
    for m in modes:
        out[m] = run_variant(exe, pcm, d / m, MODES[m], tf, extra, fps, snare)
    return out


def decisions(run: X.Run) -> np.ndarray:
    """(frame, period) of every tempo decision (the signals trace's D calls; period 0 = no candidate)."""
    return np.array([(int(ins[0]), float(ins[1])) for kind, ins, _ in run.trace if kind == "D"], float).reshape(-1, 2)


def in_beat_family(period: float, beat_f: float) -> bool:
    """The decision's period in the beat's x2/x4 family after the reduction (R5; tatum_ref's test, against the beat)."""
    return period > 0 and T.RR.same_family(T.reduce_period(period), T.reduce_period(beat_f))


def actions(v: Variant) -> dict[str, int]:
    """Decisions per filter action (one per decision: the dump has a row per candidate)."""
    if v.filt is None or not len(v.filt):
        return {}
    first = v.filt[v.filt["i"] == 0]
    return {a: int((first["action"] == a).sum()) for a in ("off", "absent", "abstain", "filter")}
