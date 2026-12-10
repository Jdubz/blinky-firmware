"""4b's what-if (docs/COUPLED_RHYTHM_PLAN_2026_12.md, phase 4 step 4b, "Slot-cache seeding, the offline what-if"):
the chip's signals trace replayed through the mirror with 4b's slot cache on (rhythm_signals_ref.SlotSeed), S3's counts
read after every cycle call, and the 1x's predictions placed from them as from the chip's --s3-dump
(pattern_lock_study.one_x).

Why offline holds: the slot cache only writes S3's counts, and nothing in the tracker reads S3 (it feeds repPred, Q and
S1's re-open, all inside RhythmSignals, which the mirror replays in full); the trace's inputs (frames, decisions,
cycles, patterns, kick decisions) are the tracker's and don't move. So the seeded run is exact for everything 4b
changes. With the slot cache off the replay equals the chip's dump bin for bin (test_slot_seed.py, L2).
"""

from __future__ import annotations

import numpy as np

import confidence_study as C
import pattern_lock_study as PLS
import rhythm_signals_ref as RS
import s3_xref as SX

FPS = 62.5
VARIANTS = {"1x_seed": "replace", "1x_seed_add": "add"}   # the pre-registered pair (plan 4b, the what-if's rows)


def replay(trace, decisions, mode: str | None = None) -> tuple[list[SX.Dump], RS.RhythmSignals]:
    """S3 after every cycle call (as --s3-dump writes it) with the slot cache in `mode` (None: off), and the instance
    (its slot_seed.log holds every check)."""
    rs = RS.RhythmSignals()
    if mode is not None:
        rs.enable_slots(mode)
    dumps: list[SX.Dump] = []

    def after(kind, ins, r):
        if kind != "C":
            return
        nb = r.nb if r.s3_active else 0
        dumps.append(SX.Dump(frame=int(ins[0]), back=float(ins[1]), period=float(ins[2]), active=bool(r.s3_active),
                             nb=nb, cycle=float(r.cycle), s3a=np.array(r.alpha[:nb], float) / 256.0,
                             s3b=np.array(r.beta[:nb], float) / 256.0))
    RS.replay(trace, decisions, rs=rs, after=after)
    return dumps, rs


def dump_mismatches(mine: list[SX.Dump], chip: list[SX.Dump]) -> list[int]:
    """Cycle calls where the replay's S3 isn't the chip's: active, bins, every count exactly (a length mismatch counts
    every call past the shorter)."""
    bad = [i for i, (a, b) in enumerate(zip(mine, chip))
           if a.frame != b.frame or a.active != b.active or a.nb != b.nb
           or not np.array_equal(a.s3a, b.s3a) or not np.array_equal(a.s3b, b.s3b)]
    return bad + list(range(min(len(mine), len(chip)), max(len(mine), len(chip))))


def masks(trace, dumps: list[SX.Dump]) -> list[tuple[float, float, np.ndarray]]:
    """The 1x per cycle call: (start s, period s, bins), audio clock (pattern_lock_study.chip_masks' 1x)."""
    out = []
    ci = 0
    for kind, ins, _ in trace:
        if kind != "C":
            continue
        frame, back, period = int(ins[0]), float(ins[1]), float(ins[2])
        d = dumps[ci]
        if d.frame != frame:
            raise ValueError(f"dump {ci} at frame {d.frame}, the cycle call at {frame}")
        out.append((C.report_start(frame, back), period / FPS, PLS.one_x(d, frame, back, period)))
        ci += 1
    return out


def seeds(rs: RS.RhythmSignals) -> list[dict]:
    """The checks that wrote S3 (frame, s on the audio clock, the slot, its similarity)."""
    if rs.slot_seed is None:
        return []
    return [{"frame": e["frame"], "t": e["frame"] / FPS, "best": e["best"], "sim": round(e["sim"], 4),
             "action": e["action"]} for e in rs.slot_seed.log if e["seeded"]]


def actions(rs: RS.RhythmSignals) -> dict:
    if rs.slot_seed is None:
        return {}
    out: dict = {}
    for e in rs.slot_seed.log:
        out[e["action"]] = out.get(e["action"], 0) + 1
    out["seeded"] = sum(bool(e["seeded"]) for e in rs.slot_seed.log)
    out["cleared"] = sum(bool(e.get("cleared")) for e in rs.slot_seed.log)
    return out


def variant_masks(trace, decisions, name: str):
    """For the contribution study (plan 4.28): one variant's per-cycle (start_s, period_s, bin_mask), audio clock;
    its lag is the kick events' (harness_lag.KICK_EVENT_S, as the 1x's in pattern_lock_study). name: "1x" (today's,
    the replay with the slot cache off) or a key of VARIANTS."""
    dumps, _ = replay(trace, decisions, None if name == "1x" else VARIANTS[name])
    return masks(trace, dumps)
