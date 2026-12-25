"""The chip's snare score against the stage D reference (SNARE_DETECTION_RESEARCH_2026_12.md section 9, D.8: L3, R3,
L4), on one harness run. Used by test_snare_score_harness.py (the synthetic scenarios and the kit) and
rhythm_signals_corpus.py (every corpus track).

The reference (snare_stage_d_ref.py) reads only the harness's exact frame dump (the inputs, independently computed by
the harness from the spectrum) and the weights files the generated header names; nothing of the chip's state. The chip's
outputs are its --snare-dump (the target's configuration, RhythmSignals' instance: the nRF52840's on the host) and
--snare-full-dump (the ESP32-S3's full configuration, a standalone instance on the same frames).
"""

from __future__ import annotations

import json
import re
import math
import subprocess
from pathlib import Path

import numpy as np

import snare_stage_d_ref as R

REPO = Path(__file__).resolve().parents[2]
HEADER = REPO / "blinky-things" / "audio" / "SnareWeights.h"
# ver_p is the onset verifier's: SnareScore::pHit carried to each pick (2026-12-24), so it follows the score by design
SNARE_COLUMNS = ("snare_decided", "snare_events", "snare_p", "ver_p")
# The pattern lock signal's columns: under a rule that reads snare events (K_snare, K_soft, K_gate: the chips' default)
# they follow the score by design (plan §9, "K_gate on the chips"); under K they must not.
PL_COLUMNS = ("pl_lock", "pl_hits", "pl_n", "pl_next", "pl_nmask")

# Tolerances: the chip in float32, the reference in float64 on the same float32 inputs.
P_TOL = 1e-4
LOGIT_TOL = 2e-3
X_REL, X_ABS = 1e-4, 1e-4
Z_TOL = 2e-3
MAX_TIES = 3            # events allowed to differ per run, each with the reference's p within P_TOL of tau
DEGENERATE = 1e-6       # a z whose scale is below this x (|x| + 1) is a constant feature's rounding (counted)


def header_sources(header: Path = HEADER) -> dict[str, Path]:
    """The weights files the generated header was written from: {"s3": path, "nrf": path, "hit": path}."""
    m = re.search(r"^// Sources: --s3 (\S+) --nrf (\S+) --hit (\S+)$", header.read_text(), re.M)
    if not m:
        raise ValueError(f"{header}: no Sources line")
    return {"s3": REPO / m.group(1), "nrf": REPO / m.group(2), "hit": REPO / m.group(3)}


def logit_of(weights: dict, o: dict) -> float:
    """A weights file's logit on one reference decision's features and z values (its columns: raw names, then z_ names;
    w bias first): the hit score's, whose p the chip dumps as phit."""
    w = weights["w"]
    return float(w[0] + sum(wi * (o["z"][c[2:]] if c.startswith("z_") else o["x"][c])
                            for wi, c in zip(w[1:], weights["feature_names"])))


def weights_and_variant(path: Path) -> tuple[dict, R.Variant]:
    w = json.loads(Path(path).read_text())
    v = w.get("stage_d_variant")
    return w, (R.Variant(v["z"], v["ring"], int(v["k"])) if v else R.FULL)


def harness(exe: str, pcm: Path, d: Path, extra=(), fps: float = 60.0) -> dict[str, Path]:
    """A run with the exact frame dump and both snare dumps (plus `extra`)."""
    d.mkdir(parents=True, exist_ok=True)
    f = {k: d / f"{k}.csv" for k in ("rows", "frames", "snare", "snare_full", "restarts")}
    subprocess.run([exe, str(pcm), str(f["rows"]), str(fps), "0.25", "1", f"--frame-features={f['frames']}",
                    "--frame-features-exact=1", f"--snare-dump={f['snare']}", f"--snare-full-dump={f['snare_full']}",
                    f"--snare-restarts={f['restarts']}", *extra], check=True)
    return f


def read_dump(path: Path) -> np.ndarray:
    a = np.genfromtxt(path, delimiter=",", names=True)
    return np.atleast_1d(a) if a.size else np.zeros(0, dtype=a.dtype)


def read_restarts(path) -> list[int]:
    """The new-track signals' frames (--snare-restarts); none when the run didn't write the file."""
    if path is None or not Path(path).exists():
        return []
    return [int(x) for x in Path(path).read_text().split()[1:]]


def compare(frames: np.ndarray, chip: np.ndarray, weights: dict, variant: R.Variant, restarts=(),
            hit: dict | None = None) -> dict:
    """The reference on the frame dump (candidates from upulse) against the chip's dump. Returns counts and the
    failures: candidates (integers) identical; scored flags identical; p, logit, every computed feature and z within
    tolerance (a z of a constant feature, scale below DEGENERATE, is counted, not failed); each decision's frame (dframe)
    the reference's (its decision row's clock); events identical except at most MAX_TIES with the reference's p within P_TOL of tau.
    hit: the hit score's weights file (the same columns): the chip's phit within P_TOL of its p on the reference's features."""
    ref = R.run(frames, weights, variant, pulse="upulse", restarts=restarts)
    sframe = frames["sframe"].astype(np.int64)
    fails: list[str] = []
    out = {"candidates": len(ref), "chip": len(chip), "restarts": len(list(restarts)), "events_ref": sum(o["event"] for o in ref),
           "events_chip": int(chip["event"].sum()) if len(chip) else 0, "ties": 0, "degenerate_z": 0,
           "max_dp": 0.0, "max_dlogit": 0.0, "max_dphit": 0.0}
    if len(ref) != len(chip):
        fails.append(f"candidates: reference {len(ref)}, chip {len(chip)}")
    names = list(R.BASE_FEATURES)
    for i, (o, c) in enumerate(zip(ref, chip)):
        if int(c["frame"]) != int(sframe[o["n"]]):
            fails.append(f"candidate {i}: reference frame {int(sframe[o['n']])} (row {o['n']}), chip {int(c['frame'])}")
            break
        if "dframe" in chip.dtype.names and int(c["dframe"]) != int(sframe[o["decided"]]):
            fails.append(f"candidate {i}: decided at reference frame {int(sframe[o['decided']])}, chip {int(c['dframe'])}")
        if bool(c["scored"]) != o["scored"]:
            fails.append(f"candidate {i}: scored reference {o['scored']}, chip {bool(c['scored'])}")
            continue
        for f, xv in o["x"].items():
            cx = float(c[f"x{names.index(f)}"])
            if abs(cx - xv) > max(X_ABS, X_REL * abs(xv)):
                fails.append(f"candidate {i} frame {o['n']}: {f} reference {xv:.9g}, chip {cx:.9g}")
        degenerate = False
        for f, zv in o["z"].items():
            cz = float(c[f"z{names.index(f)}"])
            if abs(cz - zv) > Z_TOL:
                if o["zscale"][f] < DEGENERATE * (abs(o["x"][f]) + 1.0):
                    out["degenerate_z"] += 1
                    degenerate = True
                else:
                    fails.append(f"candidate {i} frame {o['n']}: z_{f} reference {zv:.9g}, chip {cz:.9g}")
        if not o["scored"]:
            continue
        dp, dl = abs(float(c["p"]) - o["p"]), abs(float(c["logit"]) - o["logit"])
        out["max_dp"], out["max_dlogit"] = max(out["max_dp"], dp), max(out["max_dlogit"], dl)
        if dp > P_TOL and not degenerate:
            fails.append(f"candidate {i} frame {o['n']}: p reference {o['p']:.6f}, chip {float(c['p']):.6f}")
        if dl > LOGIT_TOL and not degenerate:
            fails.append(f"candidate {i} frame {o['n']}: logit reference {o['logit']:.6f}, chip {float(c['logit']):.6f}")
        if hit is not None and not degenerate:
            ph = 1.0 / (1.0 + math.exp(-min(30.0, max(-30.0, logit_of(hit, o)))))
            dh = abs(float(c["phit"]) - ph)
            out["max_dphit"] = max(out["max_dphit"], dh)
            if dh > P_TOL:
                fails.append(f"candidate {i} frame {o['n']}: phit reference {ph:.6f}, chip {float(c['phit']):.6f}")
        if bool(c["event"]) != o["event"]:
            if abs(o["p"] - weights["tau"]) < P_TOL or degenerate:
                out["ties"] += 1
            else:
                fails.append(f"candidate {i} frame {o['n']}: event reference {o['event']}, chip {bool(c['event'])}")
    if out["ties"] > MAX_TIES:
        fails.append(f"{out['ties']} events at tau differ (at most {MAX_TIES})")
    out["failures"] = fails[:20] + ([f"... {len(fails) - 20} more"] if len(fails) > 20 else [])
    return out


def check_run(files: dict[str, Path]) -> dict:
    """Both configurations of one run against the reference."""
    frames = read_dump(files["frames"])
    src = header_sources()
    res = {}
    hit, _ = weights_and_variant(src["hit"])
    for tag, key in (("nrf", "snare"), ("s3", "snare_full")):
        w, v = weights_and_variant(src[tag])
        res[tag] = compare(frames, read_dump(files[key]), w, v, read_restarts(files.get("restarts")), hit)
    return res


def r3_check(a: dict[str, Path], b: dict[str, Path], both_exact: bool = True) -> dict:
    """R3: every snare output is byte-identical with the pattern bias at 0.3 (a) and 0 (b); at 0 the shadow's strength
    equals the main picker's pulse on every frame. `bias_changed_onsets`: the bias changed the main picks at all.
    both_exact: both frame dumps exact; else the shadow's strength is compared at the %.4f dump's rounding."""
    fa, fb = read_dump(a["frames"]), read_dump(b["frames"])
    return {"snare_identical": a["snare"].read_bytes() == b["snare"].read_bytes(),
            "snare_full_identical": a["snare_full"].read_bytes() == b["snare_full"].read_bytes(),
            "shadow_is_pulse_at_0": bool(np.array_equal(fb["upulse"], fb["pulse"])),
            # the shadow's strength at both biases: equal to the coarser dump's rounding (the corpus check compares an
            # exact dump with a %.4f one; two exact dumps must be equal to the digit)
            "upulse_identical": bool(np.allclose(fa["upulse"], fb["upulse"], rtol=0.0,
                                                 atol=0.0 if both_exact else 5e-5 + 1e-9)),
            "bias_changed_onsets": bool(np.any((fa["pulse"] > 0) != (fb["pulse"] > 0)))}


def rows_without(path: Path, drop=SNARE_COLUMNS) -> list[str]:
    lines = Path(path).read_text().splitlines()
    keep = [i for i, c in enumerate(lines[0].split(",")) if c not in drop]
    return [",".join(ln.split(",")[i] for i in keep) for ln in lines]


def l4_check(on: dict[str, Path], off: dict[str, Path], also=(), pl_reads_snare: bool = False) -> dict:
    """L4: with the snare score off (--no-snare=1) the harness rows without the snare columns (and the pattern lock's,
    when the runs' rule reads snare events), and every other file both runs wrote (pairs in `also`), are
    byte-identical; the score ran in one run and not in the other."""
    drop = SNARE_COLUMNS + (PL_COLUMNS if pl_reads_snare else ())
    out = {"rows_identical": rows_without(on["rows"], drop) == rows_without(off["rows"], drop)}
    for k, (a, b) in enumerate(also):
        out[f"also{k}_identical"] = Path(a).read_bytes() == Path(b).read_bytes()
    ron, roff = np.genfromtxt(on["rows"], delimiter=",", names=True), np.genfromtxt(off["rows"], delimiter=",", names=True)
    out["score_ran"] = bool(ron["snare_decided"][-1] > 0) and bool(roff["snare_decided"][-1] == 0)
    return out
