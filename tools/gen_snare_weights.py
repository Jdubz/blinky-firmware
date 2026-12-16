#!/usr/bin/env python3
"""Write blinky-things/audio/SnareWeights.h from the snare score's weights files (SNARE_DETECTION_RESEARCH_2026_12.md
section 9, D.3 and D.6): the ESP32-S3's and the nRF52840's configurations (each a study variant), each a configuration struct the
firmware's SnareScore.h reads (which features, which are normalised, the prominence rings, the weights, tau, the
normaliser's constants). tests/tracker/test_snare_stage_d.py regenerates it and fails if the header differs.

    python3 tools/gen_snare_weights.py --s3 tests/tracker/snare_stage_d_weights_nrf.json \\
        --nrf tests/tracker/snare_stage_d_weights_nrf.json --hit tests/tracker/snare_hit_weights.json \\
        [--out blinky-things/audio/SnareWeights.h]

--hit: the hit score (COUPLED_RHYTHM_PLAN_2026_12.md §9, "The hit score's soft fold"): a second set of weights over the
same columns (it must have each configuration's feature_names), whose p of every scored candidate the pattern lock's
K_SOFT variant folds. It reads the same features and z values, so it adds a dot product, not state.

A weights file is stage B's or stage D's format: "feature_names" (the score's columns: raw names, then z_ names),
"w" (bias first), "tau", "normalise", and for stage D "stage_d_variant" {z, ring, k} (stage B's file is the full
variant: every feature normalised, both rings at 62 frames).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "blinky-things" / "audio" / "SnareWeights.h"
RINGS = {"none": "SnareFeat::RING_NONE", "noise": "SnareFeat::RING_NOISE", "both": "SnareFeat::RING_BOTH"}


def f32(x: float) -> str:
    s = f"{float(x):.9g}"
    if "e" not in s and "." not in s:
        s += ".0"
    return s + "f"


def arr(items: list[str], per: int = 8, indent: int = 8) -> str:
    """A brace list, `per` items to a line (the header stays under 120 columns)."""
    if not items:
        return "{0}"
    pad = " " * indent
    rows = [", ".join(items[i:i + per]) for i in range(0, len(items), per)]
    return "{\n" + pad + (",\n" + pad).join(rows) + "}"


def config(name: str, path: Path, hit: Path) -> tuple[str, list[str]]:
    d = json.loads(path.read_text())
    base = list(d["base_feature_names"])
    if len(base) != 50:
        raise SystemExit(f"{path}: expected 50 base features, got {len(base)}")
    cols = list(d["feature_names"])
    w = [float(x) for x in d["w"]]
    if len(w) != len(cols) + 1:
        raise SystemExit(f"{path}: {len(w)} weights for {len(cols)} columns + bias")
    v = d.get("stage_d_variant", {"z": "all", "ring": "both", "k": 62})
    raw = [c for c in cols if not c.startswith("z_")]
    zs = [c[2:] for c in cols if c.startswith("z_")]
    if cols != raw + [f"z_{c}" for c in zs]:
        raise SystemExit(f"{path}: columns must be the raw half, then the z half")
    for c in raw + zs:
        if c not in base:
            raise SystemExit(f"{path}: unknown feature {c}")
    if [c for c in base if c in raw] != raw or [c for c in base if c in zs] != zs:
        raise SystemExit(f"{path}: each half must be in the base order")
    prom = {"none": [], "noise": ["noise_prominence_db"], "both": ["prominence_db", "noise_prominence_db"]}[v["ring"]]
    for c in ("prominence_db", "noise_prominence_db"):
        if (c in raw or c in zs) and c not in prom:
            raise SystemExit(f"{path}: {c} needs its ring (variant {v})")
    raw_idx = [raw.index(c) if c in raw else -1 for c in base]
    z_idx = [zs.index(c) if c in zs else -1 for c in base]
    wr, wz = w[1:1 + len(raw)], w[1 + len(raw):]
    h = json.loads(hit.read_text())
    if list(h["feature_names"]) != cols or list(h["base_feature_names"]) != base:
        raise SystemExit(f"{hit}: the hit score must read {path.name}'s columns, in its order")
    hw = [float(x) for x in h["w"]]
    if len(hw) != len(w):
        raise SystemExit(f"{hit}: {len(hw)} weights for {len(cols)} columns + bias")
    hr, hz = hw[1:1 + len(raw)], hw[1 + len(raw):]
    tau = float(d["tau"])
    nz = d["normalise"]
    ns = f"{name}Data"
    L = [f"// {path.relative_to(REPO)}: variant z={v['z']} ring={v['ring']} k={v['k']}, {len(raw)} raw + {len(zs)} "
         "normalised features",
         f"// The tables live at namespace scope (internal linkage, flash), read through constexpr functions: the nRF52840",
         f"// core builds C++11, where a static constexpr member array would need an out-of-line definition.",
         f"namespace {ns} {{",
         f"constexpr int8_t RAW_IDX[SnareFeat::COUNT] = {arr([str(i) for i in raw_idx], 25, 4)};",
         f"constexpr int8_t Z_IDX[SnareFeat::COUNT] = {arr([str(i) for i in z_idx], 25, 4)};",
         f"constexpr float W_RAW[{max(1, len(wr))}] = {arr([f32(x) for x in wr], 8, 4)};",
         f"constexpr float W_Z[{max(1, len(wz))}] = {arr([f32(x) for x in wz], 8, 4)};",
         f"// the hit score ({hit.relative_to(REPO)}): the same columns",
         f"constexpr float HIT_W_RAW[{max(1, len(hr))}] = {arr([f32(x) for x in hr], 8, 4)};",
         f"constexpr float HIT_W_Z[{max(1, len(hz))}] = {arr([f32(x) for x in hz], 8, 4)};",
         f"}}  // namespace {ns}",
         f"struct {name} {{",
         f"    static constexpr int NZ = {len(zs)};",
         f"    static constexpr int K = {int(v['k'])};",
         f"    static constexpr uint8_t RING = {RINGS[v['ring']]};",
         f"    static constexpr int rawIdx(int f) {{ return {ns}::RAW_IDX[f]; }}",
         f"    static constexpr int zIdx(int f) {{ return {ns}::Z_IDX[f]; }}",
         f"    static constexpr float wRaw(int i) {{ return {ns}::W_RAW[i]; }}",
         f"    static constexpr float wZ(int j) {{ return {ns}::W_Z[j]; }}",
         f"    static constexpr float hitWRaw(int i) {{ return {ns}::HIT_W_RAW[i]; }}",
         f"    static constexpr float hitWZ(int j) {{ return {ns}::HIT_W_Z[j]; }}",
         f"    static constexpr float BIAS = {f32(w[0])};",
         f"    static constexpr float HIT_BIAS = {f32(hw[0])};",
         f"    static constexpr float TAU = {f32(tau)};",
         f"    static constexpr float LOGIT_TAU = {f32(math.log(tau / (1 - tau)))};   // event iff logit >= this",
         f"    static constexpr float ALPHA = {f32(nz['alpha'])};",
         f"    static constexpr float ANCHOR_Q = {f32(nz['anchor_q'])};",
         f"    static constexpr float Q_STEP = {f32(nz['q_step'])};",
         f"    static constexpr float MAD_SCALE = {f32(nz['mad_scale'])};",
         f"    static constexpr float Z_CLIP = {f32(nz['z_clip'])};",
         f"    static constexpr int MIN_SEEN = {int(nz['min_seen'])};",
         "};"]
    return "\n".join(L), base


def header(s3: Path, nrf: Path, hit: Path) -> str:
    a, base = config("SnareCfgS3", s3, hit)
    b, base2 = config("SnareCfgNrf", nrf, hit)
    if base != base2:
        raise SystemExit("the two weights files have different base features")
    names = "\n".join(f"//   {i:2d} {n}" for i, n in enumerate(base))
    return f"""#pragma once
// GENERATED by tools/gen_snare_weights.py; do not edit (test_snare_stage_d.py regenerates and compares).
// Sources: --s3 {s3.relative_to(REPO)} --nrf {nrf.relative_to(REPO)} --hit {hit.relative_to(REPO)}
// The snare score's configurations (SNARE_DETECTION_RESEARCH_2026_12.md section 9, D.3 and D.6): the ESP32-S3's and the
// nRF52840's, each a variant of the trim study (snare_stage_d_study.py), chosen by measured held-out F (the nRF52840's
// within R6). RAW_IDX / Z_IDX map each base feature
// (SnareFeat::Id, below) to its weight in W_RAW / W_Z (and the hit score's in HIT_W_RAW / HIT_W_Z), or -1.
// Base features:
{names}

#include <stdint.h>

#include "../hal/Platform.h"

{a}

{b}

#if defined(BLINKY_PLATFORM_ESP32S3)
using SnareCfgTarget = SnareCfgS3;
#elif defined(BLINKY_PLATFORM_NRF52840)
using SnareCfgTarget = SnareCfgNrf;
#else
#error "SnareWeights.h: no target platform (BLINKY_PLATFORM_ESP32S3 or BLINKY_PLATFORM_NRF52840)"
#endif
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s3", type=Path, required=True)
    ap.add_argument("--nrf", type=Path, required=True)
    ap.add_argument("--hit", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    a.out.write_text(header(a.s3.resolve(), a.nrf.resolve(), a.hit.resolve()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
