#!/usr/bin/env python3
"""Snare stage D: the weights the chips carry, refitted on exact inputs, and the nRF52840's trim chosen by measured
impact (SNARE_DETECTION_RESEARCH_2026_12.md section 9, D.3 and D.6; reported only, nothing on the chip changes).

Built on stages A and B (imported, not copied): the same truth (the owner's complete reviews only, after warm-up
inside their reviewed ranges), the same un-biased candidates (S.harness_frames: --onset-pattern-bias=0), the same lag
handling, the same leave-one-track-out logistic score with the L2 weight and the threshold chosen inside each fold.
What stage D changes:

  lag         the candidates sit at the known lag (harness_lag.CANDIDATE_S, picker onsets on the frame clock), with the
              per-track search a cross-check only (plan 10 item 7, #296/#310; until 2026-12-07 stage A's search and
              refine_lag set each track's lag)
  lambda      the L2 weight's grid runs to 1000 (LAMBDAS; stages A and B stop at 10, where the 15-review fits chose
              the grid's top in 12 of 15 folds and in every final model)

  exact       the frame dump at float32 precision (--frame-features-exact=1): the reference reads what the chip
              computes, where stages A and B read the dump at %.5f
  rule        the global threshold only (the rule the chip carries; the raw score is reported, so other rules stay
              offline)
  variants    snare_stage_d_ref.TRIMS: which features are normalised (all, the six level-dependent magnitudes, none)
              and which prominence rings (both at 62, 31 or 16 frames, the noise band's only at 62, none). Each has a
              RAM cost (Variant.ram, the C++ sizeof in the firmware PR); every variant is fitted at -50 dB in the outer
              folds and tested on its held-out track at -60, -50 and -40 dB
  choice      the full variant for the ESP32-S3; for the nRF52840, the best mean-over-levels held-out F among the
              variants within --nrf-budget bytes (R6's 4 KB less RhythmSignals and the kick work)
  committed   stage B's committed weights on the same exact inputs (in-sample: they were fitted on these tracks), so
              the effect of the dump's precision is measured
  final       the full and the chosen nRF52840 variant fitted on every review at -50 dB (--weights-out DIR), and both
              scored on the synthetic snare-role kit at the three levels

    python tests/tracker/snare_stage_d_study.py --harness build/tracker_harness [--fps 60] [--json out.json]
        [--weights-out DIR] [--nrf-budget 732]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import snare_stage_a_study as S  # noqa: E402
import snare_stage_b_study as B  # noqa: E402
import harness_lag as HL  # noqa: E402
import snare_stage_d_ref as R  # noqa: E402
from drum_errors_study import reviewed  # noqa: E402
from parallel import map_tracks  # noqa: E402
from run_tracker_eval import find_ffmpeg  # noqa: E402

LEVELS = B.LEVELS
BASE = B.BASE
RULE = ("global",)
# The L2 weight's grid (2026-12-07): stage A's, extended past its top (10), which the 15-review fits chose in 12 of 15
# folds and in every final model: a capped grid. The inner leave-one-track-out chooses within it as before.
LAMBDAS = S.LAMBDAS + (30.0, 100.0, 300.0, 1000.0)
WINDOWS = sorted({v.k for v in R.TRIMS if v.k} | {R.PROM_FRAMES})
# R6 (coupled-rhythm plan section 1): 4096 B of rhythm state on the nRF52840, less RhythmSignals with the kick evidence
# (host sizeof 3400 B, #313, measured 2026-12-05; the kick work has priority on R6).
NRF_BUDGET = 4096 - 3400
NEAR_FULL = 0.02     # D.6: the trade-off goes to the owner when no variant in budget is this close to the full score


# --- per track ------------------------------------------------------------------------------------------------------


def window_rows(r: dict, X: np.ndarray, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The scored candidates' rows (inside the reviewed window, with z values), as study_track's _model."""
    w, zs = r["_w"], r["_zs"]
    return X[w][zs], Z[w][zs]


def one_track(job: tuple) -> dict:
    """One review at one level, on the exact dump: the candidates' raw and normalised features at every prominence
    window, the labels, and the committed weights' events (in-sample). The frame dump is dropped."""
    stem, level, exe, fps, ffmpeg, tmp = job
    d = Path(tmp) / f"L{int(-level)}"
    d.mkdir(parents=True, exist_ok=True)
    r = S.study_track(stem, exe, fps, ffmpeg, d, level, B.features_b, exact=True, known_lag_s=HL.CANDIDATE_S)
    fr, n = r.pop("_fr"), r["_n"]
    strength = fr["pulse"].astype(float)[n]
    feats = {}
    for k in WINDOWS:
        if k == B.PROM_FRAMES:
            X, Z = r["_model_raw"]["Z"], r["_model"]["Z"]
        else:
            _, Xk = B.features_b(fr, n, prom_frames=k)
            Zk, _ = S.normalise(Xk, strength)
            X, Z = window_rows(r, Xk, Zk)
        feats[k] = (X, Z)
    m = r["_model"]
    wts = B.load_weights()
    p = B.score_with(wts, *feats[B.PROM_FRAMES], r["feature_names"])
    committed = S.prf(m["snares"], m["t"][p >= wts["tau"]])
    committed["auroc"] = S.auroc(p, m["y"])
    return {"track": stem, "level": level, "names": r["feature_names"], "feats": feats, "y": m["y"], "t": m["t"],
            "snares": m["snares"], "n_snares": r["snares"], "candidates": r["candidates"], "coverage": r["coverage"],
            "lag_ms": r["lag_ms"], "lag_check": r["lag_check"], "committed": committed}


def variant_track(row: dict, v: R.Variant) -> dict:
    """A model track for variant v: its columns (Variant.columns) from the row's features at its window."""
    X, Z = row["feats"][v.k or B.PROM_FRAMES]
    ix = {f: j for j, f in enumerate(row["names"])}
    M = np.hstack([X[:, [ix[f] for f in v.raw_names()]], Z[:, [ix[f] for f in v.z_names()]]])
    return {"name": row["track"], "Z": M, "y": row["y"], "t": row["t"], "snares": row["snares"]}


def global_chooser(train: list[dict], std: bool) -> dict:
    """Stage B's choice with the rule fixed to global (the chip's), over stage D's L2 grid (LAMBDAS)."""
    return B.choose_b(train, std, RULE, lambdas=LAMBDAS)


def at_grid_edge(lams) -> dict:
    """How often the chosen L2 weight sits at either end of the grid: a capped grid shows here (the reports flag it)."""
    lams = list(lams)
    return {"n": len(lams), "top": sum(x == max(LAMBDAS) for x in lams), "bottom": sum(x == min(LAMBDAS) for x in lams)}


def fit_job(job: tuple) -> list[dict]:
    """A variant's outer folds at -50 dB (a process-pool job): the held-out track never reaches its fold's chooser."""
    tracks, = job
    return B.loto_b(tracks, True, global_chooser)


# --- the study --------------------------------------------------------------------------------------------------------


def evaluate(rows_by_level: dict[float, list[dict]], variants=R.TRIMS) -> dict:
    """Every variant: folds fitted at -50 dB, applied to the held-out track at each level. Returns {variant: {"folds",
    level: [apply_rules result per track]}}."""
    sys.stdout.flush()
    folds = list(map_tracks(fit_job, [([variant_track(r, v) for r in rows_by_level[BASE]],) for v in variants]))
    res = {}
    for v, fo in zip(variants, folds):
        res[v] = {"folds": fo}
        for L, rows in rows_by_level.items():
            res[v][L] = [B.apply_rules(m, variant_track(r, v), RULE) for m, r in zip(fo, rows)]
    return res


def summarise(res: dict) -> dict:
    """Per variant: RAM, mean F per level, the mean over levels and the worst level, mean AUROC at -50 dB."""
    out = {}
    for v, rr in res.items():
        per = {L: B.mean_of(x["global"]["f"] for x in rr[L]) for L in LEVELS}
        out[v] = {"ram": v.ram(), "per_level": per, "mean": float(np.mean(list(per.values()))),
                  "worst": min(per.values()), "auroc": B.mean_of(x["auroc"] for x in rr[BASE])}
    return out


def choose_nrf(summ: dict, budget: int) -> R.Variant | None:
    """The best mean-over-levels F among the variants within budget (ties: the cheaper); None if none fits."""
    fit = [v for v in summ if summ[v]["ram"] <= budget]
    return max(fit, key=lambda v: (summ[v]["mean"], -summ[v]["ram"])) if fit else None


def final_weights(rows: list[dict], v: R.Variant) -> dict:
    """The model a chip carries: chosen on every review at -50 dB (the folds' inner choice), the rule global."""
    m = global_chooser([variant_track(r, v) for r in rows], True)
    wts = B.load_weights()
    return {"source": "snare_stage_d_study.py (tracker-study CI), fitted on every complete review at -50 dB on the "
                      "exact frame dump; rule global (SNARE_DETECTION_RESEARCH_2026_12.md 9 D.3, D.6)",
            "variant": "inv_both" if v == R.FULL else "stage_d", "stage_d_variant": {"z": v.z, "ring": v.ring, "k": v.k},
            "rule": "global", "hyper": [], "lam": m["lam"], "tau": m["tau"], "pi": m["pi"],
            "w": [round(float(x), 8) for x in m["w"]], "base_feature_names": list(R.BASE_FEATURES),
            "feature_names": v.columns(), "level_db": BASE, "normalise": wts["normalise"], "ram": v.ram()}


def kit_scores(exe: str, tmp: Path, fps: float, weights: dict, v: R.Variant) -> dict:
    """A final model on the synthetic snare-role kit at each level (exact dump): stage B's ranking per class, the
    events per class at the model's threshold (the lone clap among them)."""
    out = {}
    for L in LEVELS:
        k = B.kit_candidates(exe, L, tmp, fps, exact=True, prom_frames=v.k or B.PROM_FRAMES)
        ix = {f: j for j, f in enumerate(k["names"])}
        M = np.hstack([k["X"][:, [ix[f] for f in v.raw_names()]], k["Z"][:, [ix[f] for f in v.z_names()]]])
        p = S.predict(np.asarray(weights["w"], float), M)
        out[L] = {"ranking": B.kit_ranking(p, k["cls"]),
                  "events_by_class": dict(Counter(k["cls"][p >= weights["tau"]].tolist())),
                  "clap_p": [round(float(x), 3) for x in p[k["cls"] == "clap"]]}
    return out


# --- report -----------------------------------------------------------------------------------------------------------


def f3(x) -> str:
    return S.f3(x)


def report(rows_by_level, res, summ, nrf, budget, finals, kits, fps) -> str:
    rows = rows_by_level[BASE]
    N = len(rows)
    full = summ[R.FULL]
    L = ["## Snare stage D: weights on exact inputs, and the nRF52840's trim", "",
         f"{N} complete reviews, {sum(r['n_snares'] for r in rows)} human snares at -50 dB; un-biased candidates "
         f"(pattern bias 0) at {fps:.0f} fps on the exact (%.9g) frame dump; the global rule; folds fitted at -50 dB "
         f"and tested at {', '.join(f'{x:.0f}' for x in LEVELS)} dB.", "",
         "### Every variant (held-out F from -50 dB)", "",
         f"nRF52840 budget: {budget} B (R6 4096 B less RhythmSignals and the kick work). Mean = over the three levels.",
         "", "| variant | RAM B | in budget | -60 | -50 | -40 | mean | worst | AUROC -50 | vs full |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for v in sorted(summ, key=lambda v: -summ[v]["mean"]):
        s = summ[v]
        L.append(f"| {v.name}{' (full)' if v == R.FULL else ''}{' **(nRF)**' if v == nrf else ''} | {s['ram']} | "
                 f"{'yes' if s['ram'] <= budget else 'no'} | " +
                 " | ".join(f3(s["per_level"][x]) for x in LEVELS) +
                 f" | **{f3(s['mean'])}** | {f3(s['worst'])} | {f3(s['auroc'])} | {s['mean'] - full['mean']:+.3f} |")
    if nrf is None:
        L += ["", f"**No variant fits {budget} B.** The trade-off goes to the owner."]
    else:
        gap = full["mean"] - summ[nrf]["mean"]
        L += ["", f"Chosen for the nRF52840: **{nrf.name}**, {summ[nrf]['ram']} B, mean F {f3(summ[nrf]['mean'])} "
              f"({-gap:+.3f} against the full score)." +
              (f" **More than {NEAR_FULL} below the full score: the trade-off goes to the owner.**" if gap > NEAR_FULL
               else "")]
    L += ["", "### Per track at -50 dB (held out): the full variant, the nRF52840's, and the committed weights", "",
          "Committed: stage B's file (snare_stage_b_weights.json) on the exact dump, in-sample (it was fitted on these "
          "tracks at %.5f).", "",
          "| track | snares | candidates | full F | full AUROC | nRF F | committed F (in-sample) | committed AUROC |",
          "|---|---|---|---|---|---|---|---|"]
    fr_ = res[R.FULL][BASE]
    nr_ = res[nrf][BASE] if nrf is not None else [None] * N
    for r, a, b in zip(rows, fr_, nr_):
        L.append(f"| {r['track']} | {r['n_snares']} | {r['candidates']} | {f3(a['global']['f'])} | {f3(a['auroc'])} | "
                 f"{f3(b['global']['f']) if b else '-'} | {f3(r['committed']['f'])} | {f3(r['committed']['auroc'])} |")
    L.append(f"| **mean** | | | **{f3(B.mean_of(a['global']['f'] for a in fr_))}** | "
             f"{f3(B.mean_of(a['auroc'] for a in fr_))} | "
             f"{f3(B.mean_of(b['global']['f'] for b in nr_)) if nrf is not None else '-'} | "
             f"{f3(B.mean_of(r['committed']['f'] for r in rows))} | {f3(B.mean_of(r['committed']['auroc'] for r in rows))} |")
    L += ["", "Committed weights on the exact dump per level (in-sample): " + "; ".join(
        f"{x:.0f} dB {f3(B.mean_of(r['committed']['f'] for r in rows_by_level[x]))}" for x in LEVELS)]
    fo = res[R.FULL]["folds"]
    L += ["", f"Full variant's folds: tau {dict(Counter(m['tau'] for m in fo))}, lambda "
          f"{dict(Counter(m['lam'] for m in fo))} (grid {list(LAMBDAS)})."]
    if nrf is not None:
        fn = res[nrf]["folds"]
        L.append(f"nRF52840 variant's folds: tau {dict(Counter(m['tau'] for m in fn))}, lambda "
                 f"{dict(Counter(m['lam'] for m in fn))}.")
    edges = {v.name: at_grid_edge(m["lam"] for m in res[v]["folds"]) for v in res}
    capped = {k: e for k, e in edges.items() if e["top"] or e["bottom"]}
    L.append("LAMBDA AT THE GRID'S EDGE (folds at its top / bottom): " + (
        "; ".join(f"{k} {e['top']}/{e['bottom']} of {e['n']}" for k, e in capped.items()) if capped else "none") + ".")
    L += HL.summary([HL.LagCheck.from_dict(r["lag_check"], f"{r['track']} candidates") for r in rows
                     if r.get("lag_check")])
    L += ["", "### Final models (every review, -50 dB) on the synthetic snare-role kit", ""]
    for tag, fw in finals.items():
        L.append(f"- **{tag}** ({fw['stage_d_variant']}, {fw['ram']} B): lambda {fw['lam']}"
                 f"{' (THE GRID TOP)' if fw['lam'] == max(LAMBDAS) else ''}, tau {fw['tau']}")
        for x, k in kits[tag].items():
            rk = k["ranking"]
            L.append(f"  - {x:.0f} dB: ranked {'yes' if rk['ranked'] else 'NO'}, AUROC {f3(rk['auroc'])}, medians "
                     + ", ".join(f"{c} {f3(m)}" for c, m in sorted(rk["median"].items())) +
                     f"; events {k['events_by_class']}; lone clap p {k['clap_p']}")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", required=True)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--ffmpeg")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--weights-out", type=Path)
    ap.add_argument("--nrf-budget", type=int, default=NRF_BUDGET)
    a = ap.parse_args()
    ffmpeg = find_ffmpeg(a.ffmpeg)
    stems = reviewed()
    with tempfile.TemporaryDirectory() as tmp:
        jobs = [(s, L, a.harness, a.fps, ffmpeg, tmp) for L in LEVELS for s in stems]
        sys.stdout.flush()
        out = list(map_tracks(one_track, jobs))
        rows_by_level = {L: [r for r in out if r["level"] == L] for L in LEVELS}
        for r in out:
            print(f"{r['level']:.0f} dB {r['track']:28s} snares {r['n_snares']:4d} cand {r['candidates']:5d} lag "
                  f"{r['lag_ms']} ms coverage {r['coverage']:.3f} committed F {r['committed']['f']:.3f}", flush=True)
        res = evaluate(rows_by_level)
        summ = summarise(res)
        nrf = choose_nrf(summ, a.nrf_budget)
        finals = {"full (ESP32-S3)": final_weights(rows_by_level[BASE], R.FULL)}
        if nrf is not None and nrf != R.FULL:
            finals["nRF52840"] = final_weights(rows_by_level[BASE], nrf)
        variants = {"full (ESP32-S3)": R.FULL, "nRF52840": nrf}
        kits = {tag: kit_scores(a.harness, Path(tmp), a.fps, fw, variants[tag]) for tag, fw in finals.items()}
    text = report(rows_by_level, res, summ, nrf, a.nrf_budget, finals, kits, a.fps)
    print("\n" + text)
    if a.weights_out:
        a.weights_out.mkdir(parents=True, exist_ok=True)
        (a.weights_out / "snare_stage_d_weights_full.json").write_text(json.dumps(finals["full (ESP32-S3)"], indent=1)
                                                                       + "\n")
        if "nRF52840" in finals:
            (a.weights_out / "snare_stage_d_weights_nrf.json").write_text(json.dumps(finals["nRF52840"], indent=1)
                                                                          + "\n")
    if a.json:
        a.json.write_text(json.dumps({
            "budget": a.nrf_budget, "nrf": nrf.name if nrf else None,
            "variants": {v.name: {"ram": s["ram"], "per_level": {f"{L:.0f}": x for L, x in s["per_level"].items()},
                                  "mean": s["mean"], "worst": s["worst"], "auroc": s["auroc"],
                                  "per_track_50": [x["global"]["f"] for x in res[v][BASE]]} for v, s in summ.items()},
            "tracks": [r["track"] for r in rows_by_level[BASE]],
            "committed": {f"{L:.0f}": [r["committed"] for r in rows_by_level[L]] for L in LEVELS},
            "finals": finals, "kits": {t: {f"{L:.0f}": k for L, k in kk.items()} for t, kk in kits.items()}},
            default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
