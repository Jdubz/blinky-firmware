#!/usr/bin/env python3
"""RhythmSignals on every corpus track: L3 parity (against the independent references and the mirror), R3, L4
(docs/COUPLED_RHYTHM_PLAN_2026_12.md 3.1, 4.4-4.10). The synthetic scenarios' version is
test_rhythm_signals_reference.py; rhythm_xref.py says what each comparison checks.

Per track, three harness runs at the device level: the pattern bias at 0.3 with every dump (the parity input), the
bias at 0 (R3), and the signals switched off (L4). It fails when, on any track:
  - the firmware's outputs differ from the references beyond the documented firmware-only choices (rhythm_xref.failures);
  - the firmware differs from its mirror (rhythm_signals_ref.py);
  - the events or RhythmSignals' per-frame inputs change with the pattern bias (R3);
  - a pre-existing output changes with the signals off (L4);
  - S3's counts (plan 4.7) differ from its reference after any cycle call (s3_xref.replay on the --s3-dump);
  - the kick evidence (plan 4.25) differs from its reference (kick_evidence_xref.replay), changes with the pattern
    bias (its R3), or anything else changes with it off (its L4, S3's dump included; both runs with the kick gate off,
    since the gate reads the kick evidence);
  - with the kick gate off (--no-kick-gate=1; plan 4.25, owner 2026-12-06) anything changes outside S3's and the
    trust Q's outputs (rhythm_xref.gate_l4_check). The gate's own parity is the references above, which replay the
    chip's kick-evidence decisions;
  - the snare score (SNARE_DETECTION_RESEARCH_2026_12.md 9, stage D), either configuration, differs from the stage D
    reference on the exact frame dump (snare_xref.check_run), changes with the pattern bias (R3), or anything else
    changes with it off (its L4, S3's dump included);
and when a named wrong variant (rhythm_xref.MUTANTS, and R3's biased-picks mutant) is caught on no track.

The parity needs audio, not labels, so it runs on all 18 tracks: the owner's complete reviews are among them.
The reported differences (reference-rule replays, source votes vs the study's, the rings' effect, the boxcar
lockSupport, the pattern-dump peakiness) are printed per track and written to --json. (The pattern-sequence table's
and the cycle choice's parity and L4 ran here too until both were removed, 2026-12-08.)

    python tests/tracker/rhythm_signals_corpus.py --harness build/tracker_harness [--tracks a b] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kick_evidence_xref as KX  # noqa: E402
import rhythm_signals_ref as M  # noqa: E402
import rhythm_xref as X  # noqa: E402
import s3_xref as S3X  # noqa: E402
import snare_xref as SX  # noqa: E402
from parallel import DEFAULT_JOBS, map_tracks  # noqa: E402
from run_tracker_eval import CORPUS, DEVICE_LEVEL_DB, decode, find_ffmpeg  # noqa: E402


def check_track(stem: str, exe: str, ffmpeg: str, tmp: str) -> dict:
    d = Path(tmp) / stem
    d.mkdir(parents=True, exist_ok=True)
    pcm = d / "in.pcm"
    decode(ffmpeg, CORPUS / f"{stem}.mp3", pcm, DEVICE_LEVEL_DB)
    dump = d / "s3dump.csv"
    base = X.harness(exe, pcm, d / "base", ["--onset-pattern-bias=0.3", f"--s3-dump={dump}"])
    ke_s3 = d / "s3dump_noke.csv"
    no_ke = X.harness(exe, pcm, d / "noke", ["--onset-pattern-bias=0.3", "--no-kick-evidence=1", f"--s3-dump={ke_s3}",
                                             "--no-kick-gate=1"])
    ng_s3 = d / "s3dump_nogate.csv"
    no_gate = X.harness(exe, pcm, d / "nogate", ["--onset-pattern-bias=0.3", "--no-kick-gate=1", f"--s3-dump={ng_s3}"])
    sn0, sn0f = d / "snare0.csv", d / "snare0_full.csv"
    bias0 = X.harness(exe, pcm, d / "bias0", ["--onset-pattern-bias=0", f"--snare-dump={sn0}",
                                              f"--snare-full-dump={sn0f}"])
    snare = SX.harness(exe, pcm, d / "snare", ["--onset-pattern-bias=0.3"])
    s3_nosn = d / "s3dump_nosnare.csv"
    no_snare = X.harness(exe, pcm, d / "nosnare", ["--onset-pattern-bias=0.3", "--no-snare=1", f"--s3-dump={s3_nosn}"])
    off = X.harness(exe, pcm, d / "off", ["--onset-pattern-bias=0.3", "--no-rhythm-signals=1"])
    run = X.load(base)
    x = X.cross_reference(run)
    mirror = M.compare(run.trace, M.replay(run.trace, run.decisions))
    r3, l4 = X.r3_check(base, bias0), X.l4_check(base, off)
    fails = X.failures(x)
    if any(mirror["mismatches"].values()):
        fails.append(f"mirror: {mirror['mismatches']} first {mirror['first']}")
    if not (r3["inputs_identical"] and r3["events_identical"]):
        fails.append(f"R3: {r3}")
    if not all(v for k, v in l4.items() if k.endswith("_identical")):
        fails.append(f"L4: {l4}")
    s3 = S3X.replay(run, dump)
    fails += [f"S3: {f}" for f in S3X.failures(s3)]
    s3_caught = [m for m in S3X.MUTANTS if S3X.mutant_failures(run, dump, m)]
    ke = KX.replay(base["sig"])
    fails += [f"kick evidence: {f}" for f in KX.failures(ke)]
    ke_r3 = KX.r3_check(base, bias0)
    if not ke_r3["kick_evidence_identical"]:
        fails.append(f"kick evidence R3: {ke_r3}")
    ke_l4 = KX.l4_check(no_gate, no_ke, ((ng_s3, ke_s3),))
    if not (all(v for k, v in ke_l4.items() if k.endswith("_identical")) and ke_l4["evidence_off"]):
        fails.append(f"kick evidence L4: {ke_l4}")
    ke_caught = [m for m in KX.CHIP_MUTANTS if KX.chip_mutant_failures(base["sig"], d, m)]
    gate_l4 = X.gate_l4_check(base, no_gate)
    if X.gate_l4_failures(gate_l4):
        fails.append(f"kick gate L4: {gate_l4}")
    sn = SX.check_run(snare)
    for tag, r in sn.items():
        fails += [f"snare {tag}: {f}" for f in r["failures"]]
        if r["degenerate_z"] > max(1, r["candidates"] // 100):
            fails.append(f"snare {tag}: {r['degenerate_z']} constant-feature z differences")
    sn_r3 = SX.r3_check(snare, {"frames": bias0["frames"], "snare": sn0, "snare_full": sn0f}, both_exact=False)
    if not (sn_r3["snare_identical"] and sn_r3["snare_full_identical"] and sn_r3["upulse_identical"]
            and sn_r3["shadow_is_pulse_at_0"]):
        fails.append(f"snare R3: {sn_r3}")
    also = [(base[k], no_snare[k]) for k in ("pat", "frames", "acf", "sig")] + [(dump, s3_nosn)]
    sn_l4 = SX.l4_check(base, no_snare, also, pl_reads_snare=True)   # the default rule, K_gate, reads snare events
    if not (all(v for k, v in sn_l4.items() if k.endswith("_identical")) and sn_l4["score_ran"]):
        fails.append(f"snare L4: {sn_l4}")
    caught = [m for m in X.MUTANTS if X.mutant_failures(run, m)]
    r3_mutant = X.r3_mutant_check(base, bias0)
    for p in d.rglob("*"):   # keep the runner's disk small: the pcm and the dumps are tens of MB per track
        if p.is_file():
            p.unlink()
    s3_sum = {"cycles": s3["cycles"], "compared": s3["compared"], "active": s3["active"], "inexact": s3["inexact"]}
    evidence = {"events": ke["events"], "decided": ke["decided"], "confirmed": ke["confirmed"],
                "abstained": ke["abstained"], "gate_lines_differ": gate_l4["gate_lines_differ"]}
    snare_sum = {tag: {k: r[k] for k in ("candidates", "events_chip", "ties", "degenerate_z", "max_dp")}
                 for tag, r in sn.items()}
    return {"track": stem, "failures": fails,
            "summary": {**X.summary(x), "s3": s3_sum, "kick_evidence": evidence,
                        "snare": snare_sum},
            "r3": r3, "l4": l4,
            "mirror_calls": mirror["calls"], "mutants_caught": caught, "r3_mutant_caught": r3_mutant,
            "s3_mutants_caught": s3_caught, "ke_mutants_caught": ke_caught}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", required=True)
    ap.add_argument("--tracks", nargs="*")
    ap.add_argument("--ffmpeg")
    ap.add_argument("--jobs", type=int, default=DEFAULT_JOBS)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    stems = a.tracks or sorted(p.stem for p in CORPUS.glob("*.mp3"))
    if not stems:
        print(f"no corpus tracks under {CORPUS}: init the corpus submodule", file=sys.stderr)
        return 2
    ffmpeg = find_ffmpeg(a.ffmpeg)
    sys.stdout.flush()
    with tempfile.TemporaryDirectory() as tmp:
        results = list(map_tracks(partial(check_track, exe=a.harness, ffmpeg=ffmpeg, tmp=tmp), stems, a.jobs))
    bad = 0
    for r in results:
        status = "FAIL" if r["failures"] else "ok"
        print(f"{status:4s} {r['track']:28s} {json.dumps(r['summary'])}")
        print(f"     R3 bias changed onsets: {r['r3']['bias_changed_onsets']}  mutants caught: {r['mutants_caught']}")
        for f in r["failures"]:
            print(f"     - {f}")
        bad += bool(r["failures"])
    uncaught = [m for m in X.MUTANTS if not any(m in r["mutants_caught"] for r in results)]
    uncaught += [m for m in S3X.MUTANTS if not any(m in r["s3_mutants_caught"] for r in results)]
    uncaught += [m for m in KX.CHIP_MUTANTS if not any(m in r["ke_mutants_caught"] for r in results)]
    if uncaught:
        print(f"FAIL mutants passed parity on every track: {uncaught}")
    r3_mut = any(r["r3_mutant_caught"] for r in results)
    if not r3_mut:
        print("FAIL R3's biased-picks mutant was caught on no track (the bias changed nothing)")
    if a.json:
        a.json.write_text(json.dumps(results, indent=1, default=str))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as fh:
            fh.write("### RhythmSignals vs the independent references, R3, L4 (corpus)\n\n```\n")
            for r in results:
                fh.write(f"{'FAIL' if r['failures'] else 'ok':4s} {r['track']:28s} {json.dumps(r['summary'])}\n")
            fh.write("```\n")
    print(f"{len(results) - bad}/{len(results)} tracks pass")
    return 1 if bad or uncaught or not r3_mut else 0


if __name__ == "__main__":
    sys.exit(main())
