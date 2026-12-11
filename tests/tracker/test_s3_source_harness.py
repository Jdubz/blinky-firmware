"""L2 for the harness's S3 switches (plan 4.28, the snare memory by PL; tracker_harness.cpp --s3-events,
--s3-couple-dump/--s3-couple-from, --vote-dump) on synthetic audio:

  no influence   the new dumps move nothing (every other output byte for byte with and without them), and S3 on the
                 kick events with the couplings replayed is the reference run byte for byte (the replay is the identity
                 when the memory's events are the reference run's)
  isolation      S3 on snare D's or the high-band events, couplings replayed, moves only S3's own outputs, S2's
                 agreement and the trust Q (contribution_study.s3_source's check, which the study also runs)
  learning       S3 on snare D learns where the snares are: the cycle choice on its counts predicts the snares of A4,
                 A5 and A14 and not their kick-only positions; the restored build's S3 is the plain build's in every mode
  refusals       a couple file from another run, one cut short, and --s3-events off the kicks without --no-kick-gate=1
                 exit non-zero (no silent fallback)
  vote dump      one line per decision, the chip's vote with its gate, read by period_whatif.vote_series
"""

from __future__ import annotations

import os
import subprocess

import numpy as np
import pytest

import contribution_study as CS
import harness_lag as HL
import pattern_lock_study as PS
import period_whatif as PW
import rhythm_xref as X
import s3_xref as SX
import synth as S

EXE = os.environ.get("TRACKER_HARNESS")
RESTORED = os.environ.get("TRACKER_RESTORED_HARNESS")
harness = pytest.mark.skipif(not (EXE and RESTORED), reason="TRACKER_HARNESS or TRACKER_RESTORED_HARNESS not set")
FPS = 62.5
SAME = ("rows", "frames", "acf", "pat", "sig", "s3", "snare", "phase_trace", "pl")


def _pcm(name, d):
    pcm, truth = S.scenario(name)
    d.mkdir(parents=True, exist_ok=True)
    p = d / "in.pcm"
    pcm.tofile(p)
    return p, truth


def _run(exe, p, d, extra=(), with_new=True):
    args, extra_files = CS.base_args(d)
    if not with_new:
        args = [a for a in args if not a.startswith(("--vote-dump=", "--s3-couple-dump="))]
    files = X.harness(exe, p, d, [*args, *extra])
    files.update(extra_files)
    return files


def _ctx(name, tmp_path):
    p, truth = _pcm(name, tmp_path)
    files = _run(EXE, p, tmp_path / "run")
    run = X.load(files)
    return CS.Ctx(EXE, p, tmp_path, 60.0, run, files, SX.read_dump(files["s3"]), HL.KICK_EVENT_S,
                  restored_exe=RESTORED), truth


@harness
@pytest.mark.parametrize("name", ["A1", "A17"])
def test_the_new_dumps_and_the_kick_replay_move_nothing(tmp_path, name):
    p, _ = _pcm(name, tmp_path)
    plain = _run(EXE, p, tmp_path / "plain", with_new=False)
    base = _run(EXE, p, tmp_path / "base")
    replay = _run(EXE, p, tmp_path / "replay", [f"--s3-couple-from={base['couple']}"], with_new=False)
    for k in SAME:
        assert CS.same_bytes(plain[k], base[k]), f"the new dumps moved {k}"
        assert CS.same_bytes(base[k], replay[k]), f"the kick replay moved {k}"
    lines = base["couple"].read_text().splitlines()
    n_dec = sum(1 for ln in base["sig"].read_text().splitlines() if ln.startswith("D,"))
    assert sum(ln.startswith("D,") for ln in lines) == n_dec > 0


@harness
@pytest.mark.parametrize("events", CS.S3_SOURCES)
def test_s3_on_other_events_moves_only_s3(tmp_path, events):
    ctx, _ = _ctx("A17", tmp_path)
    out = CS.s3_source(ctx, events)
    assert out["check"]["differs"] == [] and out["check"]["calls"] == len(ctx.calls())
    for form in ("1x", "cc_chosen", "ps_table"):
        assert len(out[form]) == len(ctx.calls())
        assert [(s, q) for s, q, _ in out[form]] == [(s, q) for s, q, _ in CS.s3_masks(ctx.run, ctx.s3)]


@harness
@pytest.mark.parametrize("name", ["A4", "A5", "A14"])
def test_snare_memory_learns_the_snares(tmp_path, name):
    """Snares on alternate beats with kicks on every beat (A4, A14) or a syncopated kick line (A5): in the second half
    the cycle choice on snare D's events predicts the snares (its longer cycle holds the two-beat backbeat; S3's 1x at
    the beat cycle sees a snare in half its cycles) and not the kick-only positions; on the high-band events (the
    reference) far fewer of its predictions are snares."""
    ctx, truth = _ctx(name, tmp_path)
    sn = np.asarray(truth.snares, float)
    kk = np.asarray([k for k in truth.kicks if np.min(np.abs(sn - k)) > 0.05], float)

    def share(masks, lag, ref):
        t = np.concatenate([c[2] for c in PS.lock_cycles(masks, lag) if c[0] > 30.0] or [np.zeros(0)])
        assert len(t) > 10
        return float(np.mean([np.min(np.abs(ref - x)) <= 0.05 for x in t]))
    cc = CS.s3_source(ctx, "snare")["cc_chosen"]
    assert share(cc, HL.CANDIDATE_S, sn) > 0.75 and share(cc, HL.CANDIDATE_S, kk) < 0.1
    assert share(CS.s3_source(ctx, "high")["cc_chosen"], HL.KICK_EVENT_S, sn) < 0.4


@harness
@pytest.mark.parametrize("events", ["kicks", *CS.S3_SOURCES])
def test_the_restored_builds_s3_is_the_plain_builds(tmp_path, events):
    p, _ = _pcm("A4", tmp_path)
    base = _run(EXE, p, tmp_path / "base")
    extra = [f"--s3-events={events}", "--no-kick-gate=1", f"--s3-couple-from={base['couple']}"]
    a = _run(EXE, p, tmp_path / "a", extra, with_new=False)
    b = _run(RESTORED, p, tmp_path / "b", extra, with_new=False)
    for k in SAME:
        assert CS.same_bytes(a[k], b[k]), k


@harness
def test_refusals(tmp_path):
    p, _ = _pcm("A17", tmp_path)
    base = _run(EXE, p, tmp_path / "base")
    lines = base["couple"].read_text().splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith("D,"))
    f, v = lines[i].split(",")[1:]
    moved = tmp_path / "moved.txt"
    moved.write_text("\n".join(lines[:i] + [f"D,{int(f) + 1},{v}"] + lines[i + 1:]) + "\n")
    short = tmp_path / "short.txt"
    short.write_text("\n".join(lines[:-5]) + "\n")
    extra_line = tmp_path / "extra.txt"
    extra_line.write_text("\n".join(lines + ["D,999999999,0"]) + "\n")
    for bad in (moved, short, extra_line):
        with pytest.raises(subprocess.CalledProcessError):
            _run(EXE, p, tmp_path / bad.stem, [f"--s3-couple-from={bad}"], with_new=False)
    with pytest.raises(subprocess.CalledProcessError):
        _run(EXE, p, tmp_path / "nogate", ["--s3-events=snare"], with_new=False)
    with pytest.raises(subprocess.CalledProcessError):
        _run(EXE, p, tmp_path / "bogus", ["--s3-events=hats", "--no-kick-gate=1"], with_new=False)


@harness
def test_vote_dump_is_one_line_per_decision(tmp_path):
    """A1 (kicks on every beat): one vote line per decision, the gate open once kicks run, the vote within the IOI
    range, and on the beat or its half (the kick and high-band intervals merged) through most of the track."""
    p, truth = _pcm("A1", tmp_path)
    files = _run(EXE, p, tmp_path / "run")
    run = X.load(files)
    v = PW.vote_series(files["vote"], run.trace)
    assert len(v) == sum(1 for k, _, _ in run.trace if k == "D")
    vals = np.array([x for _, x in v if x > 0])
    assert len(vals) > 0.8 * len(v) and vals.max() < 80
    beat = float(np.median(np.diff(truth.kicks))) * FPS
    near = np.minimum(np.abs(vals - beat), np.abs(vals - beat / 2)) <= 0.04 * beat + 1
    assert near.mean() > 0.8
