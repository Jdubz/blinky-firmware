"""L2 for the harness's S3 switches (plan 4.28, the snare memory by PL; tracker_harness.cpp --s3-events,
--s3-couple-dump/--s3-couple-from, --vote-dump) on synthetic audio:

  no influence   the new dumps move nothing (every other output byte for byte with and without them), and S3 on the
                 kick events with the couplings replayed is the reference run byte for byte (the replay is the identity
                 when the memory's events are the reference run's)
  restored       the restored build's S3 (restored_402.patch) is the plain build's in every mode
  refusals       a couple file from another run, one cut short, and --s3-events off the kicks without --no-kick-gate=1
                 exit non-zero (no silent fallback)
  vote dump      one line per decision, the chip's vote with its gate (gate_support.vote_series)
"""

from __future__ import annotations

import os
import subprocess

import numpy as np
import pytest

import gate_support as G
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
    args, extra_files = G.base_args(d)
    if not with_new:
        args = [a for a in args if not a.startswith(("--vote-dump=", "--s3-couple-dump="))]
    files = G.harness(exe, p, d, [*args, *extra])
    files.update(extra_files)
    return files


@harness
@pytest.mark.parametrize("name", ["A1", "A17"])
def test_the_new_dumps_and_the_kick_replay_move_nothing(tmp_path, name):
    p, _ = _pcm(name, tmp_path)
    plain = _run(EXE, p, tmp_path / "plain", with_new=False)
    base = _run(EXE, p, tmp_path / "base")
    replay = _run(EXE, p, tmp_path / "replay", [f"--s3-couple-from={base['couple']}"], with_new=False)
    for k in SAME:
        assert G.same_bytes(plain[k], base[k]), f"the new dumps moved {k}"
        assert G.same_bytes(base[k], replay[k]), f"the kick replay moved {k}"
    lines = base["couple"].read_text().splitlines()
    n_dec = sum(1 for ln in base["sig"].read_text().splitlines() if ln.startswith("D,"))
    assert sum(ln.startswith("D,") for ln in lines) == n_dec > 0


@harness
@pytest.mark.parametrize("events", ["kicks", "snare", "high"])   # every --s3-events source
def test_the_restored_builds_s3_is_the_plain_builds(tmp_path, events):
    p, _ = _pcm("A4", tmp_path)
    base = _run(EXE, p, tmp_path / "base")
    extra = [f"--s3-events={events}", "--no-kick-gate=1", f"--s3-couple-from={base['couple']}"]
    a = _run(EXE, p, tmp_path / "a", extra, with_new=False)
    b = _run(RESTORED, p, tmp_path / "b", extra, with_new=False)
    for k in SAME:
        assert G.same_bytes(a[k], b[k]), k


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
    trace = G.parse_trace(files["sig"])
    v = G.vote_series(files["vote"], trace)
    assert len(v) == sum(1 for k, _, _ in trace if k == "D")
    vals = np.array([x for _, x in v if x > 0])
    assert len(vals) > 0.8 * len(v) and vals.max() < 80
    beat = float(np.median(np.diff(truth.kicks))) * FPS
    near = np.minimum(np.abs(vals - beat), np.abs(vals - beat / 2)) <= 0.04 * beat + 1
    assert near.mean() > 0.8
