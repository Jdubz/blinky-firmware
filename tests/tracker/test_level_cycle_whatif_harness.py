"""The level-invariant cycle what-if's harness switch (coupled-rhythm plan 9, 2026-12-24): --level-cycle=1 gives the
pattern lock the decided family's bar as its cycle (PatternLockSignal::levelCycleWhatIf), so a level flap inside the
family moves neither the period nor the bar's phase. Diagnostics, never a chip setting; --level-cycle=2 is its wrong
variant (every report at a subdivision starts a bar cycle: the right period, the phase moved every beat)."""
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(__file__))
import synth as S  # noqa: E402

EXE = os.environ.get("TRACKER_HARNESS", str(Path(__file__).resolve().parents[2] / "build" / "tracker_harness"))
pytestmark = pytest.mark.skipif(not os.path.exists(EXE), reason="tracker_harness not built")
FPS = 62.5


def run(pcm, d: Path, extra=()):
    p = d / "in.pcm"
    pcm.tofile(p)
    r = subprocess.run([EXE, str(p), str(d / "r.csv"), "60", "0.25", "1", f"--pl-dump={d}/pl.csv", *extra],
                       check=True, capture_output=True, text=True)
    rows = [line.split("|")[0].split(",") for line in open(d / "pl.csv")]
    period = [float(x[2]) for x in rows]
    start = [float(x[0]) - float(x[1]) for x in rows]
    within = sum(abs(b - a) > 0.04 * a and abs(math.log2(b / a) - round(math.log2(b / a))) <= math.log2(1.06)
                 for a, b in zip(period, period[1:]))
    return period, start, within, r.stderr


def counts(stderr):
    line = next(x for x in stderr.splitlines() if x.startswith("level-cycle:"))
    w = line.split()
    return dict(zip(w[1::2], (int(x) for x in w[2::2])))


def test_level_flaps_leave_the_bar(tmp_path):
    """A17 (the sparse breakbeat): the tracker's cycle flaps between levels of one family (4 power-of-two switches
    when built); with the switch the pattern lock's cycle is the bar throughout (no such switch, bar-length periods)
    and the reports inside a running bar are skipped."""
    pcm = S.scenario("A17")[0]
    _, _, off, _ = run(pcm, tmp_path)
    assert off >= 3, off                                         # the wrong variant (no switch): the level flaps
    period, _, on, err = run(pcm, tmp_path, ("--level-cycle=1",))
    c = counts(err)
    assert on == 0 and c["skipped"] > 0 and c["passed"] == 0, (on, c)
    assert 1.5 * FPS * 0.96 <= statistics.median(period) <= 3.0 * FPS * 1.04, statistics.median(period)


def test_the_bar_keeps_its_phase(tmp_path):
    """Four-on-the-floor with claps, the tracker held at the beat (--beat-level=1): with the switch each bar cycle
    starts one bar after the last (four beats); the wrong variant starts one every beat."""
    tr = S._Track(60, 0, None)
    tr.bars(S.FOUR_FLOOR_CLAP, 124, 0.0, 32)
    pcm = tr.render()

    def spacing(mode):
        period, start, _, err = run(pcm, tmp_path, ("--beat-level=1", f"--level-cycle={mode}"))
        late = [i for i, s in enumerate(start) if s > 20 * FPS]
        assert len(late) > 5, len(late)
        d = statistics.median(start[i + 1] - start[i] for i in late[:-1])
        p = statistics.median(period[i] for i in late)
        assert abs(p - 4 * FPS * 60 / 124) <= 0.04 * p, p     # the bar: four beats
        return d / p, counts(err)

    on, c = spacing(1)
    assert abs(on - 1.0) <= 0.04 and c["skipped"] > 0, (on, c)
    off, c2 = spacing(2)
    assert off <= 0.3 and c2["skipped"] == 0, (off, c2)


def test_level_cycle_takes_1_or_2(tmp_path):
    p = tmp_path / "in.pcm"
    S.scenario("A1")[0].tofile(p)
    r = subprocess.run([EXE, str(p), str(tmp_path / "r.csv"), "60", "0.25", "1", "--level-cycle=3"],
                       capture_output=True, text=True)
    assert r.returncode == 2 and "--level-cycle must be 1 or 2" in r.stderr, r.stderr
