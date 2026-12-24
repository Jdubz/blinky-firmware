"""The beat-level what-if's harness switches (coupled-rhythm plan 9, "The √m level rule and the decision between
levels", 2026-12-24): --beat-level scores only the ordinary x1 candidates (2: and x3), --snare-at-bar folds K_SNARE at
the bar as K_SOFT is. Diagnostics, never a chip setting; each switch has its wrong variant (the switch off)."""
import collections
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(__file__))
import synth as S  # noqa: E402

EXE = os.environ.get("TRACKER_HARNESS", str(Path(__file__).resolve().parents[2] / "build" / "tracker_harness"))
pytestmark = pytest.mark.skipif(not os.path.exists(EXE), reason="tracker_harness not built")


def run(pcm, d: Path, extra=()):
    p = d / "in.pcm"
    pcm.tofile(p)
    subprocess.run([EXE, str(p), str(d / "r.csv"), "60", "0.25", "1", f"--acf-trace={d}/t.csv",
                    f"--pl-dump={d}/pl.csv", *extra], check=True, capture_output=True)
    mult = collections.Counter(int(r[6]) for r in (line.split(",") for line in open(d / "t.csv")) if r[2] == "1")
    masks = []
    for line in open(d / "pl.csv"):
        head, _, bins = line.strip().partition("|")
        masks.append((int(head.split(",")[0]), tuple(int(x) for x in bins.split(",") if x)))
    return mult, masks


def test_beat_level_decides_only_the_beat(tmp_path):
    """A17 (the sparse breakbeat) decides x2 and x4 on most decisions without the switch; with --beat-level=1 every
    decision is x1, and every candidate the dump keeps is an ordinary x1 (none abstains: x1 always exists here)."""
    pcm = S.scenario("A17")[0]
    off, _ = run(pcm, tmp_path)
    assert sum(n for m, n in off.items() if m > 1) > 100, off          # the wrong variant: bars decide
    dump = tmp_path / "bl.csv"
    on, _ = run(pcm, tmp_path, ("--beat-level=1", f"--beat-level-dump={dump}"))
    assert set(on) == {1}, on
    rows = [r.strip().split(",") for r in open(dump)][1:]
    assert rows and all(r[3] == "filter" for r in rows), {r[3] for r in rows}
    assert all((r[8] == "1") == (r[6] == "1" and r[7] == "0") for r in rows)


def test_beat_level_2_lets_the_triple_bar_compete(tmp_path):
    """A16 with --beat-level=2: x1 and x3 only (a few x3 there), never x2 or x4."""
    on, _ = run(S.scenario("A16")[0], tmp_path, ("--beat-level=2",))
    assert set(on) <= {1, 3} and on[3] > 0, on


def test_snare_at_bar_reads_the_backbeat(tmp_path):
    """Claps on beats 2 and 4 over four-on-the-floor kicks, beat-length cycles: K_SNARE folded at the bar predicts the
    clap on every other cycle, so neighbouring cycles' masks differ (0.99 when built); folded at the cycle (the wrong
    variant) the clap is averaged into every beat and the masks barely change (0.17)."""
    tr = S._Track(60, 0, None)
    tr.bars(S.FOUR_FLOOR_CLAP, 124, 0.0, 32)
    pcm = tr.render()
    base = ("--beat-level=1", "--pl-variant=K_snare")

    def differ(extra):
        _, masks = run(pcm, tmp_path, base + extra)
        late = [m for f, m in masks if f > 20 * 62.5]
        assert len(late) > 60, len(late)
        return sum(a != b for a, b in zip(late, late[1:])) / (len(late) - 1), late

    on, late = differ(("--snare-at-bar=1",))
    off, _ = differ(())
    empty = sum(not m for m in late) / len(late)
    assert on >= 0.9 and 0.3 <= empty <= 0.7, (on, empty)
    assert off <= 0.5, off


def test_beat_level_shares_the_filter_hook(tmp_path):
    pcm = S.scenario("A1")[0]
    p = tmp_path / "in.pcm"
    pcm.tofile(p)
    fam = tmp_path / "fam.csv"
    fam.write_text("0,30\n")
    r = subprocess.run([EXE, str(p), str(tmp_path / "r.csv"), "60", "0.25", "1", "--beat-level=1", f"--family={fam}",
                        "--family-filter=1"], capture_output=True, text=True)
    assert r.returncode == 2 and "one filter hook" in r.stderr, r.stderr
