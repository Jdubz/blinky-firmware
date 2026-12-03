"""The firmware core builds with -Ofast (-ffinite-math-only): the compiler may assume no NaN and drop isnan() tests,
and a NaN printed with print() is "nan", which is not JSON. On 2026-12-03 the coupled-rhythm signals used NaN for
"not measured": the nRF52840 printed nan into its stream and the server parsed no audio lines (hardware test, #226).
So the signal code, the tracker and the stream must not test for NaN or make one: "not measured" is a flag."""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FILES = ["blinky-things/audio/RhythmSignals.h", "blinky-things/audio/AudioTracker.cpp",
         "blinky-things/audio/AudioTracker.h", "blinky-things/inputs/SerialConsole.cpp"]
PATTERNS = [re.compile(r"\bisnan\s*\("), re.compile(r"\bNAN\b"), re.compile(r"std::nan\s*\(")]


def code_lines(text):
    """The text with // and /* */ comments removed (a comment may name the rule)."""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return [re.sub(r"//.*", "", ln) for ln in text.splitlines()]


def test_no_nan_tests_or_nan_values_in_firmware_signal_code():
    hits = []
    for f in FILES:
        for i, ln in enumerate(code_lines((REPO / f).read_text()), 1):
            if any(p.search(ln) for p in PATTERNS):
                hits.append(f"{f}:{i}: {ln.strip()}")
    assert not hits, "NaN tests or values (dropped under -Ofast):\n" + "\n".join(hits)


def test_the_lint_catches_what_it_should():
    bad = ["if (isnan(x)) y = 0;", "float v = NAN;", "x = std::nan(\"\");"]
    ok = ["// isnan() is dropped under -Ofast", "bool hasRep = false;"]
    assert all(any(p.search(ln) for p in PATTERNS) for ln in code_lines("\n".join(bad)))
    assert not any(any(p.search(ln) for p in PATTERNS) for ln in code_lines("\n".join(ok)))
