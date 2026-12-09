"""scripts/check_static_init.py: comments are not code, and code after a comment is."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import check_static_init  # noqa: E402


def flagged(tmp_path: Path, source: str) -> list[int]:
    path = tmp_path / "x.cpp"
    path.write_text(source)
    return [i["line"] for i in check_static_init.check_file(path)]


def test_global_construction_is_flagged(tmp_path: Path) -> None:
    assert flagged(tmp_path, "AdaptiveMic mic(1, 2);  // trailing comment\n") == [1]


def test_code_inside_a_block_comment_is_not(tmp_path: Path) -> None:
    src = "/* Don't write\nAdaptiveMic mic(1, 2);\n   like this */\nint x;\n"
    assert flagged(tmp_path, src) == []


def test_code_after_a_leading_block_comment_is(tmp_path: Path) -> None:
    src = "/* note */ AdaptiveMic mic(1, 2);\n/* a\n * b */ BatteryMonitor bat(3);\n"
    assert flagged(tmp_path, src) == [1, 3]


def test_comment_markers_in_strings_and_chars_are_not_comments(tmp_path: Path) -> None:
    src = 'const char* u = "http://x /*";\nchar q = \'"\';\nAdaptiveMic mic(1, 2);\n'
    assert flagged(tmp_path, src) == [3]


def test_inside_a_function_is_not_flagged(tmp_path: Path) -> None:
    assert flagged(tmp_path, "void f() {\n  AdaptiveMic mic(1, 2);\n}\n") == []
