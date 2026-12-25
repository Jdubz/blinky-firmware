#!/usr/bin/env python3
"""No Python in the audio workflow (owner, 2026-12-25; CLAUDE.md, "C++ only for audio logic and studies").

Audio logic, its variants, what-ifs and studies are C++: the exact code the chips run, in the host harness and
C++ study programs. A Python implementation, reference, mirror or study of audio logic is refused.

The Python CI gates written before the rule (tests/tracker/PYTHON_GATES.txt) stay until each is rewritten in C++.
That list may only shrink:
  - any .py or .ipynb file under tests/tracker/ or blinky-things/ that the list doesn't name fails;
  - an entry the base's list doesn't have fails (nothing joins it, ever);
  - an entry naming a file that doesn't exist fails (deleting a gate deletes its entry);
  - the list itself stays, empty once the last gate is gone: without it every Python file fails, and a base that
    has this check but no list allows no entries.

    python3 scripts/check_no_python_audio.py [--base REF]
    python3 scripts/check_no_python_audio.py --tracked FILE [--base-list FILE] --root SNAPSHOT

The first form reads git (CI: --base is the PR's base). The second is the git hooks' (scripts/fast_checks.sh): git
runs there before its snapshot is written, so the tracked files and the base's list come in files: --base-list names a
file that is absent when the base has no list, and --base-had-check says whether the base had this script. Without a
base the growth check is skipped, and said so.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

LIST = "tests/tracker/PYTHON_GATES.txt"
AUDIO_DIRS = ("tests/tracker/", "blinky-things/")
SUFFIXES = (".py", ".ipynb")


def entries(text: str) -> set[str]:
    out = set()
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.add(line)
    return out


def tracked(root: Path, listing: str | None) -> list[str]:
    if listing is not None:
        names = Path(listing).read_text().splitlines()
    else:
        names = subprocess.run(["git", "ls-files"], cwd=root, capture_output=True, text=True, check=True).stdout.splitlines()
    return [f for f in names if f and (root / f).exists()]


def base_state(a) -> tuple[str | None, bool]:
    """The base's list (None when it has none) and whether the base had this check."""
    if a.base_list is not None:
        p = Path(a.base_list)
        return (p.read_text() if p.exists() else None), a.base_had_check
    show = lambda path: subprocess.run(["git", "show", f"{a.base}:{path}"], cwd=a.root,  # noqa: E731
                                       capture_output=True, text=True)
    r = show(LIST)
    return (r.stdout if r.returncode == 0 else None), show("scripts/check_no_python_audio.py").returncode == 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", help="a commit whose list this one may not grow beyond")
    ap.add_argument("--root", default=".", help="the tree to check (default: the working directory)")
    ap.add_argument("--tracked", help="a file listing the tracked files, one per line (instead of git ls-files)")
    ap.add_argument("--base-list", help="the base's list, read from a file (absent: the base has none)")
    ap.add_argument("--base-had-check", action="store_true", help="with --base-list: the base had this script")
    a = ap.parse_args()
    root = Path(a.root).resolve()

    list_path = root / LIST
    errors: list[str] = []
    if list_path.exists():
        allowed = entries(list_path.read_text())
    else:
        allowed = set()
        errors.append(f"{LIST} is missing: it stays (empty once the last Python gate is rewritten in C++)")

    for f in tracked(root, a.tracked):
        if f.startswith(AUDIO_DIRS) and f.endswith(SUFFIXES) and f not in allowed:
            errors.append(f"{f}: Python in the audio workflow. Write it in C++ (the code the chips run); "
                          f"no Python implementation, reference, mirror or study of audio logic")
    for f in sorted(allowed):
        if not (root / f).exists():
            errors.append(f"{LIST}: {f} doesn't exist: delete its entry")

    if a.base or a.base_list is not None:
        old, had_check = base_state(a)
        if old is None and not had_check:
            print(f"note: the base predates this check: this change introduces {LIST}")
        else:
            for f in sorted(allowed - entries(old or "")):
                errors.append(f"{LIST}: {f} added: the list only shrinks (each gate leaves when its C++ "
                              f"replacement lands; nothing joins it)")
    else:
        print("note: no base: the list's growth isn't checked here")

    for e in errors:
        print(f"error: {e}")
    if errors:
        return 1
    print(f"ok: {len(allowed)} Python gate file(s) left to rewrite in C++")
    return 0


if __name__ == "__main__":
    sys.exit(main())
