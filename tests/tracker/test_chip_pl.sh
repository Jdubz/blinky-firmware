#!/usr/bin/env bash
# The chip bundle scorer (tests/tracker/chip_pl.h): its known-answer tests (tests/tracker/test_chip_pl.cpp) at -O0, -O2
# and under UBSan + ASan, then every must-fail mutant (CPL_MUTANT 1-11) must fail them, and the tool compiles. Needs the
# corpus's C++ scorer (blinky-corpus cpp/, the pattern lock score) and gzip on PATH (no zlib).
#
#   tests/tracker/test_chip_pl.sh [SCORER_INCLUDE_DIR] [BUILD_DIR]   (defaults: corpus/cpp, build)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
INC="${1:-$ROOT/corpus/cpp}"
OUT="${2:-$ROOT/build}"
CXX="${CXX:-g++}"
MUTANTS=11
[ -f "$INC/blinky_scoring/pattern_lock_score.h" ] || {
    echo "no pattern lock scorer at $INC (blinky_scoring/pattern_lock_score.h)" >&2
    exit 2
}
mkdir -p "$OUT"
FLAGS=(-std=c++17 -Wall -Wextra -Werror -Wno-psabi -I"$INC" -I"$ROOT/blinky-things" -I"$ROOT/tests/tracker")
SRC="$ROOT/tests/tracker/test_chip_pl.cpp"
# -no-pie on the ASan build: GCC <14's ASan heap sits where a PIE lands ~1 run in 4 at vm.mmap_rnd_bits=32
# (DEADLYSIGNAL at start; setarch -R is refused under Docker's seccomp), as every ASan step in pr-validation.yml.
for variant in "-O0" "-O2" "-O1 -g -fsanitize=undefined,address -no-pie -fno-sanitize-recover=all"; do
    # shellcheck disable=SC2086  # the variant is a list of flags
    "$CXX" "${FLAGS[@]}" $variant "$SRC" -o "$OUT/test_chip_pl"
    echo "-- test_chip_pl $variant"
    "$OUT/test_chip_pl"
done
survived=0
for m in $(seq 1 "$MUTANTS"); do
    "$CXX" "${FLAGS[@]}" -O1 -DCPL_MUTANT="$m" "$SRC" -o "$OUT/test_chip_pl_m$m"
    if "$OUT/test_chip_pl_m$m" > "$OUT/cpl_mutant_$m.txt" 2>&1; then
        echo "mutant $m passed the tests: they don't catch it"
        survived=1
    else
        echo "mutant $m caught: $(grep -c FAIL "$OUT/cpl_mutant_$m.txt") check(s) failed"
    fi
done
[ "$survived" -eq 0 ] || { echo "a mutant survived" >&2; exit 1; }
"$CXX" "${FLAGS[@]}" -O2 -pthread "$ROOT/tests/tracker/chip_pl.cpp" -o "$OUT/chip_pl"
echo "chip_pl: tests and mutants passed, the tool built"
