#!/usr/bin/env bash
# The pattern lock studies' helpers (tests/tracker/pl_cycles.h, study_stats.h): their known-answer tests
# (tests/tracker/test_pl_cycles.cpp) at -O0, -O2 and under UBSan + ASan, then every must-fail mutant (PLS_MUTANT)
# must fail them. Needs the corpus's C++ scorer (blinky-corpus cpp/, the pattern lock score: corpus PR #70).
#
#   tests/tracker/test_pl_cycles.sh [SCORER_INCLUDE_DIR] [BUILD_DIR]   (defaults: corpus/cpp, build)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
INC="${1:-$ROOT/corpus/cpp}"
OUT="${2:-$ROOT/build}"
CXX="${CXX:-g++}"
MUTANTS="1 2 3 4 5 6 7 8 13 14"
[ -f "$INC/blinky_scoring/pattern_lock_score.h" ] || {
    echo "no pattern lock scorer at $INC (blinky_scoring/pattern_lock_score.h): the corpus pin needs blinky-corpus#70" >&2
    exit 2
}
mkdir -p "$OUT"
FLAGS=(-std=c++17 -Wall -Wextra -Werror -Wno-psabi -I"$INC" -I"$ROOT/tests/tracker")
SRC="$ROOT/tests/tracker/test_pl_cycles.cpp"
# -no-pie on the ASan build: GCC <14's ASan heap sits where a PIE lands ~1 run in 4 at vm.mmap_rnd_bits=32
# (DEADLYSIGNAL at start; setarch -R is refused under Docker's seccomp), as every ASan step in pr-validation.yml.
for variant in "-O0" "-O2" "-O1 -g -fsanitize=undefined,address -no-pie -fno-sanitize-recover=all"; do
    # shellcheck disable=SC2086  # the variant is a list of flags
    "$CXX" "${FLAGS[@]}" $variant "$SRC" -o "$OUT/test_pl_cycles"
    echo "-- test_pl_cycles $variant"
    "$OUT/test_pl_cycles"
done
survived=0
for m in $MUTANTS; do
    "$CXX" "${FLAGS[@]}" -O1 -DPLS_MUTANT="$m" "$SRC" -o "$OUT/test_pl_cycles_m$m"
    if "$OUT/test_pl_cycles_m$m" > "$OUT/pls_mutant_$m.txt" 2>&1; then
        echo "mutant $m passed the tests: they don't catch it"
        survived=1
    else
        echo "mutant $m caught: $(grep -c FAIL "$OUT/pls_mutant_$m.txt") check(s) failed"
    fi
done
[ "$survived" -eq 0 ] || { echo "a mutant survived" >&2; exit 1; }
echo "pl_cycles: tests and mutants passed"
