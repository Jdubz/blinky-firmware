#!/usr/bin/env bash
# The chip bundle scorer (tests/tracker/chip_pl.h), its onset verifier study (tests/tracker/chip_verifier.h) and the
# pattern lock's shadow replay (tests/tracker/pl_shadow.h): their known-answer tests (tests/tracker/test_chip_pl.cpp,
# tests/tracker/test_chip_verifier.cpp, tests/tracker/test_pl_shadow_replay.cpp) at -O0, -O2 and under UBSan + ASan,
# then every must-fail mutant (CPL_MUTANT 1-11, CPV_MUTANT 1-16, SHD_MUTANT 1-5) must fail them, and the tool compiles.
# Needs the corpus's C++ scorer (blinky-corpus cpp/: the pattern lock score and drum_pick_truth) and gzip on PATH (no
# zlib).
#
#   tests/tracker/test_chip_pl.sh [SCORER_INCLUDE_DIR] [BUILD_DIR]   (defaults: corpus/cpp, build)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
INC="${1:-$ROOT/corpus/cpp}"
OUT="${2:-$ROOT/build}"
CXX="${CXX:-g++}"
[ -f "$INC/blinky_scoring/pattern_lock_score.h" ] || {
    echo "no pattern lock scorer at $INC (blinky_scoring/pattern_lock_score.h)" >&2
    exit 2
}
grep -q "drum_pick_truth" "$INC/blinky_scoring/drum_scoring.h" || {
    echo "no drum_pick_truth in $INC/blinky_scoring/drum_scoring.h (blinky-corpus too old)" >&2
    exit 2
}
mkdir -p "$OUT"
FLAGS=(-std=c++17 -Wall -Wextra -Werror -Wno-psabi -I"$INC" -I"$ROOT/blinky-things" -I"$ROOT/tests/tracker")
survived=0
# test file, its mutant macro, its mutant count
for suite in "test_chip_pl CPL_MUTANT 11" "test_chip_verifier CPV_MUTANT 16" "test_pl_shadow_replay SHD_MUTANT 5"; do
    read -r name macro mutants <<< "$suite"
    SRC="$ROOT/tests/tracker/$name.cpp"
    # -no-pie on the ASan build: GCC <14's ASan heap sits where a PIE lands ~1 run in 4 at vm.mmap_rnd_bits=32
    # (DEADLYSIGNAL at start; setarch -R is refused under Docker's seccomp), as every ASan step in pr-validation.yml.
    for variant in "-O0" "-O2" "-O1 -g -fsanitize=undefined,address -no-pie -fno-sanitize-recover=all"; do
        # shellcheck disable=SC2086  # the variant is a list of flags
        "$CXX" "${FLAGS[@]}" $variant "$SRC" -o "$OUT/$name"
        echo "-- $name $variant"
        "$OUT/$name"
    done
    for m in $(seq 1 "$mutants"); do
        "$CXX" "${FLAGS[@]}" -O1 -D"$macro"="$m" "$SRC" -o "$OUT/${name}_m$m"
        if "$OUT/${name}_m$m" > "$OUT/${name}_mutant_$m.txt" 2>&1; then
            echo "$macro $m passed the tests: they don't catch it"
            survived=1
        else
            echo "$macro $m caught: $(grep -c FAIL "$OUT/${name}_mutant_$m.txt") check(s) failed"
        fi
    done
done
[ "$survived" -eq 0 ] || { echo "a mutant survived" >&2; exit 1; }
"$CXX" "${FLAGS[@]}" -O2 -pthread "$ROOT/tests/tracker/chip_pl.cpp" -o "$OUT/chip_pl"
echo "chip_pl: tests and mutants passed, the tool built"
