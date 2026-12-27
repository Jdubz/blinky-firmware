#!/usr/bin/env bash
# Part C's Design 2 refit (tests/tracker/hit_refit.h, pcm_replay.h): the known-answer tests (test_hit_refit.cpp) at
# -O0, -O2 and under UBSan + ASan, every must-fail mutant (HRF_MUTANT 1-10: the fit sees the held-out track, the header
# check ignores the weights, the floor chosen on the held-out track, pumping kept without the AUROC gain, the raw-scale
# bias without the means, an AUROC tie a win, the bias penalised, soft F with the minor hits, the PCM shift's sign, the rig's delay the largest clear one), the
# tool built, and the generated header checked against the committed weights (hit_refit --check-header).
#
#   tests/tracker/test_hit_refit.sh [SCORER_INCLUDE_DIR] [BUILD_DIR]   (defaults: corpus/cpp, build)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
INC="${1:-$ROOT/corpus/cpp}"
OUT="${2:-$ROOT/build}"
CXX="${CXX:-g++}"
[ -f "$INC/blinky_scoring/drum_scoring.h" ] || { echo "no scorer at $INC" >&2; exit 2; }
mkdir -p "$OUT"
FLAGS=(-std=c++17 -Wall -Wextra -Werror -Wno-psabi -DARDUINO_ARCH_NRF52 -I"$INC" -I"$ROOT/blinky-things" -I"$ROOT/tests/tracker")
SRC="$ROOT/tests/tracker/test_hit_refit.cpp"
# -no-pie on the ASan build: GCC <14's ASan heap sits where a PIE lands ~1 run in 4 at vm.mmap_rnd_bits=32
for variant in "-O0" "-O2" "-O1 -g -fsanitize=undefined,address -no-pie -fno-sanitize-recover=all"; do
    # shellcheck disable=SC2086  # the variant is a list of flags
    "$CXX" "${FLAGS[@]}" $variant "$SRC" -o "$OUT/test_hit_refit"
    echo "-- test_hit_refit $variant"
    "$OUT/test_hit_refit"
done
survived=0
for m in $(seq 1 10); do
    "$CXX" "${FLAGS[@]}" -O2 -DHRF_MUTANT="$m" "$SRC" -o "$OUT/test_hit_refit_m$m"
    if "$OUT/test_hit_refit_m$m" > "$OUT/test_hit_refit_mutant_$m.txt" 2>&1; then
        echo "HRF_MUTANT $m passed the tests: they don't catch it"
        survived=1
    else
        echo "HRF_MUTANT $m caught: $(grep -c FAIL "$OUT/test_hit_refit_mutant_$m.txt") check(s) failed"
    fi
done
[ "$survived" -eq 0 ] || { echo "a mutant survived" >&2; exit 1; }
"$CXX" "${FLAGS[@]}" -O2 -pthread "$ROOT/tests/tracker/hit_refit.cpp" -o "$OUT/hit_refit"
"$OUT/hit_refit" --check-header "$ROOT/tests/tracker/hit_refit_weights.json" "$ROOT/blinky-things/audio/SnareWeightsRefit.h"
# the check refuses a header that isn't the weights' (a copy with one weight changed)
sed '0,/HIT_BIAS = /s/HIT_BIAS = -*[0-9]/&1/' "$ROOT/blinky-things/audio/SnareWeightsRefit.h" > "$OUT/SnareWeightsRefit_bad.h"
if cmp -s "$OUT/SnareWeightsRefit_bad.h" "$ROOT/blinky-things/audio/SnareWeightsRefit.h"; then
    echo "the bad header copy is unchanged: the check's own test can't run" >&2; exit 1
fi
if "$OUT/hit_refit" --check-header "$ROOT/tests/tracker/hit_refit_weights.json" "$OUT/SnareWeightsRefit_bad.h" > /dev/null; then
    echo "--check-header passed a header with a changed weight" >&2; exit 1
fi
echo "hit_refit: tests and mutants passed, the tool built, the header matches the weights"
