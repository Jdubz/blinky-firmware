#!/usr/bin/env bash
# One tracker study (tests/tracker/*_study.py): build the harnesses, pass the test gate, run the study. The one
# definition, run by GitHub (.github/workflows/tracker-study.yml) and by the owner's build service (blinky_time
# build-service, POST /v1/studies; from the test box: scripts/testbox/tracker_study.py).
#
#   STUDY=contribution FEATURES=K_snare,K SHIFTS=0 scripts/ci/tracker_study.sh OUT_DIR
#
# The caller checks out the commit with its history (before_after builds its base from another ref, contribution
# the firmware before #402) and puts the corpus's current main at corpus/: the owner's complete reviews land there,
# and the test gate and almost every study read them. OUT_DIR gets study.txt, study.json and what else the study
# writes. Nothing here needs the network.
#
# Environment: STUDY (below), BASE (before_after's other side, default staging), FPS (60), FEATURES and SHIFTS
# (contribution only).
set -euo pipefail
OUT="${1:?usage: STUDY=name $0 OUT_DIR}"
STUDY="${STUDY:?which study}"
BASE="${BASE:-staging}"
FPS="${FPS:-60}"
FEATURES="${FEATURES:-}"
SHIFTS="${SHIFTS:-0,-0.5,-0.25,0.25,0.5}"
cd "$(dirname "$0")/../.."
mkdir -p build "$OUT"
OUT="$(cd "$OUT" && pwd)"

# Which script, and with what. First, so a wrong name fails before the gate runs.
extra=()
if [ "$STUDY" = frame_phase_control ]; then STUDY=frame_phase; extra=(--control); fi
case "$STUDY" in  # coupled-rhythm plan D1-D3: one script, three modes
  offset|oracle|fractional|fold) extra=(--mode "$STUDY"); STUDY=diagnostics ;;
  bias_tracks) extra=(--mode bias); STUDY=diagnostics ;;
  phase2_synthetic) extra=(--synthetic "A2,A3,A7,A9,A1"); STUDY=phase2 ;;
  snare_stage_b) extra=(--weights-out "$OUT/snare_stage_b_weights.json") ;;  # the final model, committed for the L2 test
  snare_stage_d) extra=(--weights-out "$OUT/snare_stage_d_weights") ;;  # the chips' final models (snare doc 9, D.6)
  snare_memory_diag) extra=(--diagnose techno-dub-groove); STUDY=snare_memory ;;  # snare doc 9 D.11's zero
  snare_memory_diag_tme) extra=(--diagnose techno-minimal-emotion); STUDY=snare_memory ;;  # its resets (plan 4.7)
  subframe) extra=(--noise-out "$OUT/subframe_noise.json") ;;  # each review's own noise (verdict.py, plan section 6)
  before_after) extra=(--base-harness build/tracker_harness_base) ;;  # plan 11: the fix against its base
  pattern_lock_parity) extra=(--parity-only); STUDY=pattern_lock ;;  # plan 4.26: the reference on real outputs only
  contribution) extra=(--restored-harness build/tracker_harness_restored --pre402-harness build/tracker_harness_pre402 \
    --npz "$OUT/contribution.npz" "--features=$FEATURES" "--shifts=$SHIFTS") ;;  # plan 4.28
esac

[ -f "tests/tracker/${STUDY}_study.py" ] || { echo "no such study: $STUDY" >&2; exit 2; }

harness() {   # the host harness from the tree in the current directory
  g++ -std=c++17 -O2 -DBLINKY_HOST_HARNESS -DARDUINO_ARCH_NRF52 -DBLINKY_PLATFORM_NRF52840 \
    -Iblinky-simulator/include -Iblinky-things \
    tests/tracker/tracker_harness.cpp blinky-things/audio/AudioTracker.cpp \
    blinky-things/audio/SharedSpectralAnalysis.cpp blinky-things/inputs/AdaptiveMic.cpp \
    blinky-things/types/BlinkyAssert.cpp -o "$1"
}
harness_of() {   # REF OUT: the harness exactly as REF builds it (its firmware and its harness program)
  local out="$PWD/$2" src
  src="$(mktemp -d)"
  git archive "$1" blinky-things blinky-simulator tests/tracker | tar -x -C "$src"
  (cd "$src" && harness "$out")
  rm -rf "$src"
}

echo "== harnesses"
harness build/tracker_harness
# The restored build (plan 4.28): the cycle choice and the pattern-sequence table back from their own C++ (removed
# in #402), host harness only. The test gate's contribution tests read it, and so does study contribution.
tests/tracker/build_restored_harness.sh build/tracker_harness_restored
if [ "$STUDY" = before_after ]; then
  # Its base side; the study and the corpus stay this commit's, so both sides are scored the same way.
  ref="$BASE"
  if git rev-parse --verify --quiet "origin/$BASE^{commit}" > /dev/null; then ref="origin/$BASE"; fi
  echo "base: $ref = $(git rev-parse "$ref^{commit}")"
  harness_of "$ref" build/tracker_harness_base
fi
if [ "$STUDY" = contribution ]; then
  # The harness as it stood before #402 (e58f70e^: the cycle choice and the pattern-sequence table still on the
  # chip, traced in its signals trace), so the study can show the restored build equals that firmware in their
  # fields wherever the two see the same cycles.
  harness_of "e58f70e^" build/tracker_harness_pre402
fi

# The test gate (coupled-rhythm plan R9: a measurement made with an untested tool is not a result): the whole
# tests/tracker suite with the harness, and the tracker's C++ unit tests as PR validation runs them. Any failure or
# any skip stops here and no study runs. One worker per processor.
echo "== test gate"
export OPENBLAS_NUM_THREADS=1
TRACKER_HARNESS=build/tracker_harness TRACKER_RESTORED_HARNESS=build/tracker_harness_restored \
  python -m pytest -q -rsfE -n auto --dist worksteal --durations=15 tests/tracker | tee "$OUT/pytest.txt"
if grep '^SKIPPED' "$OUT/pytest.txt"; then echo "tests skipped in the study's test gate" >&2; exit 1; fi
UB=("-fsanitize=undefined,float-cast-overflow,float-divide-by-zero" -fno-sanitize-recover=all)
# one command per line: under bash -e a failure inside `a && b` that isn't the last command doesn't stop
g++ -std=c++17 -Wall -Wextra -Werror -O1 -g "${UB[@]}" -Iblinky-things tests/unit/test_sliding_acf.cpp -o build/test_sliding_acf
build/test_sliding_acf
g++ -std=c++17 -Wall -Wextra -Werror -O1 -g "${UB[@]}" -Iblinky-things tests/unit/test_acf_peak_lag.cpp -o build/test_acf_peak_lag
build/test_acf_peak_lag
g++ -std=c++17 -Wall -Wextra -Werror -O1 -g "${UB[@]}" -Iblinky-things tests/unit/test_bpm_jump.cpp -o build/test_bpm_jump
build/test_bpm_jump
g++ -std=c++17 -Wall -Wextra -Werror -O1 -g "${UB[@]}" -DARDUINO_ARCH_NRF52 -DBLINKY_PLATFORM_NRF52840 -Iblinky-simulator/include -Iblinky-things tests/unit/test_phase_clock.cpp -o build/test_phase_clock
build/test_phase_clock
for opt in -O1 -Ofast; do
  g++ -std=c++17 -Wall -Wextra -Werror $opt -g "${UB[@]}" -Iblinky-things tests/unit/test_rhythm_signals.cpp -o build/test_rhythm_signals
  build/test_rhythm_signals
  g++ -std=c++17 -Wall -Wextra -Werror $opt -g "${UB[@]}" -Iblinky-things tests/unit/test_snare_score.cpp -o build/test_snare_score
  build/test_snare_score
  g++ -std=c++17 -Wall -Wextra -Werror $opt -g "${UB[@]}" -Iblinky-things tests/unit/test_pattern_lock_signal.cpp -o build/test_pattern_lock_signal
  build/test_pattern_lock_signal
  g++ -std=c++17 -Wall -Wextra -Werror $opt -g "${UB[@]}" -DBLINKY_HOST_HARNESS -Iblinky-things tests/unit/test_s3_source.cpp -o build/test_s3_source
  build/test_s3_source
done
for m in 1 2 3 4; do
  g++ -std=c++17 -O1 -DBLINKY_HOST_HARNESS -DRS_HOST_MUTANT=$m -Iblinky-things tests/unit/test_s3_source.cpp -o build/test_s3_source_m$m
  if build/test_s3_source_m$m > /dev/null; then echo "S3 source mutant $m passed the tests"; exit 1; fi
done
# -no-pie: GCC <14's ASan heap sits where a PIE lands ~1 run in 4 at vm.mmap_rnd_bits=32 (endless
# DEADLYSIGNAL; setarch -R is refused under Docker's seccomp). https://reviews.llvm.org/D148280
g++ -std=c++17 -Wall -Wextra -Werror -O1 -g -fsanitize=undefined,address -no-pie -fno-sanitize-recover=all -pthread \
  -DBLINKY_HOST_HARNESS -DARDUINO_ARCH_NRF52 -DBLINKY_PLATFORM_NRF52840 -Iblinky-simulator/include \
  -Iblinky-things tests/unit/test_audio_bus.cpp -o build/test_audio_bus
build/test_audio_bus
g++ -std=c++17 -Wall -Wextra -Werror -O1 -g -fsanitize=undefined,address -no-pie -fno-sanitize-recover=all \
  -Iblinky-things tests/unit/test_load_governor.cpp -o build/test_load_governor
build/test_load_governor

echo "== study $STUDY"
python "tests/tracker/${STUDY}_study.py" --harness build/tracker_harness --fps "$FPS" \
  --json "$OUT/study.json" "${extra[@]}" | tee "$OUT/study.txt"
