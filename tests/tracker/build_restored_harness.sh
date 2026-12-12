#!/usr/bin/env bash
# The restored build (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.28): the tracker harness with the cycle choice (4.24) and
# the pattern-sequence table (4.18) back in RhythmSignals, from their own C++ as it stood before #402 removed them
# (e58f70e^, with #362's fixes), on today's firmware. Host harness only: nothing here reaches a chip or the tree.
#
#   tests/tracker/build_restored_harness.sh OUT [extra g++ flags]
#
# restored_402.patch holds the two headers (CycleChoice.h, PatternSequence.h, verbatim from e58f70e^), RhythmSignals.h's
# hooks into them (#402's own lines, reversed onto today's file; R6's 4 KB assert dropped, the chip's file keeps it) and
# the harness's --restored-dump. If today's RhythmSignals.h or tracker_harness.cpp moved and the patch no longer
# applies, refresh it: reverse `git diff e58f70e e58f70e^ -- blinky-things/audio/RhythmSignals.h` onto today's file,
# restore the two headers from e58f70e^, keep the --restored-dump emitter, and `git diff` the result.
set -euo pipefail
out="${1:?usage: $0 OUT [g++ flags]}"
shift
root="$(git rev-parse --show-toplevel)"
case "$out" in /*) ;; *) out="$PWD/$out" ;; esac
src="$(mktemp -d)"
trap 'rm -rf "$src"' EXIT
if ! git -C "$root" diff --quiet HEAD -- blinky-things blinky-simulator tests/tracker; then
    echo "warning: builds HEAD, without this tree's uncommitted changes" >&2
fi
git -C "$root" archive HEAD blinky-things blinky-simulator tests/tracker | tar -x -C "$src"
if ! (cd "$src" && git apply "$root/tests/tracker/restored_402.patch"); then
    echo "restored_402.patch no longer applies to this tree: refresh it (see this script's header)" >&2
    exit 1
fi
cd "$src"
g++ -std=c++17 -O2 -DBLINKY_HOST_HARNESS -DARDUINO_ARCH_NRF52 -DBLINKY_PLATFORM_NRF52840 "$@" \
    -Iblinky-simulator/include -Iblinky-things \
    tests/tracker/tracker_harness.cpp blinky-things/audio/AudioTracker.cpp \
    blinky-things/audio/SharedSpectralAnalysis.cpp blinky-things/inputs/AdaptiveMic.cpp \
    blinky-things/types/BlinkyAssert.cpp -o "$out"
