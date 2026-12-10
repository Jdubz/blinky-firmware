#!/usr/bin/env bash
# Build the virtual chip (tests/offchip/README.md) from the firmware's own sources.
#
#   tests/offchip/vchip/build.sh [--out DIR] [--variant release|asan|all]
#
# release: -O2, the build the runs time. asan: ASan + UBSan (float-cast-overflow and
# float-divide-by-zero too), -fno-sanitize-recover, so any UB or memory error is a crash.
# Neither is -Ofast: the host build keeps NaN checks meaningful (the chip's -ffinite-math-only
# would fold them away). CXX picks the compiler (default g++).
set -euo pipefail

cd "$(dirname "$0")/../../.."
OUT=build/vchip
VARIANT=all
while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT="$2"; shift 2 ;;
    --variant) VARIANT="$2"; shift 2 ;;
    *) echo "usage: $0 [--out DIR] [--variant release|asan|all]" >&2; exit 2 ;;
  esac
done
CXX="${CXX:-g++}"
mkdir -p "$OUT"

# The audio side (what tests/tracker/tracker_harness.cpp builds) and the render side (what
# blinky-simulator builds).
SRCS=(
  tests/offchip/vchip/vchip.cpp
  blinky-things/audio/AudioTracker.cpp
  blinky-things/audio/SharedSpectralAnalysis.cpp
  blinky-things/inputs/AdaptiveMic.cpp
  blinky-things/types/BlinkyAssert.cpp
  blinky-things/types/PixelMatrix.cpp
  blinky-things/physics/PhysicsContext.cpp
  blinky-things/particles/Particle.cpp
  blinky-things/math/SimplexNoise.cpp
  blinky-things/generators/Fire.cpp
  blinky-things/generators/Water.cpp
  blinky-things/generators/PlasmaGlobe.cpp
  blinky-things/generators/Audio.cpp
  blinky-things/effects/HueRotationEffect.cpp
  blinky-things/render/EffectRenderer.cpp
  blinky-things/render/RenderPipeline.cpp
)
# BLINKY_HOST_HARNESS: the plain DFT for the CMSIS FFT, the onset NN's stub, the host-only trace
# hooks (the cycle check reads RhythmSignals' onCycle through one). The platform is the nRF52840's,
# as every host build (hal/Platform.h).
FLAGS=(-std=c++17 -DBLINKY_HOST_HARNESS -DARDUINO_ARCH_NRF52 -DBLINKY_PLATFORM_NRF52840
       -Iblinky-simulator/include -Iblinky-things -Itests/offchip/vchip)

build() {
  local name="$1"; shift
  local t0=$SECONDS
  "$CXX" "${FLAGS[@]}" "$@" "${SRCS[@]}" -o "$OUT/$name"
  echo "built $OUT/$name in $((SECONDS - t0)) s"
}

case "$VARIANT" in
  release|all) build vchip -O2 -g ;;&
  # -no-pie: GCC <14's ASan heap sits where a PIE lands ~1 run in 4 at vm.mmap_rnd_bits=32 (endless
  # DEADLYSIGNAL; setarch -R is refused under Docker's seccomp). https://reviews.llvm.org/D148280
  asan|all) build vchip_asan -O1 -g -fno-omit-frame-pointer -no-pie \
              -fsanitize=address,undefined,float-cast-overflow,float-divide-by-zero -fno-sanitize-recover=all ;;
  release) ;;
  *) echo "unknown variant: $VARIANT" >&2; exit 2 ;;
esac
