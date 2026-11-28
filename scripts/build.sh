#!/bin/bash
# Build firmware with auto-incrementing build number.
#
# Usage:
#   ./scripts/build.sh                    # compile only (nRF52840)
#   ./scripts/build.sh --target esp32s3   # another target (tools/targets/<id>.json): XIAO ESP32-S3
#   ./scripts/build.sh --esp32            # alias of --target esp32s3
#   ./scripts/build.sh --upload PORT      # compile + upload via UF2 (targets with "upload": "uf2")
#   ./scripts/build.sh --no-bump          # compile without incrementing
#   ./scripts/build.sh --dev              # local dev build: no bump, version b<N>-dev-<sha>
#   ./scripts/build.sh --dev --ota-bench-key   # dev build trusting the bench OTA key (signed-OTA bench tests)
#   ./scripts/build.sh --build N          # exact build number, no bump (release CI)
#   ./scripts/build.sh --output-dir DIR   # write the build here instead of the target's output_dir
#   ./scripts/build.sh --fingerprint      # fixed version fields, isolated build: an image to hash only
#   ./scripts/build.sh --target esp32s3 --fingerprint   # the same for the ESP32-S3
#
# Everything about a target comes from its file, tools/targets/<id>.json (read through
# tools/build_targets.py and scripts/arduino_env.sh; docs/ESP32_REFACTOR_PLAN.md, "Build
# target definition"): the pinned toolchain directory, the FQBN and board options, build
# properties and defines, the setup steps whose results must be present (the core patches),
# the output and fingerprint directories, and whether it uploads by UF2 or takes the OTA
# bench key. The default target is nrf52840.
#
# Releases are built by .github/workflows/release.yml, not locally; see
# docs/RELEASE_PROCESS.md. Local builds are for one test device only.
#
# The build number in blinky-things/BUILD_NUMBER is incremented on each
# compile and baked into the firmware via types/Version.h. This is the
# sole firmware version identifier — not tied to git tags or branches.
#
# --target combines with every option its target allows. Each target writes to its own
# output_dir (nrf52840: /tmp/blinky-build, esp32s3: /tmp/blinky-build-esp32s3), so one job
# can build both. The ESP32-S3's outputs are blinky-things.ino.bin (the app, for OTA later,
# flashed at 0x10000) and blinky-things.ino.merged.bin (bootloader + partition table +
# otadata + app, padded to 8 MB, flashed at 0x0), among others.
#
# A failed compile prints the compiler's own diagnostics (lines with "error:", undefined
# references, the linker's verdict) with a little context, or the log's tail when none
# match, and keeps the full log next to the output.
#
# Note: not safe for concurrent builds (two simultaneous runs could
# produce the same build number). Fine for single-developer use.

set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

BUMP=true
DEV=false
OTA_BENCH_KEY=false
FINGERPRINT=false
FORCE_BUILD=""
TARGET=nrf52840
UPLOAD=false
UPLOAD_PORT=""
OUTPUT_DIR_ARG=""
ARDUINO_CLI="${ARDUINO_CLI:-$(command -v arduino-cli 2>/dev/null || echo "$HOME/bin/arduino-cli")}"

while [[ $# -gt 0 ]]; do
    case $1 in
        --no-bump)   BUMP=false; shift ;;
        --dev)       DEV=true; BUMP=false; shift ;;
        # Trust the bench OTA key instead of the release key (blinky-things/
        # ota/OtaKeys.h), to test signed OTA on a test device. Dev builds only;
        # the firmware static_asserts a -dev- version.
        --ota-bench-key) OTA_BENCH_KEY=true; shift ;;
        # The staging build's fingerprint (staging-build.yml): the sketch compiled with
        # every per-commit field fixed, so equal code gives an equal image. Never flashed.
        --fingerprint) FINGERPRINT=true; BUMP=false; shift ;;
        --build)
            if [[ $# -lt 2 || ! "$2" =~ ^[0-9]+$ ]]; then
                echo "Error: --build requires a build number" >&2; exit 1
            fi
            FORCE_BUILD="$2"; BUMP=false; shift 2 ;;
        --target)
            if [[ $# -lt 2 || "$2" == --* ]]; then
                echo "Error: --target requires a target id (tools/targets/<id>.json)" >&2; exit 1
            fi
            TARGET="$2"; shift 2 ;;
        --esp32)     TARGET=esp32s3; shift ;;   # alias, kept for muscle memory and old docs
        --output-dir)
            if [[ $# -lt 2 || "$2" == --* ]]; then
                echo "Error: --output-dir requires a directory" >&2; exit 1
            fi
            OUTPUT_DIR_ARG="$2"; shift 2 ;;
        --upload)
            UPLOAD=true
            if [[ $# -lt 2 || "$2" == --* ]]; then
                echo "Error: --upload requires a port argument (e.g., --upload /dev/ttyACM0)" >&2
                exit 1
            fi
            UPLOAD_PORT="$2"; shift 2 ;;
        *)           echo "Unknown arg: $1"; exit 1 ;;
    esac
done

if ! command -v "$ARDUINO_CLI" >/dev/null 2>&1; then
    echo "Error: arduino-cli not found. Install it or set ARDUINO_CLI env var." >&2
    exit 1
fi

# --- Locate python (python3 on Linux/macOS, python on Windows) ---
PYTHON="${PYTHON:-$(command -v python3 2>/dev/null || command -v python 2>/dev/null || echo "python3")}"

if $OTA_BENCH_KEY && ! $DEV; then
    echo "Error: --ota-bench-key is only allowed with --dev" >&2
    exit 1
fi

# --- Pinned, isolated toolchain (#252) ---
# A build uses ONLY its target's <repo>/<arduino_dir> (scripts/setup_toolchain.sh
# --target <id>): the pinned core (the nRF52840's with its patched TinyUSB) and exactly
# the pinned libraries. Nothing in this machine's own Arduino folders can shadow a library
# (a user-installed, unpatched TinyUSB 3.4.5 got into b209-b213 that way).
export BLINKY_TARGET="$TARGET"
source scripts/arduino_env.sh || exit 1
OUTPUT_DIR="${OUTPUT_DIR_ARG:-$BLINKY_OUTPUT_DIR}"

# No device is flashed from here but by UF2 (an ESP32-S3 gets its image through
# blinky-server's flash path, esptool, like every other device).
if $UPLOAD && [[ "$BLINKY_UPLOAD" != uf2 ]]; then
    echo "Error: --upload is not supported for $BLINKY_TARGET_LABEL (flash through blinky-server)" >&2
    exit 1
fi
# Signed OTA (blinky-things/ota/) only on targets that have it ("signed_ota").
if $OTA_BENCH_KEY && [[ "$BLINKY_SIGNED_OTA" != true ]]; then
    echo "Error: --ota-bench-key: $BLINKY_TARGET_LABEL has no signed OTA" >&2
    exit 1
fi

# --fingerprint: an image to hash, never to flash or ship. The target's own fingerprint
# directory for output, build and cache paths, so it shares no compiled object with a real
# build (in either direction), and a fixed SOURCE_DATE_EPOCH, so any __DATE__/__TIME__ in the
# core or libraries is fixed too. It combines with --target only.
FP_DIR="$BLINKY_FINGERPRINT_DIR"
if $FINGERPRINT; then
    if $DEV || $UPLOAD || $OTA_BENCH_KEY || [[ -n "$FORCE_BUILD" || -n "$OUTPUT_DIR_ARG" ]]; then
        echo "Error: --fingerprint takes no other option (but --target)" >&2
        exit 1
    fi
    rm -rf "$FP_DIR"
    OUTPUT_DIR="$FP_DIR/out"
    export SOURCE_DATE_EPOCH=0
fi

blinky_require_toolchain "$ARDUINO_CLI" || exit 1
# The core patches present (the nRF52840 firmware also #errors without the marker, so
# this is a fast, explicit first check).
if blinky_has_step core_patches; then
    bash scripts/apply_core_patches.sh --check || exit 1
fi

# --- Read build number ---
BUILD_FILE="blinky-things/BUILD_NUMBER"
BUILD=$(cat "$BUILD_FILE" | tr -d '[:space:]')
if ! [[ "$BUILD" =~ ^[0-9]+$ ]]; then
    echo "Error: BUILD_NUMBER is not a valid integer: '$BUILD'" >&2
    exit 1
fi

if $BUMP; then
    BUILD=$((BUILD + 1))
fi
if [[ -n "$FORCE_BUILD" ]]; then
    BUILD="$FORCE_BUILD"
fi

# --- Generate Version.h (single generator shared with the Makefile, #213) ---
if $FINGERPRINT; then
    BUILD=0
    bash scripts/gen_version.sh 0 --fingerprint
elif $DEV; then
    bash scripts/gen_version.sh "$BUILD" --dev
else
    bash scripts/gen_version.sh "$BUILD"
fi

# --- Compile ---
COMPILE_ARGS=(
    compile
    --fqbn "$BLINKY_FQBN"
    --output-dir "$OUTPUT_DIR"
)
# The target's defines and the OTA bench key share one property (a second
# compiler.cpp.extra_flags would replace the first).
CPP_FLAGS=("${BLINKY_DEFINE_FLAGS[@]+"${BLINKY_DEFINE_FLAGS[@]}"}")
$OTA_BENCH_KEY && CPP_FLAGS+=(-DBLINKY_OTA_BENCH_KEY)
if [[ ${#CPP_FLAGS[@]} -gt 0 ]]; then
    COMPILE_ARGS+=(--build-property "compiler.cpp.extra_flags=${CPP_FLAGS[*]}")
fi
# The target's build properties (the nRF52840's: the settings journal's link flag, #49:
# blinky-things/config/NrfJournalFlash.h takes its own flash completion events before the
# core's InternalFS handler sees them; without it the link fails, __real_flash_nrf5x_event_cb
# undefined).
for prop in "${BLINKY_BUILD_PROPERTIES[@]+"${BLINKY_BUILD_PROPERTIES[@]}"}"; do
    COMPILE_ARGS+=(--build-property "$prop")
done
if $FINGERPRINT; then
    COMPILE_ARGS+=(--build-path "$FP_DIR/build" --build-cache-path "$FP_DIR/cache")
fi

# --verbose so the library resolution can be checked; the full log is
# kept, only the summary is shown.
mkdir -p "$OUTPUT_DIR"
COMPILE_LOG="$OUTPUT_DIR/compile.log"
if ! "$ARDUINO_CLI" "${COMPILE_ARGS[@]}" --verbose blinky-things > "$COMPILE_LOG" 2>&1; then
    # The compiler's diagnostics, not every line that says "error": the verbose log's
    # compiler command lines carry -Werror=... flags and used to fill the whole summary.
    # No pipe: under pipefail, `| head` SIGPIPEs grep (exit 141) and a log with no match
    # makes grep exit 1; either way the script died before saying why.
    DIAG_RE=': (fatal )?error:|: undefined reference to|: multiple definition of|collect2: error|ld returned|^Error '
    if grep -q -E "$DIAG_RE" "$COMPILE_LOG"; then
        grep -m 30 -A 3 -E "$DIAG_RE" "$COMPILE_LOG" >&2 || true
    else
        tail -n 40 "$COMPILE_LOG" >&2
    fi
    echo "Compilation failed for $BLINKY_TARGET_LABEL (full log: $COMPILE_LOG)" >&2
    exit 1
fi
grep -E "^Sketch uses|^Global variables" "$COMPILE_LOG" || true
"$PYTHON" tools/check_build_libs.py "$COMPILE_LOG" --target "$BLINKY_TARGET" \
    --out "$OUTPUT_DIR/libraries.json" || exit 1
# build.json: the target, the version this compile stamped and the toolchain a release
# manifest records for it (tools/firmware_release.py package --target reads it, and
# refuses a package whose version differs from what the firmware carries).
VERSION=$(sed -n 's/^#define FIRMWARE_VERSION "\(.*\)"$/\1/p' blinky-things/types/Version.h)
CLI_LINE=$("$ARDUINO_CLI" version)
"$PYTHON" tools/build_targets.py build-record "$BLINKY_TARGET" --arduino-cli "${CLI_LINE%%$'\n'*}" \
    --version "$VERSION" > "$OUTPUT_DIR/build.json" || exit 1

# Save build number only AFTER successful compile (no gaps on failure)
if $BUMP; then
    echo "$BUILD" > "$BUILD_FILE"
fi

echo "=== Build $BUILD complete ==="

# --- Upload via UF2 (targets with "upload": "uf2"; checked above) ---
if $UPLOAD; then
    echo "=== Uploading to $UPLOAD_PORT via UF2 ==="
    # Windows: uf2_upload.py uses Linux-specific drive detection (lsblk, udisksctl).
    # Use uf2_upload_win.py instead — it detects the XIAO-SENSE drive via Win32_Volume.
    # NOTE: On Windows the software bootloader trigger (serial command / 1200-baud touch)
    # is unreliable because the Windows USB host power-cycles the port after
    # NVIC_SystemReset(), clearing the RAM magic before the bootloader can read it.
    # Double-tap the reset button on the device before running with --upload, then
    # re-run with --upload to copy the UF2 to the already-mounted XIAO-SENSE drive.
    if [[ -n "${LOCALAPPDATA:-}" ]]; then
        "$PYTHON" tools/uf2_upload_win.py "$UPLOAD_PORT" --build-dir "$OUTPUT_DIR"
    else
        "$PYTHON" tools/uf2_upload.py "$UPLOAD_PORT" --build-dir "$OUTPUT_DIR"
    fi
fi
