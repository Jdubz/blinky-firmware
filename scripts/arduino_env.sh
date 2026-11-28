# Source this file (don't run it): isolated arduino-cli environment (#252).
#
#   source scripts/arduino_env.sh                         # nRF52840 (the fleet)
#   BLINKY_TARGET=esp32s3 source scripts/arduino_env.sh   # XIAO ESP32-S3 (next gen, #50)
#
# Every target is one file, tools/targets/<id>.json, read through tools/build_targets.py
# (docs/ESP32_REFACTOR_PLAN.md, "Build target definition"). Each has its own isolated
# directory (`arduino_dir`), so two toolchains never share a core, a library or a cache:
#   nrf52840  tools/targets/nrf52840.json  -> <repo>/.arduino
#   esp32s3   tools/targets/esp32s3.json   -> <repo>/.arduino-esp32s3
#
# Every firmware build uses ONLY the pinned toolchain that scripts/setup_toolchain.sh
# installed there: the target's core (the nRF52840's with its bundled, patched TinyUSB) and
# exactly its pinned libraries. Nothing in a machine's own Arduino folders (e.g.
# Documents/Arduino/libraries) can shadow a library. That shadowing put an unpatched
# user-installed TinyUSB 3.4.5 into b209-b213.
#
# arduino-cli reads its directories from these environment variables, which
# override any user config. On Windows (Git Bash) arduino-cli needs native
# paths, so they are converted with cygpath -m.
#
# Sets, from the target file: BLINKY_FQBN (board + options), BLINKY_CORE, BLINKY_SETUP_STEPS,
# BLINKY_BUILD_PROPERTIES and BLINKY_DEFINE_FLAGS (arrays), BLINKY_OUTPUT_DIR,
# BLINKY_FINGERPRINT_DIR, BLINKY_UPLOAD, BLINKY_SIGNED_OTA, BLINKY_TARGET_LABEL.

BLINKY_ROOT="$(git rev-parse --show-toplevel)"
BLINKY_TARGET="${BLINKY_TARGET:-nrf52840}"

_blinky_native() {
    if command -v cygpath >/dev/null 2>&1; then cygpath -m "$1"; else echo "$1"; fi
}

BLINKY_PYTHON="${PYTHON:-$(command -v python3 2>/dev/null || command -v python 2>/dev/null || echo python3)}"
if ! _blinky_env="$("$BLINKY_PYTHON" "$(_blinky_native "$BLINKY_ROOT/tools/build_targets.py")" env "$BLINKY_TARGET")"; then
    echo "ERROR: can't read build target '$BLINKY_TARGET' (tools/targets/)" >&2
    return 1 2>/dev/null || exit 1
fi
eval "$(printf '%s' "$_blinky_env" | tr -d '\r')"
unset _blinky_env

BLINKY_ARDUINO_DIR="$BLINKY_ROOT/$BLINKY_ARDUINO_DIR_REL"
BLINKY_TARGET_JSON="$BLINKY_ROOT/tools/targets/$BLINKY_TARGET.json"
BLINKY_ARDUINO_PACKAGES="$BLINKY_ARDUINO_DIR/data/packages"
BLINKY_ARDUINO_LIBRARIES="$BLINKY_ARDUINO_DIR/user/libraries"

export ARDUINO_CONFIG_FILE="$(_blinky_native "$BLINKY_ARDUINO_DIR/arduino-cli.yaml")"
export ARDUINO_DIRECTORIES_DATA="$(_blinky_native "$BLINKY_ARDUINO_DIR/data")"
export ARDUINO_DIRECTORIES_USER="$(_blinky_native "$BLINKY_ARDUINO_DIR/user")"
export ARDUINO_DIRECTORIES_DOWNLOADS="$(_blinky_native "$BLINKY_ARDUINO_DIR/staging")"
export ARDUINO_BOARD_MANAGER_ADDITIONAL_URLS="$BLINKY_BOARD_INDEX_URL"
export ARDUINO_LIBRARY_ENABLE_UNSAFE_INSTALL=true
export ARDUINO_UPDATER_ENABLE_NOTIFICATION=false

BLINKY_CORE_VERSION="${BLINKY_CORE##*@}"     # e.g. Seeeduino:nrf52@1.1.10, esp32:esp32@3.3.12
_blinky_core_id="${BLINKY_CORE%@*}"          # <packager>:<arch>
BLINKY_CORE_DIR="$BLINKY_ARDUINO_PACKAGES/${_blinky_core_id%%:*}/hardware/${_blinky_core_id##*:}/$BLINKY_CORE_VERSION"

# The arduino-cli version is part of the toolchain too (CI's
# setup-arduino-cli used to install the newest release, even a release
# candidate). Validate the executable that will actually compile:
#   blinky_require_cli_version [cli]   (default: $ARDUINO_CLI or arduino-cli)
blinky_require_cli_version() {
    local cli="${1:-${ARDUINO_CLI:-arduino-cli}}" have
    have="$("$cli" version 2>/dev/null | sed -n 's/.*Version: *\([^ ]*\).*/\1/p')"
    if [[ "$have" != "$BLINKY_ARDUINO_CLI_VERSION" ]]; then
        echo "ERROR: $cli is arduino-cli '$have', pinned $BLINKY_ARDUINO_CLI_VERSION (tools/targets/$BLINKY_TARGET.json)." >&2
        echo "       Install arduino-cli $BLINKY_ARDUINO_CLI_VERSION: https://arduino.github.io/arduino-cli/" >&2
        return 1
    fi
}

# Fail loudly if the isolated toolchain isn't installed (don't fall back to
# whatever the machine has).
blinky_require_toolchain() {
    blinky_require_cli_version "${1:-}" || return 1
    if [[ ! -d "$BLINKY_CORE_DIR" || ! -f "$BLINKY_ARDUINO_DIR/arduino-cli.yaml" ]]; then
        echo "ERROR: pinned toolchain not installed in $BLINKY_ARDUINO_DIR." >&2
        echo "       Run: bash scripts/setup_toolchain.sh --target $BLINKY_TARGET   (see docs/BUILD_GUIDE.md)" >&2
        return 1
    fi
}

# Whether the target has a setup step (tools/targets/<id>.json "setup_steps"):
#   blinky_has_step core_patches && ...
blinky_has_step() {
    [[ " $BLINKY_SETUP_STEPS " == *" $1 "* ]]
}
