#!/usr/bin/env bash
# Install a target's pinned firmware toolchain into its isolated directory (#252).
#
#   bash scripts/setup_toolchain.sh                    # nRF52840 (the fleet) -> .arduino
#   bash scripts/setup_toolchain.sh --target esp32s3   # XIAO ESP32-S3 (next gen) -> .arduino-esp32s3
#
# Every machine that builds firmware (workstations, the build host, CI, the release
# workflow) runs this, so every build resolves exactly the same core and libraries: the
# target's file, tools/targets/<id>.json (read through tools/build_targets.py), names the
# arduino-cli version, board index, core, libraries and setup steps. The setup steps are
# "tflite" (TFLite Micro, pinned in tools/setup_tflite_lib.sh) and "core_patches" (patches/,
# scripts/apply_core_patches.sh); the nRF52840 has both, the ESP32-S3 neither.
# scripts/build.sh builds only inside this environment.
#
# Idempotent. Fails loudly if anything is missing, extra, or unpatched.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
case "${1:-}" in
    "") export BLINKY_TARGET=nrf52840 ;;
    --target)
        [[ -n "${2:-}" ]] || { echo "ERROR: --target needs a target id (tools/targets/<id>.json)" >&2; exit 1; }
        export BLINKY_TARGET="$2" ;;
    *) echo "ERROR: unknown argument '$1' (usage: setup_toolchain.sh [--target <id>])" >&2; exit 1 ;;
esac
source scripts/arduino_env.sh
# The generated copy of the nRF52840 pins (tools/firmware_toolchain.json) must match.
"$BLINKY_PYTHON" tools/build_targets.py check >/dev/null

if ! command -v arduino-cli >/dev/null 2>&1; then
    echo "ERROR: arduino-cli not found on PATH" >&2
    exit 1
fi
blinky_require_cli_version

mkdir -p "$BLINKY_ARDUINO_DIR/data" "$BLINKY_ARDUINO_DIR/user/libraries" "$BLINKY_ARDUINO_DIR/staging"
# Directories and URLs come from the environment (arduino_env.sh); the config
# file only exists so no user-level config file is read instead.
printf 'directories: {}\n' > "$BLINKY_ARDUINO_DIR/arduino-cli.yaml"

echo "=== Pinned toolchain ($BLINKY_TARGET_LABEL) -> $BLINKY_ARDUINO_DIR ==="
arduino-cli core update-index
arduino-cli core install "$BLINKY_CORE"

# Plain read loop (macOS ships bash 3.2, which has no mapfile).
"$BLINKY_PYTHON" tools/build_targets.py libraries "$BLINKY_TARGET" | tr -d '\r' > "$BLINKY_ARDUINO_DIR/.libs"
while IFS= read -r lib; do
    [[ -n "$lib" ]] && arduino-cli lib install "$lib"
done < "$BLINKY_ARDUINO_DIR/.libs"
rm -f "$BLINKY_ARDUINO_DIR/.libs"

for step in $BLINKY_SETUP_STEPS; do
    case "$step" in
        tflite) bash tools/setup_tflite_lib.sh --ci ;;
        core_patches) bash scripts/apply_core_patches.sh ;;
        *) echo "ERROR: unknown setup step '$step'" >&2; exit 1 ;;
    esac
done

# Verify: exactly the pinned libraries plus the target's extra_libraries (TFLite on the
# nRF52840, which its setup step installs), nothing else.
"$BLINKY_PYTHON" - "$BLINKY_TARGET" <<'EOF'
import json, subprocess, sys
sys.path.insert(0, "tools")
import build_targets
t = build_targets.load(sys.argv[1])
want = build_targets.pinned_libraries(t)
extra_ok = set(t["extra_libraries"])
out = subprocess.run(["arduino-cli", "lib", "list", "--format", "json"],
                     capture_output=True, text=True, encoding="utf-8", errors="replace",
                     check=True).stdout
data = json.loads(out or "{}")
rows = data.get("installed_libraries", data) if isinstance(data, dict) else data
have = {}
for r in rows or []:
    lib = r.get("library", r)
    have[lib["name"]] = lib.get("version", "")
bad = []
for name, ver in want.items():
    if have.get(name) != ver:
        bad.append(f"{name}: want {ver}, have {have.get(name)}")
extra = sorted(set(have) - set(want) - extra_ok)
if extra:
    bad.append(f"unexpected libraries: {extra}")
for name in sorted(extra_ok - set(have)):
    bad.append(f"{name} missing")
if bad:
    sys.exit("ERROR: toolchain library set wrong:\n  " + "\n  ".join(bad))
print("  libraries:", ", ".join(f"{k}@{v}" for k, v in sorted(have.items())))
EOF
if blinky_has_step core_patches; then
    bash scripts/apply_core_patches.sh --check
fi
echo "=== Toolchain ready ($BLINKY_CORE) ==="
