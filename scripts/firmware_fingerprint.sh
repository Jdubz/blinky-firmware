#!/usr/bin/env bash
# Firmware fingerprints: the sha256 of the images a build ships, compiled with every
# per-commit field fixed (scripts/build.sh --fingerprint: build 0, SHA 00000000, a fixed
# build date and SOURCE_DATE_EPOCH, its own build paths). Equal code gives an equal image,
# byte for byte (CI builds of different commits with the same image post the same value),
# so equal fingerprints mean the same image on a device. The images are never flashed.
#
#   bash scripts/firmware_fingerprint.sh nrf52840            # the nRF52840 image only
#   bash scripts/firmware_fingerprint.sh nrf52840 esp32s3    # both (staging-build.yml)
#
# Builds the checked-out commit with that commit's own build.sh and firmware_release.py,
# so a copy of this script can fingerprint an older commit (firmware-identical.yml runs one
# copy on both the PR head and its merge base). The pinned toolchains must already be installed
# (scripts/setup_toolchain.sh). Build output goes to stderr; stdout gets only these
# lines, in GITHUB_OUTPUT form:
#
#   nrf52840=<hex>   sha256 over `sha256sum` of the packaged hex and UF2
#   esp32s3=<hex>    sha256 over `sha256sum` of the ESP32-S3 full flash image
#   combined=<hex>   sha256 over `sha256sum` of all of them, in that order: the
#                    "Firmware fingerprint" status the test box and release.yml read.
#                    Its formula is unchanged from before the per-target values.
#
# The hex and UF2 come from the same `firmware_release.py package --dev` (validators, UF2
# conversion) as a real staging build; the manifest (version, toolchain) is not hashed.
# The paths below are build.sh's fixed --fingerprint directories.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

NRF=false
S3=false
for t in "$@"; do
    case "$t" in
        nrf52840) NRF=true ;;
        esp32s3) S3=true ;;
        *) echo "ERROR: unknown target '$t' (nrf52840, esp32s3)" >&2; exit 1 ;;
    esac
done
$NRF || { echo "ERROR: nrf52840 is required (the combined fingerprint starts with it)" >&2; exit 1; }

if ! grep -q -- '--fingerprint)' scripts/build.sh; then
    echo "ERROR: this commit's build.sh has no --fingerprint" >&2
    exit 2
fi

NRF_DIR=/tmp/blinky-fingerprint
S3_DIR=/tmp/blinky-fingerprint-esp32s3
DIST="$NRF_DIR/dist"
S3_BIN=blinky-things-b0-esp32s3.bin

bash scripts/build.sh --fingerprint >&2
if $S3; then
    bash scripts/build.sh --esp32 --fingerprint >&2
    python tools/firmware_release.py check-esp32s3 --dir "$S3_DIR/out" \
        --version b0-fingerprint-00000000 >&2
fi
python tools/firmware_release.py package --dev \
    --hex "$NRF_DIR/out/blinky-things.ino.hex" \
    --build 0 --sha 0000000000000000000000000000000000000000 \
    --out "$DIST" --toolchain-json '{}' \
    --libraries-json "$NRF_DIR/out/libraries.json" >&2
if $S3; then cp "$S3_DIR/out/blinky-things.ino.merged.bin" "$DIST/$S3_BIN"; fi

fp_of() {  # sha256 over `sha256sum` of the named files in $DIST, as the status has always been
    local h
    h=$(cd "$DIST" && sha256sum "$@" | sha256sum | cut -d' ' -f1)
    [[ "$h" =~ ^[0-9a-f]{64}$ ]] || { echo "ERROR: bad fingerprint '$h'" >&2; return 1; }
    echo "$h"
}
# Assigned first: under set -e a failed $(...) aborts here, not inside an echo.
nrf=$(fp_of blinky-things-b0.hex blinky-things-b0.uf2)
if $S3; then
    s3=$(fp_of "$S3_BIN")
    all=$(fp_of blinky-things-b0.hex blinky-things-b0.uf2 "$S3_BIN")
else
    all=$nrf   # no ESP32-S3 image: the combined value is the nRF52840's, as before
fi
echo "nrf52840=$nrf"
if $S3; then echo "esp32s3=$s3"; fi
echo "combined=$all"
