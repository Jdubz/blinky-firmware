#!/usr/bin/env bash
# Firmware sources must not test for NaN or Inf with isfinite/isnan/isinf: the nRF52840 core's -Ofast compiles them to a
# constant, so the check exists on the host only. Use finiteBits() (blinky-things/types/FiniteBits.h).
set -euo pipefail
cd "$(dirname "$0")/.."
# comments may name them
if grep -rnE '\b(isfinite|isnan|isinf)[[:space:]]*\(' blinky-things --include='*.h' --include='*.cpp' --include='*.ino' \
    | grep -vE '^[^:]+:[0-9]+:[[:space:]]*(//|\*)|//.*\b(isfinite|isnan|isinf)'; then
    echo "error: the checks above don't exist on the nRF52840 (-Ofast); use finiteBits()" >&2
    exit 1
fi
echo "ok  no isfinite/isnan/isinf in the firmware"
