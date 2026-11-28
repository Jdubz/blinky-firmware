#!/usr/bin/env python3
"""
check_build_libs.py - verify a firmware compile used only the pinned toolchain (#252).

Reads the `arduino-cli compile --verbose` log written by scripts/build.sh and
fails (exit 1) if:
  - any library resolved outside the target's isolated toolchain (its arduino_dir:
    <repo>/.arduino for the nRF52840, <repo>/.arduino-esp32s3 for the ESP32-S3),
  - arduino-cli reported "Multiple libraries were found" (a shadowing choice),
  - a library pinned in the target's file (tools/targets/<id>.json) resolved at another
    version, or, for a target with "every_library_used", wasn't used at all,
  - a target with the "core_patches" setup step (the nRF52840): the core's TinyUSB
    (Adafruit_TinyUSB_Arduino, which the patches fix) was not the one used.
On success it writes the resolved library set as JSON (recorded in release
manifests).

  python tools/check_build_libs.py <compile.log> [--target <id>] --out <libraries.json>
"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_targets  # noqa: E402

REPO = build_targets.REPO
USING = re.compile(r"^Using library (.+?) at version (\S+) in folder: (.+?)\s*$")


def norm(p):
    return str(p).replace("\\", "/").rstrip("/").lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", choices=build_targets.ids(), default=build_targets.PRIMARY)
    args = ap.parse_args()
    try:
        target = build_targets.load(args.target)
    except build_targets.TargetError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    tc_dir = target["arduino_dir"]

    text = Path(args.log).read_text(encoding="utf-8", errors="replace")
    root = norm(REPO / tc_dir) + "/"   # separator: .arduino-backup/ is outside
    pinned = build_targets.pinned_libraries(target)

    errors, libs = [], []
    if "Multiple libraries were found" in text:
        block = text[text.index("Multiple libraries were found"):][:600]
        errors.append("arduino-cli chose between multiple libraries:\n" + block)
    for line in text.splitlines():
        m = USING.match(line.strip())
        if not m:
            continue
        name, ver, folder = m.groups()
        libs.append({"name": name, "version": ver, "folder": folder})
        if not norm(folder).startswith(root):
            errors.append(f"{name} {ver} resolved OUTSIDE the pinned toolchain: {folder}")
        if name in pinned and pinned[name] != ver:
            errors.append(f"{name} resolved at {ver}, pinned {pinned[name]}")
    if not libs:
        errors.append("no 'Using library' lines in the log (was --verbose passed?)")
    for name in pinned:
        if target["every_library_used"] and not any(l["name"] == name for l in libs):
            # Every pin of such a target is a library the sketch uses; one missing from
            # the log means the pin is stale (or the library was renamed upstream).
            errors.append(f"pinned library {name} was not used by the compile")
    if "core_patches" in target["setup_steps"]:
        tusb = [l for l in libs if "TinyUSB" in l["name"]]
        if not tusb or not all("adafruit_tinyusb_arduino" in norm(l["folder"]) for l in tusb):
            errors.append(f"TinyUSB not resolved from the core's Adafruit_TinyUSB_Arduino: {tusb}")

    if errors:
        print("ERROR: build did not use the pinned toolchain (#252):", file=sys.stderr)
        for e in errors:
            print("  - " + e, file=sys.stderr)
        return 1
    out = [{"name": l["name"], "version": l["version"],
            "folder": l["folder"].replace("\\", "/").split(f"/{tc_dir}/", 1)[-1]} for l in libs]
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"  libraries: pinned toolchain only ({len(out)} resolved, recorded in {args.out})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
