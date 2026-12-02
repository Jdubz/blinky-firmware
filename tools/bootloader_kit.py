#!/usr/bin/env python3
"""bootloader_kit.py - package the fleet bootloader for an SWD restore by another host.

The test box's blinky-server restores a bricked nRF52840 over SWD when USB recovery gives up
(blinky_time docs/TEST_BOX.md, "Recovery chain"). It has no copy of this repo, so it needs the
pieces as a published artifact: the GitHub release `bootloader-<version>` (a pre-release that is
never Latest, so no firmware tool takes it for a `bN`), made by .github/workflows/bootloader-kit.yml.

    python3 tools/bootloader_kit.py OUT_DIR

writes into OUT_DIR:
  s140_nrf52_7.3.0_softdevice.hex   the SoftDevice (with the MBR), from bootloader/src
  bootloader-<version>.hex          the staged fleet bootloader and its UICR words
                                    (tools/swd_image.py bootloader, no MBR)
  bootloader-kit.json               {kit, version, files: {softdevice, bootloader}: {name, sha256}, uf2_sha256}

The host adds the app (a stable release's hex) and the settings page (swd_image.py settings) and
merges the four (swd_image.py merge), exactly as scripts/swd_recover.sh restore does here. The
version is read from the bootloader binary itself, the string its UF2 drive reports in
INFO_UF2.TXT, so the kit can't be labelled with another build's version.
Standard library only.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import swd_image  # noqa: E402

BL_UF2 = REPO / "bootloader" / "update-bootloader-qspi-ota-default.uf2"
SD_HEX = REPO / "bootloader/src/lib/softdevice/s140_nrf52_7.3.0/s140_nrf52_7.3.0_softdevice.hex"
KIT_SCHEMA = 1
VERSION_RE = re.compile(rb"UF2 Bootloader (\d+\.\d+\.\d+(?:-\d+-g[0-9a-f]+)?)")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bootloader_version(uf2: Path) -> str:
    mem = swd_image.read_uf2(str(uf2))
    blob = bytes(mem.get(a, 0xFF) for a in range(0xF4000, 0xFE000))
    m = VERSION_RE.search(blob)
    if not m:
        sys.exit(f"{uf2}: no 'UF2 Bootloader <version>' string in the bootloader region")
    return m.group(1).decode()


def main() -> int:
    if len(sys.argv) != 2:
        sys.exit(__doc__.split("\n\n")[1])
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    if not SD_HEX.is_file():
        sys.exit(f"missing {SD_HEX} (git submodule update --init bootloader/src)")
    version = bootloader_version(BL_UF2)
    bl_name = f"bootloader-{version}.hex"
    sys.argv = ["swd_image.py", "bootloader", str(BL_UF2), str(out / bl_name)]
    swd_image.main()
    sd = out / SD_HEX.name
    shutil.copyfile(SD_HEX, sd)
    kit = {
        "kit": KIT_SCHEMA,
        "version": version,
        "files": {
            "softdevice": {"name": sd.name, "sha256": sha256(sd)},
            "bootloader": {"name": bl_name, "sha256": sha256(out / bl_name)},
        },
        "uf2_sha256": sha256(BL_UF2),
    }
    (out / "bootloader-kit.json").write_text(json.dumps(kit, indent=2) + "\n")
    print(f"bootloader kit {version} in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
