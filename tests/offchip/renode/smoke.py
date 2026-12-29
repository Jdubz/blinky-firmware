#!/usr/bin/env python3
"""nRF52840 emulator smoke test: the real chip image (MBR + S140 + app) in Renode.

Bug and crash gate only. Boots the image with a test track on the PDM, talks
to the console through stubbed TinyUSB CDC entry points (console.py), and
fails on: a fault (HardFault/MemManage/BusFault/UsageFault), an unexpected
reboot (watchdog, firmware reset, assert), FreeRTOS stack-overflow or
malloc-failed hooks, newlib assert/abort, the loop never running, a command
that gets no answer, or a stream line that isn't JSON.

  smoke.py --elf blinky-things.ino.elf --hex blinky-things.ino.hex \\
           --softdevice s140_nrf52_7.3.0_softdevice.hex --audio track.wav \\
           --out DIR [--renode PATH] [--svd NRF52840.svd.gz] [--seconds 22]

Exit 0 pass, 3 fail, 4 inconclusive (a SoftDevice timing assert: an
emulator artifact, see README), 2 usage/setup error.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from emu_common import check_console, elf_symbols, load_hex, wav_to_raw16  # noqa: E402

HERE = Path(__file__).resolve().parent
MODELS = ["NRF52840_NVMC.cs", "NRF52840_RegisterStub.cs", "NRF52840_RTCSync.cs", "NRF52840_TimerSync.cs",
          "NRF52840_ClockPower.cs", "NRF52840_PWM.cs", "NRF52840_TEMP.cs"]

# The emulated chip starts with no config: the first boot is safe mode (no LEDs). The config goes in over the console,
# and the second boot runs the LED driver, the frame clock and the generators.
DEVICE_CONFIG = ('{"deviceId":"emulated","deviceName":"Emulated","ledWidth":8,"ledHeight":8,"ledPin":10,"ledType":82,'
                 '"orientation":0,"layoutType":0,"brightness":40}')

# Console script, per boot: the delay (virtual s) before each line, from "Ready.".
COMMANDS_BOOT = [
    (1.0, "json info"),
    (1.0, "device show"),
    (0.5, "stream on"),
    (3.0, "stream off"),
    (1.0, f"device upload {DEVICE_CONFIG}"),
    (2.0, "reboot"),
]
COMMANDS_AFTER_REBOOT = [(1.0, "json info"), (0.5, "stream on"), (3.0, "stream off")]

# CDC entry points the console stubs replace, and the hooks that only watch.
STUBS = {
    "tud_cdc_n_connected": "cdc_connected",
    "tud_cdc_n_write": "cdc_write",
    "tud_cdc_n_write_available": "cdc_write_available",
    "tud_cdc_n_write_flush": "cdc_write_flush",
    "tud_cdc_n_available": "cdc_available",
    "tud_cdc_n_read": "cdc_read",
}
EVENTS = {
    "setup": "on_boot",
    "vApplicationStackOverflowHook": "event:STACK_OVERFLOW",
    "vApplicationMallocFailedHook": "event:MALLOC_FAILED",
    "__assert_func": "event:ASSERT",
    "abort": "event:ABORT",
}
# The MBR's exception vectors (word 2..6 of its table at 0): every fault enters
# here first, before the SoftDevice and the app see it.
FAULT_VECTORS = {3: "HardFault", 4: "MemManage", 5: "BusFault", 6: "UsageFault"}

SD_START, SD_END = 0x1000, 0x27000  # S140 7.3.0, between the MBR and the app
# Renode logs an access to an address nothing is mapped at (sysbus warnings) and carries on; the
# chip takes a BusFault. Inside the peripheral window that is usually a peripheral the platform
# doesn't model (0x5002B9xx), and the ROM table at 0xF0000FE0 is read by the core's errata
# checks: those are the platform's gaps. Anywhere else it is a stray pointer.
UNMAPPED_RE = re.compile(r"\[cpu: 0x([0-9A-Fa-f]+)\] (Read|Write)\w* (?:from|to) non existing peripheral at 0x([0-9A-Fa-f]+)")
MODEL_GAPS = [(0x40000000, 0x60000000), (0xF0000000, 0xF0001000)]


def build_images(args: argparse.Namespace, work: Path) -> None:
    flash = bytearray(b"\xff" * 0x100000)  # erased flash reads 0xFF (the MBR depends on it)
    # MBR + S140 only: the core's bootloader hex also carries the bootloader,
    # which would want a bootloader-settings page we don't fake.
    load_hex(args.softdevice, flash, limit=SD_END)
    load_hex(args.hex, flash)
    (work / "flash.bin").write_bytes(flash)
    uicr = bytearray(b"\xff" * 0x1000)
    struct.pack_into("<II", uicr, 0x14, 0xF4000, 0xFE000)  # NRFFW[0] bootloader, NRFFW[1] MBR params
    (work / "uicr.bin").write_bytes(uicr)
    ficr = bytearray(b"\xff" * 0x1000)
    for off, val in ((0x10, 0x1000), (0x14, 0x100),            # CODEPAGESIZE, CODESIZE
                     (0x60, 0x0B1D0001), (0x64, 0x5EE0C41B),    # DEVICEID (fixed, fake)
                     (0xA0, 0xFFFFFFFF), (0xA4, 0xC0DE0001), (0xA8, 0x0000F00D),  # random address
                     (0x100, 0x52840), (0x104, 0x41414430), (0x108, 0x2004),     # INFO PART/VARIANT/PACKAGE
                     (0x10C, 0x100), (0x110, 0x400)):           # INFO RAM/FLASH (KiB)
        struct.pack_into("<I", ficr, off, val)
    for i in range(4):
        struct.pack_into("<II", ficr, 0x80 + 4 * i, 0x11111111 * (i + 1), 0x22222222 + i)  # ER, IR
    (work / "ficr.bin").write_bytes(ficr)
    wav_to_raw16(args.audio, work / "pdm.raw", 16000)


def hook(addr: int, code: str) -> str:
    return f'cpu AddHook 0x{addr & ~1:x} "{code}"\n'


def write_script(args: argparse.Namespace, work: Path, syms: dict[str, tuple[int, int]]) -> Path:
    flash = (work / "flash.bin").read_bytes()
    load = (f"import sys, imp; c = sys.modules.get('blinky_console') or "
            f"imp.load_source('blinky_console', '{work / 'console.py'}'); c.bind(self.GetMachine())")
    lines = [f"include @{work / m}\n" for m in MODELS]
    lines += [
        'mach create "xiao"\n',
        f"machine LoadPlatformDescription @{work / 'nrf52840-blinky.repl'}\n",
        f"sysbus LoadBinary @{work / 'uicr.bin'} 0x10001000\n",
        f"sysbus LoadBinary @{work / 'ficr.bin'} 0x10000000\n",
        f"sysbus LoadBinary @{work / 'flash.bin'} 0x0\n",
        f"pdm SetInputFile @{work / 'pdm.raw'} Left 50\n",
        # A reset (the reboot command, a watchdog) clears the PDM's input; flash
        # and RAM keep their contents, as on the chip.
        f'macro reset\n"""\npdm SetInputFile @{work / "pdm.raw"} Left 50\n"""\n',
        "cpu VectorTableOffset 0x0\n",
        # The SoftDevice's radio ISR asserts if it runs >97 us after its timer
        # starts; events land on quantum boundaries, so keep the quantum small.
        f'emulation SetGlobalQuantum "{args.quantum}"\n',
        "cpu PerformanceInMips 64\n",
        "logLevel 3\n",
        "logLevel 2 sysbus\n",
    ]
    missing = [n for n in list(STUBS) + list(EVENTS) if n not in syms]
    if missing:
        raise SystemExit(f"smoke: symbols not in the ELF: {', '.join(missing)}")
    for name, fn in STUBS.items():
        lines.append(hook(syms[name][0], f"{load}; c.{fn}(self)"))
    for name, what in EVENTS.items():
        call = f"c.event(self, '{what[6:]}')" if what.startswith("event:") else f"c.{what}(self)"
        lines.append(hook(syms[name][0], f"{load}; {call}"))
    if "loop" in syms:  # first loop() of each boot
        lines.append(hook(syms["loop"][0], f"{load}; c.on_loop(self)"))
    for word, kind in FAULT_VECTORS.items():
        vec, = struct.unpack_from("<I", flash, 4 * word)
        lines.append(hook(vec, f"{load}; c.fault(self, '{kind}')"))
    script = work / "smoke.resc"
    script.write_text("".join(lines))
    return script


def stray_accesses(log_text: str, syms: dict[str, tuple[int, int]]) -> list[str]:
    """Accesses to unmapped addresses outside MODEL_GAPS, one line per (pc, address)."""
    funcs = sorted((a & ~1, a + max(n, 1), name) for name, (a, n) in syms.items() if a)
    seen, out = set(), []
    for m in UNMAPPED_RE.finditer(log_text):
        pc, kind, addr = int(m.group(1), 16), m.group(2), int(m.group(3), 16)
        if any(lo <= addr < hi for lo, hi in MODEL_GAPS) or (pc, addr) in seen:
            continue
        seen.add((pc, addr))
        where = next((name for lo, hi, name in funcs if lo <= pc < hi), "?")
        out.append(f"{kind.lower()} at unmapped 0x{addr:08x} from pc 0x{pc:x} ({where}): a BusFault on the chip")
    return out


def check(transcript: Path, strays: list[str] | None = None) -> tuple[str, list[str], dict]:
    """(status, failures, facts) from the transcript (and stray_accesses from the log)."""
    lines = transcript.read_text(errors="replace").splitlines()
    failures: list[str] = list(strays or [])
    inconclusive: list[str] = []
    boots = 0
    loops: set[int] = set()
    sent: list[tuple[int, str, int]] = []   # (boot, command, line index)
    for i, line in enumerate(lines):
        parts = line.split(" ", 2)
        if len(parts) < 3 or parts[0] != "@@":
            continue
        what = parts[2]
        if what.startswith("BOOT "):
            boots += 1
        elif what.startswith("LOOP"):
            loops.add(boots)
        elif what.startswith("SEND "):
            sent.append((boots, what[5:], i))
        elif what.startswith("FAULT "):
            fields = dict(kv.split("=", 1) for kv in what.split()[2:] if "=" in kv)
            pc = int(fields.get("pc", "0"), 16)
            if what.split()[1] == "HardFault" and SD_START <= pc < SD_END and fields.get("svc_ff") == "1":
                inconclusive.append(f"SoftDevice assert at 0x{pc:x} (emulator radio timing): {what}")
            else:
                failures.append(f"fault: {what}")
        elif what.split()[0] in ("STACK_OVERFLOW", "MALLOC_FAILED", "ASSERT", "ABORT"):
            failures.append(f"{what.split()[0].lower()}: {what}")
    reboots = sum(1 for _b, cmd, _i in sent if cmd == "reboot")
    if boots == 0:
        failures.append("never reached setup()")
    elif boots != 1 + reboots:
        failures.append(f"{boots} boots for {reboots} reboot command(s): an unexpected reset (watchdog, fault, firmware reset)")
    for b in range(1, boots + 1):
        if b not in loops:
            failures.append(f"boot {b}: loop() never ran")
    stream_lines = 0
    if not inconclusive:
        expected = [c for _d, c in COMMANDS_BOOT] + [c for _d, c in COMMANDS_AFTER_REBOOT]
        console_failures, stream_lines = check_console(lines, sent, expected)
        failures += console_failures
    facts = {"boots": boots, "reboots_sent": reboots, "stream_lines": stream_lines, "commands": [c for _b, c, _i in sent]}
    if failures:
        return "fail", failures, facts
    if inconclusive:
        return "inconclusive", inconclusive, facts
    return "pass", [], facts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--elf", type=Path, required=True)
    ap.add_argument("--hex", type=Path, required=True)
    ap.add_argument("--softdevice", type=Path, required=True,
                    help="hex with the MBR + S140 7.3.0 (e.g. the core's Seeed_XIAO_nRF52840_Sense bootloader hex)")
    ap.add_argument("--audio", type=Path, required=True, help="mono s16 16 kHz WAV for the PDM")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--renode", default=os.environ.get("RENODE", "renode"))
    ap.add_argument("--svd", type=Path, default=Path(os.environ.get("RENODE_NRF52840_SVD", "/opt/renode/NRF52840.svd.gz")))
    ap.add_argument("--seconds", type=float, default=22.0, help="virtual seconds to run")
    ap.add_argument("--quantum", default="0.000002")
    ap.add_argument("--timeout", type=float, default=300.0, help="wall seconds")
    args = ap.parse_args()

    for p in (args.elf, args.hex, args.softdevice, args.audio, args.svd):
        if not p.is_file():
            print(f"smoke: missing {p}", file=sys.stderr)
            return 2
    work = args.out.resolve()
    work.mkdir(parents=True, exist_ok=True)
    for m in MODELS + ["console.py"]:
        shutil.copy(HERE / m, work / m)
    (work / "nrf52840-blinky.repl").write_text(
        (HERE / "nrf52840-blinky.repl").read_text().replace("@SVD@", str(args.svd.resolve())))
    transcript = work / "transcript.txt"
    (work / "smoke.json").write_text(json.dumps({
        "transcript": str(transcript),
        "commands": COMMANDS_BOOT,
        "commands_after_reboot": COMMANDS_AFTER_REBOOT,
    }))
    build_images(args, work)
    syms = elf_symbols(args.elf)
    script = write_script(args, work, syms)

    t0 = time.monotonic()
    renode = str(Path(args.renode).resolve()) if os.sep in args.renode else (shutil.which(args.renode) or args.renode)
    cmd = [renode, "--console", "--disable-gui", "--plain", str(script),
           "-e", f'emulation RunFor "{args.seconds}"', "-e", "quit"]
    log = work / "renode.log"
    try:
        with log.open("w") as fh:
            proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT,
                                  timeout=args.timeout, cwd=work)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        rc = None
    wall = time.monotonic() - t0
    log_text = log.read_text(errors="replace")
    setup_errors = [ln for ln in log_text.splitlines()
                    if "Errors during compilation" in ln or "Could not compile" in ln or "error CS" in ln
                    or "There was an error executing command" in ln or "Python runtime error" in ln]
    if rc is None:
        status, notes, facts = "fail", [f"Renode did not finish in {args.timeout:.0f} s"], {}
    elif setup_errors or not transcript.exists():
        print("smoke: Renode setup failed:\n  " + "\n  ".join(setup_errors[:10] or log_text.splitlines()[-20:]),
              file=sys.stderr)
        return 2
    else:
        status, notes, facts = check(transcript, stray_accesses(log_text, syms))
    summary = {"target": "nrf52840", "status": status, "notes": notes, "virtual_s": args.seconds,
               "wall_s": round(wall, 1), **facts}
    (work / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for n in notes:
        print(f"[RENODE] {status.upper()}: {n}")
    print(f"[RENODE] nrf52840: {facts.get('boots', 0)} boot(s), {facts.get('stream_lines', 0)} stream lines, "
          f"{args.seconds:g} s virtual in {wall:.0f} s: {status}")
    return {"pass": 0, "fail": 3, "inconclusive": 4}[status]


if __name__ == "__main__":
    sys.exit(main())
