#!/usr/bin/env python3
"""ESP32-S3 emulator smoke test: the real chip image in Espressif's QEMU.

Bug and crash gate only. Boots the merged flash image (bootloader, partition
table, app) and talks to the console; fails on a panic (Guru Meditation,
assert, abort, stack overflow or canary, heap corruption), a watchdog, an
unexpected reset, a command that gets no answer, or a stream line that isn't
JSON.

QEMU models no USB Serial/JTAG, so the firmware's console (HWCDC `Serial`)
has nobody to talk to. The emulator's copy of the image, never the built file,
gets a few functions replaced by short Xtensa routines (CONSOLE_PATCHES): the
HWCDC methods move the console onto UART0, which QEMU does model; the SAR ADC
calibration read (no ADC model: the boot-time self-calibration spins forever)
and the NimBLE start and address lookup (no radio) return at once. The app
image's checksum and SHA-256 are recomputed so the bootloader accepts it.

  smoke.py --elf blinky-things.ino.elf --flash blinky-things.ino.merged.bin \\
           --out DIR [--qemu qemu-system-xtensa]

Exit 0 pass, 3 fail, 2 usage/setup error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from emu_common import check_console, elf_symbols  # noqa: E402

# The emulated chip starts with no config: the first boot is safe mode (no LEDs). The config goes in over the console,
# and the second boot runs the LED driver, the frame clock and the generators.
DEVICE_CONFIG = ('{"deviceId":"emulated","deviceName":"Emulated","ledWidth":8,"ledHeight":8,"ledPin":10,"ledType":82,'
                 '"orientation":0,"layoutType":0,"brightness":40}')

# Console script, per boot: the delay (s) before each line, from "Ready.".
# QEMU runs without -icount, so guest time follows wall time.
COMMANDS_BOOT = [
    (1.0, "json info"),
    (1.0, "device show"),
    (0.5, "stream on"),
    (3.0, "stream off"),
    (1.0, f"device upload {DEVICE_CONFIG}"),
    (2.0, "reboot"),
]
COMMANDS_AFTER_REBOOT = [(1.0, "json info"), (0.5, "stream on"), (3.0, "stream off")]
SETTLE_S = 2.0          # keep running this long after the last command
BOOT_TIMEOUT_S = 60.0   # from (re)boot to "Ready."

# Replacement bodies, from xtensa-esp32s3-elf-as --no-transform (windowed ABI:
# `entry` first, result in a2, `retw`). UART0 is at 0x60000000 (built as 3 << 29
# so no literal pool is needed): +0x00 FIFO, +0x1c STATUS (rxfifo_cnt in [9:0]).
_RET1 = "364100 0c12 1df0"           # entry a1,32; movi.n a2,1; retw.n
_RET0 = "364100 0c02 1df0"           # entry a1,32; movi.n a2,0; retw.n
_RET2047 = "364100 22a7ff 1df0"      # entry a1,32; movi a2,2047; retw.n
_RETV = "364100 1df0"                # entry a1,32; retw.n
_RETM1 = "364100 7cf2 1df0"          # entry a1,32; movi.n a2,-1; retw.n
_UART0 = "0c35 305501"               # movi.n a5,3; slli a5,a5,29
CONSOLE_PATCHES = {
    # int available(): rxfifo_cnt
    "_ZN5HWCDC9availableEv": f"364100 {_UART0} 2875 202094 1df0",
    # int read(): -1 when the FIFO is empty, else the next byte
    "_ZN5HWCDC4readEv": f"364100 {_UART0} 6875 606094 7cf2 8c36 2805 202074 1df0",
    # int peek(): a FIFO can't be peeked; nothing in the console path peeks
    "_ZN5HWCDC4peekEv": _RETM1,
    # size_t write(uint8_t c)
    "_ZN5HWCDC5writeEh": f"364100 {_UART0} 3905 0c12 1df0",
    # size_t write(const uint8_t *buf, size_t n): one FIFO write per byte
    "_ZN5HWCDC5writeEPKhj": f"364100 {_UART0} 6d04 8ca6 720300 7905 1b33 0b66 5636ff 2d04 1df0",
    "_ZN5HWCDC17availableForWriteEv": _RET2047,
    "_ZN5HWCDC5flushEv": _RETV,
    "_ZN5HWCDC15isCDC_ConnectedEv": _RET1,
    "_ZNK5HWCDCcvbEv": _RET1,                  # operator bool: a host is attached
    "read_cal_channel": _RET2047,              # SAR ADC self-calibration sample
    "_ZN7esp32s39NimbleNus5beginEPKc": _RETV,  # no radio to start
    "ble_hs_id_copy_addr": _RET0,              # json info "ble": zero address
}

# Console lines that mean the run failed, whatever else happens.
PANIC_PATTERNS = [
    ("panic", re.compile(r"Guru Meditation Error")),
    ("assert", re.compile(r"assert failed:")),
    ("abort", re.compile(r"abort\(\) was called")),
    ("stack overflow", re.compile(r"stack overflow in task|Stack canary watchpoint triggered|Stack smashing protect")),
    ("heap corruption", re.compile(r"CORRUPT HEAP|heap_caps_alloc.*failed|Heap corruption")),
    ("watchdog", re.compile(r"Task watchdog got triggered|Interrupt wdt timeout")),
    ("brownout", re.compile(r"Brownout detector was triggered")),
]
# esp_reset_reason() as the firmware prints it at boot: 1 power-on, 3 esp_restart.
RESET_REASON = re.compile(r"esp_reset_reason=(\d+)")
OK_RESET_REASONS = {1, 3}


def patch_app_image(flash: bytearray, syms: dict[str, tuple[int, int]]) -> list[str]:
    """Apply CONSOLE_PATCHES to the first app image in `flash`, fixing its checksum
    and appended SHA-256. Returns the patched names."""
    app_off = None
    for off in range(0x8000, 0x8000 + 0xC00, 32):  # partition table
        magic, ptype, subtype, p_off = struct.unpack_from("<HBBI", flash, off)
        if magic != 0x50AA:
            break
        if ptype == 0 and subtype in (0x00, 0x10):  # factory / ota_0
            app_off = p_off
            break
    if app_off is None or flash[app_off] != 0xE9:
        raise ValueError("no app image found through the partition table")
    nseg = flash[app_off + 1]
    hash_appended = flash[app_off + 23] == 1
    segs = []
    pos = app_off + 24
    for _ in range(nseg):
        load, length = struct.unpack_from("<II", flash, pos)
        segs.append((load, pos + 8, length))
        pos += 8 + length
    csum_pos = pos + (15 - (pos - app_off) % 16)

    def checksum() -> int:
        c = 0xEF
        for _load, data, length in segs:
            for b in flash[data:data + length]:
                c ^= b
        return c

    if flash[csum_pos] != checksum():
        raise ValueError("app image checksum doesn't verify before patching")
    if hash_appended and hashlib.sha256(flash[app_off:csum_pos + 1]).digest() != bytes(flash[csum_pos + 1:csum_pos + 33]):
        raise ValueError("app image SHA-256 doesn't verify before patching")

    done = []
    for name, code_hex in CONSOLE_PATCHES.items():
        if name not in syms:
            raise ValueError(f"symbol {name} not in the ELF: the console patch table needs updating")
        addr, size = syms[name]
        code = bytes.fromhex(code_hex.replace(" ", ""))
        if size and len(code) > size:
            raise ValueError(f"{name}: patch of {len(code)} bytes exceeds the function ({size} bytes)")
        for load, data, length in segs:
            if load <= addr and addr + len(code) <= load + length:
                flash[data + addr - load:data + addr - load + len(code)] = code
                done.append(name)
                break
        else:
            raise ValueError(f"{name} at 0x{addr:x} is in no app image segment")
    flash[csum_pos] = checksum()
    if hash_appended:
        flash[csum_pos + 1:csum_pos + 33] = hashlib.sha256(flash[app_off:csum_pos + 1]).digest()
    return done


class Console:
    """Reads QEMU's UART0 (stdout), timestamps lines into the transcript, and
    feeds the command script on stdin once the firmware prints "Ready."."""

    def __init__(self, proc: subprocess.Popen, transcript: Path):
        self.proc = proc
        self.out = transcript.open("w")
        self.t0 = time.monotonic()
        self.lock = threading.Lock()
        self.boot = 0
        self.ready = threading.Event()
        self.boot_t = self.t0
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def now(self) -> float:
        return time.monotonic() - self.t0

    def marker(self, text: str) -> None:
        with self.lock:
            self.out.write(f"@@ {self.now():.6f} {text}\n")
            self.out.flush()

    def _read(self) -> None:
        for raw in iter(self.proc.stdout.readline, b""):
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if line.startswith("ESP-ROM:"):
                self.boot += 1
                self.ready.clear()
                self.boot_t = time.monotonic()
                self.marker(f"BOOT {self.boot}")
            with self.lock:
                self.out.write(f"{self.now():.6f} {line}\n")
                self.out.flush()
            if line.strip() == "Ready.":
                self.ready.set()

    def send(self, text: str) -> None:
        self.marker("SEND " + text)
        self.proc.stdin.write((text + "\n").encode())
        self.proc.stdin.flush()

    def run_script(self) -> str | None:
        """Send the commands; None when done, else why it stopped."""
        for boot_no, script in ((1, COMMANDS_BOOT), (2, COMMANDS_AFTER_REBOOT)):
            if not self.ready.wait(BOOT_TIMEOUT_S):
                return f"boot {boot_no}: no 'Ready.' within {BOOT_TIMEOUT_S:.0f} s"
            if self.boot != boot_no:
                return f"boot {boot_no}: saw {self.boot} boots before 'Ready.'"
            for delay, text in script:
                time.sleep(delay)
                if self.proc.poll() is not None:
                    return "QEMU exited"
                if text == "reboot":
                    self.ready.clear()
                self.send(text)
        time.sleep(SETTLE_S)
        return None


def check(transcript: Path, stalled: str | None) -> tuple[str, list[str], dict]:
    lines = transcript.read_text(errors="replace").splitlines()
    failures: list[str] = []
    boots = 0
    sent: list[tuple[int, str, int]] = []
    reasons: list[int] = []
    for i, line in enumerate(lines):
        if line.startswith("@@ "):
            what = line.split(" ", 2)[2]
            if what.startswith("BOOT "):
                boots += 1
            elif what.startswith("SEND "):
                sent.append((boots, what[5:], i))
            continue
        body = line.split(" ", 1)[1] if " " in line else ""
        for kind, rx in PANIC_PATTERNS:
            if rx.search(body):
                failures.append(f"boot {boots}: {kind}: {body.strip()[:200]}")
        m = RESET_REASON.search(body)
        if m:
            reasons.append(int(m.group(1)))
            if int(m.group(1)) not in OK_RESET_REASONS:
                failures.append(f"boot {boots}: reset reason {m.group(1)} (not power-on or esp_restart): {body.strip()}")
    reboots = sum(1 for _b, cmd, _i in sent if cmd == "reboot")
    if boots == 0:
        failures.append("the ROM never printed its banner")
    elif boots != 1 + reboots:
        failures.append(f"{boots} boots for {reboots} reboot command(s): an unexpected reset")
    if stalled:
        failures.append(f"console script stopped: {stalled}")
    expected = [c for _d, c in COMMANDS_BOOT] + [c for _d, c in COMMANDS_AFTER_REBOOT]
    console_failures, stream_lines = check_console(lines, sent, expected)
    failures += console_failures
    facts = {"boots": boots, "reboots_sent": reboots, "reset_reasons": reasons,
             "stream_lines": stream_lines, "commands": [c for _b, c, _i in sent]}
    return ("fail" if failures else "pass"), failures, facts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--elf", type=Path, required=True)
    ap.add_argument("--flash", type=Path, required=True, help="blinky-things.ino.merged.bin")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--qemu", default=os.environ.get("QEMU_XTENSA", "qemu-system-xtensa"))
    ap.add_argument("--timeout", type=float, default=240.0, help="wall seconds")
    args = ap.parse_args()

    for p in (args.elf, args.flash):
        if not p.is_file():
            print(f"smoke: missing {p}", file=sys.stderr)
            return 2
    work = args.out.resolve()
    work.mkdir(parents=True, exist_ok=True)
    flash = bytearray(args.flash.read_bytes())
    try:
        patched = patch_app_image(flash, elf_symbols(args.elf))
    except ValueError as e:
        print(f"smoke: {e}", file=sys.stderr)
        return 2
    (work / "flash.bin").write_bytes(flash)
    efuse = bytearray(1024)
    efuse[38] = 0x0C  # BLK0 word 9: flash/PSRAM config the ROM reads (Espressif's QEMU docs)
    (work / "efuse.bin").write_bytes(efuse)

    qemu = str(Path(args.qemu).resolve()) if os.sep in args.qemu else (shutil.which(args.qemu) or args.qemu)
    cmd = [qemu, "-machine", "esp32s3", "-m", "8M", "-display", "none", "-monitor", "none",
           "-serial", "stdio", "-no-shutdown",
           "-global", "driver=ssi_psram,property=is_octal,value=true",
           "-drive", f"file={work / 'flash.bin'},if=mtd,format=raw,snapshot=on",
           "-drive", f"file={work / 'efuse.bin'},if=none,format=raw,id=efuse",
           "-global", "driver=nvram.esp32s3.efuse,property=drive,value=efuse"]
    transcript = work / "transcript.txt"
    t0 = time.monotonic()
    log = (work / "qemu.log").open("w")
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, cwd=work)
    except OSError as e:
        print(f"smoke: can't start QEMU: {e}", file=sys.stderr)
        return 2
    console = Console(proc, transcript)
    stalled: str | None = "timed out"
    done = threading.Event()

    def script() -> None:
        nonlocal stalled
        stalled = console.run_script()
        done.set()

    threading.Thread(target=script, daemon=True).start()
    done.wait(args.timeout)
    proc.terminate()
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    console.reader.join(5)
    console.out.close()
    wall = time.monotonic() - t0
    if console.boot == 0 and proc.returncode not in (0, -15):
        print("smoke: QEMU failed to start:\n" + (work / "qemu.log").read_text(errors="replace")[-2000:],
              file=sys.stderr)
        return 2
    status, notes, facts = check(transcript, stalled)
    summary = {"target": "esp32s3", "status": status, "notes": notes, "wall_s": round(wall, 1),
               "patched": patched, **facts}
    (work / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for n in notes:
        print(f"[QEMU] {status.upper()}: {n}")
    print(f"[QEMU] esp32s3: {facts['boots']} boot(s), {facts['stream_lines']} stream lines in {wall:.0f} s: {status}")
    return 0 if status == "pass" else 3


if __name__ == "__main__":
    sys.exit(main())
