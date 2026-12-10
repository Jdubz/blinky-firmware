"""Shared helpers for the off-chip emulator smoke tests (stdlib only).

ELF symbol lookup, Intel HEX loading, WAV-to-raw conversion and the console
reply checks both smoke drivers use, so they need no binutils, pyelftools or
ffmpeg on the build host.
"""

from __future__ import annotations

import json
import struct
import wave
from pathlib import Path


def elf_symbols(path: Path) -> dict[str, tuple[int, int]]:
    """name -> (address, size) for the FUNC and OBJECT symbols of a 32-bit LE ELF."""
    data = path.read_bytes()
    if data[:4] != b"\x7fELF" or data[4] != 1 or data[5] != 1:
        raise ValueError(f"{path}: not a 32-bit little-endian ELF")
    shoff, = struct.unpack_from("<I", data, 0x20)
    shentsize, shnum = struct.unpack_from("<HH", data, 0x2E)
    sections = [struct.unpack_from("<IIIIIIIIII", data, shoff + i * shentsize) for i in range(shnum)]
    out: dict[str, tuple[int, int]] = {}
    for sh in sections:
        if sh[1] != 2:  # SHT_SYMTAB
            continue
        strtab = sections[sh[6]]
        str_off = strtab[4]
        for off in range(sh[4], sh[4] + sh[5], 16):
            name_i, value, size, info, _other, _shndx = struct.unpack_from("<IIIBBH", data, off)
            if (info & 0xF) not in (1, 2) or name_i == 0:  # OBJECT, FUNC
                continue
            end = data.index(b"\0", str_off + name_i)
            name = data[str_off + name_i:end].decode("ascii", "replace")
            # Keep the first definition (GLOBAL symbols come after LOCAL ones in
            # .symtab, but the names hooked here are unique).
            out.setdefault(name, (value, size))
    return out


def load_hex(path: Path, image: bytearray, base: int = 0, limit: int | None = None) -> None:
    """Write an Intel HEX file's data records into `image` (offset by -base),
    skipping records at or above `limit` (an absolute address) if given."""
    upper = 0
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line.startswith(":"):
            continue
        n = int(line[1:3], 16)
        addr = int(line[3:7], 16)
        kind = int(line[7:9], 16)
        if kind == 0:
            a = upper + addr - base
            if limit is not None and upper + addr >= limit:
                continue
            if 0 <= a and a + n <= len(image):
                image[a:a + n] = bytes.fromhex(line[9:9 + 2 * n])
        elif kind == 2:
            upper = int(line[9:13], 16) << 4
        elif kind == 4:
            upper = int(line[9:13], 16) << 16


def wav_to_raw16(src: Path, dst: Path, rate: int) -> float:
    """Mono 16-bit PCM WAV at `rate` -> headerless s16le; returns seconds."""
    with wave.open(str(src), "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2 or w.getframerate() != rate:
            raise ValueError(f"{src}: need mono s16 at {rate} Hz")
        frames = w.readframes(w.getnframes())
    dst.write_bytes(frames)
    return len(frames) / 2 / rate


def check_console(lines: list[str], sent: list[tuple[int, str, int]],
                  expected: list[str]) -> tuple[list[str], int]:
    """Check the console replies in a smoke transcript.

    `lines` is the transcript ("@@ <t> <marker>" for driver markers, "<t> <text>"
    for console output), `sent` the (boot, command, line index) of each
    "SEND <command>" marker, `expected` the commands the script meant to send.
    Returns (failures, stream lines seen).
    """
    failures: list[str] = []
    text = [ln.split(" ", 1)[1] if " " in ln else "" for ln in lines]

    def reply(idx: int) -> list[str]:
        out = []
        for j in range(idx + 1, len(lines)):
            if lines[j].startswith("@@ ") and " SEND " in lines[j]:
                break
            if not lines[j].startswith("@@ "):
                out.append(text[j])
        return out

    got = [c for _b, c, _i in sent]
    if got[:len(expected)] != expected:
        failures.append(f"console script stalled: sent {got}, wanted {expected} (no 'Ready.' or the run ended)")
    stream_lines = 0
    for b, cmd, idx in sent:
        body = reply(idx)
        if cmd == "json info":
            info = [ln for ln in body if ln.startswith("{\"version\":")]
            if not info:
                failures.append(f"boot {b}: 'json info' got no {{\"version\":...}} line")
            else:
                try:
                    json.loads(info[0])
                except ValueError as e:
                    failures.append(f"boot {b}: 'json info' is not JSON: {e}")
        elif cmd == "device show":
            if not any(ln.strip() for ln in body):
                failures.append(f"boot {b}: 'device show' got no answer")
        elif cmd == "stream on":
            n = 0
            for ln in body:
                if ln.startswith("{"):
                    n += 1
                    try:
                        json.loads(ln)
                    except ValueError as e:
                        failures.append(f"boot {b}: stream line is not JSON ({e}): {ln[:160]}")
                        break
            stream_lines += n
            if n < 10:
                failures.append(f"boot {b}: only {n} stream lines while streaming")
    return failures, stream_lines
