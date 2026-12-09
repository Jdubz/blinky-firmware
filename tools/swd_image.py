#!/usr/bin/env python3
"""
swd_image.py - build the images scripts/swd/swd_recover.sh programs over SWD.

Standard library only (the test box stays light). Subcommands:

  bootloader UF2 OUT.hex [--with-mbr]
      Convert a bootloader UF2 (e.g. bootloader/update-bootloader-qspi-ota-default.uf2,
      family 0xd663823c) into an Intel HEX of the bootloader (0xF4000..) and its
      config block (0xFD800). The UF2's UICR block is padded with zeros by
      uf2conv; only NRFFW[0] (0x10001014, bootloader address) and NRFFW[1]
      (0x10001018, MBR params page) carry meaning, so only those two words are
      kept, and they must be 0xF4000 and 0xFE000. The MBR (0x0..0xB00) is left
      out unless --with-mbr: the SoftDevice hex already carries the same MBR,
      and a bootloader-only restore must not touch it.

  settings OUT.hex --app-size N
      The bootloader settings page (0xFF000) marking bank 0 as a valid app
      (bank_0 = BANK_VALID_APP, bank_0_crc = 0 = "skip the CRC check"). Without
      it the bootloader treats an SWD-programmed app as invalid and stays in
      DFU (lib/sdk11/.../bootloader.c, bootloader_app_is_valid()).

  merge OUT.hex IN.hex...
      Merge Intel HEX files into one golden image. Overlapping bytes are an
      error, so a wrong input can't silently overwrite another.

  hexinfo FILE.hex
      Print the address ranges of an Intel HEX and, for an app, its size from 0x27000. An app
      must be only app-region data with its vector table at 0x27000 (a RAM stack pointer and a
      Thumb reset handler inside the image), or this fails.

Inputs are checked as they are read: Intel HEX record lengths and checksums, no address
written twice; UF2 magic, payload size and every block number exactly once.
"""

import argparse
import struct
import sys

UF2_MAGIC0, UF2_MAGIC1, UF2_MAGIC_END = 0x0A324655, 0x9E5D5157, 0x0AB16F30
APP_START = 0x27000
SETTINGS_ADDR = 0xFF000
UICR_KEEP = (0x10001014, 0x10001018)  # NRFFW[0], NRFFW[1]
UICR_NRFFW = (0xF4000, 0xFE000)  # the bootloader's address, the MBR params page (fixed layout)
UF2_MAX_PAYLOAD = 476  # 512-byte block: 32 header, 4 final magic
RAM_START, RAM_END = 0x20000000, 0x20040000  # nRF52840: 256 KB


def read_uf2(path):
    data = open(path, "rb").read()
    if len(data) % 512:
        sys.exit(f"{path}: not a UF2 (size {len(data)} is not a multiple of 512)")
    mem, seen, totals = {}, set(), set()
    for off in range(0, len(data), 512):
        m0, m1, _flags, addr, size, no, n, _fam = struct.unpack_from("<8I", data, off)
        if (m0, m1) != (UF2_MAGIC0, UF2_MAGIC1) or struct.unpack_from("<I", data, off + 508)[0] != UF2_MAGIC_END:
            sys.exit(f"{path}: bad UF2 magic in block at offset {off}")
        if size > UF2_MAX_PAYLOAD:
            sys.exit(f"{path}: block at offset {off} claims {size} bytes (at most {UF2_MAX_PAYLOAD})")
        if no in seen:
            sys.exit(f"{path}: block number {no} appears twice")
        seen.add(no)
        totals.add(n)
        for i, b in enumerate(data[off + 32: off + 32 + size]):
            mem[addr + i] = b
    # Every block of the file, once: a missing block would leave a hole the restore can't see.
    if len(totals) != 1 or seen != set(range(next(iter(totals)))):
        sys.exit(f"{path}: incomplete UF2 ({len(seen)} distinct blocks, block totals {sorted(totals)})")
    return mem


def read_hex(path):
    mem, base = {}, 0
    for n, line in enumerate(open(path), 1):
        line = line.strip()
        if not line:
            continue
        if not line.startswith(":"):
            sys.exit(f"{path}:{n}: not Intel HEX")
        raw = bytes.fromhex(line[1:])
        if len(raw) < 5 or len(raw) != raw[0] + 5:
            sys.exit(f"{path}:{n}: record length does not match its byte count")
        if sum(raw) & 0xFF:
            sys.exit(f"{path}:{n}: checksum error")
        addr, rtype, payload = (raw[1] << 8) | raw[2], raw[3], raw[4:4 + raw[0]]
        if rtype == 0:
            for i, b in enumerate(payload):
                if base + addr + i in mem:
                    sys.exit(f"{path}:{n}: address {base + addr + i:#x} written twice")
                mem[base + addr + i] = b
        elif rtype == 1:
            break
        elif rtype == 2:
            base = int.from_bytes(payload, "big") << 4
        elif rtype == 4:
            base = int.from_bytes(payload, "big") << 16
    return mem


def write_hex(mem, path):
    out, upper = [], None

    def rec(rtype, addr, payload):
        body = bytes([len(payload), (addr >> 8) & 0xFF, addr & 0xFF, rtype]) + payload
        out.append(":" + (body + bytes([(-sum(body)) & 0xFF])).hex().upper())

    addrs = sorted(mem)
    i = 0
    while i < len(addrs):
        start = addrs[i]
        chunk = bytearray([mem[start]])
        i += 1
        while i < len(addrs) and addrs[i] == start + len(chunk) and len(chunk) < 16 \
                and (start & 0xFFFF) + len(chunk) <= 0xFFFF:
            chunk.append(mem[addrs[i]])
            i += 1
        if start >> 16 != upper:
            upper = start >> 16
            rec(4, 0, upper.to_bytes(2, "big"))
        rec(0, start & 0xFFFF, bytes(chunk))
    rec(1, 0, b"")
    open(path, "w").write("\n".join(out) + "\n")


def ranges(mem):
    out, addrs = [], sorted(mem)
    for a in addrs:
        if out and out[-1][1] == a:
            out[-1][1] = a + 1
        else:
            out.append([a, a + 1])
    return out


def cmd_bootloader(args):
    mem = read_uf2(args.uf2)
    keep = {}
    for a, b in mem.items():
        if a < 0x1000:
            if args.with_mbr:
                keep[a] = b
        elif 0xF4000 <= a < 0xFE000:
            keep[a] = b
        elif any(w <= a < w + 4 for w in UICR_KEEP):
            keep[a] = b
    if not any(0xF4000 <= a < 0xFC000 for a in keep):
        sys.exit(f"{args.uf2}: no bootloader data at 0xF4000 - is this a bootloader UF2?")
    # After the CTRL-AP erase UICR is blank, so without these the MBR can't find the bootloader.
    for w, want in zip(UICR_KEEP, UICR_NRFFW):
        if any(w + i not in keep for i in range(4)):
            sys.exit(f"{args.uf2}: UICR {w:#010x} is missing (need {want:#010x})")
        v = int.from_bytes(bytes(keep[w + i] for i in range(4)), "little")
        print(f"UICR {w:#010x} = {v:#010x}")
        if v != want:
            sys.exit(f"{args.uf2}: UICR {w:#010x} is {v:#010x}, the layout needs {want:#010x}")
    write_hex(keep, args.out)
    for s, e in ranges(keep):
        print(f"  {s:#010x}..{e:#010x} ({e - s} bytes)")


def cmd_settings(args):
    # bootloader_settings_t (bootloader_types.h): u16 bank_0, u16 bank_0_crc,
    # u16 bank_1, [pad], u32 bank_0_size, sd/bl/app_image_size, sd_image_start.
    page = struct.pack("<HHHHI", 0x01, 0x0000, 0xFF, 0xFFFF, args.app_size)
    write_hex({SETTINGS_ADDR + i: b for i, b in enumerate(page)}, args.out)
    print(f"settings page {SETTINGS_ADDR:#x}: bank_0=VALID_APP crc=skip size={args.app_size}")


def cmd_merge(args):
    mem = {}
    for path in args.inputs:
        part = read_hex(path)
        clash = set(part) & set(mem)
        if clash:
            sys.exit(f"{path} overlaps earlier inputs at {min(clash):#x}")
        mem.update(part)
    write_hex(mem, args.out)
    for s, e in ranges(mem):
        print(f"  {s:#010x}..{e:#010x}")


def app_error(mem):
    """Why an app image can't boot from 0x27000, or None. The restore marks it valid with the CRC
    check skipped, so this is the only check before the chip is erased."""
    outside = [a for a in mem if not APP_START <= a < 0xF4000]
    if outside:
        return f"data outside the app region (0x27000..0xF4000) at {min(outside):#x}"
    if any(APP_START + i not in mem for i in range(8)):
        return "no vector table at 0x27000"
    sp, reset = struct.unpack("<II", bytes(mem[APP_START + i] for i in range(8)))
    if not (RAM_START < sp <= RAM_END and sp % 4 == 0):
        return f"initial stack pointer {sp:#x} is not in RAM"
    if not reset & 1 or (reset & ~1) not in mem:
        return f"reset handler {reset:#x} is not a Thumb address inside the image"
    return None


def cmd_hexinfo(args):
    mem = read_hex(args.hex)
    for s, e in ranges(mem):
        print(f"{s:#010x}..{e:#010x} ({e - s} bytes)")
    app = [a for a in mem if a >= APP_START and a < 0xF4000]
    if app:
        err = app_error(mem)
        if err:
            sys.exit(f"{args.hex}: not a bootable app: {err}")
        print(f"app_size={max(app) + 1 - APP_START}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bootloader")
    b.add_argument("uf2")
    b.add_argument("out")
    b.add_argument("--with-mbr", action="store_true")
    s = sub.add_parser("settings")
    s.add_argument("out")
    s.add_argument("--app-size", type=int, required=True)
    m = sub.add_parser("merge")
    m.add_argument("out")
    m.add_argument("inputs", nargs="+")
    h = sub.add_parser("hexinfo")
    h.add_argument("hex")
    args = p.parse_args()
    {"bootloader": cmd_bootloader, "settings": cmd_settings, "merge": cmd_merge,
     "hexinfo": cmd_hexinfo}[args.cmd](args)


if __name__ == "__main__":
    main()
