"""The checks scripts/swd_recover.sh restore makes before it mass-erases a chip.

tools/swd_image.py builds the golden image from the bootloader UF2, the SoftDevice and the app;
a malformed input must stop it, since programming verifies against the image it built.
tools/firmware_release.py is-test-chip gates a candidate or a local --app image on the chip's
FICR id. Synthetic inputs only: nothing here touches a probe.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import firmware_release  # noqa: E402
import swd_image  # noqa: E402


def run(monkeypatch: pytest.MonkeyPatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["swd_image.py", *argv])
    swd_image.main()


def hex_record(addr: int, rtype: int, payload: bytes) -> str:
    body = bytes([len(payload), (addr >> 8) & 0xFF, addr & 0xFF, rtype]) + payload
    return ":" + (body + bytes([(-sum(body)) & 0xFF])).hex().upper()


def app_image(sp: int = 0x20040000, reset: int = 0x27101, size: int = 0x200) -> dict[int, int]:
    data = struct.pack("<II", sp, reset) + bytes(size - 8)
    return {swd_image.APP_START + i: b for i, b in enumerate(data)}


def uf2_block(addr: int, payload: bytes, no: int, total: int, size: int | None = None) -> bytes:
    head = struct.pack(
        "<8I", swd_image.UF2_MAGIC0, swd_image.UF2_MAGIC1, 0x2000, addr,
        len(payload) if size is None else size, no, total, 0xD663823C,
    )
    return head + payload.ljust(476, b"\0") + struct.pack("<I", swd_image.UF2_MAGIC_END)


def bootloader_uf2(uicr: dict[int, int] | None = None) -> bytes:
    """Two 256-byte bootloader blocks at 0xF4000 plus the UICR words (default: the fixed layout)."""
    words = {0x10001014: 0xF4000, 0x10001018: 0xFE000} if uicr is None else uicr
    parts = [(0xF4000, bytes(range(256))), (0xF4100, bytes(range(256)))]
    parts += [(a, struct.pack("<I", v)) for a, v in words.items()]
    return b"".join(uf2_block(a, p, i, len(parts)) for i, (a, p) in enumerate(parts))


# --- Intel HEX --------------------------------------------------------------------------------


def test_hex_round_trip(tmp_path: Path) -> None:
    mem = app_image()
    swd_image.write_hex(mem, str(tmp_path / "a.hex"))
    assert swd_image.read_hex(str(tmp_path / "a.hex")) == mem


def test_hex_record_shorter_than_its_count_is_refused(tmp_path: Path) -> None:
    # Checksum-valid, but it declares four data bytes and carries one: that byte is the checksum.
    (tmp_path / "short.hex").write_text(":0400000000FC\n:00000001FF\n")
    with pytest.raises(SystemExit, match="record length"):
        swd_image.read_hex(str(tmp_path / "short.hex"))


def test_hex_address_written_twice_is_refused(tmp_path: Path) -> None:
    lines = [hex_record(0x1000, 0, b"\x01\x02"), hex_record(0x1001, 0, b"\x03"), hex_record(0, 1, b"")]
    (tmp_path / "dup.hex").write_text("\n".join(lines) + "\n")
    with pytest.raises(SystemExit, match="written twice"):
        swd_image.read_hex(str(tmp_path / "dup.hex"))


# --- UF2 --------------------------------------------------------------------------------------


def test_uf2_complete_file_reads(tmp_path: Path) -> None:
    (tmp_path / "bl.uf2").write_bytes(bootloader_uf2())
    mem = swd_image.read_uf2(str(tmp_path / "bl.uf2"))
    assert mem[0xF4000 + 255] == 255 and mem[0x10001014] == 0x00


def test_uf2_missing_block_is_refused(tmp_path: Path) -> None:
    blocks = bootloader_uf2()
    (tmp_path / "bl.uf2").write_bytes(blocks[:512] + blocks[1024:])  # block 1 of 4 dropped
    with pytest.raises(SystemExit, match="incomplete UF2"):
        swd_image.read_uf2(str(tmp_path / "bl.uf2"))


def test_uf2_duplicate_block_is_refused(tmp_path: Path) -> None:
    blocks = bootloader_uf2()
    (tmp_path / "bl.uf2").write_bytes(blocks[:512] + blocks[:512] + blocks[1024:])
    with pytest.raises(SystemExit, match="appears twice"):
        swd_image.read_uf2(str(tmp_path / "bl.uf2"))


def test_uf2_oversized_payload_is_refused(tmp_path: Path) -> None:
    (tmp_path / "bl.uf2").write_bytes(uf2_block(0xF4000, b"\x00" * 16, 0, 1, size=480))
    with pytest.raises(SystemExit, match="at most 476"):
        swd_image.read_uf2(str(tmp_path / "bl.uf2"))


# --- bootloader -------------------------------------------------------------------------------


def test_bootloader_keeps_the_nrffw_words(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "bl.uf2").write_bytes(bootloader_uf2())
    run(monkeypatch, "bootloader", str(tmp_path / "bl.uf2"), str(tmp_path / "bl.hex"))
    mem = swd_image.read_hex(str(tmp_path / "bl.hex"))
    assert int.from_bytes(bytes(mem[0x10001014 + i] for i in range(4)), "little") == 0xF4000
    assert int.from_bytes(bytes(mem[0x10001018 + i] for i in range(4)), "little") == 0xFE000


@pytest.mark.parametrize(
    "uicr, why",
    [
        ({}, "missing"),  # no UICR at all: after the erase the MBR can't find the bootloader
        ({0x10001014: 0xF4000}, "0x10001018 is missing"),
        ({0x10001014: 0xF0000, 0x10001018: 0xFE000}, "the layout needs 0x000f4000"),
        ({0x10001014: 0xF4000, 0x10001018: 0xFFFFFFFF}, "the layout needs 0x000fe000"),
    ],
)
def test_bootloader_without_the_fixed_nrffw_is_refused(
    uicr: dict[int, int], why: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "bl.uf2").write_bytes(bootloader_uf2(uicr))
    with pytest.raises(SystemExit, match=why):
        run(monkeypatch, "bootloader", str(tmp_path / "bl.uf2"), str(tmp_path / "bl.hex"))
    assert not (tmp_path / "bl.hex").exists()


# --- hexinfo: is the app bootable -------------------------------------------------------------


def test_hexinfo_valid_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                           capsys: pytest.CaptureFixture[str]) -> None:
    swd_image.write_hex(app_image(), str(tmp_path / "app.hex"))
    run(monkeypatch, "hexinfo", str(tmp_path / "app.hex"))
    assert "app_size=512" in capsys.readouterr().out


@pytest.mark.parametrize(
    "mem, why",
    [
        # Data only at 0x28000: the vector table at 0x27000 would be left erased.
        ({0x28000 + i: 0xAA for i in range(16)}, "no vector table"),
        (app_image(sp=0x00001000), "stack pointer"),
        (app_image(sp=0x20040004), "stack pointer"),
        (app_image(reset=0x27100), "reset handler"),  # not Thumb
        (app_image(reset=0x30001), "reset handler"),  # outside the image
        ({**app_image(), 0xFE000: 0}, "outside the app region"),
    ],
)
def test_hexinfo_refuses_an_unbootable_app(
    mem: dict[int, int], why: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    swd_image.write_hex(mem, str(tmp_path / "app.hex"))
    with pytest.raises(SystemExit, match=why):
        run(monkeypatch, "hexinfo", str(tmp_path / "app.hex"))
    assert "app_size=" not in capsys.readouterr().out


def test_hexinfo_no_app_prints_no_size(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                       capsys: pytest.CaptureFixture[str]) -> None:
    swd_image.write_hex({0x1000 + i: 0 for i in range(16)}, str(tmp_path / "sd.hex"))
    run(monkeypatch, "hexinfo", str(tmp_path / "sd.hex"))
    assert "app_size=" not in capsys.readouterr().out


# --- the test-chip gate for non-stable images -------------------------------------------------


@pytest.fixture
def chips(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    devices = tmp_path / "test_devices.json"
    devices.write_text(json.dumps({"test_devices": ["bench_chip"]}))
    monkeypatch.setattr(firmware_release, "TEST_DEVICES", devices)
    monkeypatch.setattr(firmware_release, "REPO", tmp_path)  # its messages name the list from REPO
    path = tmp_path / "box_chips.json"
    path.write_text(json.dumps({
        "_comment": "made-up serials",
        "00000000AAAABBBB": "bench_chip",
        "00000000CCCCDDDD": "a_fleet_device",
    }))
    return path


def test_test_chip_is_allowed(chips: Path) -> None:
    assert firmware_release.require_test_chip("00000000aaaabbbb", "candidate", chips) == "bench_chip"


@pytest.mark.parametrize("serial", ["00000000CCCCDDDD", "0000000011112222", "_comment"])
def test_other_chips_are_refused(serial: str, chips: Path) -> None:
    with pytest.raises(firmware_release.ReleaseError, match="refused"):
        firmware_release.require_test_chip(serial, "candidate", chips)


def test_no_chip_map_refuses(tmp_path: Path) -> None:
    with pytest.raises(firmware_release.ReleaseError, match="refused"):
        firmware_release.require_test_chip("00000000AAAABBBB", "candidate", tmp_path / "missing.json")
