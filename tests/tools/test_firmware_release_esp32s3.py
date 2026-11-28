"""firmware_release's ESP32-S3 packaging (#50): only a well-formed image pair of this build ships."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import firmware_release as fr  # noqa: E402

VERSION = "b230-1234abcd"


def esp_header(chip: int = fr.ESP_CHIP_ID_ESP32S3) -> bytes:
    h = bytearray(24)
    h[0] = fr.ESP_IMAGE_MAGIC
    h[12:14] = chip.to_bytes(2, "little")
    return bytes(h)


def partition_table(layout: dict | None = None) -> bytes:
    layout = layout or fr.ESP32S3_LAYOUT
    out = bytearray()
    for name, ((ptype, sub), off, size) in layout.items():
        e = bytearray(32)
        e[0:2] = fr.PARTITION_MAGIC
        e[2], e[3] = ptype, sub
        e[4:8] = off.to_bytes(4, "little")
        e[8:12] = size.to_bytes(4, "little")
        e[12:12 + len(name)] = name.encode()
        out += e
    out += b"\xEB\xEB" + b"\xFF" * 30  # the MD5 entry ends the table
    return bytes(out)


def images(app: bytes | None = None, table: bytes | None = None, chip: int = fr.ESP_CHIP_ID_ESP32S3):
    app = app if app is not None else esp_header(chip) + b"\x00" * 100 + VERSION.encode() + b"\x00" * 50
    merged = bytearray(b"\xFF" * fr.ESP32S3_FLASH_SIZE)
    merged[0:24] = esp_header()
    t = table if table is not None else partition_table()
    merged[fr.ESP32S3_PARTITION_TABLE:fr.ESP32S3_PARTITION_TABLE + len(t)] = t
    merged[fr.ESP32S3_APP_OFFSET:fr.ESP32S3_APP_OFFSET + len(app)] = app
    return bytes(merged), app


def test_good_pair_passes():
    merged, app = images()
    fr.validate_esp32s3(merged, app, VERSION)


def test_wrong_chip_refused():
    merged, app = images(chip=5)  # an ESP32-C3 app
    with pytest.raises(fr.ReleaseError, match="chip id 5"):
        fr.validate_esp32s3(merged, app, VERSION)


def test_not_an_esp_image_refused():
    merged, app = images()
    with pytest.raises(fr.ReleaseError, match="no ESP image header"):
        fr.validate_esp32s3(merged, b":10000000" + app[9:], VERSION)  # an Intel hex, say


def test_other_partition_layout_refused():
    layout = dict(fr.ESP32S3_LAYOUT)
    layout["app0"] = ((0x00, 0x10), 0x10000, 0x200000)  # the TinyUF2 layout's smaller slot
    merged, app = images(table=partition_table(layout))
    with pytest.raises(fr.ReleaseError, match="app0"):
        fr.validate_esp32s3(merged, app, VERSION)


def test_app_must_sit_at_0x10000():
    merged, app = images()
    other = app[:-1] + b"\x01"
    with pytest.raises(fr.ReleaseError, match="0x10000"):
        fr.validate_esp32s3(merged, other, VERSION)


def test_version_must_be_in_the_app():
    merged, app = images()
    with pytest.raises(fr.ReleaseError, match="does not carry version"):
        fr.validate_esp32s3(merged, app, "b231-1234abcd")


def test_truncated_full_image_refused():
    merged, app = images()
    with pytest.raises(fr.ReleaseError, match="8 MB"):
        fr.validate_esp32s3(merged[:-1], app, VERSION)


S3_OUT = {"merged": "blinky-things.ino.merged.bin", "app": "blinky-things.ino.bin"}   # arduino-cli's names
SHA = "1234abcd" + "0" * 32
TC_NRF = {"core": "Seeeduino:nrf52@1.1.10", "libraries": [], "fqbn": "f", "tflite_ref": "t", "arduino_cli": "c"}
TC_S3 = {"core": "esp32:esp32@3.3.12", "libraries": [], "fqbn": "g", "arduino_cli": "c"}


def s3_build(tmp_path, version=VERSION):
    merged, app = images(app=esp_header() + b"\x00" * 100 + version.encode() + b"\x00" * 50)
    d = tmp_path / "esp"
    d.mkdir()
    (d / S3_OUT["merged"]).write_bytes(merged)
    (d / S3_OUT["app"]).write_bytes(app)
    (d / "libraries.json").write_text('[{"name": "NimBLE-Arduino"}]')
    (d / "build.json").write_text(json.dumps({"target": "esp32s3", "version": version, "toolchain": TC_S3}))
    return d, merged, app


@pytest.fixture
def fake_nrf(monkeypatch, tmp_path):
    """The nRF52840 validator needs the core's uf2conv.py; here it derives a stand-in UF2."""
    def check(files, version, work):
        uf2 = Path(work) / "x.uf2"
        uf2.write_bytes(b"UF2\n")
        return {"uf2": uf2}
    monkeypatch.setitem(fr.VALIDATORS, "nrf52840_hex", (check, None))
    hexf = tmp_path / "blinky-things.ino.hex"
    hexf.write_text(":00000001FF\n")
    return {"files": {"hex": hexf}, "toolchain": TC_NRF, "libraries": [{"name": "ArduinoJson"}]}


def test_package_manifest_contract(tmp_path, fake_nrf):
    """Manifest keys, their order, the ESP32-S3 block and every asset name are what blinky_time's
    server and web flasher read: they must not change with the packager."""
    version = "b230-dev-1234abcd"
    d, merged, app = s3_build(tmp_path, version)
    out = tmp_path / "dist"
    m = fr.package({"esp32s3": fr.build_from_dir("esp32s3", d, version), "nrf52840": fake_nrf},
                   230, SHA, out, dev=True)
    assert list(m) == ["build", "version", "channel", "git_sha", "files", "platforms", "toolchain",
                       "libraries", "settings_version", "device_version", "esp32s3"]
    assert (m["build"], m["version"], m["channel"], m["git_sha"]) == (230, version, "dev", SHA)
    assert list(m["files"]) == ["blinky-things-b230.hex", "blinky-things-b230.uf2",
                                "blinky-things-b230-esp32s3.bin", "blinky-things-b230-esp32s3.app.bin"]
    assert m["platforms"] == ["nrf52840", "esp32s3"]
    assert m["toolchain"] == TC_NRF and m["libraries"] == [{"name": "ArduinoJson"}]
    assert m["esp32s3"] == {
        "image": "blinky-things-b230-esp32s3.bin", "image_offset": 0,
        "app": "blinky-things-b230-esp32s3.app.bin", "app_offset": 0x10000,
        "chip": "esp32s3", "flash_size": 8 * 1024 * 1024, "partitions": "default_8MB",
        "nvs": {"offset": 0x9000, "size": 0x5000},
        "toolchain": TC_S3, "libraries": [{"name": "NimBLE-Arduino"}]}
    assert list(m["esp32s3"]) == ["image", "image_offset", "app", "app_offset", "chip", "flash_size",
                                  "partitions", "nvs", "toolchain", "libraries"]
    assert (out / "blinky-things-b230-esp32s3.bin").read_bytes() == merged
    assert (out / "blinky-things-b230-esp32s3.app.bin").read_bytes() == app
    for name, digest in m["files"].items():
        assert fr.sha256(out / name) == digest
    assert json.loads((out / "manifest.json").read_text()) == m


def test_package_nrf_only(tmp_path, fake_nrf):
    m = fr.package({"nrf52840": fake_nrf}, 230, SHA, tmp_path / "dist")
    assert m["platforms"] == ["nrf52840"] and "esp32s3" not in m and m["channel"] == "release"
    assert list(m["files"]) == ["blinky-things-b230.hex", "blinky-things-b230.uf2"]


def test_package_needs_the_primary(tmp_path):
    d, _, _ = s3_build(tmp_path)
    with pytest.raises(fr.ReleaseError, match="nrf52840"):
        fr.package({"esp32s3": fr.build_from_dir("esp32s3", d, VERSION)}, 230, SHA, tmp_path / "dist")


def test_build_record_must_match_the_package(tmp_path):
    d, _, _ = s3_build(tmp_path, "b230-dev-1234abcd")
    with pytest.raises(fr.ReleaseError, match="stamped"):
        fr.build_from_dir("esp32s3", d, "b230-1234abcd")   # a release package of a --dev build
    (d / "build.json").unlink()
    with pytest.raises(fr.ReleaseError, match="build.json"):
        fr.build_from_dir("esp32s3", d, "b230-dev-1234abcd")


def test_cli_check(tmp_path, capsys):
    merged, app = images()
    (tmp_path / S3_OUT["merged"]).write_bytes(merged)
    (tmp_path / S3_OUT["app"]).write_bytes(app)
    for cmd in (["check", "--target", "esp32s3"], ["check-esp32s3"]):
        sys.argv = ["firmware_release.py", *cmd, "--dir", str(tmp_path), "--version", VERSION]
        assert fr.main() == 0
        sys.argv = ["firmware_release.py", *cmd, "--dir", str(tmp_path / "missing"), "--version", VERSION]
        assert fr.main() == 1
        assert "missing" in capsys.readouterr().err
    json.dumps(fr.ESP32S3_LAYOUT)  # layout stays plain data (manifest-able)
