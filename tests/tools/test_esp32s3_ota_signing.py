"""Signed OTA for the ESP32-S3 (docs/ESP32S3_OTA.md): the release signer signs the S3 app with
the nRF52840's key under the same gate, and verify_signed checks both halves.

GitHub is faked: a release is a directory of assets plus its manifest.json, `gh release
upload` copies into it, and download() reads from it with the real sha256 checks skipped
(download's own tests cover those).
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import firmware_release as fr  # noqa: E402
import ota_manifest as om  # noqa: E402

BUILD = 250
TAG = f"b{BUILD}"
KEY = Ed25519PrivateKey.from_private_bytes(bytes(range(32)))  # the public test key


def nrf_hex() -> str:
    # One 16-byte data record at 0x27000 (extended linear address 0x0002, offset 0x7000).
    data = bytes(range(16))
    rec = bytes([16, 0x70, 0x00, 0x00]) + data
    rec += bytes([(-sum(rec)) & 0xFF])
    ela = bytes([2, 0, 0, 4, 0, 2])
    ela += bytes([(-sum(ela)) & 0xFF])
    return f":{ela.hex().upper()}\n:{rec.hex().upper()}\n:00000001FF\n"


def s3_app() -> bytes:
    return bytes([om.ESP_IMAGE_MAGIC]) + bytes(range(200))


class FakeGitHub:
    def __init__(self, root: Path, platforms=("nrf52840", "esp32s3")):
        self.root = root
        self.root.mkdir()
        self.uploads: list[str] = []
        files = {}
        (root / f"blinky-things-{TAG}.hex").write_text(nrf_hex(), encoding="ascii")
        files[f"blinky-things-{TAG}.hex"] = fr.sha256(root / f"blinky-things-{TAG}.hex")
        manifest = {"build": BUILD, "version": f"{TAG}-1234abcd", "platforms": list(platforms), "files": files}
        if "esp32s3" in platforms:
            app = root / f"blinky-things-{TAG}-esp32s3.app.bin"
            app.write_bytes(s3_app())
            files[app.name] = fr.sha256(app)
            manifest["esp32s3"] = {"app": app.name, "app_offset": 0x10000}
        self.write_manifest(manifest)

    def manifest(self) -> dict:
        return json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))

    def write_manifest(self, m: dict) -> None:
        (self.root / "manifest.json").write_text(json.dumps(m), encoding="utf-8")

    def download(self, tag, out_dir, esp32s3_ota=False):
        assert tag == TAG
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        m = self.manifest()
        files = m["files"]

        def get(name):
            if name not in files:
                return None
            shutil.copyfile(self.root / name, out_dir / name)
            return out_dir / name

        app = get(m["esp32s3"]["app"]) if esp32s3_ota and "esp32s3" in m["platforms"] else None
        return {
            "tag": tag,
            "hex": get(f"blinky-things-{TAG}.hex"),
            "bin": get(f"blinky-things-{TAG}.bin"),
            "otam": get(f"blinky-things-{TAG}.otam"),
            "esp32s3_app": app,
            "esp32s3_otam": get(fr.esp32s3_otam_name(BUILD)) if app else None,
            "manifest": m,
            "stable": False,
        }

    def gh(self, *args, capture=True):
        assert args[:3] == ("release", "upload", TAG), args
        for path in args[3:]:
            if path == "--clobber":
                continue
            self.uploads.append(Path(path).name)
            shutil.copyfile(path, self.root / Path(path).name)
        return ""


@pytest.fixture
def github(tmp_path, monkeypatch):
    gh = FakeGitHub(tmp_path / "release")
    monkeypatch.setattr(fr, "download", gh.download)
    monkeypatch.setattr(fr, "gh", gh.gh)
    monkeypatch.setattr(fr, "gate_records", lambda tag, manifest: ["gate-test.json"])
    monkeypatch.setattr(fr, "release_pubkey_from_firmware", lambda: om.public_hex(KEY))
    pem = KEY.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption())
    monkeypatch.setenv("TEST_SIGNING_KEY", pem.decode())
    return gh


def test_signs_both_chips_with_one_key(github):
    fr.sign_release(TAG, "TEST_SIGNING_KEY")
    s3_otam = fr.esp32s3_otam_name(BUILD)
    assert sorted(github.uploads) == sorted([f"blinky-things-{TAG}.bin", f"blinky-things-{TAG}.otam",
                                            s3_otam, "manifest.json"])
    m = github.manifest()
    assert m["esp32s3"]["otam"] == s3_otam
    assert m["files"][s3_otam] == fr.sha256(github.root / s3_otam)
    # The S3 manifest is board 2, load address ota_0, and hashes the app asset as released.
    f = om.verify((github.root / s3_otam).read_bytes(), bytes.fromhex(om.public_hex(KEY)), s3_app(),
                  board=om.BOARD_XIAO_ESP32S3_SENSE)
    assert (f["board"], f["load_addr"], f["build"]) == (2, 0x10000, BUILD)
    # ...and an nRF52840 refuses it.
    with pytest.raises(om.OtaError, match="wrong board"):
        om.verify((github.root / s3_otam).read_bytes(), bytes.fromhex(om.public_hex(KEY)), s3_app())


def test_signs_only_the_missing_s3_half(github):
    fr.sign_release(TAG, "TEST_SIGNING_KEY")
    m = github.manifest()
    s3_otam = m["esp32s3"].pop("otam")
    del m["files"][s3_otam]
    github.write_manifest(m)  # a release signed before the S3 was
    github.uploads.clear()
    fr.sign_release(TAG, "TEST_SIGNING_KEY")
    assert sorted(github.uploads) == sorted([s3_otam, "manifest.json"])


def test_already_signed_is_left_alone(github):
    fr.sign_release(TAG, "TEST_SIGNING_KEY")
    github.uploads.clear()
    fr.sign_release(TAG, "TEST_SIGNING_KEY")
    assert github.uploads == []


def test_nrf_only_release_signs_as_before(tmp_path, monkeypatch, github):
    gh = FakeGitHub(tmp_path / "nrf-only", platforms=("nrf52840",))
    monkeypatch.setattr(fr, "download", gh.download)
    monkeypatch.setattr(fr, "gh", gh.gh)
    fr.sign_release(TAG, "TEST_SIGNING_KEY")
    assert sorted(gh.uploads) == sorted([f"blinky-things-{TAG}.bin", f"blinky-things-{TAG}.otam", "manifest.json"])


def test_verify_signed_needs_the_s3_signature(github):
    fr.sign_release(TAG, "TEST_SIGNING_KEY")
    m = github.manifest()
    del m["files"][m["esp32s3"]["otam"]]
    github.write_manifest(m)
    with pytest.raises(fr.ReleaseError, match="ESP32-S3 but its app is not signed"):
        fr.verify_signed(TAG)


def test_verify_signed_catches_a_swapped_s3_app(github):
    fr.sign_release(TAG, "TEST_SIGNING_KEY")
    (github.root / github.manifest()["esp32s3"]["app"]).write_bytes(s3_app()[:-1] + b"\x00")
    with pytest.raises(fr.ReleaseError, match="SHA-512"):
        fr.verify_signed(TAG)
