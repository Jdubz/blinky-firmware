"""tools/targets/<id>.json through tools/build_targets.py (docs/ESP32_REFACTOR_PLAN.md, PR 3):
every build reads its target from one file, and the generated copies can't drift."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
import build_targets as bt  # noqa: E402
import check_build_libs  # noqa: E402


def test_every_target_loads_primary_first():
    ids = bt.ids()
    assert ids[0] == "nrf52840" and set(ids) >= {"nrf52840", "esp32s3"}
    for i in ids:
        assert bt.load(i)["id"] == i


def test_generated_pin_is_current():
    # blinky_time's build service reads tools/firmware_toolchain.json as the commit's pin.
    assert bt.sync(check=True)
    pin = json.loads(bt.LEGACY_PIN.read_text(encoding="utf-8"))
    t = bt.load("nrf52840")
    assert {k: v for k, v in pin.items() if not k.startswith("_")} == {
        "board_index_url": t["board_index_url"], "core": t["core"], "libraries": t["libraries"],
        "fqbn": t["fqbn"], "arduino_cli": t["arduino_cli"]}


def test_platform_macros_exist():
    detect = (REPO / "blinky-things/hal/PlatformDetect.h").read_text(encoding="utf-8")
    for i in bt.ids():
        assert f"#define {bt.load(i)['platform_macro']} 1" in detect


def test_fqbn_keeps_option_order():
    assert bt.fqbn(bt.load("nrf52840")) == "Seeeduino:nrf52:xiaonRF52840Sense"
    s3 = bt.fqbn(bt.load("esp32s3"))
    assert s3.startswith("esp32:esp32:XIAO_ESP32S3:USBMode=hwcdc,CDCOnBoot=default,")
    assert s3.endswith(",PartitionScheme=default_8MB,LoopCore=1,EventsCore=1")


def test_manifest_toolchain_keys_and_order():
    line = "arduino-cli  Version: 1.3.1 Commit: 0 Date: x"
    nrf = bt.manifest_toolchain(bt.load("nrf52840"), line)
    assert list(nrf) == ["core", "libraries", "fqbn", "tflite_ref", "arduino_cli"]
    assert nrf["arduino_cli"] == line and len(nrf["tflite_ref"]) == 40
    s3 = bt.manifest_toolchain(bt.load("esp32s3"), line)
    assert list(s3) == ["core", "libraries", "fqbn", "arduino_cli"]
    with pytest.raises(bt.TargetError):
        bt.manifest_toolchain(bt.load("esp32s3"), "  ")


def test_shell_env_evaluates():
    out = subprocess.run(
        ["bash", "-c", 'eval "$(python3 tools/build_targets.py env nrf52840)"; '
         'printf "%s\\n" "$BLINKY_FQBN" "$BLINKY_SETUP_STEPS" "${#BLINKY_BUILD_PROPERTIES[@]}" '
         '"${BLINKY_BUILD_PROPERTIES[0]}" "${#BLINKY_DEFINE_FLAGS[@]}" "$BLINKY_OUTPUT_DIR"'],
        cwd=REPO, capture_output=True, text=True, check=True).stdout.splitlines()
    assert out == ["Seeeduino:nrf52:xiaonRF52840Sense", "tflite core_patches", "1",
                   "compiler.c.elf.extra_flags=-Wl,--wrap=flash_nrf5x_event_cb", "0", "/tmp/blinky-build"]


def _write(tmp_path, t):
    d = tmp_path / "targets"
    d.mkdir(exist_ok=True)
    (d / f"{t['id']}.json").write_text(json.dumps(t), encoding="utf-8")
    return d


@pytest.mark.parametrize("change", [
    {"fqbn": "esp32:esp32:XIAO_ESP32S3:PSRAM=opi"},     # options belong in board_options
    {"setup_steps": ["flash_it"]},
    {"upload": "dfu"},
    {"libraries": ["NimBLE-Arduino"]},                  # no version
    {"defines": {"lower": 1}},
    {"output_dir": "relative/dir"},
    {"validators": []},
    {"surprise": 1},
    {"pr_compile": "sometimes"},
])
def test_bad_target_refused(tmp_path, monkeypatch, change):
    t = {**bt.load("esp32s3"), **change}
    monkeypatch.setattr(bt, "TARGETS_DIR", _write(tmp_path, t))
    with pytest.raises(bt.TargetError):
        bt.load("esp32s3")


def test_missing_key_refused(tmp_path, monkeypatch):
    t = bt.load("esp32s3")
    del t["board_options"]
    monkeypatch.setattr(bt, "TARGETS_DIR", _write(tmp_path, t))
    with pytest.raises(bt.TargetError, match="board_options"):
        bt.load("esp32s3")


def _log(arduino_dir, libs):
    return "\n".join(f"Using library {n} at version {v} in folder: {REPO / arduino_dir / 'user/libraries' / n}"
                     for n, v in libs) + "\n"


def _check(tmp_path, monkeypatch, target, text):
    log = tmp_path / "compile.log"
    log.write_text(text, encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["check_build_libs.py", str(log), "--target", target,
                                      "--out", str(tmp_path / "libraries.json")])
    return check_build_libs.main()


def test_check_build_libs_esp32s3(tmp_path, monkeypatch):
    t = bt.load("esp32s3")
    libs = list(bt.pinned_libraries(t).items())
    assert _check(tmp_path, monkeypatch, "esp32s3", _log(t["arduino_dir"], libs)) == 0
    # every_library_used: a pin the compile didn't use is stale.
    assert _check(tmp_path, monkeypatch, "esp32s3", _log(t["arduino_dir"], libs[1:])) == 1
    # A version other than the pin.
    assert _check(tmp_path, monkeypatch, "esp32s3", _log(t["arduino_dir"], [(libs[0][0], "0.0.1")] + libs[1:])) == 1
    # Resolved outside the target's directory (the nRF52840's here).
    assert _check(tmp_path, monkeypatch, "esp32s3", _log(".arduino", libs)) == 1


def test_check_build_libs_nrf52840_needs_core_tinyusb(tmp_path, monkeypatch):
    t = bt.load("nrf52840")
    core_tusb = (f"Using library Adafruit TinyUSB Library at version 3.4.2 in folder: "
                 f"{REPO / '.arduino/data/packages/Seeeduino/hardware/nrf52/1.1.10/libraries/Adafruit_TinyUSB_Arduino'}\n")
    libs = [("ArduinoJson", "7.4.2")]   # not every pin need be used on this target
    assert _check(tmp_path, monkeypatch, "nrf52840", _log(t["arduino_dir"], libs) + core_tusb) == 0
    assert _check(tmp_path, monkeypatch, "nrf52840", _log(t["arduino_dir"], libs)) == 1


def test_matrix_follows_pr_compile():
    all_ = bt.matrix(True)
    assert [m["id"] for m in all_] == bt.ids()
    assert all(set(m) == {"id", "label", "arduino_cli", "output_dir"} for m in all_)
    only = [m["id"] for m in bt.matrix(False)]
    assert only == [i for i in bt.ids() if bt.load(i)["pr_compile"] == "always"]
    assert "nrf52840" in only and "esp32s3" not in only


def test_build_record_cli():
    out = subprocess.run([sys.executable, "tools/build_targets.py", "build-record", "esp32s3",
                          "--arduino-cli", "arduino-cli  Version: 1.3.1", "--version", "b9-dev-12345678"],
                         cwd=REPO, capture_output=True, text=True, check=True).stdout
    rec = json.loads(out)
    assert rec["target"] == "esp32s3" and rec["version"] == "b9-dev-12345678"
    assert rec["toolchain"] == bt.manifest_toolchain(bt.load("esp32s3"), "arduino-cli  Version: 1.3.1")
