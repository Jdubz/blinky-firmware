#!/usr/bin/env python3
"""
firmware_release.py - shared firmware release logic (docs/RELEASE_PROCESS.md).

Used by .github/workflows/release.yml (package), tools/release_gate.py,
tools/release_promote.py and tools/deploy_local.py (download a verified
release), so every path here agrees on what a release is. blinky-server and
blinky_time's scripts/deploy.sh run blinky_time's own copy
(blinky-server/hosttools/firmware_release.py); the release assets and
manifest are the contract between them.

A release is a GitHub Release tagged `b<N>` whose assets are:
  blinky-things-b<N>.hex, blinky-things-b<N>.uf2 (nRF52840), manifest.json,
  blinky-things-b<N>-esp32s3.bin and blinky-things-b<N>-esp32s3.app.bin
  (XIAO ESP32-S3, blinky-firmware#50: the full flash image written at 0x0, and
  the app alone for its first OTA slot at 0x10000; see ESP32-S3 below), and, once
  signed, blinky-things-b<N>.bin + blinky-things-b<N>.otam: the raw
  application image and its Ed25519-signed OTA manifest (tools/ota_manifest.py)
  that the web updater sends to the device. Signing happens ONLY after a
  passing bench gate (sign-release.yml, dispatched by release_promote.py):
  every device accepts a validly signed newer build, so an ungated candidate
  must never carry a signature.
plus, once bench-gated, gate-<device_id>.json. Channels:
  candidate  pre-release `b<N>` (CI-built, not yet gated)
  stable     full release `b<N>` + tag `stable-b<N>`; the latest stable is
             the release GitHub marks "Latest" (rollback = re-mark an older one)
  staging    not a release: the workflow artifact `staging-firmware-<sha>` that
             staging-build.yml builds from every green staging push (version
             b<N>-dev-<sha8>), for test devices only (download_staging)

ESP32-S3 (manifest "platforms" lists "esp32s3", and its "esp32s3" block gives
names, offsets and layout; both files are in "files" with their sha256):
  blinky-things-b<N>-esp32s3.bin      arduino-cli's merged image, 8 MB, flashed at
                                      0x0: bootloader (0x0), partition table (0x8000),
                                      otadata (0xe000, blank: boot ota_0), app (0x10000).
                                      It covers the NVS partition (0x9000, 20 kB:
                                      settings and device config) with 0xFF; a flash
                                      that must keep them skips that range.
  blinky-things-b<N>-esp32s3.app.bin  the app image alone (ota_0 at 0x10000), and the image
                                      signed OTA installs into the S3's other app slot
  blinky-things-b<N>-esp32s3.otam     once signed (with the nRF52840 pair, same gate, same
                                      key): the app image's signed manifest, board 2
                                      (tools/ota_manifest.py, docs/ESP32S3_OTA.md); the
                                      "esp32s3" block names it as "otam"
Only an ESP32-S3 takes these and only an nRF52840 takes the hex/UF2: the
tools here (deploy_local.py, release_gate.py, the web flasher mirror) read the
nRF52840 names only, and blinky-server tells the boards apart by `json info`
"platform" and checks the image bytes.

CLI:
  firmware_release.py package --target nrf52840=DIR [--target esp32s3=DIR] --build N --sha SHA --out DIR [--dev]
  firmware_release.py package --hex H --libraries-json L [--toolchain-json T] ...   (the nRF52840 file by file)
  firmware_release.py check --target ID --dir D --version V   (a target's validators alone)
  firmware_release.py download [--tag bN] [--out DIR]   (default: latest stable)
  firmware_release.py latest-stable
  firmware_release.py mirror --out DIR [--keep N]   (stable releases for the web flasher)
  firmware_release.py sign --tag bN --key-env VAR    (gated release -> signed OTA pair; CI only)
  firmware_release.py verify-signed --tag bN         (signature check, no key needed)
  firmware_release.py is-test-device <device_id>
  firmware_release.py is-test-chip <usb_serial> [--chips FILE]   (box_chips.json -> test device)
  firmware_release.py download-staging --sha SHA [--out DIR]   (staging build, test devices only)

Targets: what each build outputs, the release asset names, and which validators check it
come from its file, tools/targets/<id>.json (tools/build_targets.py). The validators are
the registry VALIDATORS below; the primary target (nrf52840) gives the manifest its
top-level toolchain and libraries, and every other target a block under its id.

Every failure exits non-zero with a message; nothing falls back silently.
"""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import build_targets  # noqa: E402  (tools/targets/<id>.json)
TEST_DEVICES = REPO / "devices" / "test_devices.json"
# The test box's private chip map (blinky_time blinky_server/testing/box_config.py, never in git):
# {USB serial: device id}, "_"-prefixed keys are comments.
BOX_CHIPS = Path.home() / ".config" / "blinky" / "devices" / "box_chips.json"
TAG_RE = re.compile(r"^b(\d+)$")


class ReleaseError(Exception):
    pass


# ---------------------------------------------------------------- helpers ---

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def gh(*args, capture=True):
    """Run the GitHub CLI; raise with its stderr on failure."""
    if not shutil.which("gh"):
        raise ReleaseError("GitHub CLI `gh` not found on PATH (needed for releases)")
    r = subprocess.run(["gh", *args], cwd=REPO, capture_output=capture, text=True)
    if r.returncode != 0:
        raise ReleaseError(f"gh {' '.join(args)} failed: {(r.stderr or '').strip()[:500]}")
    return r.stdout if capture else ""


def storage_versions():
    """SETTINGS_VERSION / DEVICE_VERSION from ConfigStorage.h (fail loud if missing)."""
    text = (REPO / "blinky-things/config/ConfigStorage.h").read_text(encoding="utf-8")
    out = {}
    for key in ("SETTINGS_VERSION", "DEVICE_VERSION"):
        m = re.search(rf"\b{key}\s*=\s*(\d+)", text)
        if not m:
            raise ReleaseError(f"{key} not found in ConfigStorage.h")
        out[key.lower()] = int(m.group(1))
    return out


# ------------------------------------------------------------- clean tree ---

# Generated by every build; scripts/gen_version.sh excludes the same files
# from its "-dirty" check, so a tree this function calls clean builds a
# version without "-dirty".
GENERATED = ("blinky-things/types/Version.h", "blinky-things/BUILD_NUMBER")


def dirty_paths():
    """Paths that would make a local build not match its commit: tracked
    changes anywhere (gen_version.sh's rule) plus untracked files under
    blinky-things/ (they compile into the sketch). Fails if git can't tell."""
    r = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"],
                       cwd=REPO, capture_output=True, text=True)
    if r.returncode != 0:
        raise ReleaseError(f"git status failed: {r.stderr.strip()[:300]}")
    dirty = []
    for line in r.stdout.splitlines():
        status, path = line[:2], line[3:].strip().strip('"')
        if path in GENERATED:
            continue
        if status == "??" and not path.startswith("blinky-things/"):
            continue
        dirty.append(line.strip())
    return dirty


def require_clean_tree(what):
    dirty = dirty_paths()
    if dirty:
        raise ReleaseError(f"{what} needs a clean tree (commit or stash first): " + "; ".join(dirty[:10]))


# ------------------------------------------------------------ test devices ---

def load_test_devices():
    """Device ids allowed to take candidate and --dev builds."""
    if not TEST_DEVICES.exists():
        raise ReleaseError(f"{TEST_DEVICES} missing: no device may take non-stable firmware")
    data = json.loads(TEST_DEVICES.read_text(encoding="utf-8"))
    ids = data.get("test_devices")
    if not isinstance(ids, list) or not all(isinstance(i, str) and i for i in ids):
        raise ReleaseError(f"{TEST_DEVICES}: 'test_devices' must be a list of device ids")
    return set(ids)


def require_test_device(device_id, what):
    if device_id not in load_test_devices():
        raise ReleaseError(f"{what} refused: '{device_id}' is not in {TEST_DEVICES.relative_to(REPO)}. "
                           "Only listed test devices take non-stable firmware.")


def require_test_chip(serial, what, chips_path=None):
    """A chip known only by its USB serial (its FICR DEVICEID, read over SWD by
    scripts/swd_recover.sh): the box's box_chips.json must map it to a listed test device.
    Returns that device id."""
    path = Path(chips_path) if chips_path else BOX_CHIPS
    try:
        chips = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        chips = {}
    except (OSError, ValueError) as e:
        raise ReleaseError(f"{what} refused: {path} unreadable ({e})")
    if not isinstance(chips, dict):
        raise ReleaseError(f"{what} refused: {path} is not an object of USB serial -> device id")
    by_serial = {str(k).upper(): v for k, v in chips.items() if not str(k).startswith("_")}
    device_id = by_serial.get(serial.upper())
    if not isinstance(device_id, str) or not device_id:
        raise ReleaseError(f"{what} refused: chip {serial} is not in {path}, so it can't be shown "
                           "to be a test device. Only listed test devices take non-stable firmware.")
    require_test_device(device_id, what)
    return device_id


# ---------------------------------------------------------------- ESP32-S3 ---

# The esp32s3_image validator's knowledge of the chip and the pinned partition table. The
# build output names and the release asset names come from tools/targets/esp32s3.json.
ESP32S3 = "esp32s3"
ESP_IMAGE_MAGIC = 0xE9
ESP_CHIP_ID_ESP32S3 = 9          # esp_image_header_t.chip_id (ESP-IDF esp_app_format.h)
ESP32S3_FLASH_SIZE = 8 * 1024 * 1024
ESP32S3_PARTITION_TABLE = 0x8000
PARTITION_MAGIC = b"\xAA\x50"
PARTITION_MD5_MAGIC = b"\xEB\xEB"
# The default_8MB table (PartitionScheme in tools/targets/esp32s3.json): (type, subtype) -> (offset, size).
ESP32S3_LAYOUT = {
    "nvs": ((0x01, 0x02), 0x9000, 0x5000),
    "otadata": ((0x01, 0x00), 0xE000, 0x2000),
    "app0": ((0x00, 0x10), 0x10000, 0x330000),
    "app1": ((0x00, 0x11), 0x340000, 0x330000),
}
ESP32S3_APP_OFFSET = ESP32S3_LAYOUT["app0"][1]
ESP32S3_APP_SLOT = ESP32S3_LAYOUT["app0"][2]


def _esp_image_chip(data, what):
    if len(data) < 24 or data[0] != ESP_IMAGE_MAGIC:
        raise ReleaseError(f"{what}: no ESP image header (magic 0x{data[:1].hex() or '--'}, want 0xe9)")
    chip = int.from_bytes(data[12:14], "little")
    if chip != ESP_CHIP_ID_ESP32S3:
        raise ReleaseError(f"{what}: image is for chip id {chip}, not the ESP32-S3 ({ESP_CHIP_ID_ESP32S3})")


def esp32s3_partitions(merged):
    """The partition table at 0x8000 of a full flash image: [(label, type, subtype, offset, size)]."""
    table = merged[ESP32S3_PARTITION_TABLE:ESP32S3_PARTITION_TABLE + 0xC00]
    out = []
    for i in range(0, len(table), 32):
        e = table[i:i + 32]
        if e[:2] == PARTITION_MAGIC:
            label = e[12:28].split(b"\0", 1)[0].decode("ascii", "replace")
            out.append((label, e[2], e[3], int.from_bytes(e[4:8], "little"), int.from_bytes(e[8:12], "little")))
        elif e[:2] in (PARTITION_MD5_MAGIC, b"\xFF\xFF"):
            break
        else:
            raise ReleaseError(f"partition table: bad entry magic {e[:2].hex()} at 0x{ESP32S3_PARTITION_TABLE + i:x}")
    if not out:
        raise ReleaseError("full flash image has no partition table at 0x8000")
    return out


def validate_esp32s3(merged, app, version):
    """Refuse an ESP32-S3 image pair that isn't what the manifest will say it is.

    merged: the full flash image (written at 0x0); app: the app image alone. Checks the
    bootloader and app headers are ESP32-S3 images, the partition table is the pinned
    default_8MB layout (NVS where blinky-server keeps it, both OTA slots), the app fits its
    slot and sits at 0x10000 in the full image, and the app carries `version` (the string
    `json info` reports), so the manifest can't describe some other build.
    """
    if len(merged) != ESP32S3_FLASH_SIZE:
        raise ReleaseError(f"full flash image is {len(merged)} bytes, want {ESP32S3_FLASH_SIZE} (8 MB)")
    _esp_image_chip(merged, "bootloader at 0x0")
    _esp_image_chip(app, "app image")
    parts = {(t, st): (label, off, size) for label, t, st, off, size in esp32s3_partitions(merged)}
    for name, (key, off, size) in ESP32S3_LAYOUT.items():
        got = parts.get(key)
        if got is None or got[1:] != (off, size):
            raise ReleaseError(f"partition table: {name} is {got}, want offset 0x{off:x} size 0x{size:x} "
                               "(the pinned default_8MB layout)")
    if len(app) > ESP32S3_APP_SLOT:
        raise ReleaseError(f"app image is {len(app)} bytes, larger than its 0x{ESP32S3_APP_SLOT:x} slot")
    if merged[ESP32S3_APP_OFFSET:ESP32S3_APP_OFFSET + len(app)] != app:
        raise ReleaseError("the full flash image does not hold the app image at 0x10000")
    if version.encode("ascii") not in app:
        raise ReleaseError(f"app image does not carry version {version!r}")


# -------------------------------------------------------------- validators ---
#
# Each target file (tools/targets/<id>.json) names its validators. A validator gets the
# target's files by key (its "outputs", plus whatever an earlier validator derived), checks
# them, and returns the files it derives (the UF2 from the hex). It may also describe the
# target's block in the manifest, given the release asset name of each file key: a target
# other than the primary (nrf52840) gets a block under its id, as the ESP32-S3 always has.

def _validate_nrf52840_hex(files, version, work):
    """The hex through the deploy paths' validators (tools/uf2_upload.py), strict: the hex
    safety check must actually run (uf2_upload.validate_hex skips it with a warning when
    pre_upload_check can't be imported). Derives the UF2, validated too."""
    sys.path.insert(0, str(REPO / "tools"))
    import pre_upload_check  # noqa: F401  (must import: no skipped safety check)
    import uf2_upload

    if not uf2_upload.validate_hex(Path(files["hex"])):
        raise ReleaseError("hex failed safety validation")
    uf2 = uf2_upload.convert_to_uf2(Path(files["hex"]), Path(work))
    if not uf2_upload.validate_uf2(uf2):
        raise ReleaseError("UF2 failed safety validation")
    return {"uf2": Path(uf2)}


def _validate_esp32s3_image(files, version, work):
    validate_esp32s3(Path(files["merged"]).read_bytes(), Path(files["app"]).read_bytes(), version)
    return {}


def _esp32s3_block(names):
    nvs = ESP32S3_LAYOUT["nvs"]
    return {
        "image": names["merged"],          # full flash image, written at image_offset
        "image_offset": 0,
        "app": names["app"],               # the app alone, for ota_0 at app_offset
        "app_offset": ESP32S3_APP_OFFSET,
        "chip": ESP32S3,
        "flash_size": ESP32S3_FLASH_SIZE,
        "partitions": "default_8MB",
        "nvs": {"offset": nvs[1], "size": nvs[2]},  # settings + device config live here
    }


# name -> (check(files, version, workdir) -> derived files, manifest block(names) or None)
VALIDATORS = {
    "nrf52840_hex": (_validate_nrf52840_hex, None),
    "esp32s3_image": (_validate_esp32s3_image, _esp32s3_block),
}


def _target(target_id):
    try:
        return build_targets.load(target_id)
    except build_targets.TargetError as e:
        raise ReleaseError(str(e)) from None


def output_files(target, build_dir):
    """The target's build outputs ("outputs" in its file) in build_dir, which must exist."""
    files = {k: Path(build_dir) / name for k, name in target["outputs"].items()}
    for p in files.values():
        if not p.exists():
            raise ReleaseError(f"{target['label']} build output missing: {p}")
    return files


def check_target(target, files, version, work):
    """Run the target's validators. Returns (every file by key, manifest block or None)."""
    files = dict(files)
    block = None
    for name in target["validators"]:
        if name not in VALIDATORS:
            raise ReleaseError(f"{target['id']}: unknown validator {name!r} (known: {', '.join(VALIDATORS)})")
        check, describe = VALIDATORS[name]
        files.update(check(files, version, work))
        if describe is not None:
            block = describe
    return files, block


def artifact_names(target, build):
    """{file key: release asset name} for build N ("artifacts" in the target's file)."""
    return {a["from"]: a["name"].replace("{N}", str(build)) for a in target["artifacts"]}


def read_build_record(target, build_dir, version):
    """build.json, written by scripts/build.sh next to the outputs: the target, the version the
    compile stamped (it must be the manifest's) and the toolchain the manifest records."""
    p = Path(build_dir) / "build.json"
    if not p.exists():
        raise ReleaseError(f"{p} missing: not a scripts/build.sh output")
    rec = json.loads(p.read_text(encoding="utf-8"))
    if rec.get("target") != target["id"]:
        raise ReleaseError(f"{p}: built for {rec.get('target')!r}, not {target['id']!r}")
    if rec.get("version") != version:
        raise ReleaseError(f"{p}: the firmware was stamped {rec.get('version')!r}, "
                           f"but this package is {version!r}")
    if not isinstance(rec.get("toolchain"), dict):
        raise ReleaseError(f"{p}: no toolchain")
    return rec


# ---------------------------------------------------------------- package ---

def release_pubkey_from_firmware():
    """The release public key the firmware trusts (blinky-things/ota/OtaKeys.h)."""
    text = (REPO / "blinky-things/ota/OtaKeys.h").read_text(encoding="utf-8")
    m = re.search(r"#else\s*\n// ([0-9a-f]{64})\n", text)
    if not m:
        raise ReleaseError("release public key not found in blinky-things/ota/OtaKeys.h")
    return m.group(1)


def package_version(build, sha, dev):
    """``dev``: a ``scripts/build.sh --dev`` build (the staging build, CI on every push to
    staging): version ``b<N>-dev-<sha8>``, as gen_version.sh stamps it. Test devices only."""
    return f"b{build}-dev-{sha[:8]}" if dev else f"b{build}-{sha[:8]}"


def package(builds, build, sha, out_dir, dev=False):
    """Validate each target's build and write the release assets + manifest into out_dir.

    ``builds``: {target id: {"files": {key: path}, "toolchain": dict, "libraries": list}}, the
    files keyed as the target's "outputs". The primary target (nrf52840) is required: its
    toolchain and libraries are the manifest's top-level ones, and every other target gets a
    block under its id (its validator's description, then toolchain and libraries). Targets,
    their files and platforms are listed in tools/targets order, primary first, so the manifest
    and asset names are exactly what blinky_time's server and flasher read.

    A candidate is NOT signed for OTA here: see sign_release().
    """
    if build_targets.PRIMARY not in builds:
        raise ReleaseError(f"no {build_targets.PRIMARY} build: the manifest's primary target is required")
    unknown = sorted(set(builds) - set(build_targets.ids()))
    if unknown:
        raise ReleaseError(f"unknown targets {unknown}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    version = package_version(build, sha, dev)

    files, platforms, blocks = [], [], {}
    with tempfile.TemporaryDirectory() as tmp:
        for tid in [i for i in build_targets.ids() if i in builds]:
            target, b = _target(tid), builds[tid]
            work = Path(tmp) / tid
            work.mkdir()
            have, describe = check_target(target, b["files"], version, work)
            names = artifact_names(target, build)
            for key, name in names.items():
                if key not in have:
                    raise ReleaseError(f"{tid}: artifact {name} comes from {key!r}, which nothing produced")
                dst = out_dir / name
                shutil.copyfile(have[key], dst)
                files.append(dst)
            platforms.append(tid)
            if tid != build_targets.PRIMARY:
                blocks[tid] = {**(describe(names) if describe else {}),
                               "toolchain": b["toolchain"], "libraries": b["libraries"]}

    primary = builds[build_targets.PRIMARY]
    manifest = {
        "build": int(build),
        "version": version,
        "channel": "dev" if dev else "release",
        "git_sha": sha,
        "files": {p.name: sha256(p) for p in files},
        "platforms": platforms,
        "toolchain": primary["toolchain"],
        # Libraries the compile actually resolved (tools/check_build_libs.py, #252).
        "libraries": primary["libraries"],
        **storage_versions(),
        **blocks,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def build_from_dir(target_id, build_dir, version):
    """A target's entry for package(): scripts/build.sh's output directory (the outputs,
    libraries.json and build.json)."""
    target = _target(target_id)
    rec = read_build_record(target, build_dir, version)
    libs = json.loads((Path(build_dir) / "libraries.json").read_text(encoding="utf-8"))
    return {"files": output_files(target, build_dir), "toolchain": rec["toolchain"], "libraries": libs}


# --------------------------------------------------------------- download ---

STAGING_WORKFLOW = ".github/workflows/staging-build.yml"
STAGING_BRANCH = "staging"
SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def download_staging(sha, out_dir):
    """Download and verify the staging build of commit ``sha`` (staging-build.yml).

    Refuses unless: the artifact came from a successful staging-build.yml run in
    this repository; its manifest is a dev-channel build of exactly ``sha`` with
    the version gen_version.sh stamps; every listed file matches its sha256; and
    ``sha`` is on the staging branch.
    """
    if not SHA_RE.match(sha or ""):
        raise ReleaseError(f"not a full commit sha: {sha!r}")
    slug = repo_slug()
    name = f"staging-firmware-{sha}"
    arts = json.loads(gh("api", f"repos/{slug}/actions/artifacts?name={name}&per_page=20"))
    live = [a for a in arts.get("artifacts", []) if not a.get("expired")]
    if not live:
        raise ReleaseError(f"no staging build for {sha[:12]} (artifact {name}): "
                           "has staging-build.yml run for it?")
    art = max(live, key=lambda a: a["created_at"])
    run_id = (art.get("workflow_run") or {}).get("id")
    run = json.loads(gh("api", f"repos/{slug}/actions/runs/{run_id}"))
    if run.get("path") != STAGING_WORKFLOW or run.get("event") != "workflow_run":
        raise ReleaseError(f"{name} was not built by {STAGING_WORKFLOW} (run {run_id}: "
                           f"{run.get('path')}, {run.get('event')})")
    if (run.get("repository") or {}).get("full_name") != slug:
        raise ReleaseError(f"{name}: run {run_id} is from another repository")
    if run.get("conclusion") != "success":
        raise ReleaseError(f"{name}: build run {run_id} concluded {run.get('conclusion')}")
    cmp = json.loads(gh("api", f"repos/{slug}/compare/{sha}...{STAGING_BRANCH}"))
    if cmp.get("status") not in ("identical", "ahead"):
        raise ReleaseError(f"{sha[:12]} is not on {STAGING_BRANCH} ({cmp.get('status')})")

    # Its own subdirectory, emptied first: nothing else under out_dir is touched.
    out_dir = Path(out_dir) / sha
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    gh("run", "download", str(run_id), "--name", name, "--dir", str(out_dir))
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    n = manifest.get("build")
    want = f"b{n}-dev-{sha[:8]}"
    if manifest.get("channel") != "dev" or manifest.get("git_sha") != sha or manifest.get("version") != want:
        raise ReleaseError(f"{name}: manifest is not the dev build of {sha[:12]} "
                           f"(channel {manifest.get('channel')}, sha {manifest.get('git_sha')}, "
                           f"version {manifest.get('version')}, want {want})")
    files = manifest.get("files") or {}
    required = [f"blinky-things-b{n}.hex", f"blinky-things-b{n}.uf2"]
    for fname in required:
        p = out_dir / fname
        if fname not in files:
            raise ReleaseError(f"{name}: manifest has no sha256 for {fname} - refusing to use it")
        if not p.exists():
            raise ReleaseError(f"{name}: {fname} missing")
        if sha256(p) != files[fname]:
            raise ReleaseError(f"{name}: {fname} sha256 mismatch - refusing to use it")
    return {
        "tag": f"staging-{sha[:8]}",
        "sha": sha,
        "run_id": run_id,
        "hex": out_dir / required[0],
        "uf2": out_dir / required[1],
        "manifest": manifest,
        "stable": False,
        "channel": "dev",
    }


def list_releases():
    rows = json.loads(gh("release", "list", "--limit", "200",
                         "--json", "tagName,isPrerelease,isLatest,isDraft"))
    return [r for r in rows if TAG_RE.match(r["tagName"]) and not r["isDraft"]]


def repo_slug():
    return json.loads(gh("repo", "view", "--json", "nameWithOwner"))["nameWithOwner"]


def tag_exists(tag):
    """True if refs/tags/<tag> exists on GitHub. Only a 404 means "no"."""
    if not shutil.which("gh"):
        raise ReleaseError("GitHub CLI `gh` not found on PATH (needed for releases)")
    r = subprocess.run(["gh", "api", f"repos/{repo_slug()}/git/ref/tags/{tag}"],
                       cwd=REPO, capture_output=True, text=True)
    if r.returncode == 0:
        return True
    if "404" in (r.stderr or "") or "Not Found" in (r.stderr or ""):
        return False
    raise ReleaseError(f"could not check tag {tag}: {(r.stderr or '').strip()[:300]}")


def release_info(tag):
    return json.loads(gh("release", "view", tag, "--json", "tagName,isPrerelease,isDraft,assets,url"))


def is_stable(tag):
    """Stable = published (not draft), not a pre-release, AND promoted (tag
    stable-b<N> exists). A full release without the promotion marker is not
    stable: release_promote.py is the only way to make one."""
    info = release_info(tag)
    return (not info["isDraft"] and not info["isPrerelease"]
            and tag_exists(f"stable-{tag}"))


def latest_stable_tag():
    latest = [r for r in list_releases() if r["isLatest"]]
    if not latest or not is_stable(latest[0]["tagName"]):
        raise ReleaseError("no stable release yet (the Latest release must be promoted, with tag "
                           "stable-b<N>). Cut a candidate, gate it, and promote it: "
                           "docs/RELEASE_PROCESS.md")
    return latest[0]["tagName"]


def esp32s3_otam_name(build):
    return f"blinky-things-b{build}-esp32s3.otam"


def download(tag, out_dir, esp32s3_ota=False):
    """Download a release's manifest and every file it lists, verifying each.

    hex and uf2 are required. bin + otam (signed OTA) exist from the first
    signed release on; when present, both must be listed and verified.
    ``esp32s3_ota``: also the ESP32-S3 app image and, once signed, its .otam
    (a release whose manifest lists the esp32s3 platform), verified the same way.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m = TAG_RE.match(tag)
    if not m:
        raise ReleaseError(f"not a release tag: {tag!r} (expected b<N>)")
    n = m.group(1)
    required = [f"blinky-things-b{n}.hex", f"blinky-things-b{n}.uf2"]
    ota_names = [f"blinky-things-b{n}.bin", f"blinky-things-b{n}.otam"]
    # Replace only this release's own assets; never touch anything else in out_dir.
    for name in ["manifest.json", *required, *ota_names]:
        (out_dir / name).unlink(missing_ok=True)
    gh("release", "download", tag, "--dir", str(out_dir), "--pattern", "manifest.json")
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("build") != int(n):
        raise ReleaseError(f"{tag}: manifest build {manifest.get('build')} != {n}")
    files = manifest.get("files") or {}
    listed_ota = [name for name in ota_names if name in files]
    if listed_ota and len(listed_ota) != len(ota_names):
        raise ReleaseError(f"{tag}: manifest lists {listed_ota} but not both OTA files")
    names = required + listed_ota
    s3_names = []
    if esp32s3_ota and ESP32S3 in (manifest.get("platforms") or []):
        s3_names = [manifest[ESP32S3]["app"]]
        if esp32s3_otam_name(n) in files:
            s3_names.append(esp32s3_otam_name(n))
        for name in s3_names:
            (out_dir / name).unlink(missing_ok=True)
        names += s3_names
    gh("release", "download", tag, "--dir", str(out_dir),
       *[a for name in names for a in ("--pattern", name)])
    for name in names:
        p = out_dir / name
        if name not in files:
            raise ReleaseError(f"{tag}: manifest has no sha256 for {name} - refusing to use it")
        if not p.exists():
            raise ReleaseError(f"{tag}: asset {name} missing")
        if sha256(p) != files[name]:
            raise ReleaseError(f"{tag}: {name} sha256 mismatch - refusing to use it")
    return {
        "tag": tag,
        "hex": out_dir / f"blinky-things-b{n}.hex",
        "uf2": out_dir / f"blinky-things-b{n}.uf2",
        "bin": out_dir / ota_names[0] if listed_ota else None,
        "otam": out_dir / ota_names[1] if listed_ota else None,
        "esp32s3_app": out_dir / s3_names[0] if s3_names else None,
        "esp32s3_otam": out_dir / s3_names[1] if len(s3_names) > 1 else None,
        "manifest": manifest,
        "stable": is_stable(tag),
    }


# ------------------------------------------------------------- gate + sign ---

def gate_records(tag, manifest):
    """Names of the passing gate-<device>.json records for exactly this version."""
    info = release_info(tag)
    names = [a["name"] for a in info["assets"] if a["name"].startswith("gate-") and a["name"].endswith(".json")]
    if not names:
        raise ReleaseError(f"{tag} has no gate record: run tools/release_gate.py {tag} on a test device first")
    tmp = Path(tempfile.mkdtemp(prefix="blinky-gate-"))
    records = []
    for n in names:
        gh("release", "download", tag, "--dir", str(tmp), "--pattern", n)
        rec = json.loads((tmp / n).read_text(encoding="utf-8"))
        if rec.get("version") != manifest["version"]:
            raise ReleaseError(f"{n}: gated version {rec.get('version')} != release {manifest['version']}")
        records.append((n, rec))
    passing = [n for n, r in records if r.get("passed") is True]
    if not passing:
        raise ReleaseError(f"{tag}: no passing gate record ({', '.join(names)} all failed)")
    return passing


def verify_signed(tag, out_dir=None):
    """The release's OTA pair, checked against the key the firmware trusts, and the ESP32-S3's
    when the release builds the S3 (signing writes both). No secret needed."""
    import ota_manifest
    rel = download(tag, out_dir or Path(tempfile.mkdtemp(prefix="blinky-verify-")), esp32s3_ota=True)
    if not rel["bin"]:
        raise ReleaseError(f"{tag} is not signed for OTA (no .bin/.otam)")
    if rel["esp32s3_app"] and not rel["esp32s3_otam"]:
        raise ReleaseError(f"{tag} builds the ESP32-S3 but its app is not signed for OTA "
                           f"(no {esp32s3_otam_name(rel['manifest']['build'])}): sign it again")
    pubkey = bytes.fromhex(release_pubkey_from_firmware())
    build = rel["manifest"]["build"]
    try:
        f = ota_manifest.verify(rel["otam"].read_bytes(), pubkey, rel["bin"].read_bytes())
        if rel["esp32s3_otam"]:
            s3 = ota_manifest.verify(rel["esp32s3_otam"].read_bytes(), pubkey, rel["esp32s3_app"].read_bytes(),
                                     board=ota_manifest.BOARD_XIAO_ESP32S3_SENSE)
            if s3["build"] != build:
                raise ReleaseError(f"{tag}: ESP32-S3 signed build {s3['build']} != release build {build}")
    except ota_manifest.OtaError as e:
        raise ReleaseError(f"{tag}: OTA signature check failed: {e}")
    if f["build"] != build:
        raise ReleaseError(f"{tag}: signed build {f['build']} != release build {build}")
    return f


def sign_release(tag, key_env):
    """Sign a GATED release for OTA and attach the pair (CI: sign-release.yml).

    Refuses without a passing gate record for exactly this version: every
    device accepts a validly signed newer build, so signing is what makes a
    build installable everywhere. Signs the nRF52840 image (bin + otam) and,
    when the release builds the ESP32-S3, its app image (-esp32s3.otam), with
    the same key under the same gate. Idempotent: what is already correctly
    signed is left as is, and only a missing half is signed.
    """
    import ota_manifest
    sys.path.insert(0, str(REPO / "tools"))
    work = Path(tempfile.mkdtemp(prefix="blinky-sign-"))
    rel = download(tag, work, esp32s3_ota=True)
    manifest = rel["manifest"]
    passing = gate_records(tag, manifest)
    sign_nrf = not rel["bin"]
    sign_s3 = bool(rel["esp32s3_app"]) and not rel["esp32s3_otam"]
    if not sign_nrf and not sign_s3:
        f = verify_signed(tag)
        print(f"{tag} is already signed (build {f['build']}); nothing to do")
        return manifest
    n = manifest["build"]
    uploads = []
    try:
        key = ota_manifest.load_key(key_env=key_env)
        trusted = release_pubkey_from_firmware()
        if ota_manifest.public_hex(key) != trusted:
            raise ReleaseError(f"signing key {ota_manifest.public_hex(key)[:16]}... is not the release key the "
                               f"firmware trusts ({trusted[:16]}..., blinky-things/ota/OtaKeys.h)")
        if sign_nrf:
            start, image = ota_manifest.hex_to_image(rel["hex"].read_text(encoding="ascii"))
            if start != ota_manifest.APP_LOAD_ADDR:
                raise ReleaseError(f"hex starts at 0x{start:X}, expected 0x{ota_manifest.APP_LOAD_ADDR:X}")
            otam = ota_manifest.sign(ota_manifest.unsigned_manifest(image, int(n)), key)
            ota_manifest.verify(otam, bytes.fromhex(trusted), image)
            bin_out = work / f"blinky-things-b{n}.bin"
            otam_out = work / f"blinky-things-b{n}.otam"
            bin_out.write_bytes(image)
            otam_out.write_bytes(otam)
            uploads += [bin_out, otam_out]
        if sign_s3:
            # The app image is already a release asset (its sha256 checked by download()):
            # only its manifest is new.
            s3_otam = ota_manifest.sign_esp32s3_app(rel["esp32s3_app"].read_bytes(), int(n), key)
            s3_out = work / esp32s3_otam_name(n)
            s3_out.write_bytes(s3_otam)
            uploads.append(s3_out)
            manifest[ESP32S3]["otam"] = s3_out.name
    except ota_manifest.OtaError as e:
        raise ReleaseError(f"OTA signing failed: {e}")
    for p in uploads:
        manifest["files"][p.name] = sha256(p)
    manifest["ota_pubkey"] = trusted
    manifest["ota_signed_after_gate"] = passing
    (work / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    gh("release", "upload", tag, *[str(p) for p in uploads], str(work / "manifest.json"), "--clobber")
    f = verify_signed(tag)
    print(f"signed {tag}: build {f['build']}, {', '.join(p.name for p in uploads)}, gate {', '.join(passing)}")
    return manifest


# ----------------------------------------------------------------- mirror ---

MIRROR_INDEX_SCHEMA = 1


def mirror_entry(tag, manifest, published_at, url):
    """One index.json entry. Paths are relative to the index (the web flasher
    resolves them against the index URL) and every file carries the sha256 the
    release manifest gave it, so the browser re-verifies what it downloads."""
    n = TAG_RE.match(tag).group(1)
    files = manifest["files"]
    entry = {
        "tag": tag,
        "build": manifest["build"],
        "version": manifest["version"],
        "git_sha": manifest["git_sha"],
        "settings_version": manifest["settings_version"],
        "device_version": manifest["device_version"],
        "published_at": published_at,
        "url": url,
        "files": {},
    }
    for kind in ("hex", "uf2", "bin", "otam"):
        name = f"blinky-things-b{n}.{kind}"
        if kind in ("bin", "otam") and name not in files:
            continue  # released before signed OTA: not installable from the web updater
        entry["files"][kind] = {"path": f"{tag}/{name}", "sha256": files[name]}
    return entry


def mirror(out_dir, keep):
    """Download the newest `keep` stable releases into out_dir/<tag>/ and write
    out_dir/index.json for the web flasher (blinky-console #firmware).

    Only stable releases are mirrored: the web flasher installs firmware on
    devices nobody bench-gated, which is exactly what stable is for. "No
    stable release yet" is written as latest=null, which the flasher shows as
    a refusal; any other failure (download, sha256) aborts the mirror.
    """
    if keep < 1:
        raise ReleaseError(f"--keep must be >= 1, got {keep}")
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)  # never serve a release that is no longer stable
    out_dir.mkdir(parents=True)
    rows = json.loads(gh("release", "list", "--limit", "200",
                         "--json", "tagName,isPrerelease,isLatest,isDraft,publishedAt"))
    rows = [r for r in rows if TAG_RE.match(r["tagName"]) and not r["isDraft"] and not r["isPrerelease"]]
    rows.sort(key=lambda r: int(TAG_RE.match(r["tagName"]).group(1)), reverse=True)
    stable = [r for r in rows if tag_exists(f"stable-{r['tagName']}")]
    latest = [r["tagName"] for r in stable if r["isLatest"]]

    releases = []
    for r in stable[:keep]:
        tag = r["tagName"]
        got = download(tag, out_dir / tag)
        # download() leaves only this release's three assets in the directory.
        releases.append(mirror_entry(tag, got["manifest"], r["publishedAt"], release_info(tag)["url"]))
    if latest and latest[0] not in [e["tag"] for e in releases]:
        raise ReleaseError(f"latest stable {latest[0]} is older than the newest {keep} stable "
                           "releases; raise --keep so the flasher's default is mirrored")
    index = {
        "schema": MIRROR_INDEX_SCHEMA,
        "latest": latest[0] if latest else None,
        "releases": releases,
    }
    (out_dir / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    return index


# -------------------------------------------------------------------- cli ---

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("package")
    p.add_argument("--target", action="append", default=[], metavar="ID=DIR",
                   help="a target's scripts/build.sh output directory (outputs, libraries.json, "
                        "build.json); repeat for each target (tools/targets/<id>.json)")
    p.add_argument("--hex", help="the nRF52840 hex, file by file (with --libraries-json, "
                                 "--toolchain-json) instead of --target nrf52840=DIR")
    p.add_argument("--build", required=True, type=int)
    p.add_argument("--sha", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--toolchain-json", default="{}", help="with --hex: the toolchain versions as JSON")
    p.add_argument("--libraries-json",
                   help="with --hex: libraries.json written by scripts/build.sh (resolved library set)")
    p.add_argument("--dev", action="store_true",
                   help="scripts/build.sh --dev builds: version b<N>-dev-<sha8> (staging, test devices only)")
    ck = sub.add_parser("check", help="a target's validators on its build output, nothing written")
    ck.add_argument("--target", required=True, help="tools/targets/<id>.json")
    ck.add_argument("--dir", required=True, help="the target's scripts/build.sh output directory")
    ck.add_argument("--version", required=True, help="the version the image must carry (json info)")
    ce = sub.add_parser("check-esp32s3", help="= check --target esp32s3")
    ce.add_argument("--dir", required=True, help="ESP32-S3 build output (scripts/build.sh --target esp32s3)")
    ce.add_argument("--version", required=True, help="the version the image must carry (json info)")
    d = sub.add_parser("download")
    d.add_argument("--tag", help="b<N> (default: latest stable)")
    d.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "blinky-release"))
    ds = sub.add_parser("download-staging")
    ds.add_argument("--sha", required=True, help="the staging commit (full sha)")
    ds.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "blinky-staging"))
    sub.add_parser("latest-stable")
    sg = sub.add_parser("sign")
    sg.add_argument("--tag", required=True)
    sg.add_argument("--key-env", required=True, help="env var holding the Ed25519 release signing key (PEM)")
    vs = sub.add_parser("verify-signed")
    vs.add_argument("--tag", required=True)
    mi = sub.add_parser("mirror")
    mi.add_argument("--out", required=True, help="directory to (re)create; served as /firmware/")
    mi.add_argument("--keep", type=int, default=5, help="newest stable releases to mirror")
    t = sub.add_parser("is-test-device")
    t.add_argument("device_id")
    tc = sub.add_parser("is-test-chip")
    tc.add_argument("serial", help="the chip's USB serial (FICR DEVICEID1 then DEVICEID0, hex)")
    tc.add_argument("--chips", help=f"the serial -> device id map (default {BOX_CHIPS})")
    sub.add_parser("check-clean")
    args = ap.parse_args()
    try:
        if args.cmd == "package":
            version = package_version(args.build, args.sha, args.dev)
            builds = {}
            for spec in args.target:
                tid, sep, d = spec.partition("=")
                if not sep or not d or tid in builds:
                    raise ReleaseError(f"--target {spec!r}: want ID=DIR, once per target")
                builds[tid] = build_from_dir(tid, d, version)
            if args.hex:
                # The primary's files one by one (blinky_time's build service and
                # scripts/firmware_fingerprint.sh use this form; keep it working).
                primary = _target(build_targets.PRIMARY)
                if build_targets.PRIMARY in builds or list(primary["outputs"]) != ["hex"] \
                        or not args.libraries_json:
                    raise ReleaseError("--hex: the nRF52840 once, with --libraries-json")
                builds[build_targets.PRIMARY] = {
                    "files": {"hex": Path(args.hex)},
                    "toolchain": json.loads(args.toolchain_json),
                    "libraries": json.loads(Path(args.libraries_json).read_text(encoding="utf-8"))}
            m = package(builds, args.build, args.sha, args.out, dev=args.dev)
            print(json.dumps(m, indent=2))
        elif args.cmd in ("check", "check-esp32s3"):
            target = _target(args.target if args.cmd == "check" else ESP32S3)
            with tempfile.TemporaryDirectory() as tmp:
                check_target(target, output_files(target, args.dir), args.version, tmp)
            print(f"OK: {target['label']} build in {args.dir} (version {args.version})")
        elif args.cmd == "download":
            r = download(args.tag or latest_stable_tag(), args.out)
            print(json.dumps({"tag": r["tag"], "stable": r["stable"], "hex": str(r["hex"]),
                              "uf2": str(r["uf2"]), "version": r["manifest"]["version"]}))
        elif args.cmd == "download-staging":
            r = download_staging(args.sha, args.out)
            print(json.dumps({"tag": r["tag"], "stable": False, "channel": "dev", "sha": r["sha"],
                              "run_id": r["run_id"], "hex": str(r["hex"]), "uf2": str(r["uf2"]),
                              "version": r["manifest"]["version"]}))
        elif args.cmd == "latest-stable":
            print(latest_stable_tag())
        elif args.cmd == "sign":
            if not TAG_RE.match(args.tag):
                raise ReleaseError(f"not a release tag: {args.tag!r}")
            sign_release(args.tag, args.key_env)
        elif args.cmd == "verify-signed":
            f = verify_signed(args.tag)
            print(f"OK: {args.tag} signed, build {f['build']}, {f['size']} bytes")
        elif args.cmd == "mirror":
            index = mirror(args.out, args.keep)
            if index["latest"] is None:
                print("WARNING: no stable release yet; the web flasher will refuse to flash",
                      file=sys.stderr)
            print(json.dumps({"latest": index["latest"],
                              "mirrored": [e["tag"] for e in index["releases"]]}))
        elif args.cmd == "is-test-device":
            require_test_device(args.device_id, "check")
            print("yes")
        elif args.cmd == "is-test-chip":
            print(require_test_chip(args.serial, "non-stable firmware", args.chips))
        elif args.cmd == "check-clean":
            require_clean_tree("--dev build")
            print("clean")
    except ReleaseError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
