#!/usr/bin/env python3
"""
build_targets.py - the firmware build targets, tools/targets/<id>.json (docs/ESP32_REFACTOR_PLAN.md,
"Build target definition").

One file per target holds everything a build of it needs: the pinned arduino-cli, board
index, core, FQBN and board options, libraries, setup steps (TFLite, core patches), build
properties and defines, where the build writes, and what it outputs and ships. Every
script reads the targets through this module, so nothing else hard-codes a target:

  scripts/arduino_env.sh, setup_toolchain.sh, build.sh   `env <id>` (shell assignments)
  tools/check_build_libs.py                               load()

Commands:
  build_targets.py list                 the target ids, nrf52840 first
  build_targets.py env <id>             shell assignments for scripts/arduino_env.sh
  build_targets.py libraries <id>       the pinned libraries, one per line
  build_targets.py manifest-toolchain <id> --arduino-cli LINE
                                        the toolchain block a release manifest records
  build_targets.py build-record <id> --arduino-cli LINE --version V
                                        build.json, which scripts/build.sh writes next to its
                                        outputs: target, stamped version, manifest toolchain
  build_targets.py matrix [--firmware-changed true|false]
                                        the CI build matrix (.github/workflows/firmware-build.yml)
  build_targets.py sync [--check]       write (or check) the generated tools/firmware_toolchain.json
  build_targets.py check                validate every target file and the generated copy

tools/firmware_toolchain.json is a generated copy of the nRF52840 pins (core, libraries,
fqbn, board_index_url, arduino_cli): blinky_time's build service reads it as the toolchain a
commit asks for (build-service/blinky_build/toolchain.py). Change tools/targets/nrf52840.json
and run `build_targets.py sync`; CI fails when the two differ.

Every failure exits non-zero with a message; nothing falls back silently.
"""

import json
import re
import shlex
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TARGETS_DIR = REPO / "tools" / "targets"
# The fleet's target: listed first, and the one tools/firmware_toolchain.json mirrors.
PRIMARY = "nrf52840"
LEGACY_PIN = REPO / "tools" / "firmware_toolchain.json"
LEGACY_KEYS = ("board_index_url", "core", "libraries", "fqbn", "arduino_cli")
LEGACY_COMMENT = ("GENERATED from tools/targets/nrf52840.json by `python3 tools/build_targets.py sync`: "
                  "edit that file, not this one. Kept for blinky_time's build service, which reads "
                  "this file as the toolchain pin a commit asks for.")

SETUP_STEPS = ("tflite", "core_patches")
UPLOADS = ("uf2", "none")
PR_COMPILE = ("always", "firmware_change")
ID_RE = re.compile(r"^[a-z0-9]+$")
LIB_RE = re.compile(r"^[^@\s][^@]*@[0-9][0-9A-Za-z.+-]*$")
OPT_RE = re.compile(r"^[A-Za-z0-9_]+$")
DEFINE_RE = re.compile(r"^[A-Z_][A-Z0-9_]*$")
DEFINE_VALUE_RE = re.compile(r"^[A-Za-z0-9_.]+$")

# key -> type; every key is required.
SCHEMA = {
    "id": str, "label": str, "platform_macro": str,
    "arduino_dir": str, "arduino_cli": str, "board_index_url": str, "core": str,
    "fqbn": str, "board_options": dict,
    "libraries": list, "extra_libraries": list, "every_library_used": bool,
    "setup_steps": list, "build_properties": list, "defines": dict,
    "output_dir": str, "fingerprint_dir": str,
    "outputs": dict, "artifacts": list, "validators": list, "fingerprint": list,
    "upload": str, "signed_ota": bool, "pr_compile": str,
}


class TargetError(Exception):
    pass


def _validate(t, path):
    where = path.name
    for key, typ in SCHEMA.items():
        if key not in t:
            raise TargetError(f"{where}: missing key {key!r}")
        if not isinstance(t[key], typ):
            raise TargetError(f"{where}: {key!r} must be a {typ.__name__}")
    unknown = sorted(k for k in t if k not in SCHEMA and not k.startswith("_"))
    if unknown:
        raise TargetError(f"{where}: unknown keys {unknown}")
    if t["id"] != path.stem or not ID_RE.match(t["id"]):
        raise TargetError(f"{where}: id {t['id']!r} must be the file name ({path.stem})")
    if not re.match(r"^[^:\s]+:[^:\s]+@\S+$", t["core"]):
        raise TargetError(f"{where}: core {t['core']!r} is not <packager>:<arch>@<version>")
    if len(t["fqbn"].split(":")) != 3:
        raise TargetError(f"{where}: fqbn {t['fqbn']!r} must be <packager>:<arch>:<board> "
                          "(options go in board_options)")
    for k, v in t["board_options"].items():
        if not (OPT_RE.match(k) and isinstance(v, str) and OPT_RE.match(v)):
            raise TargetError(f"{where}: bad board option {k!r}={v!r}")
    for spec in t["libraries"]:
        if not isinstance(spec, str) or not LIB_RE.match(spec):
            raise TargetError(f"{where}: library {spec!r} is not <name>@<version>")
    for step in t["setup_steps"]:
        if step not in SETUP_STEPS:
            raise TargetError(f"{where}: unknown setup step {step!r} (known: {', '.join(SETUP_STEPS)})")
    for prop in t["build_properties"]:
        if not isinstance(prop, str) or "=" not in prop:
            raise TargetError(f"{where}: build property {prop!r} is not <key>=<value>")
    for k, v in t["defines"].items():
        if not DEFINE_RE.match(k) or isinstance(v, bool) or not DEFINE_VALUE_RE.match(str(v)):
            raise TargetError(f"{where}: bad define {k!r}={v!r}")
    for key in ("output_dir", "fingerprint_dir"):
        if not t[key].startswith("/") or " " in t[key]:
            raise TargetError(f"{where}: {key} must be an absolute path without spaces")
    if t["upload"] not in UPLOADS:
        raise TargetError(f"{where}: upload {t['upload']!r} must be one of {', '.join(UPLOADS)}")
    if t["pr_compile"] not in PR_COMPILE:
        raise TargetError(f"{where}: pr_compile {t['pr_compile']!r} must be one of {', '.join(PR_COMPILE)}")
    for a in t["artifacts"]:
        if not (isinstance(a, dict) and set(a) == {"name", "from"} and "{N}" in a["name"]):
            raise TargetError(f"{where}: artifact {a!r} needs a name with {{N}} and a from")
    if not t["validators"]:
        raise TargetError(f"{where}: no validators: nothing would check what ships")
    if not t["fingerprint"]:
        raise TargetError(f"{where}: no fingerprint files")


def load(target_id):
    """The target's definition, validated."""
    if not isinstance(target_id, str) or not ID_RE.match(target_id):
        raise TargetError(f"bad target id {target_id!r}")
    path = TARGETS_DIR / f"{target_id}.json"
    if not path.exists():
        raise TargetError(f"unknown target {target_id!r} (known: {', '.join(ids()) or 'none'})")
    try:
        t = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as e:
        raise TargetError(f"{path.name}: not JSON: {e}") from None
    if not isinstance(t, dict):
        raise TargetError(f"{path.name}: not a JSON object")
    _validate(t, path)
    return t


def ids():
    """Every target id, the primary (nrf52840) first, then by name."""
    found = sorted(p.stem for p in TARGETS_DIR.glob("*.json"))
    return sorted(found, key=lambda i: (i != PRIMARY, i))


def fqbn(t):
    """The full FQBN arduino-cli takes: board plus options, in the file's order."""
    opts = ",".join(f"{k}={v}" for k, v in t["board_options"].items())
    return f"{t['fqbn']}:{opts}" if opts else t["fqbn"]


def define_flags(t):
    return [f"-D{k}={v}" for k, v in t["defines"].items()]


def pinned_libraries(t):
    """{name: version} of the pinned libraries."""
    return dict(spec.rsplit("@", 1) for spec in t["libraries"])


def shell_env(t):
    """Shell assignments for scripts/arduino_env.sh (values shell-quoted)."""
    out = {
        "BLINKY_TARGET_LABEL": t["label"],
        "BLINKY_ARDUINO_DIR_REL": t["arduino_dir"],
        "BLINKY_ARDUINO_CLI_VERSION": t["arduino_cli"],
        "BLINKY_BOARD_INDEX_URL": t["board_index_url"],
        "BLINKY_CORE": t["core"],
        "BLINKY_FQBN": fqbn(t),
        "BLINKY_SETUP_STEPS": " ".join(t["setup_steps"]),
        "BLINKY_OUTPUT_DIR": t["output_dir"],
        "BLINKY_FINGERPRINT_DIR": t["fingerprint_dir"],
        "BLINKY_UPLOAD": t["upload"],
        "BLINKY_SIGNED_OTA": "true" if t["signed_ota"] else "false",
    }
    lines = [f"{k}={shlex.quote(v)}" for k, v in out.items()]
    # Arrays: one build property or define flag per element, in the file's order.
    lines.append("BLINKY_BUILD_PROPERTIES=(" + " ".join(shlex.quote(p) for p in t["build_properties"]) + ")")
    lines.append("BLINKY_DEFINE_FLAGS=(" + " ".join(shlex.quote(f) for f in define_flags(t)) + ")")
    return "\n".join(lines) + "\n"


TFLITE_RE = re.compile(r'^TFLITE_REF="\$\{TFLITE_REF:-([0-9a-f]+)\}"$', re.M)


def tflite_ref():
    """The TFLite commit tools/setup_tflite_lib.sh pins (the "tflite" setup step)."""
    m = TFLITE_RE.search((REPO / "tools" / "setup_tflite_lib.sh").read_text(encoding="utf-8"))
    if not m:
        raise TargetError("TFLITE_REF pin not found in tools/setup_tflite_lib.sh")
    return m.group(1)


def manifest_toolchain(t, cli_line):
    """The toolchain block a release manifest records for target t: core, libraries, full
    FQBN, the TFLite pin when it has that setup step, and `arduino-cli version`'s first line,
    in that key order (the manifest is a contract with blinky_time: same keys, same order)."""
    if not cli_line.strip():
        raise TargetError("no arduino-cli version line")
    out = {"core": t["core"], "libraries": list(t["libraries"]), "fqbn": fqbn(t)}
    if "tflite" in t["setup_steps"]:
        out["tflite_ref"] = tflite_ref()
    out["arduino_cli"] = cli_line.strip()
    return out


def matrix(firmware_changed=True):
    """The CI build matrix: one entry per target, in ids() order. A target with
    "pr_compile": "firmware_change" is left out when no firmware path changed (PR validation's
    `changes` job); "always" targets are always in. Empty lists are refused by GitHub, and
    the primary is always in, so this never is."""
    out = []
    for i in ids():
        t = load(i)
        if not firmware_changed and t["pr_compile"] != "always":
            continue
        out.append({"id": i, "label": t["label"], "arduino_cli": t["arduino_cli"],
                    "output_dir": t["output_dir"]})
    return out


def legacy_pin():
    """tools/firmware_toolchain.json's content, generated from the primary target."""
    t = load(PRIMARY)
    pin = {"_comment": LEGACY_COMMENT}
    pin.update({k: fqbn(t) if k == "fqbn" else t[k] for k in LEGACY_KEYS})
    return json.dumps(pin, indent=2) + "\n"


def sync(check):
    want = legacy_pin()
    have = LEGACY_PIN.read_text(encoding="utf-8") if LEGACY_PIN.exists() else None
    if have == want:
        return True
    if check:
        raise TargetError(f"{LEGACY_PIN.relative_to(REPO)} is out of date with tools/targets/{PRIMARY}.json: "
                          "run `python3 tools/build_targets.py sync`")
    LEGACY_PIN.write_text(want, encoding="utf-8")
    print(f"wrote {LEGACY_PIN.relative_to(REPO)}")
    return True


def main(argv):
    usage = ("usage: build_targets.py list | env <id> | libraries <id> | "
             "manifest-toolchain <id> --arduino-cli LINE | build-record <id> --arduino-cli LINE --version V | "
             "matrix [--firmware-changed true|false] | sync [--check] | check")
    if not argv:
        print(usage, file=sys.stderr)
        return 2
    cmd, rest = argv[0], argv[1:]
    try:
        if cmd == "list" and not rest:
            print("\n".join(ids()))
        elif cmd == "env" and len(rest) == 1:
            sys.stdout.write(shell_env(load(rest[0])))
        elif cmd == "libraries" and len(rest) == 1:
            print("\n".join(load(rest[0])["libraries"]))
        elif cmd == "manifest-toolchain" and len(rest) == 3 and rest[1] == "--arduino-cli":
            print(json.dumps(manifest_toolchain(load(rest[0]), rest[2]), separators=(",", ":")))
        elif cmd == "build-record" and len(rest) == 5 and rest[1] == "--arduino-cli" and rest[3] == "--version":
            if not rest[4]:
                raise TargetError("build-record: empty version")
            rec = {"target": rest[0], "version": rest[4],
                   "toolchain": manifest_toolchain(load(rest[0]), rest[2])}
            print(json.dumps(rec, indent=2))
        elif cmd == "matrix" and rest in ([], ["--firmware-changed", "true"], ["--firmware-changed", "false"]):
            changed = rest != ["--firmware-changed", "false"]
            print(json.dumps(matrix(changed), separators=(",", ":")))
        elif cmd == "sync" and rest in ([], ["--check"]):
            sync(check=bool(rest))
        elif cmd == "check" and not rest:
            if PRIMARY not in ids():
                raise TargetError(f"tools/targets/{PRIMARY}.json missing")
            for i in ids():
                load(i)
            sync(check=True)
            print(f"OK: {', '.join(ids())}")
        else:
            print(usage, file=sys.stderr)
            return 2
    except TargetError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
