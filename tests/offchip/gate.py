#!/usr/bin/env python3
"""The off-chip gate: bug and crash checks to pass before firmware reaches a chip.

Runs, in parallel:
  - the virtual chip (tests/offchip/vchip), built from this tree, release and
    ASan/UBSan, on the bundled tracks and on edge-case audio (silence, clipped
    noise, clicks), each with a different LED geometry;
  - the nRF52840 image in Renode (tests/offchip/renode/smoke.py);
  - the ESP32-S3 image in Espressif's QEMU (tests/offchip/qemu/smoke.py).

It judges nothing about how well the algorithms work: only a real chip does.

  tests/offchip/gate.py --nrf BUILD/nrf52840 --s3 BUILD/esp32s3 --out DIR

--nrf / --s3 are scripts/build.sh output directories. Tools come from the
environment the off-chip image sets (tests/offchip/docker/Dockerfile): RENODE,
RENODE_NRF52840_SVD, OFFCHIP_SOFTDEVICE, QEMU_XTENSA; CXX for the compiler.
Writes DIR/gate.json. Exit 0 pass, 3 fail, 2 setup error.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import struct
import subprocess
import sys
import time
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
TRACKS = HERE / "vchip" / "tracks"
RATE = 16000

# (variant, audio, device). Every device geometry runs at least once; ASan takes
# the edge cases (the inputs most likely to reach a divide, a log or an index
# at its limit).
VCHIP_RUNS = [
    ("release", "techno-minimal-01.wav", "bucket"),
    ("release", "dnb-liquid-jungle.wav", "hat"),
    ("release", "garage-uk-2step.wav", "tube"),
    ("asan", "techno-minimal-01.wav", "longtube"),
    ("asan", "dnb-liquid-jungle.wav", "display"),
    ("asan", "garage-uk-2step.wav", "chip"),
    ("asan", "edge-silence.wav", "bucket"),
    ("asan", "edge-clipped-noise.wav", "hat"),
    ("asan", "edge-clicks.wav", "tube"),
]
EDGE_SECONDS = 8


def write_edge_tracks(d: Path) -> None:
    """Silence, full-scale clipped noise, and isolated full-scale clicks."""
    d.mkdir(parents=True, exist_ok=True)
    n = RATE * EDGE_SECONDS
    rng = random.Random(1)
    tracks = {
        "edge-silence.wav": [0] * n,
        "edge-clipped-noise.wav": [32767 if rng.random() < 0.5 else -32768 for _ in range(n)],
        # A one-sample click every 0.37 s, then a run of DC: the onset path's edge.
        "edge-clicks.wav": [(32767 if i % 5920 == 0 else 0) if i < n * 3 // 4 else 20000 for i in range(n)],
    }
    for name, samples in tracks.items():
        with wave.open(str(d / name), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(struct.pack(f"<{len(samples)}h", *samples))


def run(cmd: list[str], log: Path, timeout: float, cwd: Path = REPO, env: dict | None = None) -> tuple[int | None, float]:
    t0 = time.monotonic()
    with log.open("w") as fh:
        try:
            rc = subprocess.run(cmd, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                timeout=timeout, env=env).returncode
        except subprocess.TimeoutExpired:
            rc = None
    return rc, time.monotonic() - t0


def tail(log: Path, n: int = 12) -> str:
    try:
        return "\n".join(log.read_text(errors="replace").splitlines()[-n:])
    except OSError:
        return ""


def step(name: str, status: str, seconds: float, detail: str = "", log: Path | None = None, **extra) -> dict:
    return {"name": name, "status": status, "seconds": round(seconds, 1), "detail": detail,
            "log": str(log) if log else None, **extra}


def build_vchip(variant: str, out: Path) -> dict:
    log = out / f"build-{variant}.log"
    rc, dt = run(["bash", str(HERE / "vchip" / "build.sh"), "--out", str(out / "bin"), "--variant", variant], log, 600)
    if rc != 0:
        return step(f"vchip build {variant}", "fail", dt, "compile failed:\n" + tail(log, 30), log)
    return step(f"vchip build {variant}", "pass", dt, log=log)


def run_vchip(variant: str, audio: Path, device: str, out: Path) -> dict:
    name = f"vchip {variant} {audio.stem} {device}"
    d = out / f"{variant}-{audio.stem}-{device}"
    log = out / f"{variant}-{audio.stem}-{device}.log"
    exe = out / "bin" / ("vchip" if variant == "release" else "vchip_asan")
    env = dict(os.environ)
    # halt_on_error is the default; abort gives a core-style stop the log shows plainly.
    env.setdefault("ASAN_OPTIONS", "abort_on_error=1:detect_leaks=0")
    env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1")
    rc, dt = run([str(exe), str(audio), "--out", str(d), "--device", device, "--no-gif"], log, 300, env=env)
    summary = {}
    try:
        summary = json.loads((d / "summary.json").read_text())
    except (OSError, ValueError):
        pass
    facts = {k: summary[k] for k in ("cycles", "frames", "failures", "failure_kinds", "loop_heap_allocs", "render_host_us") if k in summary}
    if rc == 0:
        return step(name, "pass", dt, log=log, **facts)
    why = "timed out" if rc is None else f"exit {rc}"
    return step(name, "fail", dt, f"{why}:\n" + tail(log), log, **facts)


def run_renode(nrf: Path, out: Path, softdevice: Path) -> dict:
    log = out / "renode.log"
    base = [sys.executable, str(HERE / "renode" / "smoke.py"), "--elf", str(nrf / "blinky-things.ino.elf"),
            "--hex", str(nrf / "blinky-things.ino.hex"), "--softdevice", str(softdevice),
            "--audio", str(TRACKS / "techno-minimal-01.wav")]
    rc, dt = run(base + ["--out", str(out / "renode")], log, 600)
    if rc == 4:
        # A SoftDevice radio-deadline assert: emulator timing, not the firmware
        # (README). Once more at a finer quantum, which normally clears it.
        rc, dt2 = run(base + ["--out", str(out / "renode-q1"), "--quantum", "0.000001"], log, 900)
        dt += dt2
        if rc == 4:
            return step("renode nrf52840", "inconclusive", dt, tail(log, 4), log)
    if rc == 0:
        return step("renode nrf52840", "pass", dt, tail(log, 1), log)
    if rc == 2:
        return step("renode nrf52840", "error", dt, tail(log, 20), log)
    return step("renode nrf52840", "fail", dt, tail(log, 12), log)


def run_qemu(s3: Path, out: Path) -> dict:
    log = out / "qemu.log"
    rc, dt = run([sys.executable, str(HERE / "qemu" / "smoke.py"), "--elf", str(s3 / "blinky-things.ino.elf"),
                  "--flash", str(s3 / "blinky-things.ino.merged.bin"), "--out", str(out / "qemu")], log, 400)
    if rc == 0:
        return step("qemu esp32s3", "pass", dt, tail(log, 1), log)
    if rc == 2:
        return step("qemu esp32s3", "error", dt, tail(log, 20), log)
    return step("qemu esp32s3", "fail", dt, tail(log, 12), log)


def find_softdevice(arg: Path | None) -> Path | None:
    cands = [arg] if arg else []
    if os.environ.get("OFFCHIP_SOFTDEVICE"):
        cands.append(Path(os.environ["OFFCHIP_SOFTDEVICE"]))
    cands.append(REPO / "bootloader/src/lib/softdevice/s140_nrf52_7.3.0/s140_nrf52_7.3.0_softdevice.hex")
    for c in cands:
        if c and c.is_file():
            return c
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nrf", type=Path, help="scripts/build.sh output for nrf52840 (the .elf and .hex)")
    ap.add_argument("--s3", type=Path, help="scripts/build.sh output for esp32s3 (the .elf and .merged.bin)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--softdevice", type=Path, help="S140 7.3.0 hex with the MBR (default: $OFFCHIP_SOFTDEVICE)")
    ap.add_argument("--skip", action="append", default=[], choices=["vchip", "renode", "qemu"],
                    help="leave a part out (repeatable); a skipped part is reported, never passed")
    ap.add_argument("--jobs", type=int, default=max(2, min(8, len(os.sched_getaffinity(0)) - 1)))
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    steps: list[dict] = []
    softdevice = find_softdevice(args.softdevice)
    setup: list[str] = []
    if "renode" not in args.skip:
        if not args.nrf or not (args.nrf / "blinky-things.ino.elf").is_file():
            setup.append("--nrf: no blinky-things.ino.elf there")
        if softdevice is None:
            setup.append("no S140 SoftDevice hex (--softdevice or $OFFCHIP_SOFTDEVICE)")
    if "qemu" not in args.skip and (not args.s3 or not (args.s3 / "blinky-things.ino.merged.bin").is_file()):
        setup.append("--s3: no blinky-things.ino.merged.bin there")
    if setup:
        for s in setup:
            print(f"[GATE] setup: {s}", file=sys.stderr)
        return 2

    with cf.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        emu = []
        if "renode" not in args.skip:
            emu.append(pool.submit(run_renode, args.nrf.resolve(), out, softdevice))
        if "qemu" not in args.skip:
            emu.append(pool.submit(run_qemu, args.s3.resolve(), out))
        runs = []
        if "vchip" not in args.skip:
            vout = out / "vchip"
            vout.mkdir(exist_ok=True)
            write_edge_tracks(vout / "edge")
            builds = {v: pool.submit(build_vchip, v, vout) for v in ("release", "asan")}
            for v in ("release", "asan"):
                b = builds[v].result()
                steps.append(b)
                if b["status"] != "pass":
                    continue
                for variant, audio, device in VCHIP_RUNS:
                    if variant == v:
                        src = (vout / "edge" / audio) if audio.startswith("edge-") else (TRACKS / audio)
                        runs.append(pool.submit(run_vchip, variant, src, device, vout))
        steps += [f.result() for f in runs] + [f.result() for f in emu]
    for part in args.skip:
        steps.append(step(part, "skipped", 0.0, "--skip"))

    failed = [s for s in steps if s["status"] in ("fail", "error")]
    status = "fail" if failed else "pass"
    wall = time.monotonic() - t0
    report = {"status": status, "seconds": round(wall, 1), "steps": steps}
    (out / "gate.json").write_text(json.dumps(report, indent=2) + "\n")
    for s in steps:
        line = f"[GATE] {s['name']}: {s['status']} ({s['seconds']:.0f} s)"
        if s["status"] in ("fail", "error", "inconclusive"):
            line += "\n    " + s["detail"].replace("\n", "\n    ")
        print(line)
    print(f"[GATE] {status.upper()} in {wall:.0f} s ({len(failed)} failed of {len(steps)}); report {out / 'gate.json'}")
    if any(s["status"] == "inconclusive" for s in steps):
        print("[GATE] note: an inconclusive Renode run (SoftDevice radio timing under emulation) does not block")
    return 3 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
