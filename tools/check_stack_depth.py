#!/usr/bin/env python3
"""A task's worst-case stack depth, from the built ELF: fail the build when it can overflow.

FreeRTOS on the nRF52840 core checks a task's stack only at a context switch, and the core's
vApplicationStackOverflowHook does nothing (cores/nRF5/rtos.cpp): an overflow writes silently
over the heap below the stack, and the chip HardFaults later, wherever the damage is read. The
audio listener's 4 KB stack overflowed that way (`json listener` stackFree 0): its deepest path,
AudioTracker::update -> processFrame -> ... -> RhythmSignals::scoreCycle -> CycleChoice::reset,
needed 5.2 KB (#375's HardFaults; the cycle choice was removed 2026-12-08).

The check, on the disassembly (the pinned toolchain's arm-none-eabi-objdump -d -C):
  - a function's frame: every push / stmdb sp! / vpush / str..[sp, #-n]! / sub sp in its body,
    summed (shrink-wrapped functions push on some paths only, so this over-counts: safe);
  - its callees: bl / blx to a symbol, and b / b.w to another function's start (a tail call;
    counted as a call under the caller's frame: safe);
  - the deepest path from the task's entry, plus a reserve for what the disassembly can't see:
    the exception frame an interrupt stacks on the task's stack (26 words with the FPU's lazy
    state, +1 for alignment), and the indirect calls (blx rN, virtual calls), listed;
  - recursion is cut (listed), and a variable stack adjustment (alloca, a VLA) is listed.
It fails when the path plus the reserve exceeds the task's stack (core/rt/TaskTable.h's row).

  check_stack_depth.py --elf build/blinky-things.ino.elf --objdump <arm-none-eabi-objdump> \\
      --root 'AudioListener<true>::taskMain(void*)' --task-table blinky-things/core/rt/TaskTable.h \\
      --task Audio [--reserve 256]
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass, field

FUNC_RE = re.compile(r"^([0-9a-f]+) <(.+)>:\s*$")
INSN_RE = re.compile(r"^\s*([0-9a-f]+):\s+(\S+)\s*(.*)$")
TARGET_RE = re.compile(r"^([0-9a-f]+) <(.+)>$")  # greedy: template names hold ">"
IMM_RE = re.compile(r"#(-?(?:0x[0-9a-f]+|\d+))")
BRANCH_RE = re.compile(r"^b(?:eq|ne|cs|hs|cc|lo|mi|pl|vs|vc|hi|ls|ge|lt|gt|le|al)?(?:\.[nw])?$")


@dataclass
class Func:
    addr: int
    name: str
    frame: int = 0
    calls: set[str] = field(default_factory=set)
    indirect: int = 0
    dynamic: bool = False


def reg_count(op: str) -> int:
    """Registers in an operand list such as {r4, r5, lr} or {d8-d14}."""
    m = re.search(r"\{([^}]*)\}", op)
    if not m:
        return 0
    n = 0
    for part in (p.strip() for p in m.group(1).split(",")):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            n += int(re.sub(r"\D", "", b)) - int(re.sub(r"\D", "", a)) + 1
        else:
            n += 1
    return n


def parse(objdump_text: str) -> dict[str, Func]:
    funcs: dict[str, Func] = {}
    cur: Func | None = None
    for line in objdump_text.splitlines():
        m = FUNC_RE.match(line)
        if m:
            cur = Func(int(m.group(1), 16), m.group(2))
            # A name seen twice (local symbols): keep the first, the rest are rare and small.
            funcs.setdefault(cur.name, cur)
            if funcs[cur.name] is not cur:
                cur = None
            continue
        if cur is None:
            continue
        m = INSN_RE.match(line)
        if not m:
            continue
        mn, op = m.group(2), m.group(3).split(";")[0].strip()
        base = mn.split(".")[0]
        if base == "push" or (base == "stmdb" and op.startswith("sp!")):
            cur.frame += 4 * reg_count(op)
        elif base == "vpush" or (base == "vstmdb" and op.startswith("sp!")):
            cur.frame += (8 if re.search(r"\{\s*d", op) else 4) * reg_count(op)
        elif base in ("str", "strd") and re.search(r"\[sp, #-\d+\]!", op):
            cur.frame += int(re.search(r"\[sp, #-(\d+)\]!", op).group(1))
        elif base in ("sub", "subw") and re.match(r"sp, (sp, )?", op):
            imm = IMM_RE.search(op)
            if imm:
                cur.frame += int(imm.group(1), 0)
            else:
                cur.dynamic = True  # sub sp, sp, rN: alloca or a VLA
        elif base in ("bl", "blx"):
            t = TARGET_RE.match(op)
            if t:
                cur.calls.add(re.sub(r"\+0x[0-9a-f]+$", "", t.group(2)))  # into a body: its function
            else:
                cur.indirect += 1
        elif BRANCH_RE.match(mn):
            t = TARGET_RE.match(op)
            if t and "+" not in t.group(2) and t.group(2) != cur.name:
                cur.calls.add(t.group(2))  # a tail call to another function's start
        elif base == "bx" and op != "lr":
            cur.indirect += 1
    return funcs


@dataclass
class Result:
    depth: int
    path: list[str]
    recursion: set[str]
    indirect: dict[str, int]
    dynamic: set[str]
    missing: set[str]


def deepest(funcs: dict[str, Func], root: str) -> Result:
    memo: dict[str, tuple[int, list[str]]] = {}
    recursion: set[str] = set()
    missing: set[str] = set()
    seen: set[str] = set()
    sys.setrecursionlimit(max(10000, sys.getrecursionlimit()))

    def walk(name: str, stack: tuple[str, ...]) -> tuple[int, list[str]]:
        if name in memo:
            return memo[name]
        f = funcs.get(name)
        if f is None:
            missing.add(name)
            return 0, []
        seen.add(name)
        best = (0, [])
        for c in sorted(f.calls):
            if c == name or c in stack:
                recursion.add(c)
                continue
            d = walk(c, stack + (name,))
            if d[0] > best[0]:
                best = d
        r = (f.frame + best[0], [name] + best[1])
        memo[name] = r
        return r

    if root not in funcs:
        raise SystemExit(f"error: root function '{root}' not in the disassembly")
    depth, path = walk(root, ())
    return Result(
        depth,
        path,
        recursion,
        {n: funcs[n].indirect for n in seen if funcs[n].indirect},
        {n for n in seen if funcs[n].dynamic},
        missing,
    )


def task_stack_bytes(task_table: str, task: str, column: int = 0) -> int:
    """The task's stack from core/rt/TaskTable.h: {TaskId::<task>, "<name>", {<nRF>, <S3>}, ...}."""
    text = open(task_table, encoding="utf-8").read()
    m = re.search(r"\{\s*TaskId::" + re.escape(task) + r"\s*,\s*\"[^\"]*\"\s*,\s*\{\s*(\d+)\s*,\s*(\d+)\s*\}", text)
    if not m:
        raise SystemExit(f"error: no row for TaskId::{task} in {task_table}")
    return int(m.group(1 + column))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--elf", required=True)
    ap.add_argument("--objdump", required=True, help="the pinned toolchain's arm-none-eabi-objdump")
    ap.add_argument("--root", required=True, help="the task entry, demangled as objdump -C prints it")
    ap.add_argument("--task-table", required=True)
    ap.add_argument("--task", required=True, help="its TaskId (the nRF52840 column)")
    ap.add_argument("--reserve", type=int, default=256,
                    help="bytes kept for the exception frame (108 with the FPU) and indirect calls")
    args = ap.parse_args(argv)

    text = subprocess.run([args.objdump, "-d", "-C", "--no-show-raw-insn", args.elf],
                          check=True, capture_output=True, text=True).stdout
    funcs = parse(text)
    stack = task_stack_bytes(args.task_table, args.task)
    r = deepest(funcs, args.root)
    need = r.depth + args.reserve
    print(f"{args.task} task ({args.root}): deepest path {r.depth} B + reserve {args.reserve} B "
          f"= {need} B of a {stack} B stack ({stack - need:+d} B)")
    for name in r.path:
        print(f"  {funcs[name].frame:6d}  {name}")
    if r.recursion:
        print(f"  recursion cut at: {', '.join(sorted(r.recursion))}")
    if r.indirect:
        print(f"  indirect calls (not followed; the reserve covers them): {sum(r.indirect.values())} in "
              f"{len(r.indirect)} functions")
    if r.dynamic:
        print(f"  variable stack adjustments (not counted): {', '.join(sorted(r.dynamic))}")
    if r.missing:
        print(f"error: callees with no disassembly, so the depth is unknown: {', '.join(sorted(r.missing))}",
              file=sys.stderr)
        return 1
    if need > stack:
        print(f"error: the {args.task} task's deepest path can overflow its {stack} B stack by "
              f"{need - stack} B (core/rt/TaskTable.h, or take the frames off that path)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
