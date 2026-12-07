"""tools/check_stack_depth.py: frames and call edges from GNU objdump's Thumb-2 disassembly, the deepest path,
the task table's stack, and the verdict."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import check_stack_depth as c  # noqa: E402

# As arm-none-eabi-objdump -d -C --no-show-raw-insn prints it (GCC 9, the pinned core's).
DIS = """
blinky-things.ino.elf:     file format elf32-littlearm

Disassembly of section .text:

00001000 <AudioListener<true>::taskMain(void*)>:
    1000:	push	{r3, lr}
    1002:	bl	1100 <AudioListener<true>::run()>

00001100 <AudioListener<true>::run()>:
    1100:	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
    1104:	vpush	{d8}
    1108:	subw	sp, sp, #1220	@ 0x4c4
    110c:	bl	1200 <AudioTracker::update(float)>
    1110:	blx	r3
    1112:	bl	1400 <Small::leaf()>
    1116:	b.n	1104 <AudioListener<true>::run()+0x4>

00001200 <AudioTracker::update(float)>:
    1200:	push	{r4, r5, r6, lr}
    1202:	sub	sp, #88	@ 0x58
    1204:	bl	1300 <RhythmSignals::scoreCycle(unsigned long, float)>
    1208:	b.w	1400 <Small::leaf()>

00001300 <RhythmSignals::scoreCycle(unsigned long, float)>:
    1300:	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
    1304:	vpush	{d8-d14}
    1308:	subw	sp, sp, #1956	@ 0x7a4
    130c:	beq.w	1500 <CycleChoice::reset()>
    1310:	bl	1300 <RhythmSignals::scoreCycle(unsigned long, float)>
    1314:	addw	sp, sp, #1956	@ 0x7a4

00001400 <Small::leaf()>:
    1400:	str.w	lr, [sp, #-4]!
    1404:	ldr.w	pc, [sp], #4

00001500 <CycleChoice::reset()>:
    1500:	push	{r4, r5, lr}
    1502:	sub.w	sp, sp, #932	@ 0x3a4
    1506:	bl	1600 <memcpy>
    150a:	add.w	sp, sp, #932	@ 0x3a4

00001600 <memcpy>:
    1600:	push	{r4, lr}
    1602:	bx	lr
"""


def test_frames():
    f = c.parse(DIS)
    assert f["AudioListener<true>::taskMain(void*)"].frame == 8
    assert f["AudioListener<true>::run()"].frame == 36 + 8 + 1220
    assert f["AudioTracker::update(float)"].frame == 16 + 88
    assert f["RhythmSignals::scoreCycle(unsigned long, float)"].frame == 36 + 56 + 1956
    assert f["Small::leaf()"].frame == 4
    assert f["CycleChoice::reset()"].frame == 12 + 932


def test_edges():
    f = c.parse(DIS)
    run = f["AudioListener<true>::run()"]
    assert run.calls == {"AudioTracker::update(float)", "Small::leaf()"}  # a branch inside itself is no call
    assert run.indirect == 1
    assert f["AudioTracker::update(float)"].calls == {
        "RhythmSignals::scoreCycle(unsigned long, float)", "Small::leaf()"}  # b.w to a function: a tail call
    sc = f["RhythmSignals::scoreCycle(unsigned long, float)"]
    assert "CycleChoice::reset()" in sc.calls  # a conditional tail call
    assert f["memcpy"].indirect == 0  # bx lr is a return


def test_deepest_path_cuts_recursion():
    r = c.deepest(c.parse(DIS), "AudioListener<true>::taskMain(void*)")
    assert r.path == [
        "AudioListener<true>::taskMain(void*)",
        "AudioListener<true>::run()",
        "AudioTracker::update(float)",
        "RhythmSignals::scoreCycle(unsigned long, float)",
        "CycleChoice::reset()",
        "memcpy",
    ]
    assert r.depth == 8 + 1264 + 104 + 2048 + 944 + 8
    assert r.recursion == {"RhythmSignals::scoreCycle(unsigned long, float)"}
    assert not r.missing


def test_dynamic_and_missing():
    dis = """
00002000 <f>:
    2000:	push	{r7, lr}
    2002:	sub	sp, sp, r3
    2004:	bl	3000 <g>
"""
    r = c.deepest(c.parse(dis), "f")
    assert r.dynamic == {"f"}
    assert r.missing == {"g"}


def test_task_table(tmp_path):
    t = tmp_path / "TaskTable.h"
    t.write_text('    {TaskId::Record,       "rec",   {3072, 0},       Prio::Loop, CoreRole::Any, Mode::Task},\n'
                 '    {TaskId::Audio,        "audio", {4096, 8192},    Prio::Listener, CoreRole::Audio, x},\n')
    assert c.task_stack_bytes(str(t), "Audio") == 4096
    assert c.task_stack_bytes(str(t), "Audio", 1) == 8192
    with pytest.raises(SystemExit):
        c.task_stack_bytes(str(t), "LedTx")


def test_the_real_table_has_the_listener():
    assert c.task_stack_bytes(str(ROOT / "blinky-things/core/rt/TaskTable.h"), "Audio") > 0


def test_verdict(tmp_path, monkeypatch, capsys):
    t = tmp_path / "TaskTable.h"
    t.write_text('{TaskId::Audio, "audio", {4096, 8192}, Prio::Listener}\n')

    class Done:
        stdout = DIS

    monkeypatch.setattr(c.subprocess, "run", lambda *a, **k: Done())
    args = ["--elf", "x.elf", "--objdump", "objdump", "--root", "AudioListener<true>::taskMain(void*)",
            "--task-table", str(t), "--task", "Audio"]
    assert c.main(args) == 1  # 4376 + 256 > 4096: the overflow this check exists for
    assert "can overflow" in capsys.readouterr().err
    t.write_text('{TaskId::Audio, "audio", {6144, 8192}, Prio::Listener}\n')
    assert c.main(args) == 0
