# Renode CPU-hook side of the nRF52840 smoke test (IronPython 2.7, loaded once
# per Renode process through imp.load_source; every hook calls into it).
#
# The firmware's console is TinyUSB CDC and Renode models no USB host, so the
# CDC device-side calls are stubbed at their entry points: a "host" is always
# attached, written bytes go to the transcript, and reads take bytes from a
# command schedule. Faults and boots are recorded as marker lines.
#
# Config: smoke.json next to this file (written by smoke.py):
#   {"transcript": path, "commands": [[delay_s, "text"], ...],
#    "commands_after_reboot": [...]}
# Each boot's schedule starts when the firmware prints "Ready." and runs its
# commands in order (the first boot `commands`, later boots
# `commands_after_reboot`), each `delay_s` of virtual time after the previous.
import json
import os

from Antmicro.Renode.Peripherals.CPU import RegisterValue

_HERE = os.path.dirname(os.path.abspath(__file__))
_cfg = json.load(open(os.path.join(_HERE, 'smoke.json')))
_out = open(_cfg['transcript'], 'w')
_first = [(float(d), str(t)) for d, t in _cfg['commands']]
_later = [(float(d), str(t)) for d, t in _cfg.get('commands_after_reboot', [])]
_commands = _first

_state = {
    'boot': 0,
    'ready_at': None,   # virtual time "Ready." was seen this boot
    'next': 0,          # index of the next command this boot
    'due': None,        # virtual time the next command becomes readable
    'pending': '',      # bytes the firmware can read now
    'line': '',         # partial output line
}


# Hooks pass their machine in (extension methods such as GetMachine() don't
# resolve inside a module loaded this way).
_m = {'machine': None}


def bind(machine):
    _m['machine'] = machine


def _bus():
    return _m['machine'].SystemBus


def _now(cpu):
    return _m['machine'].ElapsedVirtualTime.TimeElapsed.TotalSeconds


def _reg(cpu, n):
    return cpu.GetRegister(n).RawValue


def _ret(cpu, value):
    cpu.SetRegister(0, RegisterValue.Create(value & 0xFFFFFFFF, 32))
    cpu.PC = RegisterValue.Create(cpu.GetRegister(14).RawValue & ~1, 32)


def marker(cpu, text):
    _out.write('@@ %.6f %s\n' % (_now(cpu), text))
    _out.flush()


def on_boot(cpu):
    global _commands
    _state['boot'] += 1
    _state['looped'] = False
    _commands = _first if _state['boot'] == 1 else _later
    _state['ready_at'] = None
    _state['next'] = 0
    _state['due'] = None
    _state['pending'] = ''
    marker(cpu, 'BOOT %d' % _state['boot'])


def on_loop(cpu):
    if not _state.get('looped'):
        _state['looped'] = True
        marker(cpu, 'LOOP')


def _schedule(cpu):
    if _state['due'] is None or _state['next'] >= len(_commands):
        return
    t = _now(cpu)
    if t >= _state['due']:
        _state['pending'] += _commands[_state['next']][1] + '\n'
        marker(cpu, 'SEND %s' % _commands[_state['next']][1])
        _state['next'] += 1
        if _state['next'] < len(_commands):
            _state['due'] = t + _commands[_state['next']][0]


def _emit(cpu, text):
    for ch in text:
        if ch == '\n':
            line = _state['line']
            _out.write('%.6f %s\n' % (_now(cpu), line))
            if line.strip() == 'Ready.' and _state['ready_at'] is None:
                _state['ready_at'] = _now(cpu)
                if _commands:
                    _state['due'] = _state['ready_at'] + _commands[0][0]
            _state['line'] = ''
        elif ch != '\r':
            _state['line'] += ch
    _out.flush()


def cdc_connected(cpu):
    _ret(cpu, 1)


def cdc_write(cpu):
    m = _bus()
    a = _reg(cpu, 1)
    n = _reg(cpu, 2)
    _emit(cpu, ''.join(chr(m.ReadByte(a + i)) for i in range(n)))
    _ret(cpu, n)


def cdc_write_available(cpu):
    _ret(cpu, 4096)


def cdc_write_flush(cpu):
    _ret(cpu, 0)


def cdc_available(cpu):
    _schedule(cpu)
    _ret(cpu, len(_state['pending']))


def cdc_read(cpu):
    _schedule(cpu)
    m = _bus()
    buf = _reg(cpu, 1)
    size = _reg(cpu, 2)
    take = _state['pending'][:size]
    _state['pending'] = _state['pending'][size:]
    for i, ch in enumerate(take):
        m.WriteByte(buf + i, ord(ch))
    _ret(cpu, len(take))


def fault(cpu, kind):
    # The stacked frame of the faulting context: EXC_RETURN bit 2 picks the
    # process stack (FreeRTOS tasks) over the main stack (handlers).
    m = _bus()
    exc = _reg(cpu, 14)
    sp = _psp(cpu) if exc & 4 else _reg(cpu, 13)
    frame = [m.ReadDoubleWord(sp + 4 * i) for i in range(8)]
    pc = frame[6]
    svc_ff = 1 if (pc >= 2 and m.ReadWord(pc - 2) == 0xDFFF) else 0
    marker(cpu, 'FAULT %s pc=0x%x lr=0x%x xpsr=0x%x exc_return=0x%x cfsr=0x%x hfsr=0x%x svc_ff=%d' % (
        kind, pc, frame[5], frame[7], exc, m.ReadDoubleWord(0xE000ED28), m.ReadDoubleWord(0xE000ED2C), svc_ff))


def _psp(cpu):
    for r in cpu.GetRegisters():
        if str(r.Name if hasattr(r, 'Name') else r).upper().endswith('PSP'):
            return cpu.GetRegister(r.Index).RawValue
    return _reg(cpu, 13)


def event(cpu, kind):
    marker(cpu, kind)
