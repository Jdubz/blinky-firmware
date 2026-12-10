// nRF52840 CLOCK + POWER block (0x40000000, IRQ POWER_CLOCK) for Renode
// (blinky off-chip smoke test). Written from the nRF52840 Product
// Specification register map; clocks start instantly.
//
// Replaces Renode 1.17.1's NRF_CLOCK, which leaves HFCLKRUN/LFCLKRUN,
// RESETREAS, GPREGRET and the RAM power registers unmodelled; the S140
// SoftDevice reads HFCLKRUN and never reports HFCLK running without it.
// USB VBUS reads absent (no host is modelled), so TinyUSB never enables USBD.
using System.Collections.Generic;

using Antmicro.Renode.Core;
using Antmicro.Renode.Peripherals.Bus;
using Antmicro.Renode.Peripherals.Timers;
using Antmicro.Renode.Time;

namespace Antmicro.Renode.Peripherals.Miscellaneous
{
    public class NRF52840_ClockPower : IDoubleWordPeripheral, IKnownSize
    {
        public NRF52840_ClockPower(IMachine machine)
        {
            IRQ = new GPIO();
            calTimer = new LimitTimer(machine.ClockSource, 4, this, "ctiv", limit: 1, enabled: false, eventEnabled: true,
                workMode: WorkMode.OneShot);
            calTimer.LimitReached += () => { Raise(EvCtto); };
            resetReason = 0;  // power-on
            Reset();
        }

        public void Reset()
        {
            // GPREGRET/GPREGRET2 and RESETREAS survive a soft reset on the chip.
            var keep = new Dictionary<long, uint>();
            foreach(var o in Retained)
            {
                if(regs.TryGetValue(o, out var v)) keep[o] = v;
            }
            regs.Clear();
            foreach(var kv in keep) regs[kv.Key] = kv.Value;
            hfXtal = false;
            hfTriggered = false;
            lfRunning = false;
            lfTriggered = false;
            lfSrcCopy = 0;
            intEn = 0;
            calTimer.Enabled = false;
            if(machineResets++ > 0)
            {
                resetReason |= 1u << 2;  // SREQ: the only reset Renode can do after power-on
            }
            Update();
        }

        public uint ReadDoubleWord(long offset)
        {
            switch(offset)
            {
            case IntEnSet: case IntEnClr: return intEn;
            case HfclkRun: return hfTriggered ? 1u : 0u;
            case HfclkStat: return (hfXtal ? 1u : 0u) | (1u << 16);  // HFINT always runs
            case LfclkRun: return lfTriggered ? 1u : 0u;
            case LfclkStat: return lfRunning ? (lfSrcCopy | (1u << 16)) : 0u;
            case LfclkSrcCopy: return lfSrcCopy;
            case ResetReas: return resetReason;
            case UsbRegStatus: return 0;  // no VBUS
            case MainRegStatus: return 0;  // normal voltage mode
            case RamStatus: return 0xF;
            }
            if(offset >= RamPowerBase && offset < RamPowerBase + 9 * 16)
            {
                var slot = RamPowerBase + ((offset - RamPowerBase) & ~0xFL);
                return regs.TryGetValue(slot, out var p) ? p : 0xFFFFu;
            }
            return regs.TryGetValue(offset, out var v) ? v : 0;
        }

        public void WriteDoubleWord(long offset, uint value)
        {
            var trigger = (value & 1) != 0;
            switch(offset)
            {
            case TaskHfclkStart: if(trigger) { hfXtal = true; hfTriggered = true; Raise(EvHfclkStarted); } return;
            case TaskHfclkStop: if(trigger) { hfXtal = false; hfTriggered = false; } return;
            case TaskLfclkStart:
                if(trigger)
                {
                    lfSrcCopy = Get(LfclkSrc) & 3;
                    lfRunning = true;
                    lfTriggered = true;
                    Raise(EvLfclkStarted);
                }
                return;
            case TaskLfclkStop: if(trigger) { lfRunning = false; lfTriggered = false; } return;
            case TaskCal: if(trigger) Raise(EvDone); return;
            case TaskCtStart:
                if(trigger)
                {
                    var ctiv = Get(Ctiv) & 0x7F;
                    calTimer.Enabled = false;
                    calTimer.Limit = ctiv == 0 ? 1u : ctiv;  // CTIV counts 0.25 s steps
                    calTimer.Value = 0;
                    calTimer.Enabled = true;
                    Raise(EvCtStarted);
                }
                return;
            case TaskCtStop: if(trigger) { calTimer.Enabled = false; Raise(EvCtStopped); } return;
            case IntEnSet: intEn |= value; Update(); return;
            case IntEnClr: intEn &= ~value; Update(); return;
            case ResetReas: resetReason &= ~value; return;
            }
            if(offset >= RamPowerBase && offset < RamPowerBase + 9 * 16)
            {
                var slot = RamPowerBase + ((offset - RamPowerBase) & ~0xFL);
                var cur = regs.TryGetValue(slot, out var p) ? p : 0xFFFFu;
                switch((offset - RamPowerBase) & 0xF)
                {
                case 0: cur = value; break;
                case 4: cur |= value; break;
                case 8: cur &= ~value; break;
                }
                regs[slot] = cur;
                return;
            }
            regs[offset] = value;
            if(offset >= EventsFirst && offset <= EventsLast)
            {
                Update();
            }
        }

        public long Size => 0x1000;
        public GPIO IRQ { get; }

        private uint Get(long offset) => regs.TryGetValue(offset, out var v) ? v : 0;

        private void Raise(long eventOffset)
        {
            regs[eventOffset] = 1;
            Update();
        }

        private void Update()
        {
            var flag = false;
            foreach(var kv in EventBits)
            {
                if((intEn & (1u << kv.Value)) != 0 && Get(kv.Key) != 0)
                {
                    flag = true;
                }
            }
            IRQ.Set(flag);
        }

        private readonly Dictionary<long, uint> regs = new Dictionary<long, uint>();
        private readonly LimitTimer calTimer;
        private bool hfXtal;
        private bool hfTriggered;
        private bool lfRunning;
        private bool lfTriggered;
        private uint lfSrcCopy;
        private uint intEn;
        private uint resetReason;
        private int machineResets;

        private const long TaskHfclkStart = 0x000;
        private const long TaskHfclkStop = 0x004;
        private const long TaskLfclkStart = 0x008;
        private const long TaskLfclkStop = 0x00C;
        private const long TaskCal = 0x010;
        private const long TaskCtStart = 0x014;
        private const long TaskCtStop = 0x018;
        private const long EvHfclkStarted = 0x100;
        private const long EvLfclkStarted = 0x104;
        private const long EvDone = 0x10C;
        private const long EvCtto = 0x110;
        private const long EvCtStarted = 0x128;
        private const long EvCtStopped = 0x12C;
        private const long EventsFirst = 0x100;
        private const long EventsLast = 0x12C;
        private const long IntEnSet = 0x304;
        private const long IntEnClr = 0x308;
        private const long ResetReas = 0x400;
        private const long HfclkRun = 0x408;
        private const long HfclkStat = 0x40C;
        private const long LfclkRun = 0x414;
        private const long LfclkStat = 0x418;
        private const long LfclkSrcCopy = 0x41C;
        private const long RamStatus = 0x428;
        private const long UsbRegStatus = 0x438;
        private const long LfclkSrc = 0x518;
        private const long Gpregret = 0x51C;
        private const long Gpregret2 = 0x520;
        private const long Ctiv = 0x538;
        private const long MainRegStatus = 0x640;
        private const long RamPowerBase = 0x900;

        private static readonly long[] Retained = { Gpregret, Gpregret2 };

        // Event register -> INTEN bit (CLOCK and POWER share both).
        private static readonly Dictionary<long, int> EventBits = new Dictionary<long, int>
        {
            { EvHfclkStarted, 0 }, { EvLfclkStarted, 1 }, { 0x108, 2 } /* POFWARN */, { EvDone, 3 }, { EvCtto, 4 },
            { 0x114, 5 } /* SLEEPENTER */, { 0x118, 6 } /* SLEEPEXIT */, { 0x11C, 7 } /* USBDETECTED */,
            { 0x120, 8 } /* USBREMOVED */, { 0x124, 9 } /* USBPWRRDY */, { EvCtStarted, 10 }, { EvCtStopped, 11 },
        };
    }
}
