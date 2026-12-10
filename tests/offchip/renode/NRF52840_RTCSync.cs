// nRF52840 RTC for Renode with one clock behind COUNTER, TICK and COMPARE
// (blinky off-chip smoke test).
//
// Renode 1.17.1's NRF52840_RTC runs TICK on its own timer, which it stops
// while the TICK interrupt is masked and restarts later out of phase with
// COUNTER. FreeRTOS's tickless idle on the nRF52 core then reads a COUNTER
// behind its tick count and spins through ~16 M catch-up ticks. Here one
// ComparingTimer is the counter, and its compare is always reprogrammed to
// the next value at which any event is due, so every event lands exactly on
// a counter step. Adds OVRFLW, TRIGOVRFLW and EVTEN for TICK/OVRFLW (PPI).
using System;
using System.Collections.Generic;

using Antmicro.Renode.Core;
using Antmicro.Renode.Core.Structure.Registers;
using Antmicro.Renode.Peripherals.Bus;
using Antmicro.Renode.Peripherals.Miscellaneous;
using Antmicro.Renode.Time;

namespace Antmicro.Renode.Peripherals.Timers
{
    public class NRF52840_RTCSync : IDoubleWordPeripheral, IKnownSize, INRFEventProvider
    {
        public NRF52840_RTCSync(IMachine machine, int numberOfEvents)
        {
            IRQ = new GPIO();
            this.numberOfEvents = numberOfEvents;
            cc = new uint[numberOfEvents];
            compareEvent = new bool[numberOfEvents];
            counter = new ComparingTimer(machine.ClockSource, Frequency, this, "counter", limit: Mask, compare: Mask,
                enabled: false, eventEnabled: true, workMode: WorkMode.Periodic);
            counter.CompareReached += OnStep;
            Reset();
        }

        public void Reset()
        {
            counter.Reset();
            counter.Enabled = false;
            counter.Divider = 1;
            for(var i = 0; i < numberOfEvents; i++)
            {
                cc[i] = 0;
                compareEvent[i] = false;
            }
            tickEvent = ovrflwEvent = false;
            intEn = 0;
            evtEn = 0;
            prescaler = 0;
            Reprogram();
            IRQ.Unset();
        }

        public uint ReadDoubleWord(long offset)
        {
            switch(offset)
            {
            case Tick: return tickEvent ? 1u : 0u;
            case Overflow: return ovrflwEvent ? 1u : 0u;
            case IntEnSet: case IntEnClr: case IntEn: return intEn;
            case EvtEn: case EvtEnSet: case EvtEnClr: return evtEn;
            case Counter: return (uint)counter.Value & Mask;
            case Prescaler: return prescaler;
            }
            if(offset >= Compare0Event && offset < Compare0Event + 4 * numberOfEvents)
            {
                return compareEvent[(offset - Compare0Event) / 4] ? 1u : 0u;
            }
            if(offset >= Cc0 && offset < Cc0 + 4 * numberOfEvents)
            {
                return cc[(offset - Cc0) / 4];
            }
            return 0;
        }

        public void WriteDoubleWord(long offset, uint value)
        {
            switch(offset)
            {
            case TaskStart: if((value & 1) != 0) { counter.Enabled = true; Reprogram(); } return;
            case TaskStop: if((value & 1) != 0) { counter.Enabled = false; } return;
            case TaskClear: if((value & 1) != 0) { counter.Value = 0; Reprogram(); } return;
            case TaskTrigOvrflw: if((value & 1) != 0) { counter.Value = 0xFFFFF0; Reprogram(); } return;
            case Tick: tickEvent = (value & 1) != 0; Update(); return;
            case Overflow: ovrflwEvent = (value & 1) != 0; Update(); return;
            case IntEnSet: intEn |= value & IntMask; Reprogram(); Update(); return;
            case IntEnClr: intEn &= ~value; Reprogram(); Update(); return;
            case IntEn: intEn = value & IntMask; Reprogram(); Update(); return;
            case EvtEn: evtEn = value & IntMask; Reprogram(); return;
            case EvtEnSet: evtEn |= value & IntMask; Reprogram(); return;
            case EvtEnClr: evtEn &= ~value; Reprogram(); return;
            case Prescaler:
                prescaler = value & 0xFFF;
                counter.Divider = (uint)prescaler + 1;
                return;
            }
            if(offset >= Compare0Event && offset < Compare0Event + 4 * numberOfEvents)
            {
                compareEvent[(offset - Compare0Event) / 4] = (value & 1) != 0;
                Update();
                return;
            }
            if(offset >= Cc0 && offset < Cc0 + 4 * numberOfEvents)
            {
                cc[(offset - Cc0) / 4] = value & Mask;
                Reprogram();
            }
        }

        public long Size => 0x1000;
        public GPIO IRQ { get; }
        public event Action<uint> EventTriggered;

        private bool TickWanted => ((intEn | evtEn) & 1) != 0;
        private bool OvrflwWanted => ((intEn | evtEn) & 2) != 0;

        // Called when COUNTER reaches the programmed compare: raise every event
        // due at this value, then aim the compare at the next one.
        private void OnStep()
        {
            var now = (uint)counter.Value & Mask;
            if(TickWanted)
            {
                tickEvent = true;
                if((evtEn & 1) != 0) EventTriggered?.Invoke((uint)Tick);
            }
            if(now == 0 && OvrflwWanted)
            {
                ovrflwEvent = true;
                if((evtEn & 2) != 0) EventTriggered?.Invoke((uint)Overflow);
            }
            for(var i = 0; i < numberOfEvents; i++)
            {
                if(cc[i] == now)
                {
                    compareEvent[i] = true;
                    if((evtEn & (1u << (16 + i))) != 0) EventTriggered?.Invoke((uint)(Compare0Event + 4 * i));
                }
            }
            Reprogram();
            Update();
        }

        private void Reprogram()
        {
            var now = (uint)counter.Value & Mask;
            uint best = Mask + 1;  // distance to the next due value, 1..2^24
            if(TickWanted) best = 1;
            if(OvrflwWanted) best = Math.Min(best, Distance(now, 0));
            for(var i = 0; i < numberOfEvents; i++)
            {
                best = Math.Min(best, Distance(now, cc[i]));
            }
            counter.Compare = (now + best) & Mask;
        }

        private static uint Distance(uint from, uint to)
        {
            var d = (to - from) & Mask;
            return d == 0 ? Mask + 1 : d;
        }

        private void Update()
        {
            var flag = tickEvent && (intEn & 1) != 0;
            flag |= ovrflwEvent && (intEn & 2) != 0;
            for(var i = 0; i < numberOfEvents; i++)
            {
                flag |= compareEvent[i] && (intEn & (1u << (16 + i))) != 0;
            }
            IRQ.Set(flag);
        }

        private readonly int numberOfEvents;
        private readonly ComparingTimer counter;
        private readonly uint[] cc;
        private readonly bool[] compareEvent;
        private bool tickEvent;
        private bool ovrflwEvent;
        private uint intEn;
        private uint evtEn;
        private uint prescaler;

        private const uint Mask = 0xFFFFFF;
        private const uint IntMask = 0x000F0003;
        private const ulong Frequency = 32768;

        private const long TaskStart = 0x000;
        private const long TaskStop = 0x004;
        private const long TaskClear = 0x008;
        private const long TaskTrigOvrflw = 0x00C;
        private const long Tick = 0x100;
        private const long Overflow = 0x104;
        private const long Compare0Event = 0x140;
        private const long IntEnSet = 0x304;
        private const long IntEnClr = 0x308;
        private const long IntEn = 0x300;
        private const long EvtEn = 0x340;
        private const long EvtEnSet = 0x344;
        private const long EvtEnClr = 0x348;
        private const long Counter = 0x504;
        private const long Prescaler = 0x508;
        private const long Cc0 = 0x540;
    }
}
