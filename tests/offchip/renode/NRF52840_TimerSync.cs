// nRF52840 TIMER for Renode (blinky off-chip smoke test), written from the
// nRF52840 Product Specification. Renode 1.17.1's NRF52840_Timer has no
// SHORTS or BITMODE, which the S140 SoftDevice's scheduler relies on (its
// flash jobs never complete without them). One ComparingTimer is the
// counter; its compare is aimed at the nearest CC so every COMPARE event
// lands on its counter value. Counter mode counts TASKS_COUNT writes.
using System;

using Antmicro.Renode.Core;
using Antmicro.Renode.Peripherals.Bus;
using Antmicro.Renode.Peripherals.Miscellaneous;
using Antmicro.Renode.Time;

namespace Antmicro.Renode.Peripherals.Timers
{
    public class NRF52840_TimerSync : IDoubleWordPeripheral, IKnownSize, INRFEventProvider
    {
        public NRF52840_TimerSync(IMachine machine, int numberOfEvents)
        {
            IRQ = new GPIO();
            this.numberOfEvents = numberOfEvents;
            cc = new uint[numberOfEvents];
            compareEvent = new bool[numberOfEvents];
            counter = new ComparingTimer(machine.ClockSource, BaseHz, this, "counter", limit: 0xFFFFFFFF, compare: 0xFFFFFFFF,
                enabled: false, eventEnabled: true, workMode: WorkMode.Periodic);
            counter.CompareReached += () => OnValue((uint)counter.Value & Mask);
            Reset();
        }

        public void Reset()
        {
            counter.Reset();
            counter.Enabled = false;
            running = false;
            for(var i = 0; i < numberOfEvents; i++) { cc[i] = 0; compareEvent[i] = false; }
            shorts = 0;
            intEn = 0;
            mode = 0;
            bitMode = 0;
            prescaler = 4;
            countValue = 0;
            ApplyClock();
            IRQ.Unset();
        }

        public uint ReadDoubleWord(long offset)
        {
            switch(offset)
            {
            case Shorts: return shorts;
            case IntEnSet: case IntEnClr: return intEn;
            case Mode: return mode;
            case BitMode: return bitMode;
            case Prescaler: return prescaler;
            }
            if(offset >= EvCompare0 && offset < EvCompare0 + 4 * numberOfEvents)
                return compareEvent[(offset - EvCompare0) / 4] ? 1u : 0u;
            if(offset >= Cc0 && offset < Cc0 + 4 * numberOfEvents)
                return cc[(offset - Cc0) / 4];
            return 0;
        }

        public void WriteDoubleWord(long offset, uint value)
        {
            var trigger = (value & 1) != 0;
            switch(offset)
            {
            case TaskStart: if(trigger) { running = true; ApplyClock(); } return;
            case TaskStop: if(trigger) { running = false; ApplyClock(); } return;
            // SHUTDOWN powers the timer down: it stops and its counter resets (the
            // SoftDevice reuses TIMER0 per timeslot relying on this).
            case TaskShutdown: if(trigger) { running = false; SetValue(0); ApplyClock(); } return;
            case TaskCount:
                if(trigger && running && mode != 0)
                {
                    countValue = (countValue + 1) & Mask;
                    OnValue(countValue);
                }
                return;
            case TaskClear: if(trigger) { SetValue(0); } return;
            case Shorts: shorts = value & 0x3F3F; return;
            case IntEnSet: intEn |= value & (0x3Fu << 16); Update(); return;
            case IntEnClr: intEn &= ~value; Update(); return;
            case Mode: mode = value & 3; ApplyClock(); return;
            case BitMode:
            {
                var v = Value;
                bitMode = value & 3;
                SetValue(v & Mask);
                return;
            }
            case Prescaler: prescaler = value & 0xF; ApplyClock(); return;
            }
            if(offset >= TaskCapture0 && offset < TaskCapture0 + 4 * numberOfEvents)
            {
                if(trigger) cc[(offset - TaskCapture0) / 4] = Value;
                Reprogram();
                return;
            }
            if(offset >= EvCompare0 && offset < EvCompare0 + 4 * numberOfEvents)
            {
                compareEvent[(offset - EvCompare0) / 4] = trigger;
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

        private uint Mask
        {
            get
            {
                switch(bitMode)
                {
                case 1: return 0xFF;
                case 2: return 0xFFFFFF;
                case 3: return 0xFFFFFFFF;
                default: return 0xFFFF;
                }
            }
        }

        private uint Value => mode == 0 ? (uint)counter.Value & Mask : countValue;

        private void SetValue(uint v)
        {
            if(mode == 0) counter.Value = v;
            else countValue = v;
            Reprogram();
        }

        private void ApplyClock()
        {
            counter.Enabled = false;
            counter.Divider = 1u << (int)Math.Min(prescaler, 9u);
            counter.Enabled = running && mode == 0;
            Reprogram();
        }

        private void OnValue(uint now)
        {
            var clear = false;
            var stop = false;
            for(var i = 0; i < numberOfEvents; i++)
            {
                if(cc[i] != now) continue;
                compareEvent[i] = true;
                EventTriggered?.Invoke((uint)(EvCompare0 + 4 * i));
                clear |= (shorts & (1u << i)) != 0;
                stop |= (shorts & (1u << (8 + i))) != 0;
            }
            if(stop)
            {
                running = false;
                counter.Enabled = false;
            }
            if(clear)
            {
                if(mode == 0) counter.Value = 0;
                else countValue = 0;
            }
            Reprogram();
            Update();
        }

        private void Reprogram()
        {
            if(mode != 0) return;
            // The inner counter always runs 32 bits wide; BITMODE only masks it
            // (2^32 is a multiple of every narrower wrap).
            var mask = (ulong)Mask;
            var abs = counter.Value;
            var now = abs & mask;
            var best = mask + 1;
            for(var i = 0; i < numberOfEvents; i++)
            {
                var d = ((ulong)cc[i] - now) & mask;
                if(d == 0) d = mask + 1;
                best = Math.Min(best, d);
            }
            counter.Compare = (abs + best) & 0xFFFFFFFFUL;
        }

        private void Update()
        {
            var flag = false;
            for(var i = 0; i < numberOfEvents; i++)
                flag |= compareEvent[i] && (intEn & (1u << (16 + i))) != 0;
            IRQ.Set(flag);
        }

        private readonly int numberOfEvents;
        private readonly ComparingTimer counter;
        private readonly uint[] cc;
        private readonly bool[] compareEvent;
        private bool running;
        private uint shorts;
        private uint intEn;
        private uint mode;
        private uint bitMode;
        private uint prescaler;
        private uint countValue;

        private const ulong BaseHz = 16000000;
        private const long TaskStart = 0x000;
        private const long TaskStop = 0x004;
        private const long TaskCount = 0x008;
        private const long TaskClear = 0x00C;
        private const long TaskShutdown = 0x010;
        private const long TaskCapture0 = 0x040;
        private const long EvCompare0 = 0x140;
        private const long Shorts = 0x200;
        private const long IntEnSet = 0x304;
        private const long IntEnClr = 0x308;
        private const long Mode = 0x504;
        private const long BitMode = 0x508;
        private const long Prescaler = 0x510;
        private const long Cc0 = 0x540;
    }
}
