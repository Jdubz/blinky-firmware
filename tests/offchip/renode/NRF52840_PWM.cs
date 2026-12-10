// nRF52840 PWM (EasyDMA sequences) for Renode (blinky off-chip smoke test).
// Written from the nRF52840 Product Specification. Plays a sequence as a
// timed wait of CNT x (REFRESH+1) x COUNTERTOP PWM clocks (plus ENDDELAY),
// then raises SEQEND/PWMPERIODEND/LOOPSDONE and applies SHORTS. No pin
// output; the DMA buffer is not read. Events reach PPI (INRFEventProvider).
using System;
using System.Collections.Generic;

using Antmicro.Renode.Core;
using Antmicro.Renode.Peripherals.Bus;
using Antmicro.Renode.Peripherals.Timers;
using Antmicro.Renode.Time;

namespace Antmicro.Renode.Peripherals.Miscellaneous
{
    public class NRF52840_PWM : IDoubleWordPeripheral, IKnownSize, INRFEventProvider
    {
        public NRF52840_PWM(IMachine machine)
        {
            IRQ = new GPIO();
            seqTimer = new LimitTimer(machine.ClockSource, BaseHz, this, "seq", limit: 1, enabled: false, eventEnabled: true,
                workMode: WorkMode.OneShot);
            seqTimer.LimitReached += OnSequenceEnd;
            Reset();
        }

        public void Reset()
        {
            regs.Clear();
            for(var i = 0; i < 4; i++) regs[PselOut0 + 4 * i] = 0xFFFFFFFF;
            seqTimer.Enabled = false;
            playing = -1;
            loopsLeft = 0;
            intEn = 0;
            IRQ.Unset();
        }

        public uint ReadDoubleWord(long offset)
        {
            if(offset == IntEn || offset == IntEnSet || offset == IntEnClr) return intEn;
            return regs.TryGetValue(offset, out var v) ? v : 0;
        }

        public void WriteDoubleWord(long offset, uint value)
        {
            var trigger = (value & 1) != 0;
            switch(offset)
            {
            case TaskStop: if(trigger) Stop(); return;
            case TaskSeqStart0: if(trigger) Start(0, fresh: true); return;
            case TaskSeqStart1: if(trigger) Start(1, fresh: true); return;
            case TaskNextStep: return;
            case IntEn: intEn = value; Update(); return;
            case IntEnSet: intEn |= value; Update(); return;
            case IntEnClr: intEn &= ~value; Update(); return;
            }
            regs[offset] = value;
            if(offset >= EvStopped && offset <= EvLoopsDone) Update();
            if(offset == Enable && (value & 1) == 0) { seqTimer.Enabled = false; playing = -1; }
        }

        public long Size => 0x1000;
        public GPIO IRQ { get; }
        public event Action<uint> EventTriggered;

        private uint Get(long o) => regs.TryGetValue(o, out var v) ? v : 0;

        private void Start(int seq, bool fresh)
        {
            if((Get(Enable) & 1) == 0) return;
            if(fresh) loopsLeft = Get(Loop) & 0xFFFF;
            playing = seq;
            Raise(seq == 0 ? EvSeqStarted0 : EvSeqStarted1, (uint)(seq == 0 ? 1 << 2 : 1 << 3));
            var b = seq == 0 ? Seq0 : Seq1;
            var cnt = (ulong)(Get(b + 4) & 0x7FFF);
            var refresh = (ulong)(Get(b + 8) & 0xFFFFFF);
            var endDelay = (ulong)(Get(b + 12) & 0xFFFFFF);
            var top = (ulong)Math.Max(3u, Get(CounterTop) & 0x7FFF);
            var periods = Math.Max(1UL, cnt * (refresh + 1) + endDelay);
            var clocks = periods * top * ((Get(Mode) & 1) != 0 ? 2UL : 1UL);
            seqTimer.Enabled = false;
            seqTimer.Divider = 1u << (int)(Get(Prescaler) & 7);
            seqTimer.Limit = clocks;
            seqTimer.Value = 0;
            seqTimer.Enabled = true;
        }

        private void OnSequenceEnd()
        {
            var seq = playing;
            if(seq < 0) return;
            Raise(seq == 0 ? EvSeqEnd0 : EvSeqEnd1, (uint)(seq == 0 ? 1 << 4 : 1 << 5));
            Raise(EvPwmPeriodEnd, 1u << 6);
            var shorts = Get(Shorts);
            if((seq == 0 && (shorts & 1) != 0) || (seq == 1 && (shorts & 2) != 0))
            {
                Stop();
                return;
            }
            if(loopsLeft == 0)
            {
                playing = -1;  // holds the last value until stopped
                return;
            }
            if(seq == 0)
            {
                Start(1, fresh: false);
                return;
            }
            if(--loopsLeft > 0)
            {
                Start(0, fresh: false);
                return;
            }
            Raise(EvLoopsDone, 1u << 7);
            playing = -1;
            if((shorts & (1u << 4)) != 0) Stop();
            else if((shorts & (1u << 2)) != 0) Start(0, fresh: true);
            else if((shorts & (1u << 3)) != 0) Start(1, fresh: true);
        }

        private void Stop()
        {
            seqTimer.Enabled = false;
            playing = -1;
            Raise(EvStopped, 1u << 1);
        }

        private void Raise(long ev, uint intBit)
        {
            regs[ev] = 1;
            EventTriggered?.Invoke((uint)ev);
            Update();
        }

        private void Update()
        {
            var flag = false;
            foreach(var kv in EventBits)
            {
                if((intEn & (1u << kv.Value)) != 0 && Get(kv.Key) != 0) flag = true;
            }
            IRQ.Set(flag);
        }

        private readonly Dictionary<long, uint> regs = new Dictionary<long, uint>();
        private readonly LimitTimer seqTimer;
        private int playing;
        private uint loopsLeft;
        private uint intEn;

        private const ulong BaseHz = 16000000;
        private const long TaskStop = 0x004;
        private const long TaskSeqStart0 = 0x008;
        private const long TaskSeqStart1 = 0x00C;
        private const long TaskNextStep = 0x010;
        private const long EvStopped = 0x104;
        private const long EvSeqStarted0 = 0x108;
        private const long EvSeqStarted1 = 0x10C;
        private const long EvSeqEnd0 = 0x110;
        private const long EvSeqEnd1 = 0x114;
        private const long EvPwmPeriodEnd = 0x118;
        private const long EvLoopsDone = 0x11C;
        private const long Shorts = 0x200;
        private const long IntEn = 0x300;
        private const long IntEnSet = 0x304;
        private const long IntEnClr = 0x308;
        private const long Enable = 0x500;
        private const long Mode = 0x504;
        private const long CounterTop = 0x508;
        private const long Prescaler = 0x50C;
        private const long Loop = 0x514;
        private const long Seq0 = 0x520;
        private const long Seq1 = 0x540;
        private const long PselOut0 = 0x560;

        private static readonly Dictionary<long, int> EventBits = new Dictionary<long, int>
        {
            { EvStopped, 1 }, { EvSeqStarted0, 2 }, { EvSeqStarted1, 3 }, { EvSeqEnd0, 4 }, { EvSeqEnd1, 5 },
            { EvPwmPeriodEnd, 6 }, { EvLoopsDone, 7 },
        };
    }
}
