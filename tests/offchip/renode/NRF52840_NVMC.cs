// Minimal nRF52840 NVMC model for Renode (blinky off-chip smoke test).
// Flash is MappedMemory, so writes land directly; this model only makes
// READY read 1 and turns the erase registers into 0xFF fills.
using Antmicro.Renode.Core;
using Antmicro.Renode.Core.Structure.Registers;
using Antmicro.Renode.Peripherals.Bus;
using Antmicro.Renode.Logging;

namespace Antmicro.Renode.Peripherals.Miscellaneous
{
    public class NRF52840_NVMC : BasicDoubleWordPeripheral, IKnownSize
    {
        public NRF52840_NVMC(IMachine machine, ulong flashSize = 0x100000) : base(machine)
        {
            this.flashSize = flashSize;
            Registers.Ready.Define(this).WithFlag(0, FieldMode.Read, valueProviderCallback: _ => true, name: "READY").WithReservedBits(1, 31);
            Registers.ReadyNext.Define(this).WithFlag(0, FieldMode.Read, valueProviderCallback: _ => true, name: "READYNEXT").WithReservedBits(1, 31);
            Registers.Config.Define(this).WithValueField(0, 2, name: "WEN").WithReservedBits(2, 30);
            Registers.ErasePage.Define(this).WithValueField(0, 32, FieldMode.Write, writeCallback: (_, v) => ErasePage((ulong)v), name: "ERASEPAGE");
            Registers.EraseAll.Define(this).WithFlag(0, FieldMode.Write, writeCallback: (_, v) => { if(v) { for(ulong a = 0; a < this.flashSize; a += PageSize) ErasePage(a); } }, name: "ERASEALL").WithReservedBits(1, 31);
            Registers.ErasePcr0.Define(this).WithValueField(0, 32, FieldMode.Write, writeCallback: (_, v) => ErasePage((ulong)v), name: "ERASEPCR0");
            Registers.EraseUicr.Define(this).WithFlag(0, FieldMode.Write, name: "ERASEUICR").WithReservedBits(1, 31);
            Registers.ErasePagePartial.Define(this).WithValueField(0, 32, FieldMode.Write, writeCallback: (_, v) => ErasePage((ulong)v), name: "ERASEPAGEPARTIAL");
            Registers.ErasePagePartialCfg.Define(this).WithValueField(0, 7, name: "DURATION").WithReservedBits(7, 25);
            Registers.ICacheCnf.Define(this).WithValueField(0, 32, name: "ICACHECNF");
            Registers.IHit.Define(this).WithValueField(0, 32, name: "IHIT");
            Registers.IMiss.Define(this).WithValueField(0, 32, name: "IMISS");
        }

        public long Size => 0x1000;

        private void ErasePage(ulong addr)
        {
            addr &= ~(PageSize - 1);
            if(addr >= flashSize)
            {
                this.Log(LogLevel.Warning, "ERASEPAGE outside flash: 0x{0:X}", addr);
                return;
            }
            var ff = new byte[PageSize];
            for(var i = 0; i < ff.Length; i++) ff[i] = 0xFF;
            machine.GetSystemBus(this).WriteBytes(ff, addr);
            this.Log(LogLevel.Debug, "erased page 0x{0:X}", addr);
        }

        private readonly ulong flashSize;
        private const ulong PageSize = 0x1000;

        private enum Registers
        {
            Ready = 0x400,
            ReadyNext = 0x408,
            Config = 0x504,
            ErasePage = 0x508,
            EraseAll = 0x50C,
            ErasePcr0 = 0x510,
            EraseUicr = 0x514,
            ErasePagePartial = 0x518,
            ErasePagePartialCfg = 0x51C,
            ICacheCnf = 0x540,
            IHit = 0x548,
            IMiss = 0x54C,
        }
    }
}
