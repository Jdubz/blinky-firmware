// Plain register storage for nRF52840 blocks the blinky smoke test only needs
// to accept writes (blinky off-chip smoke test): MWU (the SoftDevice's memory
// watch), USBD (no USB host is modelled). `setOffset`/`setMask` force bits to
// read set, e.g. USBD EVENTCAUSE.READY so TinyUSB's enable wait finishes.
using Antmicro.Renode.Core;
using Antmicro.Renode.Peripherals.Bus;

namespace Antmicro.Renode.Peripherals.Miscellaneous
{
    public class NRF52840_RegisterStub : IDoubleWordPeripheral, IKnownSize
    {
        public NRF52840_RegisterStub(IMachine machine, long setOffset = -1, uint setMask = 0)
        {
            this.setOffset = setOffset;
            this.setMask = setMask;
        }

        public long Size => 0x1000;

        public uint ReadDoubleWord(long offset)
        {
            var v = regs[(offset & 0xFFF) >> 2];
            return offset == setOffset ? v | setMask : v;
        }

        public void WriteDoubleWord(long offset, uint value)
        {
            regs[(offset & 0xFFF) >> 2] = value;
        }

        public void Reset()
        {
            regs = new uint[0x400];
        }

        private uint[] regs = new uint[0x400];
        private readonly long setOffset;
        private readonly uint setMask;
    }
}
