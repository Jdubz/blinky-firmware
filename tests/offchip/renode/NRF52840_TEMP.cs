// nRF52840 TEMP for Renode (blinky off-chip smoke test): START gives an
// immediate DATARDY with 25.00 C (TEMP = 100 in 0.25 C steps).
using Antmicro.Renode.Core;
using Antmicro.Renode.Peripherals.Bus;

namespace Antmicro.Renode.Peripherals.Miscellaneous
{
    public class NRF52840_TEMP : IDoubleWordPeripheral, IKnownSize
    {
        public NRF52840_TEMP(IMachine machine)
        {
            IRQ = new GPIO();
        }

        public long Size => 0x1000;
        public GPIO IRQ { get; }

        public uint ReadDoubleWord(long offset)
        {
            switch(offset)
            {
            case 0x100: return dataReady ? 1u : 0u;
            case 0x304: case 0x308: return intEn;
            case 0x508: return 100;
            }
            return 0;
        }

        public void WriteDoubleWord(long offset, uint value)
        {
            switch(offset)
            {
            case 0x000: if((value & 1) != 0) dataReady = true; break;
            case 0x100: dataReady = (value & 1) != 0; break;
            case 0x304: intEn |= value & 1; break;
            case 0x308: intEn &= ~value; break;
            }
            IRQ.Set(dataReady && (intEn & 1) != 0);
        }

        public void Reset()
        {
            dataReady = false;
            intEn = 0;
            IRQ.Unset();
        }

        private bool dataReady;
        private uint intEn;
    }
}
