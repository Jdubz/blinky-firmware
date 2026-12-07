// The nRF52840's HardFault capture: see FaultCapture.h. Compiled through BlinkyImplementations.h.
#include "FaultCapture.h"

#ifdef BLINKY_PLATFORM_NRF52840

#include <Arduino.h>
#include <string.h>

extern "C" {
extern uint32_t __HeapLimit[];   // the linker script's (cores/nRF5/linker/nrf52_common.ld)
void blinky_hardfault_capture(const uint32_t* frame, uint32_t excReturn) __attribute__((used, noreturn));
}

namespace nrf52840 {
namespace {

constexpr uint32_t kRamStart = 0x20000000UL;
constexpr uint32_t kRamEnd = 0x20040000UL;   // 256 KB
constexpr uint32_t kSlotBelowHeapLimit = 4096;

inline FaultRecord* slot() {
    return reinterpret_cast<FaultRecord*>(
        (reinterpret_cast<uintptr_t>(__HeapLimit) - kSlotBelowHeapLimit) & ~static_cast<uintptr_t>(7));
}

// [p, p + n) inside RAM and word-aligned: safe to read from the fault handler (no bus fault).
inline bool inRam(uint32_t p, uint32_t n) {
    return (p & 3u) == 0 && p >= kRamStart && p <= kRamEnd - n;
}

FaultRecord taken_;
bool haveTaken_ = false;

}  // namespace

bool FaultCapture::takeAtBoot() {
    FaultRecord* const s = slot();
    if (!s->valid()) return false;
    memcpy(&taken_, s, sizeof(taken_));
    s->invalidate();
    haveTaken_ = true;
    return true;
}

const FaultRecord* FaultCapture::last() { return haveTaken_ ? &taken_ : nullptr; }

}  // namespace nrf52840

// From the handler, on the MSP. Reads only what it has checked is RAM or a system register, so
// it can't fault again (a fault here would lock the core up: a LOCKUP reset, which the crash-
// loop detector counts, unlike the soft reset the core's handler always made).
extern "C" void blinky_hardfault_capture(const uint32_t* frame, uint32_t excReturn) {
    using nrf52840::FaultRecord;
    FaultRecord* const r = nrf52840::slot();
    memset(r, 0, sizeof(*r));
    const uint32_t sp = reinterpret_cast<uint32_t>(frame);
    r->sp = sp;
    r->excReturn = excReturn;
    if (nrf52840::inRam(sp, 32)) {   // the basic frame: r0 r1 r2 r3 r12 lr pc xpsr
        r->lr = frame[5];
        r->pc = frame[6];
        r->xpsr = frame[7];
        r->frameOk = 1;
    }
    r->cfsr = SCB->CFSR;
    r->hfsr = SCB->HFSR;
    r->mmfar = SCB->MMFAR;
    r->bfar = SCB->BFAR;
    r->uptimeMs = millis();
    // The running task's name, from its TCB only if the handle and the name are in RAM: a stack
    // overflow can leave the TCB itself overwritten.
    TaskHandle_t const t = xTaskGetCurrentTaskHandle();
    if (t && nrf52840::inRam(reinterpret_cast<uint32_t>(t), 4)) {
        const char* const name = pcTaskGetName(t);
        const uint32_t np = reinterpret_cast<uint32_t>(name);
        if (np >= nrf52840::kRamStart && np <= nrf52840::kRamEnd - FaultRecord::TASK_LEN) {
            for (size_t i = 0; i < FaultRecord::TASK_LEN - 1 && name[i]; i++) r->task[i] = name[i];
        }
    }
    r->seal();
    // As the core's handler: a soft reset.
    __DSB();
    NVIC_SystemReset();
    for (;;) {
    }
}

// Replaces the core's (debug.cpp's, and the startup file's weak default). EXC_RETURN bit 2 says
// which stack the faulting context used: the stacked frame is at that stack pointer.
extern "C" __attribute__((naked)) void HardFault_Handler(void) {
    __asm volatile(
        "tst lr, #4                    \n"
        "ite eq                        \n"
        "mrseq r0, msp                 \n"
        "mrsne r0, psp                 \n"
        "mov r1, lr                    \n"
        "b blinky_hardfault_capture    \n");
}

#endif  // BLINKY_PLATFORM_NRF52840
