#pragma once

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

/**
 * FaultRecord — what a CPU fault leaves for the next boot (the nRF52840's HardFault handler,
 * hal/nrf52840/FaultCapture.cpp; written once for every platform, host-tested in
 * tests/unit/test_fault_record.cpp).
 *
 * The fault handler fills one in RAM that the reset keeps, seals it (magic + CRC-32) and
 * resets the chip as before. The next boot takes it (valid() only: power-on RAM is random),
 * clears the RAM copy, logs one `[FAULT]` line and reports it as `json info` lastFault until
 * the next reset. Nothing else reads it: no policy (BootGuard, CrashLoopDetector) changes.
 *
 * Fields (Cortex-M4 names, ARMv7-M ARM B1.5.6 and B3.2.15):
 *   pc, lr, xpsr   the faulting context's stacked PC, LR and xPSR (0 when the stack pointer
 *                  was outside RAM: frameOk false)
 *   sp             that context's stack pointer when the fault was taken (the stacked frame's
 *                  address): MSP for a handler, PSP for a task
 *   excReturn      the handler's EXC_RETURN (bit 2: the task stack; bit 4 clear: FPU frame)
 *   cfsr, hfsr     SCB->CFSR (MMFSR | BFSR << 8 | UFSR << 16), SCB->HFSR
 *   mmfar, bfar    SCB->MMFAR, SCB->BFAR (meaningful only with CFSR MMARVALID / BFARVALID)
 *   uptimeMs       millis() at the fault
 *   task           the running FreeRTOS task's name (empty if its handle was not in RAM)
 */
struct FaultRecord {
    static constexpr uint32_t MAGIC = 0xFA017C0DUL;
    static constexpr size_t TASK_LEN = 12;   // configMAX_TASK_NAME_LEN on both cores is <= 16

    uint32_t magic;
    uint32_t pc, lr, xpsr, sp, excReturn;
    uint32_t cfsr, hfsr, mmfar, bfar;
    uint32_t uptimeMs;
    uint32_t frameOk;            // 1: pc / lr / xpsr were read from the stacked frame
    char task[TASK_LEN];         // NUL-terminated
    uint32_t crc;                // CRC-32 (IEEE, reflected) over every byte before it

    // CRC-32/ISO-HDLC, bitwise (no table: the fault handler runs it, and it's 64 bytes).
    static uint32_t crc32(const uint8_t* p, size_t n) {
        uint32_t c = 0xFFFFFFFFUL;
        for (size_t i = 0; i < n; i++) {
            c ^= p[i];
            for (int k = 0; k < 8; k++) c = (c & 1u) ? (c >> 1) ^ 0xEDB88320UL : (c >> 1);
        }
        return ~c;
    }
    uint32_t computeCrc() const {
        return crc32(reinterpret_cast<const uint8_t*>(this), offsetof(FaultRecord, crc));
    }
    void seal() {
        magic = MAGIC;
        task[TASK_LEN - 1] = '\0';
        crc = computeCrc();
    }
    bool valid() const { return magic == MAGIC && task[TASK_LEN - 1] == '\0' && crc == computeCrc(); }
    void invalidate() { magic = 0; crc = 0; }

    // The `json info` value (an object; the caller prints null when there is none). Addresses
    // and registers as hex strings, as a map file and the ARM manual write them. Printed piece by
    // piece (json info runs on the loop task: no 256 B buffer on its stack). Out: print(const char*).
    template <class Out>
    void printJson(Out& out) const {
        const char* const keys[] = {"pc", "lr", "xpsr", "sp", "excReturn", "cfsr", "hfsr", "mmfar", "bfar"};
        const uint32_t vals[] = {pc, lr, xpsr, sp, excReturn, cfsr, hfsr, mmfar, bfar};
        char b[32];   // the longest piece: ,"excReturn":"0xFFFFFFFF" (25)
        for (size_t i = 0; i < sizeof(vals) / sizeof(vals[0]); i++) {
            snprintf(b, sizeof(b), "%s\"%s\":\"0x%08lX\"", i ? "," : "{", keys[i], (unsigned long)vals[i]);
            out.print(b);
        }
        snprintf(b, sizeof(b), ",\"uptimeMs\":%lu", (unsigned long)uptimeMs);
        out.print(b);
        out.print(frameOk ? ",\"frameOk\":true,\"task\":\"" : ",\"frameOk\":false,\"task\":\"");
        out.print(safeTask());
        out.print("\"}");
    }

    // The boot log's line (one write, the caller adds the newline).
    size_t formatLog(char* b, size_t n) const {
        const int w = snprintf(b, n,
                               "[FAULT] HardFault before this boot: pc=0x%08lX lr=0x%08lX xpsr=0x%08lX sp=0x%08lX "
                               "cfsr=0x%08lX hfsr=0x%08lX mmfar=0x%08lX bfar=0x%08lX task=%s at %lu ms",
                               (unsigned long)pc, (unsigned long)lr, (unsigned long)xpsr, (unsigned long)sp,
                               (unsigned long)cfsr, (unsigned long)hfsr, (unsigned long)mmfar, (unsigned long)bfar,
                               safeTask()[0] ? safeTask() : "?", (unsigned long)uptimeMs);
        return w < 0 ? 0 : ((size_t)w < n ? (size_t)w : n - 1);
    }

private:
    // The name as printable JSON-safe ASCII (the handler copies bytes from a TCB it can't trust).
    const char* safeTask() const {
        static char s[TASK_LEN];
        size_t i = 0;
        for (; i < TASK_LEN - 1 && task[i]; i++) {
            const char c = task[i];
            s[i] = (c >= 0x20 && c < 0x7F && c != '"' && c != '\\') ? c : '?';
        }
        s[i] = '\0';
        return s;
    }
};

static_assert(sizeof(FaultRecord) == 64, "FaultRecord: 16 words, the handler writes it with no padding");
static_assert(offsetof(FaultRecord, crc) == 60, "the CRC covers everything before it");
