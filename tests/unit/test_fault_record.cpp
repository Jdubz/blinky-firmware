/**
 * FaultRecord (blinky-things/core/boot/FaultRecord.h): what the nRF52840's HardFault handler leaves
 * for the next boot (hal/nrf52840/FaultCapture.cpp), and what `json info` lastFault reports.
 *
 * The handler itself (naked asm, the stacked frame, the reset) runs only on the chip; checked here:
 *   - a sealed record is valid, and its CRC is the standard CRC-32 (the "123456789" check value);
 *   - power-on RAM is never taken for one: zeros, 0xFF, random words, a right magic with a wrong
 *     CRC, any single flipped bit, an unterminated task name;
 *   - invalidate() (the boot's clear) makes it invalid, so one fault is reported by one boot;
 *   - the json value is one well-formed object with every field, hex registers, and a task name
 *     made safe for JSON whatever bytes the handler copied from a TCB;
 *   - the log line carries the PC and the task and fits the sketch's buffer.
 *
 * Build and run (as CI, pr-validation.yml "Fault record"):
 *   g++ -std=c++17 -Wall -Wextra -Werror -O1 -g -fsanitize=undefined,address -fno-sanitize-recover=all \
 *     -Iblinky-things tests/unit/test_fault_record.cpp -o build/test_fault_record && build/test_fault_record
 */
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>

#include "core/boot/FaultRecord.h"

static int g_total = 0;
static int g_failed = 0;
#define CHECK(cond)                                                     \
    do {                                                                \
        g_total++;                                                      \
        if (!(cond)) {                                                  \
            g_failed++;                                                 \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                               \
    } while (0)

// json info's Print, collecting what printJson writes.
struct StrOut {
    std::string s;
    void print(const char* p) { s += p; }
};
static std::string json(const FaultRecord& r) {
    StrOut o;
    r.printJson(o);
    return o.s;
}

static FaultRecord sample() {
    FaultRecord r;
    std::memset(&r, 0, sizeof(r));
    r.pc = 0x00036A12;
    r.lr = 0x000365FD;
    r.xpsr = 0x61000000;
    r.sp = 0x2001F0A8;
    r.excReturn = 0xFFFFFFED;
    r.cfsr = 0x00008200;   // BFARVALID | PRECISERR
    r.hfsr = 0x40000000;   // FORCED
    r.mmfar = 0xE000EDF8;
    r.bfar = 0x20040010;
    r.uptimeMs = 123456;
    r.frameOk = 1;
    std::strcpy(r.task, "audio");
    r.seal();
    return r;
}

static void testCrc() {
    const char* s = "123456789";
    CHECK(FaultRecord::crc32(reinterpret_cast<const uint8_t*>(s), 9) == 0xCBF43926UL);
}

static void testSealAndInvalidate() {
    FaultRecord r = sample();
    CHECK(r.valid());
    CHECK(r.magic == FaultRecord::MAGIC);
    r.invalidate();
    CHECK(!r.valid());
}

static void testPowerOnRamRejected() {
    FaultRecord r;
    std::memset(&r, 0, sizeof(r));
    CHECK(!r.valid());
    std::memset(&r, 0xFF, sizeof(r));
    CHECK(!r.valid());
    std::mt19937 rng(7);
    int accepted = 0;
    for (int i = 0; i < 100000; i++) {
        uint32_t w[16];
        for (auto& x : w) x = rng();
        std::memcpy(&r, w, sizeof(r));
        accepted += r.valid();
        r.magic = FaultRecord::MAGIC;   // the magic alone is not enough
        accepted += r.valid();
    }
    CHECK(accepted == 0);
}

static void testEveryBitFlipRejected() {
    const FaultRecord good = sample();
    int accepted = 0;
    for (size_t byte = 0; byte < sizeof(good); byte++) {
        for (int bit = 0; bit < 8; bit++) {
            FaultRecord r = good;
            reinterpret_cast<uint8_t*>(&r)[byte] ^= static_cast<uint8_t>(1u << bit);
            accepted += r.valid();
        }
    }
    CHECK(accepted == 0);
}

static void testUnterminatedNameRejected() {
    FaultRecord r = sample();
    std::memset(r.task, 'x', sizeof(r.task));   // a record sealed by other code with no NUL
    r.magic = FaultRecord::MAGIC;
    r.crc = r.computeCrc();
    CHECK(!r.valid());
    r.seal();   // seal() terminates it
    CHECK(r.valid());
    CHECK(std::strlen(r.task) == FaultRecord::TASK_LEN - 1);
}

static void testJson() {
    const FaultRecord r = sample();
    const std::string j = json(r);
    CHECK(j.front() == '{' && j.back() == '}');
    CHECK(j.find("\"pc\":\"0x00036A12\"") != std::string::npos);
    CHECK(j.find("\"lr\":\"0x000365FD\"") != std::string::npos);
    CHECK(j.find("\"xpsr\":\"0x61000000\"") != std::string::npos);
    CHECK(j.find("\"sp\":\"0x2001F0A8\"") != std::string::npos);
    CHECK(j.find("\"excReturn\":\"0xFFFFFFED\"") != std::string::npos);
    CHECK(j.find("\"cfsr\":\"0x00008200\"") != std::string::npos);
    CHECK(j.find("\"hfsr\":\"0x40000000\"") != std::string::npos);
    CHECK(j.find("\"mmfar\":\"0xE000EDF8\"") != std::string::npos);
    CHECK(j.find("\"bfar\":\"0x20040010\"") != std::string::npos);
    CHECK(j.find("\"uptimeMs\":123456") != std::string::npos);
    CHECK(j.find("\"frameOk\":true") != std::string::npos);
    CHECK(j.find("\"task\":\"audio\"") != std::string::npos);

    // The longest values everywhere are never cut (every register 0xFFFFFFFF, a full name).
    FaultRecord w;
    std::memset(&w, 0xFF, sizeof(w));
    std::memset(w.task, 'a', sizeof(w.task));
    w.seal();
    const std::string k = json(w);
    CHECK(k == "{\"pc\":\"0xFFFFFFFF\",\"lr\":\"0xFFFFFFFF\",\"xpsr\":\"0xFFFFFFFF\",\"sp\":\"0xFFFFFFFF\","
               "\"excReturn\":\"0xFFFFFFFF\",\"cfsr\":\"0xFFFFFFFF\",\"hfsr\":\"0xFFFFFFFF\","
               "\"mmfar\":\"0xFFFFFFFF\",\"bfar\":\"0xFFFFFFFF\",\"uptimeMs\":4294967295,\"frameOk\":true,"
               "\"task\":\"aaaaaaaaaaa\"}");
}

static void testTaskNameMadeSafe() {
    FaultRecord r = sample();
    const char bad[] = {'a', '"', '\\', 0x01, char(0xC3), 'z', 0};
    std::memcpy(r.task, bad, sizeof(bad));
    r.seal();
    CHECK(json(r).find("\"task\":\"a????z\"") != std::string::npos);

    std::memset(r.task, 0, sizeof(r.task));   // no task (the handle wasn't in RAM)
    r.frameOk = 0;
    r.seal();
    CHECK(json(r).find("\"task\":\"\"") != std::string::npos);
    CHECK(json(r).find("\"frameOk\":false") != std::string::npos);
}

static void testLogLine() {
    const FaultRecord r = sample();
    char line[224];   // the sketch's buffer (blinky-things.ino)
    const size_t n = r.formatLog(line, sizeof(line));
    const std::string s(line);
    CHECK(n == s.size() && n < sizeof(line) - 1);
    CHECK(s.rfind("[FAULT] ", 0) == 0);
    CHECK(s.find("pc=0x00036A12") != std::string::npos);
    CHECK(s.find("task=audio") != std::string::npos);

    FaultRecord w;
    std::memset(&w, 0xFF, sizeof(w));
    std::memset(w.task, 'a', sizeof(w.task));
    w.seal();
    CHECK(w.formatLog(line, sizeof(line)) < sizeof(line) - 1);
}

int main() {
    testCrc();
    testSealAndInvalidate();
    testPowerOnRamRejected();
    testEveryBitFlipRejected();
    testUnterminatedNameRejected();
    testJson();
    testTaskNameMadeSafe();
    testLogLine();
    std::printf("%d/%d checks passed\n", g_total - g_failed, g_total);
    return g_failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
