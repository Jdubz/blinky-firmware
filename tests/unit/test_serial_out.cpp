/**
 * SerialOut on the ESP32-S3 (blinky-things/inputs/SerialOut.cpp, UsbLinkGate.h) — native C++.
 *
 * The real SerialOut.cpp against a fake HWCDC (tests/unit/serial_out_host/Arduino.h): fake time,
 * a 256-byte HWCDC ring the fake host empties while it reads, and a scripted
 * HWCDC::isConnected() flag. On the chip that flag reads "disconnected" for milliseconds at a
 * time while the host reads (ESP-IDF v5.5's SOF read/clear race, UsbLinkGate.h); SerialOut used
 * to discard all output on it. Checked:
 *   - a brief false reading during a reply loses nothing (the box's lost `json info`);
 *   - nor in the middle of a long stream line already draining (the box's cut lines);
 *   - nor repeated false readings through 3 s of streaming;
 *   - bytes still leaving HWCDC's ring keep the port from counting as gone;
 *   - a real disconnect (flag down, host not reading): no write that fits ever waits, the port counts as
 *     gone after the hold, and every byte and line written after it is counted as dropped;
 *     a reconnect delivers again;
 *   - no host since boot: discarded and not counted, as before;
 *   - a host that keeps the port but stops reading still stalls once, as before (#120);
 *   - a false reading while a writer waits for room in a full ring loses nothing: the writer
 *     keeps waiting (bounded by STALL_MS) instead of dropping the rest of its write;
 *   - nor does one as a write starts on a full ring: it waits the same way (a reply longer than
 *     the ring lost its middle, 2026-12-30); unplugged there, it waits the gate's hold, once;
 *   - flush() keeps waiting for HWCDC's ring to empty through a false reading;
 *   - the sout task's pinning: a writer on the other core never reads HWCDC::isConnected()
 *     (with the latch down it sets WR_DONE, UsbLinkGate.h), and acts on the gate's state;
 *   - the gate itself: HoldMs 0 (the nRF52840) is final at once; writers' readings never expire
 *     a suspicion; a pause in the drain's watching restarts the clock; a drain reading stamped
 *     before a writer raised the suspicion is no time elapsed, not 49 days (a false disconnect).
 *
 * Compile and run (CI: pr-validation.yml, "SerialOut host flag"):
 *   g++ -std=c++17 -Wall -Wextra -Werror -O1 -g -fsanitize=undefined,address -fno-sanitize-recover=all \
 *     -DESP32 -DARDUINO_USB_MODE=1 -DARDUINO_USB_CDC_ON_BOOT=1 -DARDUINO_RUNNING_CORE=1 \
 *     -DBLINKY_CORE_RENDER=1 -DBLINKY_CORE_AUDIO=0 -DBLINKY_AUDIO_MODE=Task \
 *     -Itests/unit/serial_out_host -Iblinky-things tests/unit/test_serial_out.cpp \
 *     -o build/test_serial_out && build/test_serial_out
 */
#include <cstdio>
#include <functional>
#include <new>
#include <string>

#include "inputs/SerialOut.cpp"

static int g_failed = 0;
#define EXPECT(cond, ...) do { if (!(cond)) { g_failed++; std::printf("  FAIL %s:%d ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

// ---- the fake world ----------------------------------------------------------------------

namespace fake {
uint32_t now = 1000;
std::function<bool(uint32_t)> flag = [](uint32_t) { return true; };
bool hostReads = true;
size_t takePerMs = 4096;   // bytes the host takes from HWCDC per ms while it reads
std::string hw;            // HWCDC's TX ring
std::string received;      // what reached the host
uint32_t hwOverruns = 0;   // writes larger than HWCDC's room (it would have dropped bytes)
bool inDrain = false;
int core = 1;               // the calling task's core (BLINKY_CORE_RENDER = 1)
uint32_t flagReads = 0;     // HWCDC::isConnected() calls
void* const kMutex = reinterpret_cast<void*>(0x10);
void* const kSpace = reinterpret_cast<void*>(0x20);
}  // namespace fake

static constexpr size_t kHw = 256;  // SerialOut::HWCDC_TX_BUFFER

struct SerialOutTest {
    static SerialOut& fresh() {
        SerialOut& o = SerialOut::instance();
        o.~SerialOut();
        new (&o) SerialOut();
        o.begin();
        return o;
    }
    static void drainOnce() { SerialOut::instance().drainOnce(); }
    static size_t used() { return SerialOut::instance().used(); }
    static SerialOut::Link state() { return SerialOut::instance().gate_.state(); }
};

static void tick() {
    fake::now++;
    if (fake::hostReads) {
        const size_t k = fake::hw.size() < fake::takePerMs ? fake::hw.size() : fake::takePerMs;
        fake::received.append(fake::hw, 0, k);
        fake::hw.erase(0, k);
    }
}

// The other tasks run until `until`: the drain whenever it has work, else time passes.
static void runUntil(uint32_t until) {
    while (static_cast<int32_t>(until - fake::now) > 0) {
        if (!fake::inDrain && SerialOutTest::used() != 0) {
            fake::inDrain = true;
            const uint32_t t = fake::now;
            const size_t u = SerialOutTest::used();
            SerialOutTest::drainOnce();
            fake::inDrain = false;
            if (fake::now == t && SerialOutTest::used() == u) tick();  // no progress: time passes
        } else {
            tick();
        }
    }
}
static void pump(uint32_t ms) { runUntil(fake::now + ms); }

uint32_t millis() { return fake::now; }
SemaphoreHandle_t xSemaphoreCreateMutex() { return fake::kMutex; }
SemaphoreHandle_t xSemaphoreCreateBinary() { return fake::kSpace; }
BaseType_t xSemaphoreTake(SemaphoreHandle_t s, TickType_t ticks) {
    if (s == fake::kMutex) return pdTRUE;  // one thread: never contended
    runUntil(fake::now + (ticks ? ticks : 1));  // a writer waiting for room: the drain runs
    return pdFALSE;
}
BaseType_t xSemaphoreGive(SemaphoreHandle_t) { return pdTRUE; }
void xTaskNotifyGive(TaskHandle_t) {}
uint32_t ulTaskNotifyTake(BaseType_t, TickType_t ticks) {
    if (ticks == portMAX_DELAY) return 0;  // the drain idles; the test decides when it runs
    for (TickType_t i = 0; i < ticks; i++) tick();  // the drain sleeps
    return 0;
}
void vTaskDelay(TickType_t ticks) { runUntil(fake::now + (ticks ? ticks : 1)); }
BaseType_t xTaskGetSchedulerState() { return taskSCHEDULER_RUNNING; }
bool xPortInIsrContext() { return false; }
BaseType_t xPortGetCoreID() { return fake::core; }
BaseType_t xTaskCreatePinnedToCore(TaskFunction_t, const char*, uint32_t, void*, UBaseType_t,
                                   TaskHandle_t* out, BaseType_t) {
    *out = reinterpret_cast<TaskHandle_t>(0x30);
    return pdPASS;
}

FakeHwcdc Serial;
int FakeHwcdc::availableForWrite() { return static_cast<int>(kHw - fake::hw.size()); }
size_t FakeHwcdc::write(const uint8_t* data, size_t size) {
    const size_t room = kHw - fake::hw.size();
    if (size > room) {
        fake::hwOverruns++;
        size = room;
    }
    fake::hw.append(reinterpret_cast<const char*>(data), size);
    return size;
}
void FakeHwcdc::flush() {}
void FakeHwcdc::println(const char* s) { std::printf("  (direct) %s\n", s); }
bool HWCDC::isConnected() {
    fake::flagReads++;
    return fake::flag(fake::now);
}

// ---- helpers -------------------------------------------------------------------------------

static void reset(bool flagUp = true) {
    fake::now = 1000;
    fake::flag = [flagUp](uint32_t) { return flagUp; };
    fake::hostReads = true;
    fake::takePerMs = 4096;
    fake::hw.clear();
    fake::received.clear();
    fake::hwOverruns = 0;
    fake::core = 1;
    fake::flagReads = 0;
}

// A line of `len` bytes, '\n' included, recognisably numbered.
static std::string line(int n, size_t len) {
    std::string s = "{\"n\":" + std::to_string(n) + ",\"pad\":\"";
    while (s.size() < len - 3) s += static_cast<char>('a' + (s.size() % 26));
    return s + "\"}\n";
}

static size_t put(SerialOut& o, const std::string& s) {
    return o.write(reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

// A `json info`-sized reply printed the way DeviceInfo prints it: many small writes.
static std::string reply(SerialOut& o) {
    std::string all;
    for (int i = 0; i < 70; i++) {
        std::string field = ",\"field" + std::to_string(i) + "\":" + std::to_string(i * 1234567);
        all += field;
        put(o, field);
    }
    all += "}\r\n";
    put(o, "}\r\n");
    return all;
}

static uint32_t lines(const std::string& s) {
    uint32_t n = 0;
    for (char c : s) n += c == '\n';
    return n;
}

// ---- the cases ---------------------------------------------------------------------------

static void testBriefFalseReadingDuringReply() {
    std::printf("a brief false reading during a reply loses nothing\n");
    reset();
    SerialOut& o = SerialOutTest::fresh();
    std::string sent = line(0, 100);
    put(o, sent);
    pump(5);
    // Down for 3 ms (about one SOF-less tick plus the latch's next IN packet), right as the
    // host's `json info` is answered.
    const uint32_t t0 = fake::now;
    fake::flag = [t0](uint32_t t) { return t < t0 || t >= t0 + 3; };
    sent += reply(o);
    pump(50);
    EXPECT(fake::received == sent, "received %zu of %zu bytes", fake::received.size(), sent.size());
    EXPECT(o.flaps() == 1, "flaps %u, want 1", o.flaps());
    EXPECT(o.disconnects() == 0, "disconnects %u", o.disconnects());
    EXPECT(o.droppedBytes() == 0 && o.droppedLines() == 0, "dropped %u bytes %u lines", o.droppedBytes(),
           o.droppedLines());
    EXPECT(fake::hwOverruns == 0, "HWCDC overruns %u", fake::hwOverruns);
}

static void testBriefFalseReadingMidLine() {
    std::printf("a brief false reading in the middle of a draining stream line loses nothing\n");
    reset();
    SerialOut& o = SerialOutTest::fresh();
    put(o, line(0, 50));
    pump(5);
    // The host takes 64 bytes a ms (one packet a frame), so a 1030-byte line takes ~16 ms.
    fake::takePerMs = 64;
    std::string sent = fake::received;
    const std::string big = line(1, 1030);
    EXPECT(o.roomForLine(big.size()), "no room for the line");
    put(o, big);
    sent += big.substr(0);
    pump(5);  // ~320 bytes out, the rest in the ring
    const uint32_t t0 = fake::now;
    fake::flag = [t0](uint32_t t) { return t < t0 || t >= t0 + 2; };
    const std::string next = line(2, 400);
    put(o, next);
    sent = line(0, 50) + big + next;
    pump(100);
    EXPECT(fake::received == sent, "received %zu of %zu bytes", fake::received.size(), sent.size());
    EXPECT(o.flaps() == 1, "flaps %u, want 1", o.flaps());
    EXPECT(o.droppedBytes() == 0, "dropped %u bytes", o.droppedBytes());
}

static void testRepeatedFalseReadingsWhileStreaming() {
    std::printf("repeated false readings through 3 s of 60 Hz streaming lose nothing\n");
    reset();
    SerialOut& o = SerialOutTest::fresh();
    std::string sent = line(-1, 60);  // a host seen first (before that, output isn't kept)
    put(o, sent);
    pump(5);
    // 2 ms down every 40 ms: a phase crossing of the tick and the host's frames.
    fake::flag = [](uint32_t t) { return (t % 40) >= 2; };
    uint32_t skipped = 0;
    for (int n = 0; n < 180; n++) {
        const std::string l = line(n, 600 + (n % 7) * 61);
        if (o.roomForLine(l.size())) {
            put(o, l);
            sent += l;
        } else {
            skipped++;
        }
        if (n % 5 == 0) {  // a log line now and then, from the loop
            const std::string log = "[INFO] tick " + std::to_string(n) + "\r\n";
            put(o, log);
            sent += log;
        }
        pump(n % 3 == 2 ? 16 : 17);
    }
    pump(100);
    EXPECT(skipped == 0, "%u stream lines skipped for room", skipped);
    EXPECT(fake::received == sent, "received %zu of %zu bytes", fake::received.size(), sent.size());
    if (fake::received != sent) {
        size_t i = 0;
        while (i < fake::received.size() && i < sent.size() && fake::received[i] == sent[i]) i++;
        std::printf("  first difference at %zu: got '%.40s' want '%.40s' (overruns %u, used %zu, state %d)\n", i,
                    fake::received.c_str() + i, sent.c_str() + i, fake::hwOverruns, SerialOutTest::used(),
                    static_cast<int>(SerialOutTest::state()));
    }
    EXPECT(o.flaps() > 0, "no false readings seen (the case doesn't test anything)");
    EXPECT(o.disconnects() == 0 && o.droppedBytes() == 0, "disconnects %u, dropped %u", o.disconnects(),
           o.droppedBytes());
    std::printf("  %u false readings absorbed\n", o.flaps());
}

static void testBytesLeavingHwcdcHoldTheGate() {
    std::printf("bytes leaving HWCDC's ring keep a long false reading from counting as gone\n");
    reset();
    SerialOut& o = SerialOutTest::fresh();
    put(o, line(0, 50));
    pump(5);
    // A slow host: 1 byte a ms. HWCDC full, a ring of output behind it, then the flag reads
    // down for 400 ms (past the 250 ms hold) while HWCDC keeps emptying.
    fake::takePerMs = 1;
    std::string sent = line(0, 50);
    for (int n = 1; n <= 3; n++) {
        const std::string l = line(n, 300);
        put(o, l);
        sent += l;
    }
    pump(2);
    const uint32_t t0 = fake::now;
    fake::flag = [t0](uint32_t t) { return t < t0 || t >= t0 + 400; };
    pump(400);
    EXPECT(SerialOutTest::state() == SerialOut::Link::Suspect || SerialOutTest::state() == SerialOut::Link::Up,
           "the port counted as gone while the host was taking bytes");
    fake::takePerMs = 4096;
    pump(50);
    EXPECT(fake::received == sent, "received %zu of %zu bytes", fake::received.size(), sent.size());
    EXPECT(o.disconnects() == 0 && o.droppedBytes() == 0, "disconnects %u, dropped %u", o.disconnects(),
           o.droppedBytes());
}

static void testSustainedDisconnect() {
    std::printf("a real disconnect: never waits, gone after the hold, every dropped byte counted\n");
    reset();
    SerialOut& o = SerialOutTest::fresh();
    const std::string first = line(0, 80);
    put(o, first);
    pump(10);
    EXPECT(fake::received == first, "before: received %zu of %zu", fake::received.size(), first.size());
    // Unplugged: the flag goes down for good and nothing reads.
    fake::flag = [](uint32_t) { return false; };
    fake::hostReads = false;
    std::string after;
    uint32_t worstWait = 0;
    uint32_t goneAt = 0;
    const uint32_t t0 = fake::now;
    for (int n = 0; n < 200; n++) {  // 2 s: a reply-sized burst and a log every 10 ms
        const std::string s = (n % 25 == 0) ? std::string(3000, 'r') + "\r\n" : "[INFO] log " + std::to_string(n) + "\r\n";
        const uint32_t w0 = fake::now;
        put(o, s);
        const uint32_t w = fake::now - w0;
        if (w > worstWait) worstWait = w;
        after += s;
        pump(10);
        if (!goneAt && SerialOutTest::state() == SerialOut::Link::Gone) goneAt = fake::now;
    }
    pump(20);
    EXPECT(worstWait == 0, "a write waited %u ms on a gone host", worstWait);
    EXPECT(goneAt != 0 && goneAt - t0 >= 250 && goneAt - t0 <= 300, "gone after %u ms, want 250-300",
           goneAt ? goneAt - t0 : 0);
    EXPECT(o.disconnects() == 1, "disconnects %u, want 1", o.disconnects());
    EXPECT(o.flaps() == 0, "flaps %u", o.flaps());
    EXPECT(o.droppedBytes() == after.size(), "dropped %u bytes, want %zu", o.droppedBytes(), after.size());
    EXPECT(o.droppedLines() == lines(after), "dropped %u lines, want %u", o.droppedLines(), lines(after));
    EXPECT(fake::received == first, "received %zu bytes, want %zu", fake::received.size(), first.size());
    EXPECT(SerialOutTest::used() == 0, "%zu bytes still held", SerialOutTest::used());
    // Plugged back in: delivered again, and the counters stand.
    fake::flag = [](uint32_t) { return true; };
    fake::hostReads = true;
    const std::string back = line(1, 200);
    put(o, back);
    pump(20);
    EXPECT(fake::received.size() >= back.size() &&
               fake::received.compare(fake::received.size() - back.size(), back.size(), back) == 0,
           "the line after the reconnect didn't arrive");
    EXPECT(o.disconnects() == 1 && o.droppedBytes() == after.size(), "counters moved after the reconnect");
}

static void testNoHostSinceBoot() {
    std::printf("no host since boot: discarded, not counted; then delivered once a host reads\n");
    reset(false);
    fake::hostReads = false;
    SerialOut& o = SerialOutTest::fresh();
    for (int n = 0; n < 50; n++) {
        const uint32_t w0 = fake::now;
        put(o, "[INFO] setup line " + std::to_string(n) + "\r\n");
        EXPECT(fake::now == w0, "a setup() write waited with no host");
        pump(10);
    }
    EXPECT(o.droppedBytes() == 0 && o.disconnects() == 0, "dropped %u, disconnects %u before any host",
           o.droppedBytes(), o.disconnects());
    fake::flag = [](uint32_t) { return true; };
    fake::hostReads = true;
    const std::string l = line(0, 120);
    put(o, l);
    pump(10);
    EXPECT(fake::received.size() >= l.size() &&
               fake::received.compare(fake::received.size() - l.size(), l.size(), l) == 0,
           "nothing delivered once the host read");
}

static void testHostStopsReadingStillStalls() {
    std::printf("a host that keeps the port but stops reading stalls once, as before (#120)\n");
    reset();
    SerialOut& o = SerialOutTest::fresh();
    put(o, line(0, 50));
    pump(5);
    fake::hostReads = false;  // the flag stays up: USB alive, nobody reading
    const std::string big(SerialOut::RING_SIZE + 1000, 'x');
    const uint32_t w0 = fake::now;
    put(o, big);
    const uint32_t w = fake::now - w0;
    EXPECT(w >= SerialOut::STALL_MS && w <= SerialOut::STALL_MS + 20, "waited %u ms, want ~%u", w,
           static_cast<unsigned>(SerialOut::STALL_MS));
    EXPECT(o.stalls() == 1, "stalls %u, want 1", o.stalls());
    const uint32_t w1 = fake::now;
    put(o, "[INFO] more\r\n");
    EXPECT(fake::now == w1, "a write after the stall waited %u ms", fake::now - w1);
    EXPECT(o.disconnects() == 0 && o.droppedBytes() == 0, "counted as a disconnect");
}

static void testFalseReadingWhileWaitingForRoom() {
    std::printf("a false reading while a writer waits for room in a full ring loses nothing\n");
    reset();
    SerialOut& o = SerialOutTest::fresh();
    std::string sent = line(0, 50);
    put(o, sent);
    pump(5);
    // A slow host (one packet a ms) and a write bigger than the ring: the writer fills it and
    // waits for room, checking the link every 10 ms wait. The flag reads down for 5 ms across
    // its second check.
    fake::takePerMs = 64;
    const uint32_t t0 = fake::now;
    fake::flag = [t0](uint32_t t) { return t < t0 + 9 || t >= t0 + 14; };
    const std::string big(SerialOut::RING_SIZE + 2000, 'w');
    put(o, big);
    sent += big;
    pump(400);
    EXPECT(fake::received == sent, "received %zu of %zu bytes", fake::received.size(), sent.size());
    EXPECT(o.flaps() >= 1, "flaps %u: the flag never read down during the wait (the case tests nothing)", o.flaps());
    EXPECT(o.droppedBytes() == 0 && o.disconnects() == 0 && o.stalls() == 0, "dropped %u, disconnects %u, stalls %u",
           o.droppedBytes(), o.disconnects(), o.stalls());
}

static void testFalseReadingAsAWriteStartsOnAFullRing() {
    std::printf("a false reading as writes start on a full ring loses nothing (a reply longer than the ring)\n");
    // The box's S3, 2026-12-30: `json settings` (16.9 KB, one line in small writes) keeps the ring full; the flag read
    // down for milliseconds and every write that started meanwhile was dropped, 1447 bytes out of the line's middle.
    reset();
    SerialOut& o = SerialOutTest::fresh();
    std::string sent = line(0, 50);
    put(o, sent);
    pump(5);
    fake::takePerMs = 64;
    const uint32_t t0 = fake::now;
    fake::flag = [t0](uint32_t t) { return (t - t0) % 60 < 40 || t >= t0 + 400; };   // down 20 ms in every 60
    for (int i = 0; i < 1700; i++) {
        const std::string part = "part" + std::to_string(i % 1000 + 1000) + ",";
        put(o, part);
        sent += part;
    }
    put(o, "\r\n");
    sent += "\r\n";
    pump(600);
    EXPECT(sent.size() > SerialOut::RING_SIZE, "the reply fits the ring (the case tests nothing)");
    EXPECT(o.waits() >= 1 && o.flaps() >= 1, "waits %u, flaps %u: never full, or never down", o.waits(), o.flaps());
    EXPECT(fake::received == sent, "received %zu of %zu bytes", fake::received.size(), sent.size());
    EXPECT(o.droppedBytes() == 0 && o.disconnects() == 0 && o.stalls() == 0, "dropped %u, disconnects %u, stalls %u",
           o.droppedBytes(), o.disconnects(), o.stalls());
}

static void testUnpluggedWithAFullRingWaitsOnce() {
    std::printf("unplugged in the middle of a reply longer than the ring: one wait, the gate's hold at most\n");
    reset();
    SerialOut& o = SerialOutTest::fresh();
    put(o, line(0, 50));
    pump(5);
    fake::flag = [](uint32_t) { return false; };
    fake::hostReads = false;
    const uint32_t t0 = fake::now;
    size_t sent = 0;
    for (int i = 0; i < 2000; i++) {
        put(o, "part1234,");
        sent += 9;
    }
    const uint32_t took = fake::now - t0;
    pump(20);
    EXPECT(took >= 250 && took <= 280, "the writer was held %u ms, want 250-280", took);
    EXPECT(o.disconnects() == 1 && o.stalls() == 0, "disconnects %u, stalls %u", o.disconnects(), o.stalls());
    EXPECT(o.droppedBytes() == sent, "dropped %u bytes, want %zu", o.droppedBytes(), sent);
}

static void testFlushThroughFalseReading() {
    std::printf("flush() keeps waiting for HWCDC's ring through a false reading\n");
    reset();
    SerialOut& o = SerialOutTest::fresh();
    // A reply already handed to HWCDC (the drain wrote it), going out at 1 byte a ms.
    fake::takePerMs = 1;
    const std::string r = line(0, 150);
    put(o, r);
    pump(1);
    EXPECT(SerialOutTest::used() == 0 && !fake::hw.empty(), "setup: used %zu, HWCDC %zu", SerialOutTest::used(),
           fake::hw.size());
    // A reset follows (the `reboot` reply): flush() must wait for HWCDC, flag flap or not.
    const uint32_t t0 = fake::now;
    fake::flag = [t0](uint32_t t) { return t < t0 || t >= t0 + 5; };
    o.flush();
    EXPECT(fake::hw.empty(), "flush() returned with %zu bytes still in HWCDC", fake::hw.size());
    EXPECT(fake::received == r, "received %zu of %zu bytes", fake::received.size(), r.size());
}

static void testOtherCoreWritersTakeNoReading() {
    std::printf("a writer on the other core never reads the host flag, and acts on the gate\n");
    reset();
    SerialOut& o = SerialOutTest::fresh();
    std::string sent = line(0, 60);
    put(o, sent);
    pump(5);
    fake::core = 0;  // e.g. the audio listener's log
    const uint32_t reads = fake::flagReads;
    const std::string l = "[INFO] from core 0\r\n";
    put(o, l);
    sent += l;
    EXPECT(fake::flagReads == reads, "a core-0 write read HWCDC::isConnected() %u time(s)", fake::flagReads - reads);
    fake::core = 1;
    pump(10);  // the drain (on the loop's core) delivers it
    EXPECT(fake::received == sent, "received %zu of %zu bytes", fake::received.size(), sent.size());
    // Gone (seen by the drain): a core-0 write is dropped and counted, without a reading.
    fake::flag = [](uint32_t) { return false; };
    fake::hostReads = false;
    put(o, line(1, 80));
    pump(300);
    EXPECT(SerialOutTest::state() == SerialOut::Link::Gone, "not gone after 300 ms down");
    const uint32_t dropped = o.droppedBytes();
    fake::core = 0;
    const uint32_t reads2 = fake::flagReads;
    put(o, l);
    EXPECT(fake::flagReads == reads2, "a core-0 write read the flag while gone");
    EXPECT(o.droppedBytes() == dropped + l.size(), "dropped %u, want %zu", o.droppedBytes(), dropped + l.size());
    fake::core = 1;
}

static void testGate() {
    std::printf("the gate\n");
    using G0 = UsbLinkGate<0>;
    G0 g0;
    EXPECT(g0.observe(false, 0) == G0::State::Never, "HoldMs 0: no host since boot is Never");
    EXPECT(g0.observe(true, 1) == G0::State::Up, "HoldMs 0: up");
    EXPECT(g0.observe(false, 2) == G0::State::Gone, "HoldMs 0: one reading is final");
    EXPECT(g0.disconnects() == 1 && g0.flaps() == 0, "HoldMs 0: counters %u %u", g0.disconnects(), g0.flaps());
    EXPECT(g0.observe(true, 3) == G0::State::Up, "HoldMs 0: back up");

    using G = UsbLinkGate<250>;
    G g;
    g.observe(true, 0);
    for (uint32_t t = 1; t < 10000; t++) EXPECT(g.observe(false, t) == G::State::Suspect, "a writer expired it at %u", t);
    EXPECT(g.disconnects() == 0, "writers' readings expired a suspicion");
    g.observe(true, 10000);
    EXPECT(g.flaps() == 1, "flaps %u, want 1", g.flaps());

    // The drain's watching: a gap restarts the clock; 250 ms of watching expires it.
    G h;
    h.observe(true, 0);
    h.watch(false, false, 100);
    EXPECT(h.watch(false, false, 1000) == G::State::Suspect, "a stale reading 900 ms back counted as watching");
    uint32_t t = 1000;
    while (h.watch(false, false, t) == G::State::Suspect && t < 2000) t += 2;
    EXPECT(t >= 1250 && t <= 1252, "gone at %u, want 1250", t);
    EXPECT(h.disconnects() == 1 && h.flaps() == 0, "counters %u %u", h.disconnects(), h.flaps());
    EXPECT(h.observe(false, t + 1) == G::State::Gone, "gone stays gone while the flag is down");
    EXPECT(h.observe(true, t + 2) == G::State::Up && h.flaps() == 0, "a reconnect is not a flap");

    // A drain reading stamped just before a writer's (it read millis() at T, a writer then
    // raised the suspicion at T + 1, then the drain's reading reached the gate): no time has
    // passed, not 2^32 - 1 ms. The unsigned difference declared Gone here, a false disconnect.
    G s;
    s.observe(true, 5000);
    s.watch(true, false, 5990);
    EXPECT(s.observe(false, 6001) == G::State::Suspect, "a writer's false reading raises a suspicion");
    EXPECT(s.watch(false, false, 6000) == G::State::Suspect, "a reading 1 ms older than the suspicion expired it");
    EXPECT(s.disconnects() == 0, "a false disconnect counted");
    // And the suspicion still expires on time from there.
    uint32_t u = 6000;
    while (s.watch(false, false, u) == G::State::Suspect && u < 7000) u += 2;
    EXPECT(u >= 6250 && u <= 6252, "gone at %u, want 6251", u);
}

int main() {
    testBriefFalseReadingDuringReply();
    testBriefFalseReadingMidLine();
    testRepeatedFalseReadingsWhileStreaming();
    testBytesLeavingHwcdcHoldTheGate();
    testSustainedDisconnect();
    testNoHostSinceBoot();
    testHostStopsReadingStillStalls();
    testFalseReadingWhileWaitingForRoom();
    testFalseReadingAsAWriteStartsOnAFullRing();
    testUnpluggedWithAFullRingWaitsOnce();
    testFlushThroughFalseReading();
    testOtherCoreWritersTakeNoReading();
    testGate();
    if (g_failed) {
        std::printf("%d check(s) FAILED\n", g_failed);
        return 1;
    }
    std::printf("all passed\n");
    return 0;
}
