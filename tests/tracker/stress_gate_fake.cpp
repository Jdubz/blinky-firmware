// A fake tracker harness for the stress gate's own must-fail checks (tests/tracker/stress_gate.cpp). It reads the
// PCM the gate wrote and writes harness-shaped rows (t_ms,phase,bpm,period_f,level) every 10 ms, with one fault
// chosen by STRESS_FAKE:
//   ok        well-formed rows: the gate passes
//   exit3     exits 3 after an [ASSERT] line (a firmware assert)
//   sanitizer writes "runtime error" to stderr and exits 0 (a UBSan report that didn't abort)
//   norows    a header and no rows
//   nanbpm    a NaN bpm on one row
//   pinned    level 1.0 throughout (the #176 riser bug)
//   hijack    level drops by 0.5 for 3 s after any sample louder than 0.9 (a hit hijacking the riser target)
//
//   g++ -std=c++17 -O2 tests/tracker/stress_gate_fake.cpp -o build/stress_gate_fake
//   STRESS_FAKE=pinned build/stress_gate build/stress_gate_fake   # must fail

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    const char* m = std::getenv("STRESS_FAKE");
    const std::string mode = m ? m : "ok";
    FILE* in = std::fopen(argv[1], "rb");
    if (!in) return 2;
    std::vector<int16_t> pcm;
    int16_t s;
    while (std::fread(&s, 2, 1, in) == 1) pcm.push_back(s);
    std::fclose(in);
    if (mode == "exit3") {
        std::printf("[ASSERT] fake: a firmware assert\n");
        return 3;
    }
    if (mode == "sanitizer") std::fprintf(stderr, "fake.cpp:1:1: runtime error: signed integer overflow\n");
    FILE* out = std::fopen(argv[2], "w");
    if (!out) return 2;
    std::fprintf(out, "t_ms,phase,bpm,period_f,level\n");
    if (mode != "norows") {
        const size_t step = 160;   // 10 ms at 16 kHz
        double hitUntil = -1.0;
        for (size_t i = 0, row = 0; i + step <= pcm.size(); i += step, row++) {
            const double t = static_cast<double>(i + step) / 16000.0;
            double peak = 0.0;
            for (size_t k = i; k < i + step; k++) peak = std::fmax(peak, std::fabs(pcm[k] / 32767.0));
            if (mode == "hijack" && peak > 0.9) hitUntil = t + 3.0;
            double level = 0.5;
            if (mode == "pinned") level = 1.0;
            if (mode == "hijack" && t < hitUntil) level = 0.0;
            const double bpm = (mode == "nanbpm" && row == 7) ? NAN : 120.0;
            std::fprintf(out, "%.0f,%.3f,%.2f,%.2f,%.4f\n", t * 1000.0, std::fmod(t * 2.0, 1.0), bpm, 31.25, level);
        }
    }
    std::fclose(out);
    return 0;
}
