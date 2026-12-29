// config/StoredRanges.h: a stored setting outside its range (or NaN) is named and the check fails; the bounds pass. And
// every range `set` accepts (inputs/SerialConsole.cpp) lies inside the stored one, so a value set on the console never
// puts the device in safe mode at its next boot.
//   test_stored_ranges <blinky-things>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

#include "config/StoredRanges.h"

static int g_bad = 0;
#define CHECK(c, ...) do { if (!(c)) { std::printf("FAIL "); std::printf(__VA_ARGS__); std::printf("\n"); g_bad++; } } while (0)

// ConfigData's checked members, in the order they are checked.
struct Data {
    struct { float baseSpawnChance, audioSpawnBoost; } fire;
    struct { float backgroundDim, orbBrightness, orbRadius, driftSpeed, pulseDecay, pulseBrightness, pulseExpand; } plasma;
    struct { float peakTau, releaseTau; } mic;
    struct {
        float bpmMin, bpmMax, tempoSmoothing, activationThreshold, pulseOnsetFloor, odfContrast, fluxPeakWeight, odfPeakHoldDecay,
            energyMicWeight, energyMelWeight, energyOdfWeight, plpConfAlpha, plpNovGain, plpSignalFloor, plpVarianceSens,
            plpDecayRate, bassFluxWeight, midFluxWeight, highFluxWeight, acfPeriodMs, slotSwitchThreshold, slotNewThreshold,
            slotUpdateRate, slotSaveMinConf, slotSeedBlend;
    } tracker;
};
constexpr int N = sizeof(Data) / sizeof(float);
struct Range { std::string name; float lo, hi; };

static std::string slurp(const std::string& p) {
    std::ifstream f(p);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    Data d;
    float v[N];
    const auto check = [&](std::vector<Range>* out) {
        std::memcpy(&d, v, sizeof d);
        return storedSettingsInRange(d, [&](const char* n, float, float lo, float hi) { if (out) out->push_back({n, lo, hi}); });
    };
    // all of them bad: every range, in the struct's order
    for (float& x : v) x = -1e9f;
    std::vector<Range> r;
    CHECK(!check(&r) && (int)r.size() == N, "%zu of %d settings are checked", r.size(), N);
    if (g_bad) return 1;
    for (int i = 0; i < N; i++) v[i] = r[i].lo;
    CHECK(check(nullptr), "the low bounds are in range");
    // the tempo limits: a stored 120 is good (`set bpmmin` took it once), both at 120 aren't
    v[11] = 120.0f;
    v[12] = 121.0f;
    CHECK(r[11].name == "tracker.bpmMin" && r[12].name == "tracker.bpmMax" && check(nullptr), "bpmMin 120 under bpmMax 121");
    v[12] = 120.0f;
    std::vector<Range> eq;
    CHECK(!check(&eq) && eq.size() == 1 && eq[0].name == "tracker.bpmMin (equal to bpmMax)", "both tempo limits at 120: refused and named");
    for (int i = 0; i < N; i++) v[i] = r[i].hi;
    CHECK(check(nullptr), "the high bounds are in range");
    uint32_t nanBits = 0x7FC00000u;
    float nan;
    std::memcpy(&nan, &nanBits, 4);
    for (int i = 0; i < N; i++) {
        const float keep = v[i];
        for (float x : {r[i].lo - 1e-3f, r[i].hi + 1e-3f, nan}) {
            v[i] = x;
            std::vector<Range> b;
            CHECK(!check(&b) && b.size() == 1 && b[0].name == r[i].name, "%s at %g: refused and named", r[i].name.c_str(), x);
        }
        v[i] = keep;
    }

    // `set`'s ranges against these, by the member's name
    const std::string dir = argv[1], table = slurp(dir + "/config/StoredRanges.h"), con = slurp(dir + "/inputs/SerialConsole.cpp");
    std::map<std::string, std::pair<float, float>> stored;
    const std::regex in("in\\(\"[^\"]+\", (?:\\(float\\))?d\\.\\w+\\.(\\w+), ([-\\d.]+)f, ([-\\d.]+)f\\)");
    for (std::sregex_iterator m(table.begin(), table.end(), in), e; m != e; ++m)
        stored[(*m)[1]] = {std::stof((*m)[2]), std::stof((*m)[3])};
    CHECK((int)stored.size() == N, "%zu ranges read from the table", stored.size());
    const std::regex reg("registerFloat\\(\"(\\w+)\",\\s*&[\\w>().-]*?(\\w+),\\s*\"[^\"]*\",\\s*\"[^\"]*\",\\s*([-\\d.]+)f?,\\s*([-\\d.]+)f?");
    int compared = 0;
    for (std::sregex_iterator m(con.begin(), con.end(), reg), e; m != e; ++m) {
        const auto s = stored.find((*m)[2]);
        if (s == stored.end()) continue;
        compared++;
        CHECK(std::stof((*m)[3]) >= s->second.first && std::stof((*m)[4]) <= s->second.second,
              "set %s accepts %s to %s, a stored one is %g to %g", (*m)[1].str().c_str(), (*m)[3].str().c_str(),
              (*m)[4].str().c_str(), s->second.first, s->second.second);
    }
    CHECK(compared >= N - 1, "%d settable settings compared", compared);   // acfPeriodMs isn't settable
    if (g_bad) return 1;
    std::printf("PASS StoredRanges: %d settings, %d compared with set's\n", N, compared);
    return 0;
}
