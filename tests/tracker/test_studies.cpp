// Known answers for what the host studies share: a chip's recording put on the track's clock (pcm_replay.h, PCMR_MUTANT
// 1-2 must fail), the job loop (study_run.h), the emitted onsets (tracker_metrics.h) and file reads (gate_io.h).
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "blinky_scoring/pattern_lock.h"   // SplitMix64
#include "gate_io.h"
#include "pcm_replay.h"
#include "study_run.h"
#include "tracker_metrics.h"

namespace {

int g_fail = 0;
#define CHECK(cond, ...)                                    \
    do {                                                    \
        if (!(cond)) {                                      \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                       \
            std::printf("\n");                              \
            g_fail++;                                       \
        }                                                   \
    } while (0)

using blinky_scoring::SplitMix64;

double gauss(SplitMix64& r) {
    const double u = r.uniform01(), v = r.uniform01();
    return std::sqrt(-2.0 * std::log(u + 1e-300)) * std::cos(6.283185307179586 * v);
}

void testPcmDelay() {
    // a click track with decaying noise bursts at irregular times; the recording: 0.73 s of room noise, then the track
    // from 20 s, quieter, with noise
    SplitMix64 r(5);
    const int n = 140 * pcmr::RATE;
    std::vector<double> clean(static_cast<size_t>(n), 0.0);
    double t = 0.05;
    while (t < 139.0) {
        const int s = static_cast<int>(t * pcmr::RATE);
        for (int i = 0; i < 1200 && s + i < n; i++) clean[static_cast<size_t>(s + i)] += 0.5 * std::exp(-i / 300.0) * gauss(r);
        t += 0.2 + 0.4 * r.uniform01();
    }
    const double d = 0.73, seek = 20.0;
    std::vector<double> rec;
    for (int i = 0; i < static_cast<int>(d * pcmr::RATE); i++) rec.push_back(0.001 * gauss(r));
    for (int i = static_cast<int>(seek * pcmr::RATE); i < n; i++) rec.push_back(0.3 * clean[static_cast<size_t>(i)] + 0.001 * gauss(r));
    const pcmr::Delay e = pcmr::estimateDelay(rec, clean, static_cast<size_t>(seek * pcmr::RATE));
    CHECK(std::fabs(e.d - d) <= 0.011, "pcm: delay %.3f s, not %.2f", e.d, d);
    CHECK(e.peak > e.second + 0.2, "pcm: the peak %.2f isn't clear of the next %.2f", e.peak, e.second);
    CHECK(std::fabs(pcmr::shiftOf(seek, e) - (seek - e.d)) < 1e-12, "pcm: the shift isn't seek - delay");
    CHECK(e.clear(), "pcm: a clear delay refused (margin %.2f)", e.peak - e.second);
    // a recording of something else (noise) has no clear delay
    std::vector<double> other;
    for (int i = 0; i < 100 * pcmr::RATE; i++) other.push_back(0.1 * gauss(r));
    const pcmr::Delay o = pcmr::estimateDelay(other, clean, static_cast<size_t>(seek * pcmr::RATE));
    CHECK(!o.clear(), "pcm: noise gave a clear delay %.2f s (peak %.2f, next %.2f)", o.d, o.peak, o.second);
    // one chip's delays resolved together: the median of the clear ones, then each recording's peak within 0.1 s of it
    {
        auto curve = [](std::vector<std::pair<double, double>> peaks) {   // (delay s, height) triangles 30 ms wide
            pcmr::Delay d;
            d.c.assign(101, 0.0);
            for (auto [t, h] : peaks)
                for (int L = 0; L <= 100; L++)
                    d.c[static_cast<size_t>(L)] = std::max(d.c[static_cast<size_t>(L)], h * std::max(0.0, 1.0 - std::fabs(L - t * 100) / 3.0));
            int best = 0;
            for (int L = 1; L <= 100; L++)
                if (d.c[static_cast<size_t>(L)] > d.c[static_cast<size_t>(best)]) best = L;
            d.d = best / 100.0;
            d.peak = d.c[static_cast<size_t>(best)];
            for (int L = 0; L <= 100; L++)
                if (std::abs(L - best) > 5) d.second = std::max(d.second, d.c[static_cast<size_t>(L)]);
            return d;
        };
        // clear at 0.22, 0.24, 0.21, 0.30; a beat twin (0.66 above 0.23, not clear) and a clear twin (0.68 well above 0.25)
        std::vector<pcmr::Delay> ds = {curve({{0.22, 0.9}}), curve({{0.24, 0.8}}), curve({{0.21, 0.7}}),
                                       curve({{0.30, 0.8}}), curve({{0.23, 0.5}, {0.66, 0.55}}),
                                       curve({{0.25, 0.3}, {0.68, 0.9}})};
        CHECK(ds[0].clear() && !ds[4].clear() && ds[5].clear(), "pcm: the rig test's premise");
        double med = -1;
        try {
            med = pcmr::resolveRig({"a", "b", "c", "e", "f", "g"}, ds);
        } catch (const std::exception& e) {
            CHECK(false, "pcm: the rig refused: %s", e.what());
        }
        CHECK(std::fabs(med - 0.24) < 1e-9, "pcm: the rig's delay %.3f, not the clear ones' median 0.24", med);
        CHECK(std::fabs(ds[4].d - 0.23) < 1e-9 && ds[4].byRig, "pcm: the beat twin kept (%.2f)", ds[4].d);
        CHECK(std::fabs(ds[5].d - 0.25) < 1e-9 && ds[5].byRig, "pcm: the clear twin kept (%.2f)", ds[5].d);
        CHECK(std::fabs(ds[0].d - 0.22) < 1e-9 && !ds[0].byRig, "pcm: a clear delay moved (%.2f)", ds[0].d);
        // no peak in the window, or too few clear: refused
        std::vector<pcmr::Delay> none = {curve({{0.22, 0.9}}), curve({{0.24, 0.8}}), curve({{0.70, 0.6}})};
        bool threw = false;
        try {
            pcmr::resolveRig({"a", "b", "c"}, none);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw, "pcm: a recording without a peak near the rig's delay passed");
        std::vector<pcmr::Delay> few = {curve({{0.22, 0.9}}), curve({{0.23, 0.5}, {0.66, 0.55}}),
                                        curve({{0.23, 0.5}, {0.66, 0.55}})};
        threw = false;
        try {
            pcmr::resolveRig({"a", "b", "c"}, few);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw, "pcm: the rig resolved from fewer than half clear");
    }
    // the recording's time t is the track's t + seek - d: a burst at recording time d + 1 s is at track time seek + 1
    CHECK(std::fabs((d + 1.0 + pcmr::shiftOf(seek, e)) - (seek + 1.0)) <= 0.011, "pcm: the clock is off");
}

void testShared() {
    // every onset is a hit at the time it was heard (its row less its age), two of one row included; none before the
    // warm-up; a missing column or a malformed cell throws
    gate::Csv c;
    c.rows = 4;
    for (const char* n : {"phase", "onset", "bpm", "period_f"}) c.col[n] = {0, 0, 0, 0};
    c.col["t_ms"] = {9000.0, 20000.0, 20032.0, 20048.0};
    c.onsets = {"0:1.0000", "-", "32:0.5000|0:0.7000", "0:0.9000"};
    const auto on = tracker_metrics::onsetEdges(tracker_metrics::fromCsv(c), 10.0);
    CHECK(on.size() == 3 && on[0].first == 20.0 && on[0].second == 0.5 && on[1].first == 20.032 && on[1].second == 0.7 &&
              on[2].first == 20.048,
          "onsets: %zu, not 3 at their heard times", on.size());
    for (const char* bad : {"", "x", "32"}) {
        gate::Csv b = c;
        if (*bad) b.onsets[2] = bad;
        else b.onsets.clear();
        bool refused = false;
        try {
            tracker_metrics::fromCsv(b);
        } catch (const std::exception&) {
            refused = true;
        }
        CHECK(refused, "a bad onsets column ('%s') was read", bad);
    }
    // a missing file is an error, not an empty one
    bool threw = false;
    try {
        gate::slurp("/nonexistent/file");
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw, "a missing file read as empty");
    // every item runs, and every failure is kept, named and sorted
    std::vector<int> ran(9, 0);
    auto fn = [&](size_t i) {
        ran[i]++;
        if (i % 4 == 0) throw std::runtime_error("no");
    };
    const auto err = study::parallelFor(9, 3, fn, [](size_t i) { return std::string(1, static_cast<char>('a' + i)); });
    CHECK(err == (std::vector<std::string>{"a: no", "e: no", "i: no"}), "%zu failures kept", err.size());
    for (int x : ran) CHECK(x == 1, "an item ran %d times", x);
}

}  // namespace

int main() {
    testPcmDelay();
    testShared();
    if (g_fail) {
        std::printf("%d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("shared study code: all checks passed\n");
    return 0;
}
