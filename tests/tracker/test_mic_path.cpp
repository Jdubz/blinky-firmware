// mic_path.h against made-up rooms with known answers: a filter, a delay, a clock drift, noise, distortion and a
// speaker whose highs drop under loud bass. MICP_MUTANT 1-7 must fail.
#include <cstdio>
#include <functional>

#include "mic_path.h"

using namespace micp;
static int failed = 0;
#define CHECK(c, ...) do { if (!(c)) { failed++; std::printf("  FAIL %d: ", __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static V room() {   // direct sound at PRE, echoes and a decay; nothing above 6 kHz or so (a two-tap smoothing)
    V h(PRE + POST);
    std::mt19937_64 r(7);
    std::normal_distribution<double> nd;
    h[PRE] = 0.05;
    h[PRE + 37] = -0.02;
    for (int k = 60; k < 2500; k++) h[static_cast<size_t>(PRE + k)] += 0.002 * nd(r) * std::exp(-k / 400.0);
    V o = h;
    for (size_t i = 1; i + 1 < h.size(); i++) o[i] = 0.25 * h[i - 1] + 0.5 * h[i] + 0.25 * h[i + 1];
    return o;
}
// What a chip would record: speaker(file), the room, its delay and clock, noise of rms `noise`.
static V chip(const std::function<V(V)>& speaker, double delayS, double ppm, double noise) {
    const V v = convolve(speaker(render(RATE)), room(), PRE);
    V rec(static_cast<size_t>((TOTAL_S + 0.8) * RATE));
    std::mt19937_64 r(3);
    std::normal_distribution<double> nd;
    for (size_t n = 0; n < rec.size(); n++) {
        const double t = (static_cast<double>(n) - delayS * RATE) / (1 + ppm * 1e-6);
        rec[n] = std::nearbyint((at(v, t) + noise * nd(r)) * 32768) / 32768;
    }
    return rec;
}
static double errDb(const V& a, const V& b, double loHz, double hiHz) {   // a - b against b, inside a band
    const CV A = spectrum(a, 32768), B = spectrum(b, 32768);
    double d = 0, e = 0;
    for (size_t k = static_cast<size_t>(loHz * 32768 / RATE); k < static_cast<size_t>(hiHz * 32768 / RATE); k++) d += std::norm(A[k] - B[k]), e += std::norm(B[k]);
    return db(d / e);
}

// An impulse response's level in each third of an octave, dB
static V levels(const V& ir) {
    const CV X = spectrum(ir, 32768);
    V o;
    for (double f : thirds()) o.push_back(db(third(X, f)));
    return o;
}

int main() {
    const auto linear = [](V x) { return x; };
    std::printf("a linear room: the filter, the delay, the drift, the noise\n");
    const Measured m = measure(chip(linear, 0.2137, 60, 5e-4));
    CHECK(errDb(m.path.ir, room(), 40, 7000) < -30, "the filter is %.1f dB off", errDb(m.path.ir, room(), 40, 7000));
    CHECK(std::fabs(m.delayS - 0.2137) < 2e-5, "delay %.6f", m.delayS);
    CHECK(std::fabs(m.ppm - 60) < 1, "drift %.2f ppm", m.ppm);
    CHECK(m.jitter < 0.05, "jitter %.3f samples", m.jitter);
    CHECK(m.repeatDb < -30, "repeatability %.1f dB", m.repeatDb);
    CHECK(std::fabs(noiseRms(m.path) / 5e-4 - 1) < 0.05, "noise rms %.3g", noiseRms(m.path));
    for (size_t l = 0; l < m.levelDb.size(); l++)
        for (size_t i = 2; i < 23; i++) CHECK(std::fabs(m.levelDb[l][i]) < 0.6, "level %.0f dB at %.0f Hz reads %+.2f dB", m.levels[l], thirds()[i], m.levelDb[l][i]);   // to 5 kHz: above, this room leaves the quietest sweep under the noise
    for (size_t i = 0; i < thirds().size(); i++)
        if (thirds()[i] >= 250) CHECK(std::fabs(m.bassDb[i]) < 0.6, "bass changes %.0f Hz by %+.2f dB in a linear room", thirds()[i], m.bassDb[i]);
    CHECK(m.harmonicDb[1][10] < -45, "distortion %.1f dB in a linear room", m.harmonicDb[1][10]);
    CHECK(m.highDb < -40, "nothing above 8 kHz was in the recording: %.1f dB", m.highDb);

    std::printf("the convolution, against its definition\n");
    {
        std::mt19937_64 g(3);
        std::normal_distribution<double> d;
        for (size_t nx : {1u, 90u, 97u, 98u, 1000u}) {   // blocks of 97 (128 - 32 + 1): one short, exact, one over, many
            V x(nx), h(32);
            for (double& v : x) v = d(g);
            for (double& v : h) v = d(g);
            const V y = convolve(x, h, 10);
            double worst = 0;
            for (size_t i = 0; i < nx; i++) {
                double want = 0;
                for (size_t k = 0; k < h.size(); k++)
                    if (i + 10 >= k && i + 10 - k < nx) want += h[k] * x[i + 10 - k];
                worst = std::max(worst, std::fabs(y[i] - want));
            }
            CHECK(y.size() == nx && worst < 1e-12, "%zu samples: off by %.2g", nx, worst);
        }
    }

    std::printf("applying it: the file as the room gives it, and the noise\n");
    std::mt19937_64 r(11);
    std::normal_distribution<double> nd;
    V song(5 * RATE);
    for (double& v : song) v = 0.1 * nd(r);
    const V want = convolve(song, room(), PRE), got = apply(song, m.path, 5);
    V rest(got.size());
    double s = 0;
    for (size_t i = 0; i < got.size(); i++) rest[i] = got[i] - want[i], s += rest[i] * rest[i];
    CHECK(std::fabs(std::sqrt(s / static_cast<double>(rest.size())) / 5e-4 - 1) < 0.15, "apply is %.3g from the room's own, the noise is 5e-4",
          std::sqrt(s / static_cast<double>(rest.size())));

    std::printf("another room: a tilted response, no delay\n");
    CHECK(vary(m.path, 0).ir == m.path.ir, "seed 0 changed the path");
    const V tilt0 = levels(m.path.ir);
    double most = 0;
    for (uint64_t k = 1; k <= 20; k++) {
        const Path o = vary(m.path, k);
        const V t = levels(o.ir);
        std::mt19937_64 g(k);   // the same draws: level, noise, tilt
        double d[3];
        for (double& v : d) v = 2 * (static_cast<double>(g() >> 11) / 9007199254740992.0) - 1;
        for (size_t i = 3; i < 23; i++) {
            const double want = 6 * d[0] + d[2] * std::log2(thirds()[i] / 1000);
            CHECK(std::fabs(t[i] - tilt0[i] - want) < 0.5, "seed %d, %.0f Hz: %+.2f dB, want %+.2f", static_cast<int>(k), thirds()[i], t[i] - tilt0[i], want);
        }
        const size_t at0 = static_cast<size_t>(std::max_element(m.path.ir.begin(), m.path.ir.end()) - m.path.ir.begin());
        const size_t at1 = static_cast<size_t>(std::max_element(o.ir.begin(), o.ir.end()) - o.ir.begin());
        CHECK(at0 == at1, "seed %d moved the direct sound from %zu to %zu", static_cast<int>(k), at0, at1);
        CHECK(std::fabs(20 * std::log10(noiseRms(o) / noiseRms(m.path)) - 6 * d[1]) < 1e-6, "the noise's level");
        most = std::max(most, std::fabs(d[2]));
    }
    CHECK(most > 0.5, "no real tilt was drawn");

    std::printf("a square-law speaker: the second harmonic, at every level\n");
    const Measured q = measure(chip([](V x) { for (double& v : x) v += 0.1 * v * v; return x; }, 0.15, -40, 0));
    for (size_t l = 0; l < q.harmonicAt.size(); l++) {   // a sine of peak A: the harmonic is 0.1 A / 2 of it, through a room near flat
        const double expect = 20 * std::log10(0.05 * fromDb(q.harmonicAt[l]));
        double mean = 0;
        int n = 0;
        for (size_t i = 6; i < 18; i++) mean += q.harmonicDb[l][i], n++;
        CHECK(std::fabs(mean / n - expect) < 1.5, "at %.0f dBFS %.1f dB, want %.1f", q.harmonicAt[l], mean / n, expect);
    }
    CHECK(errDb(q.path.ir, room(), 40, 7000) < -28, "distortion leaked into the filter: %.1f dB", errDb(q.path.ir, room(), 40, 7000));

    std::printf("a speaker whose output halves while loud bass plays\n");
    const Measured b = measure(chip([](V x) {
        for (const Sweep& w : layout())
            if (w.tag == "bass")
                for (size_t i = static_cast<size_t>(w.start * RATE); i < static_cast<size_t>((w.start + w.dur) * RATE); i++) x[i] *= 0.5;
        return x; }, 0.2, 20, 1e-4));
    for (size_t i = 10; i < thirds().size(); i++) CHECK(std::fabs(b.bassDb[i] + 6.02) < 0.6, "%.0f Hz reads %+.2f dB, want -6", thirds()[i], b.bassDb[i]);

    std::printf("the file: what was saved is what is read, and a cut one is refused\n");
    const std::string f = "build/mic_path_test.txt";
    save(m.path, f);
    const Path p = load(f);
    CHECK(errDb(p.ir, m.path.ir, 20, 8000) < -150 && std::fabs(noiseRms(p) / noiseRms(m.path) - 1) < 1e-9, "changed by the file");
    std::ifstream in(f);
    std::string all((std::istreambuf_iterator<char>(in)), {});
    std::ofstream(f) << all.substr(0, all.size() - 200);
    bool refused = false;
    try {
        load(f);
    } catch (const std::runtime_error&) {
        refused = true;
    }
    CHECK(refused, "a cut file was read");
    std::remove(f.c_str());
    std::printf(failed ? "%d check(s) FAILED\n" : "all passed\n", failed);
    return failed ? 1 : 0;
}
