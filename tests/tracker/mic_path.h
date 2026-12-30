#pragma once
// The path from a song file to the chip's microphone samples (speaker, room, microphone), measured once from a test
// signal and then applied to songs offline, so the firmware's own C++ hears them as the chip would (hit nudge model:
// training songs never go in clean). Not measured from the 18 reviewed tracks: they are the model's final test.
//
// The signal: exponential sine sweeps (Farina, "Simultaneous measurement of impulse response and distortion with a
// swept-sine technique", AES 108, 2000). Dividing the recording's spectrum by the sweep's gives the impulse response;
// a sweep of rate L = T / ln(f2 / f1) puts the n-th harmonic's response L ln(n) s BEFORE the linear one, so distortion
// is measured apart from the filter and doesn't leak into it. layout(): silence (the room's noise), the same sweep
// four times (repeatability, and the two clocks' drift over 100 s), three other levels (is the path linear?), a quiet
// sweep alone and over a loud 55 Hz tone (does loud bass change what is heard above it?), and one above the
// microphone's 8 kHz band (does it fold down?).
//
// The clocks: the recording starts before the sound and its sample clock isn't the player's. The four equal sweeps'
// responses are aligned by cross-correlation; the line through their offsets gives the delay and the drift, and the
// recording is resampled onto the signal's clock before anything is averaged (repeated until nothing is left).
//
// apply(): song at 16 kHz * impulse response (absolute gain, so a song keeps its own level) + noise with the measured
// spectrum. What it can't copy is what isn't linear (measured here: harmonics, level, bass) and other sounds in the room.
//
// Known answers and must-fail mutants (MICP_MUTANT 1-7): test_mic_path.cpp. Recordings are room audio: never published.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef MICP_MUTANT
#define MICP_MUTANT 0
#endif

namespace micp {

using V = std::vector<double>;
using C = std::complex<double>;
using CV = std::vector<C>;
constexpr double PI = 3.14159265358979323846;
constexpr int RATE = 16000;
constexpr int PRE = 160;           // samples kept before the direct sound (10 ms)
constexpr int POST = 6000;         // and after it (375 ms: the room's decay)
constexpr int NOISE_N = 512;       // the noise spectrum's frame
constexpr double MAX_DELAY_S = 1.0;

inline double db(double power) { return 10.0 * std::log10(std::max(power, 1e-30)); }
inline double fromDb(double d) { return std::pow(10.0, d / 20.0); }

// In place, n a power of two; the inverse is scaled by 1/n.
inline void fft(CV& a, bool inverse) {
    const size_t n = a.size();
    if (n == 0 || (n & (n - 1))) throw std::runtime_error("fft: the size isn't a power of two");
    for (size_t i = 1, j = 0; i < n; i++) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    CV w(n / 2);
    for (size_t k = 0; k < n / 2; k++) w[k] = std::polar(1.0, (inverse ? 2.0 : -2.0) * PI * static_cast<double>(k) / static_cast<double>(n));
    for (size_t len = 2; len <= n; len <<= 1) {
        const size_t half = len / 2, step = n / len;
        for (size_t i = 0; i < n; i += len)
            for (size_t k = 0; k < half; k++) {
                const C u = a[i + k], v = a[i + k + half] * w[k * step];
                a[i + k] = u + v;
                a[i + k + half] = u - v;
            }
    }
    if (inverse)
        for (C& x : a) x /= static_cast<double>(n);
}
inline size_t pow2(size_t n) {
    size_t p = 1;
    while (p < n) p *= 2;
    return p;
}
inline CV spectrum(const V& x, size_t n) {
    CV a(n);
    if (x.size() > n) throw std::runtime_error("spectrum: the signal is longer than the transform");
    for (size_t i = 0; i < x.size(); i++) a[i] = x[i];
    fft(a, false);
    return a;
}
// x * h, h's sample `zero` at no delay; as long as x.
// In blocks a few times h's length, added where they overlap (one transform of a whole song is slow: it outgrows the
// caches).
inline V convolve(const V& x, const V& h, size_t zero) {
    const size_t n = pow2(4 * h.size()), step = n - h.size() + 1;
    const CV b = spectrum(h, n);
    V y(x.size());
    for (size_t from = 0; from < x.size(); from += step) {
        const size_t to = std::min(x.size(), from + step);
        CV a = spectrum(V(x.begin() + static_cast<long>(from), x.begin() + static_cast<long>(to)), n);
        for (size_t i = 0; i < n; i++) a[i] *= b[i];
        fft(a, true);
        for (size_t i = from < zero ? zero - from : 0; i < to - from + h.size() - 1 && from + i - zero < y.size(); i++)
            y[from + i - zero] += a[i].real();
    }
    return y;
}
// x at a fractional position (windowed sinc, 48 taps); 0 outside it.
inline double at(const V& x, double t) {
    const long i = static_cast<long>(std::floor(t));
    double s = 0;
    for (long k = i - 23; k <= i + 24; k++) {
        if (k < 0 || k >= static_cast<long>(x.size())) continue;
        const double u = t - static_cast<double>(k);
        s += x[static_cast<size_t>(k)] * (0.5 + 0.5 * std::cos(PI * u / 24.5)) * (std::fabs(u) < 1e-9 ? 1.0 : std::sin(PI * u) / (PI * u));
    }
    return s;
}

// ---- the signal ----------------------------------------------------------------------------------------------------

struct Sweep {
    std::string tag;
    double start, dur, f1, f2, peakDb;
    double toneHz = 0, toneDb = 0;   // a steady tone under it
    double rate() const { return dur / std::log(f2 / f1); }   // L
    double value(double t) const {   // t from the sweep's start, the tone left out
        if (t < 0 || t >= dur) return 0;
        const double in = 0.05, out = 0.01;
        double w = 1;
        if (t < in) w = 0.5 - 0.5 * std::cos(PI * t / in);
        if (t > dur - out) w = std::min(w, 0.5 - 0.5 * std::cos(PI * (dur - t) / out));
        return w * fromDb(peakDb) * std::sin(2 * PI * f1 * rate() * (std::exp(t / rate()) - 1));
    }
    double tone(double t) const {
        if (toneHz <= 0 || t < 0 || t >= dur) return 0;
        const double w = std::min({1.0, t / 0.1, (dur - t) / 0.1});
        return w * fromDb(toneDb) * std::sin(2 * PI * toneHz * t);
    }
};
constexpr double SILENCE_S = 5.0, STD_DB = -9.0, TOTAL_S = 111.5;
inline std::vector<Sweep> layout() {
    std::vector<Sweep> s;
    double t = SILENCE_S;
    auto add = [&](const char* tag, double dur, double f1, double f2, double level, double hz = 0, double hzDb = 0) {
        s.push_back({tag, t, dur, f1, f2, level, hz, hzDb});
        t += dur + 1.5;
    };
    for (int i = 0; i < 3; i++) add("std", 10, 20, 7900, STD_DB);
    add("level", 10, 20, 7900, -3);
    add("level", 10, 20, 7900, -15);
    add("level", 10, 20, 7900, -21);
    add("quiet", 8, 200, 7900, -21);
    add("bass", 8, 200, 7900, -21, 55, -6);
    add("high", 5, 8200, 20000, STD_DB);
    add("std", 10, 20, 7900, STD_DB);
    return s;
}
inline V render(int rate) {
    V x(static_cast<size_t>(TOTAL_S * rate));
    for (const Sweep& s : layout())
        for (size_t i = static_cast<size_t>(s.start * rate); i < x.size() && static_cast<double>(i) / rate < s.start + s.dur; i++) {
            const double t = static_cast<double>(i) / rate - s.start;
            if (s.f2 < rate / 2.0) x[i] += s.value(t);
            x[i] += s.tone(t);
        }
    return x;
}

// ---- the measured path ---------------------------------------------------------------------------------------------

struct Path {
    V ir;      // PRE + POST samples at RATE, the direct sound at PRE; recording units per file unit
    V noise;   // NOISE_N / 2 + 1 values: the noise's power per sample at each frequency (a white noise of variance v: v)
};
inline double noiseRms(const Path& p) {
    double s = 0;
    for (size_t k = 0; k < p.noise.size(); k++) s += p.noise[k] * (k == 0 || k + 1 == p.noise.size() ? 1 : 2);
    return std::sqrt(s / NOISE_N);
}
inline void save(const Path& p, const std::string& file) {
    std::ofstream f(file);
    f.precision(12);
    f << "mic_path 1\nir " << p.ir.size() << "\n";
    for (double v : p.ir) f << v << "\n";
    f << "noise " << p.noise.size() << "\n";
    for (double v : p.noise) f << v << "\n";
    f << "end\n";
    f.close();
    if (!f) throw std::runtime_error("can't write " + file);
}
inline Path load(const std::string& file) {
    std::ifstream f(file);
    std::string word;
    int version = 0;
    auto block = [&](const char* name, size_t want) {
        size_t n = 0;
        if (!(f >> word >> n) || word != name || n != want) throw std::runtime_error(file + ": no " + name + " of " + std::to_string(want));
        V v(n);
        for (double& x : v)
            if (!(f >> x) && MICP_MUTANT != 4) throw std::runtime_error(file + ": " + name + " cut short");   // mutant 4
        return v;
    };
    if (!(f >> word >> version) || word != "mic_path" || version != 1) throw std::runtime_error(file + ": not a mic_path 1 file");
    Path p;
    p.ir = block("ir", PRE + POST);
    p.noise = block("noise", NOISE_N / 2 + 1);
    if ((!(f >> word) || word != "end") && MICP_MUTANT != 4) throw std::runtime_error(file + ": cut short");
    return p;
}
// Another room of the same kind, for a training song: the level and the noise each up or down by as much as 6 dB, and the
// response tilted about 1 kHz by up to 1 dB an octave either way (the tilt has no delay, so the hits stay where they are).
// Seed 0 is the path as measured.
inline Path vary(Path p, uint64_t seed) {
    if (seed == 0) return p;
    std::mt19937_64 rng(seed);
    const auto draw = [&](double most) { return most * (2 * (static_cast<double>(rng() >> 11) / 9007199254740992.0) - 1); };
    const double level = draw(6), noise = draw(6), tilt = draw(1);
    const size_t n = pow2(4 * p.ir.size());
    CV a = spectrum(p.ir, n);
    for (size_t k = 0; k < n; k++) {
        const double hz = std::clamp(static_cast<double>(std::min(k, n - k)) * RATE / static_cast<double>(n), 40.0, 8000.0);
        a[k] *= fromDb(level + (MICP_MUTANT == 7 ? -1 : 1) * tilt * std::log2(hz / 1000));   // mutant 7: tilted the other way
    }
    fft(a, true);
    for (size_t i = 0; i < p.ir.size(); i++) p.ir[i] = a[i].real();
    for (double& v : p.noise) v *= std::pow(10.0, noise / 10);
    return p;
}
// A song (16 kHz, full scale 1) as the chip's microphone would hear it.
inline V apply(const V& song, const Path& p, uint64_t seed) {
    V y = convolve(song, p.ir, PRE);
    CV g(NOISE_N);
    for (int k = 0; k < NOISE_N; k++) g[static_cast<size_t>(k)] = std::sqrt(p.noise[static_cast<size_t>(std::min(k, NOISE_N - k))]);
    fft(g, true);
    V h(NOISE_N);
    double before = 0, after = 0;
    for (int k = 0; k < NOISE_N; k++) {
        const double v = g[static_cast<size_t>((k + NOISE_N / 2) % NOISE_N)].real();
        h[static_cast<size_t>(k)] = v * (0.5 - 0.5 * std::cos(2 * PI * k / NOISE_N));
        before += v * v;
        after += h[static_cast<size_t>(k)] * h[static_cast<size_t>(k)];
    }
    if (after > 0)
        for (double& v : h) v *= std::sqrt(before / after);   // the window keeps the noise's power
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd;
    V w(song.size());
    for (double& v : w) v = nd(rng);
    const V n = convolve(w, h, NOISE_N / 2);
    if (MICP_MUTANT != 3)   // mutant 3: no noise
        for (size_t i = 0; i < y.size(); i++) y[i] += n[i];
    return y;
}

// ---- the measurement -----------------------------------------------------------------------------------------------

constexpr size_t IR_N = 1u << 19;    // a sweep's transform (32.8 s: its 11.5 s, and the harmonics before zero)
constexpr double GAP_S = 1.4;        // after a sweep, its room decay

// The response of one sweep in y (on the signal's clock): index 0 is no delay, negative times wrap to the end.
inline V response(const V& y, const Sweep& s) {
    V x(static_cast<size_t>(s.dur * RATE)), r;
    for (size_t i = 0; i < x.size(); i++) x[i] = s.value(static_cast<double>(i) / RATE);
    const size_t from = static_cast<size_t>(std::llround(s.start * RATE)), n = static_cast<size_t>((s.dur + GAP_S) * RATE);
    if (from + n > y.size()) throw std::runtime_error("the recording ends before the sweep at " + std::to_string(s.start) + " s does");
    r.assign(y.begin() + static_cast<long>(from), y.begin() + static_cast<long>(from + n));
    const CV X = spectrum(x, IR_N);
    CV Y = spectrum(r, IR_N);
    double top = 0;
    for (const C& v : X) top = std::max(top, std::norm(v));
    for (size_t k = 0; k < IR_N; k++) {
        const double hz = static_cast<double>(std::min(k, IR_N - k)) * RATE / IR_N;
        const auto ramp = [](double u) { return u <= 0 ? 0.0 : (u >= 1 ? 1.0 : 0.5 - 0.5 * std::cos(PI * u)); };
        const double lo = s.f1 * 0.9, hi = s.f2;   // the sweep's band, its edges ramped
        const double w = ramp((hz - lo) / (s.f1 * 0.3)) * ramp((hi - hz) / (0.03 * hi));
        Y[k] = w > 0 ? Y[k] * std::conj(X[k]) / (std::norm(X[k]) + 1e-7 * top) * w : C(0);
    }
    fft(Y, true);
    V h(IR_N);
    for (size_t i = 0; i < IR_N; i++) h[i] = Y[i].real();
    return h;
}
inline double wrapped(const V& h, long i) {
    const long n = static_cast<long>(h.size());
    return h[static_cast<size_t>(((i % n) + n) % n)];
}
// From `from` for `len` samples, tapered at both ends (a quarter of `pre` before zero, half of what follows).
inline V cut(const V& h, long zero, int pre, int post) {
    V o(static_cast<size_t>(pre + post));
    for (int k = -pre; k < post; k++) {
        double w = 1;
        if (k < -pre / 2) w = 0.5 - 0.5 * std::cos(PI * (k + pre) / (pre - pre / 2));
        if (k > post / 2) w = 0.5 + 0.5 * std::cos(PI * (k - post / 2) / (post - post / 2));
        o[static_cast<size_t>(k + pre)] = w * wrapped(h, zero + k);
    }
    return o;
}
// Power of x's spectrum in a third of an octave around hz.
inline double third(const CV& X, double hz) {
    const double n = static_cast<double>(X.size());
    double s = 0;
    int c = 0;
    for (size_t k = static_cast<size_t>(std::ceil(hz / 1.1225 * n / RATE)); k <= static_cast<size_t>(hz * 1.1225 * n / RATE) && k <= X.size() / 2; k++) {
        s += std::norm(X[k]);
        c++;
    }
    return c ? s / c : 0;
}
inline const V& thirds() {
    static const V f = {31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 7000};
    return f;
}

struct Measured {
    Path path;
    double delayS = 0, ppm = 0;    // the sound's delay into the recording; its clock against the player's (+: the chip counts slower)
    double jitter = 0;             // samples: the four sweeps' largest distance from the line
    double repeatDb = 0;           // the worst equal sweep's difference from their mean, against the mean
    double peak = 0;               // the recording's largest sample (1 = full scale)
    double highDb = 0;             // what the sweep above 8 kHz left in the band, against the equal one inside it
    double decay60 = 0;            // s: the room's decay, from the fall between -5 and -25 dB (T20)
    V respDb;                      // per third octave, dB: recording over file
    std::vector<double> levels;    // the other levels, dBFS
    std::vector<V> levelDb;        // each level's response minus respDb, per third
    V bassDb;                      // with the loud 55 Hz tone minus without, per third (NaN under 250 Hz)
    std::vector<double> harmonicAt;            // the levels the distortion was measured at
    std::vector<V> harmonicDb, harmonicFloor;  // per third (the fundamental): harmonics 2-5 against it; and the same of noise
};

inline Measured measure(const V& rec) {
    Measured m;
    for (double v : rec) m.peak = std::max(m.peak, std::fabs(v));
    const std::vector<Sweep> plan = layout();
    std::vector<Sweep> eq;
    for (const Sweep& s : plan)
        if (s.tag == "std") eq.push_back(s);
    // The delay, to a sample: the first sweep's response in the recording as it is, its largest value within MAX_DELAY_S.
    V padded = rec;
    padded.resize(std::max(padded.size(), static_cast<size_t>((TOTAL_S + MAX_DELAY_S) * RATE)));
    const V h0 = response(padded, eq[0]);
    long d0 = 0;
    for (long i = 0; i < static_cast<long>(MAX_DELAY_S * RATE); i++)
        if (std::fabs(wrapped(h0, i)) > std::fabs(wrapped(h0, d0))) d0 = i;
    // The recording on the signal's clock: sample `origin` at its start, `step` recording samples per signal sample.
    // Drift also stretches each sweep (10 samples at 60 ppm), so what is left is measured again on the corrected
    // recording until nothing is.
    double origin = static_cast<double>(d0), step = 1;
    V y(static_cast<size_t>(TOTAL_S * RATE));
    std::vector<V> full;
    const int W = 1024;
    for (int pass = 0;; pass++) {
        for (size_t i = 0; i < y.size(); i++) y[i] = at(rec, origin + static_cast<double>(i) * step);
        full.clear();
        V ts, os;
        for (const Sweep& s : eq) {
            full.push_back(response(y, s));
            const V ref = cut(full[0], 0, W, W);
            V c(401);
            for (int lag = -200; lag <= 200; lag++)
                for (int k = -W; k < W; k++) c[static_cast<size_t>(lag + 200)] += ref[static_cast<size_t>(k + W)] * wrapped(full.back(), k + lag);
            const size_t b = static_cast<size_t>(std::max_element(c.begin(), c.end()) - c.begin());
            if (b == 0 || b == 400) throw std::runtime_error("the sweep at " + std::to_string(s.start) + " s is over 12 ms from the first one's place");
            double best = 0, bv = -1e300;   // the correlation between the samples, by the same sinc
            for (int i = -100; i <= 100; i++) {
                const double v = at(c, static_cast<double>(b) + i / 100.0);
                if (v > bv) {
                    bv = v;
                    best = static_cast<double>(b) - 200 + i / 100.0;
                }
            }
            ts.push_back(s.start + s.dur / 2);
            os.push_back(best);
        }
        double mt = 0, mo = 0, stt = 0, sto = 0;
        for (size_t i = 0; i < ts.size(); i++) mt += ts[i] / static_cast<double>(ts.size()), mo += os[i] / static_cast<double>(ts.size());
        for (size_t i = 0; i < ts.size(); i++) stt += (ts[i] - mt) * (ts[i] - mt), sto += (ts[i] - mt) * (os[i] - mo);
        const double slope = sto / stt;   // samples per second
        m.jitter = 0;
        for (size_t i = 0; i < ts.size(); i++) m.jitter = std::max(m.jitter, std::fabs(os[i] - mo - slope * (ts[i] - mt)));
        // the direct sound's own place, between samples, on the first sweep
        double peak = 0, pv = 0;
        long top = 0;
        for (long k = -200; k <= 200; k++)
            if (std::fabs(wrapped(full[0], k)) > std::fabs(wrapped(full[0], top))) top = k;
        V near;
        for (long k = top - 40; k <= top + 40; k++) near.push_back(wrapped(full[0], k));
        for (int i = -100; i <= 100; i++) {
            const double v = std::fabs(at(near, 40 + i / 100.0));
            if (v > pv) {
                pv = v;
                peak = static_cast<double>(top) + i / 100.0;
            }
        }
        if (MICP_MUTANT == 1 || (std::fabs(slope) * TOTAL_S < 0.05 && std::fabs(peak) < 0.02)) break;   // mutant 1: no drift
        if (pass == 8) throw std::runtime_error("the clocks don't settle: " + std::to_string(slope * TOTAL_S) + " samples of drift left");
        step *= 1 + slope / RATE;
        origin += peak;
    }
    m.delayS = origin / RATE;
    m.ppm = (step - 1) * 1e6;
    // The filter: the equal sweeps' mean.
    std::vector<V> irs;
    for (const V& h : full) irs.push_back(cut(h, 0, PRE, POST));
    m.path.ir.assign(PRE + POST, 0);
    for (const V& h : irs)
        for (size_t i = 0; i < h.size(); i++) m.path.ir[i] += h[i] / static_cast<double>(irs.size());
    double e = 0;
    for (double v : m.path.ir) e += v * v;
    m.repeatDb = -300;
    for (const V& h : irs) {
        double d = 0;
        for (size_t i = 0; i < h.size(); i++) d += (h[i] - m.path.ir[i]) * (h[i] - m.path.ir[i]);
        m.repeatDb = std::max(m.repeatDb, db(d / e));
    }
    {   // the room's decay (Schroeder's backward integral)
        double tail = 0;
        V fall(POST);
        for (int k = POST - 1; k >= 0; k--) fall[static_cast<size_t>(k)] = tail += m.path.ir[static_cast<size_t>(PRE + k)] * m.path.ir[static_cast<size_t>(PRE + k)];
        int a = -1, b = -1;
        for (int k = 0; k < POST; k++) {
            if (a < 0 && db(fall[static_cast<size_t>(k)] / fall[0]) < -5) a = k;
            if (b < 0 && db(fall[static_cast<size_t>(k)] / fall[0]) < -25) b = k;
        }
        m.decay60 = b > a ? 3.0 * (b - a) / RATE : std::numeric_limits<double>::infinity();
    }
    auto bands = [](const V& ir) {
        const CV X = spectrum(ir, 32768);
        V o;
        for (double f : thirds()) o.push_back(db(third(X, f)));
        return o;
    };
    m.respDb = bands(m.path.ir);
    auto harmonics = [&](const V& h, const Sweep& s) {
        const int len = static_cast<int>(0.25 * RATE);
        const CV H1 = spectrum(cut(h, 0, PRE, len), 32768);
        std::vector<CV> hn;
        for (int n = 2; n <= 5; n++)
            hn.push_back(spectrum(cut(h, std::lround((MICP_MUTANT == 2 ? 1 : -1) * s.rate() * std::log(n) * RATE), PRE, len), 32768));   // mutant 2
        const CV F = spectrum(cut(h, std::lround(-0.7 * RATE), PRE, len), 32768);   // before zero, no harmonic there: noise
        V d, fl;
        for (double f : thirds()) {
            double a = 0, b = 0;
            int used = 0;
            for (int n = 2; n <= 5; n++)
                if (n * f < 7000) a += third(hn[static_cast<size_t>(n - 2)], n * f), b += third(F, n * f), used++;
            d.push_back(used ? db(a / third(H1, f)) : std::nan(""));
            fl.push_back(used ? db(b / third(H1, f)) : std::nan(""));
        }
        m.harmonicAt.push_back(s.peakDb);
        m.harmonicDb.push_back(d);
        m.harmonicFloor.push_back(fl);
    };
    harmonics(full[0], eq[0]);
    V quiet;
    for (const Sweep& s : plan) {
        if (s.tag == "level") {
            const V h = response(y, s);
            V b = bands(cut(h, 0, PRE, POST));
            for (size_t i = 0; i < b.size(); i++) b[i] -= m.respDb[i] + (MICP_MUTANT == 5 ? s.peakDb - STD_DB : 0);   // mutant 5: not per file unit
            m.levels.push_back(s.peakDb);
            m.levelDb.push_back(b);
            harmonics(h, s);
        } else if (s.tag == "quiet") {
            quiet = bands(cut(response(y, s), 0, PRE, POST));
        } else if (s.tag == "bass") {
            m.bassDb = bands(cut(response(y, s), 0, PRE, POST));
            for (size_t i = 0; i < m.bassDb.size(); i++) m.bassDb[i] = thirds()[i] < 250 ? std::nan("") : m.bassDb[i] - quiet[i];
        }
    }
    auto power = [&](double a, double b) {
        double s = 0;
        const size_t i0 = static_cast<size_t>(a * RATE), i1 = static_cast<size_t>(b * RATE);
        for (size_t i = i0; i < i1; i++) s += y[i] * y[i];
        return s / static_cast<double>(i1 - i0);
    };
    const double quietPower = power(1.0, SILENCE_S - 0.2);
    for (const Sweep& s : plan)
        if (s.tag == "high") m.highDb = db(std::max(0.0, power(s.start, s.start + s.dur) - quietPower) / power(eq[0].start, eq[0].start + eq[0].dur));
    // The room's noise: the silence, Hann frames half overlapped.
    m.path.noise.assign(NOISE_N / 2 + 1, 0);
    int frames = 0;
    for (size_t a = RATE; a + NOISE_N <= static_cast<size_t>((SILENCE_S - 0.2) * RATE); a += NOISE_N / 2, frames++) {
        V f(NOISE_N);
        for (int i = 0; i < NOISE_N; i++) f[static_cast<size_t>(i)] = y[a + static_cast<size_t>(i)] * (0.5 - 0.5 * std::cos(2 * PI * i / NOISE_N));
        const CV F = spectrum(f, NOISE_N);
        for (int k = 0; k <= NOISE_N / 2; k++) m.path.noise[static_cast<size_t>(k)] += std::norm(F[static_cast<size_t>(k)]) / (NOISE_N * 0.375);
    }
    for (double& v : m.path.noise) v /= frames;
    if (MICP_MUTANT == 6) std::rotate(m.path.ir.begin(), m.path.ir.begin() + 8, m.path.ir.end());   // mutant 6: 0.5 ms early
    return m;
}

}  // namespace micp
