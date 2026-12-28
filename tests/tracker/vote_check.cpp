// 4e's harness check in CI (docs/COUPLED_RHYTHM_PLAN_2026_12.md 5.3g; blinky-things/audio/VerifierVote.h): the vote
// run on real music, where its every path is taken, with the harness's invariants (VoteCheck: every emitted onset,
// every pick against the verifier's own settlement, EARLY's quantile against a replica) deciding. A test, not a study:
// it reads no drum score.
//
// On one complete review (default techno-deep-ambience, at the device's -50 dB, 60 fps, loop jitter 0.25, seed 1):
//   DEFAULT   the switches absent and --verifier-vote=early --vote-memory=locked (the two DEFAULT_MODEs) write
//             byte-identical rows, and the vote off's differ;
//   WAIT      (this and EARLY without the memory) the harness exits 0 (invariants held) with picks held, kept late and dropped, none early or flushed;
//   EARLY     exits 0 with picks early-kept as well, and its quantile warmed up;
//   MEMORY    --vote-memory=locked and =always exit 0 (every decision the memory's rule, written out again in the
//             harness), decisions made on repeats and some of them turned; their rows aren't =off's;
//   NO RS     without the rhythm signals there is no score: wait passes every pick, its rows the switch off's;
//   MUTANT    the harness built with VV_MUTANT=9 (the vote stepped before the frame's snare step) must fail WAIT, and with
//             VM_MUTANT=1 (--memory-mutant: no gate, a clear score averaged away) must fail MEMORY.
//   g++ -std=c++17 -O2 -Itests/tracker tests/tracker/vote_check.cpp -o build/vote_check
//   build/vote_check --harness build/tracker_harness_ubsan [--mutant build/tracker_harness_vv_m9]
//     [--memory-mutant build/tracker_harness_vm_m1] [--ffmpeg PATH]
//     [--corpus corpus/edm] [--track STEM]
// Exit 0 when every check holds, 1 otherwise.

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "gate_io.h"

namespace {

struct Counts {
    long long picks = -1, unmatched = -1, warmup = -1, early = -1, held = -1, keptLate = -1, dropped = -1,
              flushed = -1, qn = -1, recalled = -1, changed = -1;
};

long long field(const std::string& line, const char* k) {
    const std::string key = std::string(" ") + k + "=";
    const size_t p = line.find(key);
    if (p == std::string::npos) throw std::runtime_error(std::string("[VERIFIER-VOTE] has no ") + k);
    return std::atoll(line.c_str() + p + key.size());
}

Counts parse(const std::string& err) {
    const size_t at = err.find("[VERIFIER-VOTE] ");
    if (at == std::string::npos) throw std::runtime_error("no [VERIFIER-VOTE] line");
    const std::string line = err.substr(at, err.find('\n', at) - at);
    std::printf("  %s\n", line.c_str());
    Counts c;
    c.picks = field(line, "picks");
    c.unmatched = field(line, "unmatched");
    c.warmup = field(line, "warmup");
    c.early = field(line, "early");
    c.held = field(line, "held");
    c.keptLate = field(line, "kept_late");
    c.dropped = field(line, "dropped");
    c.flushed = field(line, "flushed");
    c.qn = field(line, "q_n");
    c.recalled = field(line, "recalled");
    c.changed = field(line, "changed");
    return c;
}

int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) failures++;
}

}  // namespace

int main(int argc, char** argv) {
    std::string harness, mutant, memMutant, ffmpeg, corpus = "corpus/edm", track = "techno-deep-ambience";
    for (int i = 1; i < argc; i++) {
        const std::string k = argv[i];
        if (i + 1 >= argc) {
            std::fprintf(stderr, "%s needs a value\n", k.c_str());
            return 2;
        }
        const std::string v = argv[++i];
        if (k == "--harness") harness = v;
        else if (k == "--mutant") mutant = v;
        else if (k == "--memory-mutant") memMutant = v;
        else if (k == "--ffmpeg") ffmpeg = v;
        else if (k == "--corpus") corpus = v;
        else if (k == "--track") track = v;
        else {
            std::fprintf(stderr, "unknown %s\n", k.c_str());
            return 2;
        }
    }
    if (harness.empty()) {
        std::fprintf(stderr, "usage: %s --harness PATH [--mutant PATH] [--ffmpeg PATH] [--corpus DIR] [--track STEM]\n",
                     argv[0]);
        return 2;
    }
    try {
        ffmpeg = gate::findFfmpeg(ffmpeg);
        const char* tmpEnv = std::getenv("TMPDIR");
        std::string tmpl = std::string(tmpEnv && *tmpEnv ? tmpEnv : "/tmp") + "/vote_check.XXXXXX";
        if (!mkdtemp(tmpl.data())) throw std::runtime_error("mkdtemp failed");
        const std::string tmp = tmpl, pcm = tmp + "/in.pcm";
        gate::decodeTrack(ffmpeg, corpus + "/" + track + ".mp3", pcm, -50.0);
        auto run = [&](const std::string& exe, const std::string& tag, const std::vector<std::string>& extra) {
            std::vector<std::string> a = {exe, pcm, tmp + "/" + tag + ".csv", "60", "0.25", "1"};
            a.insert(a.end(), extra.begin(), extra.end());
            return gate::run(a, tmp + "/" + tag);
        };
        std::printf("4e vote check on %s\n", track.c_str());

        std::printf("DEFAULT\n");
        const gate::Run absent = run(harness, "absent", {});
        const gate::Run off = run(harness, "off", {"--verifier-vote=off"});
        const gate::Run e = run(harness, "early", {"--verifier-vote=early", "--vote-memory=off"});
        const gate::Run def = run(harness, "default", {"--verifier-vote=early", "--vote-memory=locked"});
        check(absent.exitCode == 0 && off.exitCode == 0 && def.exitCode == 0, "the switches absent, given and the vote off: exit 0");
        const std::string ra = gate::slurp(tmp + "/absent.csv"), ro = gate::slurp(tmp + "/off.csv");
        check(!ra.empty() && ra == gate::slurp(tmp + "/default.csv"), "the switches absent: early with the memory while locked, byte-identical");
        check(!ro.empty() && ra != ro, "the vote off: other rows than the default's");

        std::printf("WAIT\n");
        const gate::Run w = run(harness, "wait", {"--verifier-vote=wait", "--vote-memory=off"});
        check(w.exitCode == 0, "wait: exit 0, every invariant held" + (w.exitCode ? ": " + w.err.substr(0, 600) : ""));
        if (w.exitCode == 0) {
            const Counts c = parse(w.err);
            check(c.held > 0 && c.keptLate > 0 && c.dropped > 0, "wait: picks held, kept late and dropped");
            check(c.early == 0 && c.flushed == 0, "wait: none early, none flushed");
            check(c.unmatched + c.warmup + c.held == c.picks, "wait: every pick unmatched, in the warm-up or held");
            check(c.keptLate + c.dropped >= c.held - 1, "wait: every held pick decided (one may end the run held)");
        }

        std::printf("EARLY\n");
        check(e.exitCode == 0, "early: exit 0, every invariant held" + (e.exitCode ? ": " + e.err.substr(0, 600) : ""));
        if (e.exitCode == 0) {
            const Counts c = parse(e.err);
            check(c.early > 0 && c.held > 0 && c.dropped > 0, "early: picks early-kept, held and dropped");
            check(c.qn >= 32, "early: the quantile warmed up");
            check(c.unmatched + c.warmup + c.early + c.held == c.picks, "early: every pick accounted for");
        }

        std::printf("MEMORY\n");
        const std::string re = gate::slurp(tmp + "/early.csv");
        check(!re.empty(), "without the memory: rows written");
        for (const char* name : {"locked", "always"}) {
            const std::string tag = std::string("mem_") + name;
            const gate::Run m = run(harness, tag, {"--verifier-vote=early", std::string("--vote-memory=") + name});
            check(m.exitCode == 0, tag + ": exit 0, every invariant held" + (m.exitCode ? ": " + m.err.substr(0, 600) : ""));
            if (m.exitCode != 0) continue;
            const Counts c = parse(m.err);
            check(c.recalled > 0 && c.changed > 0 && c.changed < c.recalled, tag + ": decisions on repeats, some turned");
            check(gate::slurp(tmp + "/" + tag + ".csv") != re, tag + ": other rows than without it");
        }

        std::printf("NO RHYTHM SIGNALS\n");
        const gate::Run nOff = run(harness, "nrs_off", {"--no-rhythm-signals=1", "--verifier-vote=off"});
        const gate::Run nWait = run(harness, "nrs_wait", {"--no-rhythm-signals=1", "--verifier-vote=wait"});
        check(nOff.exitCode == 0 && nWait.exitCode == 0,
              "no rhythm signals: exit 0, every invariant held" + (nWait.exitCode ? ": " + nWait.err.substr(0, 600) : ""));
        const std::string rn = gate::slurp(tmp + "/nrs_off.csv"), rw = gate::slurp(tmp + "/nrs_wait.csv");
        check(!rn.empty() && rn == rw, "no rhythm signals: wait's rows are the switch off's (every pick passed)");

        if (!mutant.empty()) {
            std::printf("MUTANT 9 (the vote before the snare step)\n");
            const gate::Run m = run(mutant, "mutant", {"--verifier-vote=wait"});
            check(m.exitCode != 0 && m.err.find("verifier vote invariant") != std::string::npos,
                  "mutant 9: the invariants refuse it");
        }
        if (!memMutant.empty()) {
            std::printf("MEMORY MUTANT 1 (no gate: a clear score averaged away)\n");
            const gate::Run m = run(memMutant, "mem_mutant", {"--verifier-vote=early", "--vote-memory=always"});
            check(m.exitCode != 0 && m.err.find("verifier vote invariant") != std::string::npos,
                  "memory mutant 1: the invariants refuse it");
        }
        std::filesystem::remove_all(tmp);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[VOTE CHECK FAIL] %s\n", ex.what());
        return 1;
    }
    std::printf("%s\n", failures ? "4e vote check FAILED" : "4e vote check passed");
    return failures ? 1 : 0;
}
