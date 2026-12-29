# Tracker harness

Runs the firmware's real `AudioTracker`, `SharedSpectralAnalysis` and `AdaptiveMic` code on the host. It feeds them recorded audio with a simulated main loop, so you can measure rhythm tracking offline and deterministically.

Use it to check that tempo, phase and beat count don't depend on loop rate and don't drift. Phase drift that depends on loop rate is the failure mode the b208 frame-clock rework fixed.

**Default build:** no TFLite, and the onset NN is off (`BLINKY_ONSET_NN_ENABLED=0`), exactly as on devices: onset pulses come from spectral flux.
- Devices ship with the NN off because tuned flux beats the v33 NN on edm/ (F1 0.546 vs 0.480) at 3.7x the frame rate. See the CPU cost model below.

**With the real onset NN (#203):** `tests/tracker/build_host_nn.sh` compiles the Arduino TFLite Micro library for the host and links the harness with `BLINKY_HOST_NN`, so `FrameOnsetNN` runs the embedded model exactly as the device does.
- The kernels are TFLite reference kernels, plus CMSIS-NN's portable C paths (no ARM intrinsics on the host).
- It finds the library installed by `tools/setup_tflite_lib.sh`, or you can pass `--lib <dir>/src`.
- Use `CXX`/`AR` to pick a toolchain, and `JOBS` to set compile parallelism (default: `nproc`).
- With zig, pin `pip install ziglang==0.13.0` (clang 18). Clang 19 and later reject the library's bundled flatbuffers (`stl_emulation.h`), which GCC accepts.
- On Windows (Git Bash), the output is `tracker_harness_nn.exe`.

```bash
CXX="python -m ziglang c++" AR="python -m ziglang ar" tests/tracker/build_host_nn.sh --out build/host_nn
```

```bash
tests/tracker/build_host_nn.sh --out build/host_nn
build/corpus_gate --harness build/host_nn/tracker_harness_nn --compare build/tracker_harness
```

CI's `tracker-harness-nn` job builds it and runs the stress set with it. It also fails if:
- the embedded model is refused (the NN harness exits 5);
- the simulated frame rate with the NN falls below 35 fps (the b208-b210 drain-loop livelock);
- the corpus gate with the NN falls below its floors.

## Build

The harness needs any C++17 compiler (g++, clang++, or `python -m ziglang c++` after `pip install ziglang`):

```bash
c++ -std=c++17 -O2 -DBLINKY_HOST_HARNESS -DARDUINO_ARCH_NRF52 -DBLINKY_PLATFORM_NRF52840 \
    -Iblinky-simulator/include -Iblinky-things \
    tests/tracker/tracker_harness.cpp \
    blinky-things/audio/AudioTracker.cpp blinky-things/audio/SharedSpectralAnalysis.cpp \
    blinky-things/inputs/AdaptiveMic.cpp blinky-things/types/BlinkyAssert.cpp \
    -o build/tracker_harness
```

`BLINKY_HOST_HARNESS` does two things:
- swaps the CMSIS FFT for a plain DFT;
- swaps FrameOnsetNN for its stub.

## Run

```bash
g++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread -Icorpus/cpp tests/tracker/corpus_gate.cpp -o build/corpus_gate
build/corpus_gate --harness build/tracker_harness \
    [--compare build/tracker_harness_old] [--tracks techno-minimal-01] [--fps 35 60 90] [--jobs N]
```

- **The corpus gate** (`corpus_gate.cpp`, C++): every track at every loop rate through the harness binary it is given, at the device's level (`--level-db`, default -50 dB), one table row per run and the means per build. `--harness-args` and `--harness-opt=--name=value` go to the new build only; `--min-*` are the gate's floors (below). Its must-fail check is `corpus_gate_fake.sh`.
- **Corpus:** `corpus/edm/` (the validation corpus; `--corpus DIR` for another checkout). The scorer is the corpus's C++ one, `corpus/cpp/blinky_scoring`.
- **Ground truth:** `.onsets_consensus.json` (strong onsets for the rhythm metrics, all onsets for F1), `.pattern_gt.json`'s BPM for `tempo`, and for the drum metrics the corpus's `drum_label_path` (the owner's complete review, else ADTOF).
- **Decoding:** needs `ffmpeg` on PATH or `--ffmpeg PATH` (CI uses the one from `pip install imageio-ffmpeg`).
- **Concurrency:** the tracks run at the same time, one thread each, `--jobs N` at once (default: the CPU count; `--jobs 1` runs them one after another). The output is in corpus order and the numbers are the same either way. `acf_gate` (C++) takes `--jobs` too.
- **A/B in CI (#8):** `gh workflow run tracker-ab.yml -f opts="--onset-pattern-bias=0"` runs the corpus with the same binary twice, defaults (`old`) and the given options (`new`), and puts both summaries in the run's step summary. It gates nothing; it is for measuring one suspect at a time. With `-f base=<ref>` (and `--ref <branch>`), `old` is the harness built from that ref instead, so a firmware change is measured before/after on the branch's corpus pin for both sides.
- **Tempo decision equivalence:** `--acf-trace=PATH` logs every tempo decision next to the old batch ACF's on the same snapshot (`acf_reference.h`, a test-only copy of `runAcf` before the incremental tables); `build/acf_gate --harness build/tracker_harness` (`tests/tracker/acf_gate.cpp`, C++; build it with `g++ -std=c++17 -O2 -pthread tests/tracker/acf_gate.cpp -o build/acf_gate`) runs it over edm/ and fails on any difference in period, multiplier or source; `acf_gate_fake.sh` is its must-fail check. CI runs it. Remove both when a tempo change (phase 2) makes the decisions differ on purpose.
- **Studies:** C++ programs linking the same code the chips run, never Python (CLAUDE.md, "C++ Only for Audio Logic and Studies"). The Python here is the CI gates written before that rule, listed in `PYTHON_GATES.txt`; each is deleted when its C++ replacement lands, and nothing joins the list.
- **4c, S1's lock as the cycle (plan 5.3c):** `--s1-cycle=1` puts in force the best candidate in S1's lock's ×1/×2/×4 family while S1 is locked (`2`: its own multiple first, then its family; `0` off, the default and the chips'); none in the family or no lock abstains to today's choice, and S1 reads the unfiltered decision. It is the chip's own decision path (`blinky-things/audio/S1Cycle.h`, a host switch), not a hook, so it isn't given with `--family`, `--family-filter` or `--tatum-filter`. Unit tests: `tests/unit/test_s1_cycle.cpp`.
- **4b, the slot cache of S3's posteriors (plan 5.3d):** `--slot-cache=add|replace|mem` (default `off`, the chips') keeps 2 earlier sections' S3 posteriors (4 bits a bin, up to 64 bins), saved while Q ≥ 0.5 and released at S3's reset or novelty, and recalls one when it beats S3's own information content on two scored cycles in a row in the cycle's family: `add` adds 2 pseudo-cycles of it to S3's counts, `replace` sets them, `mem` seeds nothing and K_mem reads it as a fourth memory C (not with `--pl-mem-dump`). `--slot-clear-on-switch=1` clears the slots at S1's switches (the plan's literal rule 3). `--slot-dump=PATH` writes each cycle call's actions, slots and information contents; the cache's invariants are checked on every run. RhythmSignals' own code (`blinky-things/audio/SlotCache.h`, a host switch). Unit tests: `tests/unit/test_slot_cache.cpp`.
- **The pattern lock signal (plan 4.27):** `--pl-variant=K|K_freeze|K_hold|K_snare|K_soft|K_gate|K_mem|K_q` picks the predicted-hits rule (default K_gate, the chips'); `--pl-dump` and `--pl-record` write each cycle's bins and the stream's `plr` record. `K_mem` (plan §5.3, "as designed") combines the lock's own fold, S3 and (with `--pl-mem-templates=1`) the seed templates by their certainty, IDyOM's w = H^(−b) with `--pl-mem-bias=B` (default 7); `--pl-mem-dump=PATH` writes each cycle's memories present, their weights, S3's view (its cycle and bins) and each memory's own reading (the bins the lock's reading gives that memory alone; host only: the `plr` record and every other output are unchanged). `K_q` (plan §5.3b) reads K_soft while RhythmSignals' trust Q is below 0.5, else K_snare; `--pl-q-gate=q|rep|peak|q_or_rate|q_and_rate` picks its gate (host only: Q, one of Q's map values alone, Q or the switch rate, Q and the switch rate; default q, the chips'), and `--pl-gate-dump=PATH` writes each cycle's switch rate, K_gate's choice, Q, K_q's choice and Q's map values (host only). `--pl-fill=on` adds the fill-ins (plan §5.3m: hits repeated a bar apart with a high score, where the lock predicts nothing). The definitions are in `blinky-things/audio/PatternLockSignal.h`; the unit tests in `tests/unit/test_pattern_lock_signal.cpp`, `tests/unit/test_pl_memory.cpp` and `tests/unit/test_pl_q.cpp`.

### Metrics

The definitions live with the code: the drum and all-onset scores in `corpus_gate.cpp`'s header comment (the scorer is the corpus's), the rhythm metrics (`lock`, `excess`, `worst20s`, `tempo`, `recall`, `bpm`) in `tracker_metrics.h`, repetition consistency (`rep`, `repS`, `cov`, `n`) in `consistency.h` (its known-answer tests: `test_consistency.cpp`, run in CI).

- **Drum metrics are the primary score** (#294; CLAUDE.md: the detector targets kicks and snares): `kR50`, `onDrum` and `drumF` are gated; `sR50` is reported only.
- **Repetition consistency** (#8) measures "which hits trigger looks random" directly, with no labels. It doesn't replace the drum metrics: a detector that fires on a fixed grid would score well here and badly there. A consistency change ships only if consistency goes up without lowering kick recall or on-drum share, or raising noise triggers. Each track's repeat lag prints next to its annotated bar length, as a sanity check.
- **Compare builds on `excess`, not raw `lock`.** Its null (random times) and the repeated regions' null (random off-grid lags) are seeded draws: `excess` moves by about 0.006 (one standard deviation) per run between seeds, about 0.001 on the corpus mean.
- **All-onset F1** is a secondary number: it scored 0.68 while the hat looked random (#280).

Compare the same track across `--fps` values: the numbers should barely move.

## Studies

C++ programs on the harness and the corpus's C++ scorer (blinky-corpus `cpp/`, `blinky_scoring/pattern_lock_score.h`). They need a corpus pin that carries the pattern lock scorer (blinky-corpus#70); until the pin moves, point `-I` and `--corpus` at a blinky-corpus checkout that has it. They run on the build host, not in CI.

**`pl_study`, plan §5.3's, §5.3b's, §5.3c's and §5.3d's host screens** (`docs/COUPLED_RHYTHM_PLAN_2026_12.md`): a pattern lock rule against the chips' K_gate on every complete review; `--screen kmem` (the default, §5.3 "as designed"), `--screen kq` (§5.3b, "Q → lock") `--screen s1cycle` (§5.3c, 4c under K_q: K_q +4c against K_q, with K_gate ±4c, the chip's fold ±4c scored from the records' reference bins, and S1's own multiple; family flips and period jumps a minute per track) or `--screen slot` (§5.3d, 4b under K_mem and K_q: add, replace, mem and the literal reset against K_mem b=7, add under K_mem b=0 and K_q; the pre-registered break rows, PL15_f and τ with Holm over the variants, and the cache's actions per track).
- **Rows, kmem:** K_gate (the reference), K_mem b = 7 (the primary), K_mem b = 0, 2, 16, and b = 7 with the templates. **kq:** K_gate, K_q (the primary), K_snare, and K_q under the gates rep, peak, q_or_rate and q_and_rate. Each is one harness run per track (60 fps, jitter 0.25, seed 1, the audio decoded once at −50 dB) with `--pl-record` (and `--pl-mem-dump` for K_mem, `--pl-gate-dump` for K_gate and K_q).
- **Cycles:** each record is a cycle on the labels' clock (`pl_cycles.h`): it starts at (frame − back) / 62.5 s less the kick events' known lag (0.0217 s, `harness_lag.py`'s `KICK_EVENT_S`), with bin j at j / len of the period. Every row's cycle calls must be those of the first row on its period (K_gate's on today's).
- **Scoring:** `score_cycles` from the 10 s warm-up to the run's end on the labels' clock, at h = 1 against the exact rot-16ths chance level.
- **Reported per track and row:** PL (reading f, with u beside it), F, F0, the lock share; kmem: the re-lock time and PL in the 15 s after each boundary, and the share of cycles each memory carried more than half the weight; kq: each gated row's share of cycles on K_soft, and where K_q's and K_gate's choices disagree.
- **The verdict, as the plan states it** (`study_stats.h`): the primary (K_mem b = 7 or K_q, − K_gate) has its mean, a paired bootstrap 95% CI (10 000 resamples, seeded), wins and losses, the sign-flip p, and the bar (mean ≥ +0.03 and CI lower > 0). The secondary rows (kmem: b = 0, 2, 16, +T and the relock row; kq: K_q − K_snare and the four gates against K_gate) get Benjamini–Hochberg q over paired sign-flip p values (exact up to 22 units, else 100 000 seeded draws).
- **Failures:** a harness crash, an empty or malformed record, a truth that fails to load, or a row whose cycles differ from K_gate's fails the run with no verdict.
- **Diagnostics:** `--diag STEM [--diag-rows K_gate,K_mem_b7,K_mem_b0]` runs one track's chosen rows (the screen's). It prints one line per scorer window (each row's F_f, F0, matched/predicted/anchor counts, and the labelled kicks and snares) and one line per cycle (each row's predicted bins; for K_gate and K_q the predictor read, the switch rate and Q; for K_mem the memories, their weights, each memory's own reading and S3's view).
- **Tests:** `tests/tracker/test_pl_cycles.sh [scorer include dir]` runs the known answers (`test_pl_cycles.cpp`) and the must-fail mutants (`PLS_MUTANT` 1–13).

```bash
g++ -std=c++17 -O2 -pthread -I<blinky-corpus>/cpp -Iblinky-things -Itests/tracker tests/tracker/pl_study.cpp -o build/pl_study
build/pl_study --harness build/tracker_harness --corpus <blinky-corpus>/edm --jobs "$(nproc)" --json build/pl_study.json
```

**`chip_pl`, the pattern lock on the box's chips** (plan §4.27 and §5.3: the chips decide). It reads the downloaded bundles of one or more box jobs (blinky_time's `chip-pl-<job>` releases: `gh release download chip-pl-<job> -R Jdubz/blinky_time -p '*.json.gz'` into an empty directory; never commit one, they hold raw chip captures).
- **Rows:** a variant and, for K_mem, its bias (`K_gate`, `K_mem:b7`), from each bundle's unit and meta, checked against each other and the asset's name.
- **Cycles:** each chip's cycle records (`plr`) on the track clock (`chip_pl.h`): line time − the measured lag + the seek, the chip's frame clock from the lower envelope of the lines' `sf`, bin j at j / len of the period; lost cycles' spans don't-care; the signal and the chip's fold on the same cycles.
- **Scoring:** `score_cycles` from 10 s after the run's start to the end of what the chip heard, h = 1, the exact rot-16ths chance level. A run failing a check (records lost past 5%, another variant, the frame clock) is listed and the exit status is 1.
- **`--compare A B`:** per chip, A − B over the tracks both rows scored, each track the mean over its runs of PL_f: the mean, the paired bootstrap 95% CI, won/lost and the exact sign-flip p (`study_stats.h`, as `pl_study`).
- **`--verifier` (`--verifier-diag`: the vp recovery's counts only; `--verifier-flips`: why paired picks flip across the cut-off, the flip study in `chip_verifier.h`):** the onset verifier's shadow numbers on the chips (`ONSET_VERIFIER_DESIGN_2026_12.md` §6 step 3; `chip_verifier.h`): each pick's `vp` recovered from the stream, its truth from the drum score's own matching (blinky-corpus `drum_pick_truth`) at the box's lag, drum F today checked against the box's; per chip the pooled AUROC (by-track bootstrap), drum F at cut-offs 0.1 and 0.3, the repeats, and the registered verdict.
- **Tests:** `tests/tracker/test_chip_pl.sh [scorer include dir]` runs the known answers (`test_chip_pl.cpp`, synthetic bundles; `test_chip_verifier.cpp`, synthetic streams and runs) and the must-fail mutants (`CPL_MUTANT` 1–11, `CPV_MUTANT` 1–16), then builds the tool. Bundles are decompressed by `gzip -dc` through a pipe (no zlib headers needed; gzip's failure fails the read).

```bash
g++ -std=c++17 -O2 -pthread -I<blinky-corpus>/cpp -Iblinky-things -Itests/tracker tests/tracker/chip_pl.cpp -o build/chip_pl
build/chip_pl --corpus <blinky-corpus>/edm --compare K_mem:b7 K_gate --compare K_mem:b0 K_gate --json out.json DIR [DIR ...]
build/chip_pl --corpus <blinky-corpus>/edm --verifier --json verifier.json DIR
```

## CI

The `tracker-harness` job in `.github/workflows/pr-validation.yml` runs on every PR that touches the audio pipeline or the harness. Besides the incremental-ACF unit test (`tests/unit/test_sliding_acf.cpp`) and the tempo decision equivalence above, it does three things:

- **UBSan stress:** builds the harness with `-fsanitize=undefined,float-cast-overflow,float-divide-by-zero -fno-sanitize-recover=all` and runs `stress_gate.cpp` (C++; its own must-fail check first: `stress_gate_fake.cpp`, a fake harness with each fault). That covers synthetic silence, an 8 s gap, clipping, white noise, 50 Hz hum and 128 BPM clicks, each at 15, 60 and 250 loop fps. Any UB, crash, firmware `BLINKY_ASSERT` after `begin()` (the harness exits 3), empty output or non-finite phase/bpm fails the job. The corpus gate uses the same harness, so a tripped assert fails it too. It also checks the level normalizer on a smooth noise riser: `level` must not stay pinned at 1.0 for 2 s or more (#176).
- **Frame-rate gate:** runs the release build with the CPU cost model below (NN off, as on devices) and fails if the simulated frame rate is under 150 fps.
- **Corpus gate:** runs `corpus_gate.cpp` (its own must-fail check first: `corpus_gate_fake.sh`, the real harness with one fault in its output) with `--min-kick-recall`, `--min-on-drum` and `--min-drum-f` (the primary gate) plus `--min-excess`, `--min-tempo` and `--min-recall`, each set just under the current baseline. A run the harness fails, that writes no rows or a non-finite value, fails it whatever the floors. Raise the floors in the workflow when the tracker improves. It and the tempo decision equivalence run the 18 tracks in parallel on the runner's cores (`--jobs`, above). The ASan job runs it once more, at 60 fps with no floors, on the ASan build.

To run the stress set locally:

```bash
g++ -std=c++17 -O2 tests/tracker/stress_gate.cpp -o build/stress_gate
build/stress_gate build/tracker_harness_ubsan
```

## CPU cost model

The harness clock normally moves only by the simulated loop period, so audio work is free. Pass any of these to make the loop period emergent, as on the device: each loop costs the render time, and every spectral frame and NN inference advances the clock while the PDM "DMA" keeps delivering mic blocks.

```bash
build/tracker_harness in.pcm out.csv 60 0.25 1 --nn-cost-us=12000 --frame-cost-us=4600 --render-cost-us=4500
# stderr: [COST] loops=... sim_s=... fps=... nn_per_s=... nn_cpu=...%
```

The values above are calibrated to porkpie_hat (89 LEDs, 64 MHz nRF52840):
- **NN:** 12 ms per v33 inference, measured with `set nnprofile 1`.
- **Spectral frame:** 3.2 ms measured on porkpie_hat before the onset STFT (#20), plus an estimated 2 × 0.7 ms for its two 512-point frames. The onset STFT has since been timed on porkpie_hat at about 2.7 ms per spectral frame (#20), above that 1.4 ms estimate; the cost model hasn't been updated.
- **Calibration check:** without the NN the model gives 177.7 fps (device: 179 fps on b190). With b210's drain loop and the NN on, it gives 11.2 fps and 62.5 inferences/s (device: 12.4 fps, 62.4/s).

This is how the b208-b210 drain-loop livelock was reproduced. `update()` used to chase samples that arrived during a ~12 ms inference, so it ran the NN on every frame and starved the renderer. It now drains only what was waiting at entry.
