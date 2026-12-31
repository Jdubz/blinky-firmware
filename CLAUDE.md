# Claude Code Instructions for blinky-firmware

This file contains **critical behavior rules only** for the firmware (nRF52840, `blinky-things/`) and its approval and release flow. Architecture and history live in `docs/`. The tooling (blinky-server, blinky-console, ml-training, the test box) lives in [blinky_time](https://github.com/Jdubz/blinky_time), with its own `CLAUDE.md`. The validation corpus and its scorers live in [blinky-corpus](https://github.com/Jdubz/blinky-corpus), the `corpus/` submodule here.

> The deployed fleet is **nRF52840** only. The **next generation** of fixtures will be built on the XIAO ESP32-S3 Sense, dual-core (renderer on one core, audio listener on the other): see `docs/NEXTGEN_ESP32S3_PLAN.md`. Its build is back (#50 phase A) and runs the dual-core split (#158): it has its own pinned toolchain, a CI compile, an image in every candidate and signed OTA; b247 is the first stable release with its images. Don't change deployed-fleet code for it: S3 code goes in platform-guarded HAL implementations, and a shared edit should leave the nRF52840 image the same. The image may change when it has to: the status `Firmware image vs base` (every target's images, combined) says IDENTICAL or CHANGED on every PR (information, never a failure), and when it changed the hardware tests run again. The refactor that shares code between the two targets: `docs/ESP32_REFACTOR_PLAN.md`.

## Repositories and what crosses between them (blinky_time#357)

- **Releases and staging builds are the contract.** blinky-server, `deploy.sh` and the web flasher consume this repo's GitHub releases (`bN`: hex, uf2, bin, otam, `manifest.json`, gate records) and staging artifacts (`staging-firmware-<sha>`), and the test box takes the on-demand dev builds (`dev-firmware-<sha>`, `.github/workflows/dev-build.yml`) when its build service is unreachable. Don't change the manifest or asset names without a matching blinky_time PR.
- **Wire protocols** (`json info` fields, `comms/BleProtocol.h`, `comms/RecordStream.h`, `ota/`) are mirrored in blinky-server and blinky-console. A protocol change is a PR here plus a PR there.
- **blinky_time has no copy of this repo** (2026-11-24: the repos are completely decoupled, no submodule and no source dependency). blinky-server runs its own host tools (`blinky-server/hosttools/`, vendored from this repo's `tools/` at `33e0059`): a fix to a tool here doesn't reach the server, and one the server needs is a PR there too. The mel front end contract (`tests/parity/spec/`) is the one set of files both repos carry, identically.
- **Service links stay:** the box's staging runner posts `Hardware test (staging)` here and opens the promotion PRs; `tools/release_promote.py` dispatches blinky_time's console deploy workflow; `tools/uf2_upload.py` asks blinky-server's HTTP API to release and reconnect a port.
- **Model headers** (`blinky-things/audio/*_model_data.h`) come from blinky_time's ml-training, whose export writes them into its own run output. Shipping a model is a PR here that copies the header in; `tools/check_model_input.py` checks it.
- **The corpus** is the `corpus/` submodule. Label or scoring changes are a PR to blinky-corpus, then a bump here.

## Git hooks: CI's fast checks run before every commit

Run `./scripts/install-hooks.sh` in every clone, scratch clones included: `hooks/pre-commit` and `hooks/pre-push` run `scripts/fast_checks.sh` (topology, include guards, syntax, static init, no Python in the audio workflow, and cppcheck 2.16.0 on push) on what changed (`docs/DEVELOPMENT.md`, "First-time setup"). A hook failure is a CI failure caught early: fix it, don't `--no-verify` past it.

## CRITICAL: Upload Safety (nRF52840)

**NEVER use `arduino-cli upload` or `adafruit-nrfutil dfu serial` on nRF52840.** The DFU serial protocol has race conditions that can brick devices, requiring SWD hardware to recover.

**Fleet devices are flashed only through blinky_time's deploy pipeline:** its `scripts/deploy.sh` (an explicit `--devices=<ids|all|list>` target is required), or `POST /api/fleet/deploy` on blinky-server, which runs the same modules. blinky_time's `CLAUDE.md` lists what that pipeline must keep: a **stable release only**, downloaded and sha256-verified (this repo's `tools/firmware_release.py download`); an **explicit target list**, every ID validated; the **single flash path** (`FleetManager.flash_device`); `restore_runtime_settings` + `save`; and the **post-deploy assertion** (exact version, audio counters, no error/DFU state). Dropping any of them is forbidden. Nothing in this repo flashes a fleet device.

Direct `curl` against blinky-server's low-level flash routes, or `/api/devices/{id}/command` with a device-mutating command (`device upload`, `reboot`), skips the pipeline and is forbidden. The server refuses it without the `X-Deploy-Tool` header that only `deploy.sh` sets.

Candidates and `--dev` builds go only through `tools/deploy_local.py` to a test device on this machine's USB. Staging builds go only through the test box's staging suite (`POST /api/test/staging`, or `/api/fleet/deploy-staging`: test devices only, a server started with `--staging`).

## Branches: staging before master (#349)

**Feature PRs target `staging` (the default branch), never `master`.** A firmware PR merges only once the box's hardware checks pass on its head (`Hardware test (PR)`, required by the `staging` ruleset; drafts are skipped until they're ready). `master` takes only PRs from `staging`, after the box's hardware report on the staging head passes (`docs/RELEASE_PROCESS.md`, "Staging"). The box opens that PR and auto-merges it with a merge commit (never squash: master's tree must be the tested tree).

## CRITICAL: Only stable releases reach fleet and new devices

**Fleet and new devices get the latest *stable* GitHub release, never a local build.** See `docs/RELEASE_PROCESS.md`.

**Every merge to master cuts a candidate; only the owner makes one stable.** Never promote on your own.

The flow:
1. A staging head passes the box's hardware test; its merge to master (CI green) runs `release.yml`, which builds a **candidate** (a pre-release `bN`) with the pinned toolchain.
2. When the owner picks it, `tools/release_promote.py bN` records the staging report plus the owner's visual confirmation as its gate (or uses a `tools/release_gate.py` bench gate), has CI sign it, then makes it **stable** and *Latest*.

**Firmware that isn't stable** (candidates, and `--dev` builds of a clean tree, versioned `bN-dev-<sha>`) goes to exactly one device listed in `devices/test_devices.json`. The deploy tools refuse every other device. Never flash an uncommitted or unreleased build to any other device "just to try it": that is how b210 (12 fps) and b211 (silent mic) reached the hat.

**blinky_time's deploy.sh-only rule is broader than firmware flashing.** It also covers any sequence of API calls that mutates persistent device state or device lifecycle: `device upload` (writes config to flash), `reboot`, `wipe_device_identity` (and its deprecated aliases `factory` / `reset`), fleet-wide config sweeps that loop over multiple settings, etc. Even though those go through `/api/devices/{id}/command` (not `/api/fleet/upload`), running them in an ad-hoc loop without a tested workflow leaves devices in `error`/`connecting` states and requires manual recovery. The server enforces this for the destructive subset (`device upload`, `reboot`, `wipe_device_identity`, `factory`, `reset` — see `blinky_server/api/deps.py:_DEPLOY_GATED_COMMAND_LIST` for the canonical list); for everything else the discipline is on the operator. **If a real test needs different device configurations, build firmware variants with each config baked in and deploy each via `deploy.sh` — do NOT script API config flips on running fleet devices.**

**Bare-chip recovery only:** `make uf2-upload UPLOAD_PORT=/dev/ttyACM0` (use when a device is bricked and not yet enrolled in the fleet).

**Device on THIS machine's USB (not the fleet server's):** `python tools/deploy_local.py --port COM4 --device-id <id>`. It carries deploy.sh's gates locally:
- **Explicit target:** `json info` `device.id` must match `--device-id`.
- **Pre-flight:** the device must be configured, with ≥ 75 s uptime if its `json info` reports `resetReason` (its reboot counter counts only fault resets), else ≥ 5 min 15 s (older firmware counts every boot until 5 min of uptime).
- **Firmware:** the latest stable release by default (downloaded, sha256-verified). `--release bN` selects a specific release, and `--dev` a local build of a clean tree (test devices only). Then the server's hex/UF2 validators run.
- **Bootloader identity before writing:** the drive's USB serial must equal the chip's, and the bootloader must be 0.8.0-10.
- **Post-deploy:** version, identity, config and BLE are checked *before* `save`, then `restore_runtime_settings` + `save` and a 75 s stability wait.
- **Audit:** every attempt is logged to `~/.local/share/blinky/local_flash_attempts.jsonl`.

Use `--dry-run` first. If an identity check refuses the drive, the bootloader times out back to the old app on its own.

**A personal device, from a browser (anyone, no repo):** `blinky-time.joshwentworth.com/#firmware` (blinky-console `FirmwarePage`; live since 2026-10-21 (PR #266), USB only. The Firebase deploy sets `VITE_FIRMWARE_UPDATES=on`, and removing that is the kill switch). It installs **stable releases only**, through the device's **signed OTA** path over USB (Web Serial; Bluetooth/NUS is built but hidden, `BLE_UPDATES_ENABLED`, until it passes on hardware): an Ed25519-signed manifest, then the image staged in QSPI while the old firmware runs, then `ota commit` (re-verified) and the bootloader installs it. It runs deploy_local.py's gates in the browser, except the uptime holds: it waits for 75 s of uptime (not 5 min 15 s) before resetting, since signed OTA only runs on b215+, whose reboot counter counts only fault resets (not the soft reset `ota commit` ends in); it watches the first 75 s after an update in the background instead of blocking. Don't weaken a gate in `blinky-console/src/services/firmware/` or `blinky-things/ota/` without changing the matching Python tool first. It is not a fleet-ops tool; use deploy.sh for the fleet. Design, bench results, rollout checklist and open items: `docs/WEB_FLASHER.md`.

**Release signing key:** the private key is the secret `BLINKY_RELEASE_SIGNING_KEY` of the GitHub environment `release-signing` (branch policy: `master` only, so no other branch's workflow can read it; never make it a repository secret), used only by `sign-release.yml`. No offline backup has been verified to exist; make one only to a recipient the owner gives, pinned in a reviewed workflow, never through a dispatch input. **Only gated releases are signed:** every device installs a validly signed newer build, so `release_promote.py` has CI sign a release only after its bench gate passes; candidates are never signed. Its public half is compiled into the firmware (`blinky-things/ota/OtaKeys.h`); `firmware_release.py sign` refuses any other key. Never sign a dev or test build with it: bench the update path with `scripts/build.sh --dev --ota-bench-key` and the bench key (its private half is on the test box). Losing the release key means devices can never accept a signed update again; rotating it means shipping, signed with the old key, a firmware that carries the new public key.

blinky-server owns all serial/BLE connections on its host — no port contention. Its safety model is blinky_time's `docs/SAFETY.md`; BLE DFU details are in blinky_time's `docs/BLUETOOTH_IMPLEMENTATION_PLAN.md`.

**The test box** (its blinky-server, deployer and staging runner) is blinky_time's; its rules are in that repo's `CLAUDE.md`. Here, what matters is that the box's PR queue posts `Hardware test (PR)` on each firmware PR's head (required on `staging`), and its staging runner confirms or runs those checks on the `staging` head and posts the `Hardware test (staging)` status that `master` requires.

**Risky firmware:** always test on unenclosed bare chips first (reset button + SWD pads accessible). Installed devices have no physical access.

**Unresponsive device recovery:** `uhubctl -a cycle -p <port>` → server flash → wait for re-enumeration. Last resort: physical reset.

## CRITICAL: Bootloader changes are higher-stakes than firmware changes

**Bootloader updates go through `./scripts/deploy-bootloader.sh`, not deploy.sh or direct UF2 drops.** That wrapper enforces three safety layers introduced after the 2026-05-15 hat-bricking incident:

1. **Source-level invariant check** (`scripts/verify_bootloader.py`): refuses to flash any BL whose `check_dfu_mode()` has an `if (_ota_dfu)` branch that does not initialize USB. This is the literal failure mode that bricked the hat — a BL change removed `usb_init()` from the OTA path, and when the firmware's `RebootFrequencyCounter` auto-quarantine triggered `DEFAULT_TO_OTA_DFU`, the BL came up with BLE only. No BLE host nearby → device unreachable → SWD required.
2. **Pre-flash version log**: captures the running BL's `INFO_UF2.TXT` so you know exactly what you're rolling back from if something goes wrong.
3. **Post-flash verification**: re-enters DFU after the device reboots and confirms the new BL version is what was intended.

**The invariant the verifier enforces** (do not break this without understanding why): *every code path inside `check_dfu_mode()` that reaches `bootloader_dfu_start()` must first initialize USB*. The bootloader has both a USB MSC transport (UF2 drag-drop) and a BLE OTA transport. Either can be the operator's reach to the device. Removing USB from any DFU entry path — even one that "seems like it'd only happen with BLE" — silently breaks recovery for the subset of devices that fall into that path without a BLE host nearby. Per the 2026-05-15 incident, this includes the `DEFAULT_TO_OTA_DFU` auto-recovery on invalid-app boot.

**SWD recovery on the test box (XIAO Debug Mate).** Test chips in the box sit on a Seeed XIAO Debug Mate (CMSIS-DAP, OpenOCD). Use `./scripts/swd_recover.sh probe` then `restore` (CTRL-AP erase → MBR + S140 + fleet BL + UICR + stable app + valid settings page, verified). The Debug Mate has no working reset line (SYSRESETREQ only), pyOCD can't open it (empty USB serial), and two OpenOCD sessions on it wedge the probe. With no valid app the fleet BL sits stably in DFU (verified 2026-11-21; an earlier "reset loop" was a failing board), and blinky-server recovers such a chip over USB on its own (blinky_time#378/#379); restore still includes an app so the chip comes back running firmware. A real cold boot needs both hub ports cut (the XIAO's and the Debug Mate's): the SWD lines can keep a halted chip powered. See `docs/SWD_RECOVERY.md`.

**SWD is a test-box tool only.** The old SWD Pi was retired (2026-11-23); the Debug Mate above is the only SWD path. A fleet device off the box needs physical access to a Debug Mate. A chip with a valid-but-crashy app keeps resetting from its hardware watchdog (`SafeBootWatchdog`), which SYSRESETREQ can't stop, so never try a surgical SWD erase: mass-erase through CTRL-AP (no halt needed) and do a full restore, which is what `swd_recover.sh restore` does.

**Test bootloaders on a SACRIFICIAL device.** Do not flash an experimental BL to the only available test device. If only one device is on the bench, build the BL change against the known-good (`git log blinky-local-patches` to find the last-stable BL commit) and verify with `scripts/verify_bootloader.py` BEFORE flashing. The verifier catches the specific bug class that bricked the hat; pass it before committing to a flash.

**Current fleet BL: 0.8.0-10-g4c5faae** (staged in `bootloader/update-bootloader-qspi-ota-default.uf2`; source is pinned at this commit via the `bootloader/src` submodule → `github.com/Jdubz/Adafruit_nRF52_Bootloader` `blinky-local-patches`. Fresh workstation: `git submodule update --init --recursive bootloader/src`). On top of 0.8.0-4's dual-transport baseline, 0.8.0-10 adds:
- `bootloader_settings_save` SD-aware (no more silent fail on UF2 path → was 80% hiccup pre-fix)
- BLE adv paused during USB MSC transfer + ADV_SET_TERMINATED auto-restart guard (eliminates 5-90s slow-completion tail)
- `msc_uf2_check_stuck()` self-recovery (8s idle + incomplete → DFU_RESET → boot to app; converts permanent stuck into ~13s recovery)
- App-handshake watchdog (OPEN_ISSUES §3.1): counter encoded as GPREGRET `0x1N` (hardware register, immune to firmware BSS-zero), bumped on every app-jump, cleared by firmware in `SafeBootWatchdog::begin()` and `markStable()`. After 3 consecutive misses (= pre-`begin()` crashes) BL forces DFU. Closes the "crashy-but-valid app" recovery gap. Earlier 0.8.0-9 RAM-based implementation was broken — counter at `0x20007F78` fell inside firmware `.bss` and was silently zeroed every boot.
- Bench measurement: 30/30 PASS at 30s timeout, mean 9.4s per UF2 drop (vs. unbounded hangs on 0.8.0-5).
Details: `bootloader/README.md`; development, gate and open work: `docs/BOOTLOADER_WORKFLOW.md`.

## Flashing through blinky-server

Fleet flashing goes through blinky-server's single flash entry point (`FleetManager.flash_device`), and long server jobs are durable workflows. Both rules live in blinky_time's `CLAUDE.md`. This repo's `deploy_local.py` / `release_gate.py` talk to a test device's serial port directly; on the test box, blinky-server owns that port, so use the box's staging suite there.

## CRITICAL: 60-second rule between device resets

`loop()` in `blinky-things.ino` calls `SafeBootWatchdog::markStable()` only once uptime reaches 60 s, so that a crash soon after `setup()` still counts toward recovery (F3 in `docs/BOOTLOADER_WORKFLOW.md` §5b). Until then every boot counts as a failed one. `SafeBootWatchdog` (`core/boot/BootGuard.h`) keeps that count in a register that survives watchdog, soft and fault resets and is cleared only by a power-on reset or `markStable()`. At `BOOT_FAIL_THRESHOLD` (3), **the 4th boot in a row that didn't reach 60 s enters the bootloader**: UF2 mass storage when USB is attached, BLE DFU otherwise. The S3 enters ROM download mode. The bootloader is not safe mode, and nothing actually crashed.

This burns hours when you don't know about it: you flash a BL, drop a UF2, send `reboot` over CDC, do another `bootloader` cmd, etc. Each is a real reset, the count accumulates silently, and the device suddenly sits in its bootloader instead of the app.

Device config quarantine (safe mode, `{"status":"unconfigured"}`) is a different mechanism. `RebootFrequencyCounter` (`core/boot/CrashLoopDetector.h`) counts only **fault** resets: watchdog and CPU lockup, `RESET_FAULT_MASK`. Operator resets (`reboot`, DFU entry, the reset pin, power cycles) leave it unchanged. At 5 fault boots without 5 minutes of stable uptime between them, its hook (`configStorage.quarantineDeviceConfig()`, wired in `setup()`) invalidates the device config, and the nRF52840 enters BLE DFU. A quarantined config therefore means real crashes or hangs, not rapid resets.

Rules:
- **Between any two resets** (CDC `reboot`, CDC `bootloader`, SWD reset, UF2 drop), insert **at least one full 60-second uptime window** so `markStable()` fires and clears the count.
- **Don't chain `device upload` + `reboot` + `device upload` + `reboot`** to "verify persistence". That's the exact pattern that trips the trap. Upload once, wait >60s, optionally do one verification reboot, then wait >60s again.
- **If a device unexpectedly comes up in its bootloader** (a `XIAO-SENSE` drive, or BLE DFU advertising) after a run of resets, this rule is the likely cause. **If a previously configured device boots into safe mode**, its config was quarantined after repeated watchdog or lockup resets: find that crash. Recovery, in order. Do NOT shortcut to ad-hoc UF2 drops or direct `curl` against the device API:
  1. blinky_time's `./scripts/deploy.sh --devices=<id>` (or `--devices=<mac>` if not enrolled) → boots latest firmware to APP.
  2. Wait ≥75s of uptime so `SafeBootWatchdog::markStable()` fires (the fault counter clears after 5 min of uptime).
  3. Push the device config via the fleet API's `device upload` command — gated through deploy.sh's `X-Deploy-Tool` header (per the upload-safety section at the top of this file). If you have access only to local CDC, `device upload <JSON>` over `/dev/ttyACM0` is acceptable for the bench device but NEVER for an enrolled fleet device.
  4. Wait another ≥75s for the new config's first stable boot before any further reset.
- For BL iteration cycles (SWD-flash → bl_characterize → SWD-flash again), this is also the reason `bl_characterize.sh` works at 30s WAIT_TIMEOUT but back-to-back wait_test.sh runs are flaky — bl_characterize sleeps 2s between iters but each iter is itself >30s (timeout + recovery), keeping cycle time above 60s.

The 60s threshold is intentional and load-bearing for sculpture-device recovery. Don't tune it down; tune your test scripts up.

## CRITICAL: Task is Drum-Hit Detection, Not Beat Detection

**The firmware detects DRUM HITS: kicks and snares** (owner, 2026-10-22). Hi-hats, cymbals and non-percussive changes (bass notes, synth stabs, swells, vocals) are not targets; a flash on one is a false positive. **Metrical position does not decide what counts:** a kick on an off-beat or a syncopated 8th is a target exactly like one on the downbeat. Beat-detection framing is still wrong: scoring against beat positions, or training on beat consensus, teaches the detector to suppress off-beat hits we want.

How strongly a hit shows is a separate, later layer: its weight in the learned rhythm *pattern* (bar-level, per drum class, syncopation-aware, not a quarter-note grid), applied as a strength multiplier. Preferring triggers on the pattern (the soft rhythm-pattern bias on the picker's δ, `onsetPatternBias`) is wanted too: it is how musical repetition shows. What to fix is a pattern tracker that is wrong or too strict, not the preference.

Concrete consequences:
- **Score detectors on kicks and snares**, not on all onsets: kick/snare recall at ±30/±50 ms and the share of detections that land on a kick or snare, against cleaned `kick_weighted` labels. All-onset F1 at ±100 ms scored 0.68 while the hat looked "almost entirely random" (#280); it is a secondary number at most.
- **Training labels must be onset-flavored drum labels** (`kick_weighted_drums`, `onsets_consensus`). Never use `consensus_v*` (beat tracker output) or anything from `allin1`/`beat_this`/`beatnet`/`demucs_beats` as a training target. Those directories are archived under `_archive_beats_2026_04_29/`. `prepare_dataset.py` refuses to load paths with those markers.
- **Eval ground truth is onset labels**, never `.beats.json`. The blinky-server validation harness reads `.onsets_consensus.json` (required since 2026-04-29). Beat GT files were archived out of the corpus (now `corpus/edm/`).
- **Beat-tracking systems (allin1, beat_this, beatnet, demucs_beats, the BPM half of madmom)** still exist as reference scripts but their *output is beats* and must not flow into the training-label pipeline.
- **BPM in firmware (PLP / ACF tempo tracking)** is fine: it phase-locks the visualizer animation and supplies period/phase to the rhythm-pattern layer. `beatGridPatternMin=0.0` (b149+ default) keeps the beat-grid AND-gate off.

## CRITICAL: Audio Changes Fix Root Causes, Backed by Literature

**No guess-and-check tuning and no stacked patches in the audio pipeline** (owner, 2026-10-22). Every change to detection, picking or gating must:
1. **name the root cause** it removes, shown with a measurement on edm/ (e.g. "61% of missed kicks are blocked by an earlier non-drum detection"), not a symptom;
2. **follow a published, proven method** for that problem, cited (paper + what it reports), and say where we deviate and why; see `docs/ONSET_DETECTION_LITERATURE_2026_05_02.md` and `reports/`;
3. **replace mechanisms rather than add to them:** when a new structure makes a gate, threshold or special case redundant, delete it in the same change. A new knob that compensates for another knob is a patch, and is refused;
4. **be measured for both detectors** through the `OnsetDetector` / `AudioTracker::pickOnset` abstraction, with the drum metrics above, before and after.

Parameter sweeps are fine *inside* a literature-backed design (to set its constants); they are not a design method.

## CRITICAL: C++ Only for Audio Logic and Studies (no Python, ever)

**Every audio feature, variant, what-if and study is written in C++, in the code the chips run, from the start** (owner, 2026-12-25: "we MUST start in C++ and run the exact same code on the chips. NEVER duplicate the work. No python for audio studies whatsoever"). Python copies of chip logic drifted from the firmware and put mistakes between the implementations; each "port" did the work twice.

- **Never write audio logic in Python:** no reference, mirror, replay, parity copy, prototype, what-if or candidate rule, not even "to compare against" or "offline only". A variant is a host-harness switch in the C++ (`tests/tracker/tracker_harness.cpp`).
- **Studies are C++ programs** linking the same code: the metrics, the scorer, the statistics and the verdict. There is one scorer, in C++, used by the studies and called by the test box's checks.
- **Correctness comes from C++:** known-answer unit tests (`tests/unit/`) with must-fail mutants, harness invariants, synthetic scenarios with answers known by construction, byte-identical no-influence checks (L4) and the hardware test.
- **Deleted means deleted:** no dead functions, docstring copies of a definition or "retired" notes. A definition and its rationale live in the C++ header.
- **Enforced:** `scripts/check_no_python_audio.py` (the git hooks and CI) refuses any `.py` or `.ipynb` under `tests/tracker/` or `blinky-things/` except the Python CI gates written before the rule. Those are listed in `tests/tracker/PYTHON_GATES.txt`, a list that only shrinks: each gate is deleted the day its C++ replacement lands. Never add an entry, and never route around the check.

## CRITICAL: Validation Corpus

**The only validation corpus is `corpus/edm/` (18 tracks; the blinky-corpus submodule).** It contains representative EDM with clear percussion (techno×5, trance×3, dnb×2, breakbeat×2, dubstep, garage, reggaeton, trap, afrobeat, amapiano) — the content the system is designed to perform on. Lock in performance here before measuring anything else.

**Do NOT introduce a "held-out" / "hard" / "adversarial" corpus and use it as a headline metric.** This has happened multiple times — most recently `edm_holdout/` (GiantSteps LOFI: ambient, phrase-shifting, intentionally challenging). Reporting F1 on adversarial content as the primary number normalises low scores ("F1 0.47 is fine, that's hard content") and burns weeks chasing model fixes for problems that look smaller on representative content. The adversarial-corpus pattern was deleted 2026-04-27 as part of a structural fix, not a policy.

If you need to test against harder material, do it *after* edm/ is solid and report it as a tier-2 number with separate framing, not next to the headline F1. New corpora must clear that bar before being added — and never as a default in scripts.

## CRITICAL: No Silent Fallbacks

**Hard rule (owner, 2026-12-28): one code path, and it fails loud. Never add a fallback.** Not a second path for when the first fails, not a default for a bad value, not an old mode kept in case the new one is worse. Two versions are compared as two builds; the better one stays and the other is deleted. A log line does not make a fallback acceptable. When a check fails: say so, then let wrong data go on, or refuse the operation if going on would leave a buffer (`types/BlinkyAssert.h`). Recovery for a sealed device that can't run its app (`SafeBootWatchdog`, the config quarantine, the bootloader) is not a fallback: it is how the device stays reachable.

**Errors must fail LOUDLY. Never silently substitute defaults, zero-fills, clamps, or empty values for invalid state.** A silent fallback is a production bug waiting to happen — it lets configuration drift, version mismatches, hardware faults, and model corruption masquerade as "working." When in doubt, assert, panic, or log at ERROR — never quietly continue with degraded data.

**The reference incident (2026-04-27, v33):** `MelBandDef MEL_BANDS[NUM_MEL_BANDS] = { /* 30 entries */ }` was left at the v32 size when `NUM_MEL_BANDS` bumped 30 → 50. C++ aggregate-init silently zero-filled the missing 20 entries to `{0,0,0}`, all reading FFT bin 0 (DC). The neural network received garbage in 40% of its input bands and the activation distribution collapsed. There was no compile error, no runtime error, no warning. Two weeks of training experiments and threshold sweeps were spent chasing a model-side hypothesis for a firmware-side data corruption.

**Concrete patterns to refuse:**

1. **Array literals smaller than the declared size.** Always either (a) static_assert that the initializer count equals the size, or (b) generate the full table programmatically. *Never rely on aggregate-init zero-fill for tail entries.*
2. **Ternary fallbacks that mask invalid state.** `(weightSum > 0) ? sum / weightSum : 0.0f` is wrong when `weightSum == 0` represents a configuration bug, not a runtime case — assert instead. The principled exception is silence, where 0 is the *correct* answer (a quiet frame has no centroid) — comment it as such.
3. **`validate*` / `clamp*` functions that silently coerce out-of-range values.** A corrupt config value should boot-loop with a logged error, not silently clamp to a default. If clamping is intentional (e.g., user-typed input), log every coercion at WARN with the original value.
4. **Functions that return `false` / `0` / `nullptr` / empty without a serial log.** Callers may not check; the symptom is a feature that "just doesn't work." If returning a sentinel is unavoidable, log on the way out.
5. **`switch` defaults / catchall `else` branches that absorb unexpected enum values.** Either handle every case explicitly or `panic("unhandled <enum>")` in the default. The whole point of the enum is exhaustiveness.
6. **`if (!initialized) { init_with_defaults(); }` patterns.** Lazy init can mask a forgotten explicit init. Fail at the call site if state is uninitialized.
7. **TFLite / TF status checks like `if (status != kTfLiteOk) return;` without a serial log.** The model silently stops inferring; the visualizer keeps running on stale activations.
8. **`#ifdef` / `#elif` chains with an unguarded `#else` that compiles to a placeholder.** Use `#error` in the unhandled case so the wrong build never ships.
9. **NaN/Inf replaced by 0, or tested with `isfinite`/`isnan`.** Never replace one: say so (`BLINKY_ASSERT_ONCE(finiteBits(sum), …)`, once per frame on a sum, which any NaN reaches) and let it go on. The nRF52840 core's `-Ofast` compiles `isfinite(x)` to `true`, so checks written with it never existed on the chip (found 2026-12-28); `tools/check_isfinite.sh` refuses them in CI.

When you discover a silent fallback, the fix is to (a) assert / panic at the failing site, (b) remove the second path, or (c) add a compile-time check that prevents the bad state. Do not just add a log line or "improve" the comment.

## Build Workflow

**Always use `scripts/build.sh` to compile.** It regenerates `types/Version.h` (build number + git SHA). Release build numbers are assigned by the release workflow (`docs/RELEASE_PROCESS.md`); local builds are for compile checks and `--dev` test-device flashes only.

**Pinned, isolated toolchain (#252): once per machine, run `bash scripts/setup_toolchain.sh`** (or `make setup-toolchain`). It installs the pinned core, the libraries from `tools/targets/nrf52840.json`, TFLite and the core patches into `.arduino/` (gitignored). The arduino-cli version is pinned in the same file, and any other version is refused. Each build target is one file, `tools/targets/<id>.json` (FQBN, board options, libraries, setup steps, build properties, outputs, artifact names), read by `setup_toolchain.sh --target`, `build.sh --target` and the Makefile through `tools/build_targets.py`. `tools/firmware_toolchain.json` is a generated copy of the nRF52840 pins that blinky_time's build service reads: edit the target file, then `python3 tools/build_targets.py sync`.
- **Isolated:** `build.sh` and the Makefile compile only inside it, so nothing in a machine's own Arduino folders can shadow a library. That's how an unpatched user-installed TinyUSB 3.4.5 got into b209–b213.
- **Checked:** `tools/check_build_libs.py` fails the build if any library resolves outside `.arduino/`, or if versions drift from the target's file.
- **Guarded:** the sketch `#error`s if the TinyUSB it links lacks the CDC patch (`BLINKY_TINYUSB_CDC_PATCHED`).
- **Fixing it:** never "fix" a build by installing libraries elsewhere. Fix the pin, then re-run setup.

```bash
./scripts/build.sh                          # nRF52840 compile check (bumps BUILD_NUMBER)
./scripts/build.sh --no-bump                # recompile without incrementing
./scripts/build.sh --dev                    # dev build: no bump, version b<N>-dev-<sha>
./scripts/build.sh --build N                # exact build number (release CI)
./scripts/build.sh --target esp32s3 --no-bump   # XIAO ESP32-S3 (next gen; --esp32 is an alias): its own pinned toolchain, setup_toolchain.sh --target esp32s3
```

Devices get firmware through blinky_time's `./scripts/deploy.sh` (fleet, stable only) or `tools/deploy_local.py` (a device on this machine's USB).

## Device Workflow Discipline

- Don't ad-hoc flash or reconfigure devices; use scripted workflows.
- Validation resets devices to defaults before each run — device settings persist across flashes and can corrupt tests otherwise.
- `run_test` / `run_validation_suite` / `check_test_result` MCP tools submit jobs to blinky-server; no direct port management needed.

## Documentation Guidelines

**Only create docs with future value:** architecture specs, implementation plans, outstanding-action todo lists, testing/calibration guides.

**Do NOT create:**
- Code review documents (delete after fixes land)
- Analysis reports of completed work (vanity docs)
- Historical "what we did" summaries (git log is the record)
- Post-mortems (capture lessons in architecture docs or commit messages)

Reviews and analysis must focus on **outstanding actions**, not documenting past work.

**Issue numbers:** this repo's issues started at #1 in the 2026-11-04 split. In docs and code comments, a bare number of 100 or more (#155, #280, PR #347, ...) is a blinky_time issue or PR from before the split. Firmware issues that moved got new numbers here (e.g. #340 → #8, #178 → #20).

## No network topology (the repo is public)

No host names, private or tailnet addresses, or mDNS names, in code, docs or tests. Name machines by role (the fleet server, the test box, the build host); examples use `192.0.2.x` and `example.invalid`. Host endpoints live in `~/.config/blinky/hosts.env` (dir 700, file 600; `BLINKY_TESTBOX_URL` is the test box's blinky-server, the other keys are listed in blinky_time's CLAUDE.md). `scripts/check_topology.py` runs in the Documentation Check job; a justified exception goes in `.topology-allowlist` with its reason.

## Documentation Index

| Document | Purpose |
|----------|---------|
| `docs/VISUALIZER_GOALS.md` | Design philosophy (visual quality over metrics) and generator ideas not built yet |
| `docs/AUDIO_ARCHITECTURE.md` | AudioTracker, SuperFlux onset path, PLP, spectral analysis, `repS`, what not to retry |
| `docs/AUDIO-TUNING-GUIDE.md` | Every tunable parameter (the one place they are listed), metrics, test procedures |
| `docs/GLOSSARY.md` | Musical, firmware and metric terms (drum hit vs onset vs beat, δ, `repS`) |
| `docs/ONSET_DETECTION_LITERATURE_2026_05_02.md` | The papers the deployed onset design rests on, plus published onset/drum-detection systems for the shelved NN — quote this before claiming "the literature says X" |
| `docs/ADAPTIVE_DETECTION_RESEARCH_2026_11.md` | Research: per-track adaptation of the flux detector (band weights, per-class pattern prior, bounded pattern-aware δ, the NN as a sparse teacher), judged against the corpus's ADTOF correction evidence. Not a plan |
| `docs/ONSET_VERIFIER_DESIGN_2026_12.md` | Design; built 2026-12-24 on `SnareScore::pHit`, reported only (stream `vp`); its vote (owner 2026-12-26) (`verifiervote`) on by default since 2026-12-27 (2, early), its memory of the bars before (`votememory`) since 2026-12-28 (1, while locked): a per-candidate verifier after the picker (detect, then classify), track-relative and anchored, measured on the owner's complete reviews (mean drum F 0.667 → 0.761 offline); what it replaces, its failure modes (dubstep, trap), how it's adopted |
| `docs/LED_FRAME_PACING_RESEARCH_2026_11.md` | Research: exactly 60 fps on both chips (owner, 2026-11-30): a hardware frame clock, clock-started presentation, a late-latching renderer above audio, dt = 1/60, late frames counted and never caught up. Not a plan |
| `docs/COUPLED_RHYTHM_RESEARCH_2026_12.md` | Research: tempo, phase and pattern are open-loop and trusted unconditionally today; how published systems coupled onsets, tempo, phase, pattern, repetition and confidence (joint models, gated one-way coupling, agreement as confidence, repetition/expectation); what transfers to the chip, reported-only first. Not a plan |
| `docs/COUPLED_RHYTHM_LITERATURE_2026_12.md` | Reference: the verified literature behind the coupled-rhythm work (joint models, drums with beats, agreement and reliability, repetition and expectation, embedded trackers, failure modes), with numbers and how each source was read |
| `docs/SNARE_DETECTION_RESEARCH_2026_12.md` | Research: telling snares from the other percussion in their band (published per-class results, per-track adaptation and its anchors, features and their cost on the M4), the recommendation on the snare question and a staged plan with the measurement that decides each step |
| `docs/PATTERN_RECOGNITION_RESEARCH_2026_12.md` | Research: beyond kicks, snares and bass energy, what a real-time listener can use to identify, track and predict bar patterns (tatum, accents, swing, pumping, harmony, structure and phrasing, pattern and expectation models, the 2020–2026 neural state of the art), ranked by gain per cost on each chip, with the measurement that decides each and the owner's questions. Not a plan |
| `docs/PATTERN_RECOGNITION_LITERATURE_2026_12.md` | Reference: the verified literature behind the pattern-recognition research (rhythmic and non-percussive bar evidence, structure and downbeats, pattern and expectation models, causal neural trackers, tiny models, how prediction is evaluated), with numbers and how each source was read |
| `docs/KICK_EVIDENCE_CHOICE_RESEARCH_2026_12.md` | Research: how the chip could choose, label-free and causally, between all kick events and the percussively confirmed ones (or weight them): why the realised-F choice is circular, why P alone can't decide (808s against bass notes), and three candidates using a second view (balanced agreement with P, slot-confirmed fractional counts, a three-view latent-class estimate), each with its test plan and the owner's questions. Not a plan |
| `docs/SIGNATURE_MEMORY_DESIGN_2026_12.md` | Design, built host only and failed its gate (2026-12-22: 0.087 vs K_soft 0.315): class-free onset signatures (salience + band shape), grouped online without classes, each group folded on the cycle and weighted by its own chance-corrected prediction record (K_sig); what it would replace (stage D, the kick gate, K_snare/K_soft/K_gate), its memory, failure modes and the gate |
| `docs/HIT_NUDGE_DESIGN_2026_12.md` | Design, and its results: a small network on the ESP32-S3 (`audio/HitNudge.h`) that nudges the pattern lock's predictions; reported only; what it reads, how it is trained and judged, when to retrain |
| `docs/RHYTHM_ESTIMATOR_MAP_2026_12.md` | Reference: every audio estimator's inputs, outputs, confidence, feedback, memory and measured reliability, the blind-trust points, and resource bounds (staging e2d9528; line numbers drift) |
| `docs/COUPLED_RHYTHM_PLAN_2026_12.md` | Plan: period supervisor, agreement, kick section memory, phase synchrony and novelty, all reported only, each with a full test plan (scorer validation, known-answer units, synthetic audio scenarios, byte-identical no-influence, measurement on the owner's reviews, on-device, mutation checks); diagnostics D1–D3; the interaction matrix and loops; phases 0–4 and results |
| `docs/GENERATOR_EFFECT_ARCHITECTURE.md` | Generator / Effect / Renderer pattern; animations keep absolute time (`FrameClock`, physics substeps); render safety |
| `docs/HARDWARE.md` | XIAO nRF52840 Sense / Sense Plus, device layouts, test box grid wiring |
| `docs/NEXTGEN_ESP32S3_PLAN.md` | Next-gen fixtures on the XIAO ESP32-S3 Sense: dual-core architecture (renderer has priority, audio listener on the other core), NN feasibility (P3), multi-platform code, risks, bench gates |
| `docs/ESP32_REFACTOR_PLAN.md` | The approved ESP32-S3 / nRF52840 refactor: shared `core/`, per-platform HAL, task table, `AudioBus`, build target files, the `Firmware image vs base` status, the phased PRs |
| `docs/BUILD_GUIDE.md` | Build and installation instructions |
| `docs/DEVELOPMENT.md` | Firmware development: platform code, `SETTINGS_VERSION`, config safety, review checklist |
| blinky_time `docs/SAFETY.md` | Flashing safety mechanisms (deploy.sh, blinky-server's single flash path) |
| `docs/RELEASE_PROCESS.md` | Firmware release channels (stable / candidate / dev), cutting, gating, promoting and rolling back releases |
| `docs/WEB_FLASHER.md` | Browser firmware updates (`#firmware`, live, USB only) via signed QSPI OTA: signing, release mirror, checks, rollout checklist, open items |
| `docs/WEB_UPDATE_RESEARCH_2026_10.md` | Research behind the web updater: platform constraints (iPhone, Windows UF2, Chrome's DFU blocklist) and the options weighed |
| `docs/BOOTLOADER_WORKFLOW.md` | Bootloader fork, change flow, hardware gate, Sense / Sense Plus, sealed-device recovery layers and install checks, open work |
| `docs/SWD_RECOVERY.md` | SWD recovery on the test box (XIAO Debug Mate + `scripts/swd_recover.sh`): probe and chip facts, procedure, bench lessons |
