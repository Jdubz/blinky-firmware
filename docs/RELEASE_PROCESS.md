# Firmware Release Process

**Rule:** only firmware that passed CI *and* a bench gate reaches fleet or new devices. Broken and in-flight changes stay on test chips.

**Why:** until 2026-10-20, `deploy.sh` and `tools/deploy_local.py` compiled whatever was in the local working tree, uncommitted changes included, and flashed it. b210 (NN drain-loop livelock, 12 fps) and b211 (mic silenced by a noise gate) both reached porkpie_hat that way.

## Channels

| Channel | What it is | Where it may go |
|---|---|---|
| **stable** | GitHub Release `bN` marked *Latest* + tag `stable-bN` | Default for every deploy and for new devices |
| **candidate** | GitHub *pre-release* `bN`, built by CI from a green master commit | One listed test device at a time, until gated |
| **dev** | Local build of a clean tree, version `bN-dev-<sha>` | `--dev`, one listed test device |

Test devices are listed in `devices/test_devices.json`: `porkpie_hat` (the bench hat) and `testbox_grid` (the test box's Sense Plus with its 8x8 grid, `docs/HARDWARE.md`). Being a test device is a deliberate property of the device, not where it happens to be plugged in. Candidates and dev builds are refused for every other device.

Device ids carry no version since 2026-11-27 (blinky_time's `devices/registry/README.md`): the bench hat was `hat_v1` and is now `porkpie_hat`. Until its config is uploaded again it still reports `hat_v1`, and `deploy_local.py` and `release_gate.py` refuse it either way (the id doesn't match, or isn't a test device). Before its next gate or dev build, upload its entry, `porkpie_hat.json`, to it over USB (`device upload`, as that README says) and wait 75 s before any reset. The test box's chip takes `testbox_grid` by itself.

## Staging (blinky_time#349)

The pieces that run on the test box live in [blinky_time](https://github.com/Jdubz/blinky_time): its `scripts/testbox/staging.py` runner and blinky-server's staging suite (`blinky_server/testing/staging.py`). They test this repo's `staging` head and post their status here (blinky_time#357).

Changes reach master only through `staging`, after a hardware test on the box's test chips.

1. **Feature PRs target `staging`** (the default branch). CI and the Claude review run there. Before merge, the box also runs its **hardware checks** on a firmware PR's head, on both of its test chips (the nRF52840 and the ESP32-S3, one run, both counted), and posts `Hardware test (PR)` (blinky_time's `scripts/testbox/pr_queue.py`; [TEST_BOX.md](https://github.com/Jdubz/blinky_time/blob/master/docs/TEST_BOX.md), "Hardware checks" and "PR hardware queue"). These are blocking yes/no checks: upload, lights, audio, response and interfaces, plus the strict rules that block (longest frame ≤ 50 ms, fps ≥ 60, no audio overrun growth). A rig fault stays `pending`, never red. Fork PRs and PRs with no change under `tools/firmware_paths.json` get `success` without a run, and drafts get nothing until they're ready (they also skip PR Validation's heavy jobs). A PR merges once CI and `Hardware test (PR)` are green and the review's findings are addressed.
2. **Staging build.** Every push to `staging` that passes PR Validation is compiled with the pinned toolchain and packaged with the release validators (`.github/workflows/staging-build.yml`, `firmware_release.py package --dev`). It is uploaded as the workflow artifact `staging-firmware-<sha>` (the full commit SHA): version `b<N>-dev-<sha8>`, unsigned, a `dev`-channel build that only test devices take. It carries the ESP32-S3 image too (below, "The ESP32-S3 image"). Nothing is published as a release.
3. **Hardware test.** `blinky-staging.timer` on the box runs blinky_time's `scripts/testbox/staging.py` every 2 minutes. For the newest staging commit it first settles `Hardware test (staging)`, the blocking status:
   - a passing status without a run when the commit's tree is a PR head's that passed `Hardware test (PR)`;
   - the same without a run when nothing in the firmware changed (both cases below);
   - otherwise the hardware checks on the commit itself (a fork PR's merge, or a head nobody checked).

   Then, once its build exists, it runs the **quality suite**, which never blocks. It submits the suite to blinky-server (`POST /api/test/staging`, the durable job `test.staging` in `blinky_server/testing/staging.py`, enabled only by the box unit's `--staging`) for every connected test device, and posts `Quality suite (staging)`, always `success`, with a score summary:
   - **deploy:** the staging build through the fleet deploy pipeline (`POST /api/fleet/deploy-staging` runs the same): test devices only, the single flash path, settings restore + save, the post-deploy version assertion. The image is stored as non-stable, so auto-recovery stays armed with the stable image (#251);
   - **health:** 5 min of `json info` with no music: no reboot, and every loop window for the strict rules (blinky_time's `testing/strict_rules.py`: fps ≥ 60, longest frame ≤ 50 ms (see frametime below), audio overrun growth 0);
   - **validation:** every `edm/` track once, with the drum metrics. Scores are reported, never gating;
   - **music and beat pace:** the first track long enough goes on playing after its validation window (each track plays once): level and pulse-onset rate, then 60 s of beat pace;
   - **after:** the same version, no reboot, the onset-path timing when `json info` reports it, and no `[ASSERT]` / `[FALLBACK]` line at any point.

   **No firmware change, no test.** First it reads `tools/firmware_paths.json` at that commit: the paths that change what is built and flashed (`blinky-things/`, the bootloader, the core patches and pinned toolchain, the build scripts and build workflows, and the packaging tools that turn the hex into the shipped UF2, bin and manifest). If nothing under them differs between `master` and the staging head (CI, docs, tests, tools, a corpus bump), it posts a passing status, "no firmware change since master <sha>: hardware test skipped", and goes straight to step 4. A missing list, or a comparison GitHub truncates, counts as a firmware change. When in doubt about a path, add it to the list: a missed one ships untested firmware.
   **Same image, no test.** Paths can change without the image changing (a comment or a doc under `blinky-things/`). `staging-build.yml` also builds every staging head with its per-commit fields fixed (`scripts/build.sh --fingerprint`: build 0, SHA `00000000`, a fixed build date, its own build paths), packages it with the same validators, and posts one sha256 over that hex and UF2, plus the ESP32-S3 full flash image built the same way (`--target esp32s3 --fingerprint`), as the commit status `Firmware fingerprint` (`scripts/firmware_fingerprint.sh`). Next to it go `Firmware fingerprint (nRF52840)` (the hex and UF2) and `Firmware fingerprint (ESP32-S3)` (the full flash image), which say which image changed. The box and `release.yml` key on the combined one only, so a change to the S3 image alone still runs the hardware test and cuts a candidate. Before merge, `.github/workflows/firmware-identical.yml` builds every target's fingerprint (the combined one) at the PR head and at its merge base and posts IDENTICAL, CHANGED or UNKNOWN (a build failed) in the description of the status `Firmware image vs base`; the box skips a PR's hardware test when it is IDENTICAL and the base already passed. It is information, never a failure. The fingerprint image is never uploaded or flashed. If the head's fingerprint equals that of the staging commit `master` was last merged from, the runner posts a passing status, "same firmware image as master's (sha256:…): hardware test skipped", and goes to step 4. A missing fingerprint on either side, or one GitHub won't return, means the hardware checks run (unless a PR head with the same tree passed them). So does a change under the list's `unfingerprinted` paths (the bootloader and the OTA signing tools), whose effect isn't in the hex or UF2.

   `Hardware test (staging)` is pending while it waits or runs, then success or failure; a rig fault stays pending. The report goes in a comment on the PR that merged the commit into staging. A failed build or CI is a failure too. `staging.py --status` shows its state; `journalctl -u blinky-staging` its log.
4. **Staging → master.** When `Hardware test (staging)` passes, the runner opens the PR `staging` → `master` (or comments on the open one) and turns on its auto-merge, as a merge commit, so master's tree is the tree that was tested. That PR gets no Claude review (every change in it was reviewed into staging); the hardware status is its gate.
5. **Release.** Every merge to master that changes the firmware cuts a candidate (below); one with no change under `tools/firmware_paths.json` since the newest `bN` cuts none. `master` is protected by the repository ruleset "master (staging only, hardware-tested)": merge commits only, and a PR needs `Master takes staging only` (`.github/workflows/master-source.yml`), `Hardware test (staging)` and CI green. The ruleset "staging (default branch)" protects `staging`: PRs only, up to date with `staging`, with CI and `Hardware test (PR)` green. Marking a candidate stable stays manual, with the operator's visual check (Promote).

### Dev builds on GitHub (the box's fallback)

The box builds firmware PR heads, and its dev loop's commits, on blinky_time's build service ([DEV_LOOP.md](https://github.com/Jdubz/blinky_time/blob/master/docs/DEV_LOOP.md)). When that service can't be reached or isn't configured, the box builds the commit here instead: it dispatches `.github/workflows/dev-build.yml` (`gh workflow run dev-build.yml -f sha=<full sha>`), which compiles every target with the pinned toolchains (`firmware-build.yml`, mode dev), packages it like the staging build (`firmware_release.py package --dev`) and uploads the artifact `dev-firmware-<sha>`: the same dev package, version `b<N>-dev-<sha8>`, unsigned, for test devices only, kept 3 days. The box's server downloads it and verifies it with the same checks as a staging artifact, and refuses an artifact of that name that any other workflow or event uploaded. It is not a release and not part of staging.

It builds only a commit on a branch of this repository: GitHub also serves a fork PR's commits from here by sha, so its first job checks out every branch (never the sha) and refuses a sha that `git branch -r --contains` finds on none of them, before anything checks the sha out. The box never sends a fork PR's head either. Dispatching needs write access. GitHub-hosted runners only, one run per sha at a time. Each run is named `Dev build <sha>`, which is how the box finds the run for a commit.

## Cutting a release

A merge to master cuts a **candidate** on its own; nothing becomes **stable** without the owner. The current stable is GitHub's *Latest* release (`python tools/firmware_release.py latest-stable` prints it); b215 was the first signed release, and b247 (2026-11-29) the first stable one with the ESP32-S3 images.

### 1. Candidate (CI)
```bash
# automatic: after PR Validation passes on each master merge
gh workflow run release.yml --ref master     # by hand (master's tip), or: Actions → "Release candidate" → Run
```
`.github/workflows/release.yml`:
1. **Gates:** refuses unless the commit is on master with a successful `PR Validation` run, and is the merge of a staging head with the same tree whose `Hardware test (staging)` status passed. One candidate per commit: a commit that has one is skipped. A commit with no change under `tools/firmware_paths.json` since the newest `bN` (candidate or stable) is skipped too, with a notice. So is one whose staging head's `Firmware fingerprint` equals the newest `bN`'s (the same image), unless an `unfingerprinted` path changed or the merge's tree differs from its staging head; a missing fingerprint cuts the candidate.
2. **Build number:** `N = max(BUILD_NUMBER, highest bN tag) + 1`.
3. **Pinned toolchain:** `tools/targets/<id>.json`, TFLite pinned in `tools/setup_tflite_lib.sh`, and the core patches from `scripts/apply_core_patches.sh`.
4. **Build:** `scripts/build.sh --build N`.
5. **Package:** `tools/firmware_release.py package`. It runs the same hex/UF2 validators as the deploy paths, strictly (a skipped safety check is an error), and writes `manifest.json`: version, git sha, sha256 per file, toolchain, `SETTINGS_VERSION` / `DEVICE_VERSION`. A candidate is **not** signed for OTA; that happens at promotion, after the gate.
6. **Publish:** pre-release `bN` with `blinky-things-bN.hex`, `.uf2`, `manifest.json` and the ESP32-S3 pair (below). The notes list the changes since the previous release and **flag a `SETTINGS_VERSION` change**, because that resets saved tuning on every device.

The PR Validation `Compile Firmware` job installs the same pinned toolchain, so every PR compiles what a release would. `Compile Firmware (ESP32-S3)` does the same for the S3, on PRs that change a path in `tools/firmware_paths.json`.

### The ESP32-S3 image (next gen, #50)

Every candidate and staging build also carries the XIAO ESP32-S3 build of the same commit. It is compiled with its own pinned toolchain (`tools/targets/esp32s3.json`, `scripts/build.sh --target esp32s3`) and checked by `firmware_release.py`:
- the bootloader and app are ESP32-S3 images (magic `0xE9`, chip id 9);
- the partition table at `0x8000` is the pinned `default_8MB` layout;
- the app fits its slot and sits at `0x10000` in the full image;
- the app carries the manifest's version.

| Asset | What |
|---|---|
| `blinky-things-bN-esp32s3.bin` | Full flash image, 8 MB, written at `0x0`: bootloader, partition table (`0x8000`), blank otadata (`0xe000`, boots app slot 0), app (`0x10000`). It covers the NVS partition (`0x9000`, 20 kB: settings and device config) with `0xFF`: a flash that keeps them skips that range |
| `blinky-things-bN-esp32s3.app.bin` | The app alone (app slot 0, `0x10000`), for signed OTA ([ESP32S3_OTA.md](ESP32S3_OTA.md)) |

Both are in `manifest.json` `files` with their sha256. `platforms` is `["nrf52840", "esp32s3"]`. The `esp32s3` block gives `image` / `image_offset`, `app` / `app_offset`, `chip`, `flash_size`, `partitions`, `nvs` (offset and size), and the S3's own `toolchain` and `libraries`. The top-level `toolchain` and `libraries` stay the nRF52840's.

The device decides which image it takes: `json info` `platform` is `nrf52840` or `esp32s3`, and `version` equals the manifest's on both. These tools read only the nRF52840 names: `deploy_local.py` (which also refuses a device whose `platform` isn't `nrf52840`) and `release_gate.py`. blinky-server's flash path picks the S3 image and checks its bytes. The S3 isn't on the fleet. The box's hardware test covers both: its nRF52840 and its ESP32-S3 run in one run, and a failure on either (its flash included) fails `Hardware test (PR)` or `Hardware test (staging)` and holds the promotion. The S3 isn't gated or promoted on its own: Promote signs its app with the nRF52840 pair, under the same gate and key (`blinky-things-bN-esp32s3.otam`, `docs/ESP32S3_OTA.md`).

## The pinned toolchain (every machine)

Every build (CI, the release workflow, a workstation, the fleet server) uses the same isolated toolchain. **arduino-cli itself is pinned too** (`arduino_cli` in `tools/targets/<id>.json`); a different version is refused (CI's setup-arduino-cli used to install the newest release, even a release candidate). Note: Windows and Linux builds of the same commit with identical toolchain versions and libraries differ by ~48 bytes of flash (RAM identical), most likely path-dependent strings. Shipped firmware is unaffected because releases are only ever built by CI. `bash scripts/setup_toolchain.sh` installs the rest into `<repo>/.arduino` (gitignored):
- the core pinned in `tools/targets/nrf52840.json` (`tools/firmware_toolchain.json` is its generated copy, for blinky_time's build service);
- exactly the libraries pinned there, plus TFLite at the commit in `tools/setup_tflite_lib.sh`;
- the core patches from `scripts/apply_core_patches.sh`.

`scripts/arduino_env.sh` points arduino-cli at that directory through `ARDUINO_DIRECTORIES_*`. `build.sh`, and the Makefile through it, build only inside it.

Three layers make the wrong USB library impossible to ship (#252):
1. **Isolation:** a machine's own Arduino folders are never read, so nothing can shadow a pinned library.
2. **Library check:** `tools/check_build_libs.py` parses the verbose compile log and fails the build if:
   - a library resolves outside `.arduino/`;
   - arduino-cli had to choose between multiple copies of a library;
   - a pinned version drifts;
   - TinyUSB is not the core's.

   The resolved set is recorded in each release's `manifest.json`.
3. **Compile-time guard:** the patch set defines `BLINKY_TINYUSB_CDC_PATCHED` in TinyUSB's `cdc_device.h`, and `blinky-things.ino` `#error`s without it. Any build that links another TinyUSB fails, whatever the build path.

Changing the toolchain means editing the pin files, re-running `setup_toolchain.sh`, and checking that CI and a local build produce the same sizes.

### 2. Bench gate (test device)
```bash
python tools/release_gate.py bN --port COM3 --device-id porkpie_hat
```
Flashes the candidate through `deploy_local.py --release bN`, then checks:

| Check | Pass |
|---|---|
| version | `json info` reports exactly the manifest version |
| configured | `device.configured` true, same `device.id` |
| fps | ≥ 60 for the whole window (`--min-fps`). A disaster floor (b210 shipped at 12 fps), not a quality bar: porkpie_hat runs about 100–175 fps with music on both b214 and b215. What matters is timing: see frametime below (#258). |
| frametime | every 5 s window's longest frame (`json info` `maxFrameMs`) ≤ 50 ms (`--max-frame-ms`); a long frame is a visible freeze (#258, #275). The rule is that LEDs never drop frames. The known stalls are fixed (settings saves no longer erase flash at run time, #49; JSON streaming no longer blocks the loop, #23), and the test box measures 15–27 ms in every window, saves and streaming included; porkpie_hat with music peaked at 24–31 ms before those fixes. 50 ms keeps about 2× headroom over the worst seen. It matches blinky_time's strict `frame_time` rule, which blocks the box's hardware checks at the same limit (2026-11-26). |
| stability | no reboot for 5 min (`--stable-minutes`); `audioOverruns` grows ≤ 5 |
| asserts | no `[ASSERT]` / `[FALLBACK]` on the console |
| music | with music playing (it prompts): level mean ≥ 0.05, ≥ 1 pulse onset/s |
| beatpace | with the music still playing, 60 s (`--pace-seconds`) of `json rhythm`: the beats counted (`beatCount`) match the reported tempo integrated over wall-clock time within 3 % (`--max-pace-error`, at least ±2 beats). The beat phase keeps absolute time under load: one advanced per loop frame would fall behind when frames run late (#258, #261). |
| operator | a human confirms the visuals look right (prompt, or `--operator-confirmed "<note>"`) |

The result is attached to the release as `gate-<device>.json`, pass or fail.

For a candidate cut from a staging merge, the box's staging suite already ran these checks except the operator's, on the staging build of the same tree. Running the bench gate on the candidate itself is optional; Promote below records the staging report instead.

### 3. Promote
```bash
python tools/release_promote.py bN --operator-confirmed "smooth, reactive on porkpie_hat"   # or answer the prompt
```
Without a bench-gate record, Promote writes `gate-staging.json` to the release: the staging head's hardware report (it checks the release commit merges that head with the same tree, and that the status passed) plus the operator's visual confirmation. Then, either way:

Refuses without a passing gate record for this exact version. It then dispatches `sign-release.yml`, which signs the release for signed OTA and re-checks the gate. It signs the raw image `blinky-things-bN.bin` with its Ed25519-signed manifest `.otam` and, when the release builds the ESP32-S3, the `-esp32s3.app.bin` with its own manifest `blinky-things-bN-esp32s3.otam` (`docs/ESP32S3_OTA.md`). The workflow runs only from master. The key, `BLINKY_RELEASE_SIGNING_KEY`, is a secret of the GitHub environment `release-signing` (master only) and is used nowhere else. It waits for the run, and verifies the signature against the key in `blinky-things/ota/OtaKeys.h`. Only then does it tag `stable-bN` and mark the release stable and *Latest*.

Promotion then dispatches a blinky-console redeploy in blinky_time (`gh workflow run blinky-console-deploy.yml -R Jdubz/blinky_time --ref master`; it also runs daily). That deploy mirrors the newest stable releases for the web flasher (`#firmware`, [WEB_FLASHER.md](WEB_FLASHER.md)), so personal devices are offered `bN` by default.

### Rollback
```bash
python tools/release_promote.py bM --rollback    # bM: an earlier stable release
```
Re-marks `bM` as *Latest*. Nothing is rebuilt; the next deploy installs `bM`. It also dispatches a blinky-console redeploy, so the web flasher's default follows. **After deleting a release by hand**, run `gh workflow run blinky-console-deploy.yml -R Jdubz/blinky_time --ref master` yourself (or wait for its daily run): this repo's release events don't reach blinky_time.

## Deploying

| Command | Installs |
|---|---|
| blinky_time's `./scripts/deploy.sh --devices=all` | latest stable, downloaded and sha256-verified |
| blinky_time's `./scripts/deploy.sh --devices=ID --release bN` | a specific **stable** release (pin or roll back a subset) |
| `python tools/deploy_local.py --port COMx --device-id ID` | latest stable, for a device on this machine's USB |
| `python tools/deploy_local.py ... --release bN` | release `bN`; a candidate only if `ID` is a test device |
| `python tools/deploy_local.py ... --dev` | local build of a clean tree (test device only) |

**`deploy.sh` (via blinky-server) is stable-only.** The server keeps the last uploaded image for auto-recovery and could re-flash it to production devices (#251). So candidates and dev builds go only through `deploy_local.py`, to a test device on this machine's USB, until the server binds recovery to an immutable, stable-only image.

A clean tree means no tracked change anywhere in the repo (except the generated `Version.h` / `BUILD_NUMBER`) and no untracked file under `blinky-things/`. That's the same rule `gen_version.sh` uses for `-dirty`, and it's checked *before* building. `--already-in-bootloader` resumes only accept stable firmware, because they can't read the board's device id.

Releases are never compiled at deploy time. Both tools verify that the device reports **exactly** the expected version. `deploy_local.py` records the channel and release in its audit log.

## Day-to-day development
- **Iterate:** use `--dev` on one test device. It needs a clean tree: commit first, then flash. The version string carries the commit, so the build on the device is always traceable.
- **Ship:** a PR to `staging`; the box tests it and opens the PR to master on a pass; its merge cuts a candidate. The owner promotes the candidates worth shipping.
- **Local `build.sh`:** a plain build (with bump) still works for compile checks. Nothing flashes it except `--dev`, and that refuses a dirty tree.
