# Off-chip gate

Bug and crash checks to pass before any firmware reaches a chip. They run in the dev loop: the
build service runs them after the build, and `dev.py try` won't flash a build that failed them.
They also run in CI: `.github/workflows/offchip-gate.yml`, called by `pr-validation.yml` and
`dev-build.yml`.

**They are not a quality measure.** The virtual chip runs the real audio and render code, but
with host timing on a WAV file. The emulators model the peripherals loosely.
Only a real chip shows how well the algorithms work. A pass here means "nothing crashed,
asserted, overran or stopped answering".

```
tests/offchip/gate.py --nrf BUILD/nrf52840 --s3 BUILD/esp32s3 --out /tmp/gate
```

`--nrf` and `--s3` are `scripts/build.sh` output directories. `--skip vchip|renode|qemu` leaves a
part out and reports it as skipped. The tools come from the off-chip image
(`docker/Dockerfile`, `ghcr.io/jdubz/blinky-offchip:<tree hash of tests/offchip/docker>`), so the
easiest way to run the gate by hand is inside it:

```
docker run --rm -v "$PWD":/src:ro -v /tmp/gate:/out -u "$(id -u)" -e HOME=/tmp \
  -v /path/to/build:/build:ro ghcr.io/jdubz/blinky-offchip:<tag> \
  sh -c 'cp -r /src /tmp/w && cd /tmp/w && python3 tests/offchip/gate.py \
         --nrf /build/nrf52840 --s3 /build/esp32s3 --out /out'
```

Its report is `OUT/gate.json`, with a log for every step next to it. Exit codes: 0 pass,
3 fail, 2 setup error.

## Virtual chip (`vchip/`)

One host executable built from the chip's own sources: `AudioTracker` (mic, spectral analysis,
onsets, rhythm, `RhythmSignals`), then `RenderPipeline` (the generators, the effect, the LED
mapper). Nothing is re-implemented. A WAV file plays through the PDM "DMA" in 256-sample blocks,
and the loop runs once per 60 fps slot, as on the chip.

```
tests/offchip/vchip/build.sh --variant all            # build/vchip/{vchip,vchip_asan}
build/vchip/vchip track.wav --out /tmp/v --device bucket   # frames.bin, preview.gif, stream.jsonl, summary.json
```

A run fails (exit 3) on any of these:
- a firmware assert after `begin()`;
- a rhythm cycle starting at or before the previous one;
- `beatCount` going backwards;
- a non-finite or out-of-range control, stream or LED value;
- spectral frames stalling while the mic delivers;
- a heap allocation inside the loop;
- a render step over `--render-budget-us` of thread CPU time (a runaway loop: host time says
  nothing about the chip's).

`vchip_asan` adds ASan and UBSan (float-cast-overflow and float-divide-by-zero included) with no
recovery, so any memory error or undefined behaviour is a crash. The gate runs both builds on
the three bundled 16 s tracks (`vchip/tracks/`: 30-46 s of the blinky-corpus tracks of the same names, `corpus/edm/<name>.mp3`, 16 kHz mono s16). ASan also runs on silence,
full-scale clipped noise and clicks followed by DC. Each run uses a different LED geometry, so
all six presets are covered.

Not covered:
- `SerialConsole`, the stream formatter, config storage and BLE (the emulators run those);
- the chip's float flags: the host build is not `-Ofast`, so its NaN checks stay meaningful;
- the S3's NN;
- timing and how well detection works.

## nRF52840 in Renode (`renode/`)

`smoke.py` builds a flash image from the MBR and S140 7.3.0, plus the app hex exactly as built.
It boots the image in Renode 1.17.1 and plays a track into the PDM model. The console runs
through address hooks on TinyUSB's CDC entry points (`console.py`: a host is attached, writes go
to the transcript, reads come from the command script). Then the script runs:

1. `json info`, `device show`, `stream on`, then `stream off` 3 s later, then `reboot`;
2. after the reboot, `json info` again.

It fails on:
- a HardFault, MemManage, BusFault or UsageFault (hooked at the vectors, with the stacked PC);
- an access to an unmapped address outside the peripheral window and the ROM table. Renode only
  logs these and carries on, but the chip takes a BusFault, so the log is checked;
- a FreeRTOS stack-overflow or malloc-failed hook;
- a newlib assert or abort;
- an unexpected reboot, such as the watchdog;
- the loop never running;
- a command with no answer;
- a stream line that isn't JSON.

A run is 22 s of virtual time, about 60 s of wall time.

| Peripheral | Model |
|---|---|
| CPU, NVIC, SysTick, DWT | Renode (DWT added at 64 MHz) |
| RTC0-2 | `NRF52840_RTCSync.cs`: one counter with compare, tick, overflow, EVTEN and PPI events (Renode's RTC ran its tick out of phase with COUNTER: a FreeRTOS tickless catch-up storm) |
| TIMER0-4 | `NRF52840_TimerSync.cs`: SHORTS, BITMODE, CAPTURE, counter mode; SHUTDOWN clears the counter (the SoftDevice's flash timeslots rely on it) |
| CLOCK/POWER | `NRF52840_ClockPower.cs`: HF/LF clock start and RUN/STAT registers, calibration timer, RESETREAS, GPREGRET; no VBUS |
| NVMC | `NRF52840_NVMC.cs`: page erase fills 0xFF (LittleFS needs it) |
| PWM0-3 | `NRF52840_PWM.cs`: sequence timing, SEQEND/LOOPSDONE/STOPPED, SHORTS (the LED driver) |
| TEMP | `NRF52840_TEMP.cs`: 25 °C at once |
| PDM | Renode's, fed the track (s16 16 kHz) |
| RADIO, ECB, CCM, AAR, RNG, PPI, GPIOTE, UARTE, TWI, SPI, WDT | Renode's nrf52840.repl |
| USBD | register stub; the console is hooked at TinyUSB CDC instead |
| MWU | register stub |
| FICR, UICR | memory with fixed IDs and the NRFFW bootloader bounds (the SoftDevice's flash API needs them) |

The SoftDevice's radio ISR asserts if a deadline slips past about 97 µs of emulated time. At
Renode's default quantum it does, and the chip reboot-loops. At a 2 µs quantum and 64 MIPS it
holds, and Renode is deterministic. If the run still stops on a HardFault inside the SoftDevice
at an `svc 255`, `smoke.py` calls it **inconclusive** (exit 4). The gate retries once at 1 µs,
and a second inconclusive result is reported but doesn't block.

## ESP32-S3 in QEMU (`qemu/`)

`smoke.py` boots the merged image as built (bootloader, partition table and app) in Espressif's
QEMU (`esp-develop-9.2.2-20261109`) and runs the same console script over UART0. QEMU models no
USB Serial/JTAG, so in the emulator's copy of the image (never the built file) a few functions are
replaced by short Xtensa routines:
- the HWCDC console methods move to UART0;
- the SAR ADC self-calibration read returns at once (no ADC model: it spins forever);
- NimBLE's start and address lookup return at once (no radio).

The app image's checksum and SHA-256 are then recomputed. The list is `CONSOLE_PATCHES`, and a
missing symbol or an oversized patch is a setup error, not a silent skip.

It fails on:
- a Guru Meditation, assert, abort, stack overflow or canary hit;
- heap corruption;
- the task or interrupt watchdog;
- a reset reason other than power-on, or `esp_restart` after `reboot`;
- a boot count that doesn't match;
- a command with no answer;
- a stream line that isn't JSON.

About 20 s of wall time.

| Peripheral | Model |
|---|---|
| CPU (both cores), interrupt matrix, systimer, timer groups and their watchdogs | QEMU |
| SPI flash, octal PSRAM, cache, eFuse | QEMU (eFuse from a blank 1 KiB file) |
| UART0 | QEMU (the console, after the patch) |
| GPIO, GDMA, RNG, SHA/AES/RSA | QEMU |
| RMT | not modelled: the LED driver's writes go nowhere and its waits time out (LED setup takes ~3 s) |
| NVS, partitions | real, on the flash image |
| USB Serial/JTAG | not modelled (console patched onto UART0) |
| I2S/PDM | not modelled: the audio controller fails to start and the loop steps on silence, as on a chip whose mic died |
| SAR ADC | not modelled (calibration read patched) |
| Bluetooth, Wi-Fi | not modelled (NimBLE start patched out) |

## Times (the build host, all in parallel)

- vchip builds: 11 s release, 19 s ASan.
- Nine vchip runs: about 1 s each.
- Renode: 59 s. QEMU: 20 s.
- The whole gate: about 60 s, set by Renode.
