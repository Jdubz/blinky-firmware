# Signed OTA on the ESP32-S3

**Status:** implemented 2026-11-28; a signed update proven end to end on the test box 2026-11-29 ("Bench test" below). b247 is the first stable release signed for the S3. The ESP32-S3 takes signed updates the way the nRF52840 fleet does: same manifest, same key, same `ota` commands, over the NUS link or USB serial. References: the nRF52840 path (`blinky-things/ota/`, `docs/WEB_FLASHER.md` "Signed OTA"), and ESP-IDF's [OTA API](https://docs.espressif.com/projects/esp-idf/en/v5.5/esp32s3/api-reference/system/ota.html) and its app rollback.

## What stays the same

- **Manifest.** 152 bytes, `ota/OtaManifest.h`, built and signed only by `tools/ota_manifest.py`. There is a new board id, `BOARD_XIAO_ESP32S3_SENSE = 2`. Board 1 (the nRF52840) is unchanged. `loadAddr` is checked per board (`ota::loadAddrFor`). On the S3 it is `0x10000`: the release's `app_offset`, where `-esp32s3.app.bin` sits in the full image. The image runs from either app slot (the MMU maps it), so this field names the image kind, not the slot it is written to.
- **Key and checks.** Both chips trust the one release key (`ota/OtaKeys.h`, and the bench key in `--ota-bench-key` dev builds). The device verifies the Ed25519 signature before trusting any field. It then checks the board, the load address, that the size is at most one app slot (`0x330000`), and that the build is newer (or the signed emergency-rollback flag is set). It hashes the image with SHA-512 as the image arrives, and once more from flash before it switches.
- **Protocol.** These commands and replies work the same on both chips: `ota status | manifest <hex> | chunk <off> <crc16> <b64> | commit | abort | selftest`. Chunks are at most 512 bytes and arrive in order, a resent chunk is accepted, and `commit` needs 75 s of uptime. `ota status` carries the nRF52840's JSON fields plus `running`, `target`, `image` (the running slot's rollback state) and `rollback` (true once Arduino has asked our hook, so the rollback path is live on this chip). A host speaks one protocol to both chips and picks the `.otam` by the platform that `json info` reports. The encodings are shared (`ota/OtaWire.h`).

## Device side (`hal/esp32s3/EspOtaUpdater.h`)

`SerialConsole` holds an `OtaUpdater` (`ota/OtaUpdater.h`): `QspiOtaStaging` on the nRF52840, `EspOtaUpdater` on the S3.

1. **`ota manifest`.** Verify the manifest, then call `esp_ota_begin(esp_ota_get_next_update_partition(), OTA_WITH_SEQUENTIAL_WRITES)`. This opens the slot that is not running and does no up-front erase. ESP-IDF refuses here while the running image is itself still unconfirmed (`ESP_ERR_OTA_ROLLBACK_INVALID_STATE`).
2. **`ota chunk`.** Check the CRC and offset, call `esp_ota_write`, and update the SHA-512. The stream is written as it lands, as on the nRF52840: no RAM copy of the image. Each 4 KB sector is erased when the stream first reaches it. After the last byte, the SHA-512 must equal the manifest's.
3. **`ota commit`.** Call `esp_ota_end`, which runs ESP-IDF's own image check (header, segments, the appended SHA-256). Then re-read the slot and compare its SHA-512 with the signed one, and call `esp_ota_set_boot_partition`. Reply `OK ota applying`, flush the USB ring and the NUS TX ring, and call `esp_restart()`. If anything fails before the boot partition is set, the running slot is untouched.
4. **Rollback.** The pinned arduino-esp32 bootloader is built with `CONFIG_BOOTLOADER_APP_ROLLBACK_ENABLE`, so a new image boots in the `PENDING_VERIFY` state. Arduino confirms such an image before `setup()` unless the weak `verifyRollbackLater()` returns true. Ours returns true (`hal/esp32s3/EspOtaRollback.cpp`, compiled through `BlinkyImplementations.h`), and `ota status` reports `rollback: true` once it has run. The image is confirmed by `esp_ota_mark_app_valid_cancel_rollback()` from `BootGuard::markStable()` (`BootRegs::confirmApp()`), at the same 60 s mark at which the boot-fail counter clears. Any reset before then (a crash, a watchdog reset, a hang, a power loss) makes the bootloader boot the old slot. The nRF52840's `confirmApp()` is empty: its bootloader installs a staged image only after checking it.
5. **Settings.** NVS (settings, device config, the crash counter) is its own partition, and OTA writes only the app slot. A settings-format change migrates the same way as after a USB flash.
6. **`ota selftest`.** Copy the running app into the other slot through the same writer, let `esp_ota_end` check it, and compare the two slots' SHA-256. It never sets the boot partition. It reports `max_write_us`, the longest single write: the stall that one update chunk causes. This proves the writer on hardware without any key.

## BLE and LEDs

- OTA uses the NUS link (`ble broadcast` stays disabled on the S3). Commands run on the loop task, as every NUS line does. The reply to `commit` now waits, for at most 500 ms, for the NUS TX ring to drain (`NusLink::flushTx`). The ring is otherwise drained only by `update()`, which a restart never reaches. The nRF52840's commit gets the same flush.
- **Flash stalls.** Every ESP-IDF flash write or erase disables the cache and parks the other core. A 512-byte chunk is about two page programs (around 1 ms). Once every 8 chunks, the write also erases a 4 KB sector (tens of milliseconds), which delays a frame. This is the unresolved "Flash writes stall both cores" risk in `docs/NEXTGEN_ESP32S3_PLAN.md`, which applies to NVS saves too. `CONFIG_SPI_FLASH_AUTO_SUSPEND` is not enabled in the pinned arduino-esp32 libraries. Streaming spreads the erase out, instead of the multi-second up-front erase that the nRF52840's `ota manifest` does. `ota selftest`'s `max_write_us` measures it on the bench.

## Release and hosts

- **Release.** `tools/targets/esp32s3.json` has `signed_ota: true`. `firmware_release.py sign` (sign-release.yml, after the bench gate, the same key) signs the S3 app as released and writes `blinky-things-b<N>-esp32s3.otam`. Its sha256 is in `files`, and the manifest's `esp32s3` block names it as `otam`. The image itself is the existing `-esp32s3.app.bin` asset. `verify-signed` checks both halves, and signing fills in a missing S3 half on a release signed before this change.
- **Hosts (blinky_time).** The console's `otaManifest.ts` accepts board 2 for an `esp32s3` device. Its OTA flow picks the S3 pair, and the mirror carries the pair. blinky-server's fleet BLE deploy sends the same commands over NUS to an S3 that has no USB link. On the test box, a dev deploy with an OTA manifest sends them over the S3's USB serial link instead ("Bench test" below).
- **Recovery.** A USB flash (blinky-server's esptool path) rewrites otadata to blank, so the chip boots `ota_0` with the new image whichever slot OTA last used.

## Bench test (bench key)

Proven on the test box's ESP32-S3 on 2026-11-29: a full signed update, b211 to b212, both `-dev-` builds trusting the bench key (`ota/OtaKeys.h`). It runs through blinky_time's dev loop (`scripts/testbox/dev.py`, `docs/DEV_LOOP.md`) from a blinky-firmware checkout on the box, with the box in dev mode:

1. **Image A.** `dev.py build origin/staging --ota-bench-key`, then `dev.py flash <A> --device <S3>` (USB, esptool). `ota status` reports `"key":"bench"`.
2. **Image B.** A local commit that bumps `blinky-things/BUILD_NUMBER`, so the device's newer-build check passes. Never push it: `dev.py` sends it as a bundle. Then `dev.py build HEAD --ota-bench-key`.
3. **Sign B's app.** `dev.py fetch <B> --out DIR`, then `tools/ota_manifest.py sign --esp32s3-app DIR/blinky-things-b<N>-esp32s3.app.bin --build <N> --out-dir DIR --key-file <the bench key>`.
4. **Send it.** `dev.py flash <B> --device <S3> --otam DIR/blinky-things-b<N>-esp32s3.otam`. blinky-server sends the pair over the S3's USB serial link (`SERIAL_OTA`, the same client as the BLE update) and waits for `json info` to report B and `ota status` to report `image: valid`.
5. **Negative.** The same command with a manifest signed by a throwaway key gets `ERR ota bad-signature`, and nothing is installed.
6. **Afterwards.** Flash the normal staging build (`dev.py build origin/staging`, `dev.py flash`), check that `"key":"release"` is back, then run `dev.py mode queue`.

**Results (2026-11-29).**
- The 785,440-byte app took about 17 s over USB serial.
- During the transfer, the render loop dropped from about 640 fps to 137–152 fps. The mean frame went from 1.55 ms to 6.6–7.3 ms, and the longest frame from 2.4–4.9 ms to 44–62 ms. These are the flash stalls above, which the owner accepts for now.
- B confirmed itself at its 60 s mark: `ota status` reported image `valid`, running `app1`. The confirm write showed up as one 41.5 ms frame.

## Not in scope

Flash auto-suspend (frames dropping during an update is accepted for now; investigating it is low on the roadmap, `docs/NEXTGEN_ESP32S3_PLAN.md` risks), and a separate S3 bench gate before signing (the S3's hardware checks are in the staging report that Promote records, but `release_gate.py` and the box's quality suite run on the nRF52840 only).
