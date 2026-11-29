#pragma once
/**
 * EspOtaUpdater — signed OTA on the ESP32-S3 (docs/ESP32S3_OTA.md): the counterpart of
 * ota/QspiOtaStaging.h, with the same commands, replies and manifest (ota/OtaManifest.h,
 * board BOARD_XIAO_ESP32S3_SENSE), so a host speaks one protocol to both chips.
 *
 * The image goes into the OTA app slot that is not running (ESP-IDF esp_ota_* APIs, the
 * default_8MB table's ota_0 / ota_1), streamed as it arrives: no staging copy, no
 * bootloader of ours. The boot partition changes only after every check passes, and the
 * new image starts in ESP-IDF's pending-verify state: if it resets before markStable()
 * confirms it (60 s of uptime; hal/esp32s3/BootHal.h BootRegs::confirmApp), the bootloader
 * boots the old slot again. NVS (settings, device config) is a separate partition and is
 * never touched.
 *
 *   ota manifest <hex>             signed manifest: verify, then esp_ota_begin on the other slot
 *   ota chunk <off> <crc16> <b64>  in-order chunk (<= MAX_CHUNK bytes), hashed and written as
 *                                  it lands (each 4 KB sector erased when the stream reaches it)
 *   ota commit                     esp_ota_end (ESP image check), re-read the slot and check
 *                                  the manifest's SHA-512, set the boot partition, restart
 *   ota status                     one JSON line (same fields as the nRF52840, plus the slots)
 *   ota abort                      drop a partial image (the running slot was never touched)
 *   ota selftest                   copy the running app into the other slot through the same
 *                                  writer and compare hashes (never changes the boot slot)
 * Every reply is one line starting "OK ota" or "ERR ota <reason>". There is no unsigned way
 * in: a web page or any nearby BLE central can reach this console.
 */

#include "../Platform.h"

#ifdef BLINKY_PLATFORM_ESP32S3

#include <Arduino.h>
#include <esp_err.h>
#include <esp_image_format.h>
#include <esp_ota_ops.h>
#include <esp_partition.h>
#include <esp_system.h>
#include <esp_task_wdt.h>
#include "../../comms/BleNus.h"
#include "../../inputs/SerialOut.h"
#include "../../ota/OtaKeys.h"
#include "../../ota/OtaManifest.h"
#include "../../ota/OtaWire.h"
#include "../../types/Version.h"

namespace esp32s3 {
// hal/esp32s3/EspOtaRollback.cpp: set when Arduino asked whether to leave a new image
// unconfirmed (its rollback path is on, and our override is linked).
extern bool rollbackDeferred;
}  // namespace esp32s3

class EspOtaUpdater {
public:
    static constexpr uint32_t MAX_CHUNK = 512;
    // CLAUDE.md 60-second rule, as on the nRF52840: markStable() fires at 60 s of uptime;
    // a restart before that counts as a failed boot (and, on an image not yet confirmed,
    // rolls it back).
    static constexpr uint32_t MIN_UPTIME_FOR_APPLY_MS = 75000;
    // SerialConsole's reply when begin() fails: "ERR ota <initError()>".
    static const __FlashStringHelper* initError() { return F("no-ota-partition"); }

    enum class State : uint8_t { IDLE, RECEIVING, COMPLETE };

    /** The slot updates go to: the OTA app partition that is not running. */
    bool begin() {
        target_ = esp_ota_get_next_update_partition(nullptr);
        return target_ != nullptr;
    }

    bool isReady() const { return target_ != nullptr; }

    /** `ota manifest <hex>`: verify, then open the other slot for a streamed write. */
    bool beginSigned(const char* hex, Print& out) {
        reset();
        uint8_t raw[ota::MANIFEST_LEN];
        if (!ota::hexDecode(hex, strlen(hex), raw, sizeof(raw))) {
            out.println(F("ERR ota bad-length"));
            return false;
        }
        ota::Manifest m;
        ota::Verdict v = ota::parseAndVerify(raw, sizeof(raw), ota::TRUSTED_PUBKEY,
                                             ota::BOARD_XIAO_ESP32S3_SENSE, FIRMWARE_BUILD,
                                             target_->size, m);
        if (v != ota::Verdict::OK) {
            out.print(F("ERR ota "));
            out.print(ota::verdictName(v));
            out.print(F(" current="));
            out.println((uint32_t)FIRMWARE_BUILD);
            return false;
        }
        // OTA_WITH_SEQUENTIAL_WRITES: no up-front erase of the 3.2 MB slot; esp_ota_write
        // erases each sector as the stream first reaches it. Refused while the running image
        // is itself still unconfirmed (ESP_ERR_OTA_ROLLBACK_INVALID_STATE): wait for 60 s.
        esp_err_t err = esp_ota_begin(target_, OTA_WITH_SEQUENTIAL_WRITES, &handle_);
        if (err != ESP_OK) {
            printEspError(out, "begin", err);
            return false;
        }
        open_ = true;
        manifest_ = m;
        crypto_sha512_init(&sha_);
        next_ = 0;
        state_ = State::RECEIVING;
        out.print(F("OK ota ready build="));
        out.print(m.build);
        out.print(F(" size="));
        out.print(m.size);
        out.print(F(" chunk="));
        out.println(MAX_CHUNK);
        return true;
    }

    /** `ota chunk <offset> <crc16hex> <base64>`: write one in-order chunk. */
    bool writeChunkSigned(uint32_t offset, uint16_t crc, const char* b64, Print& out) {
        if (state_ != State::RECEIVING) {
            out.println(F("ERR ota not-receiving"));
            return false;
        }
        uint8_t buf[MAX_CHUNK];
        int len = ota::base64Decode(b64, strlen(b64), buf, MAX_CHUNK);
        if (len <= 0) {
            out.println(F("ERR ota bad-chunk"));
            return false;
        }
        // A truncated or corrupted line (e.g. a BLE write cut at the MTU) fails here; the
        // host resends with a smaller write size.
        if (ota::crc16(buf, (uint32_t)len) != crc) {
            out.println(F("ERR ota chunk-crc"));
            return false;
        }
        if (offset < next_ && offset + (uint32_t)len <= next_) {
            printNext(out);  // resend of a chunk whose OK was lost: already written
            return true;
        }
        if (offset != next_) {
            out.print(F("ERR ota offset expected="));
            out.println(next_);
            return false;
        }
        uint32_t chunkEnd = offset + (uint32_t)len;
        if (chunkEnd > manifest_.size) {
            out.println(F("ERR ota overflow"));
            return false;
        }
        esp_err_t err = esp_ota_write(handle_, buf, (size_t)len);
        if (err != ESP_OK) {
            reset();
            printEspError(out, "write", err);
            return false;
        }
        crypto_sha512_update(&sha_, buf, (size_t)len);
        next_ = chunkEnd;
        if (next_ < manifest_.size) {
            printNext(out);
            return true;
        }
        uint8_t digest[64];
        crypto_sha512_final(&sha_, digest);
        if (memcmp(digest, manifest_.sha512, sizeof(digest)) != 0) {
            reset();
            out.println(F("ERR ota hash-mismatch"));
            return false;
        }
        state_ = State::COMPLETE;
        out.print(F("OK ota complete size="));
        out.println(next_);
        return true;
    }

    /**
     * `ota commit`: close the write (esp_ota_end checks the ESP image: header, segments,
     * its appended SHA-256), re-read the slot and check the signed SHA-512 (catches a write
     * that silently failed), switch the boot partition and restart. `nus`: the BLE link the
     * reply must leave on before the restart (null over USB only).
     */
    bool commitSigned(Print& out, BleNus* nus) {
        if (state_ != State::COMPLETE) {
            out.println(F("ERR ota not-complete"));
            return false;
        }
        if (millis() < MIN_UPTIME_FOR_APPLY_MS) {
            out.print(F("ERR ota too-soon wait_ms="));
            out.println(MIN_UPTIME_FOR_APPLY_MS - millis());
            return false;
        }
        esp_err_t err = esp_ota_end(handle_);
        open_ = false;  // esp_ota_end frees the handle, pass or fail
        if (err != ESP_OK) {
            reset();
            printEspError(out, "image-invalid", err);
            return false;
        }
        if (!partitionSha512Matches(target_, manifest_.size, manifest_.sha512)) {
            reset();
            out.println(F("ERR ota readback-mismatch"));
            return false;
        }
        err = esp_ota_set_boot_partition(target_);
        if (err != ESP_OK) {
            reset();
            printEspError(out, "set-boot", err);
            return false;
        }
        out.print(F("OK ota applying build="));
        out.println(manifest_.build);
        BLINKY_SERIAL.flush();             // the reply out of SerialOut's ring (#23)
        if (nus) nus->flushTx(500);         // and out of the NUS TX ring, which only update() drains
        delay(100);                         // let it leave over USB / BLE before the restart
        esp_restart();
        return true;  // not reached
    }

    /** `ota status`: one JSON line for hosts. The nRF52840's fields, then the slots. */
    void printStatusJson(Print& out, uint16_t bleMtu) {
        out.print(F("{\"ota\":{\"proto\":1,\"state\":\""));
        if (state_ == State::IDLE) out.print(F("idle"));
        else if (state_ == State::RECEIVING) out.print(F("receiving"));
        else out.print(F("complete"));
        out.print(F("\",\"next\":"));
        out.print(next_);
        out.print(F(",\"size\":"));
        out.print(state_ == State::IDLE ? 0 : manifest_.size);
        out.print(F(",\"build\":"));
        out.print(state_ == State::IDLE ? 0 : manifest_.build);
        out.print(F(",\"current\":"));
        out.print((uint32_t)FIRMWARE_BUILD);
        out.print(F(",\"key\":\""));
        out.print(ota::TRUSTED_KEY_NAME);
        out.print(F("\",\"maxChunk\":"));
        out.print(MAX_CHUNK);
        out.print(F(",\"mtu\":"));
        out.print(bleMtu);
        const esp_partition_t* running = esp_ota_get_running_partition();
        out.print(F(",\"running\":\""));
        out.print(running ? running->label : "?");
        out.print(F("\",\"target\":\""));
        out.print(target_ ? target_->label : "?");
        out.print(F("\",\"image\":\""));
        out.print(imageStateName(running));
        out.print(F("\",\"rollback\":"));
        out.print(esp32s3::rollbackDeferred ? F("true") : F("false"));
        out.println(F("}}"));
    }

    /** `ota abort`: drop a partial image; the running slot was never touched. */
    bool abort(Print& out) {
        reset();
        out.println(F("OK ota aborted"));
        return true;
    }

    /**
     * `ota selftest`: copy the running app image into the other slot through esp_ota_write
     * (the update path's writer, sector erase included), let esp_ota_end check it, and
     * compare the two slots' SHA-256. Never sets the boot partition. Blocks the loop for the
     * copy (seconds), like the nRF52840's QSPI self-test.
     */
    bool selfTest(Print& out) {
        reset();
        const esp_partition_t* running = esp_ota_get_running_partition();
        if (!running) {
            out.println(F("ERR ota no-running-partition"));
            return false;
        }
        esp_partition_pos_t pos = {running->address, running->size};
        esp_image_metadata_t md = {};
        if (esp_image_verify(ESP_IMAGE_VERIFY_SILENT, &pos, &md) != ESP_OK || md.image_len == 0) {
            out.println(F("ERR ota running-image-unreadable"));
            return false;
        }
        esp_ota_handle_t h = 0;
        esp_err_t err = esp_ota_begin(target_, OTA_WITH_SEQUENTIAL_WRITES, &h);
        if (err != ESP_OK) {
            printEspError(out, "begin", err);
            return false;
        }
        const uint32_t t0 = millis();
        uint32_t maxWriteUs = 0;
        uint8_t buf[1024];
        for (uint32_t off = 0; off < md.image_len;) {
            esp_task_wdt_reset();
            uint32_t n = md.image_len - off < sizeof(buf) ? md.image_len - off : sizeof(buf);
            err = esp_partition_read(running, off, buf, n);
            uint32_t w0 = micros();
            if (err == ESP_OK) err = esp_ota_write(h, buf, n);
            uint32_t dt = micros() - w0;
            if (dt > maxWriteUs) maxWriteUs = dt;
            if (err != ESP_OK) {
                esp_ota_abort(h);
                printEspError(out, "selftest-copy", err);
                return false;
            }
            off += n;
        }
        err = esp_ota_end(h);
        if (err != ESP_OK) {
            printEspError(out, "image-invalid", err);
            return false;
        }
        uint8_t a[32], b[32];
        if (esp_partition_get_sha256(running, a) != ESP_OK ||
            esp_partition_get_sha256(target_, b) != ESP_OK || memcmp(a, b, sizeof(a)) != 0) {
            out.println(F("ERR ota selftest-mismatch"));
            return false;
        }
        // The longest single esp_ota_write (a sector erase and its page programs): how long a
        // chunk of a real update holds the loop, with the flash cache off on both cores.
        out.print(F("OK ota selftest "));
        out.print(running->label);
        out.print(F("->"));
        out.print(target_->label);
        out.print(F(" size="));
        out.print(md.image_len);
        out.print(F(" ms="));
        out.print(millis() - t0);
        out.print(F(" max_write_us="));
        out.println(maxWriteUs);
        return true;
    }

private:
    const esp_partition_t* target_ = nullptr;
    esp_ota_handle_t handle_ = 0;
    bool open_ = false;
    State state_ = State::IDLE;
    ota::Manifest manifest_;
    crypto_sha512_ctx sha_;
    uint32_t next_ = 0;

    void reset() {
        if (open_) {
            esp_ota_abort(handle_);
            open_ = false;
        }
        state_ = State::IDLE;
        next_ = 0;
    }

    void printNext(Print& out) {
        out.print(F("OK ota next="));
        out.println(next_);
    }

    static void printEspError(Print& out, const char* what, esp_err_t err) {
        out.print(F("ERR ota "));
        out.print(what);
        out.print(' ');
        out.println(esp_err_to_name(err));
    }

    static bool partitionSha512Matches(const esp_partition_t* p, uint32_t size, const uint8_t want[64]) {
        crypto_sha512_ctx sha;
        crypto_sha512_init(&sha);
        uint8_t buf[1024];
        for (uint32_t done = 0; done < size;) {
            esp_task_wdt_reset();
            uint32_t n = size - done < sizeof(buf) ? size - done : sizeof(buf);
            if (esp_partition_read(p, done, buf, n) != ESP_OK) return false;
            crypto_sha512_update(&sha, buf, n);
            done += n;
        }
        uint8_t digest[64];
        crypto_sha512_final(&sha, digest);
        return memcmp(digest, want, sizeof(digest)) == 0;
    }

    static const char* imageStateName(const esp_partition_t* p) {
        esp_ota_img_states_t st;
        if (!p || esp_ota_get_state_partition(p, &st) != ESP_OK) return "undefined";
        switch (st) {
            case ESP_OTA_IMG_NEW:            return "new";
            case ESP_OTA_IMG_PENDING_VERIFY: return "pending-verify";
            case ESP_OTA_IMG_VALID:          return "valid";
            case ESP_OTA_IMG_INVALID:        return "invalid";
            case ESP_OTA_IMG_ABORTED:        return "aborted";
            default:                         return "undefined";
        }
    }
};

#endif  // BLINKY_PLATFORM_ESP32S3
