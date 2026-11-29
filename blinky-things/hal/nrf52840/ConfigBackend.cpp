#include "ConfigBackend.h"

#ifdef BLINKY_PLATFORM_NRF52840

#include <Adafruit_LittleFS.h>
#include <InternalFileSystem.h>
#include "../../config/ConfigStorage.h"
#include "../../config/SettingsJournal.h"
#include "../../config/NrfJournalFlash.h"
#include "../../inputs/SerialConsole.h"
#include "../../types/Version.h"

namespace nrf52840 {

namespace {
using namespace Adafruit_LittleFS_Namespace;
// CRITICAL: Use pointer to avoid Static Initialization Order Fiasco (SIOF)
// Static File object constructor could crash before main() if InternalFS not ready
File* configFile = nullptr;
bool flashOk = false;
const char* CONFIG_FILENAME = "/config.bin";
// Flash-freshness marker (OPEN_ISSUES §3.4 / [[project-stale-flash-state-after-upgrade]]).
// Records the FIRMWARE_BUILD value that last successfully booted on this
// device. A mismatch on boot signals "first boot of a new build" and
// triggers a LittleFS reformat-and-restore — clearing accumulated journal-
// region cruft from older builds before the firmware tries to USE that
// flash. Self-contained byte layout (uint32 LE) — no version/magic; the
// presence of the file is the marker, and a corrupted/short read falls
// through to "missing" → triggers the same reformat path.
const char* FW_BUILD_MARKER_FILE = "/.fw_build";
// Settings journal (#49): run-time saves only write flash; erases happen at
// boot. /config.bin stays as a copy, refreshed at boot, for older firmware
// and as the fallback. Pointers, created in begin() (SIOF, as configFile).
NrfJournalFlash* journalFlash = nullptr;
static_assert(sizeof(ConfigStorage::ConfigData) <= SettingsJournal::MAX_STATE,
              "ConfigData must fit the settings journal's state buffer");
SettingsJournal* journal = nullptr;
// /config.bin as read at boot: bytes and CRC (0 bytes: missing/unreadable).
uint32_t bootFileLen = 0;
uint32_t bootFileCrc = 0;
// Where this boot's settings came from, and the journal's erases at boot.
const char* bootSource = "defaults";
uint32_t bootErases = 0;
bool bootFileRewritten = false;  // /config.bin was behind the journal at boot

// Read the firmware-freshness marker. Returns true if the marker file
// exists and contains a complete uint32_t; sets *outBuild on success.
// A missing/short/unreadable marker is "first boot ever" semantically,
// which triggers the same reformat path as a build-number mismatch.
bool readFwBuildMarker(uint32_t* outBuild) {
    File f(InternalFS);
    if (!f.open(FW_BUILD_MARKER_FILE, FILE_O_READ)) return false;
    uint32_t value = 0;
    size_t n = f.read(reinterpret_cast<uint8_t*>(&value), sizeof(value));
    f.close();
    if (n != sizeof(value)) return false;
    *outBuild = value;
    return true;
}

// Write the firmware-freshness marker atomically: write a temp file
// first, then rename to the canonical path. If anything fails before
// the rename, the old marker (if any) is preserved — so a transient
// LittleFS open/write failure does not cause a spurious reformat on
// the next boot. PR #146 review item (claude bot).
//
// MUST still be the LAST step of the format-and-restore sequence —
// the rename effectively commits the freshness state. If a power-cut
// interrupts before the rename completes, the next boot finds the
// marker still missing (or stale) and retries the format, which is
// idempotent against the just-saved /config.bin.
bool writeFwBuildMarker(uint32_t build) {
    static const char* FW_BUILD_MARKER_TMP = "/.fw_build.tmp";
    // Clean up any leftover temp from a previously-interrupted attempt.
    // Safe: the canonical marker is what callers read; the temp only
    // matters during this function.
    InternalFS.remove(FW_BUILD_MARKER_TMP);
    File f(InternalFS);
    if (!f.open(FW_BUILD_MARKER_TMP, FILE_O_WRITE)) return false;
    size_t n = f.write(reinterpret_cast<const uint8_t*>(&build), sizeof(build));
    f.close();
    if (n != sizeof(build)) {
        InternalFS.remove(FW_BUILD_MARKER_TMP);
        return false;
    }
    // ``rename`` overwrites the destination if it exists; the
    // pre-existing marker (if any) is replaced atomically with the
    // new content. Adafruit_LittleFS::rename returns true on success.
    if (!InternalFS.rename(FW_BUILD_MARKER_TMP, FW_BUILD_MARKER_FILE)) {
        InternalFS.remove(FW_BUILD_MARKER_TMP);
        return false;
    }
    return true;
}

// The /config.bin write (LittleFS through the core's page cache: each
// changed 4 kB page is erased and rewritten, halting the CPU ~85 ms per
// erase). Callers hold ConfigStore's write lock.
bool writeConfigFile(const uint8_t* d, size_t n) {
    if (InternalFS.exists(CONFIG_FILENAME) && !InternalFS.remove(CONFIG_FILENAME)) {
        SerialConsole::logError(F("Failed to remove old config file"));
        return false;
    }
    configFile->open(CONFIG_FILENAME, FILE_O_WRITE);
    if (!(*configFile)) {
        SerialConsole::logError(F("Failed to open config file"));
        return false;
    }
    const uint32_t bytesWritten = configFile->write(d, n);
    configFile->close();
    if (bytesWritten != n) {
        SerialConsole::logError(F("Config write failed"));
        return false;
    }
    SerialConsole::logDebug(F("Config saved to /config.bin"));
    return true;
}
}  // namespace

void ConfigBackend::begin() {
    // Initialize InternalFS (should already be initialized by core)
    InternalFS.begin();

    // CRITICAL: Initialize File pointer AFTER InternalFS is ready (prevents SIOF)
    if (configFile == nullptr) {
        configFile = new File(InternalFS);
    }
    flashOk = true;

    if (SerialConsole::getGlobalLogLevel() >= LogLevel::DEBUG) {
        BLINKY_SERIAL.print(F("[DEBUG] ConfigData: ")); BLINKY_SERIAL.print(sizeof(ConfigStorage::ConfigData));
        BLINKY_SERIAL.print(F("B (MicParams: ")); BLINKY_SERIAL.print(sizeof(ConfigStorage::StoredMicParams));
        BLINKY_SERIAL.println(F("B)"));
    }

    // ── Flash-freshness check (OPEN_ISSUES §3.4) ───────────────────────
    // Fresh chips upgraded across many firmware builds were crashing on
    // first configured boot due to accumulated LittleFS journal-region
    // cruft from older builds — the residual "non-app flash regions"
    // captured in [[project-stale-flash-state-after-upgrade]]. The
    // mitigation: on first boot of a new FIRMWARE_BUILD, snapshot the
    // existing /config.bin, reformat LittleFS to clear ALL accumulated
    // state, then re-write /config.bin so the operator-visible config
    // survives. Marker file is written LAST so a power-cut leaves the
    // next boot still in "fresh firmware" mode, retrying the reformat
    // (idempotent against the saved config).
    {
        uint32_t recordedBuild = 0;
        bool haveMarker = readFwBuildMarker(&recordedBuild);
        if (!haveMarker || recordedBuild != FIRMWARE_BUILD) {
            BLINKY_SERIAL.print(F("[FRESH-BUILD] firmware build "));
            BLINKY_SERIAL.print(FIRMWARE_BUILD);
            BLINKY_SERIAL.print(F(" first boot (prev marker="));
            if (haveMarker) BLINKY_SERIAL.print(recordedBuild); else BLINKY_SERIAL.print(F("none"));
            BLINKY_SERIAL.println(F(") — reformatting LittleFS"));

            // 1. Snapshot the current /config.bin (if any) so we can
            //    restore device identity after the format. We read into
            //    a local ConfigData rather than into data_ because data_
            //    will be (re-)populated by loadFromFlash below if the
            //    restore path succeeds, OR by loadDefaults if it doesn't.
            //
            //    Snapshot validity bar mirrors ``loadFromFlash``: the
            //    file must contain at least the header (magic + the two
            //    version bytes) plus the entire StoredDeviceConfig — a
            //    shorter read means the device-identity bytes are
            //    incomplete and writing them back would corrupt
            //    /config.bin with zero-filled trailers. PR #146 review
            //    item (Copilot). Settings-section bytes past the
            //    device-config block are allowed to be short (matching
            //    ``loadFromFlash``'s tolerance of struct growth across
            //    SETTINGS_VERSION bumps — those trailing bytes just
            //    reset to defaults).
            constexpr size_t MIN_SNAPSHOT_BYTES =
                sizeof(uint16_t) +              // magic
                sizeof(uint8_t) +               // deviceVersion
                sizeof(uint8_t) +               // settingsVersion
                sizeof(ConfigStorage::StoredDeviceConfig);
            ConfigStorage::ConfigData snapshot;
            memset(&snapshot, 0, sizeof(snapshot));
            bool haveSnapshot = false;
            size_t snapshotBytes = 0;
            if (InternalFS.exists(CONFIG_FILENAME)) {
                configFile->open(CONFIG_FILENAME, FILE_O_READ);
                if (*configFile) {
                    size_t bytesRead = configFile->read(
                        reinterpret_cast<uint8_t*>(&snapshot), sizeof(snapshot));
                    configFile->close();
                    if (bytesRead >= MIN_SNAPSHOT_BYTES && snapshot.magic == ConfigStorage::MAGIC_NUMBER) {
                        haveSnapshot = true;
                        snapshotBytes = bytesRead;
                    }
                }
            }

            // 2. Reformat. LittleFS's format() unmounts → lfs_format →
            //    remounts; on failure the FS is left in an undefined state
            //    but the next reboot retries (marker unwritten).
            bool formatOk = InternalFS.format();
            if (!formatOk) {
                BLINKY_SERIAL.println(F("[FRESH-BUILD] InternalFS.format() FAILED — proceeding without reformat"));
            } else {
                BLINKY_SERIAL.println(F("[FRESH-BUILD] LittleFS reformatted"));
            }

            // Refresh configFile pointer's mount association after
            // format. Adafruit_LittleFS::format remounts internally,
            // but the cached File pointer may have stale handles —
            // delete + recreate to be safe. Done UNCONDITIONALLY (not
            // only in the haveSnapshot branch) because subsequent
            // operations — including ``loadFromFlash`` below and any
            // ``saveToFlash`` from the calling sketch — also use the
            // configFile pointer. PR #146 review item (Copilot).
            delete configFile;
            configFile = new File(InternalFS);

            // 3. Restore /config.bin from snapshot if we have it. Even on
            //    format failure we still re-write the snapshot — the
            //    existing /config.bin may have been erased mid-format.
            //    Skip if no usable snapshot existed (fresh chip with no
            //    prior config: nothing to restore, the loadDefaults
            //    path below will handle it).
            if (haveSnapshot) {
                configFile->open(CONFIG_FILENAME, FILE_O_WRITE);
                if (*configFile) {
                    size_t wrote = configFile->write(
                        reinterpret_cast<const uint8_t*>(&snapshot), snapshotBytes);
                    configFile->close();
                    // The exact bytes read: the same file (its CRC is how the
                    // settings journal knows /config.bin is still its copy).
                    if (wrote == snapshotBytes) {
                        BLINKY_SERIAL.println(F("[FRESH-BUILD] /config.bin restored from snapshot"));
                    } else {
                        BLINKY_SERIAL.println(F("[FRESH-BUILD] /config.bin restore short-write; device will boot to safe mode"));
                    }
                } else {
                    BLINKY_SERIAL.println(F("[FRESH-BUILD] /config.bin restore open failed; device will boot to safe mode"));
                }
            }

            // 4. Write the freshness marker LAST. Until this lands, the
            //    next boot still sees stale-or-missing marker and runs
            //    the same path — idempotent against the just-restored
            //    /config.bin, so we never lose state if interrupted
            //    between steps 1-3 and now.
            if (writeFwBuildMarker(FIRMWARE_BUILD)) {
                BLINKY_SERIAL.println(F("[FRESH-BUILD] marker updated; fresh-build path complete"));
            } else {
                BLINKY_SERIAL.println(F("[FRESH-BUILD] marker write FAILED — next boot will repeat the fresh-build path"));
            }
        }
    }

    // Settings journal (#49). Mounted before load(), which picks the journal
    // or /config.bin; prepared after, while nothing renders yet.
    if (NrfJournalFlash::usable()) {
        journalFlash = new NrfJournalFlash();
        journal = new SettingsJournal(*journalFlash);
        journal->mount();
    }
}

bool ConfigBackend::ready() { return flashOk && configFile != nullptr; }

size_t ConfigBackend::load(uint8_t* buf, size_t n) {
    if (!ready()) return 0;
    uint32_t bytesRead = 0;

    // /config.bin: read however many bytes are stored (may be less than
    // sizeof(ConfigData) when the struct grew due to a settings version bump).
    bootFileLen = 0;
    bootFileCrc = 0;
    configFile->open(CONFIG_FILENAME, FILE_O_READ);
    if (*configFile) {
        bytesRead = configFile->read(buf, n);
        configFile->close();
        bootFileLen = bytesRead;
        bootFileCrc = SettingsJournal::crc32(0, buf, bytesRead);
        bootSource = "config.bin";
    }

    // The journal (#49) holds every save since the last boot; /config.bin
    // was refreshed from it at that boot, and the journal recorded that
    // copy's CRC (SYNC). A /config.bin that no longer has that CRC was
    // written by something else since (an older firmware, after a
    // downgrade), so it is newer than the journal and wins.
    if (journal != nullptr && journal->hasState()) {
        const bool fileChanged = bootFileLen > 0 && journal->hasSync() && journal->syncValue() != bootFileCrc;
        if (fileChanged) {
            SerialConsole::logWarn(F("/config.bin changed outside the settings journal (older firmware ran?): loading it"));
        } else {
            memset(buf, 0, n);
            const uint16_t len = journal->stateLen() < n ? journal->stateLen() : static_cast<uint16_t>(n);
            memcpy(buf, journal->state(), len);
            bytesRead = len;
            SerialConsole::logDebug(F("Config loaded from the settings journal"));
            bootSource = "journal";
        }
    }
    return bytesRead;
}

void ConfigBackend::reportLoaded(const char* deviceName, bool deviceValid) {
    (void)deviceName;
    (void)deviceValid;
    SerialConsole::logDebug(F("Config loaded from flash"));
}

void ConfigBackend::reportDefaults() { bootSource = "defaults"; }

bool ConfigBackend::prepare(const uint8_t* d, size_t n) {
    if (journal == nullptr) return false;
    // Boot, before the loop renders: the only time the journal erases.
    // The loaded record (from the journal or /config.bin, or defaults)
    // becomes its state, its current page keeps room and the other pages
    // are erased, so this session's saves only write.
    if (!journal->prepare(d, static_cast<uint16_t>(n))) {
        SerialConsole::logError(F("[FALLBACK] settings journal could not be prepared: saves use /config.bin (stall the loop, #49)"));
        journal = nullptr;
        return false;
    }
    const uint32_t crc = SettingsJournal::crc32(0, d, n);
    // Keep /config.bin a copy of the journal's state (for older firmware,
    // and the fallback) and record the copy's CRC in the journal (SYNC),
    // which is how the next boot tells whether someone else wrote it.
    bool fileOk = bootFileLen == n && bootFileCrc == crc;
    if (!fileOk) fileOk = bootFileRewritten = writeConfigFile(d, n);
    if (fileOk && journal->appendSync(crc, /*allowErase=*/true) == SettingsJournal::Result::FAILED) {
        SerialConsole::logError(F("settings journal: SYNC record not written"));
    }
    bootErases = journal->eraseCount();
    printStatus(Serial);
    return true;
}

bool ConfigBackend::write(const uint8_t* d, size_t n) {
    if (journal != nullptr) {
        // Writes only, in short chunks: no page erase while the loop runs (#49).
        const SettingsJournal::Result r = journal->append(d, static_cast<uint16_t>(n), /*allowErase=*/true);
        if (r == SettingsJournal::Result::WRITTEN || r == SettingsJournal::Result::UNCHANGED) {
            SerialConsole::logDebug(F("Config saved to the settings journal"));
            return true;
        }
        if (r == SettingsJournal::Result::WRITTEN_AFTER_ERASE) {
            // Every journal page was used this session (hundreds of saves):
            // a page had to be erased, halting the CPU up to 85 ms. The next
            // boot compacts the journal.
            SerialConsole::logWarn(F("Settings journal full: erased a page (one frame stalled, #49); a reboot compacts it"));
            return true;
        }
        // Off for the rest of the session: /config.bin is now newer than
        // the journal (the next boot sees its CRC changed and loads it),
        // and every later save must go there too.
        SerialConsole::logError(F("[FALLBACK] settings journal write failed: saves use /config.bin until reboot (stall the loop, #49)"));
        journal = nullptr;
    }
    return writeConfigFile(d, n);
}

void ConfigBackend::beforeReset() {
    // A reset follows (reboot, bootloader, ota commit): bring /config.bin
    // up to the journal's state, so a firmware that predates the journal,
    // flashed next, reads this session's saves too. The stall is harmless:
    // the loop is about to stop. Under ConfigStore's write lock: a failed
    // write clears the journal pointer (write()).
    if (journal != nullptr && journal->hasState()) {
        const uint32_t crc = SettingsJournal::crc32(0, journal->state(), journal->stateLen());
        if (!(journal->hasSync() && journal->syncValue() == crc) &&
            writeConfigFile(journal->state(), journal->stateLen()) &&
            journal->appendSync(crc, /*allowErase=*/true) == SettingsJournal::Result::FAILED) {
            SerialConsole::logError(F("settings journal: SYNC record not written"));
        }
    }
}

int ConfigBackend::readCopy(int i, uint8_t* buf, size_t n) {
    memset(buf, 0, n);
    if (i == 0) {
        if (journal == nullptr) return -1;
        // Re-scan the journal from flash: what the next boot will load.
        if (!journal->mount()) return 0;
        const size_t len = journal->stateLen() < n ? journal->stateLen() : n;
        memcpy(buf, journal->state(), len);
        return static_cast<int>(len);
    }
    if (!ready()) return 0;
    configFile->open(CONFIG_FILENAME, FILE_O_READ);
    if (!(*configFile)) return 0;
    const uint32_t got = configFile->read(buf, n);
    configFile->close();
    return static_cast<int>(got);
}

void ConfigBackend::printStatus(Print& out) {
    // One read of the pointer: the writer task clears it after a failed
    // write (write()), and this runs on the console's task, which can block
    // in a print below while the writer runs. The object itself is never freed.
    SettingsJournal* const j = journal;
    if (j == nullptr) {
        out.println(F("storage: /config.bin (settings journal off: saves erase flash and stall the loop, #49)"));
        return;
    }
    out.print(F("storage: journal page "));
    out.print(j->currentPage());
    out.print(F(", "));
    out.print(j->freeBytes());
    out.print(F(" B free, erases "));
    out.print(bootErases);
    out.print(F(" at boot / "));
    out.print(j->eraseCount() - bootErases);
    out.print(F(" since, flash ops "));
    out.print(NrfJournalFlash::ops());
    out.print(F(" (retried "));
    out.print(NrfJournalFlash::retries());
    out.print(F("), loaded from "));
    out.print(bootSource);
    out.print(F(", config.bin copy "));
    out.print(j->hasSync() ? F("synced") : F("not synced"));
    out.println(bootFileRewritten ? F(" (rewritten at boot)") : F(" (current at boot)"));
}

}  // namespace nrf52840

#endif  // BLINKY_PLATFORM_NRF52840
