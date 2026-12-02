#pragma once
/**
 * Uf2BootloaderOverride.h - Enter the UF2 bootloader on a 1200-baud touch
 *
 * Overrides TinyUSB's weak tud_cdc_line_state_cb. On a DTR drop at 1200 baud it asks the
 * bootloader for UF2 mode and resets, through the one implementation of that request,
 * BootRegs::enterUf2() (hal/nrf52840/BootHal.h): our bootloader's RAM magic at
 * 0x20007F7C, plus GPREGRET 0x57 for stock bootloaders, set through the SoftDevice API.
 *
 * Runs in TinyUSB's device task (thread mode), where SoftDevice calls are allowed.
 */
#include "Platform.h"
#ifdef BLINKY_PLATFORM_NRF52840
#include <Arduino.h>
#include <class/cdc/cdc_device.h>
#include "nrf52840/BootHal.h"

extern "C" {
void tud_cdc_line_state_cb(uint8_t instance, bool dtr, bool rts) {
    (void)rts;
    if (!dtr && instance == 0) {
        cdc_line_coding_t coding;
        tud_cdc_get_line_coding(&coding);
        if (coding.bit_rate == 1200) {
            nrf52840::BootRegs::enterUf2();  // never returns
        }
    }
}
}  // extern "C"
#endif  // BLINKY_PLATFORM_NRF52840
