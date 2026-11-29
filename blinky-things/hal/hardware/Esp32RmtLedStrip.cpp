#include "Esp32RmtLedStrip.h"

#ifdef BLINKY_PLATFORM_ESP32S3

#include "../../inputs/SerialOut.h"  // BLINKY_SERIAL (#23)
#include <driver/gpio.h>
#include <driver/rmt_encoder.h>
#include <new>

namespace {

// One frame on the wire: the pixel bytes (bytes encoder), then the latch (copy encoder),
// the structure of ESP-IDF's led_strip RMT encoder.
struct WsEncoder {
    rmt_encoder_t base;
    rmt_encoder_handle_t bytes;
    rmt_encoder_handle_t copy;
    int state;                       // 0: pixel bytes, 1: latch
    rmt_symbol_word_t latch;
};

rmt_encode_state_t orState(rmt_encode_state_t a, rmt_encode_state_t b) {
    return static_cast<rmt_encode_state_t>(static_cast<int>(a) | static_cast<int>(b));
}

size_t wsEncode(rmt_encoder_t* enc, rmt_channel_handle_t ch, const void* data, size_t size,
                rmt_encode_state_t* retState) {
    WsEncoder* e = __containerof(enc, WsEncoder, base);
    rmt_encode_state_t session = RMT_ENCODING_RESET;
    rmt_encode_state_t state = RMT_ENCODING_RESET;
    size_t symbols = 0;
    if (e->state == 0) {
        symbols += e->bytes->encode(e->bytes, ch, data, size, &session);
        if (session & RMT_ENCODING_COMPLETE) e->state = 1;
        if (session & RMT_ENCODING_MEM_FULL) {
            *retState = orState(state, RMT_ENCODING_MEM_FULL);
            return symbols;
        }
    }
    if (e->state == 1) {
        symbols += e->copy->encode(e->copy, ch, &e->latch, sizeof(e->latch), &session);
        if (session & RMT_ENCODING_COMPLETE) {
            e->state = 0;
            state = orState(state, RMT_ENCODING_COMPLETE);
        }
        if (session & RMT_ENCODING_MEM_FULL) state = orState(state, RMT_ENCODING_MEM_FULL);
    }
    *retState = state;
    return symbols;
}

esp_err_t wsReset(rmt_encoder_t* enc) {
    WsEncoder* e = __containerof(enc, WsEncoder, base);
    rmt_encoder_reset(e->bytes);
    rmt_encoder_reset(e->copy);
    e->state = 0;
    return ESP_OK;
}

esp_err_t wsDel(rmt_encoder_t* enc) {
    WsEncoder* e = __containerof(enc, WsEncoder, base);
    if (e->bytes) rmt_del_encoder(e->bytes);
    if (e->copy) rmt_del_encoder(e->copy);
    delete e;
    return ESP_OK;
}

// Ticks at 10 MHz (0.1 us).
constexpr uint16_t T0H = 4, T0L = 8, T1H = 8, T1L = 4;
static_assert(T0H + T0L == 12, "a 0 bit is 1.2 us at 10 MHz");
static_assert(T1H + T1L == 12, "a 1 bit is 1.2 us at 10 MHz");

esp_err_t newWsEncoder(uint32_t resolutionHz, uint32_t resetUs, rmt_encoder_handle_t* out) {
    WsEncoder* e = new (std::nothrow) WsEncoder();
    if (!e) return ESP_ERR_NO_MEM;
    e->base.encode = wsEncode;
    e->base.reset = wsReset;
    e->base.del = wsDel;
    rmt_bytes_encoder_config_t bc = {};
    bc.bit0.level0 = 1; bc.bit0.duration0 = T0H; bc.bit0.level1 = 0; bc.bit0.duration1 = T0L;
    bc.bit1.level0 = 1; bc.bit1.duration0 = T1H; bc.bit1.level1 = 0; bc.bit1.duration1 = T1L;
    bc.flags.msb_first = 1;
    esp_err_t err = rmt_new_bytes_encoder(&bc, &e->bytes);
    if (err == ESP_OK) {
        rmt_copy_encoder_config_t cc = {};
        err = rmt_new_copy_encoder(&cc, &e->copy);
    }
    if (err != ESP_OK) {
        wsDel(&e->base);
        return err;
    }
    // The latch: low for resetUs, as two halves (a symbol half holds at most 32767 ticks).
    const uint32_t half = resolutionHz / 1000000UL * resetUs / 2;
    e->latch.level0 = 0;
    e->latch.duration0 = half;
    e->latch.level1 = 0;
    e->latch.duration1 = half;
    *out = &e->base;
    return ESP_OK;
}

}  // namespace

Esp32RmtLedStrip::Esp32RmtLedStrip(uint16_t numPixels, int16_t pin, uint32_t ledType)
    : Base(numPixels, pin, ledType),
      wire_(nullptr), chan_(nullptr), encoder_(nullptr), slot_(-1), dma_(false),
      lock_(portMUX_INITIALIZER_UNLOCKED) {
    if (!colorOrderOk()) return;  // logged; isValid() stays false
    if (pin < 0 || !GPIO_IS_VALID_OUTPUT_GPIO(pin)) {
        BLINKY_SERIAL.print(F("[ERROR] Esp32RmtLedStrip: ledPin "));
        BLINKY_SERIAL.print(pin);
        BLINKY_SERIAL.println(F(" is not an output GPIO (the ESP32-S3 takes GPIO numbers: D0 = GPIO1)"));
        return;
    }
    const uint32_t bytes = (uint32_t)numPixels * 3;
    allocFrames();
    wire_ = allocFrame(bytes);
    if (!isValid()) logOutOfMemory(bytes * 3);
}

Esp32RmtLedStrip::~Esp32RmtLedStrip() {
    if (chan_) {
        dropStaged();
        rmt_tx_wait_all_done(chan_, 100);
        if (slot_ >= 0) unregisterStrip(slot_);
        rmt_disable(chan_);
        rmt_del_channel(chan_);
    }
    if (encoder_) rmt_del_encoder(encoder_);
    freeFrame(wire_);
}

void Esp32RmtLedStrip::begin() {
    if (begun_) return;
    if (!readyToBegin()) return;
    const int8_t slot = firstFreeSlot();
    if (slot < 0) {
        BLINKY_SERIAL.println(F("[ERROR] Esp32RmtLedStrip: no free RMT TX channel"));
        return;
    }
    if (!ensureTxTask()) return;

    rmt_tx_channel_config_t cfg = {};
    cfg.gpio_num = static_cast<gpio_num_t>(pin_);
    cfg.clk_src = RMT_CLK_SRC_DEFAULT;
    cfg.resolution_hz = RMT_RESOLUTION_HZ;
    cfg.trans_queue_depth = 1;   // one frame on the wire; the next waits in staged_
    cfg.mem_block_symbols = 1024;
    cfg.flags.with_dma = 1;
    esp_err_t err = rmt_new_tx_channel(&cfg, &chan_);
    dma_ = (err == ESP_OK);
    if (err != ESP_OK) {
        // The S3 has one DMA-capable RMT TX channel: a second strand takes RMT memory blocks.
        BLINKY_SERIAL.print(F("[INFO] Esp32RmtLedStrip: no RMT DMA channel (err="));
        BLINKY_SERIAL.print(static_cast<int>(err));
        BLINKY_SERIAL.println(F("), using RMT memory"));
        cfg.flags.with_dma = 0;
        cfg.mem_block_symbols = 96;   // two 48-symbol blocks
        err = rmt_new_tx_channel(&cfg, &chan_);
    }
    if (err != ESP_OK) {
        chan_ = nullptr;
        BLINKY_SERIAL.print(F("[ERROR] Esp32RmtLedStrip: RMT TX channel failed (err="));
        BLINKY_SERIAL.print(static_cast<int>(err));
        BLINKY_SERIAL.println(F("); LEDs stay dark"));
        return;
    }
    err = newWsEncoder(RMT_RESOLUTION_HZ, RESET_US, &encoder_);
    rmt_tx_event_callbacks_t cbs = {};
    cbs.on_trans_done = onTransDone;
    if (err == ESP_OK) err = rmt_tx_register_event_callbacks(chan_, &cbs, this);
    if (err == ESP_OK) err = rmt_enable(chan_);
    if (err != ESP_OK) {
        BLINKY_SERIAL.print(F("[ERROR] Esp32RmtLedStrip: RMT setup failed (err="));
        BLINKY_SERIAL.print(static_cast<int>(err));
        BLINKY_SERIAL.println(F("); LEDs stay dark"));
        if (encoder_) { rmt_del_encoder(encoder_); encoder_ = nullptr; }
        rmt_del_channel(chan_);
        chan_ = nullptr;
        return;
    }

    slot_ = slot;
    registerStrip(slot);

    BLINKY_SERIAL.print(F("[INFO] Esp32RmtLedStrip: ready, GPIO"));
    BLINKY_SERIAL.print(pin_);
    BLINKY_SERIAL.print(F(", "));
    BLINKY_SERIAL.print(numPixels_);
    BLINKY_SERIAL.print(F(" LEDs, RMT "));
    BLINKY_SERIAL.println(dma_ ? F("DMA") : F("memory"));
}

int Esp32RmtLedStrip::startWire() {
    rmt_transmit_config_t tc = {};
    tc.loop_count = 0;
    tc.flags.eot_level = 0;
    return static_cast<int>(rmt_transmit(chan_, encoder_, wire_, (uint32_t)numPixels_ * 3, &tc));
}

bool Esp32RmtLedStrip::onTransDone(rmt_channel_handle_t, const rmt_tx_done_event_data_t*, void* ctx) {
    return onWireDoneFromIsr(static_cast<Esp32RmtLedStrip*>(ctx)) == pdTRUE;
}

#endif // BLINKY_PLATFORM_ESP32S3
