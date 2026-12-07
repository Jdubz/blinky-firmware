#pragma once

/**
 * The ESP32-S3 Arduino and FreeRTOS surface that inputs/SerialOut.cpp uses, for
 * tests/unit/test_serial_out.cpp only (first on its include path, ahead of the real core).
 *
 * One thread, fake time: the test plays the scheduler. A blocking call (a writer waiting for
 * ring room, the drain sleeping, flush()'s delays) advances the fake clock, and a writer's
 * wait runs the drain meanwhile, as the drain task would. HWCDC is a 256-byte ring that the
 * fake host empties as time passes while it reads; HWCDC::isConnected() is a scripted flag,
 * independent of whether the host reads (on the chip a false reading doesn't stop the ISR).
 * The functions are defined in the test.
 */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define F(s) s

typedef int BaseType_t;
typedef unsigned UBaseType_t;
typedef uint32_t TickType_t;
typedef void* TaskHandle_t;
typedef void* SemaphoreHandle_t;
typedef void (*TaskFunction_t)(void*);

#define pdTRUE 1
#define pdFALSE 0
#define pdPASS 1
#define portMAX_DELAY 0xffffffffu
#define tskIDLE_PRIORITY 0
#define tskNO_AFFINITY 0x7fffffff
#define pdMS_TO_TICKS(ms) static_cast<TickType_t>(ms)  // 1 kHz tick, as arduino-esp32
#define taskSCHEDULER_RUNNING 2

typedef int portMUX_TYPE;
#define portMUX_INITIALIZER_UNLOCKED 0
#define portENTER_CRITICAL(m) ((void)(m))
#define portEXIT_CRITICAL(m) ((void)(m))

uint32_t millis();
SemaphoreHandle_t xSemaphoreCreateMutex();
SemaphoreHandle_t xSemaphoreCreateBinary();
BaseType_t xSemaphoreTake(SemaphoreHandle_t s, TickType_t ticks);
BaseType_t xSemaphoreGive(SemaphoreHandle_t s);
void xTaskNotifyGive(TaskHandle_t t);
uint32_t ulTaskNotifyTake(BaseType_t clear, TickType_t ticks);
void vTaskDelay(TickType_t ticks);
BaseType_t xTaskGetSchedulerState();
bool xPortInIsrContext();
BaseType_t xPortGetCoreID();
BaseType_t xTaskCreatePinnedToCore(TaskFunction_t entry, const char* name, uint32_t stack, void* arg,
                                   UBaseType_t prio, TaskHandle_t* out, BaseType_t core);

class Print {
public:
    virtual ~Print() = default;
    virtual size_t write(uint8_t c) = 0;
    virtual size_t write(const uint8_t* data, size_t size) {
        size_t n = 0;
        while (size--) n += write(*data++);
        return n;
    }
    virtual int availableForWrite() { return 0; }
    size_t print(const char* s) { return write(reinterpret_cast<const uint8_t*>(s), strlen(s)); }
};

// HWCDC's TX side as SerialOut sees it.
struct FakeHwcdc {
    int availableForWrite();
    size_t write(const uint8_t* data, size_t size);
    void flush();
    void println(const char* s);
};
extern FakeHwcdc Serial;

struct HWCDC {
    static bool isConnected();
};
