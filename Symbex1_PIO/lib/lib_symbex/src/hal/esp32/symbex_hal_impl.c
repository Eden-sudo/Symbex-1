/* SPDX-License-Identifier: AGPL-3.0-or-later
 * Copyright (C) 2026 Carlos Duarte and SYMBEX-1 contributors */
/*
 * hal/esp32/symbex_hal_impl.c -- the C stand-in of symbex_hal_esp32.S for PC tests (-DCONFIG_IDF_TARGET_ESP32
 * -DSYMBEX_HAL_TEST_ESP32): the same products, the same reads (sample 4 * len4 + 3 of the window), the same bits.
 * Empty everywhere else (on the ESP32 the assembly version is used).
 */
#include <stdint.h>
#include "hal/symbex_hal.h"

#if defined(CONFIG_IDF_TARGET_ESP32) && defined(SYMBEX_HAL_TEST_ESP32)
uint32_t symbex_mac16_window_bits(const int16_t* x, const int16_t* row_last, const int32_t* nthr_last, int32_t n_rows,
                                  int32_t len4, int32_t row_bytes) {
    uint32_t bits = 0;
    const int16_t* row = row_last;
    const int32_t* nthr = nthr_last;
    volatile int16_t last = x[4 * len4 + 3];             /* the asm loads up to here: let the sanitizers see it */
    (void)last;
    for (int32_t r = 0; r < n_rows; r++) {
        uint32_t acc = (uint32_t)*nthr;                  /* ACCLO: 32-bit wrap-around, as the hardware keeps it */
        for (int32_t i = 0; i < 4 * len4; i++) acc += (uint32_t)((int32_t)row[1 + i] * (int32_t)x[i]);
        last = row[4 * len4 + 3];
        bits = (bits << 1) | (acc >> 31);
        row = (const int16_t*)((const char*)row - row_bytes);
        nthr--;
    }
    return bits;
}
#endif
