/* SPDX-License-Identifier: AGPL-3.0-or-later
 * Copyright (C) 2026 Carlos Duarte and SYMBEX-1 contributors */
/*
 * symbex_core.h -- general utilities, portable to any board.
 *
 * MIGRATION NOTE: SYMBEX_BIT_MAC and SYMBEX_XNOR from the original
 * file have been REMOVED -- they are completely superseded by
 * symbex_xnor_popcount (hal/symbex_hal.h), which DOES have real
 * acceleration on the ESP32-S3 (the old symbex_core.h had an unfilled
 * placeholder for that, falling back to __builtin_popcount without PIE).
 *
 * SYMBEX_READ_W32 reads one weight word: a normal read on every chip, pgm_read_dword on AVR, where the weights live
 * in flash (PROGMEM). Every counting function of hal/generic reads its weight argument with it, so weights in the
 * flash of an AVR work everywhere (this used to be a pending task; it is done).
 */

#ifndef SYMBEX_CORE_H
#define SYMBEX_CORE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__AVR__)
    #include <avr/pgmspace.h>
    #define SYMBEX_READ_W32(addr) pgm_read_dword(addr)
#else
    #define SYMBEX_READ_W32(addr) (*(const uint32_t*)(addr))
#endif

#ifdef __cplusplus
}
#endif

#endif // SYMBEX_CORE_H
