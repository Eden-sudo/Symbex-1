/* SPDX-License-Identifier: AGPL-3.0-or-later
 * Copyright (C) 2026 Carlos Duarte and SYMBEX-1 contributors */
/*
 * symbex_hal_esp32.S -- classic ESP32 (Xtensa LX6 with the MAC16 option): the first-layer kernel of symbex_bool1d
 * (see symbex_hal.h: symbex_mac16_window_bits). Empty on every other target.
 *
 * MAC16 multiplies two 16-bit halves of its m0-m3 registers into the 40-bit ACC while it loads the next word
 * (mula.dd.*.ldinc), inside a zero-overhead `loop`: ~4 cycles per 4 products. The row has one zero sample in front,
 * so the pairs line up as [0, f0] [f1, f2] ... against [x0, x1] [x2, x3] ...: products f(i) * x(i) on the lh / hl
 * halves. Each loaded register is used 3 instructions later (no load stall). ACC starts at -threshold; only ACCLO is
 * read: its sign is the output bit (the sum fits 32 bits, so the bits above do not matter). The load pattern follows
 * esp-dsp's dotprod_s16_ae32 (Apache-2.0); written for SYMBEX, Dec 13, 2026.
 */
#if defined(__has_include)
#  if __has_include("sdkconfig.h")
#    include "sdkconfig.h"
#  endif
#endif

#if defined(__XTENSA__) && defined(CONFIG_IDF_TARGET_ESP32) && !defined(SYMBEX_HAL_TEST_ESP32)

    .text
    .align  4
    .global symbex_mac16_window_bits
    .type   symbex_mac16_window_bits,@function
/* uint32_t symbex_mac16_window_bits(const int16_t* x a2, const int16_t* row_last a3, const int32_t* nthr_last a4,
                                     int32_t n_rows a5, int32_t len4 a6, int32_t row_bytes a7) */
symbex_mac16_window_bits:
    entry   a1, 32
    addi    a3, a3, -4          /* ldinc pre-increments */
    addi    a2, a2, -4
    movi    a12, 0              /* the signs */
1:
    l32i    a10, a4, 0          /* -threshold */
    mov     a8, a3              /* row pointer */
    mov     a9, a2              /* window pointer */
    wsr.acclo a10
    ldinc   m3, a8              /* [0, f0] */
    ldinc   m0, a9              /* [x0, x1] */
    ldinc   m2, a8              /* [f1, f2] */
    ldinc   m1, a9              /* [x2, x3] */
    loop    a6, 2f
    mula.dd.lh.ldinc m3, a8, m0, m3
    mula.dd.hl.ldinc m0, a9, m0, m2
    mula.dd.lh.ldinc m2, a8, m1, m2
    mula.dd.hl.ldinc m1, a9, m1, m3
2:
    sub     a3, a3, a7          /* previous row (also covers the MAC latency before rsr) */
    addi    a4, a4, -4
    rsr.acclo a11
    slli    a12, a12, 1
    srli    a11, a11, 31        /* 1 where dot - threshold < 0 */
    or      a12, a12, a11
    addi    a5, a5, -1
    bnez    a5, 1b
    mov     a2, a12
    retw.n
    .size   symbex_mac16_window_bits, . - symbex_mac16_window_bits

#endif
