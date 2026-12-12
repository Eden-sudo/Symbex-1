"""
mlp_vertical_chip.py -- a whole exported MLP with its wide binary layers vertical (dense_vertical_bench.py's kernel):
is the network faster, and still exact?

Takes a CDT dense export (AND arithmetic, the S3's: model_symbex.h + validation_x.u8 / _y.u8 / _sim.u8) and writes a
second inference function from the header's own: every binary layer with at least --min-neurons neurons (an input a
multiple of 8, below 2048) becomes one dense_vertical call. The other layers (the uint8 first layer, the 10-class
classifier) stay as exported. Its transposed weights and threshold planes are built here from the header's weights,
thresholds and weight counts. The firmware runs both functions on the same validation images (in RAM, as chip_test.py receives them: images
read from flash would evict the weights from the flash cache).
It checks both against the integer simulation, image by image. It times each image (median, a second pass after a
warm-up pass) and reports the share of the vertical layers' inputs that were 1.

    python mlp_vertical_chip.py ../../mlp/mlp_fashion/runs/sizing/h128_512_s42 --port /dev/ttyACM0   # S3, flash
    python mlp_vertical_chip.py <run> --port /dev/ttyACM0 --weights ram
    python mlp_vertical_chip.py <run> --host            # the exactness check on this PC (portable C), every image
    python mlp_vertical_chip.py <run> --port /dev/ttyACM0 --per-layer   # + the time of every layer, both engines

--per-layer reads the cycle counter at the header's SYMBEX_MARK(k) points (before the first layer, after each one;
the classifier's argmax counts in the last step) and reports the mean time of every step per image, both engines.
The counter reads add a few cycles each: the per-layer firmware's total is not the latency to report, its shares are.

--first lib|pipe|vert replaces the uint8 first layer of the SECOND function (the standard one stays the library's,
the reference) with an experimental kernel written here, timed in 3 parts (FIRST_PARTS, with --per-layer):
    lib   the library's own calls, split into parts (symbex_u8_prepare + sum | symbex_u8_sum_bits_rows | threshold)
    pipe2 idea 1 complete: pipe without its C around it: the weights' bits permuted at export so the input needs no
          interleaving, rows of n / 16 words (no padding), the total with PIE, the threshold fused in the row loop
    vert2 idea 2 complete: vert with a faster nonzero list (zero words of 4 inputs skipped), the QACC start
          precomputed at export (only the total's half is subtracted per image) and the input loads fused
    pipe  idea 1: the same interleaved input and weights, every multiply fused with the next input load
          (ee.vmulas.u8.accx.ld.ip, as esp-nn 1.6.0's FC kernel), 2 groups of 16 inputs in flight, a zero-overhead
          loop: 4 instructions per 16 inputs instead of 5
    vert  idea 2: neurons as lanes. QACC (16 lanes, 20 bits) holds 16 neurons; per nonzero input (a list built
          once per image: zero pixels are skipped) the 16 weight bits are broadcast, turned into 0/1 bytes and
          multiplied by the input broadcast. ee.vmulas.u8.qacc saturates its 20-bit lanes as UNSIGNED (a lane that
          crosses from -1 to 0 sticks at 0xFFFFF: seen on the chip), so QACC starts at 2^19 - E, E = ceil((t + total)
          / 2), never crosses, and bit 19 (the int8-saturated sign) is the output bit. Weights transposed: 16 bits
          per (input, group of 16 neurons).

Results: results/mlp_vertical_chip_<run name>_<board>[_wram][_layers][_first<method>].json (with memory: model bytes and static RAM of each
engine, and provenance: date, commit, PlatformIO packages, clock)
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dense_vertical_bench import (EP, RESET, TICKS, VERTICAL_C, c_array, copy_lib, flash,  # noqa: E402
                                  open_port, pack_rows, planes_of, write_project)
from dense_vertical_u8_bench import EPU, U8_C  # noqa: E402

FIRST = re.compile(r"    symbex_and_input_u8\(x, (\d+), symbex_mlp_w0, (\d+), (\d+), work, raw\);\n"
                   r"    symbex_dense_threshold\(raw, symbex_mlp_t0, out_bits, \3\);\n")
FIRST_METHODS = {"lib": 1, "pipe": 2, "vert": 3, "pipe2": 4, "vert2": 5, "vert8": 6}
FIRST_PARTS = {"lib": ["prepare + sum", "rows", "threshold"], "pipe": ["prepare + sum", "rows", "threshold"],
               "vert": ["nonzero list + sum", "thresholds -> QACC start", "rows + bits"],
               "pipe2": ["sum (PIE)", "thresholds", "rows + bits"],
               "vert2": ["nonzero list + sum", "QACC start (packed)", "rows + bits"],
               "vert8": ["pack u8 -> 8 planes", "8 plane counts + shifted adds", "threshold"]}
LAYER = re.compile(r"    symbex_and_raw\(in_bits, (\d+), symbex_mlp_w(\d+), (\d+), (\d+), symbex_mlp_cw\2, raw\);\n"
                   r"    symbex_dense_threshold\(raw, symbex_mlp_t\2, out_bits, \4\);\n")

FIRST_C = r'''
/* ---- experimental uint8 first layers (--first): FIRST_N inputs, FIRST_STRIDE weight words per row, FIRST_M neurons */
__attribute__((unused)) static const uint8_t first_sel[16] __attribute__((aligned(16))) = {1,1,2,2,4,4,8,8,16,16,32,32,64,64,128,128};
#if FIRST_METHOD == 1 || FIRST_METHOD == 2
static int32_t first_raw[FIRST_M];
static uint8_t first_work[FIRST_STRIDE * 32] __attribute__((aligned(16)));
#if FIRST_METHOD == 2 && defined(VERT_PIE)
/* idea 1: per row, ACCX = 255 * sum; 2 groups of 16 inputs per loop turn, each multiply loads the next input */
SYMBEX_FAST_CODE static void pipe_rows(const uint8_t* work, const uint32_t* w, int stride, int n_rows, int32_t* out) {
    __asm__ __volatile__ ("ee.vld.128.ip q6, %0, 0" : : "r"(first_sel) : "memory");
    const int n = stride - 1;                          /* stride words = 2 * stride groups of 16 = stride pairs */
    for (int r = 0; r < n_rows; r++, w += stride) {
        const uint16_t* pw = (const uint16_t*)w;
        const uint8_t* px = work;
        uint32_t acc;
        __asm__ __volatile__ (
            "ee.zero.accx \n\t"
            "ee.vld.128.ip q1, %[px], 16 \n\t"
            "ee.vldbc.16.ip q0, %[pw], 2 \n\t ee.vldbc.16.ip q2, %[pw], 2 \n\t"
            "ee.andq q0, q0, q6 \n\t ee.andq q2, q2, q6 \n\t"
            "ee.vcmp.eq.s8 q0, q0, q6 \n\t ee.vcmp.eq.s8 q2, q2, q6 \n\t"
            "loopgtz %[n], 1f \n\t"
            "ee.vmulas.u8.accx.ld.ip q3, %[px], 16, q1, q0 \n\t"
            "ee.vldbc.16.ip q0, %[pw], 2 \n\t"
            "ee.vmulas.u8.accx.ld.ip q1, %[px], 16, q3, q2 \n\t"
            "ee.vldbc.16.ip q2, %[pw], 2 \n\t"
            "ee.andq q0, q0, q6 \n\t ee.andq q2, q2, q6 \n\t"
            "ee.vcmp.eq.s8 q0, q0, q6 \n\t ee.vcmp.eq.s8 q2, q2, q6 \n\t"
            "1: \n\t"
            "ee.vmulas.u8.accx.ld.ip q3, %[px], 16, q1, q0 \n\t"
            "ee.vmulas.u8.accx q3, q2 \n\t"
            "rur.accx_0 %[acc] \n\t"
            : [pw] "+r"(pw), [px] "+r"(px), [acc] "=r"(acc) : [n] "r"(n) : "memory");
        out[r] = (int32_t)(acc / 255U);                /* exact: ACCX = 255 * sum */
    }
}
#endif
static void first_layer(const uint8_t* x, uint32_t* out_bits) {
    FIRST_MARK(0);
    symbex_u8_prepare(x, FIRST_N, first_work, FIRST_STRIDE);
    const int32_t total = symbex_u8_total(x, FIRST_N, first_work, FIRST_STRIDE);   /* the library's (PIE on the S3) */
    FIRST_MARK(1);
#if FIRST_METHOD == 2 && defined(VERT_PIE)
    pipe_rows(first_work, symbex_mlp_w0, FIRST_STRIDE, FIRST_M, first_raw);
#else
    symbex_u8_sum_bits_rows(first_work, FIRST_N, symbex_mlp_w0, FIRST_STRIDE, FIRST_M, first_raw);
#endif
    FIRST_MARK(2);
    for (int j = 0; j < FIRST_M; j++) first_raw[j] = 2 * first_raw[j] - total;
    symbex_dense_threshold(first_raw, symbex_mlp_t0, out_bits, FIRST_M);
    FIRST_MARK(3);
}
#elif FIRST_METHOD == 3
/* idea 2: neuron j of a group of 16 runs in lane FIRST_LANE(j) (its 16 signs then pack with shifts only, as the
   int8 stem's); its weight bit for input i is bit (L & 1) * 8 + L / 2 of first_wv[group][i], L = its lane (what
   ee.vldbc.16 + the selector test in lane L) */
static const uint8_t first_ones[16] __attribute__((aligned(16))) = {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
#define FIRST_LANE(j) (4 * ((j) & 3) + ((j) >> 2))
static uint16_t nz_d[FIRST_N + 2];                     /* byte step to the next nonzero input's weight word */
static uint8_t nz_x[FIRST_N + 2];                      /* the nonzero inputs in order (+ a zero pad to an even count) */
static uint8_t qinit[FIRST_M / 16][64] __attribute__((aligned(16)));   /* QACC start of each group (ee.ld.qacc_*) */
/* 20 bits at bit 20 * (lane % 8), lanes 8-15 from byte 32 (the layout of stem3_qacc_put in the S3 HAL) */
static void qacc_put(uint8_t* q, int lane, int32_t v) {
    uint8_t* h = q + (lane >> 3) * 32 + (lane & 7) * 20 / 8;
    const uint32_t u = ((uint32_t)v & 0xFFFFFu) << (((lane & 7) * 20) & 7);
    h[0] |= (uint8_t)u;
    h[1] |= (uint8_t)(u >> 8);
    h[2] |= (uint8_t)(u >> 16);
}
#if defined(VERT_PIE)
/* bit j = lane FIRST_LANE(j) < 0 as signed 20 bits (= bit 19 set): the stem's pack16 without its final negation */
static inline uint32_t pack16(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
    const uint32_t M = 0x01010101u;
    uint32_t m = ((a0 >> 7) & M) | ((a1 >> 6) & (M << 1)) | ((a2 >> 5) & (M << 2)) | ((a3 >> 4) & (M << 3));
    return (m & 0xFu) | ((m >> 4) & 0xF0u) | ((m >> 8) & 0xF00u) | ((m >> 12) & 0xF000u);
}
#endif
static void first_layer(const uint8_t* x, uint32_t* out_bits) {
    FIRST_MARK(0);
    int32_t total = 0;
    int n = 0, first = 0, last = 0;
    for (int i = 0; i < FIRST_N; i++) {
        if (!x[i]) continue;
        total += x[i];
        if (n) nz_d[n - 1] = (uint16_t)(2 * (i - last)); else first = i;
        nz_x[n++] = x[i];
        last = i;
    }
    if (n) nz_d[n - 1] = 0;
    if (n & 1) { nz_x[n] = 0; nz_d[n] = 0; n++; }      /* the pad: the last weight word again, times 0 */
    FIRST_MARK(1);
    memset(qinit, 0, sizeof qinit);
    for (int j = 0; j < FIRST_M; j++) {                /* bit = S >= E, E = ceil((t + total) / 2) kept in [0, 255 n + 1] */
        int64_t e = ((int64_t)symbex_mlp_t0[j] + total + 1) >> 1;
        if (e < 0) e = 0;
        if (e > 255 * FIRST_N + 1) e = 255 * FIRST_N + 1;
        /* unsigned lanes: start 2^19 - E (> 0), end 2^19 + S - E < 2^20 (255 n + 1 < 2^19): bit 19 set = S >= E */
        qacc_put(qinit[j >> 4], FIRST_LANE(j & 15), (int32_t)(0x80000 - e));
    }
    FIRST_MARK(2);
    for (int w = 0; w < FIRST_M / 32; w++) out_bits[w] = 0;
#if defined(VERT_PIE)
    __asm__ __volatile__ ("ee.vld.128.ip q6, %0, 0 \n\t ee.vld.128.ip q7, %1, 0"
                          : : "r"(first_sel), "r"(first_ones) : "memory");
    for (int g = 0; g < FIRST_M / 16; g++) {
        const uint16_t* pw = first_wv + (size_t)g * FIRST_N + first;
        const uint16_t* pd = nz_d;
        const uint8_t* px = nz_x;
        const uint8_t* qp = qinit[g];
        uint32_t a0, a1, a2, a3, d0, d1;
        __asm__ __volatile__ (
            "ee.ld.qacc_l.l.128.ip %[q], 16 \n\t ee.ld.qacc_l.h.32.ip %[q], 16 \n\t"
            "ee.ld.qacc_h.l.128.ip %[q], 16 \n\t ee.ld.qacc_h.h.32.ip %[q], 16 \n\t"
            : [q] "+r"(qp) : : "memory");
        if (n)
            __asm__ __volatile__ (
                "loopgtz %[k], 1f \n\t"
                "l16ui %[d0], %[pd], 0 \n\t l16ui %[d1], %[pd], 2 \n\t"
                "ee.vldbc.16.xp q0, %[pw], %[d0] \n\t ee.vldbc.16.xp q2, %[pw], %[d1] \n\t"
                "ee.vldbc.8.ip q1, %[px], 1 \n\t ee.vldbc.8.ip q3, %[px], 1 \n\t"
                "ee.andq q0, q0, q6 \n\t ee.andq q2, q2, q6 \n\t"
                "ee.vcmp.eq.s8 q0, q0, q6 \n\t ee.vcmp.eq.s8 q2, q2, q6 \n\t"
                "ee.andq q0, q0, q7 \n\t ee.andq q2, q2, q7 \n\t"
                "addi %[pd], %[pd], 4 \n\t"
                "ee.vmulas.u8.qacc q0, q1 \n\t ee.vmulas.u8.qacc q2, q3 \n\t"
                "1: \n\t"
                : [pw] "+r"(pw), [pd] "+r"(pd), [px] "+r"(px), [d0] "=&r"(d0), [d1] "=&r"(d1)
                : [k] "r"(n / 2) : "memory");
        __asm__ __volatile__ (
            "movi %[a0], 0 \n\t ee.srcmb.s8.qacc q2, %[a0], 0 \n\t"
            "ee.movi.32.a q2, %[a0], 0 \n\t ee.movi.32.a q2, %[a1], 1 \n\t"
            "ee.movi.32.a q2, %[a2], 2 \n\t ee.movi.32.a q2, %[a3], 3 \n\t"
            : [a0] "=&r"(a0), [a1] "=&r"(a1), [a2] "=&r"(a2), [a3] "=&r"(a3) : : "memory");
        out_bits[g >> 1] |= pack16(a0, a1, a2, a3) << ((g & 1) * 16);
    }
#else   /* the same lists, lanes and start values in C (the PC check) */
    for (int g = 0; g < FIRST_M / 16; g++) {
        int32_t lane[16];
        for (int L = 0; L < 16; L++) {                 /* the 20-bit start back from qinit */
            const int p = (L & 7) * 20;
            const uint8_t* h = qinit[g] + (L >> 3) * 32 + p / 8;
            lane[L] = (int32_t)(((h[0] | ((uint32_t)h[1] << 8) | ((uint32_t)h[2] << 16)) >> (p & 7)) & 0xFFFFFu);
        }
        const uint16_t* pw = first_wv + (size_t)g * FIRST_N + first;
        for (int k = 0; k < n; k++) {
            for (int L = 0; L < 16; L++) lane[L] += nz_x[k] * ((pw[0] >> ((L & 1) * 8 + (L >> 1))) & 1);
            pw += nz_d[k] / 2;
        }
        uint32_t bits = 0;
        for (int j = 0; j < 16; j++) bits |= (uint32_t)(lane[FIRST_LANE(j)] >= 0x80000) << j;
        out_bits[g >> 1] |= bits << ((g & 1) * 16);
    }
#endif
    FIRST_MARK(3);
}
#elif FIRST_METHOD == 4
/* idea 1, complete: the weights' bits permuted at export (bit (l & 1) * 8 + l / 2 of word [row][g] = input 16 g + l),
   so the input needs no interleaving (x read as it is, 16-byte aligned); rows of FIRST_N / 16 words, no padding;
   the total with PIE; the threshold fused in the row loop (ACCX >= 255 E) */
static const uint8_t first_ones[16] __attribute__((aligned(16))) = {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
#define FIRST_G (FIRST_N / 16)
static uint32_t first_e255[FIRST_M];
static void first_layer(const uint8_t* x, uint32_t* out_bits) {
    FIRST_MARK(0);
    uint32_t total;
#if defined(VERT_PIE)
    {
        const uint8_t* px = x;
        __asm__ __volatile__ ("ee.vld.128.ip q7, %[o], 0 \n\t ee.zero.accx \n\t ee.vld.128.ip q0, %[px], 16 \n\t"
                              "loopgtz %[n], 1f \n\t ee.vmulas.u8.accx.ld.ip q0, %[px], 16, q0, q7 \n\t 1: \n\t"
                              "ee.vmulas.u8.accx q0, q7 \n\t rur.accx_0 %[t] \n\t"
                              : [px] "+r"(px), [t] "=r"(total) : [o] "r"(first_ones), [n] "r"(FIRST_G - 1) : "memory");
    }
#else
    total = 0;
    for (int i = 0; i < FIRST_N; i++) total += x[i];
#endif
    FIRST_MARK(1);
    for (int j = 0; j < FIRST_M; j++) {                /* bit = S >= E, E = ceil((t + total) / 2) <= 255 n + 1 */
        const int32_t e = (first_tc[j] + (int32_t)total + 1) >> 1;   /* t clamped at export: 32 bits are enough */
        first_e255[j] = e < 0 ? 0u : 255u * (uint32_t)e;
    }
    FIRST_MARK(2);
    for (int w = 0; w < FIRST_M / 32; w++) out_bits[w] = 0;
#if defined(VERT_PIE)
    __asm__ __volatile__ ("ee.vld.128.ip q6, %0, 0" : : "r"(first_sel) : "memory");
    const uint16_t* pw = first_wp;
    for (int r = 0; r < FIRST_M; r++) {
        const uint8_t* px = x;
        uint32_t acc;
        __asm__ __volatile__ (
            "ee.zero.accx \n\t"
            "ee.vld.128.ip q1, %[px], 16 \n\t"
            "ee.vldbc.16.ip q0, %[pw], 2 \n\t ee.vldbc.16.ip q2, %[pw], 2 \n\t"
            "ee.andq q0, q0, q6 \n\t ee.andq q2, q2, q6 \n\t"
            "ee.vcmp.eq.s8 q0, q0, q6 \n\t ee.vcmp.eq.s8 q2, q2, q6 \n\t"
            "loopgtz %[n], 1f \n\t"
            "ee.vmulas.u8.accx.ld.ip q3, %[px], 16, q1, q0 \n\t"
            "ee.vldbc.16.ip q0, %[pw], 2 \n\t"
            "ee.vmulas.u8.accx.ld.ip q1, %[px], 16, q3, q2 \n\t"
            "ee.vldbc.16.ip q2, %[pw], 2 \n\t"
            "ee.andq q0, q0, q6 \n\t ee.andq q2, q2, q6 \n\t"
            "ee.vcmp.eq.s8 q0, q0, q6 \n\t ee.vcmp.eq.s8 q2, q2, q6 \n\t"
            "1: \n\t"
            "ee.vmulas.u8.accx.ld.ip q3, %[px], 16, q1, q0 \n\t"
            "ee.vmulas.u8.accx q3, q2 \n\t"
            : [pw] "+r"(pw), [px] "+r"(px) : [n] "r"(FIRST_G / 2 - 1) : "memory");
#if FIRST_G & 1
        __asm__ __volatile__ (                         /* the odd last group */
            "ee.vldbc.16.ip q0, %[pw], 2 \n\t ee.vld.128.ip q1, %[px], 16 \n\t"
            "ee.andq q0, q0, q6 \n\t ee.vcmp.eq.s8 q0, q0, q6 \n\t ee.vmulas.u8.accx q1, q0 \n\t"
            : [pw] "+r"(pw), [px] "+r"(px) : : "memory");
#endif
        __asm__ __volatile__ ("rur.accx_0 %0" : "=r"(acc));
        out_bits[r >> 5] |= (uint32_t)(acc >= first_e255[r]) << (r & 31);
    }
#else   /* the PC check: the permuted weights read back in C */
    for (int r = 0; r < FIRST_M; r++) {
        uint32_t s = 0;
        for (int i = 0; i < FIRST_N; i++) {
            const int l = i & 15;
            s += x[i] * ((first_wp[r * FIRST_G + (i >> 4)] >> ((l & 1) * 8 + (l >> 1))) & 1);
        }
        out_bits[r >> 5] |= (uint32_t)(255u * s >= first_e255[r]) << (r & 31);
    }
#endif
    FIRST_MARK(3);
}
#elif FIRST_METHOD == 5
/* idea 2, complete: as vert, but (1) the nonzero list skips whole zero words of 4 inputs (a branch per input only
   inside the other words), with a zero element at input 0 first (so it always starts there); (2) the QACC start is
   precomputed at export, 2^19 - floor((t + 1) / 2) per lane (t clamped to [-255 n, 255 n + 1]: same bits), and per
   image only floor(total / 2) (+ 1 in the lanes with t + 1 odd when total is odd) is subtracted, on the packed words
   (fields never go below 0: no borrow crosses a field); (3) the input loads are fused into the multiplies
   (ee.vmulas.u8.qacc.ldbc.incp) */
static const uint8_t first_ones[16] __attribute__((aligned(16))) = {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
#define FIRST_LANE(j) (4 * ((j) & 3) + ((j) >> 2))
static uint16_t nz_d[FIRST_N + 4];
static uint8_t nz_x[FIRST_N + 4];
static uint32_t qinit[FIRST_M / 16][16] __attribute__((aligned(16)));
static inline void sub160(uint32_t* d, const uint32_t* a, const uint32_t* b) {   /* d = a - b, 5 words */
    uint32_t borrow = 0;
    for (int k = 0; k < 5; k++) {
        const uint64_t v = (uint64_t)a[k] - b[k] - borrow;
        d[k] = (uint32_t)v;
        borrow = (uint32_t)(v >> 63);
    }
}
#if defined(VERT_PIE)
static inline uint32_t pack16(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {   /* bit j = lane FIRST_LANE(j) < 0 */
    const uint32_t M = 0x01010101u;
    uint32_t m = ((a0 >> 7) & M) | ((a1 >> 6) & (M << 1)) | ((a2 >> 5) & (M << 2)) | ((a3 >> 4) & (M << 3));
    return (m & 0xFu) | ((m >> 4) & 0xF0u) | ((m >> 8) & 0xF00u) | ((m >> 12) & 0xF000u);
}
#endif
static void first_layer(const uint8_t* x, uint32_t* out_bits) {
    FIRST_MARK(0);
    int32_t total = 0;
    int n = 1, last = 0;
    nz_x[0] = 0;
    const uint32_t* xw = (const uint32_t*)x;
    for (int q = 0; q < FIRST_N / 4; q++) {
        const uint32_t w = xw[q];
        if (!w) continue;
        for (int b = 0; b < 4; b++) {
            const int v = (int)((w >> (8 * b)) & 255u);
            if (!v) continue;
            const int i = 4 * q + b;
            nz_d[n - 1] = (uint16_t)(2 * (i - last));
            nz_x[n++] = (uint8_t)v;
            total += v;
            last = i;
        }
    }
    nz_d[n - 1] = 0;
    if (n & 1) { nz_x[n] = 0; nz_d[n] = 0; n++; }      /* the pad: the last weight word again, times 0 */
    nz_x[n] = 0;                                       /* read (never used) by the last fused load */
    FIRST_MARK(1);
    uint32_t cp[5] = {0, 0, 0, 0, 0};                  /* floor(total / 2) in each of the 8 fields of 20 bits */
    const uint32_t c = (uint32_t)total >> 1;
    for (int k = 0; k < 8; k++) {
        const int bit = 20 * k, wd = bit >> 5, sh = bit & 31;
        cp[wd] |= c << sh;
        if (sh > 12) cp[wd + 1] |= c >> (32 - sh);
    }
    for (int g = 0; g < FIRST_M / 16; g++)
        for (int h = 0; h < 2; h++) {
            uint32_t* d = qinit[g] + 8 * h;
            sub160(d, first_qs + 16 * g + 8 * h, cp);
            if (total & 1) sub160(d, d, first_qo + 16 * g + 8 * h);
        }
    FIRST_MARK(2);
    for (int w = 0; w < FIRST_M / 32; w++) out_bits[w] = 0;
#if defined(VERT_PIE)
    __asm__ __volatile__ ("ee.vld.128.ip q6, %0, 0 \n\t ee.vld.128.ip q7, %1, 0"
                          : : "r"(first_sel), "r"(first_ones) : "memory");
    for (int g = 0; g < FIRST_M / 16; g++) {
        const uint16_t* pw = first_wv + (size_t)g * FIRST_N;
        const uint16_t* pd = nz_d;
        const uint8_t* px = nz_x;
        const uint32_t* qp = qinit[g];
        uint32_t a0, a1, a2, a3, d0, d1;
        __asm__ __volatile__ (
            "ee.ld.qacc_l.l.128.ip %[q], 16 \n\t ee.ld.qacc_l.h.32.ip %[q], 16 \n\t"
            "ee.ld.qacc_h.l.128.ip %[q], 16 \n\t ee.ld.qacc_h.h.32.ip %[q], 16 \n\t"
            "ee.vldbc.8.ip q1, %[px], 1 \n\t"
            "loopgtz %[k], 1f \n\t"
            "l16ui %[d0], %[pd], 0 \n\t l16ui %[d1], %[pd], 2 \n\t"
            "ee.vldbc.16.xp q0, %[pw], %[d0] \n\t ee.vldbc.16.xp q2, %[pw], %[d1] \n\t"
            "addi %[pd], %[pd], 4 \n\t"
            "ee.andq q0, q0, q6 \n\t ee.andq q2, q2, q6 \n\t"
            "ee.vcmp.eq.s8 q0, q0, q6 \n\t ee.vcmp.eq.s8 q2, q2, q6 \n\t"
            "ee.andq q0, q0, q7 \n\t ee.andq q2, q2, q7 \n\t"
            "ee.vmulas.u8.qacc.ldbc.incp q3, %[px], q0, q1 \n\t"
            "ee.vmulas.u8.qacc.ldbc.incp q1, %[px], q2, q3 \n\t"
            "1: \n\t"
            "movi %[a0], 0 \n\t ee.srcmb.s8.qacc q2, %[a0], 0 \n\t"
            "ee.movi.32.a q2, %[a0], 0 \n\t ee.movi.32.a q2, %[a1], 1 \n\t"
            "ee.movi.32.a q2, %[a2], 2 \n\t ee.movi.32.a q2, %[a3], 3 \n\t"
            : [q] "+r"(qp), [pw] "+r"(pw), [pd] "+r"(pd), [px] "+r"(px), [d0] "=&r"(d0), [d1] "=&r"(d1),
              [a0] "=&r"(a0), [a1] "=&r"(a1), [a2] "=&r"(a2), [a3] "=&r"(a3)
            : [k] "r"(n / 2) : "memory");
        out_bits[g >> 1] |= pack16(a0, a1, a2, a3) << ((g & 1) * 16);
    }
#else   /* the same lists, lanes and start words in C (the PC check) */
    for (int g = 0; g < FIRST_M / 16; g++) {
        const uint8_t* q8 = (const uint8_t*)qinit[g];
        int32_t lane[16];
        for (int L = 0; L < 16; L++) {
            const int p = (L & 7) * 20;
            const uint8_t* h = q8 + (L >> 3) * 32 + p / 8;
            lane[L] = (int32_t)(((h[0] | ((uint32_t)h[1] << 8) | ((uint32_t)h[2] << 16)) >> (p & 7)) & 0xFFFFFu);
        }
        const uint16_t* pw = first_wv + (size_t)g * FIRST_N;
        for (int k = 0; k < n; k++) {
            for (int L = 0; L < 16; L++) lane[L] += nz_x[k] * ((pw[0] >> ((L & 1) * 8 + (L >> 1))) & 1);
            pw += nz_d[k] / 2;
        }
        uint32_t bits = 0;
        for (int j = 0; j < 16; j++) bits |= (uint32_t)(lane[FIRST_LANE(j)] >= 0x80000) << j;
        out_bits[g >> 1] |= bits << ((g & 1) * 16);
    }
#endif
    FIRST_MARK(3);
}
#elif FIRST_METHOD == 6
/* H4 (LOGBOOK_first_layer.md, dense_vertical_u8_bench.py): 128 neurons per register, the 8 input planes counted
   vertically, the counts added shifted into EPU planes, one 3-operand add for the threshold. Portable C (+ the
   conv engine's PIE counting on the S3). */
#define U8_MARK(k) FIRST_MARK(k)
#define VERT_MAX_GROUPS FIRST_GROUPS
@U8_C@
static void first_layer(const uint8_t* x, uint32_t* out_bits) {
    FIRST_MARK(0);
    dense_vertical_u8(x, FIRST_N, FIRST_GROUPS, (const vplane_t*)first_wt, (const vplane_t*)first_ev, out_bits);
    FIRST_MARK(3);
}
#endif
'''
FIRST_C = FIRST_C.replace("@U8_C@", U8_C)

FIRMWARE = r"""
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <stdint.h>
#if defined(ESP_PLATFORM)
#include "sdkconfig.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_cpu.h"
#define NOW() ((uint32_t)esp_cpu_get_cycle_count())
#define OUT printf
#elif defined(SYMBEX_HOST)
#include <time.h>
static uint32_t host_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint32_t)(t.tv_sec * 1000000000ull + t.tv_nsec); }
#define NOW() host_ns()
#define OUT printf
#else
#include <Arduino.h>
#define NOW() ((uint32_t)micros())
#define OUT Serial.printf
#endif
#include "hal/symbex_hal.h"
#include "layers/dense/symbex_dense.h"
#include "ops/symbex_and.h"
#include "vert_sizes.h"
""" + VERTICAL_C + r"""
#ifdef PER_LAYER
static uint32_t marks[N_STEPS + 1];
static uint64_t step_sum[2][N_STEPS];
#define SYMBEX_MARK(k) (marks[(k)] = NOW())
#endif
#include "model_symbex.h"
#include "first_cfg.h"
#ifdef FIRST_METHOD
#ifdef PER_LAYER
static uint32_t fmarks[4];
static uint64_t first_sum[3];
#define FIRST_MARK(k) (fmarks[(k)] = NOW())
#else
#define FIRST_MARK(k) ((void)0)
#endif
""" + FIRST_C + r"""
#endif
#include "vert_model.h"

static uint8_t xbuf[SYMBEX_MLP_N_INPUTS] __attribute__((aligned(16)));
static uint32_t t_std[N_IMG], t_vert[N_IMG];
static int cmp_u32(const void* a, const void* b) { const uint32_t x = *(const uint32_t*)a, y = *(const uint32_t*)b; return (x > y) - (x < y); }

static void bench_once(void) {
    OUT("MLP VERTICAL ready (%s)\n", WHERE);
    list_table(LT);
    int eq_std = 0, eq_vert = 0, same = 0, correct = 0;
    /* one method over all the images, then the other (alternating them per image would make their weights evict
       each other from the flash cache); for each, pass 0 warms the caches and pass 1 is timed */
    static uint8_t pred_std[N_IMG];
#ifdef PER_LAYER
    memset(step_sum, 0, sizeof step_sum);
#ifdef FIRST_METHOD
    memset(first_sum, 0, sizeof first_sum);
#endif
#endif
    for (int m = 0; m < 2; m++)
        for (int pass = 0; pass < 2; pass++) {
            vert_ones = vert_calls = 0;
            for (int i = 0; i < N_IMG; i++) {
                memcpy(xbuf, IMG + (uint32_t)i * SYMBEX_MLP_N_INPUTS, SYMBEX_MLP_N_INPUTS);
                const uint32_t t0 = NOW();
                const int p = m == 0 ? symbex_mlp_infer(xbuf) : vertical_mlp_infer(xbuf);
                const uint32_t t = NOW() - t0;
                if (pass == 0) continue;
#ifdef PER_LAYER
                for (int k = 0; k < N_STEPS; k++) step_sum[m][k] += marks[k + 1] - marks[k];
#ifdef FIRST_METHOD
                if (m == 1) for (int k = 0; k < 3; k++) first_sum[k] += fmarks[k + 1] - fmarks[k];
#endif
#endif
                if (m == 0) { t_std[i] = t; pred_std[i] = (uint8_t)p; eq_std += p == SIM[i]; }
                else { t_vert[i] = t; eq_vert += p == SIM[i]; same += p == pred_std[i]; correct += p == LABEL[i]; }
            }
        }
    qsort(t_std, N_IMG, sizeof t_std[0], cmp_u32);
    qsort(t_vert, N_IMG, sizeof t_vert[0], cmp_u32);
    OUT("M:%d|%d|%d|%d|%d|%lu|%lu|%lu|%lu|%lu|%lu\n", N_IMG, eq_std, eq_vert, same, correct,
        (unsigned long)t_std[N_IMG / 2], (unsigned long)t_std[0], (unsigned long)t_vert[N_IMG / 2], (unsigned long)t_vert[0],
        (unsigned long)vert_ones, (unsigned long)vert_calls);
#ifdef PER_LAYER
    for (int m = 0; m < 2; m++) {                      /* L<engine>:<mean ticks of every step per image> */
        OUT("L%d:", m);
        for (int k = 0; k < N_STEPS; k++) OUT(k ? "|%lu" : "%lu", (unsigned long)(step_sum[m][k] / N_IMG));
        OUT("\n");
    }
#ifdef FIRST_METHOD
    OUT("F:%lu|%lu|%lu\n", (unsigned long)(first_sum[0] / N_IMG), (unsigned long)(first_sum[1] / N_IMG),
        (unsigned long)(first_sum[2] / N_IMG));
#endif
#endif
    OUT("DONE\n");
}

#if defined(ESP_PLATFORM)
void app_main(void) {
    for (;;) {
        bench_once();
        vTaskDelay(pdMS_TO_TICKS(2000));
    }
}
#elif defined(SYMBEX_HOST)
int main(void) { bench_once(); return 0; }
#else
void setup() { Serial.begin(115200); }
void loop() {
    bench_once();
    delay(2000);
}
#endif
"""


def header_array(text, name):
    m = re.search(r"static SYMBEX_ROM \w+ " + name + r"\[(\d+)\][^=]*= \{(.*?)\};", text, re.S)
    if not m:
        sys.exit(f"[X] {name} not found in the header")
    vals = [-2 ** 31 if v.strip() == "INT32_MIN" else int(v.strip().rstrip("uUlL"), 0) for v in m.group(2).split(",") if v.strip()]
    assert len(vals) == int(m.group(1)), name
    return np.array(vals, np.int64)


CTYPE_BYTES = {"uint8_t": 1, "int8_t": 1, "uint16_t": 2, "int16_t": 2, "uint32_t": 4, "int32_t": 4, "int64_t": 8}


def rom_bytes(text, names=None):
    """bytes of the header's SYMBEX_ROM arrays (all of them, or those in names): the model's weights and constants"""
    total = 0
    for t, name, n in re.findall(r"static SYMBEX_ROM (\w+) (\w+)\[(\d+)\]", text):
        if names is None or name in names:
            total += CTYPE_BYTES[t] * int(n)
    return total


def vertical_kernel_ram(max_in):
    """static RAM of the vertical kernel (VERTICAL_C's declarations, counted): LT[256] of 10 uint16 (5120 B),
    list_buf[max_in + 16] uint16, ba[max_in / 8 + 16] / bb[max_in / 64 + 16] / cnt[16] / sc[EP] planes of 16 B,
    vert_ones / vert_calls"""
    return 256 * 20 + 2 * (max_in + 16) + 16 * ((max_in // 8 + 16) + (max_in // 64 + 16) + 16 + EP) + 8


def first_files(text, first):
    """--first: (first_cfg.h, the first-layer call in the second function, model bytes it adds / removes, its static
    RAM). vert transposes the first layer's weights: word [group][input] holds the 16 neurons' bits, neuron j at bit
    (L & 1) * 8 + L // 2 of its lane L = 4 (j % 4) + j // 4"""
    if first is None:
        return "#pragma once\n", None, 0, 0, 0
    m = FIRST.search(text)
    if not m:
        sys.exit("[X] no symbex_and_input_u8 + symbex_dense_threshold first layer in the header")
    n_in, stride, n_out = (int(g) for g in m.groups())
    cfg = (f"#pragma once\n#define FIRST_METHOD {FIRST_METHODS[first]}\n#define FIRST_N {n_in}\n"
           f"#define FIRST_STRIDE {stride}\n#define FIRST_M {n_out}\n")
    if first in ("lib", "pipe"):
        return cfg, n_out, 0, 0, 4 * n_out + 32 * stride        # first_raw + first_work
    if first == "vert8":
        bias, lim = 1 << (EPU - 1), 255 * n_in + 1
        if n_in % 8 or lim >= bias:
            sys.exit(f"[X] vert8 needs inputs in multiples of 8 and 255 * inputs + 1 below 2^19 ({n_in})")
        groups = (n_out + 127) // 128
        w = header_array(text, "symbex_mlp_w0").reshape(n_out, stride).astype(np.uint64)
        b = ((w[:, :, None] >> np.arange(32, dtype=np.uint64)) & 1).reshape(n_out, stride * 32)[:, :n_in].astype(np.int64)
        lanes = np.zeros((groups * 128, n_in + 1), np.int64)
        lanes[:n_out, :n_in] = b
        wt = np.concatenate([planes_of(lanes[g * 128:(g + 1) * 128]) for g in range(groups)])
        e = np.full(groups * 128, lim, np.int64)                        # padding lanes: never 1
        e[:n_out] = np.clip(header_array(text, "symbex_mlp_t0"), -lim, lim)   # same bits
        v = bias - e
        ep = np.stack([(v >> i) & 1 for i in range(EPU)])
        ev = np.concatenate([planes_of(ep[:, g * 128:(g + 1) * 128].T) for g in range(groups)])
        cfg += f"#define FIRST_GROUPS {groups}\n"
        for name, arr in (("first_wt", wt), ("first_ev", ev)):
            cfg += c_array("uint32_t", name, arr, False, 8).replace("static uint32_t", "static SYMBEX_ROM uint32_t", 1)
        ram = 4 * 8 * (n_in // 32 + 1) + 16 * (groups * EPU + 16 + EPU)          # xpl, acc, c8, scu
        return cfg, n_out, 4 * (wt.size + ev.size), 4 * n_out * (stride + 1), ram   # w0 and t0 no longer read
    if n_out % 32 or n_in % 16 or n_in < 32 or 255 * n_in + 1 >= 2 ** 19:
        sys.exit(f"[X] {first} needs inputs in multiples of 16 (32+), neurons of 32 and 255 * inputs + 1 below 2^19 "
                 f"({n_in}, {n_out})")
    w = header_array(text, "symbex_mlp_w0").reshape(n_out, stride).astype(np.uint64)
    b = ((w[:, :, None] >> np.arange(32, dtype=np.uint64)) & 1).reshape(n_out, stride * 32)[:, :n_in].astype(np.int64)
    pos = np.array([(l & 1) * 8 + l // 2 for l in range(16)], np.int64)
    if first == "pipe2":                               # word [row][g]: input 16 g + l at bit pos[l]
        wp = (b.reshape(n_out, n_in // 16, 16) << pos).sum(2)
        cfg += c_array("uint16_t", "first_wp", wp, False, 16).replace("static uint16_t", "static SYMBEX_ROM uint16_t", 1)
        tc = np.clip(header_array(text, "symbex_mlp_t0"), -255 * n_in, 255 * n_in + 1)    # same bits, fits 32 bits
        cfg += c_array("int32_t", "first_tc", tc, False, 16).replace("static int32_t", "static SYMBEX_ROM int32_t", 1)
        return cfg, n_out, 2 * wp.size, 4 * n_out * stride, 4 * n_out          # first_e255
    wv = np.zeros((n_out // 16, n_in), np.int64)
    for j in range(16):
        lane = 4 * (j % 4) + j // 4
        wv |= b[j::16] << ((lane & 1) * 8 + lane // 2)
    cfg += c_array("uint16_t", "first_wv", wv, False, 16).replace("static uint16_t", "static SYMBEX_ROM uint16_t", 1)
    if first == "vert":
        return cfg, n_out, 2 * wv.size, 4 * n_out * stride, 3 * (n_in + 2) + 4 * n_out   # nz_d, nz_x, qinit
    # vert2: the packed QACC start of every group (2^19 - floor((t + 1) / 2), t clamped to [-255 n, 255 n + 1]) and
    # the lanes whose t + 1 is odd (1 more to subtract when the image's total is odd)
    t = np.clip(header_array(text, "symbex_mlp_t0"), -255 * n_in, 255 * n_in + 1) + 1
    qs = np.zeros((n_out // 16, 16), np.int64)
    qo = np.zeros((n_out // 16, 16), np.int64)
    for g in range(n_out // 16):
        for arr, vals in ((qs, 2 ** 19 - (t[16 * g:16 * g + 16] >> 1)), (qo, t[16 * g:16 * g + 16] & 1)):
            halves = [0, 0]
            for j in range(16):
                lane = 4 * (j % 4) + j // 4
                halves[lane >> 3] |= int(vals[j]) << (20 * (lane & 7))
            for h in range(2):
                arr[g, 8 * h:8 * h + 5] = [(halves[h] >> (32 * k)) & 0xFFFFFFFF for k in range(5)]
    for name, arr in (("first_qs", qs), ("first_qo", qo)):
        cfg += c_array("uint32_t", name, arr, False, 8).replace("static uint32_t", "static SYMBEX_ROM uint32_t", 1)
    return (cfg, n_out, 2 * wv.size + 4 * (qs.size + qo.size), 4 * n_out * (stride + 1),   # w0 and t0 no longer read
            3 * (n_in + 4) + 4 * n_out)                                                    # nz_d, nz_x, qinit


def vertical_files(run, n_img, min_neurons, weights, per_layer=False, first=None):
    """the files of the firmware (beyond lib_symbex): model_symbex.h, vert_sizes.h, vert_model.h, first_cfg.h; returns
    (writer(src) -> banner, the vertical layers)"""
    text = open(os.path.join(run, "model_symbex.h")).read()
    if "SYMBEX_MLP_ARITHMETIC_AND" not in text:
        sys.exit("[X] only headers exported with the AND arithmetic (the S3's) are supported")
    body = re.search(r"static inline int symbex_mlp_infer\(const uint8_t\* x\) \{\n(.*?)\n\}\n", text, re.S).group(1)
    words = int(re.search(r"static uint32_t bits_a\[(\d+)\]", body).group(1))
    layers, data, replaced = [], [], []

    def swap(m):
        n_in, k, stride, n_out = (int(g) for g in m.groups())
        groups = (n_out + 127) // 128
        if n_out < min_neurons or n_in % 8 or n_in >= 2048 or 4 * groups > words:
            return m.group(0)
        w = header_array(text, f"symbex_mlp_w{k}").reshape(n_out, stride).astype(np.uint64)
        b = ((w[:, :, None] >> np.arange(32, dtype=np.uint64)) & 1).reshape(n_out, stride * 32)[:, :n_in].astype(np.int64)
        thr, cw = header_array(text, f"symbex_mlp_t{k}"), header_array(text, f"symbex_mlp_cw{k}")
        assert (b.sum(1) == cw).all(), f"layer {k}: weight counts differ from the weights"
        lanes = np.zeros((groups * 128, n_in + 1), np.int64)
        lanes[:n_out, :n_in] = b
        wt = np.concatenate([planes_of(lanes[g * 128:(g + 1) * 128]) for g in range(groups)])
        e = np.full(groups * 128, n_in + 1, np.int64)
        e[:n_out] = -((-(thr - n_in + 2 * cw)) // 2)                   # ceil((thr - n_in + 2 count(w)) / 2)
        v = 2048 - np.clip(e, -n_in, n_in + 1)
        ep = np.stack([(v >> i) & 1 for i in range(EP)])
        ev = np.concatenate([planes_of(ep[:, g * 128:(g + 1) * 128].T) for g in range(groups)])
        data.append((f"symbex_vert_wt{k}", wt))
        data.append((f"symbex_vert_e{k}", ev))
        layers.append(dict(layer=k, n_in=n_in, n_out=n_out))
        replaced.extend([f"symbex_mlp_w{k}", f"symbex_mlp_t{k}", f"symbex_mlp_cw{k}"])
        return (f"    dense_vertical(in_bits, {n_in}, {groups}, (const vplane_t*)symbex_vert_wt{k}, "
                f"(const vplane_t*)symbex_vert_e{k}, out_bits);\n")

    vbody = LAYER.sub(swap, body + "\n")
    first_cfg, first_m, first_add, first_drop, first_ram = first_files(text, first)
    if first is not None:
        vbody = FIRST.sub("    first_layer(x, out_bits);\n", vbody)
    if not layers and first is None:
        sys.exit(f"[X] no binary layer with {min_neurons}+ neurons in {run}")
    max_in = max([l["n_in"] for l in layers] + ([int(FIRST.search(text).group(1))] if first == "vert8" else []) + [8])
    if first == "vert8" and 4 * ((first_m + 127) // 128) > words:
        sys.exit("[X] vert8: the first layer's output buffer is smaller than its groups of 128 neurons")
    model_std = rom_bytes(text)
    model_vert = (model_std - rom_bytes(text, set(replaced)) + 4 * sum(arr.size for _, arr in data)
                  + first_add - first_drop)
    buffers = int(re.search(r"#define SYMBEX_MLP_BYTES_BUFFERS (\d+)", text).group(1))
    memory = dict(model_bytes_standard=model_std, model_bytes_vertical=model_vert, buffers_bytes_standard=buffers,
                  buffers_bytes_vertical=buffers + vertical_kernel_ram(max_in) + first_ram,
                  note="model = the SYMBEX_ROM arrays (flash, or RAM with --weights ram); buffers = static RAM: "
                       "symbex_mlp_infer's (SYMBEX_MLP_BYTES_BUFFERS) + the vertical kernel's, counted from the code")
    n_inputs = int(re.search(r"#define SYMBEX_MLP_N_INPUTS (\d+)", text).group(1))
    x = np.fromfile(os.path.join(run, "validation_x.u8"), np.uint8).reshape(-1, n_inputs)
    y = np.fromfile(os.path.join(run, "validation_y.u8"), np.uint8)
    sim = np.fromfile(os.path.join(run, "validation_sim.u8"), np.uint8)
    n_img = min(n_img, len(x))
    where = (f"{os.path.basename(os.path.normpath(run))}, {n_img} images, weights in {weights}"
             + (", per layer" if per_layer else "") + (f", first layer {first}" if first else ""))
    n_steps = body.count("SYMBEX_MARK(") - 1

    def write(src):
        open(os.path.join(src, "model_symbex.h"), "w").write(text)
        open(os.path.join(src, "first_cfg.h"), "w").write(first_cfg)
        open(os.path.join(src, "vert_sizes.h"), "w").write(
            f"#pragma once\n#define VERT_MAX_IN {max_in}\n#define N_IMG {n_img}\n"
            f"#define WHERE \"{where}\"\n#define N_STEPS {n_steps}\n")
        with open(os.path.join(src, "vert_model.h"), "w") as f:
            f.write("#pragma once\n")
            for name, arr in data:
                f.write(c_array("uint32_t", name, arr, False, 8).replace("static uint32_t", "static SYMBEX_ROM uint32_t", 1))
            f.write(c_array("uint8_t", "IMG", x[:n_img], False, 32))     # in RAM: images in flash would evict the weights
            f.write(c_array("uint8_t", "SIM", sim[:n_img], True, 32))
            f.write(c_array("uint8_t", "LABEL", y[:n_img], True, 32))
            f.write("/* symbex_mlp_infer with its wide binary layers vertical (written by mlp_vertical_chip.py) */\n"
                    "static inline int vertical_mlp_infer(const uint8_t* x) {\n" + vbody + "}\n")
        return where
    return write, layers, where, memory


def parse(line):
    n, eq_s, eq_v, same, correct, ms, mins, mv, minv, ones, calls = (int(v) for v in line[2:].split("|"))
    return dict(images=n, equal_sim_standard=eq_s, equal_sim_vertical=eq_v, standard_equals_vertical=same,
                correct_vertical=correct, median_standard=ms, min_standard=mins, median_vertical=mv, min_vertical=minv,
                ones_share=ones / max(calls, 1))


def parse_steps(lines, r):
    """the L0: / L1: lines (standard / vertical mean ticks per step) and F: (parts of --first's layer) into r"""
    for line in lines:
        if line.startswith("F:"):
            r["first_parts"] = [int(v) for v in line[2:].split("|")]
        if line[:1] == "L" and line[2:3] == ":":
            r["steps_standard" if line[1] == "0" else "steps_vertical"] = [int(v) for v in line[3:].split("|")]
    return r


HOST_SIMD = {"none": ["-O2"], "128": ["-O3", "-march=x86-64-v2"], "256": ["-O3", "-march=x86-64-v3"]}


def host(write, layers, per_layer=False, simd="none"):
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "src")
        os.makedirs(src)
        files, get = copy_lib(src, None)
        for name, rel in files.items():
            open(os.path.join(src, name), "wb").write(get(os.path.join("src", *rel)))
        write(src)
        open(os.path.join(src, "main.c"), "w").write(FIRMWARE)
        exe = os.path.join(d, "bench")
        subprocess.run(["gcc"] + HOST_SIMD[simd] + ["-DSYMBEX_HOST"] + (["-DPER_LAYER"] if per_layer else []) + ["-I", src, "-I", os.path.join(src, "include"), "-o", exe,
                        os.path.join(src, "main.c")] + [os.path.join(src, n) for n in files], check=True)
        out = subprocess.run([exe], check=True, capture_output=True, text=True).stdout
    r = parse(next(l for l in out.splitlines() if l.startswith("M:")))
    return parse_steps(out.splitlines(), r)


def read_results(port, board, where):
    s = open_port(port, 115200, reset=RESET[board])
    ready, t0 = False, time.time()
    while time.time() - t0 < 120:
        line = s.readline().decode(errors="replace").strip()
        if "MLP VERTICAL ready" in line:
            if f"({where})" not in line:
                s.close()
                sys.exit(f"[X] the board runs another firmware: {line!r}, expected {where}")
            ready = True
        elif ready and line.startswith("M:"):
            r, rest = parse(line), []
            while time.time() - t0 < 120:                # the per-layer lines (if any) come before DONE
                line = s.readline().decode(errors="replace").strip()
                if line == "DONE":
                    break
                rest.append(line)
            s.close()
            return parse_steps(rest, r)
    s.close()
    sys.exit("[X] no results from the board in 120 s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="CDT run folder (model_symbex.h, validation_*.u8)")
    ap.add_argument("--board", choices=sorted(TICKS), default="s3")
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--images", type=int, default=200, help="validation images embedded in the firmware (in RAM)")
    ap.add_argument("--min-neurons", type=int, default=128, help="binary layers with this many neurons go vertical")
    ap.add_argument("--weights", choices=["flash", "ram"], default="flash", help="ram: -DSYMBEX_ROM= (every layer)")
    ap.add_argument("--no-upload", action="store_true", help="the firmware is already on the board")
    ap.add_argument("--host", action="store_true", help="build and run on this PC (portable C): the exactness check")
    ap.add_argument("--host-simd", choices=sorted(HOST_SIMD), default="none",
                    help="with --host: none = gcc -O2 (as before); 128 = -O3 -march=x86-64-v2 (SSE4.2, 128-bit "
                         "vectors); 256 = -O3 -march=x86-64-v3 (AVX2, 256-bit): the compiler vectorizes the portable C")
    ap.add_argument("--per-layer", action="store_true",
                    help="time every layer (both engines) at the header's SYMBEX_MARK points; results file _layers")
    ap.add_argument("--first", choices=sorted(FIRST_METHODS),
                    help="the second function's uint8 first layer: lib (the library's, in parts), pipe (idea 1), "
                         "vert (idea 2); results file _first<method>")
    ap.add_argument("--tag", default="",
                    help="suffix added to the results file (and the firmware folder), e.g. after a library change: "
                         "the earlier files are never overwritten")
    a = ap.parse_args()
    write, layers, where, memory = vertical_files(a.run, a.images, a.min_neurons, a.weights, a.per_layer, a.first)
    print("[*] vertical layers: " + ", ".join(f"{l['layer']} ({l['n_in']} -> {l['n_out']})" for l in layers))
    print(f"[*] model bytes standard {memory['model_bytes_standard']}, vertical {memory['model_bytes_vertical']}; "
          f"static RAM standard {memory['buffers_bytes_standard']}, vertical {memory['buffers_bytes_vertical']}")
    if a.host:
        r = host(write, layers, a.per_layer, a.host_simd)
        unit, per_us = "ns", 1000.0
    else:
        tag = (f"{os.path.basename(os.path.normpath(a.run))}_{a.board}" + ("_wram" if a.weights == "ram" else "")
               + ("_layers" if a.per_layer else "") + (f"_first{a.first}" if a.first else "")
               + (f"_{a.tag}" if a.tag else ""))
        project = os.path.join(HERE, "runs", f"mlp_vertical_chip_{tag}")
        if os.path.exists(os.path.join(HERE, "results", f"mlp_vertical_chip_{tag}.json")):
            sys.exit(f"[X] results/mlp_vertical_chip_{tag}.json exists: give another --tag (never overwritten)")
        if not a.no_upload:
            write_project(project, a.port, a.board, a.weights, FIRMWARE, write, "mlp_vertical_chip",
                          " ".join(f for f in ("-DSYMBEX_ROM=" if a.weights == "ram" else "",
                                               "-DPER_LAYER" if a.per_layer else "") if f))
            flash(project, verbose=False, what=where)
        r = read_results(a.port, a.board, where)
        # Arduino's micros() on the Pico 2 (the kernel bench counts ns with its own timer)
        unit, per_us = ("us", 1.0) if a.board.startswith("pico2") else TICKS[a.board]
    n = r["images"]
    print(f"\n{'PC' if a.host else a.board}, {where}")
    print(f"  equal to the simulation: standard {r['equal_sim_standard']}/{n}, vertical {r['equal_sim_vertical']}/{n}; "
          f"accuracy (vertical) {100 * r['correct_vertical'] / n:.1f} %")
    print(f"  median per image: standard {r['median_standard'] / per_us:.1f} us, vertical {r['median_vertical'] / per_us:.1f} us "
          f"({r['median_standard'] / r['median_vertical']:.2f}x)"
          + (f"; inputs of the vertical layers that were 1: "
             f"{100 * r['ones_share'] / sum(l['n_in'] for l in layers) * len(layers):.1f} % (mean)" if layers else ""))
    for eng in ("standard", "vertical"):
        if f"steps_{eng}" in r:
            st = r[f"steps_{eng}"]
            print(f"  per layer, {eng:<8} (us, mean): " + " | ".join(
                f"step {k}: {v / per_us:.1f} ({100 * v / sum(st):.0f} %)" for k, v in enumerate(st)))
    if "first_parts" in r:
        fp = r["first_parts"]
        print(f"  first layer ({a.first}), parts (us, mean): " + " | ".join(
            f"{name}: {v / per_us:.1f}" for name, v in zip(FIRST_PARTS[a.first], fp)) + f" | total {sum(fp) / per_us:.1f}")
    if r["equal_sim_standard"] != n or r["equal_sim_vertical"] != n:
        sys.exit("[X] not exact: the times are not trusted")
    if a.host:
        print("[*] both equal the simulation on every image (PC)")
        return
    sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tools"))
    from compiler_core.chip.core import BOARD_MHZ
    from compiler_core.chip.provenance import platformio_packages, provenance
    prov = provenance(cpu_mhz=BOARD_MHZ.get(a.board), platform=platformio_packages(project))
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    path = os.path.join(HERE, "results", f"mlp_vertical_chip_{tag}.json")
    if os.path.exists(path):
        sys.exit(f"[X] {path} exists: give another --tag (results are never overwritten)")
    with open(path, "w") as f:
        json.dump(dict(run=os.path.basename(os.path.normpath(a.run)), board=a.board, weights=a.weights, unit=unit,
                       vertical_layers=layers, first_layer=a.first, **r, memory=memory,
                       median_standard_us=round(r["median_standard"] / per_us, 2),
                       median_vertical_us=round(r["median_vertical"] / per_us, 2),
                       **({f"steps_{e}_us": [round(v / per_us, 2) for v in r[f"steps_{e}"]]
                           for e in ("standard", "vertical") if f"steps_{e}" in r}),
                       **({"first_parts_names": FIRST_PARTS[a.first],
                           "first_parts_us": [round(v / per_us, 2) for v in r["first_parts"]]} if "first_parts" in r else {}),
                       provenance=prov), f, indent=1)
    print(f"[*] -> {path}")


if __name__ == "__main__":
    main()
