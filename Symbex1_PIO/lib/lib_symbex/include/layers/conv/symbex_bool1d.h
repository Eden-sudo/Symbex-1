/* SPDX-License-Identifier: AGPL-3.0-or-later
 * Copyright (C) 2026 Carlos Duarte and SYMBEX-1 contributors */
/*
 * symbex_bool1d.h -- binary 1D convolutions for time series (sensor data): every weight and activation is one bit.
 *
 * Maps: ONE continuous bit stream, time-major: the bit of channel c at step t is stream bit t * ch + c (stream bit i =
 * bit i % 32 of word i / 32, least significant first). No padding between steps: any number of channels costs exactly
 * its bits. A buffer of n bits needs ceil(n / 32) + 1 words: reading a window may touch one word past the last one it
 * uses (those bits are masked out).
 *
 * Convolution: no padding (out = (in_len - kernel) / stride + 1 steps), any kernel, stride and channel count, followed
 * by an OR pool of `pool` consecutive outputs (pool = 1: none), fused: the outputs are ORed straight into the pooled map.
 * The bits are counted by the HAL row functions, the same as the 2D layers (symbex_bool.h), in the AND or the XOR form.
 *
 * The classifier is symbex_bool_classify (symbex_bool.h) on the final stream: its rows hold the weights in the same
 * time-major order.
 */
#ifndef SYMBEX_BOOL1D_H
#define SYMBEX_BOOL1D_H

#include <stdint.h>
#if defined(__has_include)                       /* CONFIG_IDF_TARGET_ESP32 (ESP-IDF) lives in sdkconfig.h */
#  if __has_include("sdkconfig.h")
#    include "sdkconfig.h"
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

struct SymbexBool1D {
    uint16_t in_ch, out_ch, kernel, stride, pool;
    uint16_t in_len, out_len;               /* out_len = ((in_len - kernel) / stride + 1) / pool (rounded down) */
    uint16_t row_words;                     /* words per weight row: ceil(kernel * in_ch / 32), rounded up to 4 */
    const uint32_t* weights;                /* out_ch rows: row bit k * in_ch + c = the weight of step k, channel c;
                                               zero padded */
    const int32_t* thresholds;              /* out bit = raw >= thresholds[o]; binary input: raw = agreements -
                                               disagreements over the kernel * in_ch bits; uint8 input: raw =
                                               sum of x * (+1 / -1) */
    const int32_t* weight_counts;           /* popcount of row o (binary input, AND form); NULL for the uint8 layer */
    const int8_t* weights_i8;               /* uint8 layer only, optional: int8 weights instead of the 1-bit rows (a
                                               first layer as in ultracompactBNN): out_ch rows of kernel * in_ch bytes,
                                               byte k * in_ch + c = the weight of step k, channel c; raw = sum of x * w.
                                               NULL: the 1-bit weights */
    uint32_t work_bytes;                    /* uint8 layer only: bytes of the workspace given to symbex_bool1d_conv_u8.
                                               0 (older headers): SYMBEX_BOOL1D_U8_WORK_BYTES. The classic ESP32's
                                               MAC16 path runs only when it is >= SYMBEX_BOOL1D_U8_MAC16_BYTES */
};

/* binary input. window: 2 * row_words words, 16-byte aligned (two windows where the bits are counted inline);
   scratch: out_ch int32.
   out: ceil(out_len * out_ch / 32) + 1 words, overwritten. */
void symbex_bool1d_conv(const struct SymbexBool1D* layer, const uint32_t* in, uint32_t* out, uint32_t* window,
                        int32_t* scratch);

/* first layer: uint8 input, time-major (in_len x in_ch bytes), 1-bit weights (or int8 weights: weights_i8); signed
   data enters offset by 128 (the offset folds into the thresholds). workspace: SYMBEX_BOOL1D_U8_WORK_BYTES bytes,
   16-byte aligned (where the bits are counted with one instruction the input's 8 bit planes live there, built once
   per call); scratch: out_ch int32. */
#define SYMBEX_BOOL1D_U8_WORK_BYTES(in_len, in_ch, row_words) \
    (4 * (8 * (((in_len) * (in_ch) + 31) / 32 + 1) + 8 * (row_words)) > 32 * (row_words) \
         ? 4 * (8 * (((in_len) * (in_ch) + 31) / 32 + 1) + 8 * (row_words)) : 32 * (row_words))
/* the classic ESP32 (MAC16, 16 x 16 bit multiply-accumulate): the input and every weight row widened to int16 in the
   workspace, two input copies (the second one sample later, so every window starts on a 32-bit word: odd hops), then
   one window against every row per call (hal: symbex_mac16_window_bits). Faster than the bits path there: ~2 cycles
   per product instead of ~9 (Dec 13, 2026, benchmarks/experiments/chip_kernels/conv1d_first_mac16_bench.py). */
#define SYMBEX_BOOL1D_U8_MAC16_BYTES(in_len, in_ch, kernel, out_ch) \
    (4 * ((((in_len) * (in_ch)) + 9) & ~1) + 2 * (out_ch) * (4 * (((kernel) * (in_ch) + 3) / 4) + 4))
/* the workspace for both paths: the size an exporter gives B_WORK when it does not know the board */
#define SYMBEX_BOOL1D_U8_WORK_BYTES_ALL(in_len, in_ch, row_words, kernel, out_ch) \
    (SYMBEX_BOOL1D_U8_WORK_BYTES(in_len, in_ch, row_words) > SYMBEX_BOOL1D_U8_MAC16_BYTES(in_len, in_ch, kernel, out_ch) \
         ? SYMBEX_BOOL1D_U8_WORK_BYTES(in_len, in_ch, row_words) : SYMBEX_BOOL1D_U8_MAC16_BYTES(in_len, in_ch, kernel, out_ch))
void symbex_bool1d_conv_u8(const struct SymbexBool1D* layer, const uint8_t* in, uint32_t* out, uint8_t* workspace,
                           int32_t* scratch);

/* ---- the vertical engine (symbex_bool_vertical.c, docs/en/vertical.md) for a binary layer ----
   The same layer, input and output bits as symbex_bool1d_conv, the loops turned around: the input stream becomes
   channel planes, then one plane per kernel tap and channel, 128 conv steps per 128-bit plane; per output channel the
   planes of its weights that are 1 are added with carry-save adders (Harley-Seal), the threshold is a bit-sliced add,
   the OR pool folds neighbouring lanes and the planes go back to the time-major stream. On the ESP32-S3 the counting
   runs on PIE; elsewhere the same steps in portable C. Fastest on the S3 on long layers (HAR / ECG second convolution
   2-4x, Dec 2026, benchmarks/experiments/vertical1d); a layer of a few steps uses few of the 128 lanes.
   Runs: binary input (weights, no weights_i8), stride 1, kernel * in_ch <= SYMBEX_BOOL1D_VERTICAL_MAX_N; any channel
   count, any pool (a power of two up to 32 is packed by lanes, others bit by bit).
   work: SYMBEX_BOOL1D_VERTICAL_WORDS(...) words, 16-byte aligned, zeroed before the first call (static storage). The
   layers of one network may share one block of the largest size: the list table (built on the first call) sits first,
   the same place for all. Returns 0, or -1 (nothing written) for a layer it does not run. */
#define SYMBEX_BOOL1D_VERTICAL_MAX_N 1016
#define SYMBEX_BOOL1D_V_TILES(steps) (((steps) + 127) / 128)
#define SYMBEX_BOOL1D_V_KR(n) (((n) + 7) / 8 * 8)                          /* n rounded up to 8: the zero plane */
#define SYMBEX_BOOL1D_V_K8(n) (SYMBEX_BOOL1D_V_KR(n) + 8)                  /* planes per tile */
#define SYMBEX_BOOL1D_V_PW(in_len, kernel, steps) \
    (((((in_len) + SYMBEX_BOOL1D_V_TILES(steps) * 128 + (kernel) + 31) >> 5) + 2 + 3) & ~3)
#define SYMBEX_BOOL1D_VERTICAL_WORDS(in_ch, out_ch, kernel, pool, in_len, out_len)                                \
    (1280 + 4                                                     /* the list table and its flag: first, shared */ \
     + (in_ch) * SYMBEX_BOOL1D_V_PW(in_len, kernel, (out_len) * (pool))             /* channel planes */          \
     + SYMBEX_BOOL1D_V_K8((kernel) * (in_ch)) * 4                                   /* shifted planes, one tile */ \
     + 2 * (SYMBEX_BOOL1D_V_K8((kernel) * (in_ch)) / 8 + 8) * 4                     /* eights, next level */      \
     + (16 + 16 + 12 + 12 + 1) * 4                                  /* count, pcx, 2048 - pcx, 2048 - E, out */   \
     + (out_ch) * SYMBEX_BOOL1D_V_TILES((out_len) * (pool)) * 4                     /* pooled output planes */    \
     + ((SYMBEX_BOOL1D_V_K8((kernel) * (in_ch)) + 16) / 2 + 3) / 4 * 4)             /* the plane list */
int symbex_bool1d_vertical_runs(const struct SymbexBool1D* layer);          /* 1: the vertical engine runs it */
int symbex_bool1d_conv_vertical(const struct SymbexBool1D* layer, const uint32_t* in, uint32_t* out, uint32_t* work);

#ifdef __cplusplus
}
#endif

#endif
