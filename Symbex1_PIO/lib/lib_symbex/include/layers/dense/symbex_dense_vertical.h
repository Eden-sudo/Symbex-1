/* SPDX-License-Identifier: AGPL-3.0-or-later
 * Copyright (C) 2026 Carlos Duarte and SYMBEX-1 contributors */
/*
 * symbex_dense_vertical.h -- the vertical (bit-sliced) engine for a binary DENSE layer (symbex_bool_vertical.c,
 * docs/en/vertical.md). The conv engine puts 128 output pixels in the 128 lanes of a plane; a dense layer has no
 * pixels, so here the lanes are 128 OUTPUT NEURONS and the roles of data and weights swap:
 *     weights    transposed at export: plane (g, i) = input weight i of the 128 neurons of group g (bit lane j =
 *                neuron 128 g + j), plus one zero plane per group (the padding of the list): planes[g][n_in + 1]
 *     list       once per input vector: the inputs that are 1, as plane offsets (the conv engine's make_list)
 *     count      c_n = count(x AND w_n) for 128 neurons at once: the planes of the inputs that are 1, added with
 *                Harley-Seal carry-save adders
 *     threshold  the AND path's out bit (symbex_and_raw + symbex_dense_threshold) is 2 c - count(x) >= E_n,
 *                E_n = ceil((thr_n - n_in + 2 count(w_n)) / 2), clamped to [-n_in, n_in + 1]; exported as 12 planes
 *                of 2048 - E_n per group (padding lanes: E = n_in + 1, never 1); one bit-sliced 3-operand add
 * Only the inputs that are 1 cost work (each about 6 instructions per 128 neurons on the ESP32-S3's PIE).
 * Same input and output bits as the AND path (bit n % 32 of word n / 32 = neuron n); writes 4 words per group of
 * 128 neurons, the bits past out_features 0. Exact: tests/run_tests.py compares it with symbex_and_raw +
 * symbex_dense_threshold on random layers. On the ESP32-S3 the counting runs on PIE; elsewhere in portable C.
 * Measured (Dec 2026, benchmarks/experiments/chip_kernels/mlp_vertical_chip.py, Fashion 784-128-512-10): whole MLP
 * on the S3 278 -> 153 us; the other boards 1.07-1.4x.
 */
#ifndef SYMBEX_DENSE_VERTICAL_H
#define SYMBEX_DENSE_VERTICAL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct SymbexDenseVertical {
    uint16_t in_features;                    /* a multiple of 8, 8 .. SYMBEX_DENSE_VERTICAL_MAX_IN */
    uint16_t out_features;                   /* groups = (out_features + 127) / 128 */
    const uint32_t* planes;                  /* groups x (in_features + 1) planes of 4 words, 16-byte aligned */
    const uint32_t* e_planes;                /* groups x 12 planes of 4 words: 2048 - E, 16-byte aligned */
};

#define SYMBEX_DENSE_VERTICAL_MAX_IN 2040
#define SYMBEX_DENSE_V_GROUPS(out) (((out) + 127) / 128)
/* words of the work block for layers of at most max_in inputs, 16-byte aligned, zeroed before the first call (static
   storage). The list table sits first (1280 words + its flag), the same place as in the 1D vertical engine's block:
   layers of one network may share one block of the largest size. */
#define SYMBEX_DENSE_VERTICAL_WORDS(max_in)                                                                       \
    (1280 + 4                                                     /* the list table and its flag: first, shared */ \
     + ((max_in) / 8 + 16) * 4 + ((max_in) / 64 + 16) * 4         /* eights, next level */                        \
     + (16 + 12) * 4                                              /* count, 2048 - count(x) */                    \
     + ((max_in) + 16 + 1) / 2 + 4)                               /* the input list (uint16) */

int symbex_dense_vertical_runs(const struct SymbexDenseVertical* layer);    /* 1: the vertical engine runs it */
/* x: in_features bits; out: 4 words per group of 128 neurons. Returns 0, or -1 (nothing written) for a layer it does
   not run. */
int symbex_dense_vertical(const struct SymbexDenseVertical* layer, const uint32_t* x, uint32_t* out, uint32_t* work);

#ifdef __cplusplus
}
#endif

#endif
