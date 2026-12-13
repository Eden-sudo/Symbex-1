"""
conv1d_first_mac16_bench.py -- the uint8 first layer of the conv1d benchmarks (HAR, ECG) on the classic ESP32, on its
MAC16 unit. Why: on the ESP32 that first layer is lib_symbex's slowest part (HAR max 7.2 of 14.1 ms, ECG l 9.0 of
30.5 ms, flash), 3.3-3.6x slower than ESP-NN 1.6.0's int8 conv of the same shape, which runs on the MAC16 unit
(esp_nn_conv_mac16_esp32.S, ~1 cycle per product in its inner loop). Here the same inner loop (four
mula.dd.*.ldinc per four products, the pattern of esp-dsp's dotprod_s16_ae32 as esp-nn reschedules it, Apache-2.0)
runs on our 1D windows: the uint8 input is widened to int16 once per call and every window is a slice of it (no
im2col); one weight row at a time is widened to int16 (+-1 from the bit rows, or the int8 weights) and run against
all the windows; then the thresholds and the output bits, as symbex_bool1d_conv_u8.

    python conv1d_first_mac16_bench.py --port /dev/ttyUSB1
    python conv1d_first_mac16_bench.py --port /dev/ttyUSB1 --no-upload     # the firmware is already on the board

Shapes: the seven first layers of the benchmarks (no padding, stride 1, no pool), random uint8 input, random weights,
thresholds at the median of each channel (half the bits set). Methods, each one checked bit by bit against a plain C
reference on the chip (otherwise the time is not trusted):
    lib_bits     lib_symbex today, 1-bit weights (symbex_bool1d_conv_u8: prepare + symbex_u8_sum_bits_rows)
    lib_i8       lib_symbex today, int8 weights (conv_u8_i8: plain C, 2 steps x 4 rows per pass)
    mac16_bits   the MAC16 kernel, the same 1-bit weights as +-1
    mac16_i8     the MAC16 kernel, the same int8 weights
    mac16f_bits  the MAC16 kernel with the threshold fused (symbex_mac16_window_bits): one window against every row
                 in the asm, ACC starts at -threshold, the sign is the output bit, one word of out_ch bits per window
                 (all rows widened to int16 once per call; out_ch <= 32)
    mac16f_i8    the same, int8 weights
Weights and input in flash (const), the input copied to RAM first, as the firmware does. Times: best of 7 runs, CPU
cycles at 240 MHz. Results: results/conv1d_first_mac16_bench_esp32.json.
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
LIB = os.path.join(ROOT, "Symbex1_PIO", "lib", "lib_symbex")
sys.path.insert(0, os.path.join(ROOT, "tools"))
from compiler_core.chip.core import BOARDS, flash, open_port  # noqa: E402

# name: (in_ch, out_ch, kernel, in_len), stride 1, pool 1 (the first layers of the exported networks)
SHAPES = {"har_min": (3, 4, 7, 151), "har_max10": (3, 8, 15, 151), "har_max5": (3, 32, 7, 151),
          "har_max": (3, 32, 15, 151), "ecg_s": (4, 8, 9, 256), "ecg_m": (4, 16, 9, 256), "ecg_l": (4, 32, 9, 256)}
METHODS = ["lib_bits", "lib_i8", "mac16_bits", "mac16_i8", "mac16f_bits", "mac16f_i8"]

ASM = r"""/*
 * symbex_mac16_dot_steps -- one int16 weight row against n windows of an int16 stream, on the ESP32 MAC16 unit.
 * The inner loop is the pattern of esp-dsp's dotprod_s16_ae32 as esp-nn 1.6.0 reschedules it
 * (esp_nn_conv_dot_mac16_esp32, Apache-2.0): each ldinc result is used 3 instructions later, 1 product per cycle.
 *
 * void symbex_mac16_dot_steps(const int16_t *filt,   a2: one zero sample, the 4 * len4 weights (zero padded),
 *                                                         then 4 spare samples; word aligned
 *                             const int16_t *x,      a3: the first window, word aligned
 *                             int32_t *out,          a4: n sums
 *                             int32_t n,             a5 (>= 1)
 *                             int32_t len4,          a6 (window length / 4, rounded up, >= 1)
 *                             int32_t hop_bytes)     a7: from one window to the next (a multiple of 4)
 * out[t] = dot(filt, window t), the low 32 bits of ACC. Each window is read 4 samples past 4 * len4.
 */
    .text
    .align  4
    .global symbex_mac16_dot_steps
    .type   symbex_mac16_dot_steps,@function
symbex_mac16_dot_steps:
    entry   a1, 32
    addi    a2, a2, -4          /* ldinc pre-increments */
    movi    a10, 0
1:
    wsr.acclo a10               /* ACCLO = 0; ACCHI does not affect ACCLO */
    mov     a8, a2              /* filter pointer */
    addi    a9, a3, -4          /* window pointer */
    ldinc   m3, a8              /* [0, f0] */
    ldinc   m0, a9              /* [x0, x1] */
    ldinc   m2, a8              /* [f1, f2] */
    ldinc   m1, a9              /* [x2, x3] */
    loop    a6, 2f
    mula.dd.lh.ldinc m3, a8, m0, m3     /* x0 * f0, load [f3, f4] */
    mula.dd.hl.ldinc m0, a9, m0, m2     /* x1 * f1, load [x4, x5] */
    mula.dd.lh.ldinc m2, a8, m1, m2     /* x2 * f2, load [f5, f6] */
    mula.dd.hl.ldinc m1, a9, m1, m3     /* x3 * f3, load [x6, x7] */
2:
    rsr.acclo a11
    s32i    a11, a4, 0
    addi    a4, a4, 4
    add     a3, a3, a7          /* next window */
    addi    a5, a5, -1
    bnez    a5, 1b
    retw.n
    .size   symbex_mac16_dot_steps, . - symbex_mac16_dot_steps

/*
 * uint32_t symbex_mac16_window_bits(const int16_t *x,          a2: the window, word aligned
 *                                   const int16_t *row_last,   a3: the LAST row (rows: a zero sample, 4 * len4
 *                                                                  weights zero padded, 3 spare zeros), word aligned
 *                                   const int32_t *nthr_last,  a4: -threshold of the last row
 *                                   int32_t n_rows,            a5 (1..32)
 *                                   int32_t len4,              a6 (>= 1)
 *                                   int32_t row_bytes)         a7: from one row to the next (a multiple of 4)
 * Returns bit o = 1 where dot(row o, window) < threshold o (the caller inverts it). The rows are walked from the
 * last to the first, so each new sign enters at bit 0 and the older ones shift up.
 */
    .align  4
    .global symbex_mac16_window_bits
    .type   symbex_mac16_window_bits,@function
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
    sub     a3, a3, a7          /* previous row (hides the MAC latency before rsr) */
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
"""

FIRMWARE = r"""
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_cpu.h"
#include "layers/conv/symbex_bool1d.h"
#include "bench_data.h"
#define NOW() ((uint32_t)esp_cpu_get_cycle_count())
#define REPS 7

void symbex_mac16_dot_steps(const int16_t* filt, const int16_t* x, int32_t* out, int32_t n, int32_t len4,
                            int32_t hop_bytes);
uint32_t symbex_mac16_window_bits(const int16_t* x, const int16_t* row_last, const int32_t* nthr_last, int32_t n_rows,
                                  int32_t len4, int32_t row_bytes);

static int16_t xa[XBUF] __attribute__((aligned(16)));    /* the input as int16, then 8 zero samples */
static int16_t xb[XBUF] __attribute__((aligned(16)));    /* odd hop: the same, one sample ahead */
static int16_t fbuf[FBUF] __attribute__((aligned(16)));  /* one weight row: a zero sample, the row, zeros */
static int32_t sums[SUMS];
static int16_t rows16[ROWS16] __attribute__((aligned(16)));   /* every row widened: out_ch x (4 * len4 + 4) */
static int32_t nthr[32];
static uint8_t x_ram[XIN] __attribute__((aligned(16)));
static uint8_t work[WORK] __attribute__((aligned(16)));
static int32_t scratch[64];
static uint32_t out_m[OUTW], out_r[OUTW];

static void conv_u8_mac16(const struct SymbexBool1D* L, const uint8_t* in, uint32_t* out) {
    const int n = L->kernel * L->in_ch, len4 = (n + 3) >> 2;
    const int total = L->in_len * L->in_ch;
    const uint32_t steps = (uint32_t)L->out_len * L->pool;
    const int hop = L->stride * L->in_ch, odd = hop & 1;
    for (int i = 0; i < total; i++) xa[i] = in[i];
    for (int i = total; i < total + 8; i++) xa[i] = 0;
    if (odd)                                     /* odd windows start on an odd sample: read them from xb, aligned */
        for (int i = 0; i < total + 7; i++) xb[i] = xa[i + 1];
    const uint32_t nw = ((uint32_t)L->out_len * L->out_ch + 31) / 32 + 1;
    for (uint32_t i = 0; i < nw; i++) out[i] = 0;
    const uint32_t ne = odd ? (steps + 1) / 2 : steps, no = odd ? steps / 2 : 0;
    for (int o = 0; o < L->out_ch; o++) {
        int16_t* f = fbuf;
        f[0] = 0;
        if (L->weights_i8) {
            const int8_t* r = L->weights_i8 + o * n;
            for (int i = 0; i < n; i++) f[1 + i] = r[i];
        } else {
            const uint32_t* r = L->weights + o * L->row_words;
            for (int i = 0; i < n; i++) f[1 + i] = (int16_t)((r[i >> 5] >> (i & 31)) & 1u ? 1 : -1);
        }
        for (int i = n + 1; i < 4 * len4 + 5; i++) f[i] = 0;
        symbex_mac16_dot_steps(f, xa, sums, (int32_t)ne, len4, odd ? 4 * hop : 2 * hop);
        if (no) symbex_mac16_dot_steps(f, xb + hop - 1, sums + ne, (int32_t)no, len4, 4 * hop);
        const int32_t th = L->thresholds[o];
        for (uint32_t t = 0; t < steps; t++) {
            const int32_t raw = odd ? ((t & 1) ? sums[ne + (t >> 1)] : sums[t >> 1]) : sums[t];
            if (raw >= th) {
                const uint32_t b = (t / L->pool) * L->out_ch + o;
                out[b >> 5] |= 1u << (b & 31);
            }
        }
    }
}

/* the threshold fused: one window against every row in the asm, out_ch bits back (out_ch <= 32) */
static void conv_u8_mac16f(const struct SymbexBool1D* L, const uint8_t* in, uint32_t* out) {
    const int n = L->kernel * L->in_ch, len4 = (n + 3) >> 2, rs = 4 * len4 + 4;
    const int total = L->in_len * L->in_ch, oc = L->out_ch;
    const uint32_t steps = (uint32_t)L->out_len * L->pool;
    const int hop = L->stride * L->in_ch, odd = hop & 1;
    for (int i = 0; i < total; i++) xa[i] = in[i];
    for (int i = total; i < total + 8; i++) xa[i] = 0;
    if (odd)
        for (int i = 0; i < total + 7; i++) xb[i] = xa[i + 1];
    for (int o = 0; o < oc; o++) {
        int16_t* f = rows16 + o * rs;
        f[0] = 0;
        if (L->weights_i8) {
            const int8_t* r = L->weights_i8 + o * n;
            for (int i = 0; i < n; i++) f[1 + i] = r[i];
        } else {
            const uint32_t* r = L->weights + o * L->row_words;
            for (int i = 0; i < n; i++) f[1 + i] = (int16_t)((r[i >> 5] >> (i & 31)) & 1u ? 1 : -1);
        }
        for (int i = n + 1; i < rs; i++) f[i] = 0;
        nthr[o] = -L->thresholds[o];
    }
    const uint32_t nw = ((uint32_t)L->out_len * oc + 31) / 32 + 1;
    for (uint32_t i = 0; i < nw; i++) out[i] = 0;
    const uint32_t full = oc == 32 ? 0xFFFFFFFFu : (1u << oc) - 1u;
    const int16_t* last = rows16 + (oc - 1) * rs;
    for (uint32_t t = 0; t < steps; t++) {
        const int16_t* x = (odd && (t & 1)) ? xb + t * hop - 1 : xa + t * hop;
        const uint32_t m = ~symbex_mac16_window_bits(x, last, nthr + oc - 1, oc, len4, 2 * rs) & full;
        const uint32_t b = (L->pool == 1 ? t : t / L->pool) * oc, sh = b & 31;
        out[b >> 5] |= m << sh;
        if (sh + oc > 32) out[(b >> 5) + 1] |= m >> (32 - sh);
    }
}

/* plain C reference: raw = sum of x * w, out bit = raw >= threshold */
static void conv_ref(const struct SymbexBool1D* L, const uint8_t* in, uint32_t* out) {
    const int n = L->kernel * L->in_ch, hop = L->stride * L->in_ch;
    const uint32_t steps = (uint32_t)L->out_len * L->pool;
    const uint32_t nw = ((uint32_t)L->out_len * L->out_ch + 31) / 32 + 1;
    for (uint32_t i = 0; i < nw; i++) out[i] = 0;
    for (uint32_t t = 0; t < steps; t++)
        for (int o = 0; o < L->out_ch; o++) {
            int32_t raw = 0;
            for (int i = 0; i < n; i++) {
                const int32_t w = L->weights_i8 ? L->weights_i8[o * n + i]
                                                : (((L->weights[o * L->row_words + (i >> 5)] >> (i & 31)) & 1u) ? 1 : -1);
                raw += (int32_t)in[t * hop + i] * w;
            }
            if (raw >= L->thresholds[o]) {
                const uint32_t b = (t / L->pool) * L->out_ch + o;
                out[b >> 5] |= 1u << (b & 31);
            }
        }
}

static void run(const char* shape, const char* method, const struct SymbexBool1D* L, const uint8_t* x_rom, int mac16) {
    const int total = L->in_len * L->in_ch;
    const uint32_t nw = ((uint32_t)L->out_len * L->out_ch + 31) / 32 + 1;
    uint32_t best = 0xFFFFFFFFu;
    for (int r = 0; r < REPS; r++) {
        memcpy(x_ram, x_rom, (size_t)total);
        const uint32_t t0 = NOW();
        if (mac16 == 2) conv_u8_mac16f(L, x_ram, out_m);
        else if (mac16) conv_u8_mac16(L, x_ram, out_m);
        else symbex_bool1d_conv_u8(L, x_ram, out_m, work, scratch);
        const uint32_t dt = NOW() - t0;
        if (dt < best) best = dt;
    }
    conv_ref(L, x_ram, out_r);
    int ok = 1, ones = 0;
    for (uint32_t i = 0; i < nw; i++) { ok &= out_m[i] == out_r[i]; ones += __builtin_popcount(out_r[i]); }
    printf("R:%s|%s|%lu|%d|%d\n", shape, method, (unsigned long)best, ok, ones);
}

void app_main(void) {
    vTaskDelay(pdMS_TO_TICKS(1500));
    printf("MAC16 BENCH ready\n");
    RUN_ALL
    printf("DONE\n");
    while (1) vTaskDelay(pdMS_TO_TICKS(1000));
}
"""


def c_array(ctype, name, values, per_line=24):
    vals = [str(int(v)) + ("u" if ctype == "uint32_t" else "") for v in np.asarray(values).ravel()]
    lines = [", ".join(vals[i:i + per_line]) for i in range(0, len(vals), per_line)]
    return (f"static const {ctype} {name}[{len(vals)}] __attribute__((aligned(16))) = {{\n  "
            + ",\n  ".join(lines) + "\n};\n")


def write_data(path):
    rng = np.random.default_rng(20261213)
    parts, runs = [], []
    xbuf = fbuf = sums = xin = work = outw = rows16 = 0
    for name, (cin, cout, k, length) in SHAPES.items():
        n, steps = k * cin, length - k + 1
        row_words = -(-n // 32)
        row_words = -(-row_words // 4) * 4
        x = rng.integers(0, 256, (length * cin,), dtype=np.int64)
        win = np.stack([x[t * cin:t * cin + n] for t in range(steps)])            # steps x n
        bits = rng.integers(0, 2, (cout, n), dtype=np.int64)
        w_i8 = rng.integers(-128, 128, (cout, n), dtype=np.int64)
        thr_b = np.median(win @ (2 * bits - 1).T, axis=0).astype(np.int64)        # half the bits set
        thr_i = np.median(win @ w_i8.T, axis=0).astype(np.int64)
        rows = np.zeros((cout, row_words), np.uint64)
        for o in range(cout):
            for i in range(n):
                if bits[o, i]:
                    rows[o, i >> 5] |= np.uint64(1 << (i & 31))
        parts += [c_array("uint8_t", f"X_{name}", x), c_array("uint32_t", f"WB_{name}", rows),
                  c_array("int8_t", f"WI_{name}", w_i8), c_array("int32_t", f"TB_{name}", thr_b),
                  c_array("int32_t", f"TI_{name}", thr_i)]
        common = f"{cin}, {cout}, {k}, 1, 1, {length}, {steps}, {row_words}"
        parts.append(f"static const struct SymbexBool1D LB_{name} = {{{common}, WB_{name}, TB_{name}, 0, 0}};\n"
                     f"static const struct SymbexBool1D LI_{name} = {{{common}, WB_{name}, TI_{name}, 0, WI_{name}}};\n")
        runs += [f'run("{name}", "lib_bits", &LB_{name}, X_{name}, 0);', f'run("{name}", "lib_i8", &LI_{name}, X_{name}, 0);',
                 f'run("{name}", "mac16_bits", &LB_{name}, X_{name}, 1);', f'run("{name}", "mac16_i8", &LI_{name}, X_{name}, 1);',
                 f'run("{name}", "mac16f_bits", &LB_{name}, X_{name}, 2);', f'run("{name}", "mac16f_i8", &LI_{name}, X_{name}, 2);']
        total = length * cin
        xbuf, xin = max(xbuf, total + 16), max(xin, total + 16)
        fbuf = max(fbuf, 4 * (-(-n // 4)) + 16)
        rows16 = max(rows16, cout * (4 * (-(-n // 4)) + 4))
        sums, outw = max(sums, steps + 2), max(outw, (steps * cout + 31) // 32 + 2)
        work = max(work, max(4 * (8 * ((total + 31) // 32 + 1) + 8 * row_words), 32 * row_words))
    head = (f"#define XBUF {xbuf}\n#define FBUF {fbuf}\n#define SUMS {sums}\n#define XIN {xin}\n#define WORK {work}\n"
            f"#define OUTW {outw}\n#define ROWS16 {rows16}\n#define RUN_ALL {' '.join(runs)}\n")
    with open(path, "w") as f:
        f.write("/* generated by conv1d_first_mac16_bench.py */\n#include <stdint.h>\n"
                '#include "layers/conv/symbex_bool1d.h"\n' + head + "".join(parts))


LIB_FILES = {"symbex_bool1d.c": ("layers", "conv", "symbex_bool1d.c"), "symbex_bool.c": ("layers", "conv", "symbex_bool.c"),
             "symbex_and.c": ("ops", "symbex_and.c"), "hal_generic.c": ("hal", "generic", "symbex_hal_impl.c")}


def write_project(project, port):
    src = os.path.join(project, "src")
    if os.path.isdir(src):
        shutil.rmtree(src)
    os.makedirs(src)
    w = lambda name, text: open(os.path.join(project, name), "w").write(text)
    shutil.copytree(os.path.join(LIB, "include"), os.path.join(src, "include"))
    for name, rel in LIB_FILES.items():
        shutil.copy(os.path.join(LIB, "src", *rel), os.path.join(src, name))
    write_data(os.path.join(src, "bench_data.h"))
    w("platformio.ini", f"[env:esp32]\nplatform = espressif32\nboard = {BOARDS['esp32']}\nframework = espidf\n"
                        f"monitor_speed = 115200\nupload_port = {port}\n")
    for f in os.listdir(project):
        if f.startswith("sdkconfig") and f != "sdkconfig.defaults":
            os.remove(os.path.join(project, f))
    w("sdkconfig.defaults", "CONFIG_COMPILER_OPTIMIZATION_PERF=y\nCONFIG_ESP_DEFAULT_CPU_FREQ_MHZ_240=y\n"
                            "CONFIG_ESP32_DEFAULT_CPU_FREQ_240=y\nCONFIG_ESP_MAIN_TASK_STACK_SIZE=16384\n"
                            "CONFIG_ESP_TASK_WDT_EN=n\n")
    w("CMakeLists.txt", "cmake_minimum_required(VERSION 3.16.0)\ninclude($ENV{IDF_PATH}/tools/cmake/project.cmake)\n"
                        "project(conv1d_first_mac16_bench)\n")
    w("src/CMakeLists.txt", 'idf_component_register(SRCS "main.c" "mac16_dot.S" ' + " ".join(f'"{n}"' for n in LIB_FILES)
                            + ' INCLUDE_DIRS "." "include")\n')
    w("src/main.c", FIRMWARE)
    w("src/mac16_dot.S", ASM)


def read_results(port):
    s = open_port(port, 115200, reset="rts")
    rows, ready, t0 = {}, False, time.time()
    while time.time() - t0 < 120:
        line = s.readline().decode(errors="replace").strip()
        if line == "MAC16 BENCH ready":
            ready, rows = True, {}
        elif ready and line.startswith("R:"):
            shape, method, cyc, ok, ones = line[2:].split("|")
            rows.setdefault(shape, {})[method] = dict(cycles=int(cyc), ms=int(cyc) / 240e3, exact=ok == "1",
                                                      ones=int(ones))
        elif ready and line == "DONE":
            s.close()
            return rows
    s.close()
    sys.exit("[X] no results from the board in 120 s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="/dev/ttyUSB1")
    ap.add_argument("--no-upload", action="store_true", help="the firmware is already on the board")
    a = ap.parse_args()
    project = os.path.join(HERE, "runs", "conv1d_first_mac16")
    if not a.no_upload:
        os.makedirs(project, exist_ok=True)
        write_project(project, a.port)
        flash(project, verbose=False, what="MAC16 first layer bench")
    rows = read_results(a.port)
    expected = len(SHAPES) * len(METHODS)
    got = sum(len(v) for v in rows.values())
    if got != expected:
        sys.exit(f"[X] {got} result lines, expected {expected} (lost serial lines?): not saved")
    print(f"{'shape':10s} " + " ".join(f"{m:>11s}" for m in METHODS) + "   fused vs lib: bits / i8   exact")
    for shape, r in rows.items():
        ok = all(v["exact"] for v in r.values())
        print(f"{shape:10s} " + " ".join(f"{r[m]['ms']:9.3f}ms" for m in METHODS)
              + f"   {r['lib_bits']['cycles'] / r['mac16f_bits']['cycles']:5.2f}x / "
              f"{r['lib_i8']['cycles'] / r['mac16f_i8']['cycles']:5.2f}x   {'yes' if ok else 'NO'}")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    out = os.path.join(HERE, "results", "conv1d_first_mac16_bench_esp32.json")
    if os.path.exists(out):
        out = out.replace(".json", time.strftime("_%Y%m%d_%H%M%S.json"))
    with open(out, "w") as f:
        json.dump(dict(board="esp32", mhz=240, reps="best of 7", weights="flash", shapes=SHAPES, results=rows), f,
                  indent=1)
    print(f"[OK] {out}")


if __name__ == "__main__":
    main()
