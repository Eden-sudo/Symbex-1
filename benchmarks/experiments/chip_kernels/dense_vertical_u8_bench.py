"""
dense_vertical_u8_bench.py -- the vertical dense kernel (dense_vertical_bench.py) for an 8-BIT first layer (H4 of
LOGBOOK_first_layer.md): can a uint8 input x 1-bit weights layer run vertically, without changing the model?

The first layer of an MLP with a uint8 input (bit 1 of a weight = +1):
    raw_n = sum_i x_i (+-1) = 2 P_n - T,   P_n = sum_{w_ni = 1} x_i,   T = sum_i x_i
and P_n = sum_b 2^b c_nb with c_nb = count(plane_b AND w_n), plane_b = bit b of every pixel. So the vertical kernel
counts each of the 8 input planes (the inputs that are 1 in that plane, 128 neurons per register), and adds each
count, shifted by b, into a bit-sliced accumulator (EPU planes per group of 128 neurons). The threshold is the same
3-operand trick as the 1-bit kernel, wider:
    out_n = bit EPU of 2 P_n + (2^(EPU-1) - T) + (2^(EPU-1) - thr_n)   (EPU = 20: n_in up to 2056)
The input is packed u8 -> 8 planes once per call (an 8 x 8 bit transpose per 8 pixels); "vpack" times that step
alone, "vertical8" includes it. Only the plane bits that are 1 cost anything: zero pixels (Fashion's background)
are free.

Methods (every one checked against a plain C reference on the chip, output bits, image by image):
    u8         symbex_dense_input_u8_bits (the library's XNOR first layer)
    and_u8     symbex_and_input_u8 + symbex_dense_threshold (the AND first layer; PIE multiplier on the S3)
    planes8    symbex_dense_input_u8_planes_bits with k = 8 (bit planes, row by row)
    vpack      the u8 -> planes packing alone (no output, not checked)
    vertical8  this kernel (packing + 8 plane counts + shifted adds + threshold)
Shapes: Digits 64 -> 256 (the 8-bit ladder network), Fashion 784 -> 128 (its first layer). Real images (4 validation
images of Digits, 4 training images of Fashion: timing only, no accuracy), random +-1 weights, thresholds around the
scores of the first image.

    python dense_vertical_u8_bench.py --host                                 # exactness on this PC
    python dense_vertical_u8_bench.py --port /dev/ttyACM0                    # ESP32-S3, weights in flash
    python dense_vertical_u8_bench.py --port /dev/ttyACM0 --weights ram
    python dense_vertical_u8_bench.py --board esp32 --port /dev/ttyUSB0
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dense_short_bench import TICKS, c_array, copy_lib, flash, open_port, RESET  # noqa: E402
from dense_vertical_bench import VERTICAL_C, pack_rows, planes_of, write_project  # noqa: E402

DATA = os.path.join(HERE, "..", "..", "data")
SHAPES = [("digits", 64, 256), ("fashion", 784, 128)]
N_IMG = 4
EPU = 20                                  # accumulator / threshold planes: 2 P < 2^20 and T, |thr| < 2^19

U8_C = r"""
/* ================= the 8-bit input: packing and the shifted accumulation ================= */
#define EPU 20
#ifndef U8_MARK
#define U8_MARK(k) ((void)0)                   /* part marks: after the packing (1), after the counts (2) */
#endif
static uint32_t xpl[8][VERT_MAX_IN / 32 + 1] __attribute__((aligned(16)));   /* plane b: bit b of every input */
static vplane_t acc[VERT_MAX_GROUPS][EPU], c8[16], scu[EPU];

/* 8 pixels -> one byte per plane (bit k of byte b = bit b of pixel k): an 8 x 8 bit transpose (Hacker's Delight
   transpose8, rows loaded in reverse so pixel k lands on bit k) */
SYMBEX_FAST_CODE static void pack_u8(const uint8_t* x, int n_in) {
    uint8_t* p[8];
    for (int b = 0; b < 8; b++) p[b] = (uint8_t*)xpl[b];
    for (int j = 0; j < n_in / 8; j++, x += 8) {
        uint32_t y = ((uint32_t)x[3] << 24) | ((uint32_t)x[2] << 16) | ((uint32_t)x[1] << 8) | x[0];
        uint32_t z = ((uint32_t)x[7] << 24) | ((uint32_t)x[6] << 16) | ((uint32_t)x[5] << 8) | x[4];
        uint32_t t;
        t = (z ^ (z >> 7)) & 0x00AA00AAu; z = z ^ t ^ (t << 7);
        t = (y ^ (y >> 7)) & 0x00AA00AAu; y = y ^ t ^ (t << 7);
        t = (z ^ (z >> 14)) & 0x0000CCCCu; z = z ^ t ^ (t << 14);
        t = (y ^ (y >> 14)) & 0x0000CCCCu; y = y ^ t ^ (t << 14);
        t = (z & 0xF0F0F0F0u) | ((y >> 4) & 0x0F0F0F0Fu);
        y = ((z << 4) & 0xF0F0F0F0u) | (y & 0x0F0F0F0Fu);
        z = t;
        p[7][j] = (uint8_t)(z >> 24); p[6][j] = (uint8_t)(z >> 16); p[5][j] = (uint8_t)(z >> 8); p[4][j] = (uint8_t)z;
        p[3][j] = (uint8_t)(y >> 24); p[2][j] = (uint8_t)(y >> 16); p[1][j] = (uint8_t)(y >> 8); p[0][j] = (uint8_t)y;
    }
}

/* acc += c << off, nc count planes, carry stopped as soon as it is zero in a word */
SYMBEX_FAST_CODE static void add_shift(vplane_t* a, const vplane_t* c, int nc, int off) {
    for (int w = 0; w < 4; w++) {
        uint32_t carry = 0;
        int j = 0;
        for (; j < nc; j++) {
            const uint32_t u = a[off + j].w[w], v = c[j].w[w], s = u ^ v;
            a[off + j].w[w] = s ^ carry;
            carry = (u & v) | (s & carry);
        }
        for (j += off; carry && j < EPU; j++) {
            const uint32_t u = a[j].w[w];
            a[j].w[w] = u ^ carry;
            carry &= u;
        }
    }
}

/* bit ep of a + b + x (ep planes each): the portable 3-operand add of dense_vertical_bench.py, any width */
SYMBEX_FAST_CODE static void epilogue_n(const vplane_t* a, const vplane_t* b, const vplane_t* x, vplane_t* out, int ep) {
    for (int w = 0; w < 4; w++) {
        uint32_t chain = 0, kin = 0;
        for (int i = 0; i < ep; i++) {
            const uint32_t A = a[i].w[w], B = b[i].w[w], X = x[i].w[w], ab = A ^ B, s = ab ^ X;
            const uint32_t kout = (A & B) | (ab & X);
            chain = (s & kin) | ((s ^ kin) & chain);
            kin = kout;
        }
        out->w[w] = kin ^ chain;
    }
}

/* x: n_in uint8 (n_in a multiple of 8); wt: G groups of n_in + 1 planes; e: G x EPU planes of 2^19 - thr */
SYMBEX_FAST_CODE static void dense_vertical_u8(const uint8_t* x, int n_in, int groups, const vplane_t* wt,
                                               const vplane_t* e, uint32_t* out) {
    pack_u8(x, n_in);
    U8_MARK(1);
    memset(acc, 0, (size_t)groups * sizeof acc[0]);
    struct VCount S; S.ba = ba; S.bb = bb;
    uint32_t total = 0;
    for (int b = 0; b < 8; b++) {
        uint32_t start;
        const int n = make_list(xpl[b], n_in, LT, list_buf + 1, &start), g8 = (n + 7) >> 3;
#ifdef U8_COUNT_ONES
        vert_ones += (uint32_t)n;
#endif
        if (!n) continue;
        total += (uint32_t)n << b;
        int nc = 0;
        while ((1 << nc) <= n) nc++;                                 /* planes of a count <= n */
        for (int g = 0; g < groups; g++) {
            zero3(&S);
            hs_gather(&S, (const uint8_t*)(wt + (uint32_t)g * (n_in + 1)) + start, list_buf + 1, g8, ba);
            count_finish(&S, g8, c8, nc);
            add_shift(acc[g], c8, nc, b + 1);                       /* 2 P: one place up */
        }
    }
#ifdef U8_COUNT_ONES
    vert_calls++;
#endif
    U8_MARK(2);
    const uint32_t t = (1u << (EPU - 1)) - total;                   /* 2^19 - T: the same in every lane */
    for (int i = 0; i < EPU; i++) { const uint32_t v = ((t >> i) & 1u) ? 0xFFFFFFFFu : 0u; scu[i].w[0] = scu[i].w[1] = scu[i].w[2] = scu[i].w[3] = v; }
    for (int g = 0; g < groups; g++) epilogue_n(scu, e + g * EPU, acc[g], (vplane_t*)(out + 4 * g), EPU);
}
"""

FIRMWARE = r"""
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#if defined(ESP_PLATFORM)
#include "sdkconfig.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_cpu.h"
#define NOW() ((uint32_t)esp_cpu_get_cycle_count())
#define OUT printf
#define INNER 1
#define SCALE 1
#elif defined(SYMBEX_HOST)
#include <time.h>
static uint32_t host_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint32_t)(t.tv_sec * 1000000000ull + t.tv_nsec); }
#define NOW() host_ns()
#define OUT printf
#define INNER 1
#define SCALE 1
#else
#include <Arduino.h>
#define NOW() ((uint32_t)micros())
#define OUT Serial.printf
#define INNER 32
#define SCALE 1000
#endif
#include "hal/symbex_hal.h"
#include "layers/dense/symbex_dense.h"
#include "ops/symbex_and.h"

#include "bench_data.h"
#define VERT_MAX_IN MAX_IN
#define VERT_MAX_GROUPS MAX_GROUPS
#define U8_COUNT_ONES
""" + VERTICAL_C + U8_C + r"""
/* ================= timing and checks ================= */
#define REPS 7
static uint8_t xin[MAX_IN] __attribute__((aligned(16)));
static uint8_t work[MAX_STRIDE * 32] __attribute__((aligned(16)));
static uint32_t planes[8 * ((MAX_IN + 31) / 32)] __attribute__((aligned(16)));
static uint32_t bits[MAX_GROUPS * 4] __attribute__((aligned(16))), ref_bits[MAX_GROUPS * 4];
static int32_t raw[MAX_OUT];
static int cs;

static void run_u8(void) { symbex_dense_input_u8_bits(xin, THRS[cs], bits, &LAYERS[cs]); }
static void run_and(void) {
    const struct SymbexLayerData* L = &LAYERS[cs];
    symbex_and_input_u8(xin, L->in_features, WA[cs], STRIDE[cs], L->out_features, work, raw);
    symbex_dense_threshold(raw, THRS[cs], bits, L->out_features);
}
static void run_planes(void) { symbex_dense_input_u8_planes_bits(xin, 8, planes, THRS[cs], bits, &LAYERS[cs]); }
static void run_pack(void) { pack_u8(xin, LAYERS[cs].in_features); }
static void run_vertical(void) { dense_vertical_u8(xin, LAYERS[cs].in_features, (LAYERS[cs].out_features + 127) / 128, (const vplane_t*)WT[cs], (const vplane_t*)EV[cs], bits); }

static uint32_t best(void (*f)(void)) {
    uint32_t b = 0xFFFFFFFFu;
    for (int r = 0; r < REPS; r++) {
        const uint32_t t0 = NOW();
        for (int k = 0; k < INNER; k++) f();
        const uint32_t t = (NOW() - t0) * SCALE / INNER;
        if (t < b) b = t;
    }
    return b;
}
static void reference(void) {
    const struct SymbexLayerData* L = &LAYERS[cs];
    const int words = (L->in_features + 31) / 32;
    memset(ref_bits, 0, sizeof ref_bits);
    for (int n = 0; n < L->out_features; n++) {
        int32_t s = 0;
        for (int i = 0; i < L->in_features; i++)
            s += ((L->weights[n * words + i / 32] >> (i % 32)) & 1u) ? (int32_t)xin[i] : -(int32_t)xin[i];
        if (s >= THRS[cs][n]) ref_bits[n / 32] |= 1u << (n % 32);
    }
}
static int same(void) {
    const int n_out = LAYERS[cs].out_features;
    for (int n = 0; n < n_out; n++) if (((bits[n / 32] ^ ref_bits[n / 32]) >> (n % 32)) & 1u) return 0;
    return 1;
}
/* the packing checked bit by bit against the pixels */
static int pack_ok(void) {
    const int n_in = LAYERS[cs].in_features;
    for (int i = 0; i < n_in; i++)
        for (int b = 0; b < 8; b++)
            if ((((xpl[b][i / 32] >> (i % 32)) & 1u) != ((xin[i] >> b) & 1u))) return 0;
    return 1;
}

static void bench_once(void) {
    OUT("DENSE VERTICAL U8 BENCH ready (%s)\n", WHERE);
    list_table(LT);
    for (cs = 0; cs < N_SHAPES; cs++)
        for (int im = 0; im < N_IMG; im++) {
            const int n_in = LAYERS[cs].in_features, n_out = LAYERS[cs].out_features;
            memcpy(xin, IMGS[cs][im], (size_t)n_in);
            reference();
            uint32_t c;
            memset(bits, 0, sizeof bits); c = best(run_u8);
            OUT("R:%d|%d|%d|u8|%lu|%d|0\n", n_in, n_out, im, (unsigned long)c, same());
            memset(bits, 0, sizeof bits); c = best(run_and);
            OUT("R:%d|%d|%d|and_u8|%lu|%d|0\n", n_in, n_out, im, (unsigned long)c, same());
            memset(bits, 0, sizeof bits); c = best(run_planes);
            OUT("R:%d|%d|%d|planes8|%lu|%d|0\n", n_in, n_out, im, (unsigned long)c, same());
            c = best(run_pack);
            OUT("R:%d|%d|%d|vpack|%lu|%d|0\n", n_in, n_out, im, (unsigned long)c, pack_ok());
            memset(bits, 0, sizeof bits); vert_ones = 0; vert_calls = 0; c = best(run_vertical);
            OUT("R:%d|%d|%d|vertical8|%lu|%d|%lu\n", n_in, n_out, im, (unsigned long)c, same(),
                (unsigned long)(vert_ones / (vert_calls ? vert_calls : 1)));
        }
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


def images(name):
    """N_IMG real uint8 images, flattened"""
    if name == "digits":
        x = np.load(os.path.join(DATA, "digits", "x.npy")).reshape(-1, 64)
        val = np.load(os.path.join(DATA, "digits", "val.npy"))
        return x[val][:N_IMG].astype(np.int64)
    raw = open(os.path.join(DATA, "fashionmnist", "FashionMNIST", "raw", "train-images-idx3-ubyte"), "rb").read()
    return np.frombuffer(raw[16:16 + N_IMG * 784], np.uint8).reshape(N_IMG, 784).astype(np.int64)


def write_data(path, where, weights="flash"):
    rng = np.random.default_rng(2026)
    const = weights == "flash"
    bias = 1 << (EPU - 1)
    max_in, max_out = max(s[1] for s in SHAPES), max(s[2] for s in SHAPES)
    strides = [((n_in + 31) // 32 + 3) // 4 * 4 for _, n_in, _ in SHAPES]
    with open(path, "w") as f:
        f.write(f"#pragma once\n#define WHERE \"{where}\"\n#define N_SHAPES {len(SHAPES)}\n#define N_IMG {N_IMG}\n"
                f"#define MAX_IN {max_in}\n#define MAX_OUT {max_out}\n#define MAX_GROUPS {(max_out + 127) // 128}\n"
                f"#define MAX_STRIDE {max(strides)}\n")
        for s, (name, n_in, n_out) in enumerate(SHAPES):
            assert n_in % 8 == 0 and 255 * n_in + 1 < bias
            groups = (n_out + 127) // 128
            b = rng.integers(0, 2, (n_out, n_in))                             # weight bits, 1 = +1
            w = pack_rows(b)
            f.write(c_array("uint32_t", f"W{s}", w, const, 8))
            wa = np.zeros((n_out, strides[s]), np.uint64)                     # AND rows padded to 16 bytes
            wa[:, :w.shape[1]] = w
            f.write(c_array("uint32_t", f"WA{s}", wa, const, 8))
            xs = images(name)
            for k, x in enumerate(xs):
                f.write(c_array("uint8_t", f"X{s}_{k}", x, True, 32))
            score = ((2 * b - 1) * xs[0]).sum(1)                              # thresholds around the first image
            lim = 255 * n_in + 1
            thr = np.clip(score + rng.integers(-255, 256, n_out), -lim, lim)
            f.write(c_array("int32_t", f"T{s}", thr, const))
            lanes = np.zeros((groups * 128, n_in + 1), np.int64)
            lanes[:n_out, :n_in] = b
            wt = np.concatenate([planes_of(lanes[g * 128:(g + 1) * 128]) for g in range(groups)])
            f.write(c_array("uint32_t", f"WT{s}", wt, const, 8))
            e = np.full(groups * 128, lim, np.int64)                           # padding lanes: never 1
            e[:n_out] = thr
            v = bias - e
            assert v.min() >= 0 and v.max() < 2 * bias
            ep = np.stack([(v >> i) & 1 for i in range(EPU)])
            ev = np.concatenate([planes_of(ep[:, g * 128:(g + 1) * 128].T) for g in range(groups)])
            f.write(c_array("uint32_t", f"EV{s}", ev, const, 8))
        f.write("static const struct SymbexLayerData LAYERS[N_SHAPES] = {"
                + ", ".join(f"{{{i}, {o}, 1, W{s}}}" for s, (_, i, o) in enumerate(SHAPES)) + "};\n")
        f.write(f"static const uint16_t STRIDE[N_SHAPES] = {{{', '.join(map(str, strides))}}};\n")
        for name, ctype in (("T", "int32_t"), ("WA", "uint32_t"), ("WT", "uint32_t"), ("EV", "uint32_t")):
            arr = "THRS" if name == "T" else name
            f.write(f"static const {ctype}* const {arr}[N_SHAPES] = {{"
                    + ", ".join(f"{name}{s}" for s in range(len(SHAPES))) + "};\n")
        f.write("static const uint8_t* const IMGS[N_SHAPES][N_IMG] = {"
                + ", ".join("{" + ", ".join(f"X{s}_{k}" for k in range(N_IMG)) + "}" for s in range(len(SHAPES)))
                + "};\n")
    return where


def parse(lines):
    rows = []
    for line in lines:
        if line.startswith("R:"):
            n_in, n_out, im, m, t, ok, ones = line[2:].split("|")
            rows.append(dict(n_in=int(n_in), n_out=int(n_out), image=int(im), method=m, t=int(t), ok=ok == "1",
                             plane_ones=int(ones)))
    return rows


def read_results(port, board, where):
    import time
    s = open_port(port, 115200, reset=RESET[board])
    lines, ready, t0 = [], False, time.time()
    while time.time() - t0 < 120:
        line = s.readline().decode(errors="replace").strip()
        if "DENSE VERTICAL U8 BENCH ready" in line:
            if f"({where})" not in line:
                s.close()
                sys.exit(f"[X] the board runs another firmware: {line!r}, expected {where}")
            ready, lines = True, []
        elif ready and line.startswith("R:"):
            lines.append(line)
        elif ready and line == "DONE":
            s.close()
            return parse(lines)
    s.close()
    sys.exit("[X] no results from the board in 120 s")


def table(rows, unit, per_us):
    """mean over the images per shape and method"""
    print(f"  {'shape':<11}{'method':<11}{unit:>10}{'us':>9}{'u8 / it':>9}  plane ones  equal")
    for _, n_in, n_out in SHAPES:
        sel = [r for r in rows if r["n_in"] == n_in and r["n_out"] == n_out]
        base = np.mean([r["t"] for r in sel if r["method"] == "u8"])
        for m in ("u8", "and_u8", "planes8", "vpack", "vertical8"):
            rs = [r for r in sel if r["method"] == m]
            t = np.mean([r["t"] for r in rs])
            ones = f"{np.mean([r['plane_ones'] for r in rs]):.0f}" if m == "vertical8" else ""
            print(f"  {f'{n_in}->{n_out}':<11}{m:<11}{t:>10.0f}{t / per_us:>9.2f}{base / t:>8.2f}x  {ones:>10}"
                  f"  {'OK' if all(r['ok'] for r in rs) else 'NO'}")


def host():
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "src")
        os.makedirs(src)
        files, get = copy_lib(src, None)
        for name, rel in files.items():
            open(os.path.join(src, name), "wb").write(get(os.path.join("src", *rel)))
        write_data(os.path.join(src, "bench_data.h"), "weights in flash")
        open(os.path.join(src, "main.c"), "w").write(FIRMWARE)
        exe = os.path.join(d, "bench")
        subprocess.run(["gcc", "-O2", "-DSYMBEX_HOST", "-I", src, "-I", os.path.join(src, "include"), "-o", exe,
                        os.path.join(src, "main.c")] + [os.path.join(src, n) for n in files], check=True)
        rows = parse(subprocess.run([exe], check=True, capture_output=True, text=True).stdout.splitlines())
    table(rows, "ns", 1000)
    if not rows or not all(r["ok"] for r in rows):
        sys.exit("[X] a method differs from its reference")
    print("[*] every method equals the reference on this PC")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--board", choices=sorted(TICKS), default="s3")
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--weights", choices=["flash", "ram"], default="flash", help="where the weights and thresholds are")
    ap.add_argument("--no-upload", action="store_true", help="the firmware is already on the board")
    ap.add_argument("--host", action="store_true", help="build and run on this PC (gcc, portable C): the exactness check")
    a = ap.parse_args()
    if a.host:
        return host()
    tag = a.board + ("_wram" if a.weights == "ram" else "")
    path = os.path.join(HERE, "results", f"dense_vertical_u8_bench_{tag}.json")
    if os.path.exists(path):
        sys.exit(f"[X] {path} exists: results are never overwritten")
    project = os.path.join(HERE, "runs", f"dense_vertical_u8_bench_{tag}")
    where = f"weights in {a.weights}"
    if not a.no_upload:
        write_project(project, a.port, a.board, a.weights, firmware=FIRMWARE, name="dense_vertical_u8_bench",
                      write_files=lambda src: write_data(os.path.join(src, "bench_data.h"), where, a.weights))
        flash(project, verbose=False, what=where)
    rows = read_results(a.port, a.board, where)
    unit, per_us = TICKS[a.board]
    print(f"\n{a.board}, {where} (best of 7, mean over {N_IMG} images)")
    table(rows, unit, per_us)
    if not all(r["ok"] for r in rows):
        sys.exit("[X] a method differs from its reference: the times are not trusted")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(path, "w") as f:
        json.dump(dict(board=a.board, weights=a.weights, reps="best of 7", unit=unit,
                       rows=[dict(r, us=round(r["t"] / per_us, 3)) for r in rows]), f, indent=1)
    print(f"[*] -> {path}")


if __name__ == "__main__":
    main()
