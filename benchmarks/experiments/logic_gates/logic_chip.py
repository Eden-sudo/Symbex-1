"""
logic_chip.py -- a trained gate network (DiffLogic) and the usual binary MLP (XNOR) on the chips: same input bits,
time per image, flash, RAM, and every class score equal to the integer simulation, image by image.

Takes a model saved by difflogic_repro.py (runs/models/<name>_s<seed>.pt) and:
  1. exports it to C (logic_model.h): logic = one 32-bit word per neuron (input a: 14 bits, input b: 14 bits, the
     gate's truth table: 4 bits); xnor = lib_symbex 1-bit dense layers, BatchNorm -> sign folded into an int32
     threshold, the last BatchNorm into an integer scale and offset per class (Q fixed point).
  2. scores the integer simulation in Python on N validation images (raw uint8 pixels, binarized in C) and builds the
     same C on the PC: every class score must be equal (100 %), otherwise it stops.
  3. --board: the same C on a chip, weights and images in flash (const), and checks the scores again.

    python logic_chip.py runs/models/mnist_all_s43.pt                         # PC only
    python logic_chip.py runs/models/mnist_all_s43.pt --board esp32 --port /dev/ttyUSB0
    python logic_chip.py runs/models/mnist_xnor_h190x2_s43.pt --board s3 --port /dev/ttyACM0
    python logic_chip.py ... --board pico2_arm --port /dev/ttyACM1           # Cortex-M33 (pico2_riscv: Hazard3)
    python logic_chip.py runs/models/mnist_all_wxs_s42.pt --engine seed       # wiring A: regenerated in C
    python logic_chip.py runs/models/mnist_all_wal_s42.pt --engine aligned    # wiring B: 32 neurons per word pair

Logic inference, one image: pixels -> input bytes (0 / 1, one per input bit), then each neuron reads its two inputs
and its truth table: out = (word >> (28 + a + 2 b)) & 1; activations one byte each, two buffers of the widest layer;
class score = ones in its group of the last layer (GroupSum; tau does not change the argmax). XNOR inference: pixels ->
packed input bits, symbex_dense_forward_bits per hidden layer, symbex_dense_forward + scale / offset for the classes.

Results: results/chip/<model>_<board>[_wram].json (PC: results/chip/<model>_pc.json; --weights ram: the model in RAM). Times: every image timed alone
(cycles on the ESP32 boards, micros() on the Pico 2), mean and min over the images.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
LIB = os.path.join(REPO, "Symbex1_PIO", "lib", "lib_symbex")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "tools"))
import difflogic_repro as dl  # noqa: E402

LIB_FILES = {"symbex_dense.c": ("layers", "dense", "symbex_dense.c"), "symbex_and.c": ("ops", "symbex_and.c"),
             "hal_generic.c": ("hal", "generic", "symbex_hal_impl.c")}
BOARD_HAL = {"s3": ("hal_s3.c", ("hal", "esp32s3", "symbex_hal_impl.c")),
             "pico2_arm": ("hal_rp2350.c", ("hal", "rp2350", "symbex_hal_impl.c")),
             "pico2_riscv": ("hal_rp2350.c", ("hal", "rp2350", "symbex_hal_impl.c"))}
TICKS = {"s3": ("cycles", 240.0), "esp32": ("cycles", 240.0), "pico2_arm": ("us", 1.0), "pico2_riscv": ("us", 1.0)}
RESET = {"s3": "usb", "esp32": "rts", "pico2_arm": "pico", "pico2_riscv": "pico"}
Q = 12                                                     # fixed point of the XNOR class scale / offset


# ---------------------------------------------------------------- model -> integer arrays

def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    info = ck["info"]
    if info["model"] == "logic":
        cfg = dl.DATA[info["data"]]
        net = dl.LogicNet(tuple(ck["gates"]), torch.Generator().manual_seed(0), n_in=info["n_input_bits"],
                          width=info["width"], layers=info["layers"], tau=cfg["tau"],
                          wiring=info.get("wiring", "random"), seed=info["seed"])
    else:
        net = dl.XnorMLP(info["n_input_bits"], info["width"], info["layers"], 10)
    net.load_state_dict(ck["state"])
    return net.eval(), info


def u8_thresholds(thresholds):
    """x = u8 / 255 > t (float32, as binarize does) <=> u8 >= the returned value, checked on all 256 values"""
    x = torch.arange(256, dtype=torch.float32) / 255.0
    out = []
    for t in thresholds:
        bits = (x > torch.tensor(t)).numpy()
        k = int(np.argmax(bits)) if bits.any() else 256
        assert (bits == (np.arange(256) >= k)).all()
        out.append(k)
    return out


def truth_table(coef):
    """c0 + c1 a + c2 b + c3 ab -> 4 bits, bit (a + 2 b) = the gate's output"""
    c0, c1, c2, c3 = coef
    tt = 0
    for a in (0, 1):
        for b in (0, 1):
            v = c0 + c1 * a + c2 * b + c3 * a * b
            assert v in (0, 1)
            tt |= int(v) << (a + 2 * b)
    return tt


def export_logic(net):
    layers = []
    for layer in net.layers:
        ia, ib = layer.ia.numpy().astype(np.int64), layer.ib.numpy().astype(np.int64)
        assert ia.max() < 1 << 14 and ib.max() < 1 << 14
        tts = np.array([truth_table(c) for c in layer.coef.tolist()], np.int64)[layer.w.argmax(1).numpy()]
        layers.append((ia | (ib << 14) | (tts << 28)).astype(np.uint32))
    return layers


def export_sorted(layers, padded, classes=10):
    """the engines bits / batch32: each layer's neurons sorted by gate (the last layer by class, then gate: the
    class groups stay whole), so a run of neurons shares one word operation; the next layer's input indices are
    renumbered to match. padded (bits engine): every gate run of a hidden layer starts on a new 32-bit word.
    Returns per layer (words, counts per gate [16] or per class and gate [classes * 16], slots = output positions)."""
    out, remap = [], None
    for l, L in enumerate(layers):
        L = L.astype(np.int64)
        ia, ib, tt = L & 0x3FFF, (L >> 14) & 0x3FFF, L >> 28
        if remap is not None:
            ia, ib = remap[ia], remap[ib]
        n, last = len(L), l == len(layers) - 1
        key = (np.arange(n) // (n // classes)) * 16 + tt if last else tt
        order = np.argsort(key, kind="stable")
        counts = np.bincount(key, minlength=16 * classes if last else 16)
        rank = np.arange(n) - np.repeat(np.cumsum(counts) - counts, counts)          # position inside its run
        if padded and not last:
            base = 32 * (np.cumsum((counts + 31) // 32) - (counts + 31) // 32)
            pos, slots = base[key[order]] + rank, int(32 * ((counts + 31) // 32).sum())
        else:
            pos, slots = np.arange(n), n
        new = np.empty(n, np.int64)
        new[order] = pos
        assert max(ia.max(), ib.max()) < 1 << 14 and slots <= 1 << 14
        out.append(((ia[order] | (ib[order] << 14) | (tt[order] << 28)).astype(np.uint32), counts, slots))
        remap = new
    return out


def export_seed(layers, info):
    """engine seed (wiring A): per layer the start state of the xorshift32 stream and the 4-bit gates packed two per
    byte (neuron n in bits 4 (n & 1) of byte n >> 1); checks that the stream gives back the model's wiring"""
    out = []
    for l, L in enumerate(layers):
        L = L.astype(np.int64)
        n_in = info["n_input_bits"] if l == 0 else info["width"]
        ia, ib = dl.wiring_xorshift(n_in, len(L), dl.xorshift_state(info["seed"], l))
        assert (ia.numpy() == (L & 0x3FFF)).all() and (ib.numpy() == ((L >> 14) & 0x3FFF)).all(), "not xorshift wiring"
        tt = L >> 28
        out.append((dl.xorshift_state(info["seed"], l), n_in, (tt[0::2] | (tt[1::2] << 4)).astype(np.uint8)))
    return out


def export_aligned(net, layers):
    """engine aligned (wiring B): per layer and group of 32 neurons the word indices u, v (uint16), the rotation r
    (uint8) and the gates as 4 masks T0..T3 (bit j of Tk = neuron j's output for inputs (a, b) = (k & 1, k >> 1));
    checks that the masks and words give back each neuron's wiring and truth table"""
    out = []
    for layer, L in zip(net.layers, layers):
        L = L.astype(np.int64)
        u, v, r = (getattr(layer, k).numpy().astype(np.int64) for k in ("u", "v", "r"))
        j = np.arange(32)
        assert ((32 * u[:, None] + j).ravel() == (L & 0x3FFF)).all()
        assert ((32 * v[:, None] + (j + r[:, None]) % 32).ravel() == ((L >> 14) & 0x3FFF)).all()
        tt = (L >> 28).reshape(-1, 32)
        masks = np.stack([(((tt >> k) & 1) << j).sum(1) for k in range(4)], 1).astype(np.uint32)   # (groups, 4)
        out.append((u.astype(np.uint16), v.astype(np.uint16), r.astype(np.uint8), masks.ravel()))
    return out


def pack_bits(b):
    """(..., n) 0 / 1 -> (..., ceil(n / 32)) uint32, bit i of word i // 32 = element i"""
    n = b.shape[-1]
    words = (n + 31) // 32
    pad = np.zeros(b.shape[:-1] + (words * 32,), np.uint64)
    pad[..., :n] = b
    return (pad.reshape(b.shape[:-1] + (words, 32)) << np.arange(32, dtype=np.uint64)).sum(-1).astype(np.uint32)


def export_xnor(net):
    """hidden layers: (packed weights, int32 thresholds); last: (packed weights, int32 scale, int32 offset)"""
    out = []
    n = len(net.fc)
    for k, (fc, bn) in enumerate(zip(net.fc, net.bn)):
        w = (fc.weight.detach().numpy() >= 0).astype(np.int64)        # 1 = +1 (the STE's sign: x >= 0 -> +1)
        g = bn.weight.detach().double().numpy()
        beta = bn.bias.detach().double().numpy()
        mu = bn.running_mean.double().numpy()
        s = np.sqrt(bn.running_var.double().numpy() + bn.eps)
        if k < n - 1:
            thr = np.zeros(len(g), np.int64)
            for j in range(len(g)):
                if g[j] == 0:
                    thr[j] = -(2 ** 31) if beta[j] >= 0 else 2 ** 31 - 1
                elif g[j] > 0:                                          # y >= mu - beta s / g
                    thr[j] = math.ceil(mu[j] - beta[j] * s[j] / g[j])
                else:                                                   # y <= ...: flip the neuron's weights
                    w[j] = 1 - w[j]
                    thr[j] = math.ceil(-(mu[j] - beta[j] * s[j] / g[j]))
            out.append((pack_bits(w), np.clip(thr, -(2 ** 31), 2 ** 31 - 1)))
        else:
            scale = np.round(g / s * 2 ** Q).astype(np.int64)
            offset = np.round((beta - g * mu / s) * 2 ** Q).astype(np.int64)
            assert np.abs(scale).max() * fc.in_features + np.abs(offset).max() < 2 ** 31
            out.append((pack_bits(w), scale, offset))
    return out


# ---------------------------------------------------------------- integer simulation

def binarize_u8(img, thr_u8):
    """(N, P) uint8 -> (N, len(thr) * P) 0 / 1, input bit t * P + p = pixel p >= threshold t (binarize's order)"""
    return np.concatenate([(img >= t) for t in thr_u8], axis=1).astype(np.uint8)


def sim_logic(layers, x, classes=10):
    for L in layers:
        L = L.astype(np.int64)
        a, b = x[:, L & 0x3FFF], x[:, (L >> 14) & 0x3FFF]
        x = ((L[None] >> (28 + a + 2 * b)) & 1).astype(np.uint8)
    return x.reshape(len(x), classes, -1).sum(2).astype(np.int64)


def sim_xnor(layers, x):
    v = 2 * x.astype(np.int64) - 1
    for k, L in enumerate(layers):
        w = np.unpackbits(L[0].view(np.uint8), axis=1, bitorder="little")[:, :v.shape[1]].astype(np.int64) * 2 - 1
        raw = v @ w.T
        if k < len(layers) - 1:
            v = np.where(raw >= L[1][None], 1, -1)
        else:
            return raw * L[1][None] + L[2][None]


def argmax_first(s):
    return np.argmax(s, axis=1)                                         # first max, as the C loop does


# ---------------------------------------------------------------- C sources

def c_array(ctype, name, values, per_line=16, const=True):
    suf = "u" if ctype.startswith("uint32") else ""
    vals = [str(int(v)) + suf for v in np.asarray(values).ravel()]
    lines = [", ".join(vals[i:i + per_line]) for i in range(0, len(vals), per_line)]
    return (f"static {'const ' if const else ''}{ctype} {name}[{len(vals)}] __attribute__((aligned(16))) = {{\n  "
            + ",\n  ".join(lines) + "\n};\n")


def write_header(path, kind, layers, info, thr_u8, images, where, weights="flash", engine="byte"):
    """weights="ram": the model's arrays without const (initialized data, copied to RAM at boot); images stay in flash"""
    k_const = weights == "flash"
    n_pix = images.shape[1]
    f = [f"#pragma once\n#include <stdint.h>\n#define MODEL_WHERE \"{where}\"\n#define KIND_{kind.upper()} 1\n",
         f"#define N_IMAGES {len(images)}\n#define N_PIX {n_pix}\n#define N_THR {len(thr_u8)}\n"
         f"#define N_IN {info['n_input_bits']}\n#define N_LAYERS {len(layers)}\n#define N_CLASSES 10\n",
         c_array("uint8_t", "THR_U8", thr_u8), c_array("uint8_t", "IMAGES", images)]
    if kind == "logic" and engine == "seed":
        f.append(f"#define ENGINE_SEED 1\n#define WIDTH {info['width']}\n#define MAX_W {max(info['width'], info['n_input_bits'])}\n")
        for k, (_, _, g) in enumerate(layers):
            f.append(c_array("uint8_t", f"G{k}", g, 32, k_const))
        f.append("static const uint8_t* const GATES[N_LAYERS] = {" + ", ".join(f"G{k}" for k in range(len(layers)))
                 + "};\nstatic const uint32_t START[N_LAYERS] = {" + ", ".join(f"{st}u" for st, _, _ in layers)
                 + "};\nstatic const uint32_t NIN[N_LAYERS] = {" + ", ".join(f"{n}u" for _, n, _ in layers) + "};\n")
    elif kind == "logic" and engine == "aligned":
        words_in = (info["n_input_bits"] + 31) // 32
        f.append(f"#define ENGINE_ALIGNED 1\n#define WIDTH {info['width']}\n#define GROUPS {info['width'] // 32}\n"
                 f"#define MAX_WORDS_B {max(words_in, info['width'] // 32)}\n")
        for k, (u, v, r, t) in enumerate(layers):
            f.append(c_array("uint16_t", f"U{k}", u, 16, k_const) + c_array("uint16_t", f"V{k}", v, 16, k_const)
                     + c_array("uint8_t", f"R{k}", r, 32, k_const) + c_array("uint32_t", f"T{k}", t, 8, k_const))
        for nm in "UVRT":
            ct = {"U": "uint16_t", "V": "uint16_t", "R": "uint8_t", "T": "uint32_t"}[nm]
            f.append(f"static const {ct}* const {nm}S[N_LAYERS] = {{" + ", ".join(f"{nm}{k}" for k in range(len(layers)))
                     + "};\n")
    elif kind == "logic" and engine != "byte":
        f.append(f"#define ENGINE_{engine.upper()} 1\n#define WIDTH {info['width']}\n")
        slots = [info["n_input_bits"]] + [sl for _, _, sl in layers]
        f.append(f"#define MAX_W {max(slots)}\n#define MAX_WORDS_B {(max(slots) + 31) // 32}\n")
        for k, (L, cnt, _) in enumerate(layers):
            f.append(c_array("uint32_t", f"L{k}", L, 8, k_const) + c_array("uint16_t", f"C{k}", cnt, 16, k_const))
        f.append("static const uint32_t* const LAYERS[N_LAYERS] = {" + ", ".join(f"L{k}" for k in range(len(layers)))
                 + "};\nstatic const uint16_t* const COUNTS[N_LAYERS] = {"
                 + ", ".join(f"C{k}" for k in range(len(layers))) + "};\n")
    elif kind == "logic":
        width = info["width"]
        f.append(f"#define ENGINE_BYTE 1\n#define WIDTH {width}\n#define MAX_W {max(width, info['n_input_bits'])}\n")
        for k, L in enumerate(layers):
            f.append(c_array("uint32_t", f"L{k}", L, 8, k_const))
        f.append("static const uint32_t* const LAYERS[N_LAYERS] = {" + ", ".join(f"L{k}" for k in range(len(layers)))
                 + "};\n")
    else:
        dims = [info["n_input_bits"]] + [info["width"]] * info["layers"] + [10]
        f.append(f"#define MAX_WORDS {(max(dims) + 31) // 32}\n#define MAX_OUT {max(dims[1:])}\n#define Q {Q}\n")
        for k, L in enumerate(layers):
            f.append(c_array("uint32_t", f"W{k}", L[0], 8, k_const))
            if k < len(layers) - 1:
                f.append(c_array("int32_t", f"T{k}", L[1], 16, k_const))
            else:
                f.append(c_array("int32_t", "SCALE", L[1], 16, k_const) + c_array("int32_t", "OFFSET", L[2], 16, k_const))
        f.append("#include \"core/symbex_types.h\"\nstatic const struct SymbexLayerData DENSE[N_LAYERS] = {"
                 + ", ".join(f"{{{i}, {o}, 1, W{k}}}" for k, (i, o) in enumerate(zip(dims, dims[1:]))) + "};\n")
        f.append("static const int32_t* const THRS[N_LAYERS - 1] = {"
                 + ", ".join(f"T{k}" for k in range(len(layers) - 1)) + "};\n")
    open(path, "w").write("".join(f))


INFER = r"""
#include <string.h>
#include "logic_model.h"
#if defined(KIND_LOGIC) && !defined(ENGINE_BYTE)
/* the 16 gates as word operations, tt = truth table (bit a + 2 b) */
#define GATE_CASES(DO) \
    case 0: DO(0u); break;          case 1: DO(~(A | B)); break;    case 2: DO(A & ~B); break; \
    case 3: DO(~B); break;          case 4: DO(~A & B); break;      case 5: DO(~A); break; \
    case 6: DO(A ^ B); break;       case 7: DO(~(A & B)); break;    case 8: DO(A & B); break; \
    case 9: DO(~(A ^ B)); break;    case 10: DO(A); break;          case 11: DO(A | ~B); break; \
    case 12: DO(B); break;          case 13: DO(~A | B); break;     case 14: DO(A | B); break; \
    default: DO(0xFFFFFFFFu); break;
#endif
#if defined(KIND_LOGIC) && defined(ENGINE_BITS)
/* one image, activations 1 bit each; a run of up to 32 neurons with the same gate: gather their inputs into two
   words, one word operation; hidden runs start on a new word (padding bits unused) */
#define BATCH 1
static uint32_t bx[MAX_WORDS_B], by[MAX_WORDS_B];
#define GBIT(v, i) (((v)[(i) >> 5] >> ((i) & 31u)) & 1u)
static inline uint32_t gate_word(int tt, uint32_t A, uint32_t B) {
#define RET(e) return (e)
    switch (tt) { GATE_CASES(RET) }
#undef RET
}
static int infer_batch(const uint8_t* img, int n_img, int32_t* score) {
    (void)n_img;
    memset(bx, 0, sizeof bx);
    for (int t = 0; t < N_THR; t++) {
        const uint8_t th = THR_U8[t];
        for (int p = 0; p < N_PIX; p++) {
            const int i = t * N_PIX + p;
            if (img[p] >= th) bx[i >> 5] |= 1u << (i & 31);
        }
    }
    uint32_t* x = bx;
    uint32_t* y = by;
    for (int c = 0; c < N_CLASSES; c++) score[c] = 0;
    for (int l = 0; l < N_LAYERS; l++) {
        const uint32_t* L = LAYERS[l];
        const uint16_t* cnt = COUNTS[l];
        const int last = l == N_LAYERS - 1;
        const int runs = last ? 16 * N_CLASSES : 16;
        int word = 0;
        for (int r = 0; r < runs; r++) {
            const int tt = r & 15;
            for (int left = cnt[r]; left > 0; left -= 32) {
                const int m = left < 32 ? left : 32;
                uint32_t A = 0, B = 0;
                for (int j = 0; j < m; j++) {
                    const uint32_t w = L[j];
                    A |= GBIT(x, w & 0x3FFFu) << j;
                    B |= GBIT(x, (w >> 14) & 0x3FFFu) << j;
                }
                L += m;
                const uint32_t v = gate_word(tt, A, B) & (m == 32 ? 0xFFFFFFFFu : ((1u << m) - 1u));
                if (last) score[r >> 4] += __builtin_popcount(v);
                else y[word++] = v;
            }
        }
        uint32_t* t = x; x = y; y = t;
    }
    int best = 0;
    for (int c = 1; c < N_CLASSES; c++) if (score[c] > score[best]) best = c;
    return best;
}
#elif defined(KIND_LOGIC) && defined(ENGINE_SEED)
/* wiring A, one image, one byte per activation: each layer's wiring regenerated from its xorshift32 stream (two
   draws per neuron, index = (s * n_in) >> 32), only the 4-bit gates stored (two per byte) */
#define BATCH 1
static uint8_t buf_a[MAX_W], buf_b[MAX_W];
static int infer_batch(const uint8_t* img, int n_img, int32_t* score) {
    (void)n_img;
    uint8_t* x = buf_a;
    uint8_t* y = buf_b;
    for (int t = 0; t < N_THR; t++) {
        const uint8_t th = THR_U8[t];
        for (int p = 0; p < N_PIX; p++) x[t * N_PIX + p] = img[p] >= th;
    }
    for (int l = 0; l < N_LAYERS; l++) {
        const uint8_t* G = GATES[l];
        const uint64_t nin = NIN[l];
        uint32_t s = START[l];
        for (int n = 0; n < WIDTH; n += 2) {
            const uint32_t g = G[n >> 1];
            s ^= s << 13; s ^= s >> 17; s ^= s << 5;
            uint32_t a = x[(uint32_t)((s * nin) >> 32)];
            s ^= s << 13; s ^= s >> 17; s ^= s << 5;
            uint32_t b = x[(uint32_t)((s * nin) >> 32)];
            y[n] = (uint8_t)((g >> (a + 2u * b)) & 1u);
            s ^= s << 13; s ^= s >> 17; s ^= s << 5;
            a = x[(uint32_t)((s * nin) >> 32)];
            s ^= s << 13; s ^= s >> 17; s ^= s << 5;
            b = x[(uint32_t)((s * nin) >> 32)];
            y[n + 1] = (uint8_t)((g >> (4u + a + 2u * b)) & 1u);
        }
        uint8_t* t = x; x = y; y = t;
    }
    const int g = WIDTH / N_CLASSES;
    int best = 0;
    for (int c = 0; c < N_CLASSES; c++) {
        int32_t sc = 0;
        for (int i = 0; i < g; i++) sc += x[c * g + i];
        score[c] = sc;
        if (sc > score[best]) best = c;
    }
    return best;
}
#elif defined(KIND_LOGIC) && defined(ENGINE_ALIGNED)
/* wiring B, one image, 1 bit per activation: a group of 32 neurons = word u as is + word v rotated right by r,
   its 32 gates as 4 masks: out = (~A & ~B & T0) | (A & ~B & T1) | (~A & B & T2) | (A & B & T3) */
#define BATCH 1
static uint32_t bx[MAX_WORDS_B], by[MAX_WORDS_B];
static int infer_batch(const uint8_t* img, int n_img, int32_t* score) {
    (void)n_img;
    memset(bx, 0, sizeof bx);                       /* the input's last word: padding bits are the constant 0 */
    for (int t = 0; t < N_THR; t++) {
        const uint8_t th = THR_U8[t];
        for (int p = 0; p < N_PIX; p++) {
            const int i = t * N_PIX + p;
            if (img[p] >= th) bx[i >> 5] |= 1u << (i & 31);
        }
    }
    uint32_t* x = bx;
    uint32_t* y = by;
    for (int l = 0; l < N_LAYERS; l++) {
        const uint16_t* U = US[l];
        const uint16_t* V = VS[l];
        const uint8_t* R = RS[l];
        const uint32_t* T = TS[l];
        for (int g = 0; g < GROUPS; g++) {
            const uint32_t A = x[U[g]], w = x[V[g]], r = R[g];
            const uint32_t B = (w >> r) | (w << ((32u - r) & 31u));
            const uint32_t* t = T + 4 * g;
            y[g] = (~A & ~B & t[0]) | (A & ~B & t[1]) | (~A & B & t[2]) | (A & B & t[3]);
        }
        uint32_t* tmp = x; x = y; y = tmp;
    }
    const int gs = WIDTH / N_CLASSES;               /* class c = neurons [c gs, (c + 1) gs) */
    int best = 0;
    for (int c = 0; c < N_CLASSES; c++) {
        int32_t sc = 0;
        for (int i = c * gs; i < (c + 1) * gs;) {
            const int k = i & 31, m = (c + 1) * gs - i < 32 - k ? (c + 1) * gs - i : 32 - k;
            const uint32_t mask = m == 32 ? 0xFFFFFFFFu : ((1u << m) - 1u) << k;
            sc += __builtin_popcount(x[i >> 5] & mask);
            i += m;
        }
        score[c] = sc;
        if (sc > score[best]) best = c;
    }
    return best;
}
#elif defined(KIND_LOGIC) && defined(ENGINE_BATCH32)
/* up to 32 images at once: activation word bit k = image k; each run of same-gate neurons is one tight loop of word
   operations; class scores by a bit-sliced counter (carry-save over 16 count planes) */
#define BATCH 32
static uint32_t ax[MAX_W], ay[MAX_W];
static int infer_batch(const uint8_t* img, int n_img, int32_t* score) {
    for (int t = 0; t < N_THR; t++) {
        const uint8_t th = THR_U8[t];
        for (int p = 0; p < N_PIX; p++) {
            uint32_t v = 0;
            for (int k = 0; k < n_img; k++) v |= (uint32_t)(img[(long)k * N_PIX + p] >= th) << k;
            ax[t * N_PIX + p] = v;
        }
    }
    uint32_t* x = ax;
    uint32_t* y = ay;
    for (int l = 0; l < N_LAYERS; l++) {
        const uint32_t* L = LAYERS[l];
        const uint16_t* cnt = COUNTS[l];
        const int runs = l == N_LAYERS - 1 ? 16 * N_CLASSES : 16;
        uint32_t* o = y;
        for (int r = 0; r < runs; r++) {
            const int m = cnt[r];
#define LOOP(e) for (int j = 0; j < m; j++) { const uint32_t w = L[j]; const uint32_t A = x[w & 0x3FFFu]; \
                const uint32_t B = x[(w >> 14) & 0x3FFFu]; (void)A; (void)B; o[j] = (e); }
            switch (r & 15) { GATE_CASES(LOOP) }
#undef LOOP
            L += m;
            o += m;
        }
        uint32_t* t = x; x = y; y = t;
    }
    const int g = WIDTH / N_CLASSES;
    for (int c = 0; c < N_CLASSES; c++) {
        uint32_t pl[16] = {0};
        for (int i = 0; i < g; i++) {
            uint32_t carry = x[c * g + i];
            for (int p = 0; carry && p < 16; p++) { const uint32_t t = pl[p] & carry; pl[p] ^= carry; carry = t; }
        }
        for (int k = 0; k < n_img; k++) {
            int32_t s = 0;
            for (int p = 0; p < 16; p++) s |= (int32_t)((pl[p] >> k) & 1u) << p;
            score[k * N_CLASSES + c] = s;
        }
    }
    return 0;
}
#elif defined(KIND_LOGIC)
#define BATCH 1
static uint8_t buf_a[MAX_W], buf_b[MAX_W];
/* one image: N_CLASSES scores (ones per class group); returns the class (first max) */
static int infer(const uint8_t* img, int32_t* score) {
    uint8_t* x = buf_a;
    uint8_t* y = buf_b;
    for (int t = 0; t < N_THR; t++) {
        const uint8_t th = THR_U8[t];
        for (int p = 0; p < N_PIX; p++) x[t * N_PIX + p] = img[p] >= th;
    }
    for (int l = 0; l < N_LAYERS; l++) {
        const uint32_t* L = LAYERS[l];
        for (int n = 0; n < WIDTH; n++) {
            const uint32_t w = L[n];
            const uint32_t a = x[w & 0x3FFFu], b = x[(w >> 14) & 0x3FFFu];
            y[n] = (uint8_t)((w >> (28u + a + 2u * b)) & 1u);
        }
        uint8_t* t = x; x = y; y = t;
    }
    const int g = WIDTH / N_CLASSES;
    int best = 0;
    for (int c = 0; c < N_CLASSES; c++) {
        int32_t s = 0;
        for (int i = 0; i < g; i++) s += x[c * g + i];
        score[c] = s;
        if (s > score[best]) best = c;
    }
    return best;
}
static int infer_batch(const uint8_t* img, int n_img, int32_t* score) { (void)n_img; return infer(img, score); }
#else
#define BATCH 1
#include "layers/dense/symbex_dense.h"
static uint32_t bits_a[MAX_WORDS], bits_b[MAX_WORDS];
static int32_t raw[N_CLASSES];
static int infer(const uint8_t* img, int32_t* score) {
    memset(bits_a, 0, sizeof bits_a);
    for (int t = 0; t < N_THR; t++) {
        const uint8_t th = THR_U8[t];
        for (int p = 0; p < N_PIX; p++) {
            const int i = t * N_PIX + p;
            if (img[p] >= th) bits_a[i / 32] |= 1u << (i % 32);
        }
    }
    uint32_t* x = bits_a;
    uint32_t* y = bits_b;
    for (int l = 0; l < N_LAYERS - 1; l++) {
        symbex_dense_forward_bits(x, THRS[l], y, &DENSE[l]);
        uint32_t* t = x; x = y; y = t;
    }
    symbex_dense_forward(x, raw, &DENSE[N_LAYERS - 1]);
    int best = 0;
    for (int c = 0; c < N_CLASSES; c++) {
        score[c] = raw[c] * SCALE[c] + OFFSET[c];
        if (score[c] > score[best]) best = c;
    }
    return best;
}
static int infer_batch(const uint8_t* img, int n_img, int32_t* score) { (void)n_img; return infer(img, score); }
#endif
/* the class of image k from its scores (first max) */
static int best_of(const int32_t* s) { int b = 0; for (int c = 1; c < N_CLASSES; c++) if (s[c] > s[b]) b = c; return b; }
"""

PC_MAIN = r"""
#include <stdio.h>
#include "infer.h"
int main(void) {
    static int32_t s[BATCH * N_CLASSES];
    for (int i0 = 0; i0 < N_IMAGES; i0 += BATCH) {
        const int n = N_IMAGES - i0 < BATCH ? N_IMAGES - i0 : BATCH;
        infer_batch(IMAGES + (long)i0 * N_PIX, n, s);
        for (int i = 0; i < n; i++) {
            printf("R:%d|%d", i0 + i, best_of(s + i * N_CLASSES));
            for (int k = 0; k < N_CLASSES; k++) printf("|%ld", (long)s[i * N_CLASSES + k]);
            printf("\n");
        }
    }
    return 0;
}
"""

CHIP_MAIN = r"""
#include <stdio.h>
#include <stdint.h>
#if defined(ESP_PLATFORM)
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_cpu.h"
#define NOW() ((uint32_t)esp_cpu_get_cycle_count())
#define OUT printf
#else
#include <Arduino.h>
#define NOW() ((uint32_t)micros())
#define OUT Serial.printf
#endif
#include "infer.h"
#include "hal/symbex_hal.h"

static void run_once(void) {
    static int32_t s[BATCH * N_CLASSES];
    OUT("LOGIC CHIP ready (%s) | %s\n", MODEL_WHERE, symbex_hal_name());
    for (int i0 = 0; i0 < N_IMAGES; i0 += BATCH) {     /* t = time of the whole call, n = images in it */
        const int n = N_IMAGES - i0 < BATCH ? N_IMAGES - i0 : BATCH;
        const uint32_t t0 = NOW();
        infer_batch(IMAGES + (long)i0 * N_PIX, n, s);
        const uint32_t t = NOW() - t0;
        for (int i = 0; i < n; i++) {
            OUT("R:%d|%d|%lu|%d", i0 + i, best_of(s + i * N_CLASSES), (unsigned long)t, n);
            for (int k = 0; k < N_CLASSES; k++) OUT("|%ld", (long)s[i * N_CLASSES + k]);
            OUT("\n");
        }
    }
    OUT("DONE\n");
}
#if defined(ESP_PLATFORM)
void app_main(void) { for (;;) { run_once(); vTaskDelay(pdMS_TO_TICKS(2000)); } }
#else
void setup() { Serial.begin(115200); }
void loop() { run_once(); delay(2000); }
#endif
"""


def copy_lib(src, board):
    shutil.copytree(os.path.join(LIB, "include"), os.path.join(src, "include"))
    files = dict(LIB_FILES)
    if board in BOARD_HAL:
        files.update([BOARD_HAL[board]])
    for name, rel in files.items():
        shutil.copy(os.path.join(LIB, "src", *rel), os.path.join(src, name))
    return files


def build_pc(project, header):
    src = os.path.join(project, "src")
    if os.path.isdir(src):
        shutil.rmtree(src)
    os.makedirs(src)
    files = copy_lib(src, "pc")
    shutil.copy(header, os.path.join(src, "logic_model.h"))
    open(os.path.join(src, "infer.h"), "w").write(INFER)
    open(os.path.join(src, "main.c"), "w").write(PC_MAIN)
    exe = os.path.join(project, "logic_pc")
    subprocess.run(["gcc", "-O2", "-std=c11", "-I" + src, "-I" + os.path.join(src, "include"),
                    os.path.join(src, "main.c")] + [os.path.join(src, n) for n in files] + ["-o", exe], check=True)
    out = subprocess.run([exe], check=True, capture_output=True, text=True).stdout
    rows = [line[2:].split("|") for line in out.splitlines() if line.startswith("R:")]
    return {int(r[0]): (int(r[1]), [int(v) for v in r[2:]]) for r in rows}


def write_chip_project(project, header, port, board):
    from compiler_core.chip.core import BOARDS
    src = os.path.join(project, "src")
    if os.path.isdir(src):
        shutil.rmtree(src)
    os.makedirs(src)
    files = copy_lib(src, board)
    shutil.copy(header, os.path.join(src, "logic_model.h"))
    open(os.path.join(src, "infer.h"), "w").write(INFER)
    w = lambda name, text: open(os.path.join(project, name), "w").write(text)
    if board.startswith("pico2"):
        w("platformio.ini", f"[env:{board}]\nplatform = raspberrypi@1.20.0\nboard = {BOARDS[board]}\n"
                            f"framework = arduino\nboard_build.core = earlephilhower\nupload_protocol = picotool\n"
                            f"upload_port = {port}\n" + ("board_build.mcu = rp2350-riscv\n" if board == "pico2_riscv" else "")
                            + "build_flags = -Isrc/include -O2\nbuild_unflags = -Os\n")
        w("src/main.cpp", CHIP_MAIN)
        return
    w("platformio.ini", f"[env:{board}]\nplatform = espressif32@7.1.3\nboard = {BOARDS[board]}\nframework = espidf\n"
                        f"monitor_speed = 115200\nupload_port = {port}\n")
    for f in os.listdir(project):
        if f.startswith("sdkconfig") and f != "sdkconfig.defaults":
            os.remove(os.path.join(project, f))
    w("sdkconfig.defaults", "CONFIG_COMPILER_OPTIMIZATION_PERF=y\nCONFIG_ESP_DEFAULT_CPU_FREQ_MHZ_240=y\n"
                            "CONFIG_ESP32_DEFAULT_CPU_FREQ_240=y\nCONFIG_ESP_MAIN_TASK_STACK_SIZE=16384\n"
                            "CONFIG_ESP_TASK_WDT_EN=n\nCONFIG_PARTITION_TABLE_SINGLE_APP_LARGE=y\n"
                            + ("CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG=y\n" if board == "s3" else ""))
    w("CMakeLists.txt", "cmake_minimum_required(VERSION 3.16.0)\ninclude($ENV{IDF_PATH}/tools/cmake/project.cmake)\n"
                        "project(logic_chip)\n")
    w("src/CMakeLists.txt", 'idf_component_register(SRCS "main.c" ' + " ".join(f'"{n}"' for n in files)
                            + ' INCLUDE_DIRS "." "include")\n')
    w("src/main.c", CHIP_MAIN)


def read_chip(port, board, where, n_images, timeout=300):
    from compiler_core.chip.core import open_port
    s = open_port(port, 115200, reset=RESET[board])
    rows, ready, hal, t0 = {}, False, "", time.time()
    while time.time() - t0 < timeout:
        line = s.readline().decode(errors="replace").strip()
        if line.startswith("LOGIC CHIP ready"):
            if f"({where})" not in line:
                s.close()
                sys.exit(f"[X] the board runs another firmware: {line!r}")
            ready, rows, hal = True, {}, line.split(" | ", 1)[-1]
        elif ready and line.startswith("R:"):
            r = line[2:].split("|")
            rows[int(r[0])] = (int(r[1]), int(r[2]), [int(v) for v in r[4:]], int(r[3]))
        elif ready and line == "DONE":
            s.close()
            if len(rows) != n_images:
                sys.exit(f"[X] {len(rows)} of {n_images} result lines: a lost serial line is never a result")
            return rows, hal
    s.close()
    sys.exit(f"[X] no complete results from the board in {timeout} s")


def build_size(project, board):
    """flash / RAM of the firmware from the ELF (text + rodata, data + bss), via the toolchain's size"""
    elf = os.path.join(project, ".pio", "build", board, "firmware.elf")
    import glob
    for c in sorted(glob.glob(os.path.expanduser("~/.platformio/packages/toolchain-*/bin/*-size"))):
        r = subprocess.run([c, "-A", elf], capture_output=True, text=True)
        if r.returncode == 0:
            return r.stdout
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="runs/models/<name>_s<seed>.pt (difflogic_repro.py)")
    ap.add_argument("--images", type=int, default=100, help="validation images checked (and timed on the chip)")
    ap.add_argument("--board", choices=sorted(TICKS), default=None, help="default: PC only")
    ap.add_argument("--port", default=None)
    ap.add_argument("--no-upload", action="store_true", help="the firmware is already on the board")
    ap.add_argument("--weights", choices=("flash", "ram"), default="flash", help="where the model's arrays live")
    ap.add_argument("--engine", choices=("byte", "bits", "batch32", "seed", "aligned"), default="byte",
                    help="logic only: byte = one byte per activation; bits = one image, 1-bit activations, 32 neurons "
                         "of a gate per word; batch32 = 32 images per word; seed = wiring A regenerated in C (needs "
                         "a --wiring xorshift model); aligned = wiring B, 32 neurons per word pair (--wiring aligned)")
    a = ap.parse_args()
    net, info = load_model(a.model)
    tag = os.path.splitext(os.path.basename(a.model))[0]
    kind = info["model"]
    if kind != "logic" and a.engine != "byte":
        sys.exit("[X] --engine: the XNOR network has one engine (lib_symbex), leave --engine out")
    wiring = info.get("wiring", "random")
    if kind == "logic" and a.engine == "seed" and wiring != "xorshift":
        sys.exit("[X] --engine seed needs a model trained with --wiring xorshift")
    if kind == "logic" and (a.engine == "aligned") != (wiring == "aligned"):
        sys.exit("[X] --engine aligned is the (only) engine of --wiring aligned models")
    cfg = dl.DATA[info["data"]]
    thr_u8 = u8_thresholds(cfg["thresholds"])

    # validation images, raw uint8 (load_data's split for this seed; x = u8 / 255, no normalization)
    _, (xv_bits, yv) = dl.load(info["seed"], False, "cpu", info["data"])
    sys.path.insert(0, os.path.join(REPO, "tools"))
    import cdt
    from torch.utils.data import DataLoader
    cfgd = {"data": dict(cdt.DEFAULTS["data"], format=info["data"],
                         directory=os.path.join(REPO, "benchmarks", "data", info["data"])), "training": {"seed": info["seed"]}}
    val = cdt.load_data(cfgd)[1]
    xs = torch.cat([x for x, _ in DataLoader(val, batch_size=4096)])[:a.images]
    img = torch.round(xs * 255).to(torch.uint8).flatten(1).numpy()
    assert (torch.from_numpy(img).float() / 255 == xs.flatten(1)).all(), "pixels are not 8-bit values"
    bits = binarize_u8(img, thr_u8)
    assert (bits == xv_bits[:a.images].numpy()).all(), "integer binarization differs from binarize()"
    y = yv[:a.images].numpy()

    layers = export_logic(net) if kind == "logic" else export_xnor(net)
    pad = (-bits.shape[1]) % 32 if wiring == "aligned" else 0         # aligned: the input's padding bits are 0
    bits_p = np.pad(bits, ((0, 0), (0, pad))) if pad else bits
    sim = sim_logic(layers, bits_p) if kind == "logic" else sim_xnor(layers, bits)
    with torch.no_grad():
        ref = net(torch.from_numpy(bits).float(), hard=True).argmax(1).numpy()
    sim_cls = argmax_first(sim)
    agree = float((sim_cls == ref).mean() * 100)
    print(f"[logic_chip] {tag}: {kind}, {info['data']}, {a.images} validation images | integer sim vs float model "
          f"(hard) argmax {agree:.1f} % equal | sim accuracy {100 * (sim_cls == y).mean():.1f} %")
    if kind == "logic":
        assert agree == 100.0, "logic: the integer simulation must equal the hard float model"

    work = os.path.join(HERE, "runs", "chip", tag)
    os.makedirs(work, exist_ok=True)
    where = f"{tag}, engine {a.engine}, weights in {a.weights}, images in flash"
    run = tag + ("" if a.engine == "byte" else "_" + a.engine) + ("_wram" if a.weights == "ram" else "")
    header = os.path.join(work, f"logic_model_{a.engine}_{a.weights}.h")
    if a.engine == "seed":
        c_layers = export_seed(layers, info)
    elif a.engine == "aligned":
        c_layers = export_aligned(net, layers)
    else:
        c_layers = export_sorted(layers, a.engine == "bits") if a.engine != "byte" else layers
    write_header(header, kind, c_layers, info, thr_u8, img, where, a.weights, a.engine)
    pc = build_pc(os.path.join(work, "pc_" + a.engine), header)
    bad = [i for i in range(a.images) if pc[i][1] != sim[i].tolist() or pc[i][0] != sim_cls[i]]
    print(f"    C on the PC: {a.images - len(bad)} / {a.images} images equal to the integer simulation")
    if bad:
        sys.exit(f"[X] C differs from the simulation on images {bad[:10]}")
    if a.engine == "seed":                                                # gates + start state + n_in per layer
        weight_bytes = sum(g.nbytes + 8 for _, _, g in c_layers)
    elif a.engine == "aligned":
        weight_bytes = sum(sum(x.nbytes for x in L) for L in c_layers)
    else:
        weight_bytes = (sum(L.nbytes for L in layers) if kind == "logic"
                        else sum(sum(np.asarray(p).size * 4 for p in L) for L in layers))
    res = dict(model=tag, kind=kind, data=info["data"], seed=info["seed"], width=info["width"], layers=info["layers"],
               n_input_bits=info["n_input_bits"], val_hard_training=info["val_hard"], images=a.images,
               sim_accuracy=float(100 * (sim_cls == y).mean()), sim_vs_float_argmax=agree,
               pc_equal=a.images - len(bad), weights=a.weights, engine=a.engine, weight_bytes_exported=int(weight_bytes),
               bytes_counted_in_training=info["bytes"], wiring=wiring)
    out_dir = os.path.join(HERE, "results", "chip")
    os.makedirs(out_dir, exist_ok=True)
    if a.board is None:
        path = os.path.join(out_dir, f"{run}_pc.json")
    else:
        project = os.path.join(work, a.board + ("" if a.engine == "byte" else "_" + a.engine)
                               + ("_wram" if a.weights == "ram" else ""))
        if not a.no_upload:
            from compiler_core.chip.core import flash
            write_chip_project(project, header, a.port, a.board)
            flash(project, verbose=False, what=where)
        rows, hal = read_chip(a.port, a.board, where, a.images)
        eq = sum(rows[i][0] == sim_cls[i] and rows[i][2] == sim[i].tolist() for i in range(a.images))
        unit, per_us = TICKS[a.board]
        call = np.array([rows[i][1] for i in range(a.images)], np.float64) / per_us      # us of the call
        per = call / np.array([rows[i][3] for i in range(a.images)])                        # us per image
        print(f"    {a.board} ({hal}): {eq} / {a.images} equal to the simulation | "
              f"{per.mean() / 1000:.3f} ms per image (min {per.min() / 1000:.3f}) | one call (latency) "
              f"{call.max() / 1000:.3f} ms for {max(r[3] for r in rows.values())} images")
        res.update(board=a.board, hal=hal, chip_equal=eq, ms_mean=round(per.mean() / 1000, 4),
                   ms_min=round(per.min() / 1000, 4), latency_ms_max=round(call.max() / 1000, 4),
                   batch=max(r[3] for r in rows.values()), size=build_size(project, a.board))
        path = os.path.join(out_dir, f"{run}_{a.board}.json")
        if eq != a.images:
            json.dump(res, open(path.replace(".json", "_NOT_EXACT.json"), "w"), indent=1)
            sys.exit("[X] the chip differs from the simulation: not a result")
    json.dump(res, open(path, "w"), indent=1)
    print(f"    -> {path}")


if __name__ == "__main__":
    main()
