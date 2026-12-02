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
                          width=info["width"], layers=info["layers"], tau=cfg["tau"])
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


def write_header(path, kind, layers, info, thr_u8, images, where, weights="flash"):
    """weights="ram": the model's arrays without const (initialized data, copied to RAM at boot); images stay in flash"""
    k_const = weights == "flash"
    n_pix = images.shape[1]
    f = [f"#pragma once\n#include <stdint.h>\n#define MODEL_WHERE \"{where}\"\n#define KIND_{kind.upper()} 1\n",
         f"#define N_IMAGES {len(images)}\n#define N_PIX {n_pix}\n#define N_THR {len(thr_u8)}\n"
         f"#define N_IN {info['n_input_bits']}\n#define N_LAYERS {len(layers)}\n#define N_CLASSES 10\n",
         c_array("uint8_t", "THR_U8", thr_u8), c_array("uint8_t", "IMAGES", images)]
    if kind == "logic":
        width = info["width"]
        f.append(f"#define WIDTH {width}\n#define MAX_W {max(width, info['n_input_bits'])}\n")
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
#if defined(KIND_LOGIC)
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
#else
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
#endif
"""

PC_MAIN = r"""
#include <stdio.h>
#include "infer.h"
int main(void) {
    int32_t s[N_CLASSES];
    for (int i = 0; i < N_IMAGES; i++) {
        const int c = infer(IMAGES + (long)i * N_PIX, s);
        printf("R:%d|%d", i, c);
        for (int k = 0; k < N_CLASSES; k++) printf("|%ld", (long)s[k]);
        printf("\n");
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
    int32_t s[N_CLASSES];
    OUT("LOGIC CHIP ready (%s) | %s\n", MODEL_WHERE, symbex_hal_name());
    for (int i = 0; i < N_IMAGES; i++) {
        const uint32_t t0 = NOW();
        const int c = infer(IMAGES + (long)i * N_PIX, s);
        const uint32_t t = NOW() - t0;
        OUT("R:%d|%d|%lu", i, c, (unsigned long)t);
        for (int k = 0; k < N_CLASSES; k++) OUT("|%ld", (long)s[k]);
        OUT("\n");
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
            rows[int(r[0])] = (int(r[1]), int(r[2]), [int(v) for v in r[3:]])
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
    a = ap.parse_args()
    net, info = load_model(a.model)
    tag = os.path.splitext(os.path.basename(a.model))[0]
    kind = info["model"]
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
    sim = sim_logic(layers, bits) if kind == "logic" else sim_xnor(layers, bits)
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
    where = f"{tag}, weights in {a.weights}, images in flash"
    header = os.path.join(work, "logic_model.h")
    write_header(header, kind, layers, info, thr_u8, img, where, a.weights)
    pc = build_pc(os.path.join(work, "pc"), header)
    bad = [i for i in range(a.images) if pc[i][1] != sim[i].tolist() or pc[i][0] != sim_cls[i]]
    print(f"    C on the PC: {a.images - len(bad)} / {a.images} images equal to the integer simulation")
    if bad:
        sys.exit(f"[X] C differs from the simulation on images {bad[:10]}")
    weight_bytes = (sum(L.nbytes for L in layers) if kind == "logic"
                    else sum(sum(np.asarray(p).size * 4 for p in L) for L in layers))
    res = dict(model=tag, kind=kind, data=info["data"], seed=info["seed"], width=info["width"], layers=info["layers"],
               n_input_bits=info["n_input_bits"], val_hard_training=info["val_hard"], images=a.images,
               sim_accuracy=float(100 * (sim_cls == y).mean()), sim_vs_float_argmax=agree,
               pc_equal=a.images - len(bad), weights=a.weights, weight_bytes_exported=int(weight_bytes),
               bytes_counted_in_training=info["bytes"])
    out_dir = os.path.join(HERE, "results", "chip")
    os.makedirs(out_dir, exist_ok=True)
    if a.board is None:
        path = os.path.join(out_dir, f"{tag}_pc.json")
    else:
        project = os.path.join(work, a.board + ("_wram" if a.weights == "ram" else ""))
        if not a.no_upload:
            from compiler_core.chip.core import flash
            write_chip_project(project, header, a.port, a.board)
            flash(project, verbose=False, what=where)
        rows, hal = read_chip(a.port, a.board, where, a.images)
        eq = sum(rows[i][0] == sim_cls[i] and rows[i][2] == sim[i].tolist() for i in range(a.images))
        unit, per_us = TICKS[a.board]
        t = np.array([rows[i][1] for i in range(a.images)], np.float64) / per_us
        print(f"    {a.board} ({hal}): {eq} / {a.images} equal to the simulation | "
              f"{t.mean() / 1000:.3f} ms per image (min {t.min() / 1000:.3f})")
        res.update(board=a.board, hal=hal, chip_equal=eq, ms_mean=round(t.mean() / 1000, 4),
                   ms_min=round(t.min() / 1000, 4), size=build_size(project, a.board))
        path = os.path.join(out_dir, f"{tag}_{a.board}{'_wram' if a.weights == 'ram' else ''}.json")
        if eq != a.images:
            json.dump(res, open(path.replace(".json", "_NOT_EXACT.json"), "w"), indent=1)
            sys.exit("[X] the chip differs from the simulation: not a result")
    json.dump(res, open(path, "w"), indent=1)
    print(f"    -> {path}")


if __name__ == "__main__":
    main()
