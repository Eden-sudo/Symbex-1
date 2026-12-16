"""
fashion_tflite.py -- mlp_fashion benchmark, official INT8 side (TensorFlow Lite), independent from SYMBEX.

    python fashion_tflite.py                    # convert to INT8 with TFLite and evaluate it on the PC
    python fashion_tflite.py --board esp32      # ... and measure it on the board with TensorFlow Lite Micro
    python fashion_tflite.py --table-only       # only the comparison table, from results/<board>/ (no board)
    python fashion_tflite.py --shape 128-512 --board s3 --port /dev/ttyACM0 --usb   # INT8 of the binary-sized MLP
    python fashion_tflite.py --shape 128-512 --board pico2_arm --port /dev/ttyACM1    # Pico 2 M33, TFLite Micro + CMSIS-NN
    python fashion_tflite.py --shape 128-512 --model reference/fashion_int8_h128_512.tflite --board s3 --port /dev/ttyACM0 --usb
                                                # a given .tflite as it is (no FP32 model, no conversion)
    python fashion_tflite.py --shape 128-512 --float --board esp32 --port /dev/ttyUSB0   # the FP32 rung: float32 .tflite,
                                                # TFLite Micro float kernels (results get _fp32)
--no-upload assumes the TFLite firmware is still on the board: after running the SYMBEX side (which flashes
its own firmware), measure without --no-upload, or just print the table with --table-only.

Run from benchmarks/mlp/mlp_fashion/ with the benchmark environment (env_bench: TensorFlow + PyTorch CPU,
see ../../README.md). Nothing here uses the SYMBEX library or the CDT: the INT8 model is produced by the
official TFLite converter and runs on the chip with the official TFLite Micro (esp-tflite-micro, which
uses Espressif's ESP-NN kernels). On the Raspberry Pi Pico 2 (RP2350, Arduino-Pico core) it is TensorFlow Lite
Micro at a pinned commit, built from source: Arm's CMSIS-NN kernels on the Cortex-M33 (pico2_arm, DSP on), the
reference kernels on Hazard3 (pico2_riscv: TFLite Micro has no optimized kernels for it).

Steps:
  1. load the SAME original FP32 model as the SYMBEX side (models/fashion_mlp.pth) and rebuild it in Keras:
     BatchNorm and the input normalization folded into the Dense layers, input = pixels / 255
  2. full-integer INT8 conversion with tf.lite.TFLiteConverter (int8 input and output; 1000 training images
     as the representative dataset) -> runs/tflite/fashion_int8.tflite
  3. accuracy on the PC with the TFLite interpreter, on the SAME validation images the SYMBEX side uses
     (the first 2000 Fashion-MNIST test images, from model.validation_u8)
It does not need the SYMBEX side to have run: the FP32 model is trained here (models/) if it is missing.
  4. with --board: ESP-IDF project with TFLite Micro, flashed with PlatformIO; the images are streamed over
     serial and the chip reports the class and the latency it measured; the predictions must equal the
     PC interpreter's
Results: results/pc/tflite_pc.json and results/<board>/tflite_<board>.json; with both sides done, a comparison table.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tools"))
from compiler_core.results_layout import find_result, results_file, write_json   # noqa: E402  results/<chip>/
MEAN, STD = 0.2860, 0.3530
BOARDS = {"esp32": "esp32dev", "s3": "esp32-s3-devkitc-1", "pico2_arm": "rpipico2", "pico2_riscv": "rpipico2"}


def run_provenance(board=None, project_dir=None, fp32_path=None):
    """tools/compiler_core/chip/provenance.py: day, commit, and (on a board) the PlatformIO packages, TFLite Micro
    version, clock; the FP32 model's sha256 so a retrained model shows"""
    import hashlib
    sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tools"))
    from compiler_core.chip.core import BOARD_MHZ
    from compiler_core.chip.provenance import platformio_packages, provenance
    extra = {}
    if fp32_path:
        extra["fp32_sha256"] = hashlib.sha256(open(fp32_path, "rb").read()).hexdigest()
    if board:
        extra.update(cpu_mhz=BOARD_MHZ[board], platform=platformio_packages(project_dir),
                     tflm=f"tflite-micro {TFLM_COMMIT}" if board.startswith("pico2") else "esp-tflite-micro 1.4.1")
    return provenance(**extra)
MHZ = {"esp32": 240, "s3": 240, "pico2_arm": 150, "pico2_riscv": 150}
# esp-nn for the ESP32 boards (--esp-nn): the version of the Dec 9, 2026 measurements
ESP_NN = "1.6.0"
# esp-tflite-micro for the ESP32 boards (--esp-tflm in the scripts that offer it): every ESP result so far used 1.4.1
ESP_TFLM = "1.4.1"
# TensorFlow Lite Micro for the Pico 2: built from the official repository at this commit (Nov 3, 2026)
TFLM_REPO = "https://github.com/tensorflow/tflite-micro"
TFLM_COMMIT = "85c6999a1f0032f64f3b0002431a357b451275c4"
TFLM_DIR = os.path.join(HERE, "..", "..", "data", "tflm_pico")


# ---------------------------------------------------------------------------------------------------
# 1-2. Keras rebuild of the original model and official INT8 conversion
# ---------------------------------------------------------------------------------------------------
def folded_weights(pth_path):
    """state_dict of FashionMLP -> [(W (out x in), b, relu)] with BatchNorm and the input normalization folded,
    so the network takes pixels / 255 directly."""
    import torch
    sd = torch.load(pth_path, map_location="cpu")
    layers = []
    for lin, bn, relu in (("red.1", "red.2", True), ("red.4", "red.5", True), ("red.7", None, False)):
        W = sd[f"{lin}.weight"].double().numpy()
        b = sd[f"{lin}.bias"].double().numpy() if f"{lin}.bias" in sd else np.zeros(W.shape[0])
        if bn:
            g = sd[f"{bn}.weight"].double().numpy() / np.sqrt(sd[f"{bn}.running_var"].double().numpy() + 1e-5)
            b = g * (b - sd[f"{bn}.running_mean"].double().numpy()) + sd[f"{bn}.bias"].double().numpy()
            W = W * g[:, None]
        layers.append([W, b, relu])
    W0, b0, r0 = layers[0]                                # x = (p/255 - m) / s  ->  weights on p/255
    layers[0] = [W0 / STD, b0 - W0.sum(1) * MEAN / STD, r0]
    return layers


def keras_model(layers):
    import tensorflow as tf
    inp_layer = tf.keras.Input(shape=(layers[0][0].shape[1],), name="pixels_div_255")
    x = inp_layer
    for i, (W, b, relu) in enumerate(layers):
        x = tf.keras.layers.Dense(W.shape[0], activation="relu" if relu else None, name=f"dense{i}")(x)
    m = tf.keras.Model(inp_layer, x)
    for i, (W, b, _) in enumerate(layers):
        m.get_layer(f"dense{i}").set_weights([W.T.astype(np.float32), b.astype(np.float32)])
    return m


def convert_int8(m, calib):
    import tensorflow as tf
    conv = tf.lite.TFLiteConverter.from_keras_model(m)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]

    def representative():
        for i in range(len(calib)):
            yield [calib[i:i + 1].astype(np.float32)]
    conv.representative_dataset = representative
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


def convert_fp32(m):
    """The FP32 model as a .tflite with no quantization (float32 weights, input and output): the FP32 rung of the
    ladder, run by TFLite Micro's float kernels on the chip"""
    import tensorflow as tf
    return tf.lite.TFLiteConverter.from_keras_model(m).convert()


FIRMWARE_IN = "roundf((p / 255.0f) / inp->params.scale)"     # the input-table line other scripts replace too


def firmware_in_normalized(mean, std):
    """--normalize: the firmware's input-table expression for a model that takes (pixels / 255 - mean) / std"""
    return f"roundf(((p / 255.0f) - {float(np.float32(mean))!r}f) / {float(np.float32(std))!r}f / inp->params.scale)"


def input_table(scale, zero_point, normalize=None):
    """pixel 0..255 -> int8 input code, as the firmware computes it. normalize=None: the original table (pixels / 255,
    kept as it always was); (mean, std): the firmware's float32 arithmetic of firmware_in_normalized() and roundf
    (half away from zero), so the PC and the board feed the model the same codes"""
    if normalize is None:
        return np.clip(np.round(np.arange(256) / 255.0 / scale) + zero_point, -128, 127).astype(np.int8)
    f = np.float32
    v = ((np.arange(256, dtype=f) / f(255.0) - f(normalize[0])) / f(normalize[1])) / f(scale)
    v = v.astype(np.float64)
    q = np.sign(v) * np.floor(np.abs(v) + 0.5) + zero_point
    return np.clip(q, -128, 127).astype(np.int8)


def evaluate_pc(tflite, x_u8, normalize=None):
    """Classes predicted by the TFLite interpreter (int8 in / int8 out), input quantized from pixels / 255
    (normalize = (mean, std): from (pixels / 255 - mean) / std, see input_table).
    A float32 model (--float) gets pixels / 255 in float32, as the firmware's FLOAT_IO mode; scale and zero point
    are then (0.0, 0)."""
    import tensorflow as tf
    it = tf.lite.Interpreter(model_content=tflite)
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    if inp["dtype"] == np.float32:
        pred = []
        for x in x_u8:
            it.set_tensor(inp["index"], (x.astype(np.float32) / np.float32(255.0))[None, :])
            it.invoke()
            pred.append(int(np.argmax(it.get_tensor(out["index"])[0])))
        return np.array(pred), (0.0, 0)
    scale, zero_point = inp["quantization"]
    table = input_table(scale, zero_point, normalize)
    pred = []
    for x in x_u8:
        it.set_tensor(inp["index"], table[x][None, :])
        it.invoke()
        pred.append(int(np.argmax(it.get_tensor(out["index"])[0])))
    return np.array(pred), (float(scale), int(zero_point))


# ---------------------------------------------------------------------------------------------------
# 4. TFLite Micro on the chip
# ---------------------------------------------------------------------------------------------------
MAIN_TFLM = r"""
#include <cstdio>
#include <cstdint>
#include <cmath>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "driver/uart.h"
#include "esp_timer.h"
#include "esp_log.h"
#include "esp_heap_caps.h"
#include <cstring>
#ifdef USB_SERIAL_JTAG
#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"
#endif
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "model_tflite.h"
#ifdef PER_OP                                     /* --per-op: CPU cycles of every operator, one "P:" line per image */
#include "esp_cpu.h"
#include "tensorflow/lite/micro/micro_profiler_interface.h"
class OpCycles : public tflite::MicroProfilerInterface {
  public:
    static const int MAX = 32;
    const char* tag[MAX];
    uint32_t t0[MAX], cyc[MAX];
    int n = 0;
    uint32_t BeginEvent(const char* t) override {
        if (n >= MAX) return MAX;
        tag[n] = t;
        t0[n] = esp_cpu_get_cycle_count();
        return (uint32_t)n++;
    }
    void EndEvent(uint32_t h) override {
        const uint32_t now = esp_cpu_get_cycle_count();
        if (h < (uint32_t)MAX) cyc[h] = now - t0[h];
    }
};
static OpCycles prof;
#define PROFILER (&prof)
#else
#define PROFILER nullptr
#endif

static uint8_t arena[ARENA_KB * 1024] __attribute__((aligned(16)));
static uint8_t x[N_INPUTS];
static int8_t q8[256];
#ifdef FLOAT_IO                                   /* FP32 model (--float): float input pixel / 255, float output */
#define SET_IN(i) (inp->data.f[(i)] = x[(i)] / 255.0f)
#define OUT_V(j) (out->data.f[(j)])
#else
#define SET_IN(i) (inp->data.int8[(i)] = q8[x[(i)]])
#define OUT_V(j) (out->data.int8[(j)])
#endif

static void read_exact(uint8_t* d, size_t n) {
    size_t r = 0;
#ifdef USB_SERIAL_JTAG
    while (r < n) { int k = usb_serial_jtag_read_bytes(d + r, n - r, portMAX_DELAY); if (k > 0) r += (size_t)k; }
#else
    while (r < n) { int k = uart_read_bytes(UART_NUM_0, d + r, n - r, portMAX_DELAY); if (k > 0) r += (size_t)k; }
#endif
}

extern "C" void app_main(void) {
    esp_log_level_set("*", ESP_LOG_WARN);
#ifdef USB_SERIAL_JTAG
    /* the S3's native USB port (--usb): the same protocol, the host sends 0x55 when it listens */
    usb_serial_jtag_driver_config_t usb = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
    usb.rx_buffer_size = 8192;
    usb.tx_buffer_size = 4096;
    usb_serial_jtag_driver_install(&usb);
    usb_serial_jtag_vfs_use_driver();
#else
    uart_driver_install(UART_NUM_0, 8192, 0, 0, nullptr, 0);
    uart_wait_tx_done(UART_NUM_0, pdMS_TO_TICKS(100));
    uart_set_baudrate(UART_NUM_0, BAUD_RATE);
#endif
    vTaskDelay(pdMS_TO_TICKS(50));
#ifdef MODEL_IN_RAM
    /* copy the whole .tflite (weights included) to internal RAM: no flash cache misses */
    uint8_t* copy_buf = (uint8_t*)heap_caps_aligned_alloc(16, g_model_len, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!copy_buf) { printf("\nERROR:no RAM for the model copy (%u bytes)\n", (unsigned)g_model_len); fflush(stdout); while (true) vTaskDelay(portMAX_DELAY); }
    memcpy(copy_buf, g_model, g_model_len);
    const tflite::Model* model = tflite::GetModel(copy_buf);
#else
    const tflite::Model* model = tflite::GetModel(g_model);
#endif
    const size_t heap0 = esp_get_free_heap_size();   /* heap taken by the interpreter (besides its arena) */
    static tflite::MicroMutableOpResolver<6> ops;
    ops.AddFullyConnected(); ops.AddReshape(); ops.AddQuantize(); ops.AddDequantize(); ops.AddSoftmax(); ops.AddRelu();
    static tflite::MicroInterpreter it(model, ops, arena, sizeof arena, nullptr, PROFILER);
    if (it.AllocateTensors() != kTfLiteOk) { printf("\nERROR:AllocateTensors failed\n"); fflush(stdout); while (true) vTaskDelay(portMAX_DELAY); }
    const int heap_used = (int)heap0 - (int)esp_get_free_heap_size();
    TfLiteTensor* inp = it.input(0);
    TfLiteTensor* out = it.output(0);
#ifndef FLOAT_IO
    for (int p = 0; p < 256; p++) {
        float q = roundf((p / 255.0f) / inp->params.scale) + inp->params.zero_point;
        q8[p] = (int8_t)(q < -128 ? -128 : (q > 127 ? 127 : q));
    }
#endif
#ifdef USB_SERIAL_JTAG
    uint8_t hello = 0;
    while (hello != 0x55) read_exact(&hello, 1);
#endif
    printf("\nTFLITE ready | arena used %u bytes\n", (unsigned)it.arena_used_bytes());
    fflush(stdout);
    while (true) {
        uint8_t mark = 0;
        read_exact(&mark, 1);
        if (mark == 0x55) {                           /* the host asks for the ready line again */
            printf("\nTFLITE ready | arena used %u bytes\n", (unsigned)it.arena_used_bytes());
            fflush(stdout);
            continue;
        }
        if (mark == 0x5A) {                           /* memory request, as SYMBEX's firmware: stack never touched
                                                         (bytes) of its reserve, the interpreter and resolver objects,
                                                         the input buffer + quantization table, the heap they took */
            printf("MEM:%u,%u,%u,%u,%d\n", (unsigned)uxTaskGetStackHighWaterMark(NULL),
                   (unsigned)CONFIG_ESP_MAIN_TASK_STACK_SIZE, (unsigned)(sizeof it + sizeof ops),
                   (unsigned)(sizeof x + sizeof q8), heap_used);
            fflush(stdout);
            continue;
        }
        if (mark == 0xE5) {                           /* energy loop, as SYMBEX's firmware: + 4 bytes of ms (LE), runs
                                                         the last image again and again, then "L:count,elapsed_us,class" */
            uint8_t t[4];
            read_exact(t, 4);
            const int64_t ms = (int64_t)t[0] | (int64_t)t[1] << 8 | (int64_t)t[2] << 16 | (int64_t)t[3] << 24;
            const int64_t start = esp_timer_get_time(), end = start + 1000 * ms;
            int64_t now = start;
            unsigned count = 0;
            int c = 0;
            while (now < end) {
                for (int i = 0; i < N_INPUTS; i++) SET_IN(i);
                it.Invoke();
                c = 0;
                for (int j = 1; j < N_CLASSES; j++) if (OUT_V(j) > OUT_V(c)) c = j;
                count++;
                now = esp_timer_get_time();
            }
            printf("L:%u,%lld,%d\n", count, (long long)(now - start), c);
            fflush(stdout);
            continue;
        }
        if (mark != 0xA5) continue;
        read_exact(x, sizeof x);
        int64_t t0 = esp_timer_get_time();
        for (int i = 0; i < N_INPUTS; i++) SET_IN(i);
#ifdef PER_OP
        prof.n = 0;
#endif
        it.Invoke();
        int c = 0;
        for (int j = 1; j < N_CLASSES; j++) if (OUT_V(j) > OUT_V(c)) c = j;
        int64_t t1 = esp_timer_get_time();
        printf("T:%d,%lld\n", c, (long long)(t1 - t0));
#ifdef PER_OP
        printf("P:");
        for (int k = 0; k < prof.n && k < OpCycles::MAX; k++) printf("%s%s=%u", k ? "|" : "", prof.tag[k], (unsigned)prof.cyc[k]);
        printf("\n");
#endif
        fflush(stdout);
    }
}
"""


MAIN_TFLM_PICO = r"""
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"
#include "model_tflite.h"
#include <Arduino.h>   /* after TFLite Micro: its abs / round macros (RISC-V build) break TFLite Micro's templates */

static uint8_t arena[ARENA_KB * 1024] __attribute__((aligned(16)));
static uint8_t x[N_INPUTS];
static int8_t q8[256];
#ifdef FLOAT_IO                                   /* FP32 model (--float): float input pixel / 255, float output */
#define SET_IN(i) (inp->data.f[(i)] = x[(i)] / 255.0f)
#define OUT_V(j) (out->data.f[(j)])
#else
#define SET_IN(i) (inp->data.int8[(i)] = q8[x[(i)]])
#define OUT_V(j) (out->data.int8[(j)])
#endif

static void read_exact(uint8_t* d, size_t n) {
    size_t r = 0;
    while (r < n) { int k = Serial.read(); if (k >= 0) d[r++] = (uint8_t)k; }
}

static void halt(const char* msg) {
    while (true) { Serial.printf("\nERROR:%s\n", msg); delay(1000); }
}

void setup() {
    Serial.begin(BAUD_RATE);
#ifdef MODEL_IN_RAM
    /* copy the whole .tflite (weights included) to RAM: no flash (XIP cache) misses */
    uint8_t* copy_buf = (uint8_t*)aligned_alloc(16, (g_model_len + 15) & ~(size_t)15);
    if (!copy_buf) halt("no RAM for the model copy");
    memcpy(copy_buf, g_model, g_model_len);
    const tflite::Model* model = tflite::GetModel(copy_buf);
#else
    const tflite::Model* model = tflite::GetModel(g_model);
#endif
    static tflite::MicroMutableOpResolver<6> ops;
    ops.AddFullyConnected(); ops.AddReshape(); ops.AddQuantize(); ops.AddDequantize(); ops.AddSoftmax(); ops.AddRelu();
    static tflite::MicroInterpreter it(model, ops, arena, sizeof arena);
    if (it.AllocateTensors() != kTfLiteOk) halt("AllocateTensors failed");
    TfLiteTensor* inp = it.input(0);
    TfLiteTensor* out = it.output(0);
#ifndef FLOAT_IO
    for (int p = 0; p < 256; p++) {
        float q = roundf((p / 255.0f) / inp->params.scale) + inp->params.zero_point;
        q8[p] = (int8_t)(q < -128 ? -128 : (q > 127 ? 127 : q));
    }
#endif
    while (true) {                                    /* the host sends 0x55 when it listens, 0xA5 + image to run */
        uint8_t mark = 0;
        read_exact(&mark, 1);
        if (mark == 0x55) {
            Serial.printf("\nTFLITE ready | arena used %u bytes\n", (unsigned)it.arena_used_bytes());
            continue;
        }
        if (mark != 0xA5) continue;
        read_exact(x, sizeof x);
        uint32_t t0 = micros();
        for (int i = 0; i < N_INPUTS; i++) SET_IN(i);
        it.Invoke();
        int c = 0;
        for (int j = 1; j < N_CLASSES; j++) if (OUT_V(j) > OUT_V(c)) c = j;
        uint32_t t1 = micros();
        Serial.printf("T:%d,%lu\n", c, (unsigned long)(t1 - t0));
    }
}

void loop() {}
"""


def pico_tflm_tree(board):
    """TensorFlow Lite Micro source tree for the Pico 2, generated once in benchmarks/data/tflm_pico/ with the
    official create_tflm_tree.py at TFLM_COMMIT: CMSIS-NN kernels for pico2_arm (Cortex-M33), the reference kernels
    for pico2_riscv. Two fixes for the Arduino-Pico core: flatbuffers skips <cstdint> when ARDUINO is defined
    (base.h patched to always include it), and the CMSIS-NN tree takes the generic debug_log.cc / micro_time.cc
    (the cortex_m_generic ones expect a semihosting / SysTick setup; this firmware times with micros())."""
    cmsis = board == "pico2_arm"
    tree = os.path.abspath(os.path.join(TFLM_DIR, "tree_cmsis_nn" if cmsis else "tree_reference"))
    if os.path.exists(os.path.join(tree, "library.json")):
        return tree
    repo = os.path.abspath(os.path.join(TFLM_DIR, "tflite-micro"))
    run = lambda cmd: subprocess.run(cmd, cwd=repo, check=True)
    if not os.path.isdir(os.path.join(repo, ".git")):
        print(f"[*] downloading TensorFlow Lite Micro {TFLM_COMMIT[:10]} (once)")
        os.makedirs(repo, exist_ok=True)
        run(["git", "init", "-q"])
        run(["git", "remote", "add", "origin", TFLM_REPO])
    run(["git", "fetch", "-q", "--depth", "1", "origin", TFLM_COMMIT])
    run(["git", "checkout", "-q", TFLM_COMMIT])
    print(f"[*] generating the TFLite Micro tree ({'CMSIS-NN' if cmsis else 'reference'} kernels; the first time it "
          "downloads its third-party code)")
    if os.path.isdir(tree):
        shutil.rmtree(tree)
    cmd = [sys.executable, "tensorflow/lite/micro/tools/project_generation/create_tflm_tree.py"]
    if cmsis:
        cmd.append("--makefile_options=TARGET=cortex_m_generic TARGET_ARCH=cortex-m33 OPTIMIZED_KERNEL_DIR=cmsis_nn")
    run(cmd + [tree])
    micro = os.path.join(tree, "tensorflow", "lite", "micro")
    if cmsis:
        shutil.rmtree(os.path.join(micro, "cortex_m_generic"), ignore_errors=True)
        for f in ("debug_log.cc", "micro_time.cc"):
            shutil.copy(os.path.join(repo, "tensorflow", "lite", "micro", f), os.path.join(micro, f))
    base_h = os.path.join(tree, "third_party", "flatbuffers", "include", "flatbuffers", "base.h")
    text = open(base_h).read()
    old = "#ifndef ARDUINO\n#include <cstdint>\n#endif\n"
    if text.count(old) != 1:
        sys.exit(f"[X] {base_h}: the <cstdint> guard changed, update pico_tflm_tree()")
    open(base_h, "w").write(text.replace(old, "#include <cstdint>\n"))
    flags = ["-I.", "-Ithird_party/flatbuffers/include", "-Ithird_party/gemmlowp", "-Ithird_party/kissfft",
             "-Ithird_party/ruy"]
    if cmsis:
        flags += ["-Ithird_party/cmsis_nn", "-Ithird_party/cmsis_nn/Include", "-Ithird_party/cmsis/CMSIS/Core/Include",
                  "-DCMSIS_NN"]
    flags += ["-DTF_LITE_STATIC_MEMORY", "-DTF_LITE_DISABLE_X86_NEON", "-O2", "-Wno-unused-parameter"]
    json.dump({"name": "tflm", "version": "0.0.0",
               "build": {"flags": flags, "includeDir": ".", "srcDir": ".",
                         "srcFilter": ["+<*>", "-<signal/>", "-<third_party/kissfft/>",
                                       "-<tensorflow/lite/micro/test_helper*>"]}},
              open(os.path.join(tree, "library.json"), "w"), indent=1)
    return tree


def tflm_project_pico(project_dir, tflite, board, port, baud, arena_kb, n_inputs, n_classes, model_ram=False,
                      float_io=False, normalize=None):
    """PlatformIO project for the Pico 2 (Arduino-Pico core, as compiler_core/chip/core.py builds SYMBEX): the
    TFLite Micro tree of pico_tflm_tree() as a library, src/main.cc = MAIN_TFLM_PICO (the same resolver and
    input-table lines as MAIN_TFLM, which the other benchmarks' scripts replace), -O2, upload with picotool."""
    tree = pico_tflm_tree(board)
    src = os.path.join(project_dir, "src")
    os.makedirs(src, exist_ok=True)
    w = lambda r, t: open(os.path.join(project_dir, r), "w").write(t)
    w("platformio.ini", f"[env:{board}]\nplatform = raspberrypi\nboard = {BOARDS[board]}\nframework = arduino\n"
                        f"board_build.core = earlephilhower\nupload_protocol = picotool\nupload_port = {port}\n"
                        + ("board_build.mcu = rp2350-riscv\n" if board == "pico2_riscv" else "")
                        + f"lib_deps = symlink://{tree}\nlib_ldf_mode = deep+\n"
                        f"build_flags = -O2 -I{tree} -I{tree}/third_party/flatbuffers/include "
                        f"-I{tree}/third_party/gemmlowp -DTF_LITE_STATIC_MEMORY\nbuild_unflags = -Os\n")
    model_sources(w, tflite)
    w("src/main.cc", f"#define BAUD_RATE {baud}\n#define ARENA_KB {arena_kb}\n#define N_INPUTS {n_inputs}\n"
                     f"#define N_CLASSES {n_classes}\n" + ("#define MODEL_IN_RAM 1\n" if model_ram else "")
                     + ("#define FLOAT_IO 1\n" if float_io else "") + _normalized(MAIN_TFLM_PICO, normalize))


def _normalized(main, normalize):
    """the firmware text with the --normalize input table (unchanged when normalize is None)"""
    if normalize is None:
        return main
    if main.count(FIRMWARE_IN) != 1:
        sys.exit("[X] --normalize: the firmware's input-table line was not found")
    return main.replace(FIRMWARE_IN, firmware_in_normalized(*normalize))


def model_sources(w, tflite):
    """src/model_tflite.h / .cc: the .tflite as a const array (in flash), 16-byte aligned"""
    w("src/model_tflite.h", "#pragma once\n#include <cstddef>\nextern const unsigned char g_model[];\n"
                             "extern const size_t g_model_len;\n")
    lines = ['#include "model_tflite.h"', "alignas(16) const unsigned char g_model[] = {"]
    lines += ["  " + ", ".join(f"0x{b:02x}" for b in tflite[i:i + 16]) + "," for i in range(0, len(tflite), 16)]
    lines += ["};", f"const size_t g_model_len = {len(tflite)};"]
    w("src/model_tflite.cc", "\n".join(lines) + "\n")


def tflm_project(project_dir, tflite, board, port, baud, arena_kb, n_inputs, n_classes, model_ram=False, usb=False,
                 float_io=False, esp_nn=ESP_NN, per_op=False, esp_tflm=ESP_TFLM, normalize=None):
    """float_io: the model takes and gives float32 (the FP32 model, --float), not int8; esp_nn: the esp-nn version
    (ESP32 boards; TFLite Micro's kernels come from it); per_op: the firmware times every operator (cycle counter
    through TFLite Micro's profiler interface) and prints a "P:" line after each image; esp_tflm: the esp-tflite-micro
    version (ESP32 boards; from 1.4.2 on, schema_generated.h lives under tensorflow/lite/micro/schema); normalize:
    (mean, std) of a model that takes normalized pixels (--normalize), None: pixels / 255"""
    if board.startswith("pico2"):
        return tflm_project_pico(project_dir, tflite, board, port, baud, arena_kb, n_inputs, n_classes, model_ram,
                                 float_io, normalize)
    src = os.path.join(project_dir, "src")
    os.makedirs(src, exist_ok=True)
    for f in os.listdir(project_dir):
        if f.startswith("sdkconfig") and f != "sdkconfig.defaults":
            os.remove(os.path.join(project_dir, f))
    w = lambda r, t: open(os.path.join(project_dir, r), "w").write(t)
    w("platformio.ini", f"[env:{BOARDS[board]}]\nplatform = espressif32\nboard = {BOARDS[board]}\nframework = espidf\n"
                        f"monitor_speed = 115200\nupload_port = {port}\n")
    w("sdkconfig.defaults", "CONFIG_COMPILER_OPTIMIZATION_PERF=y\nCONFIG_ESP_DEFAULT_CPU_FREQ_MHZ_240=y\n"
                            "CONFIG_ESP32_DEFAULT_CPU_FREQ_240=y\nCONFIG_ESP32S3_DEFAULT_CPU_FREQ_240=y\n"
                            "CONFIG_ESP_MAIN_TASK_STACK_SIZE=16384\nCONFIG_LOG_DEFAULT_LEVEL_WARN=y\n"
                            "CONFIG_ESP_TASK_WDT_EN=n\nCONFIG_NN_OPTIMIZED=y\n"
                            + ("CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG=y\n" if usb else ""))
    w("CMakeLists.txt", "cmake_minimum_required(VERSION 3.16.0)\ninclude($ENV{IDF_PATH}/tools/cmake/project.cmake)\n"
                        f"project({os.path.basename(os.path.abspath(project_dir))})\n")
    w("src/CMakeLists.txt", 'idf_component_register(SRCS "main.cc" "model_tflite.cc" INCLUDE_DIRS ".")\n')
    # pinned: every ESP result was measured with 1.4.1 (1.4.2 moved schema_generated.h and does not build here).
    # esp-nn was NOT pinned before Dec 9, 2026: it came in as a dependency of esp-tflite-micro at its newest version
    # (1.4.1 in October, 1.5.0 on Nov 15, 1.6.0 on Dec 9); the provenance's idf_components says which one ran.
    w("src/idf_component.yml", f'dependencies:\n  espressif/esp-tflite-micro: "=={esp_tflm}"\n'
                               f'  espressif/esp-nn: "=={esp_nn}"\n')
    sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tools"))
    from compiler_core.chip.provenance import idf_components
    locked = idf_components(project_dir) or {}
    if locked and (locked.get("espressif/esp-nn") != esp_nn            # a pin change must resolve again
                   or locked.get("espressif/esp-tflite-micro", esp_tflm) != esp_tflm):
        os.remove(os.path.join(project_dir, "dependencies.lock"))
    model_sources(w, tflite)
    w("src/main.cc", f"#define BAUD_RATE {baud}\n#define ARENA_KB {arena_kb}\n#define N_INPUTS {n_inputs}\n"
                     f"#define N_CLASSES {n_classes}\n" + ("#define MODEL_IN_RAM 1\n" if model_ram else "")
                     + ("#define USB_SERIAL_JTAG 1\n" if usb else "") + ("#define FLOAT_IO 1\n" if float_io else "")
                     + ("#define PER_OP 1\n" if per_op else "")
                     + _normalized(MAIN_TFLM if esp_tflm == "1.4.1" else MAIN_TFLM.replace(
                         "tensorflow/lite/schema/schema_generated.h", "tensorflow/lite/micro/schema/schema_generated.h"),
                         normalize))


def measure_chip(project_dir, board, port, baud, x_u8, upload, usb=False, memory=None, ops=None):
    """ops: a list filled with one [(operator, cycles), ...] per image (a --per-op firmware's "P:" lines);
    memory: a dict filled (ESP32 boards) with the RAM besides the arena, measured as chip_test.py does for SYMBEX:
    stack_used (main task's reserve minus the bytes it never touched), objects (interpreter + op resolver),
    input_bytes (input buffer + quantization table), heap (taken while building the interpreter)"""
    import serial
    pico = board.startswith("pico2")
    if upload:
        if shutil.which("pio") is None:
            sys.exit("[X] PlatformIO (pio) not found in this environment: pip install platformio")
        print(f"[*] building and flashing {BOARDS[board]} (TFLite Micro; the first build downloads it)...")
        if subprocess.run(["pio", "run", "-d", project_dir, "--target", "upload"]).returncode != 0:
            sys.exit("[X] build or upload failed")
    if pico:                                             # its USB port re-enumerates after flashing: wait for it
        t0 = time.time()
        while True:
            try:
                s = serial.Serial(port, baud, timeout=1)
                break
            except (serial.SerialException, OSError):
                if time.time() - t0 > 30:
                    sys.exit(f"[X] {port} did not come back after flashing")
                time.sleep(0.5)
        time.sleep(1.0)
        s.reset_input_buffer()
        s.write(b"\x55")
        usb = True                                       # the same 0x55 handshake as the S3's native USB
    else:
        s = serial.Serial()
        s.port, s.baudrate, s.timeout = port, baud, 1
        s.dtr = False
        s.rts = False
        s.open()
        s.reset_input_buffer()
        if usb:                                          # native USB: opening the port resets the chip
            time.sleep(1.5)
            s.reset_input_buffer()
            s.write(b"\x55")
        else:
            s.rts = True
            time.sleep(0.15)
            s.rts = False
    arena, t0, warned = None, time.time(), False
    while True:
        l = s.readline().decode(errors="replace").strip()
        if usb and not l:
            s.write(b"\x55")                             # ask again for the ready line
        if "ERROR:" in l:
            sys.exit(f"[X] {l[l.index('ERROR:'):]} (raise --arena-kb)")
        if "TFLITE ready" in l:
            arena = int(l.split("arena used")[1].split()[0])
            break
        if not warned and time.time() - t0 > 8:
            print("    >>> the board did not answer the reset: press EN/RST once")
            warned = True
        if time.time() - t0 > 60:
            sys.exit("[X] the board did not start")
    pred, times = [], []
    for i in range(len(x_u8)):
        s.write(bytes([0xA5]) + np.ascontiguousarray(x_u8[i], dtype=np.uint8).tobytes())
        deadline = time.time() + 30                      # the reference kernels on Hazard3 take seconds per image
        while True:
            l = s.readline().decode(errors="replace").strip()
            if l.startswith("T:"):
                c, us = l[2:].split(",")
                pred.append(int(c))
                times.append(int(us))
                if ops is None:
                    break
            elif l.startswith("P:") and ops is not None and len(ops) < len(times):
                ops.append([(e.split("=")[0], int(e.split("=")[1])) for e in l[2:].split("|") if "=" in e])
                break
            if time.time() > deadline:
                sys.exit(f"[X] no answer for image {i}")
        if (i + 1) % max(1, len(x_u8) // 5) == 0:
            print(f"      {i + 1}/{len(x_u8)} | median {np.median(times) / 1000:.3f} ms")
    if memory is not None and not pico:
        s.write(bytes([0x5A]))
        deadline = time.time() + 5
        while time.time() < deadline:
            l = s.readline().decode(errors="replace").strip()
            if l.startswith("MEM:"):
                free, total, objects, input_bytes, heap = (int(v) for v in l[4:].split(","))
                memory.update(stack_used=total - free, stack_reserved=total, objects=objects,
                              input_bytes=input_bytes, heap=heap)
                break
    s.close()
    return np.array(pred), np.array(times), arena


def final_table(r_tfl, board):
    """Comparison with the SYMBEX side on the same board, in TWO tables, one per weight placement:
      flash  the usual deployment: the weights stay in flash (TFLite Micro's model array, SYMBEX's const header)
      RAM    best case of each one when it fits in RAM (TFLite: the whole .tflite copied at boot)
    Each SYMBEX row is compared against TFLite with the SAME placement."""
    import glob
    tflite = {}
    for suffix, place in (("", "flash"), ("_ram", "ram")):
        path = find_result("results", f"tflite_{board}{suffix}.json")
        if os.path.exists(path):
            tflite[place] = json.load(open(path))
    symbex = {"flash": [], "ram": []}
    for f in sorted(glob.glob(os.path.join("results", "earlier", f"symbex_s*_chip_{board}_*.json"))):
        d = json.load(open(f))
        if d.get("weights") in symbex and "accuracy" in d:
            seed = os.path.basename(f).split("_")[1]
            symbex[d["weights"]].append((f"SYMBEX {seed} ({str(d.get('arithmetic', '?')).upper()}, {d.get('popcount', '?')})",
                                         d["accuracy"], d["median_ms"], (d.get("model_flash") or 0) / 1024,
                                         d["ram"]["total"] / 1024))
    titles = {"flash": "WEIGHTS IN FLASH (the usual deployment)", "ram": "WEIGHTS IN RAM (best case, when the model fits)"}
    for place in ("flash", "ram"):
        if place not in tflite and not symbex[place]:
            continue
        print(f"\n    {titles[place]}  --  {board}, {MHZ[board]} MHz, one core")
        print(f"    {'model':<44}{'accuracy':>9}{'latency ms':>12}{'vs TFLite':>11}{'flash KB':>10}{'RAM KB':>9}")
        print("    " + "-" * 95)
        ref = tflite.get(place)
        rows = []
        if ref:
            ram = ref["arena_kb"] + (ref["flash_kb"] if place == "ram" else 0)
            rows.append(("INT8, official TFLite Micro", ref["accuracy"], ref["median_ms"], ref["flash_kb"], ram))
        rows += symbex[place]
        for name, acc, ms, fl, ram in rows:
            vs = f"{ref['median_ms'] / ms:>10.2f}x" if ref else f"{'-':>11}"
            print(f"    {name:<44}{acc:>8.2f}%{ms:>12.3f}{vs}{fl:>10.1f}{ram:>9.2f}")
        if not ref:
            print(f"    (no TFLite result with the model in {place} on {board} yet)")
        if not symbex[place]:
            print(f"    (no SYMBEX result with the weights in {place} on {board} yet: fashion_symbex.py --weights {place})")
    print("\n    vs TFLite > 1: faster than the official TFLite Micro INT8 with the same weight placement.")
    print("    RAM: SYMBEX = buffers + input + popcount table + stack (+ weights when in RAM); TFLite = tensor arena"
          " (+ the .tflite copy when in RAM).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", choices=sorted(BOARDS), default="")
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--samples", type=int, default=1000)
    ap.add_argument("--arena-kb", type=int, default=16)
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--validation", type=int, default=2000, help="validation images (the first N of the test set)")
    ap.add_argument("--model-ram", action="store_true",
                    help="copy the .tflite to internal RAM at boot (fair against SYMBEX --weights ram; the ESP32-S3 "
                         "has room for it, the classic ESP32 usually does not)")
    ap.add_argument("--table-only", action="store_true",
                    help="only print the comparison table from results/<board>/ (no conversion, no board needed)")
    ap.add_argument("--shape", default="256-128",
                    help="hidden widths h1-h2 of the FP32 model (models/fashion_mlp_<h1>_<h2>.pth, as in "
                         "fashion_sizing.py): INT8 of a network sized for binary; other than 256-128, results get "
                         "_h<h1>_<h2>")
    ap.add_argument("--fp32-epochs", type=int, default=None,
                    help="epochs of the FP32 model (default model.EPOCHS); others: models/fashion_mlp[...]_e<N>.pth, "
                         "results get _f<N>")
    ap.add_argument("--esp-nn", default=ESP_NN,
                    help=f"esp-nn version for the ESP32 boards (default {ESP_NN}); another one measures into its own "
                         "files (_espnn<version>), e.g. 1.4.1 = the October 2026 results")
    ap.add_argument("--usb", action="store_true", help="the ESP32-S3's native USB port (/dev/ttyACM0), not its UART")
    ap.add_argument("--float", dest="fp32", action="store_true",
                    help="the FP32 rung: convert the FP32 model with no quantization (float32 weights, input and "
                         "output) and run it with TFLite Micro's float kernels; results get _fp32, never overwrite INT8")
    ap.add_argument("--per-op", action="store_true",
                    help="ESP32 boards: time every operator (cycle counter, TFLite Micro's profiler interface); "
                         "own build folder and results file (_ops), never overwrites the plain timing")
    ap.add_argument("--model", help="measure this .tflite as it is, no FP32 model and no conversion (e.g. "
                                    "reference/fashion_int8_h128_512.tflite; --shape only labels it); results get _<file name>")
    ap.add_argument("--normalize", type=float, nargs=2, metavar=("MEAN", "STD"),
                    help="with --model: the model takes (pixels / 255 - MEAN) / STD (e.g. 0.2860 0.3530, a "
                         "tools/lowbit/export_tflite.py model); PC and firmware quantize that input")
    ap.add_argument("--sim", help="with --model: the tools/lowbit integer model (.npy) the .tflite was exported from; "
                                  "the PC interpreter and the board are also compared with its integer simulation, "
                                  "class by class, on the same int8 inputs (the exactness check of such a model)")
    args = ap.parse_args()
    if (args.normalize or args.sim) and not args.model:
        sys.exit("[X] --normalize / --sim: only with --model")
    if args.port and not args.port.startswith("/") and not args.port.upper().startswith("COM"):
        args.port = "/dev/" + args.port                  # "ttyUSB0" -> "/dev/ttyUSB0"
    if args.usb and args.board != "s3":
        sys.exit("[X] --usb: only the ESP32-S3 (--board s3) has a native USB-Serial-JTAG port")
    if args.per_op and args.board not in ("esp32", "s3"):
        sys.exit("[X] --per-op: ESP32 boards only (esp32, s3)")
    h1, h2 = (int(v) for v in args.shape.split("-"))
    tag = "" if (h1, h2) == (256, 128) else f"_h{h1}_{h2}"
    sys.path.insert(0, HERE)
    from model import EPOCHS
    fp32_epochs = args.fp32_epochs or EPOCHS
    tag += "" if fp32_epochs == EPOCHS else f"_f{fp32_epochs}"
    model_path = os.path.abspath(args.model) if args.model else None    # relative to where it is run
    if model_path:
        if not os.path.exists(model_path):
            sys.exit(f"[X] {model_path} not found")
        tag = "_" + os.path.splitext(os.path.basename(model_path))[0]   # never overwrites the converted model's results
    elif args.fp32:
        tag += "_fp32"
    kind = "FP32" if args.fp32 else "INT8"
    os.chdir(HERE)
    if args.table_only:
        board = args.board or "esp32"
        path = find_result("results", f"tflite_{board}{tag}{'_ram' if args.model_ram else ''}.json")
        if not os.path.exists(path):
            sys.exit(f"[X] {path} not found: measure the TFLite model on the board first (--board {board})")
        final_table(json.load(open(path)), board)
        return
    sys.path.insert(0, HERE)
    from model import get_fp32, validation_u8, calibration_u8
    x_val, y_val = validation_u8(args.validation)        # the same images the SYMBEX side validates
    if model_path:
        print(f"[*] 1-2. the given INT8 model, as it is: {model_path}")
        tflite = open(model_path, "rb").read()
        pred_k = None                                    # no FP32 model to compare with
    else:
        fp32_path = get_fp32(h1, h2, fp32_epochs)        # trained here if missing (models/)
        print(f"[*] 1-2. Keras rebuild of the original FP32 model and official {kind} conversion (TFLiteConverter)")
        layers = folded_weights(fp32_path)
        m = keras_model(layers)
        os.makedirs("runs/tflite", exist_ok=True)
        if args.fp32:
            tflite = convert_fp32(m)
            open(f"runs/tflite/fashion{tag}.tflite", "wb").write(tflite)
        else:
            calib = calibration_u8(1000).astype(np.float32) / 255.0
            tflite = convert_int8(m, calib)
            open(f"runs/tflite/fashion_int8{tag}.tflite", "wb").write(tflite)
        pred_k = np.argmax(m.predict(x_val.astype(np.float32) / 255.0, verbose=0), axis=1)
        print(f"    Keras FP32 rebuild: {100 * (pred_k == y_val).mean():.2f}% on {len(y_val)} validation images "
              f"(must match the original FP32 model)")

    print(f"[*] 3. {kind} on the PC (TFLite interpreter)")
    pred_pc, (in_scale, zero_point) = evaluate_pc(tflite, x_val, args.normalize)
    pred_sim = None
    if args.sim:                                         # the integer simulation on the same int8 codes
        sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tools"))
        from lowbit.quantize import run_integer
        codes = input_table(in_scale, zero_point, args.normalize)[x_val].astype(np.int64)
        pred_sim = np.argmax(run_integer(list(np.load(os.path.abspath(args.sim), allow_pickle=True)), codes), axis=1)
        print(f"    integer simulation ({args.sim}): accuracy {100 * (pred_sim == y_val).mean():.2f}%, same class as "
              f"the PC interpreter {100 * (pred_sim == pred_pc).mean():.2f}%")
    r_pc = dict(accuracy=100 * float((pred_pc == y_val).mean()),
                acuerdo_fp32=None if pred_k is None else 100 * float((pred_pc == pred_k).mean()),
                tflite_bytes=len(tflite), input_scale=in_scale, input_zero_point=zero_point, n=len(y_val),
                shape=f"784-{h1}-{h2}-10", precision=kind.lower())
    if model_path:
        r_pc["model"] = os.path.relpath(model_path, HERE)
    if args.normalize:
        r_pc["normalize"] = list(args.normalize)
    if pred_sim is not None:
        r_pc.update(sim=args.sim, equal_sim=100 * float((pred_pc == pred_sim).mean()))
    r_pc["provenance"] = run_provenance(fp32_path=None if model_path else fp32_path)
    same = "not compared" if pred_k is None else f"{r_pc['acuerdo_fp32']:.2f}%"
    print(f"    accuracy {r_pc['accuracy']:.2f}% | same class as FP32 {same} | "
          f".tflite {len(tflite) / 1024:.1f} KB | input scale {in_scale:.6f}, zero point {zero_point}")
    write_json(results_file("results", f"tflite_pc{tag}.json"), r_pc)   # atomic: boards measured in parallel

    if args.board:
        print(f"[*] 4. {kind} on the chip ({args.board}, TensorFlow Lite Micro)")
        n = min(args.samples, len(x_val))
        nn_tag = "" if args.esp_nn == ESP_NN or args.board.startswith("pico2") else f"_espnn{args.esp_nn}"
        op_tag = "_ops" if args.per_op else ""
        project_dir = f"runs/tflite/chip_{args.board}{tag}{nn_tag}{op_tag}"
        tflm_project(project_dir, tflite, args.board, args.port, args.baud, args.arena_kb, 784, 10, args.model_ram,
                     args.usb, float_io=args.fp32, esp_nn=args.esp_nn, per_op=args.per_op, normalize=args.normalize)
        ops = [] if args.per_op else None
        pred, times, arena = measure_chip(project_dir, args.board, args.port, args.baud, x_val[:n], not args.no_upload,
                                          args.usb, ops=ops)
        r = dict(board=args.board, model_ram=args.model_ram, n=n, shape=f"784-{h1}-{h2}-10", precision=kind.lower(),
                 accuracy=100 * float((pred == y_val[:n]).mean()),
                 equal_pc=100 * float((pred == pred_pc[:n]).mean()), median_ms=float(np.median(times)) / 1000,
                 min_ms=float(np.min(times)) / 1000, arena_kb=arena / 1024, flash_kb=len(tflite) / 1024)
        if args.per_op:
            if len(ops) != n or any(len(o) != len(ops[0]) for o in ops) or not ops[0]:
                sys.exit(f"[X] --per-op: {len(ops)} operator lines for {n} images (lost serial lines?): not saved")
            mhz = MHZ[args.board]
            cyc = np.array([[c for _, c in o] for o in ops], dtype=np.float64)
            r["ops"] = [dict(op=name, mean_us=float(cyc[:, k].mean()) / mhz, median_us=float(np.median(cyc[:, k])) / mhz)
                        for k, (name, _) in enumerate(ops[0])]
            r["ops_sum_mean_us"] = float(cyc.sum(1).mean()) / mhz
            print("    per operator (us, mean): " + " | ".join(f"{k}. {o['op']} {o['mean_us']:.1f}"
                                                         for k, o in enumerate(r["ops"]))
                  + f" | sum {r['ops_sum_mean_us']:.1f} (whole Invoke + input copy: median {r['median_ms'] * 1000:.1f})")
        if args.normalize:
            r["normalize"] = list(args.normalize)
        if pred_sim is not None:                         # the exactness check: the board against the simulation
            r.update(sim=args.sim, equal_sim=100 * float((pred == pred_sim[:n]).mean()))
            print(f"    ON THE CHIP vs the integer simulation: {r['equal_sim']:.2f}% same class"
                  + ("" if r["equal_sim"] == 100 else " [!] NOT exact"))
        r["provenance"] = run_provenance(args.board, project_dir, None if model_path else fp32_path)
        status = "OK" if r["equal_pc"] == 100 else "[!] differs from the PC interpreter"
        if pred_sim is not None and r["equal_sim"] == 100:   # the reference of a --sim model is its simulation
            status = "(x86 kernels round near-ties apart; the board equals the integer simulation)"
        print(f"\n    ON THE CHIP: equal to the PC interpreter {r['equal_pc']:.2f}% {status} | accuracy {r['accuracy']:.2f}%"
              f" | latency median {r['median_ms']:.3f} ms | arena {r['arena_kb']:.1f} KB | model {r['flash_kb']:.1f} KB")
        suffix = tag + nn_tag + ("_ram" if args.model_ram else "") + op_tag
        out = write_json(results_file("results", f"tflite_{args.board}{suffix}.json"), r)
        if not tag:                                      # the table compares with the SYMBEX side of 256-128
            final_table(r, args.board)
        else:
            print(f"    -> {out}")


if __name__ == "__main__":
    main()
