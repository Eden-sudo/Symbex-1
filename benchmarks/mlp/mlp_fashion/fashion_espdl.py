"""
fashion_espdl.py -- Espressif's own INT8 framework, ESP-DL, on the mlp_fashion network: the manufacturer's toolchain
next to TFLite Micro (fashion_tflite.py) and SYMBEX, same FP32 starting model.

Steps:
  1. load the SAME FP32 model as every other rung (models/fashion_mlp_<h1>_<h2>.pth, its sha256 is recorded) and fold
     each BatchNorm into its Linear layer; the input normalization (x / 255 - MEAN) / STD stays outside the model
  2. post-training INT8 quantization with esp-ppq (Espressif's quantizer; default ESP-DL setting, nothing tuned),
     calibrated on 1,000 TRAINING images (model.calibration_u8, outside the validation split) -> .espdl model.
     esp-ppq has its own Python environment (it pins onnx / torch versions env_bench does not use): this script runs
     in env_bench and calls itself with --ppq-python for the quantization step only
  3. accuracy on the PC with esp-ppq's simulation of the quantized model: validation split (6,000 training images)
     and test set (10,000)
  4. with --board: ESP-IDF project with ESP-DL, flashed with PlatformIO. The int8 inputs (quantized on the PC, as
     esp-ppq does) are stored in the firmware; the chip runs each image, times model->run() and prints its int8
     output. Every output must equal esp-ppq's simulation (all 10 values, image by image); a run that loses lines
     or differs is not a result (lost lines: nothing saved; a difference: saved as *_MISMATCH.json)
Weights: --weights flash (the model read from flash, ESP-DL's param_copy = false) and/or ram (param_copy = true: the
weights copied into internal RAM). Measurement rule (Dec 10, 2026): flash on every chip; RAM where it fits.

Environment (once):
  python3.12 -m venv /data/agent_work/env_espdl   # any folder
  /data/agent_work/env_espdl/bin/pip install "esp-ppq[cpu]==1.3.16" --extra-index-url https://download.pytorch.org/whl/cpu
  ~/.platformio/penv/.espidf-6.1.0/bin/python -m pip install pyyaml   # ESP-DL's build step needs it (first build)
Run (from env_bench):
  python fashion_espdl.py --shape 128-512 --ppq-python /data/agent_work/env_espdl/bin/python            # PC only
  python fashion_espdl.py --shape 128-512 --ppq-python ... --board s3 --port /dev/ttyACM0 --usb --weights both
  python fashion_espdl.py --shape 128-512 --ppq-python ... --board esp32 --port /dev/ttyUSB0
Results: results/pc/espdl_pc_h<h1>_<h2>.json and results/<board>/espdl_<board>_h<h1>_<h2>.json.
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# pinned: the versions of the first measurement (Dec 10, 2026); the result files record what ran
ESP_DL = "3.3.16"
ESP_PPQ = "1.3.16"
BOARDS = {"esp32": "esp32dev", "s3": "esp32-s3-devkitc-1"}
PPQ_TARGET = {"esp32": "c", "s3": "esp32s3"}     # esp-ppq's name for each chip ("c": plain C kernels, no SIMD)
N_CLASSES = 10


# ---------------------------------------------------------------------------------------------------
# 1. FP32 model, folded (env_bench)
# ---------------------------------------------------------------------------------------------------
def folded_layers(pth, h1, h2):
    """[(W, b, relu)] of the FP32 model with each BatchNorm folded into its Linear layer (what TFLite's converter
    and esp-ppq do too); input = the normalized pixels"""
    import torch
    from model import FashionMLP
    net = FashionMLP(h1, h2)
    net.load_state_dict(torch.load(pth, map_location="cpu"))
    net.eval()
    r = net.red
    out = []
    for lin, bn in ((r[1], r[2]), (r[4], r[5])):
        k = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach()
        out.append(((lin.weight.detach() * k[:, None]).numpy(), (bn.bias - bn.running_mean * k).detach().numpy(), True))
    out.append((r[7].weight.detach().numpy(), r[7].bias.detach().numpy(), False))
    return out


def normalized(u8):
    from model import MEAN, STD
    return ((u8.astype(np.float32) / np.float32(255) - np.float32(MEAN)) / np.float32(STD)).astype(np.float32)


def validation_split_u8():
    """The 6,000 validation images carved out of the training set (model.split_indices), raw uint8 + labels"""
    from model import _fashion, split_indices
    tr = _fashion(True)
    held = np.array(split_indices(len(tr))[1])
    return tr.data.numpy()[held].reshape(-1, 784), tr.targets.numpy()[held].astype("int64")


def test_u8():
    from model import _fashion
    te = _fashion(False)
    return te.data.numpy().reshape(-1, 784), te.targets.numpy().astype("int64")


# ---------------------------------------------------------------------------------------------------
# 2-3. esp-ppq quantization and simulation (runs in the esp-ppq environment: --worker)
# ---------------------------------------------------------------------------------------------------
def worker(npz_in, out_dir, target):
    """Quantizes the folded model with esp-ppq, exports the .espdl, and returns through out_dir/sim.npz the int8
    inputs (quantized as esp-ppq does: round half up, clip to [-128, 127]) and the int8 outputs of its simulation"""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    from esp_ppq.api import espdl_quantize_torch
    from esp_ppq.executor import TorchExecutor
    import esp_ppq
    d = np.load(npz_in)
    layers = []
    n_layers = sum(1 for k in d.files if k.startswith("W"))          # Fashion 3, Digits 2: ReLU after all but the last
    for i in range(n_layers):
        W, b = d[f"W{i}"], d[f"b{i}"]
        lin = nn.Linear(W.shape[1], W.shape[0])
        lin.weight.data = torch.tensor(W)
        lin.bias.data = torch.tensor(b)
        layers += [lin] + ([nn.ReLU()] if i < n_layers - 1 else [])
    net = nn.Sequential(*layers).eval()
    calib = DataLoader(TensorDataset(torch.tensor(d["calib"])), batch_size=1)
    espdl = os.path.join(out_dir, str(d["name"]) + ".espdl" if "name" in d else "fashion.espdl")
    graph = espdl_quantize_torch(model=net, espdl_export_file=espdl, calib_dataloader=calib, calib_steps=len(calib),
                                 input_shape=[1, int(d["W0"].shape[1])], target=target, num_of_bits=8, collate_fn=lambda b: b[0],
                                 device="cpu", error_report=False, export_test_values=False)
    (in_var,) = graph.inputs.values()
    (out_var,) = graph.outputs.values()
    cin = in_var.dest_ops[0].input_quant_config[0]
    cout = out_var.source_op.output_quant_config[out_var.source_op.outputs.index(out_var)]
    s_in, s_out = float(cin.scale), float(cout.scale)
    for s in (s_in, s_out):                       # ESP-DL stores scales as exponents: they must be powers of two
        assert s == 2.0 ** round(np.log2(s)), f"scale {s} is not a power of two"
    ex = TorchExecutor(graph, device="cpu")
    res = {}
    for name in ("val", "test", "chip"):
        x = torch.tensor(d[name])
        q = torch.clamp(torch.floor(x / s_in + 0.5), cin.quant_min, cin.quant_max)          # ROUND_HALF_UP
        assert str(cin.rounding).endswith("ROUND_HALF_UP"), cin.rounding
        outs = []
        for i in range(0, len(q), 500):
            o = ex.forward(q[i:i + 500] * s_in)[0]
            outs.append(torch.round(o / s_out).to(torch.int64).numpy())
        o = np.concatenate(outs)
        assert o.min() >= -128 and o.max() <= 127
        res[f"q_{name}"] = q.to(torch.int8).numpy()
        res[f"out_{name}"] = o.astype(np.int8)
    np.savez(os.path.join(out_dir, "sim.npz"), exp_in=round(np.log2(s_in)), exp_out=round(np.log2(s_out)),
             esp_ppq=esp_ppq.__version__ if hasattr(esp_ppq, "__version__") else "", **res)


def quantize(args, layers, calib, sets, out_dir, name="fashion"):
    """esp-ppq step in its own environment (out_dir absolute when called from another benchmark: the worker runs
    from this folder); name = the .espdl file name"""
    os.makedirs(out_dir, exist_ok=True)
    npz = os.path.join(out_dir, "in.npz")
    np.savez(npz, calib=calib, name=name, **{f"W{i}": W for i, (W, _, _) in enumerate(layers)},
             **{f"b{i}": b for i, (_, b, _) in enumerate(layers)}, **sets)
    cmd = [args.ppq_python, os.path.abspath(__file__), "--worker", npz, "--out", out_dir,
           "--target", PPQ_TARGET[args.board or "s3"]]
    print(f"[*] esp-ppq quantization ({PPQ_TARGET[args.board or 's3']}, {len(calib)} training images to calibrate)")
    if subprocess.run(cmd, cwd=HERE).returncode != 0:
        sys.exit("[X] esp-ppq step failed (is --ppq-python the esp-ppq environment?)")
    return dict(np.load(os.path.join(out_dir, "sim.npz")))


# ---------------------------------------------------------------------------------------------------
# 4. ESP-DL on the chip
# ---------------------------------------------------------------------------------------------------
MAIN_ESPDL = r"""
#include <cstdio>
#include <cstring>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "driver/uart.h"
#include "esp_timer.h"
#include "esp_log.h"
#include "esp_heap_caps.h"
#ifdef USB_SERIAL_JTAG
#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"
#endif
#include "dl_model_base.hpp"

extern const uint8_t model_espdl[];
extern const int8_t images[N_IMG][N_IN];

static void read_exact(uint8_t* d, size_t n) {
    size_t r = 0;
#ifdef USB_SERIAL_JTAG
    while (r < n) { int k = usb_serial_jtag_read_bytes(d + r, n - r, portMAX_DELAY); if (k > 0) r += (size_t)k; }
#else
    while (r < n) { int k = uart_read_bytes(UART_NUM_0, d + r, n - r, portMAX_DELAY); if (k > 0) r += (size_t)k; }
#endif
}

/* one pass over every image: "R:image,us,o0 o1 ... o9" (int8 outputs), then "M:" with the internal RAM the model
   took while it was built (weights included when param_copy) and the stack never touched */
static void run(bool param_copy) {
    const size_t free0 = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    dl::Model* model = new dl::Model((const char*)model_espdl, fbs::MODEL_LOCATION_IN_FLASH_RODATA, 0,
                                     dl::MEMORY_MANAGER_GREEDY, nullptr, param_copy);
    const size_t used = free0 - heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    dl::TensorBase* in = model->get_inputs().begin()->second;
    dl::TensorBase* out = model->get_outputs().begin()->second;
    printf("B:%d,%d,%d\n", (int)param_copy, (int)in->exponent, (int)out->exponent);
    for (int n = 0; n < N_IMG; n++) {
        memcpy(in->data, images[n], N_IN);
        const int64_t t0 = esp_timer_get_time();
        model->run();
        const int64_t us = esp_timer_get_time() - t0;
        const int8_t* o = (const int8_t*)out->data;
        printf("R:%d,%lld", n, us);
        for (int c = 0; c < N_CLS; c++) printf("%c%d", c ? ' ' : ',', o[c]);
        printf("\n");
        if (n % 50 == 49) fflush(stdout);
    }
#if PROFILE
    /* time per module (ESP-DL's own get_module_info, esp_timer us): "P:pass,us,type,name" over PROFILE images */
    for (int k = 0; k < PROFILE && k < N_IMG; k++) {
        memcpy(in->data, images[k], N_IN);
        for (auto& kv : model->get_module_info())
            printf("P:%d,%u,%s,%s\n", k, (unsigned)kv.second.latency, kv.second.type.c_str(), kv.first.c_str());
        fflush(stdout);
    }
#endif
    printf("M:%d,%u,%u,%u\n", (int)param_copy, (unsigned)used, (unsigned)uxTaskGetStackHighWaterMark(NULL),
           (unsigned)CONFIG_ESP_MAIN_TASK_STACK_SIZE);
    fflush(stdout);
    delete model;
}

extern "C" void app_main(void) {
    esp_log_level_set("*", ESP_LOG_WARN);
#ifdef USB_SERIAL_JTAG
    usb_serial_jtag_driver_config_t usb = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
    usb.rx_buffer_size = 1024;
    usb.tx_buffer_size = 4096;
    usb_serial_jtag_driver_install(&usb);
    usb_serial_jtag_vfs_use_driver();
#else
    uart_driver_install(UART_NUM_0, 1024, 0, 0, nullptr, 0);
    uart_wait_tx_done(UART_NUM_0, pdMS_TO_TICKS(100));
    uart_set_baudrate(UART_NUM_0, BAUD_RATE);
#endif
    vTaskDelay(pdMS_TO_TICKS(50));
    uint8_t hello = 0;
    while (hello != 0x55) read_exact(&hello, 1);      /* the host sends 0x55 when it listens */
    printf("\nESPDL ready | images %d\n", N_IMG);
    fflush(stdout);
#if RUN_FLASH
    run(false);
#endif
#if RUN_RAM
    run(true);
#endif
    printf("DONE\n");
    fflush(stdout);
    while (true) vTaskDelay(portMAX_DELAY);
}
"""


def c_bytes(data, ctype, name, rows=None, cols=784):
    vals = np.asarray(data).reshape(-1)
    body = ",\n".join(",".join(str(int(v)) for v in vals[i:i + 64]) for i in range(0, len(vals), 64))
    dims = f"[{rows}][{cols}]" if rows else "[]"
    return f"#include <cstdint>\nalignas(16) extern const {ctype} {name}{dims} = {{\n{body}\n}};\n"


def espdl_project(project_dir, board, port, baud, espdl_path, q_imgs, weights, usb, profile=0):
    src = os.path.join(project_dir, "src")
    os.makedirs(src, exist_ok=True)
    for f in os.listdir(project_dir):
        if f.startswith("sdkconfig") and f != "sdkconfig.defaults":
            os.remove(os.path.join(project_dir, f))
    w = lambda r, t: open(os.path.join(project_dir, r), "w").write(t)
    w("platformio.ini", f"[env:{BOARDS[board]}]\nplatform = espressif32@7.1.3\nboard = {BOARDS[board]}\n"
                        f"framework = espidf\nmonitor_speed = 115200\nupload_port = {port}\n"
                        "board_build.partitions = partitions.csv\n")
    w("partitions.csv", "nvs,data,nvs,0x9000,0x6000,\nphy_init,data,phy,0xf000,0x1000,\nfactory,app,factory,0x10000,0x300000,\n")
    w("sdkconfig.defaults", "CONFIG_COMPILER_OPTIMIZATION_PERF=y\nCONFIG_ESP_DEFAULT_CPU_FREQ_MHZ_240=y\n"
                            "CONFIG_ESP32_DEFAULT_CPU_FREQ_240=y\nCONFIG_ESP32S3_DEFAULT_CPU_FREQ_240=y\n"
                            "CONFIG_ESP_MAIN_TASK_STACK_SIZE=16384\nCONFIG_LOG_DEFAULT_LEVEL_WARN=y\n"
                            "CONFIG_ESP_TASK_WDT_EN=n\nCONFIG_ESPTOOLPY_FLASHSIZE_4MB=y\n"
                            "CONFIG_PARTITION_TABLE_CUSTOM=y\nCONFIG_PARTITION_TABLE_CUSTOM_FILENAME=\"partitions.csv\"\n"
                            + ("CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG=y\n" if usb else ""))
    w("CMakeLists.txt", "cmake_minimum_required(VERSION 3.16.0)\ninclude($ENV{IDF_PATH}/tools/cmake/project.cmake)\n"
                        f"project({os.path.basename(os.path.abspath(project_dir))})\n")
    w("src/CMakeLists.txt", 'idf_component_register(SRCS "main.cpp" "model_data.cpp" "images.cpp" INCLUDE_DIRS ".")\n')
    w("src/idf_component.yml", f'dependencies:\n  espressif/esp-dl: "=={ESP_DL}"\n')
    w("src/model_data.cpp", c_bytes(np.frombuffer(open(espdl_path, "rb").read(), np.uint8), "uint8_t", "model_espdl"))
    w("src/images.cpp", c_bytes(q_imgs, "int8_t", "images", rows=len(q_imgs), cols=q_imgs.shape[1]))
    w("src/main.cpp", f"#define BAUD_RATE {baud}\n#define N_IMG {len(q_imgs)}\n#define N_IN {q_imgs.shape[1]}\n"
                      f"#define N_CLS {N_CLASSES}\n#define PROFILE {int(profile)}\n"
                      f"#define RUN_FLASH {int(weights in ('flash', 'both'))}\n#define RUN_RAM {int(weights in ('ram', 'both'))}\n"
                      + ("#define USB_SERIAL_JTAG 1\n" if usb else "") + MAIN_ESPDL)


def measure_chip(project_dir, port, baud, n_img, weights, upload, usb):
    """{'flash' / 'ram': dict(out int8 [n x 10], us [n], exponents, memory)}; exits if lines are lost"""
    import serial
    if upload:
        if shutil.which("pio") is None:
            sys.exit("[X] PlatformIO (pio) not found in this environment: pip install platformio")
        print("[*] building and flashing (ESP-IDF + ESP-DL; the first build downloads it)...")
        if subprocess.run(["pio", "run", "-d", project_dir, "--target", "upload"]).returncode != 0:
            sys.exit("[X] build or upload failed")
    s = serial.Serial()
    s.port, s.baudrate, s.timeout = port, baud, 0.5
    s.dtr = False
    s.rts = False
    s.open()
    if usb:
        time.sleep(1.5)
    else:
        s.rts = True
        time.sleep(0.15)
        s.rts = False
    s.reset_input_buffer()
    t0, ready = time.time(), False
    while not ready:
        s.write(b"\x55")
        for _ in range(4):
            l = s.readline().decode(errors="replace").strip()
            if "ESPDL ready" in l:
                ready = True
                break
        if time.time() - t0 > 60:
            sys.exit("[X] the board did not start (press EN/RST once)")
    modes = [m for m in ("flash", "ram") if weights in (m, "both")]
    res = {m: dict(out=np.zeros((n_img, N_CLASSES), np.int8), us=np.zeros(n_img, np.int64), seen=0) for m in modes}
    cur, deadline = None, time.time() + 120          # silence limit: renewed by every line (slow nets run for minutes)
    while True:
        l = s.readline().decode(errors="replace").strip()
        if l:
            deadline = time.time() + 120
        if l.startswith("B:"):
            pc, ei, eo = (int(v) for v in l[2:].split(","))
            cur = res["ram" if pc else "flash"]
            cur.update(exp_in=ei, exp_out=eo)
            print(f"    {'RAM' if pc else 'flash'}: running {n_img} images...")
        elif l.startswith("R:") and cur is not None:
            head, vals = l[2:].split(",", 2)[:2], l[2:].split(",", 2)[2]
            i = int(head[0])
            cur["us"][i] = int(head[1])
            cur["out"][i] = np.array(vals.split(), dtype=np.int64)
            cur["seen"] += 1
        elif l.startswith("P:") and cur is not None:
            k, us, typ, mod = l[2:].split(",", 3)
            cur.setdefault("layers", []).append(dict(image=int(k), us=int(us), type=typ, name=mod))
        elif l.startswith("M:"):
            pc, used, free_stack, stack = (int(v) for v in l[2:].split(","))
            res["ram" if pc else "flash"].update(model_internal_ram=used, stack_used=stack - free_stack)
        elif l == "DONE":
            break
        if "abort()" in l or "Guru Meditation" in l:
            sys.exit(f"[X] the chip crashed: {l}")
        if time.time() > deadline:
            sys.exit("[X] the chip stopped answering (no line for 120 s)")
    s.close()
    for m, r in res.items():
        if r["seen"] != n_img:
            sys.exit(f"[X] {m}: {r['seen']} of {n_img} result lines arrived (lost serial lines): nothing saved")
    return res


# ---------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    ap.add_argument("--out", help=argparse.SUPPRESS)
    ap.add_argument("--target", help=argparse.SUPPRESS)
    ap.add_argument("--shape", default="128-512", help="hidden widths h1-h2 of the FP32 model (models/)")
    ap.add_argument("--ppq-python", default=os.environ.get("ESPDL_PYTHON", ""),
                    help="python of the esp-ppq environment (or env ESPDL_PYTHON)")
    ap.add_argument("--board", choices=sorted(BOARDS), default="")
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--usb", action="store_true", help="the ESP32-S3's native USB port, not its UART")
    ap.add_argument("--weights", choices=("flash", "ram", "both"), default="flash")
    ap.add_argument("--samples", type=int, default=1000,
                    help="images run on the chip: the first N test images, as fashion_tflite.py")
    ap.add_argument("--no-upload", action="store_true")
    args = ap.parse_args()
    if args.worker:
        return worker(args.worker, args.out, args.target)
    os.chdir(HERE)
    sys.path.insert(0, HERE)
    if not args.ppq_python:
        sys.exit("[X] --ppq-python (or ESPDL_PYTHON): the python of the esp-ppq environment, see the docstring")
    from model import fp32_path, validation_u8, calibration_u8
    h1, h2 = (int(v) for v in args.shape.split("-"))
    pth = fp32_path(h1, h2)
    if not os.path.exists(pth):
        sys.exit(f"[X] {pth} missing: train it first (fashion_tflite.py / fashion_sizing.py --shape {args.shape})")
    sha = hashlib.sha256(open(pth, "rb").read()).hexdigest()
    tag = f"h{h1}_{h2}"
    layers = folded_layers(pth, h1, h2)
    xv, yv = validation_split_u8()
    xt, yt = test_u8()
    xc, yc = validation_u8(args.samples)                 # the chip images: the same as fashion_tflite.py's
    calib = normalized(calibration_u8(1000))
    target = PPQ_TARGET[args.board or "s3"]
    out_dir = os.path.join("runs", "espdl", f"{tag}_{target}")
    sim = quantize(args, layers, calib, dict(val=normalized(xv), test=normalized(xt), chip=normalized(xc)), out_dir)
    acc = lambda o, y: float(100 * (np.argmax(o, 1) == y).mean())    # argmax: the first of equal values, as the C

    def fp32_acc(x, y):
        h = normalized(x)
        for W, b, relu in layers:
            h = h @ W.T + b
            h = np.maximum(h, 0) if relu else h
        return float(100 * (np.argmax(h, 1) == y).mean())
    espdl_path = os.path.join(out_dir, "fashion.espdl")
    pc = dict(shape=f"784-{h1}-{h2}-10", target=target, esp_ppq=ESP_PPQ, esp_dl=ESP_DL, fp32_sha256=sha,
              calibration="1000 training images (model.calibration_u8), default esp-ppq setting",
              model_bytes=os.path.getsize(espdl_path), exp_in=int(sim["exp_in"]), exp_out=int(sim["exp_out"]),
              accuracy_validation=acc(sim["out_val"], yv), accuracy_test=acc(sim["out_test"], yt),
              accuracy_chip_images=acc(sim["out_chip"], yc), n_validation=len(yv), n_test=len(yt),
              fp32_validation=fp32_acc(xv, yv), fp32_test=fp32_acc(xt, yt))
    print(f"[*] ESP-DL INT8 ({target}, PC simulation): validation {pc['accuracy_validation']:.2f} %, test "
          f"{pc['accuracy_test']:.2f} % (FP32 {pc['fp32_validation']:.2f} / {pc['fp32_test']:.2f}); "
          f"model {pc['model_bytes'] / 1024:.1f} KB")
    sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tools"))
    from compiler_core.chip.provenance import platformio_packages, provenance
    from compiler_core.results_layout import results_file, write_json
    pc_file = results_file("results", f"espdl_pc_{tag}{'' if target == 'esp32s3' else '_' + target}.json", "pc")
    write_json(pc_file, dict(pc, provenance=provenance()))
    print(f"[*] {pc_file}")
    if not args.board:
        return
    project = os.path.join("runs", "espdl", f"fw_{args.board}_{tag}")
    espdl_project(project, args.board, args.port, args.baud, espdl_path, sim["q_chip"], args.weights, args.usb)
    res = measure_chip(project, args.port, args.baud, len(xc), args.weights, not args.no_upload, args.usb)
    ref = sim["out_chip"]
    out = dict(pc, board=args.board, images=len(xc))
    bad = False
    for m, r in res.items():
        if (r["exp_in"], r["exp_out"]) != (pc["exp_in"], pc["exp_out"]):
            print(f"[X] {m}: chip exponents {r['exp_in']}, {r['exp_out']} != PC {pc['exp_in']}, {pc['exp_out']}")
            bad = True
        same_out = int((r["out"] == ref).all(1).sum())
        same_cls = int((np.argmax(r["out"], 1) == np.argmax(ref, 1)).sum())
        out[m] = dict(median_ms=float(np.median(r["us"]) / 1000), mean_ms=float(r["us"].mean() / 1000),
                      min_ms=float(r["us"].min() / 1000), equal_outputs=same_out, equal_classes=same_cls,
                      accuracy=acc(r["out"], yc), model_internal_ram=r.get("model_internal_ram"),
                      stack_used=r.get("stack_used"))
        print(f"    {m}: {out[m]['median_ms']:.3f} ms | outputs equal to the PC {same_out}/{len(xc)}, classes "
              f"{same_cls}/{len(xc)} | internal RAM taken by the model {r.get('model_internal_ram', 0) / 1024:.1f} KB")
        bad |= same_out != len(xc)
    out["provenance"] = provenance(cpu_mhz=240, platform=platformio_packages(project))
    suffix = "" if args.weights == "both" else f"_{args.weights}"
    name = results_file("results", f"espdl_{args.board}_{tag}{suffix}{'_MISMATCH' if bad else ''}.json", args.board)
    write_json(name, out)
    print(f"[*] {name}")
    if bad:
        sys.exit("[X] the chip does not equal esp-ppq's simulation on every image: saved with _MISMATCH, not a result")


if __name__ == "__main__":
    main()
