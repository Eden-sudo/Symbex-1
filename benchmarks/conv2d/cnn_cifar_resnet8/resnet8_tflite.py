"""
resnet8_tflite.py -- the INT8 reference of the cnn_cifar_resnet8 benchmark: the OFFICIAL MLPerf Tiny ResNet-8 (CIFAR-10).

    python resnet8_tflite.py                              # accuracy on the PC (10,000 test images)
    python resnet8_tflite.py --board s3 --port /dev/ttyUSB0
    python resnet8_tflite.py --board esp32 --port /dev/ttyUSB0
    python resnet8_tflite.py --board esp32 --port /dev/ttyUSB0 --model-ram   # the model copied to internal RAM
    python resnet8_tflite.py --board esp32 --port /dev/ttyUSB0 --tag espnn160  # a new result file (never overwrites)
    python resnet8_tflite.py --float --board esp32 --port /dev/ttyUSB0 --tag espnn160   # the FP32 rung

Run from benchmarks/conv2d/cnn_cifar_resnet8/ with the benchmark environment (env_bench). Nothing here is ours: the model is the
standard image-classification model of MLPerf Tiny (mlcommons/tiny, pinned commit), already quantized to full INT8 for
TensorFlow Lite Micro, and it runs with the official TFLite Micro (esp-tflite-micro, Espressif's ESP-NN kernels).
Nobody can say the reference came out weak because of how we trained or converted it.
  1. downloads the model once (models/pretrainedResnet_quant.tflite)
  2. finds its input convention: raw pixels 0..255 or pixels / 255 (on 2,000 images, the one that is not chance)
  3. accuracy on the PC with the TFLite interpreter, on the 10,000 test images
  4. with --board: the chip classifies the first --images test images; its predictions must equal the PC interpreter's
Results: results/pc/tflite_pc.json and results/<board>/tflite_<board>[_ram].json.
--tag: the chip result goes to tflite_<board>[_fp32][_ram]_<tag>.json, built in its own firmware folder (so a new
ESP-NN pin resolves: fashion_tflite.ESP_NN, 1.6.0 since Dec 9, 2026); an existing result is never overwritten. The
chip results now also record the whole RAM of the inference (as har_tflite.py) and the provenance (ESP-NN version).
--float: the FP32 rung, MLPerf Tiny's float model of the same commit (pretrainedResnet.tflite, float32 weights and
input, the same pixel convention as the INT8 one), with TFLite Micro's float kernels; results/pc/tflite_pc_fp32.json.
--esp-tflm: the esp-tflite-micro version of the ESP32 firmware (default fashion_tflite.ESP_TFLM, 1.4.1); use it with
a --tag, e.g. --esp-tflm 1.4.4 --tag esptflm144 (the Dec 14, 2026 version check).
"""
import argparse
import os
import sys
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tools"))
from compiler_core.results_layout import results_file, write_json   # noqa: E402  results/<chip>/
sys.path.insert(0, os.path.join(HERE, "..", "..", "mlp", "mlp_fashion"))
from fashion_tflite import BOARDS, ESP_TFLM, measure_chip, tflm_project  # noqa: E402  (the same TFLite Micro firmware)

URL = ("https://github.com/mlcommons/tiny/raw/bceb91c5ad2e2deb295547d81505721d3a87d578/"
       "benchmark/training/image_classification/trained_models/pretrainedResnet_quant.tflite")
MODEL = os.path.join("models", "pretrainedResnet_quant.tflite")
URL_FP32 = URL.replace("pretrainedResnet_quant.tflite", "pretrainedResnet.tflite")
MODEL_FP32 = os.path.join("models", "pretrainedResnet.tflite")
OPS = ("ops.AddConv2D(); ops.AddAdd(); ops.AddAveragePool2D(); ops.AddMean(); ops.AddFullyConnected(); "
       "ops.AddReshape(); ops.AddQuantize(); ops.AddDequantize(); ops.AddRelu(); ops.AddSoftmax(); ops.AddPad();")


def interpreter(model):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        from tensorflow.lite.python.interpreter import Interpreter
    it = Interpreter(model_content=model, num_threads=1)
    it.allocate_tensors()
    return it


def predict(model, x_u8, divide):
    """classes from the TFLite interpreter; pixel p enters as round(p [/ 255] / scale) + zero_point (as on the chip);
    a float32 model (--float) takes p [/ 255] as float32"""
    it = interpreter(model)
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    scale, zp = inp["quantization"]
    if inp["dtype"] == np.float32:
        table = (np.arange(256, dtype=np.float32) / np.float32(255.0 if divide else 1.0)).astype(np.float32)
    else:
        lo, hi = np.iinfo(inp["dtype"]).min, np.iinfo(inp["dtype"]).max
        table = np.clip(np.round((np.arange(256) / (255.0 if divide else 1.0)) / scale) + zp, lo, hi).astype(inp["dtype"])
    pred = []
    for x in x_u8:
        it.set_tensor(inp["index"], table[x][None])
        it.invoke()
        pred.append(int(np.argmax(it.get_tensor(out["index"])[0])))
    return np.array(pred), (float(scale), int(zp))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", choices=sorted(BOARDS), help="measure on this board with TFLite Micro")
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--images", type=int, default=1000, help="test images sent to the chip (default 1000)")
    ap.add_argument("--arena-kb", type=int, default=100, help="TFLite Micro arena (default 100 KB)")
    ap.add_argument("--model-ram", action="store_true", help="copy the model to internal RAM before running it")
    ap.add_argument("--no-upload", action="store_true", help="the TFLite firmware is already on the board")
    ap.add_argument("--usb", action="store_true", help="ESP32-S3 through its native USB port (/dev/ttyACM0), as chip_test.py")
    ap.add_argument("--tag", default="",
                    help="suffix of the chip result (tflite_<board>[_fp32][_ram]_<tag>.json, its own firmware folder); "
                         "an existing result is never overwritten")
    ap.add_argument("--esp-tflm", default=ESP_TFLM,
                    help=f"esp-tflite-micro version for the ESP32 boards (default {ESP_TFLM}); pair it with a --tag")
    ap.add_argument("--float", dest="fp32", action="store_true",
                    help="the FP32 rung: MLPerf Tiny's float model (pretrainedResnet.tflite), TFLite Micro's float kernels")
    args = ap.parse_args()
    if args.esp_tflm != ESP_TFLM and not args.tag:
        ap.error("--esp-tflm other than the default needs a --tag (its own firmware folder and result file)")
    os.chdir(HERE)
    sys.path.insert(0, HERE)
    from model import cifar_u8                                  # CIFAR-10 test images, official order
    os.makedirs("models", exist_ok=True)
    os.makedirs(os.path.join("runs", "tflite"), exist_ok=True)
    if not os.path.exists(MODEL):
        print("[*] downloading the official MLPerf Tiny ResNet-8 ...")
        urllib.request.urlretrieve(URL, MODEL)
    tflite = open(MODEL, "rb").read()
    x_test, y_test = cifar_u8(train=False)
    if args.fp32:
        return run_fp32(args, x_test, y_test)

    probe = {d: 100 * (predict(tflite, x_test[:2000], d)[0] == y_test[:2000]).mean() for d in (False, True)}
    divide = probe[True] > probe[False]
    print(f"[*] input convention: raw pixels {probe[False]:.1f}% | pixels / 255 {probe[True]:.1f}% (2,000 images) "
          f"-> {'pixels / 255' if divide else 'raw pixels'}")
    pred, (scale, zp) = predict(tflite, x_test, divide)
    acc = 100 * (pred == y_test).mean()
    print(f"[*] MLPerf Tiny ResNet-8, INT8: {acc:.2f}% on the 10,000 test images | model {len(tflite) / 1024:.1f} KB "
          f"| input scale {scale:.6g}, zero point {zp}")
    if args.board:
        check_new(args)
    write_json(results_file("results", "tflite_pc.json"),                 # atomic: boards measured in parallel
               dict(model="MLPerf Tiny pretrainedResnet_quant.tflite", url=URL, int8_accuracy=acc, model_kb=len(tflite) / 1024,
                    input="pixels / 255" if divide else "raw pixels", input_scale=scale, input_zero_point=zp))
    if not args.board:
        return

    n = min(args.images, len(x_test))
    project = os.path.join("runs", "tflite", f"tflm_{args.board}" + ("_ram" if args.model_ram else "")
                           + ("_usb" if args.usb else "") + (f"_{args.tag}" if args.tag else ""))
    if not args.no_upload:
        tflm_project(project, tflite, args.board, args.port, args.baud, args.arena_kb, 32 * 32 * 3, 10, args.model_ram,
                     usb=args.usb, esp_tflm=args.esp_tflm)
        main_cc = os.path.join(project, "src", "main.cc")      # the ops of this CNN; the input convention found above
        src = open(main_cc).read()
        src = src.replace("MicroMutableOpResolver<6>", "MicroMutableOpResolver<14>")
        src = src.replace("ops.AddFullyConnected(); ops.AddReshape(); ops.AddQuantize(); ops.AddDequantize(); "
                          "ops.AddSoftmax(); ops.AddRelu();", OPS)
        if not divide:
            src = src.replace("roundf((p / 255.0f) / inp->params.scale)", "roundf(p / inp->params.scale)")
        if OPS not in src or ("roundf(p / inp->params.scale)" not in src and not divide):
            sys.exit("[X] the TFLite Micro firmware of mlp_fashion changed: update the replacements in this script")
        open(main_cc, "w").write(src)
    memory = {}
    chip_pred, times, arena = measure_chip(project, args.board, args.port, args.baud, x_test[:n].reshape(n, -1),
                                           not args.no_upload, usb=args.usb, memory=memory)
    equal = 100 * (chip_pred == pred[:n]).mean()
    chip_acc = 100 * (chip_pred == y_test[:n]).mean()
    print(f"\n    MLPerf Tiny ResNet-8 INT8, TensorFlow Lite Micro on {BOARDS[args.board]} ({n} images, model in "
          f"{'RAM' if args.model_ram else 'flash'})")
    print(f"    equal to the PC interpreter : {equal:.2f}% {'OK' if equal == 100 else '[!]'}")
    print(f"    accuracy                    : {chip_acc:.2f}%")
    print(f"    latency                     : median {np.median(times) / 1000:.2f} ms | min {times.min() / 1000:.2f} ms")
    print(f"    flash (model) / RAM (arena) : {len(tflite) / 1024:.1f} KB / {arena / 1024:.1f} KB")
    ram = ram_total(memory, arena, len(tflite) if args.model_ram else 0)
    name = write_json(results_file("results", chip_name(args)),
                      dict(board=args.board, images=n, equal_to_pc=equal, accuracy=chip_acc,
                           latency_ms=float(np.median(times)) / 1000, latency_min_ms=float(times.min()) / 1000,
                           model_kb=len(tflite) / 1024, arena_kb=arena / 1024, model_in_ram=args.model_ram, usb=args.usb,
                           ram=ram, precision="int8", provenance=chip_provenance(project)))
    print(f"    -> {name}")


def chip_name(args):
    """results/<board>/ file of a chip run: tflite_<board>[_fp32][_ram][_<tag>].json"""
    return (f"tflite_{args.board}" + ("_fp32" if args.fp32 else "") + ("_ram" if args.model_ram else "")
            + (f"_{args.tag}" if args.tag else "") + ".json")


def check_new(args):
    """results are never overwritten: stop before building anything if this run's file exists"""
    out = results_file("results", chip_name(args))
    if os.path.exists(out):
        sys.exit(f"[X] {out} exists: results are never overwritten (pass a new --tag)")


def ram_total(memory, arena, model_in_ram):
    """the whole RAM of the inference, counted as chip_test.py counts SYMBEX's (ESP32 boards; None elsewhere)"""
    if not memory:
        return None
    ram = dict(arena=arena, objects=memory["objects"], input_bytes=memory["input_bytes"], heap=memory["heap"],
               stack_used=memory["stack_used"], model_in_ram=model_in_ram)
    ram["total"] = sum(ram.values())
    print(f"    RAM in total                : {ram['total'] / 1024:.1f} KB (arena {arena / 1024:.1f}, interpreter "
          f"{memory['objects'] / 1024:.1f}, input {memory['input_bytes'] / 1024:.1f}, heap {memory['heap'] / 1024:.1f}, "
          f"stack {memory['stack_used'] / 1024:.1f} of {memory['stack_reserved'] / 1024:.0f})")
    return ram


def chip_provenance(project):
    """date, commits and the firmware's packages (ESP-NN version on the ESP32s) of a chip result; None if unknown"""
    try:
        from compiler_core.chip.provenance import platformio_packages, provenance
    except ImportError:
        return None
    return provenance(platform=platformio_packages(project))


def firmware(project, tflite, args, divide, float_io):
    """mlp_fashion's TFLite Micro firmware with this CNN's operators and its pixel convention"""
    tflm_project(project, tflite, args.board, args.port, args.baud, args.arena_kb, 32 * 32 * 3, 10, args.model_ram,
                 usb=args.usb, float_io=float_io, esp_tflm=args.esp_tflm)
    main_cc = os.path.join(project, "src", "main.cc")
    src = open(main_cc).read()
    src = src.replace("MicroMutableOpResolver<6>", "MicroMutableOpResolver<14>")
    src = src.replace("ops.AddFullyConnected(); ops.AddReshape(); ops.AddQuantize(); ops.AddDequantize(); "
                      "ops.AddSoftmax(); ops.AddRelu();", OPS)
    if OPS not in src:
        sys.exit("[X] the TFLite Micro firmware of mlp_fashion changed: update the replacements in this script")
    if float_io and not divide:                             # FLOAT_IO: the float input is the raw pixel
        if "x[(i)] / 255.0f)" not in src:
            sys.exit("[X] the FLOAT_IO input of mlp_fashion's firmware changed: update this script")
        src = src.replace("x[(i)] / 255.0f)", "x[(i)] * 1.0f)")
    open(main_cc, "w").write(src)


def run_fp32(args, x_test, y_test):
    """the FP32 rung: MLPerf Tiny's float ResNet-8 on the PC (10,000 test images) and, with --board, on the chip"""
    if not os.path.exists(MODEL_FP32):
        print("[*] downloading the official MLPerf Tiny ResNet-8 (float) ...")
        urllib.request.urlretrieve(URL_FP32, MODEL_FP32)
    tflite = open(MODEL_FP32, "rb").read()
    probe = {d: 100 * (predict(tflite, x_test[:2000], d)[0] == y_test[:2000]).mean() for d in (False, True)}
    divide = probe[True] > probe[False]
    print(f"[*] FP32 input convention: raw pixels {probe[False]:.1f}% | pixels / 255 {probe[True]:.1f}% (2,000 images)")
    pred, _ = predict(tflite, x_test, divide)
    acc = 100 * (pred == y_test).mean()
    print(f"[*] MLPerf Tiny ResNet-8, FP32: {acc:.2f}% on the 10,000 test images | model {len(tflite) / 1024:.1f} KB")
    if args.board:
        check_new(args)
    write_json(results_file("results", "tflite_pc_fp32.json"),
               dict(model="MLPerf Tiny pretrainedResnet.tflite", url=URL_FP32, fp32_accuracy=acc,
                    model_kb=len(tflite) / 1024, input="pixels / 255" if divide else "raw pixels"))
    if not args.board:
        return
    n = min(args.images, len(x_test))
    project = os.path.join("runs", "tflite", f"tflm_{args.board}_fp32" + ("_ram" if args.model_ram else "")
                           + ("_usb" if args.usb else "") + (f"_{args.tag}" if args.tag else ""))
    if not args.no_upload:
        firmware(project, tflite, args, divide, float_io=True)
    memory = {}
    chip_pred, times, arena = measure_chip(project, args.board, args.port, args.baud, x_test[:n].reshape(n, -1),
                                           not args.no_upload, usb=args.usb, memory=memory)
    equal = 100 * (chip_pred == pred[:n]).mean()
    chip_acc = 100 * (chip_pred == y_test[:n]).mean()
    print(f"\n    MLPerf Tiny ResNet-8 FP32, TensorFlow Lite Micro on {BOARDS[args.board]} ({n} images, model in "
          f"{'RAM' if args.model_ram else 'flash'})")
    print(f"    equal to the PC interpreter : {equal:.2f}% {'OK' if equal == 100 else '[!]'}")
    print(f"    latency                     : median {np.median(times) / 1000:.2f} ms | min {times.min() / 1000:.2f} ms")
    ram = ram_total(memory, arena, len(tflite) if args.model_ram else 0)
    name = write_json(results_file("results", chip_name(args)),
                      dict(board=args.board, images=n, equal_to_pc=equal, accuracy=chip_acc,
                           latency_ms=float(np.median(times)) / 1000, latency_min_ms=float(times.min()) / 1000,
                           model_kb=len(tflite) / 1024, arena_kb=arena / 1024, model_in_ram=args.model_ram, usb=args.usb,
                           ram=ram, precision="fp32", provenance=chip_provenance(project)))
    print(f"    -> {name}")


if __name__ == "__main__":
    main()
