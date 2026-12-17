"""
digits_espdl.py -- Espressif's own INT8 framework, ESP-DL, on the mlp_digits ladder network (64-256-10): the
manufacturer's toolchain next to TFLite Micro (digits_tflite.py), INT8 / INT4 / INT2 (digits_lowbit.py) and SYMBEX,
same FP32 starting model (models/digits_mlp_256.pth, its sha256 is recorded).

The same steps as ../mlp_fashion/fashion_espdl.py, whose esp-ppq worker, ESP-IDF project and serial reader are reused
(imported from that file, not copied):
  1. FP32 model with its BatchNorm folded into the first Linear layer; the input normalization (x / 255 - MEAN) / STD
     stays outside the model
  2. post-training INT8 quantization with esp-ppq (default ESP-DL setting, nothing tuned), calibrated on 1,000
     TRAINING images (model.calibration_u8, outside the validation split) -> .espdl model
  3. accuracy on the PC with esp-ppq's simulation: validation split (288 images) and test set (360)
  4. with --board: the 360 test images (the images every Digits rung runs on the chip) as int8 inputs in the
     firmware; every int8 output of the chip must equal esp-ppq's simulation (all 10 values, image by image), else
     the run is saved as *_MISMATCH.json and is not a result; lost serial lines: nothing saved
Weights: --weights flash (ESP-DL's param_copy = false) and/or ram (param_copy = true). Measurement rule (Dec 10,
2026): flash on every chip; RAM only for the main comparison (INT8 TFLite and SYMBEX), ESP-DL's RAM run is extra.

Run (from env_bench; the esp-ppq environment as in fashion_espdl.py):
  python digits_espdl.py --ppq-python /data/agent_work/env_espdl/bin/python                     # PC only
  python digits_espdl.py --ppq-python ... --board s3 --port /dev/ttyACM0 --usb --weights both
  python digits_espdl.py --ppq-python ... --board esp32 --port /dev/ttyUSB0
Results: results/pc/espdl_pc_h256[_c].json and results/<board>/espdl_<board>_h256[_<weights>].json.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HIDDEN = 256


def fashion_espdl():
    """../mlp_fashion/fashion_espdl.py as a module (its generic parts: quantize, espdl_project, measure_chip)"""
    path = os.path.join(HERE, "..", "mlp_fashion", "fashion_espdl.py")
    spec = importlib.util.spec_from_file_location("fashion_espdl", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def folded_layers(pth):
    """[(W, b, relu)] of DigitsMLP(256) with its BatchNorm folded into the first Linear layer (no bias there)"""
    import torch
    from model import DigitsMLP
    net = DigitsMLP(HIDDEN)
    net.load_state_dict(torch.load(pth, map_location="cpu"))
    net.eval()
    _, lin, bn, _, out = net.net
    k = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach()
    return [((lin.weight.detach() * k[:, None]).numpy(), (bn.bias - bn.running_mean * k).detach().numpy(), True),
            (out.weight.detach().numpy(), out.bias.detach().numpy(), False)]


def normalized(u8):
    from model import MEAN, STD
    return ((u8.astype(np.float32) / np.float32(255) - np.float32(MEAN)) / np.float32(STD)).astype(np.float32)


def split_u8():
    """(validation x, y), (test x, y) as raw uint8 (n x 64): the fixed splits of model.py"""
    from model import _tensors
    x, y, val, test = _tensors()
    x = x.reshape(len(x), 64)
    return (x[val], y[val].astype("int64")), (x[test], y[test].astype("int64"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppq-python", default=os.environ.get("ESPDL_PYTHON", ""),
                    help="python of the esp-ppq environment (or env ESPDL_PYTHON)")
    ap.add_argument("--board", choices=("esp32", "s3"), default="")
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--usb", action="store_true", help="the ESP32-S3's native USB port, not its UART")
    ap.add_argument("--weights", choices=("flash", "ram", "both"), default="flash")
    ap.add_argument("--no-upload", action="store_true")
    args = ap.parse_args()
    os.chdir(HERE)
    sys.path.insert(0, HERE)
    if not args.ppq_python:
        sys.exit("[X] --ppq-python (or ESPDL_PYTHON): the python of the esp-ppq environment, see fashion_espdl.py")
    fe = fashion_espdl()
    from model import fp32_path, validation_u8, calibration_u8
    pth = fp32_path(HIDDEN)
    if not os.path.exists(pth):
        sys.exit(f"[X] {pth} missing: train it first (digits_tflite.py --hidden {HIDDEN})")
    sha = hashlib.sha256(open(pth, "rb").read()).hexdigest()
    tag = f"h{HIDDEN}"
    layers = folded_layers(pth)
    (xv, yv), (xt, yt) = split_u8()
    xc, yc = validation_u8()                         # the 360 test images, in the order every Digits rung runs them
    calib = normalized(calibration_u8(1000))
    target = fe.PPQ_TARGET[args.board or "s3"]
    out_dir = os.path.abspath(os.path.join("runs", "espdl", f"{tag}_{target}"))
    sim = fe.quantize(args, layers, calib, dict(val=normalized(xv), test=normalized(xt), chip=normalized(xc)),
                      out_dir, name="digits")
    acc = lambda o, y: float(100 * (np.argmax(o, 1) == y).mean())    # argmax: the first of equal values, as the C

    def fp32_acc(x, y):
        h = normalized(x)
        for W, b, relu in layers:
            h = h @ W.T + b
            h = np.maximum(h, 0) if relu else h
        return float(100 * (np.argmax(h, 1) == y).mean())
    espdl_path = os.path.join(out_dir, "digits.espdl")
    pc = dict(shape=f"64-{HIDDEN}-10", target=target, esp_ppq=fe.ESP_PPQ, esp_dl=fe.ESP_DL, fp32_sha256=sha,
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
    from compiler_core.results_layout import results_file   # tools/ on sys.path (see the import above)
    pc_file = results_file("results", f"espdl_pc_{tag}{'' if target == 'esp32s3' else '_' + target}.json", "pc")
    json.dump(dict(pc, provenance=provenance()), open(pc_file, "w"), indent=1)
    print(f"[*] {pc_file}")
    if not args.board:
        return
    project = os.path.join("runs", "espdl", f"fw_{args.board}_{tag}")
    fe.espdl_project(project, args.board, args.port, args.baud, espdl_path, sim["q_chip"], args.weights, args.usb)
    res = fe.measure_chip(project, args.port, args.baud, len(xc), args.weights, not args.no_upload, args.usb)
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
    json.dump(out, open(name, "w"), indent=1)
    print(f"[*] {name}")
    if bad:
        sys.exit("[X] the chip does not equal esp-ppq's simulation on every image: saved with _MISMATCH, not a result")


if __name__ == "__main__":
    main()
