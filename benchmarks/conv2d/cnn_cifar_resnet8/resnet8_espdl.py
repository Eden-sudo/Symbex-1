"""
resnet8_espdl.py -- Espressif's own INT8 framework, ESP-DL, on the OFFICIAL MLPerf Tiny ResNet-8: the manufacturer's
toolchain next to TFLite Micro (resnet8_tflite.py), INT8 / INT4 / INT2 (resnet8_lowbit.py) and SYMBEX, same FP32 model.

The steps of ../../conv1d/har_ultracompact/har_espdl.py (its chip measurement, and through it mlp_fashion's ESP-IDF
project and serial reader, imported, not copied); only the network and the quantization worker are new (2D, residual):
  1. FP32 network = MLPerf Tiny's pretrainedResnet.h5 moved to PyTorch by resnet8_lowbit.py (models/
     resnet8_mlperf_fp32.pth, checked there against Keras; its sha256 is recorded); each BatchNorm is folded into its
     convolution. Input: the raw pixel - 128 as int8 (exact at esp-ppq's power-of-two input scale 1); the network adds
     the 128 back and its stem takes the raw pixel, as the official model
  2. post-training INT8 quantization with esp-ppq (default ESP-DL setting, nothing tuned), calibrated on 1,000 TRAINING
     images (the 45,000 of resnet8_lowbit.py's split, numpy seed 0) -> .espdl model
  3. accuracy on the PC with esp-ppq's simulation: validation (5,000 training images, resnet8_lowbit.py's split; MLPerf
     trained on them, so optimistic) and the 10,000 test images (no choice is made on them)
  4. with --board: the first --images test images (the images resnet8_tflite.py runs on the board) as int8 inputs;
     every int8 output of the chip must equal esp-ppq's simulation (all 10 values, image by image), else the run is
     saved as *_MISMATCH.json and is not a result; lost serial lines: nothing saved
Weights: --weights flash (ESP-DL's param_copy = false) and/or ram (param_copy = true). Measurement rule (Dec 10,
2026): flash on every chip; RAM only for the main comparison (INT8 TFLite and SYMBEX), ESP-DL's RAM run is extra.

Run (from env_bench, after resnet8_lowbit.py --check wrote the .pth; the esp-ppq environment as in fashion_espdl.py):
  python resnet8_espdl.py --ppq-python /data/agent_work/env_espdl/bin/python                                # PC only
  python resnet8_espdl.py --ppq-python ... --board s3 --port /dev/ttyACM0 --usb
  python resnet8_espdl.py --ppq-python ... --board esp32 --port /dev/ttyUSB0
Results: results/pc/espdl_pc[_c].json (esp32s3 / esp32 quantization), results/<board>/espdl_<board>_<weights>.json.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HAR = os.path.normpath(os.path.join(HERE, "..", "..", "conv1d", "har_ultracompact"))
CONVS = ["stem", "b1c1", "b1c2", "b2c1", "b2c2", "b2sc", "b3c1", "b3c2", "b3sc"]   # resnet8_lowbit's module order


def har_espdl():
    """../../conv1d/har_ultracompact/har_espdl.py as a module (measure, common_args, fashion_espdl)"""
    spec = importlib.util.spec_from_file_location("har_espdl", os.path.join(HAR, "har_espdl.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def folded(model):
    """{name: (W, b)} of resnet8_lowbit.float_resnet8() with every BatchNorm folded into its convolution, the stem's
    weights / 255 (resnet8_lowbit's stem takes pixels / 255, this one the raw pixel), and the dense layer"""
    import torch.nn as nn
    mods = [m for m in model.modules() if isinstance(m, (nn.Conv2d, nn.BatchNorm2d, nn.Linear))]
    out, i, k = {}, 0, 0
    while i < len(mods):
        m = mods[i]
        if isinstance(m, nn.Linear):
            out["fc"] = (m.weight.detach().numpy().copy(), m.bias.detach().numpy().copy())
            i += 1
            continue
        W, b = m.weight.detach().numpy().copy(), m.bias.detach().numpy().copy()
        if i + 1 < len(mods) and isinstance(mods[i + 1], nn.BatchNorm2d):
            bn = mods[i + 1]
            s = (bn.weight / (bn.running_var + bn.eps).sqrt()).detach().numpy()
            W = W * s[:, None, None, None]
            b = (b - bn.running_mean.detach().numpy()) * s + bn.bias.detach().numpy()
            i += 2
        else:
            i += 1
        out[CONVS[k]] = (W.astype(np.float32), b.astype(np.float32))
        k += 1
    assert k == len(CONVS) and "fc" in out
    out["stem"] = (out["stem"][0] / np.float32(255.0), out["stem"][1])
    return out


def build_net(weights):
    """the folded ResNet-8 as a PyTorch module (both environments): input pixel - 128 (N x 3 x 32 x 32 float)"""
    import torch
    import torch.nn.functional as F
    from torch import nn

    def conv(name, stride=1):
        W, b = weights[name]
        c = nn.Conv2d(W.shape[1], W.shape[0], W.shape[2], stride=stride, padding=0)
        c.weight.data, c.bias.data = torch.tensor(W), torch.tensor(b)
        return c

    class ResNet8(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem, self.b1c1, self.b1c2 = conv("stem"), conv("b1c1"), conv("b1c2")
            self.b2c1, self.b2c2, self.b2sc = conv("b2c1", 2), conv("b2c2"), conv("b2sc", 2)
            self.b3c1, self.b3c2, self.b3sc = conv("b3c1", 2), conv("b3c2"), conv("b3sc", 2)
            W, b = weights["fc"]
            self.fc = nn.Linear(W.shape[1], W.shape[0])
            self.fc.weight.data, self.fc.bias.data = torch.tensor(W), torch.tensor(b)

        def forward(self, x):
            p1 = lambda t: F.pad(t, (1, 1, 1, 1))                  # Keras 'same', stride 1
            p2 = lambda t: F.pad(t, (0, 1, 0, 1))                  # Keras 'same', stride 2 (below / right)
            x = F.relu(self.stem(p1(x + 128.0)))
            x = F.relu(x + self.b1c2(p1(F.relu(self.b1c1(p1(x))))))
            x = F.relu(self.b2sc(x) + self.b2c2(p1(F.relu(self.b2c1(p2(x))))))
            x = F.relu(self.b3sc(x) + self.b3c2(p1(F.relu(self.b3c1(p2(x))))))
            return self.fc(torch.flatten(F.adaptive_avg_pool2d(x, 1), 1))

    return ResNet8().eval()


# ---------------------------------------------------------------------------------------------------
# esp-ppq step (runs in the esp-ppq environment: --worker)
# ---------------------------------------------------------------------------------------------------
def worker(npz_in, out_dir, target):
    """quantizes the folded ResNet-8 with esp-ppq, exports the .espdl and returns through out_dir/sim.npz the int8
    inputs (N x 3 x 32 x 32, quantized as esp-ppq does: round half up, clip) and the int8 outputs of its simulation"""
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from esp_ppq.api import espdl_quantize_torch
    from esp_ppq.executor import TorchExecutor
    import esp_ppq
    d = np.load(npz_in)
    net = build_net({n: (d[f"W_{n}"], d[f"b_{n}"]) for n in CONVS + ["fc"]})
    calib = DataLoader(TensorDataset(torch.tensor(d["calib"])), batch_size=1)
    espdl = os.path.join(out_dir, "resnet8.espdl")
    graph = espdl_quantize_torch(model=net, espdl_export_file=espdl, calib_dataloader=calib, calib_steps=len(calib),
                                 input_shape=[1, 3, 32, 32], target=target, num_of_bits=8,
                                 collate_fn=lambda b: b[0], device="cpu", error_report=False, export_test_values=False)
    (in_var,) = graph.inputs.values()
    (out_var,) = graph.outputs.values()
    cin = in_var.dest_ops[0].input_quant_config[0]
    cout = out_var.source_op.output_quant_config[out_var.source_op.outputs.index(out_var)]
    s_in, s_out = float(cin.scale), float(cout.scale)
    for s in (s_in, s_out):                       # ESP-DL stores scales as exponents: they must be powers of two
        assert s == 2.0 ** round(np.log2(s)), f"scale {s} is not a power of two"
    assert str(cin.rounding).endswith("ROUND_HALF_UP"), cin.rounding
    ex = TorchExecutor(graph, device="cpu")
    res = {}
    for name in ("val", "test", "chip"):
        x = torch.tensor(d[name])
        q = torch.clamp(torch.floor(x / s_in + 0.5), cin.quant_min, cin.quant_max)          # ROUND_HALF_UP
        outs = []
        for i in range(0, len(q), 250):
            o = ex.forward(q[i:i + 250] * s_in)[0]
            outs.append(torch.round(o / s_out).to(torch.int64).numpy())
        o = np.concatenate(outs)
        assert o.min() >= -128 and o.max() <= 127
        res[f"q_{name}"] = q.to(torch.int8).numpy()
        res[f"out_{name}"] = o.astype(np.int8)
    np.savez(os.path.join(out_dir, "sim.npz"), exp_in=round(np.log2(s_in)), exp_out=round(np.log2(s_out)),
             esp_ppq=esp_ppq.__version__ if hasattr(esp_ppq, "__version__") else "", **res)


def quantize(ppq_python, weights, calib, sets, out_dir, target):
    """esp-ppq step in its own environment (calib and sets: float N x 3 x 32 x 32, pixel - 128); returns sim.npz"""
    os.makedirs(out_dir, exist_ok=True)
    npz = os.path.join(out_dir, "in.npz")
    arrays = {f"{k}_{n}": v for n, (W, b) in weights.items() for k, v in (("W", W), ("b", b))}
    np.savez(npz, calib=calib, **arrays, **sets)
    cmd = [ppq_python, os.path.abspath(__file__), "--worker", npz, "--out", out_dir, "--target", target]
    print(f"[*] esp-ppq quantization ({target}, {len(calib)} training images to calibrate)")
    if subprocess.run(cmd, cwd=HERE).returncode != 0:
        sys.exit("[X] esp-ppq step failed (is --ppq-python the esp-ppq environment?)")
    return dict(np.load(os.path.join(out_dir, "sim.npz")))


def main():
    he = har_espdl()
    ap = argparse.ArgumentParser()
    he.common_args(ap)
    ap.add_argument("--images", type=int, default=1000, help="test images run on the board (default 1000)")
    ap.add_argument("--esp-dl", default="",
                    help="esp-dl version of the firmware (default fashion_espdl.ESP_DL); needs a --tag")
    ap.add_argument("--tag", default="",
                    help="suffix of the chip result (espdl_<board>_<weights>_<tag>.json) and its own firmware folder; "
                         "the PC result is kept if it exists; an existing chip result is never overwritten")
    args = ap.parse_args()
    if args.esp_dl and not args.tag:
        ap.error("--esp-dl needs a --tag (its own firmware folder and result file)")
    if args.worker:
        return worker(args.worker, args.out, args.target)
    os.chdir(HERE)
    sys.path.insert(0, HERE)
    sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "..", "tools")))
    if not args.ppq_python:
        sys.exit("[X] --ppq-python (or ESPDL_PYTHON): the python of the esp-ppq environment, see fashion_espdl.py")
    import torch
    from model import cifar_u8
    from resnet8_lowbit import float_resnet8, split
    fe = he.fashion_espdl()
    if args.esp_dl:
        fe.ESP_DL = args.esp_dl                                   # read by espdl_project when it writes the pin
    pth = os.path.join("models", "resnet8_mlperf_fp32.pth")
    if not os.path.exists(pth):
        sys.exit(f"[X] {pth} missing: run resnet8_lowbit.py --check first (it moves the Keras model to PyTorch)")
    model = float_resnet8().eval()
    model.load_state_dict(torch.load(pth, map_location="cpu"))
    weights = folded(model)
    net = build_net(weights)
    f = lambda u8: (u8.astype(np.float32) - 128).transpose(0, 3, 1, 2).copy()        # NHWC uint8 -> NCHW pixel - 128
    (xtr, ytr), (xt, yt) = cifar_u8(train=True), cifar_u8(train=False)
    keep, held = split()
    xv, yv = xtr[held], np.asarray(ytr)[held]
    yt = np.asarray(yt)
    n = min(args.images, len(xt))
    xc, yc = xt[:n], yt[:n]                                                           # = resnet8_tflite.py's images
    calib = f(xtr[keep][np.random.default_rng(0).choice(len(keep), 1000, replace=False)])
    with torch.no_grad():                                        # the folded network = resnet8_lowbit's FP32 one
        ref = model(torch.as_tensor(xv[:200].transpose(0, 3, 1, 2).astype(np.float32) / 255)).numpy()
        check = np.abs(net(torch.as_tensor(f(xv[:200]))).numpy() - ref).max()
    assert check < 1e-3, f"the folded network differs from the FP32 one ({check})"
    target = fe.PPQ_TARGET[args.board or "s3"]
    out_dir = os.path.abspath(os.path.join("runs", "espdl", target))
    sim = quantize(args.ppq_python, weights, calib, dict(val=f(xv), test=f(xt), chip=f(xc)), out_dir, target)
    acc = lambda pred, y: float(100 * (pred == y).mean())       # argmax: the first of equal values, as the C

    def fp32(x):
        with torch.no_grad():
            return np.concatenate([net(torch.as_tensor(f(x[i:i + 1000]))).numpy() for i in range(0, len(x), 1000)])

    espdl_path = os.path.join(out_dir, "resnet8.espdl")
    pc = dict(model="MLPerf Tiny pretrainedResnet.h5 (via resnet8_lowbit.py)", target=target, esp_ppq=fe.ESP_PPQ,
              esp_dl=fe.ESP_DL, fp32_model=pth, fp32_sha256=hashlib.sha256(open(pth, "rb").read()).hexdigest(),
              calibration="1000 training images (resnet8_lowbit split, numpy seed 0), default esp-ppq setting",
              model_bytes=os.path.getsize(espdl_path), exp_in=int(sim["exp_in"]), exp_out=int(sim["exp_out"]),
              validation=acc(sim["out_val"].argmax(1), yv), test=acc(sim["out_test"].argmax(1), yt),
              chip_images=acc(sim["out_chip"].argmax(1), yc),
              fp32_validation=acc(fp32(xv).argmax(1), yv), fp32_test=acc(fp32(xt).argmax(1), yt))
    print(f"[*] ESP-DL INT8 ResNet-8 ({target}, PC simulation): validation {pc['validation']:.2f} %, test "
          f"{pc['test']:.2f} % (FP32 {pc['fp32_validation']:.2f} / {pc['fp32_test']:.2f}); "
          f"model {pc['model_bytes'] / 1024:.1f} KB")
    from compiler_core.chip.provenance import provenance
    from compiler_core.results_layout import results_file   # results/<chip>/
    pc_file = results_file("results", f"espdl_pc{'' if target == 'esp32s3' else '_' + target}.json", "pc")
    if (args.profile or args.tag) and os.path.exists(pc_file):
        print(f"[*] {pc_file} kept (--profile / --tag only add a chip run)")
    else:
        json.dump(dict(pc, provenance=provenance()), open(pc_file, "w"), indent=1)
        print(f"[*] {pc_file}")
    if not args.board:
        return
    tag = f"_{args.tag}" if args.tag else ""
    out_name = results_file("results", f"espdl_{args.board}_{args.weights}{tag}.json", args.board)
    if args.tag and os.path.exists(out_name):
        sys.exit(f"[X] {out_name} exists (never overwritten): use another --tag")
    he.measure(args, fe, pc, sim, espdl_path, 10, os.path.join("runs", "espdl", f"fw_{args.board}{tag}"), yc, acc,
               out_name)


if __name__ == "__main__":
    main()
