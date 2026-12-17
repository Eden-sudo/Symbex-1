"""
har_espdl.py -- Espressif's own INT8 framework, ESP-DL, on the har_ultracompact networks: the manufacturer's toolchain
next to TFLite Micro (har_tflite.py), INT8 / INT4 / INT2 (har_lowbit.py) and SYMBEX, same FP32 starting model.

The steps of ../../mlp/mlp_fashion/fashion_espdl.py (its ESP-IDF project and serial reader are reused, imported from
that file, not copied); only the quantization worker is new, because the network has 1D convolutions:
  1. the FP32 network of each seed is the Keras one har_tflite.py trained, moved to PyTorch by har_lowbit.py
     (models/har_fp32_<arch>_s<seed>.pth, its sha256 is recorded); each BatchNorm is folded into its convolution
  2. post-training INT8 quantization with esp-ppq (default ESP-DL setting, nothing tuned), calibrated on 1,000 TRAINING
     windows (numpy seed 0), input x / 127 as every rung -> .espdl model. ESP-DL runs 1D convolutions channels-last
     (input 151 x 3, the layout of the data) and esp-ppq adds a Transpose before the Flatten
  3. accuracy on the PC with esp-ppq's simulation: validation and test subjects
  4. with --board: the first --windows validation windows (the windows har_tflite.py runs on the board) as int8
     inputs in the firmware; every int8 output of the chip must equal esp-ppq's simulation (all 17 values, window by
     window), else the run is saved as *_MISMATCH.json and is not a result; lost serial lines: nothing saved
Weights: --weights flash (ESP-DL's param_copy = false) and/or ram (param_copy = true). Measurement rule (Dec 10,
2026): flash on every chip; RAM only for the main comparison (INT8 TFLite and SYMBEX), ESP-DL's RAM run is extra.

Run (from env_bench, after har_lowbit.py wrote the .pth; the esp-ppq environment as in fashion_espdl.py):
  python har_espdl.py --arch max --seed 42 --ppq-python /data/agent_work/env_espdl/bin/python          # PC only
  python har_espdl.py --arch max --seed 42 --ppq-python ... --board s3 --port /dev/ttyACM0 --usb
  python har_espdl.py --arch max --seed 42 --ppq-python ... --board esp32 --port /dev/ttyUSB0
Results: results/pc/espdl_pc_<arch>_s<seed>[_c].json, results/<board>/espdl_<board>_<arch>_s<seed>_<weights>.json.
ecg_mitbih/ecg_espdl.py uses the same functions (fold_conv1d, quantize_conv1d, measure).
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


def fashion_espdl():
    """../../mlp/mlp_fashion/fashion_espdl.py as a module (its generic parts: espdl_project, measure_chip, versions)"""
    path = os.path.join(HERE, "..", "..", "mlp", "mlp_fashion", "fashion_espdl.py")
    spec = importlib.util.spec_from_file_location("fashion_espdl", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fold_conv1d(model):
    """the layers of a FloatHAR / FloatECG (nn.Sequential: Conv1d + BatchNorm1d + ReLU, MaxPool1d, Flatten, Linear) as
    a list of plain specs, each BatchNorm folded into its convolution: ("conv", W, b) ("relu",) ("pool", k)
    ("flatten",) ("linear", W, b)"""
    import torch.nn as nn
    spec, mods = [], list(model)
    for i, m in enumerate(mods):
        if isinstance(m, nn.Conv1d):
            bn = mods[i + 1]
            assert isinstance(bn, nn.BatchNorm1d) and m.bias is None
            k = (bn.weight / (bn.running_var + bn.eps).sqrt()).detach()
            spec.append(("conv", (m.weight.detach() * k[:, None, None]).numpy(),
                         (bn.bias - bn.running_mean * k).detach().numpy()))
        elif isinstance(m, nn.ReLU):
            spec.append(("relu",))
        elif isinstance(m, nn.MaxPool1d):
            spec.append(("pool", int(m.kernel_size)))
        elif isinstance(m, nn.Flatten):
            spec.append(("flatten",))
        elif isinstance(m, nn.Linear):
            spec.append(("linear", m.weight.detach().numpy(), m.bias.detach().numpy()))
        elif not isinstance(m, nn.BatchNorm1d):
            raise ValueError(f"layer {m} not supported")
    return spec


def spec_forward(spec, x):
    """the folded FP32 network in numpy (x: N x C x L float): the FP32 reference of the folded layers"""
    h = x.astype(np.float32)
    for s in spec:
        if s[0] == "conv":
            W, b = s[1], s[2]
            k = W.shape[2]
            L = h.shape[2] - k + 1
            win = np.stack([h[:, :, j:j + L] for j in range(k)], 3)                # N x C x L x k
            h = np.einsum("nclk,ock->nol", win, W, optimize=True) + b[None, :, None]
        elif s[0] == "relu":
            h = np.maximum(h, 0)
        elif s[0] == "pool":
            p = s[1]
            L = h.shape[2] // p
            h = h[:, :, :L * p].reshape(h.shape[0], h.shape[1], L, p).max(3)
        elif s[0] == "flatten":
            h = h.reshape(len(h), -1)
        else:
            h = h @ s[1].T + s[2]
    return h


# ---------------------------------------------------------------------------------------------------
# esp-ppq step (runs in the esp-ppq environment: --worker)
# ---------------------------------------------------------------------------------------------------
def worker(npz_in, out_dir, target):
    """quantizes the folded conv1d network with esp-ppq, exports the .espdl and returns through out_dir/sim.npz the
    int8 inputs (N x C x L, quantized as esp-ppq does: round half up, clip) and the int8 outputs of its simulation"""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    from esp_ppq.api import espdl_quantize_torch
    from esp_ppq.executor import TorchExecutor
    import esp_ppq
    d = np.load(npz_in)
    layers = []
    for i, kind in enumerate(json.loads(str(d["kinds"]))):
        if kind == "conv":
            W, b = d[f"W{i}"], d[f"b{i}"]
            c = nn.Conv1d(W.shape[1], W.shape[0], W.shape[2])
            c.weight.data, c.bias.data = torch.tensor(W), torch.tensor(b)
            layers.append(c)
        elif kind == "relu":
            layers.append(nn.ReLU())
        elif kind == "pool":
            layers.append(nn.MaxPool1d(int(d[f"k{i}"])))
        elif kind == "flatten":
            layers.append(nn.Flatten())
        else:
            W, b = d[f"W{i}"], d[f"b{i}"]
            lin = nn.Linear(W.shape[1], W.shape[0])
            lin.weight.data, lin.bias.data = torch.tensor(W), torch.tensor(b)
            layers.append(lin)
    net = nn.Sequential(*layers).eval()
    calib = DataLoader(TensorDataset(torch.tensor(d["calib"])), batch_size=1)
    espdl = os.path.join(out_dir, str(d["name"]) + ".espdl")
    graph = espdl_quantize_torch(model=net, espdl_export_file=espdl, calib_dataloader=calib, calib_steps=len(calib),
                                 input_shape=[1] + list(d["calib"].shape[1:]), target=target, num_of_bits=8,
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
        for i in range(0, len(q), 500):
            o = ex.forward(q[i:i + 500] * s_in)[0]
            outs.append(torch.round(o / s_out).to(torch.int64).numpy())
        o = np.concatenate(outs)
        assert o.min() >= -128 and o.max() <= 127
        res[f"q_{name}"] = q.to(torch.int8).numpy()
        res[f"out_{name}"] = o.astype(np.int8)
    np.savez(os.path.join(out_dir, "sim.npz"), exp_in=round(np.log2(s_in)), exp_out=round(np.log2(s_out)),
             esp_ppq=esp_ppq.__version__ if hasattr(esp_ppq, "__version__") else "", **res)


def quantize_conv1d(ppq_python, spec, calib, sets, out_dir, target, name):
    """esp-ppq step in its own environment (calib and sets: float N x C x L, x / 127); returns the worker's sim.npz"""
    os.makedirs(out_dir, exist_ok=True)
    npz = os.path.join(out_dir, "in.npz")
    arrays = {}
    for i, s in enumerate(spec):
        if s[0] in ("conv", "linear"):
            arrays[f"W{i}"], arrays[f"b{i}"] = s[1], s[2]
        elif s[0] == "pool":
            arrays[f"k{i}"] = s[1]
    np.savez(npz, calib=calib, name=name, kinds=json.dumps([s[0] for s in spec]), **arrays, **sets)
    cmd = [ppq_python, os.path.abspath(__file__), "--worker", npz, "--out", out_dir, "--target", target]
    print(f"[*] esp-ppq quantization ({target}, {len(calib)} training windows to calibrate)")
    if subprocess.run(cmd, cwd=HERE).returncode != 0:
        sys.exit("[X] esp-ppq step failed (is --ppq-python the esp-ppq environment?)")
    return dict(np.load(os.path.join(out_dir, "sim.npz")))


def measure(args, fe, pc, sim, espdl_path, n_classes, project, y_chip, score, out_name):
    """ESP-DL on the board: the chip inputs in the layout the exported model declares (its .info file next to the
    .espdl): channels-last (N x L x C) for 1D networks; a 2D network keeps esp-ppq's N x C x H x W input with a
    Transpose inside the model (cnn_cifar_resnet8/resnet8_espdl.py); every int8 output compared with esp-ppq's
    simulation; returns the result dict, saved as out_name (+ _MISMATCH if not equal)"""
    from compiler_core.chip.provenance import platformio_packages, provenance
    qc = sim["q_chip"]
    q = (qc if model_input_shape(espdl_path) == list(qc.shape[1:])
         else qc.transpose((0,) + tuple(range(2, qc.ndim)) + (1,))).reshape(len(qc), -1)
    fe.N_CLASSES = n_classes                     # fashion_espdl's firmware and reader read the class count from here
    fe.espdl_project(project, args.board, args.port, args.baud, espdl_path, q, args.weights, args.usb, args.profile)
    res = fe.measure_chip(project, args.port, args.baud, len(q), args.weights, not args.no_upload, args.usb)
    ref = sim["out_chip"]
    out = dict(pc, board=args.board, windows=len(q))
    bad = False
    for m, r in res.items():
        if (r["exp_in"], r["exp_out"]) != (pc["exp_in"], pc["exp_out"]):
            print(f"[X] {m}: chip exponents {r['exp_in']}, {r['exp_out']} != PC {pc['exp_in']}, {pc['exp_out']}")
            bad = True
        same_out = int((r["out"] == ref).all(1).sum())
        same_cls = int((np.argmax(r["out"], 1) == np.argmax(ref, 1)).sum())
        out[m] = dict(median_ms=float(np.median(r["us"]) / 1000), mean_ms=float(r["us"].mean() / 1000),
                      min_ms=float(r["us"].min() / 1000), equal_outputs=same_out, equal_classes=same_cls,
                      score_chip_windows=score(np.argmax(r["out"], 1), y_chip),
                      model_internal_ram=r.get("model_internal_ram"), stack_used=r.get("stack_used"))
        if args.profile:
            out[m]["layers"] = layer_table(r.get("layers", []))
            for row in out[m]["layers"]:
                print(f"      {row['median_us']:9.1f} us  {row['type']:<12} {row['name']}")
        print(f"    {m}: {out[m]['median_ms']:.3f} ms | outputs equal to the PC {same_out}/{len(q)}, classes "
              f"{same_cls}/{len(q)} | internal RAM taken by the model {r.get('model_internal_ram', 0) / 1024:.1f} KB")
        bad |= same_out != len(q)
    out["provenance"] = provenance(cpu_mhz=240, platform=platformio_packages(project))
    if args.profile:
        out_name = out_name.replace(".json", "_layers.json")   # the per-layer run never replaces the plain result
    name = out_name.replace(".json", "_MISMATCH.json") if bad else out_name
    if os.path.exists(name):
        sys.exit(f"[X] {name} exists: results are never overwritten (move it first)")
    json.dump(out, open(name, "w"), indent=1)
    print(f"[*] {name}")
    if bad:
        sys.exit("[X] the chip does not equal esp-ppq's simulation on every window: saved with _MISMATCH, not a result")
    return out


def model_input_shape(espdl_path):
    """the input shape (without the batch) the .espdl declares, read from esp-ppq's .info file written next to it"""
    import re
    info = os.path.splitext(espdl_path)[0] + ".info"
    m = re.search(r"\(\s*%[^\[]+\[INT8, ([0-9x]+)\]", open(info).read())
    if not m:
        sys.exit(f"[X] no input shape in {info}")
    return [int(v) for v in m.group(1).split("x")[1:]]


def layer_table(rows):
    """per-module median over the profiled windows, in the order the chip printed them (ESP-DL's map: by name)"""
    names = list(dict.fromkeys(r["name"] for r in rows))
    out = []
    for n in names:
        us = [r["us"] for r in rows if r["name"] == n]
        typ = next(r["type"] for r in rows if r["name"] == n)
        out.append(dict(name=n, type=typ or "total", median_us=float(np.median(us)), passes=len(us)))
    return out


def common_args(ap):
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ppq-python", default=os.environ.get("ESPDL_PYTHON", ""),
                    help="python of the esp-ppq environment (or env ESPDL_PYTHON)")
    ap.add_argument("--board", choices=("esp32", "s3"), default="")
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--usb", action="store_true", help="the ESP32-S3's native USB port, not its UART")
    ap.add_argument("--weights", choices=("flash", "ram", "both"), default="flash")
    ap.add_argument("--windows", type=int, default=1000, help="validation windows run on the board")
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--profile", type=int, default=0, metavar="N",
                    help="also time every ESP-DL module (get_module_info) over the first N windows; saved as *_layers.json")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    ap.add_argument("--out", help=argparse.SUPPRESS)
    ap.add_argument("--target", help=argparse.SUPPRESS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="max")
    common_args(ap)
    args = ap.parse_args()
    if args.worker:
        return worker(args.worker, args.out, args.target)
    os.chdir(HERE)
    sys.path.insert(0, HERE)
    sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "..", "tools")))
    if not args.ppq_python:
        sys.exit("[X] --ppq-python (or ESPDL_PYTHON): the python of the esp-ppq environment, see fashion_espdl.py")
    import torch
    from har_data import load
    from har_lowbit import FloatHAR
    from har_tflite import CLASSES
    fe = fashion_espdl()
    name = f"{args.arch}_s{args.seed}"
    pth = os.path.join("models", f"har_fp32_{name}.pth")
    if not os.path.exists(pth):
        sys.exit(f"[X] {pth} missing: run har_lowbit.py --arch {args.arch} first (it moves the Keras model to PyTorch)")
    model = FloatHAR(args.arch).eval()
    model.load_state_dict(torch.load(pth, map_location="cpu"))
    spec = fold_conv1d(model)
    f = lambda x: (x.astype(np.float32) / 127).transpose(0, 2, 1).copy()            # N x L x C int8 -> N x C x L
    (xtr, _), (xv, yv), (xt, yt) = load("train"), load("validation"), load("test")
    xc, yc = xv[:min(args.windows, len(xv))], yv[:min(args.windows, len(xv))]        # = har_tflite.py's board windows
    calib = f(xtr[np.random.default_rng(0).choice(len(xtr), 1000, replace=False)])
    target = fe.PPQ_TARGET[args.board or "s3"]
    out_dir = os.path.abspath(os.path.join("runs", "espdl", f"{name}_{target}"))
    sim = quantize_conv1d(args.ppq_python, spec, calib, dict(val=f(xv), test=f(xt), chip=f(xc)), out_dir, target,
                          f"har_{args.arch}")
    acc = lambda pred, y: float(100 * (pred == y).mean())       # argmax: the first of equal values, as the C
    with torch.no_grad():
        check = np.abs(spec_forward(spec, f(xv[:200])) - model(torch.as_tensor(f(xv[:200]))).numpy()).max()
    assert check < 1e-3, f"the folded network differs from the FP32 one ({check})"
    espdl_path = os.path.join(out_dir, f"har_{args.arch}.espdl")
    pc = dict(arch=args.arch, seed=args.seed, target=target, esp_ppq=fe.ESP_PPQ, esp_dl=fe.ESP_DL,
              fp32_model=pth, fp32_sha256=hashlib.sha256(open(pth, "rb").read()).hexdigest(),
              calibration="1000 training windows (numpy seed 0), default esp-ppq setting",
              model_bytes=os.path.getsize(espdl_path), exp_in=int(sim["exp_in"]), exp_out=int(sim["exp_out"]),
              validation=acc(sim["out_val"].argmax(1), yv), test=acc(sim["out_test"].argmax(1), yt),
              chip_windows=acc(sim["out_chip"].argmax(1), yc),
              fp32_validation=acc(spec_forward(spec, f(xv)).argmax(1), yv),
              fp32_test=acc(spec_forward(spec, f(xt)).argmax(1), yt))
    print(f"[*] ESP-DL INT8 {name} ({target}, PC simulation): validation {pc['validation']:.2f} %, test "
          f"{pc['test']:.2f} % (FP32 {pc['fp32_validation']:.2f} / {pc['fp32_test']:.2f}); "
          f"model {pc['model_bytes'] / 1024:.1f} KB")
    from compiler_core.chip.provenance import provenance
    from compiler_core.results_layout import results_file   # results/<chip>/
    pc_file = results_file("results", f"espdl_pc_{name}{'' if target == 'esp32s3' else '_' + target}.json", "pc")
    if args.profile and os.path.exists(pc_file):
        print(f"[*] {pc_file} kept (--profile only adds the per-layer chip run)")
    else:
        json.dump(dict(pc, provenance=provenance()), open(pc_file, "w"), indent=1)
        print(f"[*] {pc_file}")
    if not args.board:
        return
    measure(args, fe, pc, sim, espdl_path, CLASSES, os.path.join("runs", "espdl", f"fw_{args.board}_{name}"), yc, acc,
            results_file("results", f"espdl_{args.board}_{name}_{args.weights}.json", args.board))


if __name__ == "__main__":
    main()
