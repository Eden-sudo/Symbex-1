"""
fomo_espdl.py -- Espressif's own INT8 framework, ESP-DL, on the fomo_voc_person detector: the manufacturer's toolchain
next to TFLite Micro (fomo_tflite.py), INT8 / INT4 / INT2 (fomo_lowbit.py) and SYMBEX, from the SAME FP32 model.

The steps of ../cnn_cifar_resnet8/resnet8_espdl.py (its chip measurement, through ../../conv1d/har_ultracompact/
har_espdl.py and mlp_fashion's ESP-IDF project and serial reader, imported, not copied); the network is new:
  1. FP32 network = the GPU-trained RealFOMO of each seed (runs/fp32_<name>, the same model fomo_tflite.py
     --from-torch and fomo_lowbit.py start from); each BatchNorm is folded into its convolution. Input: the raw pixel
     - 128 as int8 (exact at esp-ppq's power-of-two input scale); the network adds the 128 back and its stem takes
     pixel / 255 (folded into the stem weights)
  2. post-training INT8 quantization with esp-ppq (default ESP-DL setting, nothing tuned), calibrated on 500 TRAINING
     images (the training part of model.split_indices, numpy seed 0; as many as fomo_tflite.py's representative set)
  3. F1 on the PC with esp-ppq's integer simulation: the decision threshold calibrated on the 1,000 held-out training
     images (fomo_train.calibrate, integer margins), then the 4,952 VOC 2007 test images scored once with it
  4. with --board: the first --images test images as int8 inputs, stored in the firmware (an image is 27 KB: the
     3 MB app partition with ESP-DL and the model holds ~50, default 48; the latency of this network does not depend on the image); every one
     of the 288 int8 outputs of the chip must equal esp-ppq's simulation, image by image, else the run is saved as
     *_MISMATCH.json and is not a result; lost serial lines: nothing saved
Weights: --weights flash (ESP-DL's param_copy = false) and/or ram (param_copy = true). Measurement rule (Dec 10,
2026): flash on every chip; RAM only for the main comparison (INT8 TFLite and SYMBEX), ESP-DL's RAM run is extra.

Run (from env_bench, after fomo_train.py --fp32 wrote runs/fp32_<name>; the esp-ppq environment as in fashion_espdl.py):
  python fomo_espdl.py --ppq-python /data/agent_work/env_espdl/bin/python --seed 42                         # PC only
  python fomo_espdl.py --ppq-python ... --seed 42 --board s3 --port /dev/ttyACM0 --usb
  python fomo_espdl.py --ppq-python ... --seed 42 --board esp32 --port /dev/ttyUSB0
Results: results/pc/espdl_pc_<name>[_c].json (esp32s3 / esp32 quantization), results/<board>/espdl_<board>_<name>_<weights>.json
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HAR = os.path.normpath(os.path.join(HERE, "..", "..", "conv1d", "har_ultracompact"))
CHUNK = 100                                         # images per esp-ppq simulation call (48 x 48 x 32 maps are big)


def har_espdl():
    """../../conv1d/har_ultracompact/har_espdl.py as a module (measure, common_args, fashion_espdl)"""
    spec = importlib.util.spec_from_file_location("har_espdl", os.path.join(HAR, "har_espdl.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def folded(real):
    """[(name, W, b, stride, padding)] of a model.RealFOMO with every BatchNorm folded into its convolution, the stem
    weights / 255 (the stem here takes the raw pixel); block i gives "b<i>" and, when it has one, its 1x1 shortcut
    "b<i>ds"; the 1x1 head last"""
    def fold(conv, bn):
        s = (bn.weight / (bn.running_var + bn.eps).sqrt()).detach().numpy()
        W = conv.weight.detach().numpy() * s[:, None, None, None]
        b = bn.bias.detach().numpy() - bn.running_mean.detach().numpy() * s
        return W.astype(np.float32), b.astype(np.float32)

    W, b = fold(real.stem[0], real.stem[1])
    out = [("stem", W / np.float32(255.0), b, real.stem[0].stride[0], real.stem[0].padding[0])]
    for i, blk in enumerate(real.blocks):
        W, b = fold(blk.conv, blk.bn)
        out.append((f"b{i}", W, b, blk.conv.stride[0], blk.conv.padding[0]))
        if blk.ds is not None:
            W, b = fold(blk.ds[0], blk.ds[1])
            out.append((f"b{i}ds", W, b, blk.ds[0].stride[0], 0))
    h = real.head
    out.append(("head", h.weight.detach().numpy().astype(np.float32), h.bias.detach().numpy().astype(np.float32), 1, 0))
    return out


def build_net(layers):
    """the folded FOMO as a PyTorch module (both environments): input pixel - 128 (N x 3 x 96 x 96 float), output
    N x 2 x 12 x 12 (background, person logits per cell)"""
    import torch
    from torch import nn

    class FOMO(nn.Module):
        def __init__(self):
            super().__init__()
            self.names = [n for n, *_ in layers]
            for n, W, b, stride, pad in layers:
                c = nn.Conv2d(W.shape[1], W.shape[0], W.shape[2], stride=int(stride), padding=int(pad))
                c.weight.data, c.bias.data = torch.tensor(W), torch.tensor(b)
                setattr(self, n, c)

        def forward(self, x):
            x = torch.relu(self.stem(x + 128.0))
            i = 0
            while f"b{i}" in self.names:
                sc = getattr(self, f"b{i}ds")(x) if f"b{i}ds" in self.names else x
                x = torch.relu(getattr(self, f"b{i}")(x) + sc)
                i += 1
            return self.head(x)

    return FOMO().eval()


def as_float(u8):
    """uint8 NHWC images -> N x 3 x H x W float, pixel - 128"""
    return (u8.astype(np.float32) - 128).transpose(0, 3, 1, 2).copy()


# ---------------------------------------------------------------------------------------------------
# esp-ppq step (runs in the esp-ppq environment: --worker)
# ---------------------------------------------------------------------------------------------------
def worker(npz_in, out_dir, target):
    """quantizes the folded FOMO with esp-ppq, exports the .espdl and returns through out_dir/sim.npz the int8 inputs
    of the chip images (N x 3 x 96 x 96, quantized as esp-ppq does: round half up, clip) and the int8 outputs of its
    simulation (N x 2 x 12 x 12) for the validation, test and chip images"""
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from esp_ppq.api import espdl_quantize_torch
    from esp_ppq.executor import TorchExecutor
    import esp_ppq
    d = np.load(npz_in)
    names = [str(n) for n in d["names"]]
    net = build_net([(n, d[f"W_{n}"], d[f"b_{n}"], d[f"s_{n}"], d[f"p_{n}"]) for n in names])
    calib = DataLoader(TensorDataset(torch.tensor(as_float(d["calib"]))), batch_size=1)
    espdl = os.path.join(out_dir, "fomo.espdl")
    graph = espdl_quantize_torch(model=net, espdl_export_file=espdl, calib_dataloader=calib, calib_steps=len(calib),
                                 input_shape=[1, 3, 96, 96], target=target, num_of_bits=8,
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
        u8 = d[name]
        qs, outs = [], []
        for i in range(0, len(u8), CHUNK):
            x = torch.tensor(as_float(u8[i:i + CHUNK]))
            q = torch.clamp(torch.floor(x / s_in + 0.5), cin.quant_min, cin.quant_max)       # ROUND_HALF_UP
            o = ex.forward(q * s_in)[0]
            outs.append(torch.round(o / s_out).to(torch.int64).numpy())
            if name == "chip":
                qs.append(q.to(torch.int8).numpy())
        o = np.concatenate(outs)
        assert o.min() >= -128 and o.max() <= 127
        res[f"out_{name}"] = o.astype(np.int8)
        if name == "chip":
            res["q_chip"] = np.concatenate(qs)
    np.savez(os.path.join(out_dir, "sim.npz"), exp_in=round(np.log2(s_in)), exp_out=round(np.log2(s_out)),
             esp_ppq=esp_ppq.__version__ if hasattr(esp_ppq, "__version__") else "", **res)


def quantize(ppq_python, layers, calib, sets, out_dir, target):
    """esp-ppq step in its own environment (calib and sets: uint8 NHWC images); returns sim.npz as a dict"""
    os.makedirs(out_dir, exist_ok=True)
    npz = os.path.join(out_dir, "in.npz")
    arrays = {}
    for n, W, b, stride, pad in layers:
        arrays.update({f"W_{n}": W, f"b_{n}": b, f"s_{n}": stride, f"p_{n}": pad})
    np.savez(npz, calib=calib, names=np.array([n for n, *_ in layers]), **arrays, **sets)
    cmd = [ppq_python, os.path.abspath(__file__), "--worker", npz, "--out", out_dir, "--target", target]
    print(f"[*] esp-ppq quantization ({target}, {len(calib)} training images to calibrate)")
    if subprocess.run(cmd, cwd=HERE).returncode != 0:
        sys.exit("[X] esp-ppq step failed (is --ppq-python the esp-ppq environment?)")
    return dict(np.load(os.path.join(out_dir, "sim.npz")))


def model_output_shape(espdl_path):
    """the output shape (without the batch) the .espdl declares (esp-ppq's .info file: 'return %x', then %x's shape)"""
    info = open(os.path.splitext(espdl_path)[0] + ".info").read()
    r = re.search(r"return %(\S+)", info)
    m = r and re.search(r"%" + re.escape(r.group(1)) + r"\[INT8, ([0-9x]+)\]", info)
    if not m:
        sys.exit(f"[X] no output shape in {os.path.splitext(espdl_path)[0]}.info")
    return [int(v) for v in m.group(1).split("x")[1:]]


def main():
    he = har_espdl()
    ap = argparse.ArgumentParser()
    he.common_args(ap)
    ap.add_argument("--images", type=int, default=48,
                    help="test images run on the board (default 48: they are stored in the 3 MB app partition; 64 do not fit)")
    ap.add_argument("--channels", default="32-32-128")
    ap.add_argument("--blocks", default="1-2-2")
    ap.add_argument("--weight", type=float, default=40.0, help="person-cell weight of the FP32 run (its name)")
    ap.add_argument("--fp32-epochs", type=int, default=100, help="epochs of the FP32 run (its name)")
    args = ap.parse_args()
    if args.worker:
        return worker(args.worker, args.out, args.target)
    os.chdir(HERE)
    sys.path.insert(0, HERE)
    sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "..", "tools")))
    if not args.ppq_python:
        sys.exit("[X] --ppq-python (or ESPDL_PYTHON): the python of the esp-ppq environment, see fashion_espdl.py")
    import torch
    from model import RealFOMO, f1_score, held_out_centers, load, split_indices
    from fomo_train import calibrate
    fe = he.fashion_espdl()
    name = f"c{args.channels}_b{args.blocks}_w{args.weight:g}_e{args.fp32_epochs}_s{args.seed}"
    run = os.path.join("runs", f"fp32_{name}")
    info = json.load(open(os.path.join(run, "train.json")))
    if not info.get("fp32"):
        sys.exit(f"[X] {run} is not an FP32 run")
    pth = os.path.join(run, "model.pth")
    real = RealFOMO(tuple(info["channels"]), tuple(info["blocks"]))
    real.load_state_dict(torch.load(pth, map_location="cpu"))
    real.eval()
    layers = folded(real)
    net = build_net(layers)
    xtr, _, ctr, otr = load("train")
    xte, _, cte, ote = load("test")
    tr, va = split_indices(len(xtr))
    xva = xtr[va]
    cva, ova = held_out_centers(ctr, otr, va)
    n = min(args.images, len(xte))
    with torch.no_grad():                                        # the folded network = the trained FP32 one
        ref = real(torch.as_tensor(xva[:50].transpose(0, 3, 1, 2).copy())).numpy()
        check = float(np.abs(net(torch.as_tensor(as_float(xva[:50]))).numpy() - ref).max())
    assert check < 1e-3, f"the folded network differs from the FP32 one ({check})"
    calib = xtr[tr][np.sort(np.random.default_rng(0).choice(len(tr), 500, replace=False))]
    target = fe.PPQ_TARGET[args.board or "s3"]
    out_dir = os.path.abspath(os.path.join("runs", "espdl", f"{target}_{name}"))
    sim = quantize(args.ppq_python, layers, calib, dict(val=xva, test=xte, chip=xte[:n]), out_dir, target)
    margin = lambda o: o[:, 1].astype(np.int64) - o[:, 0]        # person - background, int8 units (one scale)
    th, sva = calibrate(margin(sim["out_val"]).astype(np.float64), cva, ova)
    th = int(np.floor(th))                                       # integer margins: m > th == m > floor(th)
    ste = f1_score(margin(sim["out_test"]) > th, cte, ote)

    def fp32_margins(x):
        with torch.no_grad():
            o = np.concatenate([net(torch.as_tensor(as_float(x[i:i + 500]))).numpy() for i in range(0, len(x), 500)])
        return o[:, 1] - o[:, 0]

    fth, fva = calibrate(fp32_margins(xva), cva, ova)
    fte = f1_score(fp32_margins(xte) > fth, cte, ote)
    espdl_path = os.path.join(out_dir, "fomo.espdl")
    pc = dict(model=f"FP32 RealFOMO {run} (fomo_train.py --fp32, GPU)", target=target, esp_ppq=fe.ESP_PPQ,
              esp_dl=fe.ESP_DL, seed=args.seed, fp32_model=pth, fp32_sha256=hashlib.sha256(open(pth, "rb").read()).hexdigest(),
              calibration="500 training images (model.split_indices training part, numpy seed 0), default esp-ppq setting",
              model_bytes=os.path.getsize(espdl_path), exp_in=int(sim["exp_in"]), exp_out=int(sim["exp_out"]),
              threshold=th, validation=sva, test=ste, fp32_threshold=fth, fp32_validation=fva, fp32_test=fte)
    print(f"[*] ESP-DL INT8 FOMO {name} ({target}, PC simulation): validation F1 {sva['f1']:.1f} %, test F1 "
          f"{ste['f1']:.1f} % (FP32 {fva['f1']:.1f} / {fte['f1']:.1f}); model {pc['model_bytes'] / 1024:.1f} KB")
    from compiler_core.chip.provenance import provenance
    from compiler_core.results_layout import results_file   # results/<chip>/
    pc_file = results_file("results", f"espdl_pc_{name}{'' if target == 'esp32s3' else '_' + target}.json", "pc")
    if os.path.exists(pc_file):
        print(f"[*] {pc_file} kept (results are never overwritten)")
    else:
        json.dump(dict(pc, provenance=provenance()), open(pc_file, "w"), indent=1)
        print(f"[*] {pc_file}")
    if not args.board:
        return
    shape = model_output_shape(espdl_path)                       # the chip gives the outputs in this layout
    oc = sim["out_chip"]
    if shape == [oc.shape[2], oc.shape[3], oc.shape[1]]:
        oc = oc.transpose(0, 2, 3, 1)
    elif shape != list(oc.shape[1:]):
        sys.exit(f"[X] output shape {shape} of the .espdl is neither {list(oc.shape[1:])} nor its channels-last form")
    sim = dict(sim, out_chip=oc.reshape(len(oc), -1))
    no_score = lambda pred, y: None                               # a detector: the F1 above, not a class accuracy
    he.measure(args, fe, pc, sim, espdl_path, sim["out_chip"].shape[1],
               os.path.join("runs", "espdl", f"fw_{args.board}_{name}"), None, no_score,
               results_file("results", f"espdl_{args.board}_{name}_{args.weights}.json", args.board))


if __name__ == "__main__":
    main()
