"""
fomo_lowbit.py -- fomo_voc_person benchmark: the low-bit integer baselines (INT8, INT4, INT2) of the FP32 FOMO detector
(fomo_train.py --fp32), with the shared tool tools/lowbit (Brevitas quantization, ESP-NN integer arithmetic:
multiply-accumulate and TFLite's int8 add, no SYMBEX arithmetic).

    python fomo_lowbit.py                                  # INT8, INT4, INT2: PTQ + QAT, 15 epochs, seeds 42, 43, 44
    python fomo_lowbit.py --bits 4 --seeds 1               # one width, seed 42 only
    python fomo_lowbit.py --chip-only --board s3 --port /dev/ttyACM1 --usb               # seed-42 models on the board
    python fomo_lowbit.py --chip-only --board s3 --port /dev/ttyACM1 --usb --weights ram

Run from benchmarks/conv2d/fomo_voc_person/ (environment env_bench; data/fomo_*.npz from fomo_data.py).
Starting model: QAT seed s starts from the FP32 model of the same seed, runs/fp32_<arch>_w<weight>_e<epochs>_s<s>/
(the same FP32 models fomo_tflite.py --from-torch turns into INT8 TFLite), moved into tools/lowbit's layers
(Residual blocks) and checked against the FP32 model. Input: pixels / 255, quantized as uint8 (TFLite's image input).
Recipe: tools/lowbit's (15 epochs, Adam 1e-3, cosine), labels only (the FP32 model is ours: no distillation), the
cross-entropy per cell with the person cells weighted as the FP32 training (--weight), no augmentation.
Scoring, as fomo_train.py / fomo_tflite.py: the integer model's margin (person - background, int8 output) on the
1,000 held-out training images chooses the decision threshold (best F1); the 4,952 VOC 2007 test images are then scored
once with it (F1 of the detected person centers, model.f1_score).
On the board: the seed-42 QAT model of every bit width as C on ESP-NN (tools/lowbit/export_c.py, grid_threshold: the
C returns the checksum of the 12 x 12 grid, so "equal to the simulation" covers every cell), the first --images test
images, measured with tools/chip_test.py.
Results: results/studies/lowbit.json; integer models in runs/lowbit/; on the board
results/<board>/lowbit_esp_nn_<board>_<weights>.json.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import brevitas                                      # noqa: F401 -- before TensorFlow: the other order crashes (free())

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "..", "tools")))
from compiler_core.results_layout import results_file   # noqa: E402
from model import RealFOMO, f1_score, held_out_centers, load, split_indices   # noqa: E402

INT_CHUNK = 100                                      # images per integer-simulation call (48 x 48 x 32 maps are big)


def as_sequence(real):
    """a RealFOMO as the plain layer sequence tools/lowbit folds: stem conv + BN + ReLU, every block a Residual
    (main conv + BN, shortcut 1x1 conv + BN or identity, ReLU after the sum), the 1x1 head. Takes pixels / 255."""
    from lowbit.quantize import Residual
    layers = list(real.stem)
    for b in real.blocks:
        layers.append(Residual(nn.Sequential(b.conv, b.bn), None if b.ds is None else nn.Sequential(*b.ds)))
    layers.append(real.head)
    return nn.Sequential(*layers).eval()


def fp32_run(args, seed):
    return os.path.join("runs", f"fp32_c{args.channels}_b{args.blocks}_w{args.weight:g}_e{args.fp32_epochs}_s{seed}")


def load_fp32(args, seed, x_check):
    run = fp32_run(args, seed)
    info = json.load(open(os.path.join(run, "train.json")))
    if not info.get("fp32"):
        sys.exit(f"[X] {run} is not an FP32 run")
    real = RealFOMO(tuple(info["channels"]), tuple(info["blocks"]))
    real.load_state_dict(torch.load(os.path.join(run, "model.pth"), map_location="cpu"))
    real.eval()
    seq = as_sequence(real)
    with torch.no_grad():
        err = float((seq(x_check) - real(x_check)).abs().max())
    if err > 1e-4:
        sys.exit(f"[X] the layer sequence does not reproduce {run} (max difference {err:.2e})")
    return seq, run, info


def as_input(x_u8):
    """uint8 NHWC images -> N x 3 x 96 x 96 floats, pixels / 255"""
    return torch.as_tensor(np.ascontiguousarray(x_u8.transpose(0, 3, 1, 2)), dtype=torch.float32) / 255.0


def int_margins(layers, x):
    """person - background of the integer model's int8 output, per cell (N x 12 x 12, int)"""
    from lowbit.quantize import quantize_input, run_integer
    out = []
    for i in range(0, len(x), INT_CHUNK):
        o = run_integer(layers, quantize_input(layers, x[i:i + INT_CHUNK].numpy()))
        out.append(o[:, 1].astype(np.int64) - o[:, 0])
    return np.concatenate(out)


def score(layers, d):
    """threshold chosen on validation (integer margins), then test F1 once with it"""
    from fomo_train import calibrate
    mv = int_margins(layers, d["x_val"])
    th, sva = calibrate(mv.astype(np.float64), d["c_val"], d["o_val"])
    th = int(np.floor(th))                            # integer margins: m > th == m > floor(th)
    ste = (f1_score(int_margins(layers, d["x_test"]) > th, d["c_test"], d["o_test"])
           if len(d["x_test"]) else None)                # --chip-only passes no test images: threshold only
    return dict(threshold=th, validation=sva, test=ste)


def _stats(v):
    return dict(mean=float(np.mean(v)), std=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channels", default="32-32-128")
    ap.add_argument("--blocks", default="1-2-2")
    ap.add_argument("--weight", type=float, default=40.0, help="person-cell weight (FP32 run name and QAT loss)")
    ap.add_argument("--fp32-epochs", type=int, default=100, help="epochs of the FP32 run (its folder name)")
    ap.add_argument("--bits", type=int, nargs="+", default=[8, 4, 2], choices=[2, 3, 4, 8])
    ap.add_argument("--seeds", type=int, default=3, help="seeds 42, 43, ... (default 3)")
    ap.add_argument("--epochs", type=int, default=15, help="QAT epochs (tools/lowbit default)")
    ap.add_argument("--no-ptq", action="store_true", help="QAT only (skip the post-training methods)")
    ap.add_argument("--chip-only", action="store_true", help="no training: export and measure the saved models")
    ap.add_argument("--board", choices=["esp32", "s3"], help="measure the seed-42 models on this board")
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--usb", action="store_true", help="the S3's native USB port (chip_test.py --usb)")
    ap.add_argument("--weights", choices=["flash", "ram"], default="flash", help="where the weights live on the board")
    ap.add_argument("--images", type=int, default=1000, help="test images sent to the board (default 1000)")
    args = ap.parse_args()
    os.chdir(HERE)
    from lowbit.quantize import QNet, export, fold, weight_bytes
    from lowbit.study import Data, calibrate, save, train_qat, N_CALIBRATION

    xtr, ytr, ctr, otr = load("train")
    tr, va = split_indices(len(xtr))
    c_val, o_val = held_out_centers(ctr, otr, va)
    xte, yte, cte, ote = load("test")
    d = dict(x_val=as_input(xtr[va]), c_val=c_val, o_val=o_val, x_test=as_input(xte), c_test=cte, o_test=ote)
    model_dir = os.path.join("runs", "lowbit")
    os.makedirs(model_dir, exist_ok=True)
    seeds = [42 + k for k in range(args.seeds)]

    if not args.chip_only:
        data = Data(as_input(xtr[tr]), torch.as_tensor(ytr[tr]).long(), d["x_val"], torch.as_tensor(ytr[va]).long(),
                    d["x_test"], torch.as_tensor(yte).long())
        res = dict(bench="fomo_voc_person", recipe=dict(epochs=args.epochs, seeds=seeds, distill=False,
                                                        person_weight=args.weight, augmentation=None),
                   scheme="weights per channel, symmetric, narrow range; activations int8 per tensor; ESP-NN integer "
                          "arithmetic (tools/lowbit/quantize.py)", tool="brevitas " + brevitas.__version__,
                   metric="F1 (%) of the detected person centers; threshold chosen on the 1,000 held-out training "
                          "images (integer margins), test scored once", fp32={}, bits={})
        cw = [1.0, args.weight]
        gen = torch.Generator().manual_seed(0)
        cal_idx = torch.randperm(len(data.x_train), generator=gen)[:N_CALIBRATION]
        for s in seeds:
            seq, run, info = load_fp32(args, s, data.x_val[:16])
            res["fp32"][str(s)] = dict(run=run, test=info["calibrated_test"], validation=info["calibrated_validation"])
            ops = fold(seq, data.x_train[:64])
            for b in args.bits:
                out = res["bits"].setdefault(str(b), dict(seeds=[]))
                t0 = time.time()
                methods = ([("ptq_maxabs", "maxabs"), ("ptq_mse", "mse")] if not args.no_ptq else []) + [("qat", "learned")]
                row = dict(seed=s)
                for method, init in methods:
                    print(f"\n[*] INT{b} {method}, seed {s} (FP32 {run})")
                    torch.manual_seed(s)
                    q = QNet(ops, b, init, input_unsigned=True)
                    calibrate(q, data.x_train[cal_idx])
                    hist = None
                    if method == "qat":
                        q, hist = train_qat(q, None, data, args.epochs, s, False, class_weight=cw)
                    with torch.no_grad():
                        q(data.x_val[:64])
                    layers = export(q)
                    path = os.path.join(model_dir, f"int{b}_{method}_s{s}.npy")
                    np.save(path, np.array(layers, dtype=object), allow_pickle=True)
                    r = dict(score(layers, d), **weight_bytes(layers), model=os.path.relpath(path))
                    if hist:
                        r["history"] = hist
                    row[method] = r
                    print(f"    INT{b} {method} s{s}: threshold {r['threshold']} | validation F1 "
                          f"{r['validation']['f1']:.1f}% | test F1 {r['test']['f1']:.1f}% | weights {r['weight_bytes']} B")
                row["seconds"] = round(time.time() - t0, 1)
                out["seeds"].append(row)
        for b, out in res["bits"].items():
            for method in ("ptq_maxabs", "ptq_mse", "qat"):
                rows = [r[method] for r in out["seeds"] if method in r]
                if rows:
                    out[method] = dict(validation=_stats([r["validation"]["f1"] for r in rows]),
                                       test=_stats([r["test"]["f1"] for r in rows]), weight_bytes=rows[0]["weight_bytes"],
                                       total_bytes=rows[0]["total_bytes"])
        f32 = _stats([v["test"]["f1"] for v in res["fp32"].values()])
        res["fp32"]["test_f1"] = f32
        print(f"\n    {'method':<16}{'weights B':>11}{'val F1':>9}{'test F1':>18}")
        print(f"    {'FP32':<16}{'-':>11}{'':>9}{f32['mean']:>10.2f} +- {f32['std']:.2f}")
        for b, out in res["bits"].items():
            for method in ("ptq_maxabs", "ptq_mse", "qat"):
                if method in out:
                    m = out[method]
                    print(f"    {'INT' + b + ' ' + method:<16}{m['weight_bytes']:>11}{m['validation']['mean']:>8.2f}%"
                          f"{m['test']['mean']:>10.2f} +- {m['test']['std']:.2f}")
        save(res, results_file("results", "lowbit.json", "studies"))

    if args.board or args.chip_only:
        from lowbit.export_c import export_folder, grid_checksums, measure, chip_result
        from lowbit.quantize import quantize_input, run_integer
        n = min(args.images, len(xte))
        xc = d["x_test"][:n].numpy()
        rows = []
        for b in args.bits:
            model = os.path.join(model_dir, f"int{b}_qat_s42.npy")
            if not os.path.exists(model):
                print(f"[!] {model}: missing (run the study first): INT{b} skipped")
                continue
            layers = list(np.load(model, allow_pickle=True))
            th = score(layers, dict(d, x_test=d["x_test"][:0], c_test=cte[:0], o_test=ote[:0]))["threshold"]
            folder = os.path.join("runs", "lowbit_chip", f"int{b}_qat_s42")
            if not os.path.exists(os.path.join(folder, "export.json")):
                sim = np.concatenate([grid_checksums(run_integer(layers, quantize_input(layers, xc[i:i + INT_CHUNK])), th)
                                      for i in range(0, n, INT_CHUNK)])
                export_folder(layers, xc, sim, folder, meta=dict(model=os.path.relpath(model), seed=42),
                              grid_threshold=th)
            exp = json.load(open(os.path.join(folder, "export.json")))
            chip = chip_result(folder, args.board, args.weights) if args.board else None
            if args.board and chip is None:
                print(f"\n[*] INT{b} on the {args.board} (weights in {args.weights}): {folder}")
                chip = measure(folder, args.board, args.port, args.usb, args.weights)
            rows.append(dict(model=f"INT{b} QAT s42", bits=b, weight_kb=exp["flash_bytes"] / 1024, threshold=th,
                             c_exact=exp["c_exactness"], c_exact_ram=exp["c_exactness_ram"], folder=folder, images=n,
                             latency_ms=(chip or {}).get("latency_ms"), equal=(chip or {}).get("equal"),
                             file=(chip or {}).get("file")))
            print(f"    INT{b}: {rows[-1]['weight_kb']:.1f} KB | PC C = sim {exp['c_exactness']}% | board "
                  f"{rows[-1]['latency_ms']} ms, equal {rows[-1]['equal']}%")
        if args.board:
            save(rows, results_file("results", f"lowbit_esp_nn_{args.board}_{args.weights}.json", args.board))


if __name__ == "__main__":
    main()
