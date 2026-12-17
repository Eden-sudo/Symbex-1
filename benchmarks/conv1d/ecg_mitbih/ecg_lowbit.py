"""
ecg_lowbit.py -- ecg_mitbih benchmark: the low-bit integer baselines (INT8, INT4, INT2) of the SAME FP32 networks that
ecg_tflite.py quantizes for TensorFlow Lite, with the shared tool tools/lowbit (Brevitas quantization, ESP-NN integer
arithmetic: multiply-accumulate, no SYMBEX arithmetic).

    python ecg_lowbit.py --arch m                                   # INT8, INT4, INT2: PTQ + QAT (labels), seeds 42-44
    python ecg_lowbit.py --arch m --recipe rr_wp0.5                 # the softer-weights / F1-checkpoint FP32 network
    python ecg_lowbit.py --arch m --chip-only --board esp32 --port /dev/ttyUSB0     # the seed-42 models on the board
    python ecg_lowbit.py --arch m --chip-only --board s3 --port /dev/ttyACM0 --usb

Run from benchmarks/conv1d/ecg_mitbih/ (environment env_bench) after ecg_tflite.py --rr [--weight-power 0.5 --select
f1]: the FP32 network of each seed is the Keras one ecg_tflite.py trained (models/ecg_int8_<arch>_s<seed>_<recipe>
.weights.h5), moved to PyTorch layer by layer (FloatECG below: conv + BatchNorm + ReLU, max pool, dense) and checked
against Keras on the validation beats; the seed-42 network is the FP32 model lowbit quantizes (as har_lowbit.py).
Recipe: labels only (as SYMBEX's ecg_train.py: no distillation), the cross-entropy weighted like ecg_train.py
(ecg_data.class_weights of the training beats, ** the recipe's weight power), the lowbit QAT schedule (15 epochs, Adam
1e-3, last epoch kept: no checkpoint choice). Data: the RR input channels, input x / 127, the validation records
carved out of DS1, the test records (DS2) scored once per final model. The benchmark's scores (balanced accuracy,
macro F1, sensitivity per class) of every integer model are in "ecg_scores"; lowbit's own "validation" / "test" are
plain accuracy. Results: results/studies/lowbit_<arch>_<recipe>_nodistill.json; integer models in runs/lowbit_...
On the board (--board): the seed-42 QAT model of every bit width as C on ESP-NN (tools/lowbit/export_c.py), the same
--windows validation beats ecg_export.py gives the SYMBEX chip test (numpy seed 0), measured with tools/chip_test.py
and checked against the integer simulation (must be 100 %); results:
results/<board>/lowbit_esp_nn_<arch>_<recipe>_<board>_<weights>_nodistill.json.
"""
import argparse
import hashlib
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import brevitas                                      # noqa: F401 -- before TensorFlow: the other order crashes (free())

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "..", "tools")))
from ecg_data import ARCHS, CLASSES, RR_CHANNELS, WINDOW, class_weights, load, scores                    # noqa: E402
from compiler_core.results_layout import results_file                                                  # noqa: E402

KERAS_BN_EPS = 1e-3                                  # Keras' BatchNormalization default (PyTorch: 1e-5)
RECIPES = {"rr": dict(wp=1.0, select="balanced", suffix="_rr"),
           "rr_wp0.5": dict(wp=0.5, select="f1", suffix="_rr_wp0.5_self1")}


class FloatECG(nn.Sequential):
    """ecg_tflite.build (with the RR channels) in PyTorch, input N x (1 + RR_CHANNELS) x WINDOW (x / 127)"""
    def __init__(self, arch):
        layers, cin, length = [], 1 + RR_CHANNELS, WINDOW
        for layer in ARCHS[arch]:
            if layer[0] == "conv":
                _, cout, k = layer
                layers += [nn.Conv1d(cin, cout, k, bias=False), nn.BatchNorm1d(cout, eps=KERAS_BN_EPS), nn.ReLU()]
                cin, length = cout, length - k + 1
            else:
                layers.append(nn.MaxPool1d(layer[1]))
                length //= layer[1]
        super().__init__(*layers, nn.Flatten(), nn.Linear(cin * length, len(CLASSES)))
        self.channels, self.length = cin, length


def from_keras(arch, weights_h5):
    """the Keras network's weights in FloatECG. Keras flattens time-major (step l, channel c -> l * C + c), PyTorch
    channel-major (c * L + l): the dense columns are reordered."""
    import tensorflow as tf
    from ecg_tflite import build
    tf.config.experimental.enable_tensor_float_32_execution(False)   # full FP32 on the GPU, as PyTorch computes it
    km = build(arch, tf, rr=True)
    km.load_weights(weights_h5)
    tm = FloatECG(arch).eval()
    kl = [l for l in km.layers if l.weights]
    convs = [m for m in tm if isinstance(m, nn.Conv1d)]
    bns = [m for m in tm if isinstance(m, nn.BatchNorm1d)]
    fc = [m for m in tm if isinstance(m, nn.Linear)][0]
    k_convs = [l for l in kl if isinstance(l, tf.keras.layers.Conv1D)]
    k_bns = [l for l in kl if isinstance(l, tf.keras.layers.BatchNormalization)]
    k_fc = [l for l in kl if isinstance(l, tf.keras.layers.Dense)][0]
    n = len(CLASSES)
    with torch.no_grad():
        for c, k in zip(convs, k_convs):
            c.weight.copy_(torch.as_tensor(k.get_weights()[0].transpose(2, 1, 0)))          # (k, in, out) -> (out, in, k)
        for b, k in zip(bns, k_bns):
            g, beta, mean, var = k.get_weights()
            b.weight.copy_(torch.as_tensor(g))
            b.bias.copy_(torch.as_tensor(beta))
            b.running_mean.copy_(torch.as_tensor(mean))
            b.running_var.copy_(torch.as_tensor(var))
        w, bias = k_fc.get_weights()                                                          # (L * C, classes)
        C, L = tm.channels, tm.length
        w = w.reshape(L, C, n).transpose(1, 0, 2).reshape(C * L, n)                          # -> c * L + l
        fc.weight.copy_(torch.as_tensor(w.T))
        fc.bias.copy_(torch.as_tensor(bias))
    return tm, km


def as_input(x_int8):
    """int8 beats N x WINDOW x C -> the FP32 model's input N x C x WINDOW, x / 127"""
    return torch.as_tensor(x_int8.astype(np.float32) / 127).transpose(1, 2).contiguous()


def get_fp32(arch, seed, recipe):
    """the FP32 FloatECG of one seed (from ecg_tflite.py's Keras weights), checked against Keras; saved as .pth"""
    suffix = RECIPES[recipe]["suffix"]
    h5 = os.path.join("models", f"ecg_int8_{arch}_s{seed}{suffix}.weights.h5")
    pth = os.path.join("models", f"ecg_fp32_{arch}_s{seed}{suffix}.pth")
    if not os.path.exists(h5):
        sys.exit(f"[X] {h5} not found: run python ecg_tflite.py --arch {arch} --seed {seed} --rr first")
    tm, km = from_keras(arch, h5)
    x, y = load("validation", rr=True)
    with torch.no_grad():
        pt = tm(as_input(x)).numpy()
    kr = km.predict(x.astype(np.float32) / 127, verbose=0)
    agree = 100 * float((pt.argmax(1) == kr.argmax(1)).mean())
    print(f"    FP32 {arch} s{seed} {recipe}: PyTorch vs Keras, max |logit difference| {np.abs(pt - kr).max():.2e}, "
          f"same class {agree:.2f}% | validation balanced {scores(y, pt.argmax(1))['balanced']:.2f}%")
    if agree < 99.9:
        sys.exit("[X] the PyTorch copy does not match the Keras network")
    torch.save(tm.state_dict(), pth)
    return tm, pth


def load_data():
    from lowbit.study import Data
    (xtr, ytr), (xva, yva), (xte, yte) = (load(s, rr=True) for s in ("train", "validation", "test"))
    t = lambda y: torch.as_tensor(y.astype(np.int64))
    return Data(as_input(xtr), t(ytr), as_input(xva), t(yva), as_input(xte), t(yte))


def ecg_scores(res, data, model_dir, tag):
    """the benchmark's metrics (balanced accuracy, macro F1, sensitivity) of every saved integer model"""
    from lowbit.quantize import quantize_input, run_integer

    def score(path):
        layers = list(np.load(path, allow_pickle=True))
        out = {}
        for split, x, y in (("validation", data.x_val, data.y_val), ("test", data.x_test, data.y_test)):
            pred = np.concatenate([run_integer(layers, quantize_input(layers, x[i:i + 2000].numpy()))
                                   .reshape(len(x[i:i + 2000]), -1).argmax(1) for i in range(0, len(x), 2000)])
            out[split] = scores(y.numpy(), pred)
        return out

    def stats(rows, split, key):
        v = [r[split][key] for r in rows]
        return dict(mean=float(np.mean(v)), std=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)

    table = {}
    for b, out in res["bits"].items():
        t = {m: score(os.path.join(model_dir, f"int{b}_{m}.npy")) for m in ("ptq_maxabs", "ptq_mse") if m in out}
        seeds = [score(os.path.join(model_dir, f"int{b}_qat{tag}_s{r['seed']}.npy")) for r in out["qat"]["seeds"]]
        t["qat"] = dict(seeds=seeds, **{f"{s}_{k}": stats(seeds, s, k) for s in ("validation", "test")
                                        for k in ("balanced", "f1", "accuracy")})
        table[b] = t
        q = t["qat"]
        print(f"    INT{b} QAT: validation balanced {q['validation_balanced']['mean']:.2f} +- "
              f"{q['validation_balanced']['std']:.2f}% | test balanced {q['test_balanced']['mean']:.2f} +- "
              f"{q['test_balanced']['std']:.2f}%, F1 {q['test_f1']['mean']:.2f} +- {q['test_f1']['std']:.2f}%")
    return table


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=sorted(ARCHS), default="m")
    ap.add_argument("--recipe", choices=sorted(RECIPES), default="rr",
                    help="the FP32 network: rr (class weights, balanced-accuracy checkpoint) or rr_wp0.5 (weights ** "
                         "0.5, macro-F1 checkpoint); the QAT cross-entropy uses the same class weights")
    ap.add_argument("--bits", type=int, nargs="+", default=[8, 4, 2], choices=[2, 3, 4, 8])
    ap.add_argument("--seeds", type=int, default=3, help="QAT seeds: 42, 43, ... (default 3)")
    ap.add_argument("--epochs", type=int, default=15, help="QAT epochs (the SYMBEX CDT uses 15)")
    ap.add_argument("--no-ptq", action="store_true", help="QAT only (skip the post-training methods)")
    ap.add_argument("--chip-only", action="store_true", help="no training: export and measure the saved models")
    ap.add_argument("--board", choices=["esp32", "s3"], help="measure the seed-42 models on this board")
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--usb", action="store_true", help="the S3's native USB port (chip_test.py --usb)")
    ap.add_argument("--weights", choices=["flash", "ram"], default="flash", help="where the weights live on the board")
    ap.add_argument("--windows", type=int, default=1000, help="validation beats sent to the board")
    args = ap.parse_args()
    os.chdir(HERE)
    from lowbit.export_c import chip_study
    from lowbit.study import run, save, table
    tag = "_nodistill"                                        # labels only, as ecg_train.py
    name = f"{args.arch}_{args.recipe}"
    model_dir = os.path.join("runs", f"lowbit_{name}{tag}")
    data = load_data()
    if not args.chip_only:
        for s in range(43, 42 + args.seeds):                  # every seed's FP32 checked; seed 42 is the one quantized
            get_fp32(args.arch, s, args.recipe)
        model, pth = get_fp32(args.arch, 42, args.recipe)
        cw = class_weights(data.y_train.numpy(), RECIPES[args.recipe]["wp"])
        res = run(f"ecg_{name}", model, data, bits=args.bits, seeds=[42 + k for k in range(args.seeds)],
                  epochs=args.epochs, distill=False, out_dir=model_dir, ptq=not args.no_ptq, class_weight=cw)
        res.update(arch=args.arch, recipe_fp32=args.recipe, fp32_model=pth, fp32_sha256=sha256(pth),
                   metric_note="validation / test of lowbit = plain accuracy; the benchmark's metrics in ecg_scores")
        table(res)
        res["ecg_scores"] = ecg_scores(res, data, model_dir, tag)
        save(res, results_file("results", f"lowbit_{name}{tag}.json"))
    if args.board or args.chip_only:
        x, y = data.x_val.numpy(), data.y_val.numpy()
        n = min(args.windows, len(x))
        pick = np.sort(np.random.default_rng(0).choice(len(x), n, replace=False))           # = ecg_export.py
        rows = chip_study(model_dir, x[pick], y[pick], args.bits, tag, os.path.join("runs", f"lowbit_chip_{name}"),
                          args.board, args.port, args.usb, args.weights)
        if args.board:
            save(rows, results_file("results", f"lowbit_esp_nn_{name}_{args.board}_{args.weights}{tag}.json", args.board))


if __name__ == "__main__":
    main()
