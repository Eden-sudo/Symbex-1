"""
digits_lowbit.py -- mlp_digits benchmark: the low-bit integer rungs of the ladder (INT8, INT4, INT2) of the SAME FP32
model as every other rung (64-256-10, models/digits_mlp_256.pth), with the shared tool tools/lowbit (Brevitas
quantization, ESP-NN integer arithmetic: multiply-accumulate, no SYMBEX arithmetic). The same script as
mlp_fashion/fashion_lowbit.py, for Digits.

    python digits_lowbit.py                          # INT8, INT4, INT2: PTQ + QAT, labels only, seeds 42, 43, 44
    python digits_lowbit.py --chip-only --board s3 --port /dev/ttyACM0 --usb    # the seed-42 models on the board
    python digits_lowbit.py --chip-only --board esp32 --port /dev/ttyUSB0

Run from benchmarks/mlp/mlp_digits/ (environment env_bench). Data: model.py's fixed split (1,149 training / 288
validation / 360 test images); every choice on validation, the 360 test images evaluated once per final model.
Recipe: the SYMBEX side's (symbex.toml): 150 epochs, labels only (no distillation: --distill to compare), seeds 42-44.
Results: results/studies/lowbit_h256[_distill].json; integer models in runs/lowbit_h256[_distill]/.
On the board (--board): the seed-42 QAT model of every bit width as C on ESP-NN (tools/lowbit/export_c.py), the 360
test images, measured with tools/chip_test.py and checked against the integer simulation (must be 100 %); results:
results/<board>/lowbit_esp_nn_<board>_<weights>_h256[_distill].json.
"""
import argparse
import hashlib
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "..", "tools")))
from compiler_core.results_layout import results_file   # noqa: E402  results/<chip>/
HIDDEN = 256                                          # the ladder's shape: the SYMBEX network's (x2)


def load_data():
    from lowbit.study import Data
    from model import MEAN, STD, _tensors
    x, y, val, test = _tensors()
    train = ~val & ~test

    def norm(u8):
        return (torch.as_tensor(u8, dtype=torch.float32) / 255.0 - MEAN) / STD     # (N, 1, 8, 8), as the model

    def lab(m):
        return torch.as_tensor(y[m].astype(np.int64))
    return Data(norm(x[train]), lab(train), norm(x[val]), lab(val), norm(x[test]), lab(test))


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, nargs="+", default=[8, 4, 2], choices=[2, 3, 4, 8])
    ap.add_argument("--seeds", type=int, default=3, help="QAT seeds: 42, 43, ... (default 3)")
    ap.add_argument("--epochs", type=int, default=150, help="QAT epochs (the SYMBEX CDT's, symbex.toml: 150)")
    ap.add_argument("--distill", action="store_true", help="QAT with distillation from the FP32 model (default: labels)")
    ap.add_argument("--no-ptq", action="store_true", help="QAT only (skip the post-training methods)")
    ap.add_argument("--chip-only", action="store_true", help="no training: export and measure the saved models")
    ap.add_argument("--board", choices=["esp32", "s3"], help="measure the seed-42 models on this board")
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--usb", action="store_true", help="the S3's native USB port (chip_test.py --usb)")
    ap.add_argument("--weights", choices=["flash", "ram"], default="flash", help="where the weights live on the board")
    ap.add_argument("--images", type=int, default=360, help="test images sent to the board")
    args = ap.parse_args()
    os.chdir(HERE)
    from lowbit.export_c import chip_study
    from lowbit.study import run, save, table
    from model import DigitsMLP, get_fp32
    fp32 = get_fp32(HIDDEN)
    tag = f"_h{HIDDEN}" + ("_distill" if args.distill else "")
    qat_tag = "" if args.distill else "_nodistill"      # study.run's file names
    model_dir = os.path.join("runs", "lowbit" + tag)
    data = load_data()
    if not args.chip_only:
        model = DigitsMLP(HIDDEN)
        model.load_state_dict(torch.load(fp32, map_location="cpu"))
        res = run("mlp_digits", model, data, bits=args.bits, seeds=[42 + k for k in range(args.seeds)],
                  epochs=args.epochs, distill=args.distill, out_dir=model_dir, ptq=not args.no_ptq)
        res.update(shape=f"64-{HIDDEN}-10", fp32_sha256=sha256(fp32))
        table(res)
        save(res, results_file("results", f"lowbit{tag}.json"))
    if args.board or args.chip_only:
        rows = chip_study(model_dir, data.x_test[:args.images].numpy(), data.y_test[:args.images].numpy(), args.bits,
                          qat_tag, os.path.join("runs", f"lowbit_chip_h{HIDDEN}"), args.board, args.port, args.usb,
                          args.weights)
        if args.board:
            save(rows, results_file("results", f"lowbit_esp_nn_{args.board}_{args.weights}{tag}.json", args.board))


if __name__ == "__main__":
    main()
