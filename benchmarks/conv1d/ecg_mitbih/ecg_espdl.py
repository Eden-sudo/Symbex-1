"""
ecg_espdl.py -- Espressif's own INT8 framework, ESP-DL, on the ecg_mitbih networks (with the RR channels): the
manufacturer's toolchain next to TFLite Micro (ecg_tflite.py), INT8 / INT4 / INT2 (ecg_lowbit.py) and SYMBEX, same FP32
starting model. The steps and the quantization worker of ../har_ultracompact/har_espdl.py (imported, not copied):
  1. FP32 network = the Keras one ecg_tflite.py trained, moved to PyTorch by ecg_lowbit.py
     (models/ecg_fp32_<arch>_s<seed><suffix>.pth, made here when missing, sha256 recorded); BatchNorm folded
  2. post-training INT8 with esp-ppq (default ESP-DL setting), calibrated on 1,000 TRAINING beats (numpy seed 0),
     input x / 127 as every rung -> .espdl
  3. scores (balanced accuracy, macro F1, accuracy) of esp-ppq's simulation on the validation and test records
  4. with --board: the --windows validation beats ecg_export.py gives the SYMBEX chip test (numpy seed 0, sorted), as
     int8 inputs in the firmware; every int8 output must equal esp-ppq's simulation (else *_MISMATCH.json, not a result)
--recipe: rr (class weights, balanced checkpoint) or rr_wp0.5 (weights ** 0.5, macro F1 checkpoint), as ecg_lowbit.py.

Run (from env_bench):
  python ecg_espdl.py --arch m --recipe rr --seed 42 --ppq-python /data/agent_work/env_espdl/bin/python      # PC only
  python ecg_espdl.py --arch m --recipe rr --seed 42 --ppq-python ... --board esp32 --port /dev/ttyUSB0
Results: results/pc/espdl_pc_<arch>_s<seed><suffix>[_c].json, results/<board>/espdl_<board>_<arch>_s<seed><suffix>
_<weights>.json.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "har_ultracompact"))
import har_espdl                                                                                          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=("s", "m", "l"), default="m")
    ap.add_argument("--recipe", choices=("rr", "rr_wp0.5"), default="rr")
    har_espdl.common_args(ap)
    args = ap.parse_args()
    if args.worker:
        return har_espdl.worker(args.worker, args.out, args.target)
    os.chdir(HERE)
    sys.path.insert(0, HERE)
    sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "..", "tools")))
    if not args.ppq_python:
        sys.exit("[X] --ppq-python (or ESPDL_PYTHON): the python of the esp-ppq environment, see fashion_espdl.py")
    import torch
    from ecg_data import CLASSES, load, scores
    from ecg_lowbit import RECIPES, FloatECG, get_fp32
    fe = har_espdl.fashion_espdl()
    name = f"{args.arch}_s{args.seed}{RECIPES[args.recipe]['suffix']}"
    pth = os.path.join("models", f"ecg_fp32_{name}.pth")
    if not os.path.exists(pth):
        get_fp32(args.arch, args.seed, args.recipe)                  # from the Keras weights, checked against Keras
    model = FloatECG(args.arch).eval()
    model.load_state_dict(torch.load(pth, map_location="cpu"))
    spec = har_espdl.fold_conv1d(model)
    f = lambda x: (x.astype(np.float32) / 127).transpose(0, 2, 1).copy()            # N x L x C int8 -> N x C x L
    (xtr, _), (xv, yv), (xt, yt) = (load(s, rr=True) for s in ("train", "validation", "test"))
    pick = np.sort(np.random.default_rng(0).choice(len(xv), min(args.windows, len(xv)), replace=False))
    xc, yc = xv[pick], yv[pick]                                                     # = ecg_export.py / ecg_tflite.py
    calib = f(xtr[np.random.default_rng(0).choice(len(xtr), 1000, replace=False)])
    target = fe.PPQ_TARGET[args.board or "s3"]
    out_dir = os.path.abspath(os.path.join("runs", "espdl", f"{name}_{target}"))
    sim = har_espdl.quantize_conv1d(args.ppq_python, spec, calib, dict(val=f(xv), test=f(xt), chip=f(xc)), out_dir,
                                    target, f"ecg_{args.arch}")
    with torch.no_grad():
        check = np.abs(har_espdl.spec_forward(spec, f(xv[:200])) - model(torch.as_tensor(f(xv[:200]))).numpy()).max()
    assert check < 1e-3, f"the folded network differs from the FP32 one ({check})"
    espdl_path = os.path.join(out_dir, f"ecg_{args.arch}.espdl")
    fp = lambda x: har_espdl.spec_forward(spec, f(x)).argmax(1)
    pc = dict(arch=args.arch, seed=args.seed, recipe=args.recipe, target=target, esp_ppq=fe.ESP_PPQ, esp_dl=fe.ESP_DL,
              fp32_model=pth, fp32_sha256=hashlib.sha256(open(pth, "rb").read()).hexdigest(),
              calibration="1000 training beats (numpy seed 0), default esp-ppq setting",
              model_bytes=os.path.getsize(espdl_path), exp_in=int(sim["exp_in"]), exp_out=int(sim["exp_out"]),
              validation=scores(yv, sim["out_val"].argmax(1)), test=scores(yt, sim["out_test"].argmax(1)),
              chip_windows=scores(yc, sim["out_chip"].argmax(1)),
              fp32_validation=scores(yv, fp(xv)), fp32_test=scores(yt, fp(xt)))
    print(f"[*] ESP-DL INT8 {name} ({target}, PC simulation): validation balanced {pc['validation']['balanced']:.2f} %, "
          f"test balanced {pc['test']['balanced']:.2f} %, F1 {pc['test']['f1']:.2f} % (FP32 test balanced "
          f"{pc['fp32_test']['balanced']:.2f} %); model {pc['model_bytes'] / 1024:.1f} KB")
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
    har_espdl.measure(args, fe, pc, sim, espdl_path, len(CLASSES),
                      os.path.join("runs", "espdl", f"fw_{args.board}_{name}"), yc, lambda p, y: scores(y, p),
                      results_file("results", f"espdl_{args.board}_{name}_{args.weights}.json", args.board))


if __name__ == "__main__":
    main()
