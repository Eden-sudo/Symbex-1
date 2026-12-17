"""
ecg_tflite.py -- the INT8 reference of the ecg_mitbih benchmark: the SAME architectures (ecg_data.ARCHS) in INT8 with
TensorFlow Lite, the way anyone deploys a network on a microcontroller.

    python ecg_tflite.py --arch m --seed 42                 # train (once) + INT8 + scores on the PC
    python ecg_tflite.py --all                              # every architecture x seeds 42, 43, 44
    python ecg_tflite.py --arch m --augment --seed 42       # with ecg_data.augment every epoch (= ecg_train.py)
    python ecg_tflite.py --arch m --cv                      # patient-wise cross-validation inside DS1 (no test)
    python ecg_tflite.py --arch m --rr --seed 42            # + the RR-interval input channels (= ecg_train.py --rr)
    python ecg_tflite.py --arch m --rr --cv --weight-power 0.5 --select f1   # = ecg_train.py: softer weights, F1
    python ecg_tflite.py --arch m --seed 42 --board esp32 --port /dev/ttyUSB0          # ... and TFLite Micro on a board
    python ecg_tflite.py --arch m --seed 42 --board s3 --port /dev/ttyACM0 --usb
    python ecg_tflite.py --arch m --seed 42 --board pico2_arm --port /dev/ttyACM1      # Pico 2 M33 (CMSIS-NN)
    python ecg_tflite.py --arch m --seed 42 --board pico2_riscv --port /dev/ttyACM1    # Pico 2 Hazard3 (reference)
    python ecg_tflite.py --arch m --rr --seed 42 --float --board esp32 --port /dev/ttyUSB0   # the FP32 rung

Run from benchmarks/conv1d/ecg_mitbih/ with the benchmark environment (env_bench: TensorFlow), after ecg_data.py. The
network is the float version of the binary one, written directly in Keras: every conv (no padding, stride 1, no bias)
+ BatchNorm + ReLU, max pool where the architecture pools, then one dense layer to the 4 classes. The same recipe as
ecg_train.py: the same records, input x / 127, Adam with --lr and cosine decay, --epochs epochs, batches of 128,
cross-entropy weighted by ecg_data.class_weights, no augmentation unless --augment (a new ecg_data.augment draw every
epoch, numpy seed = the seed), the checkpoint of the best validation BALANCED accuracy; the test records are scored
once. --fold k / --cv: the folds of ecg_train.py (validation = fold k, the test set NOT scored), the pooled
out-of-fold INT8 scores in results/pc/cv/cv_<arch>_s<seed>[_aug].json. Then full-integer post-training quantization (500 representative training
beats) and the TFLite interpreter on the validation and test beats (inputs quantized as on the chip, uint8 = int8 + 128).
board: TensorFlow Lite Micro with the firmware of har_ultracompact/har_tflite.py (ESP-NN on the ESP32 / S3, CMSIS-NN on
the Pico 2 M33, reference kernels on Hazard3) on the same --windows validation beats ecg_export.py gives the SYMBEX
chip test (drawn with numpy seed 0): latency, arena, and the same class as the PC interpreter, beat by beat.
Results: models/ecg_int8_<arch>_s<seed>.tflite (+ .weights.h5), results/pc/tflite_pc_<arch>_s<seed>.json,
results/<board>/tflite_<board>_<arch>_s<seed>[_ram].json. --weight-power / --select: the recipe options of ecg_train.py
(class weights ** p, checkpoint on macro F1), in the names as _wp<p> / _self1.
--float: the FP32 rung of the precision ladder: the same trained Keras weights converted with no quantization
(float32 weights, input x / 127), scored on the PC and run with TensorFlow Lite Micro's float kernels on the board;
files get _fp32 (models/ecg_fp32_<name>.tflite, results/pc/tflite_pc_<name>_fp32.json,
tflite_<board>_<name>_fp32[_ram].json), never overwriting the INT8 ones.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(HERE, "..", "har_ultracompact"))
from ecg_data import (ARCHS, CLASSES, CV_FOLDS, RR_CHANNELS, WINDOW, augment, class_weights, load,  # noqa: E402
                      recipe_tag, scores)
from har_tflite import chip_provenance, measure_board, predict_tflite                                         # noqa: E402
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tools"))
from compiler_core.results_layout import find_result, results_file, write_json   # noqa: E402  results/<chip>/

SEEDS = (42, 43, 44)


def build(arch, tf, batch=None, rr=False):
    L = tf.keras.layers
    x_in = L.Input((WINDOW, 1 + (RR_CHANNELS if rr else 0)), batch_size=batch)
    x = x_in
    for layer in ARCHS[arch]:
        if layer[0] == "conv":
            x = L.ReLU()(L.BatchNormalization()(L.Conv1D(layer[1], layer[2], use_bias=False)(x)))
        else:
            x = L.MaxPooling1D(layer[1])(x)
    return tf.keras.Model(x_in, L.Dense(len(CLASSES))(L.Flatten()(x)))


def u8(x):
    return (x.astype(np.int16) + 128).astype(np.uint8).reshape(len(x), -1)


def train_convert(arch, seed, epochs, lr, path, tf, aug=False, fold=None, rr=False, wp=1.0, select="balanced"):
    (xtr, ytr), (xva, yva) = load("train", fold, rr), load("validation", fold, rr)
    f = lambda x: (x.astype(np.float32) / 127)
    tf.keras.utils.set_random_seed(seed)
    model = build(arch, tf, rr=rr)
    steps = -(-len(xtr) // 128)
    model.compile(optimizer=tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(lr, steps * epochs)),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    xva_f = f(xva)

    class Best(tf.keras.callbacks.Callback):                         # the checkpoint of the best validation epoch
        best, epoch, weights = -1.0, 0, None

        def on_epoch_end(self, ep, logs=None):
            va = scores(yva, self.model.predict(xva_f, batch_size=4096, verbose=0).argmax(1))[select]
            if va > Best.best:
                Best.best, Best.epoch, Best.weights = va, ep + 1, self.model.get_weights()
            if (ep + 1) % 10 == 0:
                print(f"    {arch}_s{seed} | epoch {ep + 1:3d}/{epochs} | validation {select} {va:5.1f}% "
                      f"(best {Best.best:5.1f}% at {Best.epoch})", flush=True)

    print(f"[*] training the float {arch} network in Keras ({epochs} epochs, seed {seed}) ...")
    w = class_weights(ytr, wp)
    if aug:                                                          # a new draw every epoch, one epoch per fit
        rng = np.random.default_rng(seed)
        for ep in range(epochs):
            model.fit(f(augment(xtr, rng)), ytr, batch_size=128, epochs=ep + 1, initial_epoch=ep,
                      class_weight=dict(enumerate(w)), callbacks=[Best()], shuffle=True, verbose=0)
    else:
        model.fit(f(xtr), ytr, batch_size=128, epochs=epochs, class_weight=dict(enumerate(w)), callbacks=[Best()],
                  shuffle=True, verbose=0)
    model.set_weights(Best.weights)
    model.save_weights(path.replace(".tflite", ".weights.h5"))      # to convert again without training
    convert(arch, model.get_weights(), path, tf, fold, rr)
    return dict(best_epoch=Best.epoch, **{f"validation_float_{select}": Best.best})


def convert(arch, weights, path, tf, fold=None, rr=False):
    """full-integer INT8, batch fixed to 1 (as on the chip: no dynamic-shape ops around Flatten)"""
    (xtr, _) = load("train", fold, rr)
    model = build(arch, tf, batch=1, rr=rr)
    model.set_weights(weights)
    rep = (xtr[np.random.default_rng(0).choice(len(xtr), 500, replace=False)].astype(np.float32) / 127)
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: ([r[None]] for r in rep)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    open(path, "wb").write(conv.convert())


def run_name(arch, seed, aug=False, fold=None, rr=False, wp=1.0, select="balanced"):
    return (f"{arch}_s{seed}" + ("_aug" if aug else "") + ("_rr" if rr else "") + recipe_tag(wp, select)
            + ("" if fold is None else f"_f{fold}"))


def run_pc(arch, seed, epochs, lr, tf, aug=False, fold=None, rr=False, wp=1.0, select="balanced"):
    name = run_name(arch, seed, aug, fold, rr, wp, select)
    path = os.path.join("models", f"ecg_int8_{name}.tflite")
    if fold is None:
        old, out = find_result("results", f"tflite_pc_{name}.json"), results_file("results", f"tflite_pc_{name}.json")
    else:                                                            # one fold: results/pc/cv/ (earlier: results/tflite/cv/)
        out = results_file("results", f"tflite_pc_{name}.json", os.path.join("pc", "cv"))
        old = next((p for p in (out, os.path.join("results", "tflite", "cv", f"tflite_pc_{name}.json"))
                    if os.path.exists(p)), out)
    info = json.load(open(old)) if os.path.exists(old) else {}
    if os.path.exists(path) and (info.get("epochs", epochs) != epochs or info.get("lr", lr) != lr):
        print(f"    {name}: the saved model was trained with {info.get('epochs')} epochs, lr {info.get('lr', lr)} "
              f"-> training again with {epochs} epochs, lr {lr}")
        os.remove(path)                                              # a model trained with other epochs / lr is stale
    if not os.path.exists(path):
        info = train_convert(arch, seed, epochs, lr, path, tf, aug, fold, rr, wp, select)
    tflite = open(path, "rb").read()
    res = dict(arch=arch, seed=seed, epochs=epochs, lr=lr, augment=aug, fold=fold, rr=rr, weight_power=wp, select=select,
               model=path, kb=len(tflite) / 1024,
               best_epoch=info.get("best_epoch"), validation_float_balanced=info.get("validation_float_balanced"))
    if select != "balanced":
        res[f"validation_float_{select}"] = info.get(f"validation_float_{select}")
    for split in ("validation",) if fold is not None else ("validation", "test"):    # folds never see the test set
        x, y = load(split, fold, rr)
        pred, ops = predict_tflite(tflite, u8(x))
        res[split] = scores(y, pred)
        if fold is not None:
            res["validation_pred"] = pred.tolist()
    res["ops"] = ops
    write_json(out, res)                                             # atomic: boards measured in parallel
    v = res["validation"]
    t = (f"test balanced {res['test']['balanced']:.2f}%, accuracy {res['test']['accuracy']:.2f}%, sensitivity "
         f"{res['test']['sensitivity']}" if "test" in res else f"(fold {fold}) sensitivity {v['sensitivity']}")
    print(f"    {name}: INT8 {res['kb']:.1f} KB | validation balanced {v['balanced']:.2f}% (float "
          f"{res['validation_float_balanced']}) | {t}  (best epoch {res['best_epoch']}) -> {out}", flush=True)
    return tflite, res


def cross_validate(args, tf):
    """every fold (a fold already done is read back), then the pooled out-of-fold INT8 and float scores"""
    folds = range(CV_FOLDS) if args.fold is None else [args.fold]
    rows = [run_pc(args.arch, args.seed, args.epochs, args.lr, tf, args.augment, k, args.rr, args.weight_power,
                   args.select)[1] for k in folds]
    if args.fold is not None:
        return
    pooled = scores(np.concatenate([load("validation", k)[1] for k in folds]),
                    np.concatenate([np.array(r["validation_pred"]) for r in rows]))
    name = run_name(args.arch, args.seed, args.augment, rr=args.rr, wp=args.weight_power, select=args.select)
    out = results_file("results", f"cv_{name}.json", os.path.join("pc", "cv"))
    write_json(out, dict(name=name, arch=args.arch, seed=args.seed, epochs=args.epochs, augment=args.augment, rr=args.rr,
                   weight_power=args.weight_power, select=args.select,
                   folds=list(folds), fold_balanced=[r["validation"]["balanced"] for r in rows],
                   fold_f1=[scores(load("validation", k)[1], np.array(r["validation_pred"]))["f1"]
                            for k, r in zip(folds, rows)],
                   fold_float_balanced=[r["validation_float_balanced"] for r in rows], pooled=pooled))
    print(f"[*] CV INT8 {name}: pooled out-of-fold balanced {pooled['balanced']:.1f}% F1 {pooled['f1']:.1f}%, folds "
          f"{' / '.join('%.1f' % r['validation']['balanced'] for r in rows)} -> {out}")


def run_pc_fp32(arch, seed, tf, aug=False, rr=False, wp=1.0, select="balanced"):
    """the FP32 rung: the trained Keras weights (models/ecg_int8_<name>.weights.h5) as a float32 .tflite, scored
    with the interpreter on the PC; results/pc/tflite_pc_<name>_fp32.json"""
    name = run_name(arch, seed, aug, rr=rr, wp=wp, select=select)
    h5 = os.path.join("models", f"ecg_int8_{name}.weights.h5")
    if not os.path.exists(h5):
        sys.exit(f"[X] {h5} missing: train the INT8 model first (without --float)")
    path = os.path.join("models", f"ecg_fp32_{name}.tflite")
    if not os.path.exists(path):
        model = build(arch, tf, batch=1, rr=rr)
        model.load_weights(h5)
        open(path, "wb").write(tf.lite.TFLiteConverter.from_keras_model(model).convert())
    tflite = open(path, "rb").read()
    res = dict(arch=arch, seed=seed, augment=aug, rr=rr, weight_power=wp, select=select, precision="fp32",
               model=path, weights_h5=h5, kb=len(tflite) / 1024)
    for split in ("validation", "test"):
        x, y = load(split, rr=rr)
        pred, ops = predict_tflite(tflite, u8(x))
        res[split] = scores(y, pred)
    res["ops"] = ops
    out = write_json(results_file("results", f"tflite_pc_{name}_fp32.json"), res)
    print(f"    {name}: FP32 {res['kb']:.1f} KB | validation balanced {res['validation']['balanced']:.2f}% | test "
          f"balanced {res['test']['balanced']:.2f}%, F1 {res['test']['f1']:.2f}% -> {out}", flush=True)
    return tflite, res


def run_board(args, tflite, ops):
    name = run_name(args.arch, args.seed, args.augment, rr=args.rr, wp=args.weight_power, select=args.select)
    name += "_fp32" if args.fp32 else ""
    x, _ = load("validation", rr=args.rr)
    n = min(args.windows, len(x))
    x_u8 = u8(x[np.sort(np.random.default_rng(0).choice(len(x), n, replace=False))])   # = ecg_export.py
    pc_pred, _ = predict_tflite(tflite, x_u8)
    ram = ("_ram" if args.weights == "ram" else "") + (f"_{args.tag}" if args.tag else "")
    out = find_result("results", f"tflite_{args.board}_{name}{ram}.json")   # new layout, or an older copy
    if os.path.exists(out):
        sys.exit(f"[X] {out} exists: results are never overwritten (pass a new --tag)")
    project = os.path.join("runs", "tflite", f"tflm_{args.board}_{name}{ram}")
    chip, times, arena = measure_board(args, tflite, ops, x_u8, len(CLASSES), project)
    equal = 100 * float((chip == pc_pred).mean())
    print(f"\n    {name} {'FP32' if args.fp32 else 'INT8'}, TensorFlow Lite Micro on {args.board} ({n} validation beats, model in {args.weights})")
    print(f"    same class as the PC interpreter : {equal:.2f}%" + ("" if equal == 100 else "  [X]"))
    print(f"    latency                          : median {np.median(times) / 1000:.3f} ms | min {times.min() / 1000:.3f} ms")
    print(f"    flash (model) / RAM (arena)      : {len(tflite) / 1024:.1f} KB / {arena / 1024:.1f} KB")
    out = write_json(results_file("results", f"tflite_{args.board}_{name}{ram}.json"),
                     dict(arch=args.arch, seed=args.seed, board=args.board, weights=args.weights, windows=n,
                          equal_to_pc=equal, median_ms=float(np.median(times)) / 1000, min_ms=float(times.min()) / 1000,
                          model_kb=len(tflite) / 1024, arena_kb=arena / 1024,
                          precision="fp32" if args.fp32 else "int8", provenance=chip_provenance(project)))
    print(f"    -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=sorted(ARCHS), default="m")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--all", action="store_true", help="every architecture x seeds 42, 43, 44 (PC only)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--board", choices=["esp32", "s3", "pico2_arm", "pico2_riscv"])
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--usb", action="store_true", help="the ESP32-S3's native USB port (/dev/ttyACM0)")
    ap.add_argument("--weights", choices=["flash", "ram"], default="flash",
                    help="where the model lives on the board: flash (default) or RAM (the whole .tflite copied at boot)")
    ap.add_argument("--windows", type=int, default=1000, help="validation beats sent to the board")
    ap.add_argument("--arena-kb", type=int, default=64, help="TFLite Micro arena (default 64 KB)")
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--augment", action="store_true", help="a new ecg_data.augment draw of the training beats every epoch")
    ap.add_argument("--cv", action="store_true", help="patient-wise cross-validation inside DS1 (every fold, no test)")
    ap.add_argument("--fold", type=int, choices=range(CV_FOLDS), help="with --cv: only this fold")
    ap.add_argument("--rr", action="store_true", help="+ the RR-interval channels (ecg_data.rr_channels) as input")
    ap.add_argument("--weight-power", type=float, default=1.0,
                    help="class weights = inverse frequency ** this (1 default, 0.5 square root, 0 none)")
    ap.add_argument("--select", choices=["balanced", "f1"], default="balanced",
                    help="validation metric of the checkpoint: balanced accuracy (default) or macro F1")
    ap.add_argument("--gpu-memory", type=int, help="MB of GPU memory for this process (default: grow as needed); "
                    "a cap lets several trainings share the GPU")
    ap.add_argument("--tag", default="",
                    help="suffix of the chip result (tflite_<board>_<name>[_ram]_<tag>.json, its own firmware folder): "
                         "a re-measurement next to the old file; an existing result is never overwritten")
    ap.add_argument("--float", dest="fp32", action="store_true",
                    help="the FP32 rung: the Keras weights with no quantization, TFLite Micro's float kernels; "
                         "results get _fp32, never overwrite INT8")
    args = ap.parse_args()
    os.chdir(HERE)
    os.makedirs("models", exist_ok=True)
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):                 # share the GPU with other trainings
        if args.gpu_memory:
            tf.config.set_logical_device_configuration(g, [tf.config.LogicalDeviceConfiguration(args.gpu_memory)])
        else:
            tf.config.experimental.set_memory_growth(g, True)
    if args.cv:
        return cross_validate(args, tf)
    jobs = [(a, s) for a in ARCHS for s in SEEDS] if args.all else [(args.arch, args.seed)]
    if args.fp32 and not args.all:                                   # the trained weights only: no INT8 run
        rows = [run_pc_fp32(args.arch, args.seed, tf, args.augment, args.rr, args.weight_power, args.select)]
    else:
        rows = [run_pc(a, s, args.epochs, args.lr, tf, args.augment, rr=args.rr, wp=args.weight_power,
                       select=args.select) for a, s in jobs]
    if args.board and not args.all:
        run_board(args, rows[0][0], rows[0][1]["ops"])
    rows = [r for _, r in rows]
    if args.all:
        print(f"\n    INT8 (TFLite), mean +- std over seeds {SEEDS}")
        for a in ARCHS:
            r = [x for x in rows if x["arch"] == a]
            vb, tb = [x["validation"]["balanced"] for x in r], [x["test"]["balanced"] for x in r]
            sd = lambda v: np.std(v, ddof=1) if len(v) > 1 else 0.0   # sample sd (n - 1), as every README
            print(f"    {a:<4} validation balanced {np.mean(vb):5.1f} +- {sd(vb):.1f} %   "
                  f"test balanced {np.mean(tb):5.1f} +- {sd(tb):.1f} %")


if __name__ == "__main__":
    main()
