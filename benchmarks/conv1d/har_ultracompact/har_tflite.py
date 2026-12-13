"""
har_tflite.py -- the INT8 reference of the har_ultracompact benchmark: the SAME architectures of Table 1 (model.py),
in INT8 with TensorFlow Lite, the way anyone deploys a network on a microcontroller.

    python har_tflite.py --arch max --seed 42                                # train (once) + INT8 + accuracy on the PC
    python har_tflite.py --all                                               # 4 architectures x seeds 42, 43, 44
    python har_tflite.py --arch max_w2 --seed 42 --no-test                   # a wider network (capacity study), screening
    python har_tflite.py --arch max --seed 42 --augment --no-test            # with augmentation (README section 10)
    python har_tflite.py --arch max --seed 42 --board esp32 --port /dev/ttyUSB0          # ... and TFLite Micro on the board
    python har_tflite.py --arch max --seed 42 --board s3 --port /dev/ttyACM0 --usb
    python har_tflite.py --arch max --seed 42 --board pico2_arm --port /dev/ttyACM1      # Pico 2 M33 (CMSIS-NN)
    python har_tflite.py --arch max --seed 42 --board pico2_riscv --port /dev/ttyACM1    # Pico 2 Hazard3 (reference)
    python har_tflite.py --arch max --seed 42 --float --board esp32 --port /dev/ttyUSB0  # the FP32 rung (float kernels)

Run from benchmarks/conv1d/har_ultracompact/ with the benchmark environment (env_bench: TensorFlow), after
har_data.py. The network is the float version of model.BinaryHAR, written directly in Keras: every conv (no padding,
stride 1, no bias) + BatchNorm + ReLU, max pool 4 where the architecture pools, then one dense layer to the 17 classes.
The same recipe as har_train.py: the same subject split, input x / 127, Adam with --lr and cosine decay, --epochs
epochs, batches of 128, cross-entropy, no augmentation, the checkpoint of the best VALIDATION epoch; the test subjects
are scored once. Then:
    INT8    full-integer post-training quantization (TFLiteConverter, 500 representative training windows)
    PC      the TFLite interpreter on the validation and test windows (inputs quantized as on the chip)
    board   TensorFlow Lite Micro (the firmware of mlp_fashion/fashion_tflite.py: esp-tflite-micro with ESP-NN on the
            ESP32 / S3; on the Pico 2 TFLite Micro at a pinned commit, CMSIS-NN on the M33, reference kernels on
            Hazard3) on the first
            --windows validation windows: latency, arena, and the same class as the PC interpreter, window by window
            (the same windows chip_test.py sends to the SYMBEX network)
--augment: every epoch, each training window gets a random rotation (+-20 degrees) and amplitude (0.8-1.2), rounded to
int8 (har_data.augment, the same as har_train.py --augment); files named <arch>_aug_s<seed>.
Results: models/har_int8_<arch>_s<seed>.tflite (+ .weights.h5, the float Keras weights), results/pc/tflite_pc_<arch>_s<seed>.json,
results/<board>/tflite_<board>_<arch>_s<seed>[_ram].json.
--float: the FP32 rung of the precision ladder: the same Keras weights converted with no quantization (float32
weights, input x / 127 and output), scored on the PC (validation and test) and run with TensorFlow Lite Micro's float
kernels on the board; files get _fp32 (models/har_fp32_<arch>_s<seed>.tflite, results/pc/tflite_pc_<arch>_s<seed>_fp32
.json, tflite_<board>_<arch>_s<seed>_fp32[_ram].json), never overwriting the INT8 ones.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(HERE, "..", "..", "mlp", "mlp_fashion"))
from har_data import augment, canonical_arch, load                                                                  # noqa: E402
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tools"))
from compiler_core.results_layout import find_result, results_file, write_json   # noqa: E402  results/<chip>/

ARCHS = {                                  # the same as model.ARCHS (kept here: model.py imports torch)
    "min":    [("conv", 4, 7), ("conv", 4, 7), ("pool", 4), ("conv", 4, 7), ("pool", 4)],
    "max10":  [("conv", 8, 15), ("conv", 32, 7), ("pool", 4), ("conv", 32, 7), ("pool", 4)],
    "max5":   [("conv", 32, 7), ("conv", 32, 15), ("pool", 4), ("conv", 32, 15), ("pool", 4)],
    "max":    [("conv", 32, 15), ("conv", 32, 15), ("pool", 4), ("conv", 32, 15), ("pool", 4)],
}
TABLE1 = ("min", "max10", "max5", "max")   # --all trains these; the wider ones below are trained on request
# wider versions (the capacity study, README section 5): every conv's channels x 1.5 / x 2, kernels and pools unchanged
ARCHS.update({f"{a}_w{tag}": [(l[0], round(l[1] * w), l[2]) if l[0] == "conv" else l for l in ARCHS[a]]
              for a in ("min", "max") for tag, w in (("15", 1.5), ("2", 2.0))})
LENGTH, AXES, CLASSES = 151, 3, 17
SEEDS = (42, 43, 44)
# TFLite builtin op -> TFLite Micro resolver call (the ops a converted Keras Conv1D network uses)
TFLM_OPS = {"CONV_2D": "AddConv2D", "MAX_POOL_2D": "AddMaxPool2D", "RESHAPE": "AddReshape",
            "EXPAND_DIMS": "AddExpandDims", "SQUEEZE": "AddSqueeze", "FULLY_CONNECTED": "AddFullyConnected",
            "RELU": "AddRelu", "QUANTIZE": "AddQuantize", "DEQUANTIZE": "AddDequantize", "SOFTMAX": "AddSoftmax"}


def build(arch, tf, batch=None):
    L = tf.keras.layers
    x_in = L.Input((LENGTH, AXES), batch_size=batch)
    x = x_in
    for layer in ARCHS[arch]:
        if layer[0] == "conv":
            x = L.ReLU()(L.BatchNormalization()(L.Conv1D(layer[1], layer[2], use_bias=False)(x)))
        else:
            x = L.MaxPooling1D(layer[1])(x)
    return tf.keras.Model(x_in, L.Dense(CLASSES)(L.Flatten()(x)))


def input_table(scale, zero_point):
    """uint8 sent to the chip (int8 + 128) -> the INT8 input tensor: q = round(((p - 128) / 127) / scale) + zero"""
    p = np.arange(256, dtype=np.float32)
    return np.clip(np.round((p - 128) / 127 / scale) + zero_point, -128, 127).astype(np.int8)


def predict_tflite(tflite, x_u8):
    """the classes of the INT8 interpreter (inputs quantized with the chip's table)"""
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        from tensorflow.lite.python.interpreter import Interpreter
    try:                                                              # the plain kernels, no XNNPACK delegate
        from ai_edge_litert.interpreter import OpResolverType
    except ImportError:
        from tensorflow.lite.python.interpreter import OpResolverType
    it = Interpreter(model_content=tflite, num_threads=1,
                     experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    if inp["dtype"] == np.float32:                                   # the FP32 model (--float): x / 127, as FLOAT_IO
        table = (np.arange(256, dtype=np.float32) - 128) / np.float32(127)
    else:
        table = input_table(*inp["quantization"])
    pred = []
    for x in x_u8:
        it.set_tensor(inp["index"], table[x].reshape(inp["shape"]))
        it.invoke()
        pred.append(int(np.argmax(it.get_tensor(out["index"])[0])))
    ops = sorted({d["op_name"] for d in it._get_ops_details()})
    return np.array(pred), ops


def train_convert(arch, seed, epochs, lr, path, tf, aug=False):
    (xtr, ytr), (xva, yva) = load("train"), load("validation")
    f = lambda x: (x.astype(np.float32) / 127)
    tf.keras.utils.set_random_seed(seed)
    model = build(arch, tf)
    steps = -(-len(xtr) // 128)
    model.compile(optimizer=tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(lr, steps * epochs)),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])

    class Best(tf.keras.callbacks.Callback):                         # the checkpoint of the best validation epoch
        best, epoch, weights = -1.0, 0, None

        def on_epoch_end(self, ep, logs=None):
            va = logs["val_accuracy"]
            if va > self.best:
                Best.best, Best.epoch, Best.weights = va, ep + 1, self.model.get_weights()

    print(f"[*] training the float {arch} network in Keras ({epochs} epochs, seed {seed}"
          + (", augmentation" if aug else "") + ") ...")
    if aug:                                                          # new random rotations / amplitudes every epoch
        rng = np.random.default_rng(seed)
        for ep in range(epochs):
            model.fit(f(augment(xtr, rng)), ytr, batch_size=128, epochs=ep + 1, initial_epoch=ep,
                      validation_data=(f(xva), yva), callbacks=[Best()], shuffle=True, verbose=2)
    else:
        model.fit(f(xtr), ytr, batch_size=128, epochs=epochs, validation_data=(f(xva), yva), callbacks=[Best()],
                  shuffle=True, verbose=2)
    model.set_weights(Best.weights)
    model.save_weights(path.replace(".tflite", ".weights.h5"))      # to convert again without training
    convert(arch, model.get_weights(), path, tf)
    return dict(best_epoch=Best.epoch, validation_float=100 * Best.best)


def convert(arch, weights, path, tf):
    """full-integer INT8, batch fixed to 1 (as on the chip: no dynamic-shape ops around Flatten)"""
    (xtr, _) = load("train")
    model = build(arch, tf, batch=1)
    model.set_weights(weights)
    rep = (xtr[np.random.default_rng(0).choice(len(xtr), 500, replace=False)].astype(np.float32) / 127)
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: ([r[None]] for r in rep)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    open(path, "wb").write(conv.convert())


def run_pc(arch, seed, epochs, lr, tf, test=True, aug=False):
    name = f"{arch}{'_aug' if aug else ''}_s{seed}"
    path = os.path.join("models", f"har_int8_{name}.tflite")
    old = find_result("results", f"tflite_pc_{name}.json")           # an earlier run's best epoch and float accuracy
    info = json.load(open(old)) if os.path.exists(old) else {}
    out = results_file("results", f"tflite_pc_{name}.json")
    if not os.path.exists(path):
        info = train_convert(arch, seed, epochs, lr, path, tf, aug)
    tflite = open(path, "rb").read()
    res = dict(arch=arch, seed=seed, epochs=epochs, **(dict(augment=True) if aug else {}), model=path, kb=len(tflite) / 1024,
               best_epoch=info.get("best_epoch"), validation_float=info.get("validation_float"))
    res["test"] = info.get("test")                                   # test=False: not scored (kept if it already was)
    for split in ("validation", "test") if test else ("validation",):
        x, y = load(split)
        pred, ops = predict_tflite(tflite, (x.astype(np.int16) + 128).astype(np.uint8).reshape(len(x), -1))
        res[split] = 100 * float((pred == y).mean())
    res["ops"] = ops
    write_json(out, res)                                             # atomic: boards measured in parallel
    print(f"    {name}: INT8 {res['kb']:.1f} KB | validation {res['validation']:.2f}% | "
          + (f"test {res['test']:.2f}%" if test else "test not scored")
          + f"  (best epoch {res['best_epoch']}) -> {out}")
    return tflite, res


def run_pc_fp32(arch, seed, tf, test=True):
    """the FP32 rung: the trained Keras weights (models/har_int8_<arch>_s<seed>.weights.h5) as a float32 .tflite,
    scored with the interpreter on the PC; results/pc/tflite_pc_<arch>_s<seed>_fp32.json"""
    name = f"{arch}_s{seed}"
    h5 = os.path.join("models", f"har_int8_{name}.weights.h5")
    if not os.path.exists(h5):
        sys.exit(f"[X] {h5} missing: train the INT8 model first (without --float)")
    path = os.path.join("models", f"har_fp32_{name}.tflite")
    if not os.path.exists(path):
        model = build(arch, tf, batch=1)
        model.load_weights(h5)
        open(path, "wb").write(tf.lite.TFLiteConverter.from_keras_model(model).convert())
    tflite = open(path, "rb").read()
    res = dict(arch=arch, seed=seed, precision="fp32", model=path, weights_h5=h5, kb=len(tflite) / 1024)
    for split in ("validation", "test") if test else ("validation",):
        x, y = load(split)
        pred, ops = predict_tflite(tflite, (x.astype(np.int16) + 128).astype(np.uint8).reshape(len(x), -1))
        res[split] = 100 * float((pred == y).mean())
    res["ops"] = ops
    out = write_json(results_file("results", f"tflite_pc_{name}_fp32.json"), res)
    print(f"    {name}: FP32 {res['kb']:.1f} KB | validation {res['validation']:.2f}% | "
          + (f"test {res['test']:.2f}%" if test else "test not scored") + f" -> {out}")
    return tflite, res


def measure_board(args, tflite, ops, x_u8, classes, project, memory=None):
    """TFLite Micro on args.board (the firmware of mlp_fashion/fashion_tflite.py, its resolver set to `ops` and its
    input table to input_table()): (classes on the chip, times in us, arena bytes). Also used by
    benchmarks/conv1d/ecg_mitbih/ecg_tflite.py."""
    from fashion_tflite import measure_chip, tflm_project
    if not args.no_upload:
        missing = [o for o in ops if o not in TFLM_OPS]
        if missing:
            sys.exit(f"[X] ops without a TFLite Micro resolver call in TFLM_OPS: {missing}")
        fp32 = getattr(args, "fp32", False)
        tflm_project(project, tflite, args.board, args.port, args.baud, args.arena_kb, x_u8.shape[1], classes,
                     args.weights == "ram", args.usb, float_io=fp32)
        main_cc = os.path.join(project, "src", "main.cc")
        src = open(main_cc).read()
        old_ops = ("static tflite::MicroMutableOpResolver<6> ops;\n    ops.AddFullyConnected(); ops.AddReshape(); "
                   "ops.AddQuantize(); ops.AddDequantize(); ops.AddSoftmax(); ops.AddRelu();")
        old_in = "roundf((p / 255.0f) / inp->params.scale)"
        if old_ops not in src or old_in not in src:
            sys.exit("[X] the TFLite Micro firmware of mlp_fashion changed: update the replacements in this script")
        src = src.replace(old_ops, f"static tflite::MicroMutableOpResolver<{len(ops)}> ops;\n    "
                          + " ".join(f"ops.{TFLM_OPS[o]}();" for o in ops))
        src = src.replace(old_in, "roundf(((p - 128) / 127.0f) / inp->params.scale)")   # = input_table()
        if fp32:                                                      # FLOAT_IO: the float input x / 127
            old_f = "x[(i)] / 255.0f)"
            if old_f not in src:
                sys.exit("[X] the FLOAT_IO input of mlp_fashion's firmware changed: update this script")
            src = src.replace(old_f, "(x[(i)] - 128) / 127.0f)")
        open(main_cc, "w").write(src)
    return measure_chip(project, args.board, args.port, args.baud, x_u8, not args.no_upload, args.usb, memory)


def chip_provenance(project):
    """date, commits and the firmware's packages (ESP-NN version on the ESP32s) of a chip result; None if unknown"""
    tools = os.path.join(HERE, "..", "..", "..", "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    try:
        from compiler_core.chip.provenance import platformio_packages, provenance
    except ImportError:
        return None
    return provenance(platform=platformio_packages(project))


def run_board(args, tflite, ops):
    name = f"{args.arch}_s{args.seed}" + ("_fp32" if args.fp32 else "")
    x, _ = load("validation")
    n = min(args.windows, len(x))
    x_u8 = (x[:n].astype(np.int16) + 128).astype(np.uint8).reshape(n, -1)
    pc_pred, _ = predict_tflite(tflite, x_u8)
    suffix = ("_ram" if args.weights == "ram" else "") + (f"_{args.tag}" if args.tag else "")
    out = find_result("results", f"tflite_{args.board}_{name}{suffix}.json")   # new layout, or an older copy
    if os.path.exists(out):
        sys.exit(f"[X] {out} exists: results are never overwritten (pass a new --tag)")
    project = os.path.join("runs", "tflite", f"tflm_{args.board}_{name}{suffix}")
    memory = {}
    chip, times, arena = measure_board(args, tflite, ops, x_u8, CLASSES, project, memory)
    equal = 100 * float((chip == pc_pred).mean())
    print(f"\n    {name} {'FP32' if args.fp32 else 'INT8'}, TensorFlow Lite Micro on {args.board} ({n} validation windows, model in {args.weights})")
    print(f"    same class as the PC interpreter : {equal:.2f}%" + ("" if equal == 100 else "  [X]"))
    print(f"    latency                          : median {np.median(times) / 1000:.3f} ms | min {times.min() / 1000:.3f} ms")
    print(f"    flash (model) / RAM (arena)      : {len(tflite) / 1024:.1f} KB / {arena / 1024:.1f} KB")
    ram = None
    if memory:                    # the whole RAM of the inference, counted as chip_test.py counts SYMBEX's
        ram = dict(arena=arena, objects=memory["objects"], input_bytes=memory["input_bytes"], heap=memory["heap"],
                   stack_used=memory["stack_used"], model_in_ram=len(tflite) if args.weights == "ram" else 0)
        ram["total"] = sum(ram.values())
        print(f"    RAM in total                     : {ram['total'] / 1024:.1f} KB (arena {arena / 1024:.1f}, "
              f"interpreter {memory['objects'] / 1024:.1f}, input {memory['input_bytes'] / 1024:.1f}, heap "
              f"{memory['heap'] / 1024:.1f}, stack {memory['stack_used'] / 1024:.1f} of {memory['stack_reserved'] / 1024:.0f})")
    out = write_json(results_file("results", f"tflite_{args.board}_{name}{suffix}.json"),
                     dict(arch=args.arch, seed=args.seed, board=args.board, weights=args.weights, windows=n,
                          equal_to_pc=equal, median_ms=float(np.median(times)) / 1000, min_ms=float(times.min()) / 1000,
                          model_kb=len(tflite) / 1024, arena_kb=arena / 1024, ram=ram,
                          precision="fp32" if args.fp32 else "int8", provenance=chip_provenance(project)))
    print(f"    -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=sorted(ARCHS), default="max", type=canonical_arch,
                    help="network: min / max10 / max5 / max (or xs / s / m / l), _w15 / _w2 = wider")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--all", action="store_true", help="every architecture x seeds 42, 43, 44 (PC only)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--no-test", action="store_true", help="do not score the test subjects (screening runs)")
    ap.add_argument("--augment", action="store_true",
                    help="random rotation (+-20 degrees) and amplitude (0.8-1.2) of every training window, every epoch")
    ap.add_argument("--board", choices=["esp32", "s3", "pico2_arm", "pico2_riscv"])
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--usb", action="store_true", help="the ESP32-S3's native USB port (/dev/ttyACM0)")
    ap.add_argument("--weights", choices=["flash", "ram"], default="flash",
                    help="where the model lives on the board: flash (default) or RAM (the whole .tflite copied at boot)")
    ap.add_argument("--windows", type=int, default=1000, help="validation windows sent to the board")
    ap.add_argument("--arena-kb", type=int, default=64, help="TFLite Micro arena (default 64 KB)")
    ap.add_argument("--no-upload", action="store_true")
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
        tf.config.experimental.set_memory_growth(g, True)
    if args.all:
        rows = [run_pc(a, s, args.epochs, args.lr, tf, not args.no_test, args.augment)[1] for a in TABLE1 for s in SEEDS]
        split = "validation" if args.no_test else "test"
        print(f"\n    INT8 (TFLite), {split} accuracy, mean +- std over seeds {SEEDS}")
        for a in TABLE1:
            t = [r[split] for r in rows if r["arch"] == a]
            print(f"    {a:<6} {np.mean(t):5.1f} +- {np.std(t, ddof=1):.1f} %   ({', '.join(f'{v:.1f}' for v in t)})")
        return
    if args.fp32:                                                     # the trained weights only: no INT8 run
        tflite, res = run_pc_fp32(args.arch, args.seed, tf, not args.no_test)
    else:
        tflite, res = run_pc(args.arch, args.seed, args.epochs, args.lr, tf, not args.no_test, args.augment)
    if args.board:
        if args.augment:
            sys.exit("[X] --augment with --board: the board runs measure the networks of the README tables")
        run_board(args, tflite, res["ops"])


if __name__ == "__main__":
    main()
