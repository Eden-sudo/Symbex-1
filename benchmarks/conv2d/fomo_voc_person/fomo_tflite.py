"""
fomo_tflite.py -- the INT8 reference of the fomo_voc_person benchmark: the SAME detector, in INT8 with TensorFlow Lite.

    python fomo_tflite.py                                   # train (once) + INT8 + F1 on the PC
    python fomo_tflite.py --board s3 --port /dev/ttyUSB0    # ... and the latency with TFLite Micro on the board
    python fomo_tflite.py --channels 32-64-128 --blocks 1-2-2 --weight 20 --epochs 60
    python fomo_tflite.py --channels 32-32-128 --blocks 1-2-2 --seed 43     # another training seed
    python fomo_tflite.py --model reference/fomo_int8_c32-32-128.tflite --board s3 --port /dev/ttyACM0   # a given model

Run from benchmarks/conv2d/fomo_voc_person/ with the benchmark environment (env_bench: TensorFlow). The network is the float
architecture of model.RealFOMO, written directly in Keras (no conversion between frameworks): stem 3x3 stride 2, blocks
of conv + BatchNorm + ReLU with summed shortcuts (1x1 conv where the shape changes), a 1x1 head with two outputs per
cell. The same recipe as fomo_train.py: VOC person grids, cross-entropy per cell with the person cells weighted, a
horizontal flip of image and grid, Adam + cosine, 1,000 random training images kept out to calibrate the decision
threshold (the same fixed split as fomo_train.py, model.SPLIT_SEED; each model gets its own threshold). Then:
    INT8        full-integer post-training quantization (TFLiteConverter, 500 representative training images)
    F1 (PC)     the TFLite interpreter on the 4,952 VOC 2007 test images, with the INT8 model's own calibrated threshold
    board       TensorFlow Lite Micro (esp-tflite-micro, ESP-NN) on the first --images test images: latency, arena, and
                every one of the 288 int8 outputs equal to the PC (a checksum per image; the PC side runs TFLite's
                REFERENCE kernels, which TFLite Micro matches; until Dec 14, 2026 only the index of the largest output
                was compared). --weights ram copies the model to internal RAM (on the S3 it does not fit next to the
                arena: the board never starts)
Results: models/fomo_int8_<name>.tflite, results/<pc|board>/tflite_<pc|board>_<name>.json. Models trained since
December 14, 2026 also keep their float network (models/fomo_fp32_<name>.weights.h5, the FP32 rung and the starting
model of the low-bit and ESP-DL baselines) and score it the same way: results/pc/fp32_pc_<name>.json. With --model the given .tflite is
measured as it is (no training) and <name> is its file name.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(HERE, "..", "..", "mlp", "mlp_fashion"))
sys.path.insert(2, os.path.join(HERE, "..", "..", "..", "tools"))
from compiler_core.results_layout import results_file, write_json   # noqa: E402  results/<chip>/


def build(channels, blocks, tf, torch_layout=False):
    """the Keras network; torch_layout: the layout of model.RealFOMO (PyTorch), to receive its weights (from_torch):
    3x3 stride-2 convolutions padded 1 on every side (Keras 'same' pads 0 above / left, 1 below / right) and
    PyTorch's BatchNorm epsilon (1e-5; Keras 1e-3)"""
    L = tf.keras.layers
    bn = (lambda: L.BatchNormalization(epsilon=1e-5)) if torch_layout else L.BatchNormalization

    def conv3(c, st, x):
        if torch_layout and st == 2:
            return L.Conv2D(c, 3, 2, "valid", use_bias=False)(L.ZeroPadding2D(1)(x))
        return L.Conv2D(c, 3, st, "same", use_bias=False)(x)

    x_in = L.Input((96, 96, 3))
    x = L.Rescaling(1 / 255.0)(x_in)
    x = L.ReLU()(bn()(conv3(channels[0], 2, x)))
    cin = channels[0]
    for c, s, n in zip(channels, (1, 2, 2), blocks):
        for j in range(n):
            st = s if j == 0 else 1
            y = bn()(conv3(c, st, x))
            sc = x
            if st != 1 or cin != c:
                sc = bn()(L.Conv2D(c, 1, st, "same", use_bias=False)(x))
            x = L.ReLU()(L.Add()([y, sc]))
            cin = c
    return tf.keras.Model(x_in, L.Conv2D(2, 1)(x))                      # logits per cell: 12 x 12 x 2


def from_torch(run, tf, x_check):
    """the FP32 network fomo_train.py --fp32 trained on the GPU (run/model.pth, model.RealFOMO) copied into Keras
    (build(torch_layout=True)), layer by layer in the same order; checked on x_check: the largest difference of the
    logits must stay below 1e-3. Returns (Keras model, channels, blocks, train.json)"""
    import torch
    from model import RealFOMO
    info = json.load(open(os.path.join(run, "train.json")))
    if not info.get("fp32"):
        sys.exit(f"[X] {run} is not an FP32 run of fomo_train.py --fp32")
    ch, bl = tuple(info["channels"]), tuple(info["blocks"])
    net = RealFOMO(ch, bl)
    net.load_state_dict(torch.load(os.path.join(run, "model.pth"), map_location="cpu"))
    net.eval()
    model = build(ch, bl, tf, torch_layout=True)
    convs = [m for m in net.modules() if isinstance(m, torch.nn.Conv2d)]
    bns = [m for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    kconvs = [l for l in model.layers if isinstance(l, tf.keras.layers.Conv2D)]
    kbns = [l for l in model.layers if isinstance(l, tf.keras.layers.BatchNormalization)]
    if len(convs) != len(kconvs) or len(bns) != len(kbns):
        sys.exit(f"[X] layer count differs: PyTorch {len(convs)} conv / {len(bns)} BN, Keras {len(kconvs)} / {len(kbns)}")
    for t, k in zip(convs, kconvs):                     # creation order = Keras' layer order (checked below anyway)
        w = [t.weight.detach().numpy().transpose(2, 3, 1, 0)]
        k.set_weights(w + ([t.bias.detach().numpy()] if t.bias is not None else []))
    for t, k in zip(bns, kbns):
        k.set_weights([t.weight.detach().numpy(), t.bias.detach().numpy(), t.running_mean.numpy(), t.running_var.numpy()])
    with torch.no_grad():
        ref = net(torch.as_tensor(x_check).permute(0, 3, 1, 2)).numpy().transpose(0, 2, 3, 1)
    diff = float(np.abs(model.predict(x_check.astype(np.float32), verbose=0) - ref).max())
    print(f"[*] {run}/model.pth copied into Keras: largest logit difference {diff:.2e} on {len(x_check)} images")
    if diff > 1e-3:
        sys.exit("[X] the Keras copy does not compute the PyTorch network")
    return model, ch, bl, info


def margins_tflite(tflite, x):
    """person - background, per cell, from the INT8 interpreter (inputs quantized as on the chip); the index of the
    largest output and the checksum of ALL outputs (output_checksum: what the chip firmware reports since Dec 14, 2026)"""
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        from tensorflow.lite.python.interpreter import Interpreter
    it = Interpreter(model_content=tflite, num_threads=1)
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    s, z = inp["quantization"]
    table = np.clip(np.round(np.arange(256) / s) + z, -128, 127).astype(inp["dtype"])
    so, zo = out["quantization"]
    m, flat, sums = [], [], []
    for img in x:
        it.set_tensor(inp["index"], table[img][None])
        it.invoke()
        q = it.get_tensor(out["index"])[0]
        flat.append(int(np.argmax(q)))                                  # what the chip reported before Dec 14, 2026
        sums.append(output_checksum(q))                                 # what the chip reports now, image by image
        v = (q.astype(np.float32) - zo) * so
        m.append(v[..., 1] - v[..., 0])
    return np.stack(m), np.array(flat), np.array(sums)


def reference_checksums(tflite, x):
    """output_checksum per image from TFLite's REFERENCE kernels: TFLite Micro on the chip (ESP-NN too) rounds as they
    do, while the default PC interpreter's optimized kernels differ by up to 4 LSB per output on this model (found
    Dec 14, 2026: 33-49 % of the outputs equal; the argmax check hid it). The F1 scores keep the default interpreter."""
    from tensorflow.lite.python.interpreter import Interpreter, OpResolverType
    it = Interpreter(model_content=tflite, num_threads=1, experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    s, z = inp["quantization"]
    table = np.clip(np.round(np.arange(256) / s) + z, -128, 127).astype(inp["dtype"])
    sums = []
    for img in x:
        it.set_tensor(inp["index"], table[img][None])
        it.invoke()
        sums.append(output_checksum(it.get_tensor(out["index"])[0]))
    return np.array(sums)


def output_checksum(q):
    """FNV-1a (31 bits) over every int8 output as a byte, in memory order: equal checksums = every cell's two values
    equal (the C of CHECKSUM_C computes the same on the chip)"""
    h = 2166136261
    for b in np.asarray(q, np.int8).reshape(-1).view(np.uint8):
        h = ((h ^ int(b)) * 16777619) & 0xFFFFFFFF
    return h & 0x7FFFFFFF


ARGMAX_C = """        int c = 0;
        for (int j = 1; j < N_CLASSES; j++) if (OUT_V(j) > OUT_V(c)) c = j;
        int64_t t1 = esp_timer_get_time();
"""
CHECKSUM_C = """        int64_t t1 = esp_timer_get_time();           /* the time ends with Invoke; then the checksum of ALL outputs */
        uint32_t h = 2166136261u;
        for (int j = 0; j < N_CLASSES; j++) h = (h ^ (uint8_t)OUT_V(j)) * 16777619u;
        int c = (int)(h & 0x7FFFFFFFu);
"""


def margins_float(model, x):
    """person - background, per cell, from the float Keras network (raw pixels, as the INT8 model's input)"""
    z = model.predict(x.astype(np.float32), batch_size=256, verbose=0)
    return z[..., 1] - z[..., 0]


def score_fp32(tf, ch, bl, fp32_path, torch_layout, name, seed, xva, cva, ova, xte, cte, ote, split):
    """the FP32 rung: the float network, its threshold calibrated on the validation images as every other model's,
    test F1 -> results/pc/fp32_pc_<name>.json"""
    from fomo_train import calibrate
    from model import f1_score
    model = build(ch, bl, tf, torch_layout)
    model.load_weights(fp32_path)
    th, sva = calibrate(margins_float(model, xva), cva, ova)
    mte = margins_float(model, xte)
    s0, s1 = f1_score(mte > 0, cte, ote), f1_score(mte > th, cte, ote)
    print(f"\n    FOMO FP32 (Keras): validation F1 {sva['f1']:.1f}% | test F1: default {s0['f1']:.1f}% | calibrated "
          f"{s1['f1']:.1f}%")
    write_json(results_file("results", f"fp32_pc_{name}.json"),
               dict(model=fp32_path, seed=seed, **split, threshold=th, f1_validation=sva, f1_default=s0,
                    f1_calibrated=s1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channels", default="32-64-128")
    ap.add_argument("--blocks", default="1-2-2")
    ap.add_argument("--weight", type=float, default=20.0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--val", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42, help="training seed (42: the file names of the first runs)")
    ap.add_argument("--board", choices=["esp32", "s3"])
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--images", type=int, default=100)
    ap.add_argument("--weights", choices=["flash", "ram"], default="flash",
                    help="flash: the .tflite read from flash (the usual deployment); ram: copied to internal RAM at boot")
    ap.add_argument("--arena-kb", type=int, default=230, help="TFLite Micro arena (default 230 KB)")
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--usb", action="store_true", help="the ESP32-S3's native USB port (/dev/ttyACM0)")
    ap.add_argument("--from-torch", metavar="RUN",
                    help="no Keras training: the FP32 network of fomo_train.py --fp32 (RUN/model.pth, trained on the "
                         "GPU) copied into Keras, then INT8 and F1 as usual; <name> = RUN's name without 'fp32_' + '_pt'")
    ap.add_argument("--model", help="measure this .tflite as it is (no training; e.g. reference/fomo_int8_c32-32-128.tflite)")
    args = ap.parse_args()
    cwd = os.getcwd()                                                   # --model is relative to where it is run
    os.chdir(HERE)
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):                    # share the GPU with other trainings
        tf.config.experimental.set_memory_growth(g, True)
    from model import SPLIT_SEED, f1_score, held_out_centers, load, split_indices    # the data, the split and the score
    ch = tuple(int(v) for v in args.channels.split("-"))
    bl = tuple(int(v) for v in args.blocks.split("-"))
    name = f"c{args.channels}_b{args.blocks}_w{args.weight:g}_e{args.epochs}" + ("" if args.seed == 42 else f"_s{args.seed}")
    path = os.path.join("models", f"fomo_int8_{name}.tflite")
    fp32_path = os.path.join("models", f"fomo_fp32_{name}.weights.h5")
    if args.from_torch:
        args.from_torch = os.path.abspath(os.path.join(cwd, args.from_torch))
        name = os.path.basename(os.path.normpath(args.from_torch)).replace("fp32_", "", 1) + "_pt"
        path = os.path.join("models", f"fomo_int8_{name}.tflite")
        fp32_path = os.path.join("models", f"fomo_fp32_{name}.weights.h5")
    if args.model:                                                      # a given model: never trained here
        path = os.path.abspath(os.path.join(cwd, args.model))
        if not os.path.exists(path):
            sys.exit(f"[X] {path} not found")
        name = os.path.splitext(os.path.basename(path))[0]
    os.makedirs("models", exist_ok=True)
    xtr, ytr, ctr, otr = load("train")
    xte, _, cte, ote = load("test")
    nv = args.val                                                       # the same fixed random split as fomo_train.py
    tr, va = split_indices(len(xtr), nv)
    xva = xtr[va]
    cva, ova = held_out_centers(ctr, otr, va)
    split = dict(split_seed=SPLIT_SEED, val=nv)
    split_path = path.replace(".tflite", "_split.json")                 # the split the model was trained without
    if args.model and not os.path.exists(split_path):
        print("[!] no record of the split this model was trained without: its calibrated F1 may choose the threshold "
              "on images it trained on (the latency and the equality to the PC are valid)")
    elif os.path.exists(path) and (json.load(open(split_path)) if os.path.exists(split_path) else None) != split:
        sys.exit(f"[X] {path} was trained with another validation split (or before the fixed one): calibrating it on "
                 f"this split would choose its threshold on images it trained on. Delete it to train it again")

    if args.from_torch and not os.path.exists(path):
        model, ch, bl, info = from_torch(args.from_torch, tf, xva[:64])
        if (info.get("split_seed"), info.get("val")) != (SPLIT_SEED, nv):
            sys.exit(f"[X] {args.from_torch} was trained with another validation split")
        args.seed = info["seed"]
        rep = xtr[np.random.default_rng(0).choice(tr, 500, replace=False)].astype(np.float32)
        conv = tf.lite.TFLiteConverter.from_keras_model(model)
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = lambda: ([r[None]] for r in rep)
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
        open(path, "wb").write(conv.convert())
        json.dump(split, open(split_path, "w"))
        model.save_weights(fp32_path)
    elif args.from_torch:
        info = json.load(open(os.path.join(args.from_torch, "train.json")))
        ch, bl, args.seed = tuple(info["channels"]), tuple(info["blocks"]), info["seed"]
    if not os.path.exists(path):
        tf.keras.utils.set_random_seed(args.seed)
        model = build(ch, bl, tf)
        steps = len(tr) // 128
        opt = tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(5e-3, steps * args.epochs))
        w = tf.constant([1.0, args.weight])

        def loss_fn(y, z):
            ce = tf.keras.losses.sparse_categorical_crossentropy(y, z, from_logits=True)
            return tf.reduce_sum(ce * tf.gather(w, tf.cast(y, tf.int32))) / tf.reduce_sum(tf.gather(w, tf.cast(y, tf.int32)))

        def flip(x, y):
            f = tf.random.uniform(()) < 0.5
            return tf.cond(f, lambda: tf.image.flip_left_right(x), lambda: x), tf.cond(f, lambda: y[:, ::-1], lambda: y)

        ds = (tf.data.Dataset.from_tensor_slices((xtr[tr].astype(np.float32), ytr[tr].astype(np.int32)))
              .shuffle(4096, seed=args.seed).map(flip, num_parallel_calls=tf.data.AUTOTUNE).batch(128, drop_remainder=True)
              .prefetch(tf.data.AUTOTUNE))
        model.compile(optimizer=opt, loss=loss_fn)
        print(f"[*] training the float {args.channels} / {args.blocks} FOMO in Keras ({args.epochs} epochs, person weight "
              f"{args.weight:g}) ...")
        model.fit(ds, epochs=args.epochs, verbose=2)
        rep = xtr[np.random.default_rng(0).choice(tr, 500, replace=False)].astype(np.float32)
        conv = tf.lite.TFLiteConverter.from_keras_model(model)
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = lambda: ([r[None]] for r in rep)
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
        open(path, "wb").write(conv.convert())
        json.dump(split, open(split_path, "w"))
        model.save_weights(fp32_path)                                   # the float network: FP32 rung, low-bit start
    if os.path.exists(fp32_path) and not args.model:
        score_fp32(tf, ch, bl, fp32_path, bool(args.from_torch), name, args.seed, xva, cva, ova, xte, cte, ote, split)
    tflite = open(path, "rb").read()

    from fomo_train import calibrate                                    # the same calibration as the binary model
    mva, _, _ = margins_tflite(tflite, xva)
    th, sva = calibrate(mva, cva, ova)
    mte, flat, sums = margins_tflite(tflite, xte)
    s0, s1 = f1_score(mte > 0, cte, ote), f1_score(mte > th, cte, ote)
    label = name if args.model else f"{args.channels} / {args.blocks}"
    print(f"\n    FOMO INT8 (TFLite), {label}: model {len(tflite) / 1024:.1f} KB")
    print(f"    threshold calibrated on {nv} held-out training images: {th:+.3f}  (validation F1 {sva['f1']:.1f}%)")
    print(f"    test F1: default {s0['f1']:.1f}% | calibrated {s1['f1']:.1f}% (precision {s1['precision']:.1f}%, recall "
          f"{s1['recall']:.1f}%)")
    write_json(results_file("results", f"tflite_pc_{name}.json"),
               dict(model=path, seed=args.seed, split_seed=SPLIT_SEED, val=nv, kb=len(tflite) / 1024, threshold=th,
                    f1_default=s0, f1_calibrated=s1))
    if not args.board:
        return

    from fashion_tflite import BOARDS, ESP_NN, measure_chip, tflm_project
    n = min(args.images, len(xte))
    ram = args.weights == "ram"
    out_name = results_file("results", f"tflite_{args.board}_{name}" + ("_ram" if ram else "") + ".json", args.board)
    if os.path.exists(out_name):
        sys.exit(f"[X] {out_name} exists: results are never overwritten (move it first)")
    project = os.path.join("runs", "tflite", f"tflm_{args.board}_{name}" + ("_ram" if ram else ""))
    if not args.no_upload:
        tflm_project(project, tflite, args.board, args.port, args.baud, args.arena_kb, 96 * 96 * 3, 2 * 12 * 12, ram, args.usb)
        main_cc = os.path.join(project, "src", "main.cc")
        src = open(main_cc).read()
        src = src.replace("MicroMutableOpResolver<6>", "MicroMutableOpResolver<12>")
        ops = ("ops.AddConv2D(); ops.AddAdd(); ops.AddRelu(); ops.AddPad(); ops.AddFullyConnected(); ops.AddReshape(); "
               "ops.AddQuantize(); ops.AddDequantize(); ops.AddSoftmax(); ops.AddMul();")
        src = src.replace("ops.AddFullyConnected(); ops.AddReshape(); ops.AddQuantize(); ops.AddDequantize(); "
                          "ops.AddSoftmax(); ops.AddRelu();", ops)
        src = src.replace("roundf((p / 255.0f) / inp->params.scale)", "roundf(p / inp->params.scale)")
        if ops not in src or src.count(ARGMAX_C) != 1:
            sys.exit("[X] the TFLite Micro firmware of mlp_fashion changed: update the replacements in this script")
        src = src.replace(ARGMAX_C, CHECKSUM_C)                         # the chip reports every output, not the argmax
        open(main_cc, "w").write(src)
    memory = {}
    chip_sum, times, arena = measure_chip(project, args.board, args.port, args.baud, xte[:n].reshape(n, -1),
                                          not args.no_upload, args.usb, memory=memory)
    ref_sums = reference_checksums(tflite, xte[:n])                   # the chip rounds as the reference kernels
    equal = 100 * (chip_sum == ref_sums).mean()
    print(f"\n    FOMO INT8, TensorFlow Lite Micro on {BOARDS[args.board]} ({n} images, model in {args.weights})")
    print(f"    all 288 outputs equal to the PC   : {equal:.2f}% {'OK' if equal == 100 else '[!]'}")
    print(f"    latency                           : median {np.median(times) / 1000:.2f} ms | min {times.min() / 1000:.2f} ms")
    print(f"    flash (model) / RAM (arena)       : {len(tflite) / 1024:.1f} KB / {arena / 1024:.1f} KB")
    if memory:
        print(f"    RAM besides the arena             : interpreter {memory['objects'] / 1024:.1f} KB, input "
              f"{memory['input_bytes'] / 1024:.1f} KB, heap {memory['heap'] / 1024:.1f} KB, stack {memory['stack_used'] / 1024:.1f} KB")
    from compiler_core.chip.provenance import platformio_packages, provenance
    write_json(out_name,
               dict(board=args.board, images=n, equal_to_pc=equal, equal_check="checksum of all 288 int8 outputs vs TFLite reference kernels",
                    latency_ms=float(np.median(times)) / 1000, latency_min_ms=float(times.min()) / 1000,
                    model_kb=len(tflite) / 1024, arena_kb=arena / 1024, weights=args.weights, model_in_ram=ram,
                    usb=args.usb, esp_nn=ESP_NN, memory=memory or None,
                    provenance=provenance(platform=platformio_packages(project))))


if __name__ == "__main__":
    main()
