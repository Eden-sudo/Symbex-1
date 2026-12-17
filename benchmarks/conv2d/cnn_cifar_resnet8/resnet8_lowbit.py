"""
resnet8_lowbit.py -- cnn_cifar_resnet8 benchmark: the low-bit integer baselines (INT8, INT4, INT2) of the OFFICIAL
MLPerf Tiny ResNet-8 FP32 model (the one whose INT8 TFLite version resnet8_tflite.py measures), with the shared tool
tools/lowbit (Brevitas quantization, ESP-NN integer arithmetic: multiply-accumulate and TFLite's int8 add, no SYMBEX
arithmetic).

    python resnet8_lowbit.py                          # INT8, INT4, INT2: PTQ + QAT, 15 epochs, seeds 42, 43, 44
    python resnet8_lowbit.py --no-distill             # QAT on the labels only (the other recipe)
    python resnet8_lowbit.py --check                  # only move the FP32 model to PyTorch and check it against Keras
    python resnet8_lowbit.py --chip-only --board s3 --port /dev/ttyACM0 --usb            # seed-42 models on the board
    python resnet8_lowbit.py --chip-only --board s3 --port /dev/ttyACM0 --usb --weights ram

Run from benchmarks/conv2d/cnn_cifar_resnet8/ (environment env_bench). The FP32 network is MLPerf Tiny's
pretrainedResnet.h5 (Keras, downloaded once to models/), moved to PyTorch layer by layer (FloatResNet8 below) and
checked against Keras on the validation images. Keras' 'same' padding of the stride-2 3x3 convolutions pads 0 above /
left and 1 below / right: here a ZeroPad2d((0, 1, 0, 1)) before a convolution without padding, as TFLite runs it.
Input: raw pixels 0..255 (as the official model and its INT8 TFLite version take them), quantized as uint8 (zero point
-128 once stored as int8), as TFLite's input.

Data: CIFAR-10; validation = 5,000 of the 50,000 training images (fixed split, seed 42), QAT trains on the other
45,000; the 10,000 test images are scored once per final model, as in every lowbit study. NOTE: MLPerf trained the FP32
model on all 50,000 training images, so its validation accuracy (and that of PTQ, which does not train) is optimistic;
the test accuracy is not affected.
Results: results/studies/lowbit[_nodistill].json; integer models in runs/lowbit[_nodistill]/.
On the board (--board): the seed-42 QAT model of every bit width as C on ESP-NN (tools/lowbit/export_c.py), the first
--images validation images, measured with tools/chip_test.py and checked against the integer simulation (must be
100 %); results: results/<board>/lowbit_esp_nn_<board>_<weights>[tag].json.
"""
import argparse
import hashlib
import os
import sys
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import brevitas                                      # noqa: F401 -- before TensorFlow: the other order crashes (free())

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "..", "tools")))
from compiler_core.results_layout import results_file   # noqa: E402  results/<chip>/, several-chip tables in studies/

URL = ("https://github.com/mlcommons/tiny/raw/bceb91c5ad2e2deb295547d81505721d3a87d578/"
       "benchmark/training/image_classification/trained_models/pretrainedResnet.h5")
MODEL = os.path.join("models", "pretrainedResnet.h5")
KERAS_BN_EPS = 1e-3                                  # Keras' BatchNormalization default (PyTorch: 1e-5)
VAL_IMAGES, SPLIT_SEED = 5000, 42
INT_CHUNK = 250                                      # images per integer-simulation call (32x32x16 maps are big)
PIXEL = 255.0      # Keras takes raw pixels 0..255; here pixels / 255 and the stem weights x 255 (the same function).
                   # With raw pixels the stem weights are ~255x smaller and Adam's lr 1e-3 step wrecks QAT in 5 steps.


def _cbr(cin, cout, stride, relu=True):
    """Keras Conv2D(3x3, 'same', bias) + BatchNormalization (+ ReLU)"""
    conv = ([nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(cin, cout, 3, stride, 0)] if stride == 2 else
            [nn.Conv2d(cin, cout, 3, 1, 1)])
    return conv + [nn.BatchNorm2d(cout, eps=KERAS_BN_EPS)] + ([nn.ReLU()] if relu else [])


def float_resnet8():
    """MLPerf Tiny's ResNet-8 in PyTorch (logits, no softmax): stem 16, three residual blocks 16 / 32 / 64 (the last
    two stride 2 with a 1x1 stride-2 convolution, bias and no BatchNorm, on the shortcut), 8x8 average pool, dense 10"""
    from lowbit.quantize import Residual
    return nn.Sequential(
        *_cbr(3, 16, 1),
        Residual(nn.Sequential(*_cbr(16, 16, 1), *_cbr(16, 16, 1, relu=False))),
        Residual(nn.Sequential(*_cbr(16, 32, 2), *_cbr(32, 32, 1, relu=False)), nn.Conv2d(16, 32, 1, 2)),
        Residual(nn.Sequential(*_cbr(32, 64, 2), *_cbr(64, 64, 1, relu=False)), nn.Conv2d(32, 64, 1, 2)),
        nn.AvgPool2d(8), nn.Flatten(), nn.Linear(64, 10))


def from_keras(path):
    """the Keras model's weights in float_resnet8(): its Conv2D layers in order (conv2d .. conv2d_8: stem, block 1
    main x2, block 2 main x2 + shortcut, block 3 main x2 + shortcut), BatchNormalization layers in order, the Dense"""
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")         # Keras on the CPU: on the GPU it takes the memory QAT needs
    tf.config.experimental.enable_tensor_float_32_execution(False)   # full FP32, as PyTorch computes it
    km = tf.keras.models.load_model(path, compile=False)
    k_convs = [l for l in km.layers if isinstance(l, tf.keras.layers.Conv2D)]
    k_bns = [l for l in km.layers if isinstance(l, tf.keras.layers.BatchNormalization)]
    k_fc = [l for l in km.layers if isinstance(l, tf.keras.layers.Dense)][0]
    tm = float_resnet8().eval()
    t_convs = [m for m in tm.modules() if isinstance(m, nn.Conv2d)]       # modules(): main before shortcut per block
    t_bns = [m for m in tm.modules() if isinstance(m, nn.BatchNorm2d)]
    fc = [m for m in tm.modules() if isinstance(m, nn.Linear)][0]
    # Keras order: conv2d_4 (block 2 main) then conv2d_5 (shortcut): the same as modules() (main, then shortcut)
    assert len(k_convs) == len(t_convs) == 9 and len(k_bns) == len(t_bns) == 7
    with torch.no_grad():
        for t, k in zip(t_convs, k_convs):
            w, b = k.get_weights()
            assert tuple(w.shape[:2]) == tuple(t.weight.shape[2:]) and w.shape[3] == t.weight.shape[0], k.name
            t.weight.copy_(torch.as_tensor(w.transpose(3, 2, 0, 1)))           # (kh, kw, in, out) -> (out, in, kh, kw)
            t.bias.copy_(torch.as_tensor(b))
        t_convs[0].weight.mul_(PIXEL)                                          # the stem takes pixels / 255
        for t, k in zip(t_bns, k_bns):
            g, beta, mean, var = k.get_weights()
            t.weight.copy_(torch.as_tensor(g))
            t.bias.copy_(torch.as_tensor(beta))
            t.running_mean.copy_(torch.as_tensor(mean))
            t.running_var.copy_(torch.as_tensor(var))
        w, b = k_fc.get_weights()                                             # flatten of a 1x1 map: no reordering
        fc.weight.copy_(torch.as_tensor(w.T))
        fc.bias.copy_(torch.as_tensor(b))
    return tm, km


def as_input(x_u8):
    """uint8 NHWC images -> the FP32 model's input N x 3 x 32 x 32, pixels / 255 (uint8 codes 0..255 after the input
    quantizer, as TFLite's image input)"""
    return torch.as_tensor(np.ascontiguousarray(x_u8.transpose(0, 3, 1, 2)), dtype=torch.float32) / PIXEL


def split():
    """(train indices, validation indices) of the 50,000 training images: fixed, seed 42"""
    perm = np.random.default_rng(SPLIT_SEED).permutation(50000)
    return np.sort(perm[VAL_IMAGES:]), np.sort(perm[:VAL_IMAGES])


def load_data():
    from lowbit.study import Data
    from model import cifar_u8
    (xtr, ytr), (xte, yte) = cifar_u8(train=True), cifar_u8(train=False)
    keep, held = split()
    t = lambda y: torch.as_tensor(np.asarray(y, dtype=np.int64))
    return Data(as_input(xtr[keep]), t(ytr[keep]), as_input(xtr[held]), t(ytr[held]), as_input(xte), t(yte))


def get_fp32(data):
    """the official FP32 model in PyTorch, checked against Keras on the validation images; saved as .pth"""
    os.makedirs("models", exist_ok=True)
    if not os.path.exists(MODEL):
        print(f"[*] downloading {URL}")
        urllib.request.urlretrieve(URL, MODEL)
    tm, km = from_keras(MODEL)
    x = data.x_val
    with torch.no_grad():
        logits = tm(x)
    pt = torch.softmax(logits, 1).numpy()
    kr = km.predict(x.numpy().transpose(0, 2, 3, 1) * PIXEL, verbose=0, batch_size=500)
    agree = 100 * float((pt.argmax(1) == kr.argmax(1)).mean())
    acc = 100 * float((pt.argmax(1) == data.y_val.numpy()).mean())
    print(f"    FP32 MLPerf ResNet-8: PyTorch vs Keras, max |probability difference| {np.abs(pt - kr).max():.2e}, "
          f"same class {agree:.2f}% | validation {acc:.2f}% (seen in MLPerf's training: optimistic)")
    if agree < 99.9:
        sys.exit("[X] the PyTorch copy does not match the Keras network")
    pth = os.path.join("models", "resnet8_mlperf_fp32.pth")
    torch.save(tm.state_dict(), pth)
    return tm, pth


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, nargs="+", default=[8, 4, 2], choices=[2, 3, 4, 8])
    ap.add_argument("--seeds", type=int, default=3, help="QAT seeds: 42, 43, ... (default 3)")
    ap.add_argument("--epochs", type=int, default=15, help="QAT epochs (the SYMBEX CDT uses 15)")
    ap.add_argument("--no-distill", action="store_true", help="QAT on the labels only")
    ap.add_argument("--no-ptq", action="store_true", help="QAT only (skip the post-training methods)")
    ap.add_argument("--check", action="store_true", help="only move the FP32 model to PyTorch and check it")
    ap.add_argument("--chip-only", action="store_true", help="no training: export and measure the saved models")
    ap.add_argument("--board", choices=["esp32", "s3"], help="measure the seed-42 models on this board")
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--usb", action="store_true", help="the S3's native USB port (chip_test.py --usb)")
    ap.add_argument("--weights", choices=["flash", "ram"], default="flash", help="where the weights live on the board")
    ap.add_argument("--images", type=int, default=1000, help="validation images sent to the board")
    args = ap.parse_args()
    os.chdir(HERE)
    import lowbit.study
    from lowbit.export_c import chip_study
    from lowbit.study import run, save, table
    lowbit.study.INT_CHUNK = INT_CHUNK
    tag = "_nodistill" if args.no_distill else ""
    model_dir = os.path.join("runs", "lowbit" + tag)
    data = load_data()
    if args.check:
        get_fp32(data)
        return
    if not args.chip_only:
        model, pth = get_fp32(data)
        res = run("cnn_cifar_resnet8", model, data, bits=args.bits, seeds=[42 + k for k in range(args.seeds)],
                  epochs=args.epochs, distill=not args.no_distill, out_dir=model_dir, ptq=not args.no_ptq,
                  input_unsigned=True)
        res.update(fp32_model="MLPerf Tiny pretrainedResnet.h5", fp32_url=URL, fp32_sha256=sha256(MODEL),
                   split=dict(validation=VAL_IMAGES, seed=SPLIT_SEED), input="pixels / 255 (stem weights x 255, the same function as Keras on raw pixels), uint8 codes")
        table(res)
        save(res, results_file("results", f"lowbit{tag}.json"))
    if args.board or args.chip_only:
        n = args.images
        rows = chip_study(model_dir, data.x_val[:n].numpy(), data.y_val[:n].numpy(), args.bits, tag,
                          os.path.join("runs", "lowbit_chip"), args.board, args.port, args.usb, args.weights)
        if args.board:
            save(rows, results_file("results", f"lowbit_esp_nn_{args.board}_{args.weights}{tag}.json", args.board))


if __name__ == "__main__":
    main()
