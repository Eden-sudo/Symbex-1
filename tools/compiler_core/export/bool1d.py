"""
bool1d.py -- binary 1D convolutional networks (time series: sensors, audio features) into lib_symbex's symbex_bool1d.

The model (e.g. benchmarks/conv1d/har_ultracompact/model.py, BinaryHAR) must expose:
    plan                      the layers in order: ("conv", i) -> convs[i] + bns[i] + sign, ("pool", p) -> an OR pool of p
                              steps (max of +-1), which must follow a conv (it is fused into it on the chip)
    convs, bns                Conv1d (no padding, no dilation, no groups, no bias) + BatchNorm1d
    first                     "binary": the first conv has 1-bit weights on the 8-bit input (lib_symbex's uint8 layer);
                              "int8": int8 weights, given by model.first_weights() as integers (folded and simulated
                              here, but lib_symbex does not run it)
    fc, fc_bn                 binary linear on the flattened final bits (PyTorch order: channel-major) + BatchNorm1d
The input is int8 (N, length, channels), time-major; the first conv sees x / 127 in PyTorch (only a scale: folded here).
On the chip the input is uint8 = int8 + 128; the offset folds into the first thresholds.

    fold(model)                                the integer network (dict of numpy arrays)
    simulate(net, x_int8)                      its exact simulation: the classes (first largest logit)
    write_header(net, path, first_bytes=False) model_symbex.h, with the interface of the MLP headers (symbex_mlp_infer);
                                               first_bytes: 1-bit first-layer weights stored as +-1 bytes (int8 kernel);
                                               built with -DSYMBEX_BOOL_VERTICAL, the binary layers of at least
                                               VERTICAL_MIN_STEPS steps run on the vertical engine
                                               (symbex_bool1d_conv_vertical, docs/en/vertical.md)
    validate_c(header, lib_path, x_u8, expected)   gcc on this PC: header + lib_symbex == simulation
"""
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from . import c_build, c_header
from .boolean import FC_SHIFT, INT_MAX, INT_MIN

INPUT_SCALE = 127                                 # the model divides the int8 input by this before its first conv
# the vertical engine puts 128 steps of a layer in one register: a layer of few steps leaves most lanes empty. Measured
# on the S3 (benchmarks/experiments/vertical1d, Dec 2026): 16 steps slower than the standard engine, 52 faster; the
# limit between them is an ESTIMATE.
VERTICAL_MIN_STEPS = 32
VERTICAL_MAX_N = 1016                             # SYMBEX_BOOL1D_VERTICAL_MAX_N: kernel * in_ch


def vertical_words(cin, cout, k, pool, in_len, out_len):
    """SYMBEX_BOOL1D_VERTICAL_WORDS of symbex_bool1d.h, in Python (the header checks it against the C macro)"""
    tiles = (out_len * pool + 127) // 128
    k8 = (k * cin + 7) // 8 * 8 + 8
    pw = (((in_len + tiles * 128 + k + 31) >> 5) + 2 + 3) & ~3
    return (1280 + 4 + cin * pw + k8 * 4 + 2 * (k8 // 8 + 8) * 4 + (16 + 16 + 12 + 12 + 1) * 4 + cout * tiles * 4
            + ((k8 + 16) // 2 + 3) // 4 * 4)


def vertical_layer(c, i, min_steps=VERTICAL_MIN_STEPS):
    """True: the vertical engine runs layer i (a binary layer: not the uint8 first one; stride 1; kernel * in_ch <=
    VERTICAL_MAX_N; symbex_bool1d_vertical_runs) and it has enough steps to fill the 128 lanes (min_steps)"""
    return (i > 0 and c["w8"] is None and c["s"] == 1 and c["k"] * c["cin"] <= VERTICAL_MAX_N
            and c["oh"] * c["p"] >= min_steps)


def _check_conv(conv, where):
    problems = []
    if conv.padding not in (0, (0,)) or tuple(conv.dilation) != (1,) or conv.groups != 1:
        problems.append(f"padding {conv.padding} / dilation {tuple(conv.dilation)} / groups {conv.groups}: "
                        "lib_symbex runs no padding, no dilation, no groups")
    if conv.bias is not None:
        problems.append("the convolution has a bias: use bias=False (the BatchNorm after it carries the offset)")
    if problems:
        raise ValueError(f"bool1d export, {where}: " + "; ".join(problems))


def _fold_conv(conv, bn, w_int, in_scale, where):
    """integer weights (O, C, k) + BatchNorm + sign -> weights with rows negated where the BN scale < 0, and integer
    thresholds on raw = sum of input x weight: bit = raw >= threshold. BN sees raw * in_scale."""
    _check_conv(conv, where)
    w = w_int.detach().double().clone()
    g = bn.weight.detach().double()
    sd = torch.sqrt(bn.running_var.detach().double() + bn.eps)
    t = (bn.running_mean.detach().double() - bn.bias.detach().double() * sd / torch.where(g == 0, torch.ones_like(g), g)) / in_scale
    thr = np.empty(len(g), dtype=np.int64)
    for o in range(len(g)):
        if g[o] == 0:
            thr[o] = INT_MIN if bn.bias[o] >= 0 else INT_MAX
        elif g[o] > 0:                                       # BN(raw) >= 0  <=>  raw >= T
            thr[o] = math.ceil(float(t[o]))
        else:                                                # raw <= T  <=>  (-raw) >= -T
            w[o] = -w[o]
            thr[o] = math.ceil(-float(t[o]))
    return dict(w=w.numpy(), thr=np.clip(thr, INT_MIN, INT_MAX), k=conv.kernel_size[0], stride=conv.stride[0], pool=1)


def fold(model):
    model = model.cpu().eval()
    layers = []
    for kind, i in model.plan:
        if kind == "pool":
            if not layers or layers[-1]["pool"] != 1:
                raise ValueError("bool1d export: an OR pool must follow a convolution (it is fused into it)")
            layers[-1]["pool"] = int(i)
            continue
        conv = model.convs[i]
        if i == 0 and model.first == "int8":
            w = torch.round(model.first_weights())
        else:
            w = torch.where(conv.weight.detach() >= 0, 1.0, -1.0)
        layers.append(_fold_conv(conv, model.bns[i], w, 1 / INPUT_SCALE if i == 0 else 1.0, f"conv {i}"))
    bn = model.fc_bn
    g = bn.weight.detach().double()
    sd = torch.sqrt(bn.running_var.detach().double() + bn.eps)
    a = (g / sd).numpy()
    c = (bn.bias.detach().double() - bn.running_mean.detach().double() * g / sd).numpy()
    for name, v in (("scale", a), ("bias", c)):
        if np.abs(v).max() * 2 ** FC_SHIFT >= 2 ** 31:
            raise ValueError(f"bool1d export: the classifier {name} does not fit in int32 with {FC_SHIFT} fraction bits")
    if model.fc.bias is not None:
        raise ValueError("bool1d export, classifier: it has a bias; use bias=False (its BatchNorm carries the offset)")
    cout = layers[-1]["w"].shape[0]
    w = torch.where(model.fc.weight.detach() >= 0, 1.0, -1.0).double().numpy()        # (classes, C * L), channel-major
    length = w.shape[1] // cout
    return dict(first=model.first, layers=layers, length=length,
                fc_w=w.reshape(len(w), cout, length).transpose(0, 2, 1).reshape(len(w), -1),  # time-major: t * C + c
                fc_scale=np.round(a * 2 ** FC_SHIFT).astype(np.int64), fc_bias=np.round(c * 2 ** FC_SHIFT).astype(np.int64))


@torch.no_grad()
def simulate(net, x_int8, batch=1000, return_bits=False):
    """the integer network on int8 windows (N, length, channels): the classes (first largest logit), exactly as the C
    computes them (float64 holds every integer here exactly). return_bits: also the final bits (N, L, C) in 0/1."""
    preds, finals = [], []
    for i in range(0, len(x_int8), batch):
        x = torch.as_tensor(np.asarray(x_int8[i:i + batch], dtype=np.float64)).transpose(1, 2)    # N x C x L
        for c in net["layers"]:
            raw = F.conv1d(x, torch.as_tensor(c["w"]), stride=c["stride"])
            x = torch.where(raw >= torch.as_tensor(c["thr"], dtype=torch.float64).view(1, -1, 1), 1.0, -1.0).double()
            if c["pool"] > 1:
                x = F.max_pool1d(x, c["pool"])                                                  # OR of bits
        feats = x.transpose(1, 2).flatten(1)                                                    # time-major
        raw = (feats @ torch.as_tensor(net["fc_w"]).T).numpy().astype(np.int64)
        logit = raw * net["fc_scale"][None] + net["fc_bias"][None]
        preds.append(np.argmax(logit, axis=1))
        if return_bits:
            finals.append((x.transpose(1, 2).numpy() > 0).astype(np.uint8))
    return (np.concatenate(preds), np.concatenate(finals)) if return_bits else np.concatenate(preds)


def _rows(w):
    """(O, C, k) +-1 -> rows of the time-major window (bit q * C + c = the weight of step q, channel c), padded to a
    multiple of 4 words; their counts of ones"""
    bits = (w > 0).transpose(0, 2, 1).reshape(len(w), -1)                                     # (O, k * C)
    n = -(-bits.shape[1] // 32)
    rw = -(-n // 4) * 4
    rows = np.zeros((len(w), rw), dtype=np.uint32)
    rows[:, :n] = c_header.words(bits, n)
    return rows, rw, bits.sum(1)


def write_header(net, path, in_len, in_ch, first_bytes=False, vertical_min_steps=VERTICAL_MIN_STEPS):
    """model_symbex.h: the layers as SymbexBool1D, the classifier of symbex_bool.h, and symbex_mlp_infer (uint8 input,
    time-major) calling them in order, with SYMBEX_MARK after every layer. Returns (flash bytes, RAM bytes of the
    buffers, step names, layer shapes).
    first_bytes: a binary first layer written as +-1 bytes in weights_i8, so the chip runs it with the int8 kernel
    (multiply-accumulate) instead of the 8 bit planes; the same values, raw and thresholds: the same result, 8x the
    flash of that layer's weights.
    vertical_min_steps: with -DSYMBEX_BOOL_VERTICAL the binary layers the vertical engine runs and of at least this
    many steps (out_length x pool) call symbex_bool1d_conv_vertical (one shared work block, V_WORK, counted in
    SYMBEX_MLP_BYTES_BUFFERS of that build); without it the header runs exactly as before. The shapes say "vertical"."""
    if net["first"] not in ("binary", "int8"):
        raise ValueError(f"bool1d export: unknown first layer {net['first']!r}")
    i8 = net["first"] == "int8" or first_bytes         # first layer with int8 weights (SymbexBool1D.weights_i8)
    flash, steps, shapes, convs = 0, [], [], []
    length, ch = in_len, in_ch
    for i, c in enumerate(net["layers"]):
        w8 = None
        if i == 0 and i8:                                # rows of kernel * in_ch bytes, time-major like the bit rows
            w8 = c["w"].transpose(0, 2, 1).reshape(len(c["w"]), -1)
            if np.abs(w8).max() > 127 or np.any(w8 != np.round(w8)):
                raise ValueError("bool1d export: the int8 first-layer weights are not integers in [-127, 127]")
            w8 = w8.astype(np.int8)
            rows, rw, cnt = np.zeros((len(w8), 0), dtype=np.uint32), -(-(-(-w8.shape[1] // 32)) // 4) * 4, None
        else:
            rows, rw, cnt = _rows(c["w"])
        thr = c["thr"].copy()
        if i == 0:                                       # uint8 = int8 + 128: raw_u8 = raw + 128 * sum of the weights
            thr = np.clip(thr + 128 * c["w"].reshape(len(thr), -1).sum(1).astype(np.int64), INT_MIN, INT_MAX)
        out_len = ((length - c["k"]) // c["stride"] + 1) // c["pool"]
        convs.append(dict(rows=rows, rw=rw, cnt=cnt, thr=thr, cin=ch, cout=len(thr), k=c["k"], s=c["stride"],
                          p=c["pool"], h=length, oh=out_len, w8=w8))
        flash += rows.size * 4 + (w8.size if w8 is not None else 0) + len(thr) * 4 + (0 if i == 0 else len(thr) * 4)
        steps.append(f"conv {ch}->{len(thr)} k{c['k']} L{length}"
                     + ((" (uint8 input, +-1 bytes)" if first_bytes and net["first"] == "binary" else
                         " (uint8 input, int8 weights)" if i8 else " (uint8 input)") if i == 0 else "")
                     + (f" + OR pool {c['pool']}" if c["pool"] > 1 else ""))
        shapes.append(dict(cin=ch, cout=len(thr), k=c["k"], stride=c["stride"], pool=c["pool"], length=length,
                           out_length=out_len, bit_ops=len(thr) * out_len * c["pool"] * c["k"] * ch))
        length, ch = out_len, len(thr)
    if length != net["length"]:
        raise ValueError(f"bool1d export: the final map has {length} steps, the classifier expects {net['length']}")
    fcw = net["fc_w"] > 0
    n_cls, fc_bits = fcw.shape[0], fcw.shape[1]
    fc_words = -(-fc_bits // 32)
    fc_rw = -(-fc_words // 4) * 4
    fc_rows = np.zeros((n_cls, fc_rw), dtype=np.uint32)
    fc_rows[:, :fc_words] = c_header.words(fcw, fc_words)
    flash += fc_rows.size * 4 + n_cls * 12
    steps.append("classifier")
    out_words = [-(-c["oh"] * c["cout"] // 32) + 1 for c in convs]
    pingpong = max([w for w in out_words[:-1]] + [4])
    final = max(out_words[-1], fc_rw)                   # the classifier reads whole rows: zero past the last map
    max_rw = max(c["rw"] for c in convs)
    u8_rw = convs[0]["rw"]
    max_out = max(max(c["cout"] for c in convs), n_cls)
    work = max(4 * (8 * (-(-in_len * in_ch // 32) + 1) + 8 * u8_rw), 32 * u8_rw)   # SYMBEX_BOOL1D_U8_WORK_BYTES
    n0 = convs[0]["k"] * in_ch                         # the classic ESP32's MAC16 path: SYMBEX_BOOL1D_U8_MAC16_BYTES
    mac16 = 4 * ((in_len * in_ch + 9) & ~1) + 2 * convs[0]["cout"] * (4 * (-(-n0 // 4)) + 4)
    work_esp32 = max(work, -(-mac16 // 16) * 16)
    n_pingpong = min(2, len(convs) - 1)                # M_A, M_B: only the ones the layers use (-Werror=unused-variable)
    ram = 4 * (n_pingpong * pingpong + final + 2 * max_rw + max_out) + work
    vert = [i for i, c in enumerate(convs) if vertical_layer(c, i, vertical_min_steps)]
    v_words = max([vertical_words(convs[i]["cin"], convs[i]["cout"], convs[i]["k"], convs[i]["p"], convs[i]["h"],
                                  convs[i]["oh"]) for i in vert] + [0])
    for i, sh in enumerate(shapes):
        sh["vertical"] = i in vert

    def buffers(b):                                     # SYMBEX_MLP_BYTES_BUFFERS, + V_WORK in the vertical build
        if not vert:
            return f"#define SYMBEX_MLP_BYTES_BUFFERS {b}u\n"
        return (f"#if defined(SYMBEX_BOOL_VERTICAL)\n#define SYMBEX_MLP_BYTES_BUFFERS {b + 4 * v_words}u\n#else\n"
                f"#define SYMBEX_MLP_BYTES_BUFFERS {b}u\n#endif\n")
    guard = "SYMBEX_BOOL1D_MODEL_H"
    with open(path, "w") as f:
        f.write(f"/* generated by the CDT (compiler_core/export/bool1d.py): a fully binary 1D network for lib_symbex's\n"
                f"   symbex_bool1d layers, with the interface of the MLP headers (symbex_mlp_infer). Do not edit. */\n"
                f"#ifndef {guard}\n#define {guard}\n#include <stdint.h>\n#include \"layers/conv/symbex_bool.h\"\n"
                f"#include \"layers/conv/symbex_bool1d.h\"\n" + c_header.prologue() +
                f"#ifndef SYMBEX_ROM\n#define SYMBEX_ROM const           /* -DSYMBEX_ROM= : weights in RAM */\n#endif\n\n"
                f"#if defined(CONFIG_IDF_TARGET_ESP32)   /* the classic ESP32: room for the MAC16 first layer\n"
                f"   (SYMBEX_BOOL1D_U8_WORK_BYTES_ALL({in_len}, {in_ch}, {u8_rw}, {convs[0]['k']}, {convs[0]['cout']})) */\n"
                f"#define SYMBEX_BOOL1D_WORK_BYTES {work_esp32}u\n"
                + buffers(ram - work + work_esp32) +
                f"#else                                   /* SYMBEX_BOOL1D_U8_WORK_BYTES({in_len}, {in_ch}, {u8_rw}) */\n"
                f"#define SYMBEX_BOOL1D_WORK_BYTES {work}u\n"
                + buffers(ram) + "#endif\n\n")
        for i, c in enumerate(convs):
            if c["w8"] is not None:
                c_header.c_array(f, "int8_t", f"W{i}", c["w8"], " __attribute__((aligned(16)))")
            else:
                c_header.c_array(f, "uint32_t", f"W{i}", c["rows"], " __attribute__((aligned(16)))")
            c_header.c_array(f, "int32_t", f"T{i}", c["thr"])
            if i:
                c_header.c_array(f, "int32_t", f"C{i}", c["cnt"])
            wb, w8 = ("NULL", f"W{i}") if c["w8"] is not None else (f"W{i}", "NULL")
            f.write(f"static const struct SymbexBool1D L{i} = "
                    + c_header.struct(in_ch=c['cin'], out_ch=c['cout'], kernel=c['k'], stride=c['s'], pool=c['p'],
                                      in_len=c['h'], out_len=c['oh'], row_words=c['rw'], weights=wb, thresholds=f"T{i}",
                                      weight_counts='NULL' if i == 0 else f'C{i}', weights_i8=w8,
                                      **({"work_bytes": "SYMBEX_BOOL1D_WORK_BYTES"} if i == 0 else {})) + ";\n")
        c_header.c_array(f, "uint32_t", "FC_W", fc_rows, " __attribute__((aligned(16)))")
        c_header.c_array(f, "int32_t", "FC_C", fcw.sum(1))
        c_header.c_array(f, "int32_t", "FC_S", net["fc_scale"])
        c_header.c_array(f, "int32_t", "FC_B", net["fc_bias"])
        f.write("".join(f"static uint32_t {m}[{pingpong}] __attribute__((aligned(16)));\n" for m in ("M_A", "M_B")[:n_pingpong])
                + f"static uint32_t M_F[{final}] __attribute__((aligned(16)));   /* the last map: only its layer writes it */\n"
                + ("__attribute__((unused)) " if vert and len(vert) == len(convs) - 1 else "") +
                f"static uint32_t B_WINDOW[{2 * max_rw}] __attribute__((aligned(16)));\n"
                f"static uint32_t B_WORK[SYMBEX_BOOL1D_WORK_BYTES / 4] __attribute__((aligned(16)));   /* the uint8 "
                f"layer's workspace */\n"
                f"static int32_t B_SCRATCH[{max_out}];\n\n")
        if vert:
            f.write(f"#if defined(SYMBEX_BOOL_VERTICAL)   /* layers {', '.join(map(str, vert))} on the vertical engine: one "
                    f"work block for all (zero at start: static) */\n"
                    f"static uint32_t V_WORK[{v_words}] __attribute__((aligned(16)));\n"
                    + "".join(f"typedef char symbex_bool1d_v_work_check{i}[{v_words} >= SYMBEX_BOOL1D_VERTICAL_WORDS("
                              f"{c['cin']}, {c['cout']}, {c['k']}, {c['p']}, {c['h']}, {c['oh']}) ? 1 : -1];\n"
                              for i, c in ((i, convs[i]) for i in vert)) + "#endif\n\n")
        f.write(f"#define SYMBEX_MLP_N_INPUTS {in_len * in_ch}      /* uint8 (int8 + 128), time-major: {in_len} x {in_ch} */\n"
                f"#define SYMBEX_MLP_N_CLASSES {n_cls}\n#define SYMBEX_MLP_N_STEPS {len(steps)}\n"
                "static const char* const symbex_mlp_steps[SYMBEX_MLP_N_STEPS] = {\n"
                + "".join(f"    \"{s}\",\n" for s in steps) + "};\n")
        f.write("static inline int symbex_mlp_infer(const uint8_t* x) {\n    SYMBEX_MARK(0);\n")
        n = len(convs)
        for i in range(n):
            dst = "M_F" if i == n - 1 else ("M_A" if i % 2 == 0 else "M_B")
            src = "M_A" if (i - 1) % 2 == 0 else "M_B"
            if i == 0:
                f.write(f"    symbex_bool1d_conv_u8(&L0, x, {dst}, (uint8_t*)B_WORK, B_SCRATCH);\n")
            elif i in vert:
                f.write(f"#if defined(SYMBEX_BOOL_VERTICAL)\n    (void)symbex_bool1d_conv_vertical(&L{i}, {src}, {dst}, V_WORK);\n"
                        f"#else\n    symbex_bool1d_conv(&L{i}, {src}, {dst}, B_WINDOW, B_SCRATCH);\n#endif\n")
            else:
                f.write(f"    symbex_bool1d_conv(&L{i}, {src}, {dst}, B_WINDOW, B_SCRATCH);\n")
            f.write(f"    SYMBEX_MARK({i + 1});\n")
        f.write(f"    const int c = symbex_bool_classify(M_F, {fc_words}, {fc_bits}, FC_W, {fc_rw}, {n_cls}, FC_C, FC_S, "
                f"FC_B, B_SCRATCH);\n    SYMBEX_MARK({n + 1});\n    return c;\n}}\n" + c_header.epilogue() + f"#endif /* {guard} */\n")
    return flash, ram, steps, shapes


def validate_c(header_path, lib_path, x_u8, expected, native_popcount=False, extra_sources=(), defines=(),
               vertical=False):
    """gcc on this PC: the header + lib_symbex (symbex_bool1d.c, symbex_bool.c, symbex_bool_vertical.c, the generic
    HAL) on x_u8 (N, inputs). vertical: built with -DSYMBEX_BOOL_VERTICAL (its layers on the vertical engine).
    native_popcount: -mpopcnt, so the 1D layers take their inline two-window path. extra_sources / defines: more C
    files (relative to the working directory, or absolute) and -D flags (e.g. an application's own first-layer
    kernels with -DSYMBEX_U8_EXTERNAL).
    Returns (equal, total, message)."""
    return c_build.check(header_path, lib_path, x_u8, expected,
                         sources=["layers/conv/symbex_bool1d.c", "layers/conv/symbex_bool.c",
                                  "layers/conv/symbex_bool_vertical.c",
                                  "hal/generic/symbex_hal_impl.c", *(os.path.abspath(s) for s in extra_sources)],
                         flags=(["-mpopcnt"] if native_popcount else []) + [f"-D{d}" for d in defines]
                         + (["-DSYMBEX_BOOL_VERTICAL"] if vertical else []))
