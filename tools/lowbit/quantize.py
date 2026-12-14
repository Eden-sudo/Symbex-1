"""
quantize.py -- a trained FP32 network as an ordinary low-bit integer network (INT8, INT4, INT2), quantized with
Brevitas, and its exact integer simulation: the arithmetic ESP-NN runs on the chip.

    ops = fold(model, x_sample)                 the network as a list of operations, BatchNorm folded (checked)
    qnet = QNet(ops, bits, weight_init)         the Brevitas model: what QAT trains (fake-quant, straight-through)
    layers = export(qnet)                       its integers: weight codes, int32 biases, multipliers and shifts
    logits = run_integer(layers, x_q)           integer inference, bit-exact with ESP-NN (int8 in, int8 out)

The arithmetic is the standard integer-only scheme of TensorFlow Lite Micro / CMSIS-NN / ESP-NN, with fewer weight bits;
no SYMBEX arithmetic (no bit planes, no popcount): every layer multiplies and accumulates.
  weights      per output channel, symmetric, narrow range: INT8 [-127, 127], INT4 [-7, 7], INT2 [-1, 1]
  activations  int8 per tensor; the input signed (zero point 0), ReLU outputs [0, max] as int8 with zero point -128
  accumulator  int32: sum of w * (x - zero_in) + bias (bias = round(b / (s_in * s_w)))
  requantize   the TFLite fixed-point multiplier (int32 + shift, rounding as esp_nn_multiply_by_quantized_mult),
               then + zero_out, clamped to [-128, 127]
On the chip the 4- and 2-bit codes are stored packed and unpacked to int8 for the ESP-NN kernels.

Supported networks: a sequence of Flatten, Linear, Conv1d, Conv2d (BatchNorm right after a Linear / Conv is folded
into it), ReLU, MaxPool1d / MaxPool2d, AvgPool2d, ZeroPad2d (merged into the next Conv2d: asymmetric "same" padding, as
Keras pads a stride-2 convolution), Dropout / Identity (skipped), and Residual blocks (below: relu(main(x) +
shortcut(x)), the shortcut an identity or a sequence). fold() checks the sequence against the model's own forward on a
sample and stops if they differ (e.g. a skip connection not written as a Residual).
  residual     both branches end as int8 (scale per tensor) and are added with the TFLite / ESP-NN int8 addition
               (esp_nn_add_elementwise_s8: left shift 20, one multiplier per input and one for the output)
  avgpool      the rounded mean of ESP-NN (esp_nn_avg_pool_s8), same scale and zero point in and out
  input        signed int8 (zero point 0), or with input_unsigned (pixels 0..255) uint8 stored as int8 with zero
               point -128, as TFLite feeds the MLPerf ResNet-8
"""
import math

import numpy as np
import torch
import torch.nn as nn

INT32_MIN, INT32_MAX = -(1 << 31), (1 << 31) - 1


# ---------------------------------------------------------------------------------------------------
# 1. The FP32 network as a sequence of operations
# ---------------------------------------------------------------------------------------------------
class Residual(nn.Module):
    """relu(main(x) + shortcut(x)): the residual block fold() understands. shortcut None = identity; main and
    shortcut are sequences of supported layers (each should end with a Conv / Linear + BatchNorm, no ReLU)."""

    def __init__(self, main, shortcut=None, relu=True):
        super().__init__()
        self.main, self.shortcut, self.relu = main, shortcut, relu

    def forward(self, x):
        y = self.main(x) + (x if self.shortcut is None else self.shortcut(x))
        return torch.relu(y) if self.relu else y


def _leaves(module):
    kids = list(module.children())
    if not kids or isinstance(module, Residual):
        return [module]
    return [leaf for k in kids for leaf in _leaves(k)]


def _pair(v):
    return tuple(v) if isinstance(v, (tuple, list)) else (v, v)


def fold(model, x_sample):
    """model (eval) -> list of ops (float64 numpy), BatchNorm folded. Convolutions are kept 2D: a Conv1d is a
    Conv2d of height 1 (its input N x C x L is handled as N x C x 1 x L)."""
    model = model.eval().cpu()
    ops = _fold_seq(_leaves(model))
    with torch.no_grad():
        ref = model(x_sample.cpu()).double().numpy()
    got = run_float(ops, x_sample.cpu().double().numpy())
    err = float(np.abs(ref - got).max() / max(np.abs(ref).max(), 1e-12))
    if err > 1e-4:
        raise SystemExit(f"[X] lowbit: the folded sequence does not reproduce the model (relative error {err:.2e}): "
                         "the network is not a plain sequence of supported layers")
    return ops


def _fold_seq(leaves):
    ops, pad = [], None
    for m in leaves:
        if pad is not None and not isinstance(m, nn.Conv2d):
            raise SystemExit(f"[X] lowbit: a ZeroPad2d must come right before a Conv2d (found {m})")
        if isinstance(m, (nn.Dropout, nn.Identity)):
            continue
        if isinstance(m, Residual):
            ops.append(dict(op="residual", main=_fold_seq(_leaves(m.main)), relu=bool(m.relu),
                            short=[] if m.shortcut is None else _fold_seq(_leaves(m.shortcut))))
            if not ops[-1]["main"] or ops[-1]["main"][-1]["op"] not in ("linear", "conv") or \
                    (ops[-1]["short"] and ops[-1]["short"][-1]["op"] not in ("linear", "conv")):
                raise SystemExit("[X] lowbit: a Residual's main and shortcut must end with a Linear / Conv (+ BatchNorm)")
        elif isinstance(m, nn.ZeroPad2d):
            left, right, top, bottom = m.padding
            pad = (top, bottom, left, right)
        elif isinstance(m, nn.AvgPool2d):
            if m.padding not in (0, (0, 0)) or m.ceil_mode:
                raise SystemExit(f"[X] lowbit: {m} (padding / ceil_mode) is not supported")
            ops.append(dict(op="avgpool", k=_pair(m.kernel_size), s=_pair(m.stride)))
        elif isinstance(m, nn.Flatten):
            ops.append(dict(op="flatten"))
        elif isinstance(m, nn.Linear):
            ops.append(dict(op="linear", W=m.weight.detach().double().numpy(),
                            b=(m.bias.detach().double().numpy() if m.bias is not None else np.zeros(m.out_features))))
        elif isinstance(m, (nn.Conv1d, nn.Conv2d)):
            if m.groups != 1 or any(d != 1 for d in m.dilation):
                raise SystemExit(f"[X] lowbit: {m} (groups / dilation) is not supported")
            W = m.weight.detach().double().numpy()
            one_d = isinstance(m, nn.Conv1d)
            if one_d:
                W = W[:, :, None, :]
            padding = (0, m.padding[0]) if one_d else _pair(m.padding)
            if not isinstance(padding[0], int):
                raise SystemExit(f"[X] lowbit: {m} (padding {m.padding!r}) is not supported: use ZeroPad2d + padding 0")
            op = dict(op="conv", dim=1 if one_d else 2, W=W,
                      b=(m.bias.detach().double().numpy() if m.bias is not None else np.zeros(m.out_channels)),
                      stride=(1, m.stride[0]) if one_d else _pair(m.stride), padding=padding)
            if pad is not None:
                if any(padding):
                    raise SystemExit(f"[X] lowbit: a ZeroPad2d before {m}, which pads too")
                op["pad4"], pad = pad, None                  # (top, bottom, left, right)
            ops.append(op)
        elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            if not ops or ops[-1]["op"] not in ("linear", "conv"):
                raise SystemExit(f"[X] lowbit: a BatchNorm not right after a Linear / Conv cannot be folded ({m})")
            g = m.weight.detach().double().numpy() / np.sqrt(m.running_var.double().numpy() + m.eps)
            last = ops[-1]
            last["b"] = g * (last["b"] - m.running_mean.double().numpy()) + m.bias.detach().double().numpy()
            last["W"] = last["W"] * g.reshape((-1,) + (1,) * (last["W"].ndim - 1))
        elif isinstance(m, nn.ReLU):
            ops.append(dict(op="relu"))
        elif isinstance(m, (nn.MaxPool1d, nn.MaxPool2d)):
            one_d = isinstance(m, nn.MaxPool1d)
            k = m.kernel_size if not one_d else (1, m.kernel_size if isinstance(m.kernel_size, int) else m.kernel_size[0])
            s = m.stride if not one_d else (1, m.stride if isinstance(m.stride, int) else m.stride[0])
            ops.append(dict(op="maxpool", k=_pair(k), s=_pair(s)))
        else:
            raise SystemExit(f"[X] lowbit: layer {type(m).__name__} is not supported (see quantize.py)")
    if pad is not None:
        raise SystemExit("[X] lowbit: a ZeroPad2d at the end of a sequence")
    return ops


def pad4(o):
    """(top, bottom, left, right) zero padding of a conv op / layer"""
    if o.get("pad4") is not None:
        return tuple(o["pad4"])
    ph, pw = o["padding"]
    return (ph, ph, pw, pw)


def _as_4d(x):
    return x[:, :, None, :] if x.ndim == 3 else x


def _im2col(x, kh, kw, sh, sw):
    """x (N, C, H, W) -> (N, Ho, Wo, C * kh * kw), the same order as a weight (out, C, kh, kw) reshaped"""
    n, c, h, w = x.shape
    ho, wo = (h - kh) // sh + 1, (w - kw) // sw + 1
    cols = np.empty((n, ho, wo, c, kh, kw), dtype=x.dtype)
    for i in range(kh):
        for j in range(kw):
            cols[:, :, :, :, i, j] = x[:, :, i:i + sh * ho:sh, j:j + sw * wo:sw].transpose(0, 2, 3, 1)
    return cols.reshape(n, ho, wo, -1)


def _maxpool(x, k, s):
    n, c, h, w = x.shape
    ho, wo = (h - k[0]) // s[0] + 1, (w - k[1]) // s[1] + 1
    out = np.full((n, c, ho, wo), -np.inf if x.dtype.kind == "f" else np.iinfo(x.dtype).min, dtype=x.dtype)
    for i in range(k[0]):
        for j in range(k[1]):
            out = np.maximum(out, x[:, :, i:i + s[0] * ho:s[0], j:j + s[1] * wo:s[1]])
    return out


def _avgpool_float(x, k, s):
    n, c, h, w = x.shape
    ho, wo = (h - k[0]) // s[0] + 1, (w - k[1]) // s[1] + 1
    out = np.zeros((n, c, ho, wo))
    for i in range(k[0]):
        for j in range(k[1]):
            out += x[:, :, i:i + s[0] * ho:s[0], j:j + s[1] * wo:s[1]]
    return out / (k[0] * k[1])


def _avgpool_int(x, k, s):
    """esp_nn_avg_pool_s8: (sum +- count / 2) / count, C division (toward zero)"""
    n, c, h, w = x.shape
    ho, wo = (h - k[0]) // s[0] + 1, (w - k[1]) // s[1] + 1
    tot = np.zeros((n, c, ho, wo), dtype=np.int64)
    for i in range(k[0]):
        for j in range(k[1]):
            tot += x[:, :, i:i + s[0] * ho:s[0], j:j + s[1] * wo:s[1]]
    cnt, half = k[0] * k[1], (k[0] * k[1]) // 2
    return np.where(tot > 0, (tot + half) // cnt, -((half - tot) // cnt))


def run_float(ops, x):
    """float reference of the folded sequence (to check fold())"""
    for o in ops:
        if o["op"] == "flatten":
            x = x.reshape(len(x), -1)
        elif o["op"] == "linear":
            x = x @ o["W"].T + o["b"]
        elif o["op"] == "conv":
            x = _as_4d(x)
            t, b, l, r = pad4(o)
            x = np.pad(x, ((0, 0), (0, 0), (t, b), (l, r)))
            co, _, kh, kw = o["W"].shape
            x = (_im2col(x, kh, kw, *o["stride"]) @ o["W"].reshape(co, -1).T + o["b"]).transpose(0, 3, 1, 2)
        elif o["op"] == "relu":
            x = np.maximum(x, 0)
        elif o["op"] == "maxpool":
            x = _maxpool(_as_4d(x), o["k"], o["s"])
        elif o["op"] == "avgpool":
            x = _avgpool_float(_as_4d(x), o["k"], o["s"])
        elif o["op"] == "residual":
            y = run_float(o["main"], x) + (run_float(o["short"], x) if o["short"] else x)
            x = np.maximum(y, 0) if o["relu"] else y
    return x


# ---------------------------------------------------------------------------------------------------
# 2. The Brevitas model
# ---------------------------------------------------------------------------------------------------
class QNet(nn.Module):
    """The folded network with Brevitas quantizers: an int8 quantizer on the input, `bits`-bit per-channel weights,
    an int8 quantizer after every Linear / Conv (unsigned for ReLU outputs). weight_init: "maxabs" (scale = max|w| /
    qmax, fixed: post-training), "mse" (the scale that minimizes the weight error, fixed: post-training) or "learned"
    (initialized from max|w|, trained with the weights: QAT).
    For the ablation study only (PC, fake-quant; no integer export): bits = 1 gives binary weights +-scale per channel
    (XNOR-Net style), act_bits = 1 binarizes every hidden output with its sign (the ReLU is dropped: Linear / Conv,
    BatchNorm folded, sign, as in SYMBEX); the input and the last layer's output stay int8.
    input_unsigned: the input quantizer is uint8 (0..255, zero point -128 once stored as int8), for pixel inputs."""

    def __init__(self, ops, bits, weight_init="learned", act_bits=8, input_unsigned=False):
        super().__init__()
        import brevitas.nn as qnn
        from brevitas.inject.enum import ScalingImplType, StatsOp
        from brevitas.quant import (Int8ActPerTensorFloat, Int8WeightPerChannelFloat, Int8WeightPerChannelFloatMSE,
                                    SignedBinaryActPerTensorConst, SignedBinaryWeightPerTensorConst,
                                    Uint8ActPerTensorFloat)

        class BinaryWeightPerChannel(SignedBinaryWeightPerTensorConst):
            scaling_impl_type = ScalingImplType.PARAMETER_FROM_STATS
            scaling_per_output_channel = True
            scaling_stats_op = StatsOp.AVE
            scaling_stats_reduce_dim = None

        if act_bits not in (1, 8):
            raise SystemExit("[X] lowbit: activations are int8 (8) or binary (1)")
        self.bits, self.weight_init, self.act_bits = bits, weight_init, act_bits
        self.qmax = 1 if bits == 1 else 2 ** (bits - 1) - 1
        if bits == 1:
            wq, extra = BinaryWeightPerChannel, {}
        else:
            wq = Int8WeightPerChannelFloatMSE if weight_init == "mse" else Int8WeightPerChannelFloat
            extra = dict(weight_scaling_impl_type=ScalingImplType.PARAMETER_FROM_STATS) if weight_init == "learned" else {}
        if act_bits == 1 and any(o["op"] == "residual" for o in ops):
            raise SystemExit("[X] lowbit: binary activations (the ablation) take plain sequences only")
        self.input_unsigned = input_unsigned
        self._wq, self._extra = wq, extra
        self._qnn = qnn
        self._acts = dict(i8=Int8ActPerTensorFloat, u8=Uint8ActPerTensorFloat, bin=SignedBinaryActPerTensorConst)
        self._n_weighted, self._seen = sum(o["op"] in ("linear", "conv") for o in ops), 0
        first = qnn.QuantIdentity(act_quant=Uint8ActPerTensorFloat if input_unsigned else Int8ActPerTensorFloat,
                                  return_quant_tensor=True)
        self.kinds, mods = [("input", None)], [first]
        self._build(ops, self.kinds, mods)
        self.mods = nn.ModuleList(mods)
        self.scales = {}
        del self._qnn

    def _build(self, ops, kinds, mods):
        """the Brevitas modules of a sequence of ops (kinds: what each module does), recursively for residuals"""
        qnn, bits = self._qnn, self.bits
        i = 0
        while i < len(ops):
            o = ops[i]
            if o["op"] in ("linear", "conv"):
                relu = i + 1 < len(ops) and ops[i + 1]["op"] == "relu"
                W = torch.tensor(o["W"], dtype=torch.float32)
                bw = {} if bits == 1 else dict(weight_bit_width=bits)
                if o["op"] == "linear":
                    m = qnn.QuantLinear(W.shape[1], W.shape[0], bias=True, weight_quant=self._wq, **bw, **self._extra)
                else:
                    m = qnn.QuantConv2d(W.shape[1], W.shape[0], tuple(W.shape[2:]), stride=o["stride"],
                                        padding=o["padding"], bias=True, weight_quant=self._wq, **bw, **self._extra)
                with torch.no_grad():
                    m.weight.copy_(W)
                    m.bias.copy_(torch.tensor(o["b"], dtype=torch.float32))
                mods.append(m)
                kinds.append((o["op"], o))
                self._seen += 1
                if self.act_bits == 1 and self._seen < self._n_weighted:     # binary hidden output: its sign (no ReLU)
                    act = qnn.QuantIdentity(act_quant=self._acts["bin"], return_quant_tensor=True)
                    kind = "act_binary"
                else:
                    act = (qnn.QuantReLU(act_quant=self._acts["u8"], return_quant_tensor=True) if relu else
                           qnn.QuantIdentity(act_quant=self._acts["i8"], return_quant_tensor=True))
                    kind = "act_relu" if relu else "act"
                mods.append(act)
                kinds.append((kind, None))
                i += 2 if relu else 1
            elif o["op"] == "relu":
                raise SystemExit("[X] lowbit: a ReLU that does not follow a Linear / Conv is not supported")
            elif o["op"] == "residual":
                r = nn.Module()
                r.main_kinds, r.short_kinds = [], []
                main, short = [], []
                self._build(o["main"], r.main_kinds, main)
                self._build(o["short"], r.short_kinds, short)
                r.main, r.short = nn.ModuleList(main), nn.ModuleList(short)
                r.out = (qnn.QuantReLU(act_quant=self._acts["u8"], return_quant_tensor=True) if o["relu"] else
                         qnn.QuantIdentity(act_quant=self._acts["i8"], return_quant_tensor=True))
                mods.append(r)
                kinds.append(("residual", o))
                i += 1
            else:
                mods.append(nn.Identity())
                kinds.append((o["op"], o))
                i += 1

    @staticmethod
    def _quant(m, x):
        q = m(x)
        if hasattr(q, "scale"):                          # a plain tensor while Brevitas calibrates
            m.lowbit_scale = q.scale.detach().reshape(-1)[0]
            q = q.value
        return q

    def _run(self, kinds, mods, x):
        for (kind, o), m in zip(kinds, mods):
            if kind == "conv" and x.dim() == 3:
                x = x[:, :, None, :]
            if kind == "conv" and o.get("pad4") is not None:
                t, b, l, r = o["pad4"]
                x = torch.nn.functional.pad(x, (l, r, t, b))          # zero = the float zero, as the integer model
            if kind == "flatten":
                x = x.flatten(1)
            elif kind == "maxpool":
                x = torch.nn.functional.max_pool2d(x if x.dim() == 4 else x[:, :, None, :], o["k"], o["s"])
            elif kind == "avgpool":
                x = torch.nn.functional.avg_pool2d(x if x.dim() == 4 else x[:, :, None, :], o["k"], o["s"])
            elif kind in ("input", "act", "act_relu", "act_binary"):
                x = self._quant(m, x)
            elif kind == "residual":
                y = self._run(m.main_kinds, m.main, x) + (self._run(m.short_kinds, m.short, x) if m.short_kinds else x)
                x = self._quant(m.out, y)
            else:
                x = m(x)
        return x

    def forward(self, x):
        x = self._run(self.kinds, self.mods, x)
        self.scales = {k: m.lowbit_scale for k, m in enumerate(self.mods) if hasattr(m, "lowbit_scale")}
        return x


# ---------------------------------------------------------------------------------------------------
# 3. The integer model
# ---------------------------------------------------------------------------------------------------
def quantize_multiplier(m):
    """TFLite's QuantizeMultiplier: real m > 0 -> (int32 q, shift) with m = q * 2^(shift - 31)"""
    if m == 0:
        return 0, 0
    frac, shift = math.frexp(m)
    q = int(round(frac * (1 << 31)))
    if q == 1 << 31:
        q //= 2
        shift += 1
    if shift < -31:
        return 0, 0
    return q, shift


ADD_LEFT_SHIFT = 20                                  # TFLite's int8 add: inputs widened by 2^20 before rescaling


def _scale_of(m):
    return float(m.lowbit_scale)


def _export_seq(kinds, mods, s_in, z_in, bits):
    """the integer layers of one sequence of QNet modules; returns (layers, output scale, output zero)"""
    layers, pending = [], None
    for (kind, o), m in zip(kinds, mods):
        if kind in ("linear", "conv"):
            qw = m.quant_weight()
            Wq = qw.int().detach().cpu().numpy().astype(np.int64)
            s_w = qw.scale.detach().cpu().double().numpy().reshape(-1)
            bq = np.round(m.bias.detach().cpu().double().numpy() / (s_in * s_w)).astype(np.int64)
            pending = dict(op=kind, W=Wq, bias=np.clip(bq, INT32_MIN, INT32_MAX), s_w=s_w, s_in=s_in, zero_in=z_in,
                           stride=o.get("stride"), padding=o.get("padding"), pad4=o.get("pad4"), dim=o.get("dim"),
                           bits=bits)
        elif kind in ("act", "act_relu"):
            s_out = _scale_of(m)
            z_out = -128 if kind == "act_relu" else 0
            mults = [quantize_multiplier(s_in * sw / s_out) for sw in pending["s_w"]]
            pending.update(mult=np.array([q for q, _ in mults], dtype=np.int64),
                           shift=np.array([s for _, s in mults], dtype=np.int64), zero_out=z_out, s_out=s_out,
                           relu=kind == "act_relu")
            layers.append(pending)
            s_in, z_in = s_out, z_out
        elif kind == "residual":
            main, s1, z1 = _export_seq(m.main_kinds, m.main, s_in, z_in, bits)
            short, s2, z2 = _export_seq(m.short_kinds, m.short, s_in, z_in, bits)
            s_out = _scale_of(m.out)
            z_out = -128 if o["relu"] else 0
            twice_max = 2.0 * max(s1, s2)
            m1, sh1 = quantize_multiplier(s1 / twice_max)
            m2, sh2 = quantize_multiplier(s2 / twice_max)
            mo, sho = quantize_multiplier(twice_max / ((1 << ADD_LEFT_SHIFT) * s_out))
            if max(sh1, sh2, sho) > 0:
                raise SystemExit("[X] lowbit: residual add with a rescale above 1 (TFLite's add needs shifts <= 0)")
            layers.append(dict(op="residual", main=main, short=short, s1=s1, z1=z1, s2=s2, z2=z2, s_out=s_out,
                               zero_out=z_out, relu=bool(o["relu"]), m1=m1, sh1=sh1, m2=m2, sh2=sh2, mo=mo, sho=sho))
            s_in, z_in = s_out, z_out
        elif kind == "avgpool":
            layers.append(dict(op="avgpool", k=o["k"], s=o["s"]))             # same scale and zero in and out
        else:
            layers.append(dict(op=kind, k=o.get("k"), s=o.get("s")))
    return layers, s_in, z_in


def export(qnet):
    """the integers of a QNet (after a forward pass in eval mode, which fixes the activation scales):
    {"input": (scale, zero)} then per op a dict; Linear / Conv: W (int codes, out x ...), bias int32, mult and shift
    per channel, zero_in, zero_out (int8 domain); residual: its main and shortcut layer lists and TFLite's int8 add
    parameters (multipliers / shifts of both inputs and of the output, zeros); avgpool: rounded mean, same scale"""
    if qnet.bits == 1 or qnet.act_bits != 8:
        raise SystemExit("[X] lowbit: binary weights or activations are an ablation (fake-quant): no integer export")
    qnet.eval()
    s_in = _scale_of(qnet.mods[0])
    z_in = -128 if getattr(qnet, "input_unsigned", False) else 0
    layers, _, _ = _export_seq(qnet.kinds[1:], list(qnet.mods)[1:], s_in, z_in, qnet.bits)
    return [dict(op="input", scale=s_in, zero=z_in)] + layers


def quantize_input(layers, x):
    """float input -> int8, as the input quantizer of the QNet (round half to even, like torch.round); an unsigned
    input (zero -128) is quantized to 0..255 and stored minus 128"""
    s, z = layers[0]["scale"], layers[0].get("zero", 0)
    q = np.round(np.asarray(x, dtype=np.float64) / s)
    if z == -128:
        return (np.clip(q, 0, 255) - 128).astype(np.int64)
    return np.clip(q, -128, 127).astype(np.int64)


def _sat_round_doubling_high_mul(a, b):
    """esp_nn_sat_round_doubling_high_mul, vectorized (a: int32 values, b: int32 multipliers, broadcast)"""
    a, b = np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)
    nudge = np.where((a < 0) ^ (b < 0), 1 - (1 << 30), 1 << 30)
    v = a * b + nudge
    to_add = (v >> 63) & ((1 << 31) - 1)
    r = (v + to_add) >> 31
    return np.where((a == INT32_MIN) & (b == INT32_MIN), INT32_MAX, r)


def _div_by_power_of_two(v, e):
    """esp_nn_div_by_power_of_two (rounding half away from zero), vectorized; e >= 0 per channel"""
    mask = (np.int64(1) << e) - 1
    rem = v & mask
    r = v >> e
    return r + (rem > (mask >> 1) + (r < 0))


def _wrap32(v):
    return ((v + (1 << 31)) % (1 << 32)) - (1 << 31)


def requantize(acc, mult, shift):
    """esp_nn_multiply_by_quantized_mult: acc (..., channels) int32, mult / shift per channel"""
    left = np.maximum(shift, 0)
    right = np.maximum(-shift, 0)
    x = _wrap32(acc * (np.int64(1) << left))
    return _div_by_power_of_two(_sat_round_doubling_high_mul(x, mult), right)


def _int_matmul(a, b):
    """integer matrix product through float64 BLAS: exact while every partial sum stays below 2^53 (int8 x int8
    products, < 2^15 each, summed over fewer than 2^38 terms), checked by the bound"""
    k = a.shape[-1]
    if k * 255 * 255 >= 2 ** 53:
        return a @ b
    return np.rint(a.astype(np.float64) @ b.astype(np.float64)).astype(np.int64)


def _add_int8(x1, x2, c):
    """esp_nn_add_elementwise_s8 (TFLite's int8 add)"""
    def side(x, z, m, sh):
        t = (x - z) * (1 << ADD_LEFT_SHIFT)
        return _div_by_power_of_two(_sat_round_doubling_high_mul(t, m), -sh)
    t = side(x1, c["z1"], c["m1"], c["sh1"]) + side(x2, c["z2"], c["m2"], c["sh2"])
    out = _div_by_power_of_two(_sat_round_doubling_high_mul(t, c["mo"]), -c["sho"]) + c["zero_out"]
    return np.clip(out, -128, 127)


def run_integer(layers, x_q):
    """integer inference: x_q int8 input (N, ...) -> int8 output of the last layer (N, classes) or its feature map"""
    x = np.asarray(x_q, dtype=np.int64)
    for c in layers:
        if c["op"] == "input":
            continue
        if c["op"] == "flatten":
            x = x.reshape(len(x), -1)
        elif c["op"] == "maxpool":
            x = _maxpool(_as_4d(x), c["k"], c["s"])
        elif c["op"] == "avgpool":
            x = _avgpool_int(_as_4d(x), c["k"], c["s"])
        elif c["op"] == "residual":
            y1 = run_integer(c["main"], x)
            y2 = run_integer(c["short"], x) if c["short"] else x
            x = _add_int8(y1, y2, c)
        elif c["op"] == "linear":
            acc = _int_matmul(x - c["zero_in"], c["W"].T) + c["bias"]
            x = np.clip(requantize(acc, c["mult"], c["shift"]) + c["zero_out"], -128, 127)
        elif c["op"] == "conv":
            x = _as_4d(x)
            t, b, l, r = pad4(c)
            x = np.pad(x - c["zero_in"], ((0, 0), (0, 0), (t, b), (l, r)))     # padding = float zero
            co, _, kh, kw = c["W"].shape
            acc = _int_matmul(_im2col(x, kh, kw, *c["stride"]), c["W"].reshape(co, -1).T) + c["bias"]
            x = np.clip(requantize(acc, c["mult"], c["shift"]) + c["zero_out"], -128, 127).transpose(0, 3, 1, 2)
    return x


def weighted_layers(layers):
    """every Linear / Conv layer, residual branches included (main first, then the shortcut)"""
    for c in layers:
        if c["op"] in ("linear", "conv"):
            yield c
        elif c["op"] == "residual":
            yield from weighted_layers(c["main"])
            yield from weighted_layers(c["short"])


def weight_bytes(layers):
    """packed weights (ceil(n * bits / 8) per layer) and the total with, per output channel, an int32 bias, an int32
    multiplier and an int8 shift"""
    ws = list(weighted_layers(layers))
    w = sum(math.ceil(c["W"].size * c["bits"] / 8) for c in ws)
    ch = sum(len(c["bias"]) for c in ws)
    return dict(weight_bytes=w, total_bytes=w + 9 * ch)
