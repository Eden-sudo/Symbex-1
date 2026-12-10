"""
intsim.py -- the integer version of a model trained by train.py: what the chip will compute, integer by integer.

    python intsim.py runs/binary_d384l8_s42                 # validation loss of the integer model vs the float one
    python intsim.py runs/binary_d384l8_s42 --export        # also writes model.bin + check.bin for the C check

Everything is integer arithmetic (int64), no floating point after the export:
    residual stream     int32, 12 fractional bits (Q12)
    norm + linear       RMSNorm through an integer square root, the input quantized to int8 (absmax per token), 1-bit
                        (or ternary) weights, one int multiplier per output row: out = acc * max * m >> 30
    rotary positions    cos / sin tables in Q14
    attention           q, k, v quantized to int8 per token and head (the KV cache: int8 + one int32 max), softmax
                        with a 2048-entry exp table (uint16), output = sum p * v / sum p; any head width (the score
                        scale 1 / sqrt(hd) is the integer divisor att_div(hd) << 20) and grouped-query attention
                        (train.py --kv-heads: one cached key / value head serves heads / kv_heads query heads in a row)
    SwiGLU              sigmoid from a 1024-entry table (Q15)
    embedding / output  int8 per row with one int multiplier per row (the output layer is the same table); --head
                        int4 runs: int4 (absmax / 7 per row, train.py's levels), packed two per byte (model.bin
                        version 3: in each 16-byte group, column 32g + j in the low nibble of byte j, 32g + 16 + j in
                        the high one, so the S3 splits a group with one mask and one shift); --head int2 runs:
                        train.py's four levels (2c + 1) x mean|w| / 2, c in -2..1 (model.bin version 4: per 64
                        columns, byte j holds c of columns j, 16 + j, 32 + j, 48 + j in bits 1:0, 3:2, 5:4, 7:6)
    --acts 1 runs       1-bit inputs: the sign bits and 127 x mean|input| per token as the scale (train.py's
                        sign(x) x mean|x|), --a8-blocks keep int8 inputs there
    --attn-temp runs    one learned temperature per head (train.py "Attention in bits"): tq = round(exp(tau) x 2^16),
                        the exp-table index becomes (distance index x 2^10) x tq >> 26 (README "Attention in bits")
    --hadamard runs     the input times an integer Sylvester Hadamard block (+-1, additions only) before quantizing;
                        its 1 / sqrt(n) goes into the per-row multiplier (model.bin version 2 for the C)
The output is z = (int8 embedding row . int8 final state) * m_row (int64): its argmax is the next token. For the loss
on the PC, z is turned into float logits with the final state's integer max and RMS.
Matrix products run as float64 on the GPU: every product here stays below 2^53, so they are exact (checked).
"""
import argparse
import json
import math
import os
import struct
import sys

import numpy as np
import torch

import train as T

QF = 12          # fractional bits of the residual stream
MSH = 30         # shift of the per-row multipliers
EXP_N, EXP_Q = 2048, 7      # exp table: exp(-i / 128), i < 2048
SIG_N, SIG_Q = 1024, 6      # sigmoid table: x in [-8, 8) in steps of 1/64
EXP_TABLE = np.round(65535 * np.exp(-np.arange(EXP_N) / 2 ** EXP_Q)).astype(np.int64)
SIG_TABLE = np.round(32767 / (1 + np.exp(-(np.arange(SIG_N) - SIG_N // 2) / 2 ** SIG_Q))).astype(np.int64)
LIMIT = 2 ** 53
LINEARS = ("q", "k", "v", "o", "w1", "w3", "w2")


def check(t, bits=62, what=""):
    m = int(t.abs().max()) if t.numel() else 0
    assert m < 2 ** bits, f"{what}: {m} does not fit {bits} bits"
    return t


def mm(a, b):
    """Exact integer matrix product through float64 (every partial sum below 2^53, checked on the result bound)."""
    bound = a.abs().max().double() * b.abs().max().double() * a.shape[-1]
    assert bound < LIMIT, f"matrix product bound {bound:.3g} >= 2^53"
    return torch.matmul(a.double(), b.double()).long()


def rdiv(n, d):
    """Signed division rounded half away from zero (d > 0): the same in C."""
    return torch.sign(n) * ((2 * n.abs() + d) // (2 * d))


def isqrt(n):
    r = torch.sqrt(n.double()).floor().long()
    for _ in range(2):
        r = torch.where(r * r > n, r - 1, r)
        r = torch.where((r + 1) * (r + 1) <= n, r + 1, r)
    return r


def load_model(run, vocab, dev, float_only=False):
    """The trained float model of runs/<run> (train.py's options that have an integer model) and its args;
    float_only: also --attn-sink / --attn-gate runs (float studies such as k_anatomy.py, no integer model)"""
    ck = torch.load(os.path.join(run, "model.pt"), map_location=dev)
    a = ck["args"]
    vocab = a.get("vocab", vocab)                        # runs before --vocab have no key: the caller's value
    assert a["weights"] != "binary_rc", "--weights binary_rc has no integer model yet"   # every caller (chip_run too)
    assert a.get("head", "fp32") in ("fp32", "int4", "int2") and not a.get("int8_blocks"), \
        "--head binary / --int8-blocks runs have no integer model yet"
    assert not a.get("learn_thr") and a.get("w2_acts", "same") == "same" and a.get("ffn_act", "silu") == "silu", \
        "--learn-thr / --w2-acts / --ffn-act relu runs have no integer model yet"
    assert a.get("emb_scale", 1.0) == 1.0, "--emb-scale runs have no integer model yet"
    assert not a.get("bin2_units"), "--bin2-units runs have no integer model yet"
    assert a.get("repeat", 1) == 1, "--repeat runs have no integer model yet"
    assert not a.get("int8_linears") and not a.get("k_center"), \
        "--int8-linears / --k-center runs have no integer model yet"
    assert a.get("q_bits", 8) == 8 and not a.get("k_unit"), "--q-bits 1 / --k-unit runs have no integer model yet"
    assert float_only or not a.get("attn_sink") and not a.get("attn_gate"), "--attn-sink / --attn-gate runs have no integer model yet"
    for group in (("q", "k", "v"), ("w1", "w3")):        # forward() quantizes each group's input once
        for opt in ("a8_inputs", "hadamard") if a.get("acts", 8) != 8 else ("hadamard",):   # --acts 8: all 8 bits
            assert len({n in (a.get(opt) or []) for n in group}) == 1, \
                f"--{opt.replace('_', '-')} must list all of {'/'.join(group)} or none (they share one input)"
    model = T.TinyLM(vocab, a["dim"], a["layers"], a["heads"], a["hidden"], a["seq"], a["weights"],
                     kv_heads=a.get("kv_heads"),
                     head=a.get("head", "fp32"), acts=a.get("acts", 8), act_opts={"ste_mode": a.get("ste", "identity"), "ste_k": a.get("ste_k", 2.0)},
                     a8_inputs=tuple(a.get("a8_inputs", [])), rotate=tuple(a.get("hadamard", [])),
                     a8_blocks=tuple(a.get("a8_blocks", [])),
                     kv=(a.get("k_bits", 8), a.get("v_bits", 8), a.get("k_scale", 1.0)),   # as trained
                     attn={"temp": a.get("attn_temp", False), "recent": a.get("kv_recent", 0), "q_bits": 8,
                           "k_unit": False, "sink": a.get("attn_sink", False),
                           "gate": a.get("attn_gate", False)}).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, a


# ---- export: float model -> integers -------------------------------------------------------------------------------

def integerize(model, kind):
    """Integer parameters. Linear weights: sign (binary) or {-1,0,1} (ternary) and m = round(mean|w| / 127 * 2^30)."""
    def lin(m):
        w = m.weight.detach().double()
        s = w.abs().mean(dim=1).clamp(min=1e-5)
        q = (w / s[:, None]).round().clamp(-1, 1) if kind == "ternary" else torch.where(w >= 0, 1.0, -1.0)
        had = getattr(m, "had_blk", 0)
        return {"w": q.long(), "m": torch.round(s / 127 / math.sqrt(had or 1) * 2 ** MSH).long(),
                "acts": getattr(m, "acts", 8), "had": had}

    e = model.emb.weight.detach().double()
    if getattr(model, "head_kind", "fp32") == "int4":   # train.py's int4 levels: e ~ emb_q * emb_m / 2^20 as for int8
        s4 = e.abs().amax(dim=1).clamp(min=1e-5) / 7
        emb_q, emb_m, head_bits = (e / s4[:, None]).round().clamp(-7, 7).long(), torch.round(s4 * 2 ** 20).long(), 4
    elif getattr(model, "head_kind", "fp32") == "int2":   # emb_q = 2c + 1 (odd, -3..3), emb_m = mean|w| / 2
        s2 = e.abs().mean(dim=1).clamp(min=1e-5)
        c = (e / s2[:, None]).floor().clamp(-2, 1)
        emb_q, emb_m, head_bits = (2 * c + 1).long(), torch.round(s2 / 2 * 2 ** 20).long(), 2
    else:
        emax = e.abs().amax(dim=1).clamp(min=1e-8)
        emb_q, emb_m, head_bits = torch.round(e / emax[:, None] * 127).long(), torch.round(emax / 127 * 2 ** 20).long(), 8
    P = {"emb_q": emb_q, "emb_m": emb_m, "head_bits": head_bits,
         "norm_f": torch.round(model.norm.weight.detach().double() * 2 ** QF).long(), "blocks": []}
    for b in model.blocks:
        P["blocks"].append({"n1": torch.round(b.n1.weight.detach().double() * 2 ** QF).long(),
                            "n2": torch.round(b.n2.weight.detach().double() * 2 ** QF).long(),
                            **{k: lin(getattr(b, k)) for k in ("q", "k", "v", "o", "w1", "w3", "w2")}})
        if getattr(b, "tau", None) is not None:                     # --attn-temp: exp(tau) per head in Q16
            P["blocks"][-1]["tq"] = torch.round(b.tau.detach().double().exp() * 2 ** 16).long()
    hd = model.cos.shape[1] * 2
    freq = 1.0 / (10000 ** (np.arange(0, hd, 2) / hd))
    ang = np.outer(np.arange(model.cos.shape[0]), freq)
    P["cos"] = torch.from_numpy(np.round(np.cos(ang) * 2 ** 14).astype(np.int64))
    P["sin"] = torch.from_numpy(np.round(np.sin(ang) * 2 ** 14).astype(np.int64))
    P["heads"] = model.blocks[0].heads
    P["kv_heads"] = model.blocks[0].kv_heads
    return P


# ---- integer forward (whole sequences; the C runs it token by token with a KV cache: same integers) -----------------

def norm_quant(x, g):
    """RMSNorm + int8 quantization: q (int8 values), hmax = max |normalized input| in Q12 (>= 1)."""
    ss = check((x * x).sum(-1), 62, "sum of squares")
    rms = isqrt(ss // x.shape[-1]).clamp(min=1)
    h = (x * g + (1 << (QF - 1))) >> QF
    hm = h.abs().amax(-1).clamp(min=1)
    q = rdiv(127 * h, hm[..., None])
    hmax = ((hm << QF) + rms // 2) // rms
    return q, hmax.clamp(min=1), rms


def hadamard_int(x, n):
    """x times the unnormalized Sylvester Hadamard block of size n (+-1 entries): exact integers; n 0 = no rotation."""
    if not n:
        return x
    H = torch.round(T.hadamard(n).double() * math.sqrt(n)).long().to(x.device)
    return mm(x.reshape(*x.shape[:-1], -1, n), H).reshape(x.shape)


def norm_h(x, g):
    """RMSNorm without the division: h = x * g (Q12) and the integer rms; normalized input = h / rms (Q12)."""
    ss = check((x * x).sum(-1), 62, "sum of squares")
    rms = isqrt(ss // x.shape[-1]).clamp(min=1)
    return (x * g + (1 << (QF - 1))) >> QF, rms


def quant_in(h, L, rms=None):
    """A linear layer's input -> (q, scale): q int8 or +-1, value = q * scale / 127 (Q12; divided by rms if given).
    int8: scale = max|h|; 1 bit: scale = 127 * mean|h|. Rotated first when the layer has a Hadamard block."""
    h = hadamard_int(h, L["had"])
    if L["acts"] == 8:
        hm = h.abs().amax(-1).clamp(min=1)
        q = rdiv(127 * h, hm[..., None])
        scale = hm if rms is None else ((hm << QF) + rms // 2) // rms
    else:
        q = torch.where(h >= 0, 1, -1)
        sa = check(127 * h.abs().sum(-1), 50, "1-bit scale")
        scale = rdiv(sa, h.shape[-1]) if rms is None else rdiv(sa << QF, h.shape[-1] * rms)
    return q, scale.clamp(min=1)


def linear(q, hmax, L):
    acc = mm(q, L["w"].T)
    return check((acc * hmax[..., None] * L["m"] + (1 << (MSH - 1))) >> MSH, 31, "linear output")


def quant8(x):
    m = x.abs().amax(-1).clamp(min=1)
    return rdiv(127 * x, m[..., None]), m


def quant_kv(x, bits):
    """the KV cache at `bits` bits per value, per token and head, kept in quant8's form (x ~ code * m / 127) so the
    attention below is unchanged: 8 = quant8; 4 = codes -7..7 x max / 7; 3 = codes -3..3 x max / 3; 2 = codes -3, -1,
    1, 3 x mean / 2 (train.py's int2 levels); 1 = sign x mean|x| (train.py's 1-bit scale). Experiment only
    (--kv-bits): no C for bits < 8."""
    if bits == 8:
        return quant8(x)
    a = x.abs()
    if bits in (4, 3):
        L = 7 if bits == 4 else 3
        m = a.amax(-1).clamp(min=1)
        return rdiv(L * x, m[..., None]).clamp(-L, L), rdiv(127 * m, torch.full_like(m, L))
    m = rdiv(a.sum(-1), torch.full_like(a[..., 0], a.shape[-1])).clamp(min=1)       # mean |x|, rounded
    if bits == 2:
        c = torch.div(x, m[..., None], rounding_mode="floor").clamp(-2, 1)               # level (2c + 1) mean / 2
        return 2 * c + 1, rdiv(127 * m, torch.full_like(m, 2))
    return torch.where(x >= 0, 1, -1), 127 * m


ATTN_STATS = None   # attn_cut.py sets a list: the share of far keys with p > 0, per attention call

KV_MODE_TAG = {"token": "t", "channel": "c", "qjl": "q", "hadqjl": "h", "rot": "r", "res": "x", "pre": "p", "rotq": "R"}
KV_GROUP = 32    # tokens per group of the per-channel modes (KIVI's group size)


def signed_hadamard(d, blocks, seed, dev):
    """blocks stacked Sylvester Hadamard matrices (d x d, +-1), each times its own random column signs: (blocks d) x d"""
    gen = torch.Generator().manual_seed(seed)
    H = T.hadamard(d).double().sign()
    D = torch.where(torch.rand(blocks, d, generator=gen, dtype=torch.float64) < 0.5, -1.0, 1.0)
    return torch.cat([H * D[i] for i in range(blocks)]).to(dev)


def qjl_rebuild(x, m, had, seed):
    """QJL (2406.03482): store sign(S x) (m bits) and ||x||; the query side sees x_hat = sqrt(pi / 2) / m ||x||
    S^T sign(S x). S Gaussian (had False) or +-1 signed Hadamard blocks (had True: S q with additions only)."""
    d = x.shape[-1]
    if had:
        assert m % d == 0, "--k-mode hadqjl / res: --qjl-m must be a multiple of the head width"
        S = signed_hadamard(d, m // d, seed, x.device)
    else:
        S = torch.randn(m, d, generator=torch.Generator().manual_seed(seed), dtype=torch.float64).to(x.device)
    y = torch.where(x @ S.T >= 0, 1.0, -1.0).double()
    return (math.sqrt(math.pi / 2) / m) * x.norm(dim=-1, keepdim=True) * (y @ S)


def kv_store(x, bits, mode="token", qjl_m=128, keep_first=False, qjl_seed=0):
    """one side of the KV cache (b, h, t, hd) as the attention reads it (quant8's form). "token": quant_kv, exact
    integers. The other modes are experiments that rebuild an integer x_hat and pass it through quant8 (one extra
    int8 rounding): "channel" = quant_kv's levels with one scale per channel and group of KV_GROUP tokens (KIVI; the
    scale of a group sees its later tokens: a slight leak, KIVI keeps the incomplete group in full precision instead);
    "qjl" = 1 bit as QJL: sign(S x) with a fixed Gaussian S (qjl_m x hd) plus ||x||, x_hat = sqrt(pi / 2) / m ||x||
    S^T sign(S x) (float inside: experiment only); "hadqjl" = the same with +-1 signed Hadamard blocks as S; "rot" =
    rotate by an orthonormal signed Hadamard, quant_kv at `bits`, rotate back; "res" = 1 bit per token plus hadqjl
    (qjl_m bits) of what it missed (TurboQuant's residual idea, 2504.19874). keep_first: position 0 stays int8 (the bos / sink token)."""
    if mode == "token" or bits == 8:
        q, m = quant_kv(x, bits)
    elif mode == "channel":
        b, h, t, d = x.shape
        pad = (-t) % KV_GROUP
        g = torch.cat((x, x[:, :, -1:].expand(b, h, pad, d)), 2) if pad else x
        g = g.view(b, h, -1, KV_GROUP, d).transpose(-1, -2)                             # b, h, groups, d, tokens
        c, sc = quant_kv(g, bits)
        xh = rdiv(c * sc[..., None], torch.full_like(c, 127)).transpose(-1, -2).reshape(b, h, -1, d)[:, :, :t]
        q, m = quant8(xh)
    elif mode in ("qjl", "hadqjl"):
        q, m = quant8(qjl_rebuild(x.double(), qjl_m, mode == "hadqjl", qjl_seed).round().long())
    elif mode == "rot":
        R = signed_hadamard(x.shape[-1], 1, qjl_seed, x.device) / math.sqrt(x.shape[-1])  # orthonormal
        y = (x.double() @ R.T).round().long()
        c, sc = quant_kv(y, bits)
        q, m = quant8(((c * sc[..., None]).double() / 127 @ R).round().long())
    elif mode == "res":
        c, sc = quant_kv(x, 1)
        x1 = rdiv(c * sc[..., None], torch.full_like(c, 127))
        q, m = quant8((x1.double() + qjl_rebuild((x - x1).double(), qjl_m, True, qjl_seed)).round().long())
    else:
        raise ValueError(mode)
    if keep_first:
        q0, m0 = quant8(x[:, :, :1])
        q, m = torch.cat((q0, q[:, :, 1:]), 2), torch.cat((m0, m[:, :, 1:]), 2)
    return q, m


def rope(x, C, S):
    x1, x2 = x[..., ::2], x[..., 1::2]
    r1 = (x1 * C - x2 * S + (1 << 13)) >> 14
    r2 = (x1 * S + x2 * C + (1 << 13)) >> 14
    return torch.stack((r1, r2), -1).flatten(-2)


def att_div(hd):
    """The integer score divisor of a head width: the exp-table index is floor(dist x qm / (att_div(hd) << 20)), dist
    in units of 127^2 x 2^24 (int8 q, k in Q12), 128 steps per nat: 127^2 x 2^24 x sqrt(hd) / 128 = (16129 sqrt(hd) / 8)
    << 20, rounded as (isqrt(16129^2 hd) + 4) >> 3 (the same in the C). 64-wide heads: 16129 exactly."""
    return (math.isqrt(16129 * 16129 * hd) + 4) >> 3


def attention(q, k, v, heads, C, S, exp_t, kv=None, tq=None, kv_heads=None):
    b, t, d = q.shape
    kvh = kv_heads or heads
    q = q.view(b, t, heads, -1).transpose(1, 2)                                    # b, h, t, hd
    k, v = (z.view(b, t, kvh, -1).transpose(1, 2) for z in (k, v))
    if kvh != heads:     # grouped-query attention as train.py: every cached head serves heads / kv_heads in a row
        k, v = (z.repeat_interleave(heads // kvh, dim=1) for z in (k, v))      # per-token quantization: the same
    ad = att_div(q.shape[-1])
    kv = kv or {}
    kpre = k
    q, k = rope(q, C[:t], S[:t]), rope(k, C[:t], S[:t])
    qq, qm = quant8(q)
    if kv.get("k_mode") == "pre" and kv.get("k_bits", 8) != 8:   # experiment (KVQuant): per channel BEFORE RoPE
        kq, km = kv_store(kpre, kv["k_bits"], "channel")
        kq, km = quant8(rope(rdiv(kq * km[..., None], torch.full_like(kq, 127)), C[:t], S[:t]))
        if kv.get("keep_first"):
            q0, m0 = quant8(k[:, :, :1])
            kq, km = torch.cat((q0, kq[:, :, 1:]), 2), torch.cat((m0, km[:, :, 1:]), 2)
    elif kv.get("k_mode") == "rotq":     # experiment, chip form of "rot": keys stored as Hk / 8, q rotated once
        Hs = signed_hadamard(k.shape[-1], 1, kv.get("qjl_seed", 0), k.device).long()  # +-1: additions only
        kq, km = quant_kv(rdiv(mm(k, Hs.T), torch.full_like(k, 8)), kv.get("k_bits", 8))
        qr = mm(qq, Hs.T)                                                            # |qr| <= 127 x 64: int16
    else:
        kq, km = kv_store(k, kv.get("k_bits", 8), kv.get("k_mode", "token"), kv.get("qjl_m", 128),
                          kv.get("keep_first"), kv.get("qjl_seed", 0))
    if kv.get("k_scale", 1.0) != 1.0:                                           # experiment: key scale times a factor
        km = (km.double() * kv["k_scale"]).round().long()
    vq, vm = kv_store(v, kv.get("v_bits", 8), kv.get("v_mode", "token"), kv.get("qjl_m", 128), kv.get("keep_first"))
    if kv.get("v_scale", 1.0) != 1.0:                                           # experiment: value scale times a factor
        vm = (vm.double() * kv["v_scale"]).round().long()
    if kv.get("k_mode") == "rotq":       # (Hq) . (Hk / 8) / 8 = q . k: the same units as the int8 scores
        u = rdiv(check(mm(qr, kq.transpose(-1, -2)) * km[..., None, :], 61, "scores"), torch.tensor(8, device=q.device))
    else:
        u = check(mm(qq, kq.transpose(-1, -2)) * km[..., None, :], 61, "scores")   # b, h, t(query), t(key)
    causal = torch.ones(t, t, dtype=torch.bool, device=q.device).tril()
    recent = kv.get("recent", 0)
    if recent:      # experiment (KIVI's residual): the last `recent` keys and values of every query stay int8
        pos = torch.arange(t, device=q.device)
        near = causal & (pos[:, None] - pos[None, :] < recent)
        k8, km8 = quant8(k)
        v8, vm8 = quant8(v)
        u = torch.where(near, check(mm(qq, k8.transpose(-1, -2)) * km8[..., None, :], 61, "scores"), u)
    u = torch.where(causal, u, torch.iinfo(torch.int64).min)
    umax = u.amax(-1, keepdim=True)
    dist = torch.where(causal, umax - u, 0)
    # att_div(hd) << 20 = 127^2 (int8 q, k) * 2^24 (Q12 x Q12) * sqrt(hd) / 128 (exp table step); 64-wide: 16129 << 20
    if tq is None:
        x = check(dist * qm[..., None], 62, "score distance") // (ad << 20)
    else:           # learned temperature: the index in 2^-10 steps, times tq (Q16), then >> 26
        x = check(check(dist * qm[..., None], 62, "score distance") // (ad << 10) * tq.view(1, -1, 1, 1), 62,
                  "tempered distance") >> 26
    # experiment (attn_cut.py): kv["p_cut"] = n drops the keys with p < p_max e^-n (exp-table index >= 128 n)
    cut = EXP_N if kv.get("p_cut") is None else min(EXP_N, round(kv["p_cut"] * 2 ** EXP_Q))
    p = torch.where(causal & (x < cut), exp_t[x.clamp(max=EXP_N - 1)], 0)
    if ATTN_STATS is not None:  # attn_cut.py: keys before the last 32 positions with p > 0, of all of them
        pos = torch.arange(t, device=q.device)
        far = pos[:, None] - pos[None, :] >= 32
        ATTN_STATS.append(((p > 0) & far).sum().item() / (far.sum().item() * b * heads))
    P = p.sum(-1, keepdim=True)
    if recent:
        acc = mm(torch.where(near, 0, p) * vm[..., None, :], vq) + mm(torch.where(near, p, 0) * vm8[..., None, :], v8)
    else:
        acc = mm(p * vm[..., None, :], vq)
    a = rdiv(acc, P * 127)
    return a.transpose(1, 2).reshape(b, t, d)


def forward(P, idx):
    dev = idx.device
    exp_t, sig_t = torch.from_numpy(EXP_TABLE).to(dev), torch.from_numpy(SIG_TABLE).to(dev)
    C, S = P["cos"].to(dev), P["sin"].to(dev)
    x = (P["emb_q"][idx] * P["emb_m"][idx][..., None] + 128) >> 8                     # Q12
    for B in P["blocks"]:
        h, rms = norm_h(x, B["n1"])
        hq, hm = quant_in(h, B["q"], rms)                                                # q, k, v: one input
        q, k, v = (linear(hq, hm, B[n]) for n in ("q", "k", "v"))
        a = attention(q, k, v, P["heads"], C, S, exp_t, P.get("kv"), B.get("tq"), P.get("kv_heads"))
        aq, am = quant_in(a, B["o"])
        x = check(x + linear(aq, am, B["o"]), 31, "residual")
        h, rms = norm_h(x, B["n2"])
        hq, hm = quant_in(h, B["w1"], rms)                                               # w1, w3: one input
        g1, g3 = linear(hq, hm, B["w1"]), linear(hq, hm, B["w3"])
        sig = sig_t[((g1 >> (QF - SIG_Q)) + SIG_N // 2).clamp(0, SIG_N - 1)]
        silu = (g1 * sig + (1 << 14)) >> 15
        f = check((silu * g3 + (1 << (QF - 1))) >> QF, 31, "SwiGLU")
        fq, fm = quant_in(f, B["w2"])
        x = check(x + linear(fq, fm, B["w2"]), 31, "residual")
    hq, hm, rms = norm_quant(x, P["norm_f"])
    z = mm(hq, P["emb_q"].T) * P["emb_m"]
    return z, hm


def float_logits(z, hm):
    """z * hmax / (127 * 2^20 * 2^12): the float logits the integer model stands for (PC loss only)."""
    return z.double() * hm[..., None].double() / (127 * 2.0 ** 20 * 2 ** QF)


def to_device(P, dev):
    if isinstance(P, dict):
        return {k: to_device(v, dev) for k, v in P.items()}
    if isinstance(P, list):
        return [to_device(v, dev) for v in P]
    return P.to(dev) if torch.is_tensor(P) else P


# ---- evaluation ----------------------------------------------------------------------------------------------------

@torch.no_grad()
def int_loss(P, data, seq, n_windows, bsz):
    total, count = 0.0, 0
    usable = min(n_windows, (len(data) - 1) // seq)
    for i in range(0, usable, bsz):
        rows = torch.arange(i, min(i + bsz, usable), device=data.device)
        w = data[rows[:, None] * seq + torch.arange(seq + 1, device=data.device)].long()
        z, hm = forward(P, w[:, :-1])
        logits = float_logits(z, hm)
        total += torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), w[:, 1:].reshape(-1),
                                                   reduction="sum").item()
        count += w[:, 1:].numel()
    return total / count


@torch.no_grad()
def float_argmax_agreement(model, P, data, seq, n_windows, bsz):
    agree, n = 0, 0
    for i in range(0, n_windows, bsz):
        rows = torch.arange(i, i + bsz, device=data.device)
        w = data[rows[:, None] * seq + torch.arange(seq, device=data.device)].long()
        with torch.autocast(data.device.type, dtype=torch.bfloat16):
            fa = model(w).argmax(-1)
        z, _ = forward(P, w)
        agree += (z.argmax(-1) == fa).sum().item()
        n += fa.numel()
    return agree / n


@torch.no_grad()
def generate(P, sp, prompt, n_tokens, seq, dev):
    ids = [sp.bos_id()] + sp.encode(prompt)
    for _ in range(n_tokens):
        z, _ = forward(P, torch.tensor([ids[-seq:]], device=dev))
        nxt = int(z[0, -1].argmax())
        if nxt == sp.bos_id():
            break
        ids.append(nxt)
    return ids


# ---- files for the C check -----------------------------------------------------------------------------------------

def pack_bits(w):
    """Rows of +-1 (binary) -> uint32 words, bit i of word j = input 32*j + i, 1 = +1."""
    b = (w.cpu().numpy() > 0).astype(np.uint8)
    out, n_in = b.shape
    b = np.pad(b, ((0, 0), (0, (-n_in) % 32)))
    return np.packbits(b.reshape(out, -1, 32), axis=-1, bitorder="little").view("<u4").reshape(out, -1)


def head_bits_of(run):
    """4 / 2 if runs/<run>/model.bin holds the int4 / int2 table (version 3 / 4), else 8."""
    with open(os.path.join(run, "model.bin"), "rb") as f:
        return {3: 4, 4: 2}.get(struct.unpack("<2i", f.read(8))[1], 8)


def pack_crumbs(q):
    """int2 rows (odd values -3..3 = 2c + 1, width a multiple of 64) -> bytes: per 64 columns, byte j = c of columns
    j, 16 + j, 32 + j, 48 + j in bits 1:0, 3:2, 5:4, 7:6 (two's complement)."""
    c = ((q.cpu().numpy().astype(np.int64) - 1) // 2) & 3
    r = c.reshape(c.shape[0], -1, 4, 16)
    return (r[:, :, 0, :] | (r[:, :, 1, :] << 2) | (r[:, :, 2, :] << 4) | (r[:, :, 3, :] << 6)).astype(np.uint8) \
        .reshape(c.shape[0], -1)


def pack_nibbles(q):
    """int4 rows (values -7..7, width a multiple of 32) -> bytes: per 32 columns, byte j = column j (low nibble) and
    column 16 + j (high nibble)."""
    v = q.cpu().numpy().astype(np.int64) & 15
    r = v.reshape(v.shape[0], -1, 2, 16)
    return (r[:, :, 0, :] | (r[:, :, 1, :] << 4)).astype(np.uint8).reshape(v.shape[0], -1)


def write_model(P, cfg, path):
    """model.bin: little-endian header of int32 (magic, dims), then the arrays in a fixed order (see tinylm.c). The
    heads field holds kv_heads << 16 | heads with grouped-query attention (kv_heads < heads), else heads (as before)."""
    vocab, dim = P["emb_q"].shape
    blk = P["blocks"][0]
    hidden, layers, seq = blk["w1"]["w"].shape[0], len(P["blocks"]), P["cos"].shape[0]
    # version 2 (any 1-bit input or Hadamard block): int32 acts, had, 0, 0 before each linear layer's weights (16
    # bytes: the weights stay 16-byte aligned for the S3's PIE loads)
    version = 2 if any(B[n]["acts"] != 8 or B[n]["had"] for B in P["blocks"] for n in LINEARS) else 1
    if P.get("head_bits", 8) == 4:  # version 3: version 2 + the int4 table packed (pack_nibbles)
        version = 3
    if P.get("head_bits", 8) == 2:  # version 4: version 2 + the int2 table packed (pack_crumbs)
        version = 4
    with open(path, "wb") as f:
        kvh = P.get("kv_heads") or P["heads"]
        heads_field = P["heads"] if kvh == P["heads"] else kvh << 16 | P["heads"]
        f.write(struct.pack("<8i", 0x4D4C5954, version, vocab, dim, hidden, layers, heads_field, seq))
        if version == 3:
            f.write(pack_nibbles(P["emb_q"]).tobytes())
        elif version == 4:
            f.write(pack_crumbs(P["emb_q"]).tobytes())
        else:
            f.write(P["emb_q"].cpu().numpy().astype(np.int8).tobytes())
        f.write(P["emb_m"].cpu().numpy().astype("<i4").tobytes())
        f.write(P["norm_f"].cpu().numpy().astype("<i4").tobytes())
        f.write(P["cos"].cpu().numpy().astype("<i2").tobytes())
        f.write(P["sin"].cpu().numpy().astype("<i2").tobytes())
        f.write(EXP_TABLE.astype("<u2").tobytes())
        f.write(SIG_TABLE.astype("<u2").tobytes())
        for B in P["blocks"]:
            f.write(B["n1"].cpu().numpy().astype("<i4").tobytes())
            f.write(B["n2"].cpu().numpy().astype("<i4").tobytes())
            for n in LINEARS:
                if version >= 2:
                    f.write(struct.pack("<4i", B[n]["acts"], B[n]["had"], 0, 0))
                f.write(pack_bits(B[n]["w"]).tobytes())
                f.write(B[n]["m"].cpu().numpy().astype("<i4").tobytes())
        if "tq" in P["blocks"][0]:  # trailer: the low-bit KV cache + learned temperature (tinylm.h, main() checks it)
            kv = P["kv"]
            f.write(struct.pack("<4id", 0x424C564B, kv["k_bits"], kv["v_bits"], kv["recent"], kv["k_scale"]))
            f.write(torch.stack([B["tq"] for B in P["blocks"]]).cpu().numpy().astype("<i4").tobytes())


def read_kv_trailer(path, layers, heads):
    """the low-bit KV trailer of a model.bin (write_model), as P["kv"], or None (int8 cache)"""
    n = 24 + 4 * layers * heads
    with open(path, "rb") as f:
        f.seek(0, 2)
        if f.tell() < 32 + n:
            return None
        f.seek(-n, 2)
        tr = f.read(n)
    magic, kb, vb, recent, ks = struct.unpack("<4id", tr[:24])
    if magic != 0x424C564B:
        return None
    return {"k_bits": kb, "v_bits": vb, "k_scale": ks, "recent": recent,
            "tq": np.frombuffer(tr[24:], dtype="<i4").reshape(layers, heads)}


def kv_mismatch(a, kb, vb, k_scale, recent):
    """The cache settings of this run that differ from the model's training (train.py --k-bits / --v-bits / --k-scale /
    --kv-recent): the integer cache takes them from the command line only, so a model trained with a low-bit cache
    and simulated with the defaults gives a loss that is not the model's (a run once wrote intsim_wrong_kv8.json)."""
    trained = {"k-bits": a.get("k_bits", 8), "v-bits": a.get("v_bits", 8), "k-scale": a.get("k_scale", 1.0),
               "kv-recent": a.get("kv_recent", 0)}
    now = {"k-bits": kb, "v-bits": vb, "k-scale": k_scale, "kv-recent": recent}
    return [f"--{k} {now[k]:g} (trained {trained[k]:g})" for k in trained if now[k] != trained[k]]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", help="runs/<weights>_<name>_s<seed>")
    ap.add_argument("--windows", type=int, default=1024, help="validation windows of the run's --seq tokens (same as train.py)")
    ap.add_argument("--export", action="store_true", help="write model.bin and check.bin for the C check")
    ap.add_argument("--kv-bits", type=int, choices=[8, 4, 3, 2, 1], default=8,
                    help="bits of the KV cache (experiment, PC only: see quant_kv); result in intsim_kv<b>.json")
    ap.add_argument("--k-bits", type=int, choices=[8, 4, 3, 2, 1], help="keys only (overrides --kv-bits; see kv_store)")
    ap.add_argument("--v-bits", type=int, choices=[8, 4, 3, 2, 1], help="values only (overrides --kv-bits)")
    ap.add_argument("--k-mode", choices=["token", "channel", "qjl", "hadqjl", "rot", "res", "pre", "rotq"], default="token",
                    help="pre = channel mode on the keys BEFORE RoPE, rotated after (KVQuant 2401.18079); rotq = "
                         "rot as the chip does it: keys stored as H k / 8, the query rotated once (integers)")
    ap.add_argument("--v-mode", choices=["token", "channel"], default="token")
    ap.add_argument("--qjl-m", type=int, default=128, help="--k-mode qjl: bits per key and head")
    ap.add_argument("--qjl-seed", type=int, default=0, help="seed of S (qjl / hadqjl / rot / res)")
    ap.add_argument("--k-scale", type=float, default=1.0,
                    help="multiply the stored key scale (pi / 2 = 1.5708 makes 1-bit keys unbiased for Gaussian data)")
    ap.add_argument("--v-scale", type=float, default=1.0, help="multiply the stored value scale (as --k-scale)")
    ap.add_argument("--kv-recent", type=int, default=0,
                    help="the last N keys and values of every query stay int8 (KIVI's residual window), the rest at --k/v-bits")
    ap.add_argument("--keep-first", action="store_true", help="position 0 of the KV cache stays int8")
    ap.add_argument("--p-cut", type=float, help="attention weights p < p_max e^-n are 0 (attn_cut.py); --export then "
                    "writes check_c<n>.bin for the C built with -DTINYLM_P_CUT=round(128 n)")
    ap.add_argument("--check-windows", type=int, default=4, help="validation windows in check.bin")
    args = ap.parse_args()
    if args.windows < 32 or args.windows % 32:
        ap.error("--windows must be a multiple of 32 (float and integer losses use the same windows)")
    import sentencepiece as spm
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    vocab = torch.load(os.path.join(args.run, "model.pt"), map_location="cpu")["args"].get("vocab", 4096)
    sp = spm.SentencePieceProcessor(model_file=os.path.join(T.DATA, f"tok{vocab}.model"))
    model, a = load_model(args.run, sp.get_piece_size(), dev)
    kind = a["weights"]
    assert kind in ("binary", "ternary"), "the integer model needs quantized weights"
    assert a["dim"] % a["heads"] == 0 and (a["dim"] // a["heads"]) % 2 == 0, "heads of an even width (rotary pairs)"
    P = to_device(integerize(model, kind), dev)
    kb = args.kv_bits if args.k_bits is None else args.k_bits
    vb = args.kv_bits if args.v_bits is None else args.v_bits
    diff = kv_mismatch(a, kb, vb, args.k_scale, args.kv_recent)
    if diff:      # allowed (the no-training cache studies do it on purpose), never silent
        print("WARNING: cache differs from training: " + ", ".join(diff), file=sys.stderr)
    P["kv"] = {"k_bits": kb, "v_bits": vb, "k_mode": args.k_mode, "v_mode": args.v_mode, "qjl_m": args.qjl_m,
               "keep_first": args.keep_first, "qjl_seed": args.qjl_seed, "k_scale": args.k_scale,
               "v_scale": args.v_scale, "recent": args.kv_recent, "p_cut": args.p_cut}
    simple = args.k_bits is None and args.v_bits is None and args.k_mode == args.v_mode == "token" \
        and not args.keep_first and args.k_scale == 1.0 and args.v_scale == 1.0 and not args.kv_recent
    tag = (f"kv{args.kv_bits}" if simple else f"k{kb}{KV_MODE_TAG[args.k_mode]}" + (str(args.qjl_m) if args.k_mode in ("qjl", "hadqjl", "res")
           else "") + (f"s{args.qjl_seed}" if args.qjl_seed else "")
           + (f"g{args.k_scale:g}" if args.k_scale != 1.0 else "")  + f"_v{vb}{args.v_mode[0]}" + (f"g{args.v_scale:g}" if args.v_scale != 1.0 else "")
           + ("_f" if args.keep_first else "") + (f"_r{args.kv_recent}" if args.kv_recent else ""))
    if args.p_cut is not None:
        tag += f"_c{args.p_cut:g}"
    # the C: an int8 KV cache, or (a model trained with --attn-temp) 1-bit keys + 2-bit values + an int8 window
    low_bit_c = (kb, vb) == (1, 2) and args.k_mode == args.v_mode == "token" and args.v_scale == 1.0 \
        and not args.keep_first and args.kv_recent > 0
    if args.export and a.get("attn_temp") and not low_bit_c:
        ap.error("--export with --attn-temp: the C has --k-bits 1 --v-bits 2 --kv-recent N (token modes) only")
    if args.export and not a.get("attn_temp") and \
            ((kb, vb) != (8, 8) or args.k_scale != 1.0 or args.v_scale != 1.0 or args.kv_recent):
        ap.error("--export: the C keeps an int8 KV cache (--kv-bits 8); low-bit only for --attn-temp models")
    val = T.load_split("val", dev, vocab)

    fl = T.evaluate(model, val, a["seq"], args.windows // 32, 32)
    il = int_loss(P, val, a["seq"], args.windows, 16)
    agree = float_argmax_agreement(model, P, val, a["seq"], 64, 16)
    ids = generate(P, sp, "Once upon a time", 120, a["seq"], dev)
    res = {"run": os.path.basename(os.path.normpath(args.run)), "weights": kind, "kv_bits": args.kv_bits, "kv": P["kv"], "kv_tag": tag,
           "trained_kv": [a.get("k_bits", 8), a.get("v_bits", 8), a.get("k_scale", 1.0)],
           "trained_kv_recent": a.get("kv_recent", 0), "cache_differs_from_training": diff, "val_windows": args.windows,
           "val_loss_float": round(fl, 4), "val_loss_integer": round(il, 4),
           "val_perplexity_float": round(math.exp(fl), 3), "val_perplexity_integer": round(math.exp(il), 3),
           "next_token_agreement_float_vs_integer": round(agree, 4), "sample_integer": sp.decode(ids[1:])}
    print(json.dumps(res, indent=2))
    with open(os.path.join(args.run, "intsim.json" if tag == "kv8" else f"intsim_{tag}.json"), "w") as f:
        json.dump(res, f, indent=2)

    if args.export:
        assert kind == "binary", "the C check packs 1-bit weights (ternary: to do)"
        write_model(P, a, os.path.join(args.run, "model.bin"))
        w = val[torch.arange(args.check_windows, device=dev)[:, None] * a["seq"]
                + torch.arange(a["seq"], device=dev)].long()
        z, hm = forward(P, w)
        check = "check.bin" if args.p_cut is None else f"check_c{args.p_cut:g}.bin"
        with open(os.path.join(args.run, check), "wb") as f:
            f.write(struct.pack("<2i", *w.shape))
            f.write(w.cpu().numpy().astype("<i4").tobytes())
            f.write(z.cpu().numpy().astype("<i8").tobytes())
            f.write(hm.cpu().numpy().astype("<i8").tobytes())
            f.write(struct.pack("<2i", len(ids), 1 + len(sp.encode("Once upon a time"))))
            f.write(np.array(ids, dtype="<i4").tobytes())
        print(f"wrote {args.run}/model.bin ({os.path.getsize(os.path.join(args.run, 'model.bin')) / 1e6:.2f} MB)"
              f" and {check}")


if __name__ == "__main__":
    main()
