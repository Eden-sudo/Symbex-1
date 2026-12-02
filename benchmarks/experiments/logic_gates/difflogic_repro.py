"""
difflogic_repro.py -- DiffLogic (Petersen et al., NeurIPS 2022) CIFAR-10 "small" rebuilt in plain PyTorch, to take it
apart: which gates the network learns per layer, and what it loses when the gate set shrinks.

The network (paper sec. 3-4, Table 6, A.1): input = each color value against 3 thresholds (0.25, 0.5, 0.75) -> 9216
bits; 4 layers x 12 000 neurons; each neuron reads 2 inputs fixed at random (never learned) and is a softmax mix of
the gates of the set (16 by default); output = sum of each class's 1 200 last neurons / tau (tau = 1 / 0.03). Adam lr
0.01, batch 100, 200 epochs, no augmentation, weights of the softmax drawn from N(0, 1). Inference: each neuron's most
likely gate (argmax), all Boolean ("hard"). Every two-input gate is c0 + c1 a + c2 b + c3 ab on a, b in [0, 1] (the
paper's real-valued relaxations), so a neuron is (p . C) . (1, a, b, ab): no (batch, neurons, 16) tensor.

Our methodology on top: train = 45 000 of the training images, validation = the other 5 000 (the CDT's split), seeds
42 43 44, the reported number is the LAST epoch's hard validation accuracy (no checkpoint choice). --test scores the
test set (once, only for the full 16-gate replication, to compare with the paper's 51.27 +- 0.26 on test).

    python difflogic_repro.py --seed 42                       # all 16 gates
    python difflogic_repro.py --seed 42 --gates and,or,xor,xnor,nand,nor
    python difflogic_repro.py --seed 42 --epochs 2            # smoke test (file name gets _e2)
    python difflogic_repro.py --model xnor --width 20         # the usual binary MLP on the same 9216 bits
    python difflogic_repro.py --data mnist                    # MNIST small (6 x 8000, binarized at 0.5)
    python difflogic_repro.py --data mnist --wiring xorshift  # wiring a C loop can regenerate from the seed (A)
    python difflogic_repro.py --data mnist --wiring aligned   # word-aligned wiring, 32 neurons per word pair (B)

Writes results/difflogic/<set>_s<seed>.json: per epoch loss, soft / hard train-probe and validation accuracy, and the
gate histogram per layer (argmax counts over the 16 gates, in GATES16 order) and the mean top probability.
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(HERE, "results", "difflogic")

# the 16 two-input gates, paper Table 1 order; each = c0 + c1 a + c2 b + c3 ab
GATES16 = ("false", "and", "a_and_not_b", "a", "not_a_and_b", "b", "xor", "or",
           "nor", "xnor", "not_b", "a_or_not_b", "not_a", "not_a_or_b", "nand", "true")
COEF16 = ((0, 0, 0, 0), (0, 0, 0, 1), (0, 1, 0, -1), (0, 1, 0, 0), (0, 0, 1, -1), (0, 0, 1, 0), (0, 1, 1, -2),
          (0, 1, 1, -1), (1, -1, -1, 1), (1, -1, -1, 2), (1, 0, -1, 0), (1, 0, -1, 1), (1, -1, 0, 0), (1, -1, 0, 1),
          (1, 0, 0, -1), (1, 0, 0, 0))
SETS = {"all": GATES16,                                  # named sets (README table); any comma list of GATES16 names too
        "no_pass": tuple(g for g in GATES16 if g not in ("a", "b", "not_a", "not_b")),
        "sym6": ("and", "or", "xor", "xnor", "nand", "nor"), "andor4": ("and", "or", "nand", "nor"),
        "andor2": ("and", "or"), "xor2": ("xor", "xnor"), "xnor_pass": ("xnor", "a", "b", "not_a", "not_b")}


WIRINGS = ("random", "xorshift", "aligned")


def xorshift32(s):
    """Marsaglia xorshift32 (13, 17, 5) on a Python int; never 0 once nonzero"""
    s ^= (s << 13) & 0xFFFFFFFF
    s ^= s >> 17
    s ^= (s << 5) & 0xFFFFFFFF
    return s


def xorshift_state(seed, layer):
    """the per-layer start state a C loop rebuilds: never 0"""
    return ((seed * 0x9E3779B1 + (layer + 1) * 0x85EBCA6B) & 0xFFFFFFFF) or 1


def wiring_xorshift(n_in, n_out, state):
    """wiring A: each neuron draws its two inputs uniformly, i.i.d., from one xorshift32 stream; an index is
    (s * n_in) >> 32 (no division). C regenerates it with ~10 operations per neuron, 0 bytes stored. Unlike the
    official wiring, an input may be read by no neuron (the README counts how many)."""
    ia, ib = [], []
    for _ in range(n_out):
        state = xorshift32(state)
        ia.append((state * n_in) >> 32)
        state = xorshift32(state)
        ib.append((state * n_in) >> 32)
    return torch.tensor(ia), torch.tensor(ib)


def wiring_aligned(n_in, n_out, gen):
    """wiring B: neurons in groups of 32 (n_out % 32 == 0); group g reads input word u_g (neuron j takes bit j)
    and input word v_g rotated by r_g (neuron j takes bit (j + r_g) % 32). Words are drawn like the official
    wiring (every input word used when 2 * groups >= words); r_g uniform in 0..31, never 0 when u_g == v_g (a
    neuron would read one bit twice). Input bits past n_in (the last word's padding) are the constant 0. Stored:
    u, v (2 B each) + r (1 B) per 32 neurons. Returns ia, ib (indices into the zero-padded input) and u, v, r."""
    if n_out % 32:
        raise SystemExit(f"[X] --wiring aligned: width {n_out} is not a multiple of 32")
    words, groups = (n_in + 31) // 32, n_out // 32
    c = torch.randperm(2 * groups, generator=gen) % words
    c = torch.randperm(words, generator=gen)[c]
    u, v = c[:groups], c[groups:]
    r = torch.randint(0, 32, (groups,), generator=gen)
    same = (u == v) & (r == 0)
    r[same] = 1
    j = torch.arange(32)
    ia = (32 * u[:, None] + j).flatten()
    ib = (32 * v[:, None] + (j + r[:, None]) % 32).flatten()
    return ia, ib, u, v, r


class LogicLayer(torch.nn.Module):
    def __init__(self, n_in, n_out, gates, gen, wiring="random", seed=0, layer=0):
        super().__init__()
        self.wiring, self.pad, self.n_in = wiring, 0, n_in
        if wiring == "random":
            c = torch.randperm(2 * n_out, generator=gen) % n_in      # the official code's random wiring: every input
            c = torch.randperm(n_in, generator=gen)[c]                # used, pairs not neighbors
            ia, ib = c[:n_out], c[n_out:]
        elif wiring == "xorshift":
            ia, ib = wiring_xorshift(n_in, n_out, xorshift_state(seed, layer))
        else:
            ia, ib, u, v, r = wiring_aligned(n_in, n_out, gen)
            self.pad = (-n_in) % 32
            for k, t in (("u", u), ("v", v), ("r", r)):
                self.register_buffer(k, t.clone())
        self.register_buffer("ia", ia.clone())
        self.register_buffer("ib", ib.clone())
        self.register_buffer("coef", torch.tensor([COEF16[GATES16.index(g)] for g in gates], dtype=torch.float32))
        self.register_buffer("idx16", torch.tensor([GATES16.index(g) for g in gates]))
        self.w = torch.nn.Parameter(torch.randn(n_out, len(gates), generator=gen))

    def forward(self, x, hard):
        if self.pad:
            x = F.pad(x, (0, self.pad))
        a, b = x[:, self.ia], x[:, self.ib]
        if hard:
            c = self.coef[self.w.argmax(1)]
        else:
            c = torch.softmax(self.w, 1) @ self.coef
        return c[:, 0] + c[:, 1] * a + c[:, 2] * b + c[:, 3] * a * b

    @torch.no_grad()
    def histogram(self):
        h = torch.zeros(16, dtype=torch.long, device=self.w.device)
        h.index_add_(0, self.idx16[self.w.argmax(1)], torch.ones_like(self.w[:, 0], dtype=torch.long))
        return h.tolist(), torch.softmax(self.w, 1).max(1).values.mean().item()


class LogicNet(torch.nn.Module):
    def __init__(self, gates, gen, n_in=9216, width=12000, layers=4, classes=10, tau=1 / 0.03, wiring="random", seed=0):
        super().__init__()
        dims = [n_in] + [width] * layers
        self.layers = torch.nn.ModuleList(LogicLayer(i, o, gates, gen, wiring, seed, k)
                                          for k, (i, o) in enumerate(zip(dims, dims[1:])))
        self.classes, self.tau = classes, tau

    def forward(self, x, hard=False):
        for layer in self.layers:
            x = layer(x, hard)
        return x.view(x.shape[0], self.classes, -1).sum(2) / self.tau


class _SignSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.where(x >= 0, 1.0, -1.0).to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return g * (x.abs() <= 1).to(g.dtype)


class XnorMLP(torch.nn.Module):
    """the usual binary MLP (SYMBEX's dense recipe): input bits as +-1, layers of 1-bit weights -> BatchNorm -> sign
    (a popcount against a threshold once folded), last layer 1-bit weights -> BatchNorm (per-class scale and offset).
    Latent weights clipped to [-1, 1] after every step (none freezes: the binary_health rule)."""

    def __init__(self, n_in, width, layers, classes):
        super().__init__()
        dims = [n_in] + [width] * layers + [classes]
        self.fc = torch.nn.ModuleList(torch.nn.Linear(i, o, bias=False) for i, o in zip(dims, dims[1:]))
        self.bn = torch.nn.ModuleList(torch.nn.BatchNorm1d(o) for o in dims[1:])

    def forward(self, x, hard=False):
        x = 2 * x - 1
        for k, (fc, bn) in enumerate(zip(self.fc, self.bn)):
            x = bn(F.linear(x, _SignSTE.apply(fc.weight)))
            if k < len(self.fc) - 1:
                x = _SignSTE.apply(x)
        return x

    @torch.no_grad()
    def clip(self):
        for fc in self.fc:
            fc.weight.clamp_(-1, 1)

    def frozen(self):
        return sum((fc.weight.abs() >= 1).sum().item() for fc in self.fc) / sum(fc.weight.numel() for fc in self.fc)


# per dataset: input thresholds (paper: 3 for CIFAR-10, binarized MNIST at 0.5; Fashion-MNIST ours: 3) and the
# paper's "small" logic network (Table 6: CIFAR-10 4 x 12 000, tau 1 / 0.03; MNIST 6 x 8 000, tau 1 / 0.1)
DATA = {"cifar10": dict(thresholds=(0.25, 0.5, 0.75), width=12000, layers=4, tau=1 / 0.03),
        "mnist": dict(thresholds=(0.5,), width=8000, layers=6, tau=1 / 0.1),
        "fashionmnist": dict(thresholds=(0.25, 0.5, 0.75), width=8000, layers=6, tau=1 / 0.1)}


def binarize(x, thresholds=(0.25, 0.5, 0.75)):
    """(N, C, H, W) in [0, 1] -> (N, len(thresholds) * C * H * W) bits: each value against each threshold"""
    t = torch.tensor(thresholds, device=x.device).view(1, -1, 1, 1, 1)
    return (x.unsqueeze(1) > t).float().flatten(1)


def load(seed, with_test, dev, data="cifar10"):
    sys.path.insert(0, os.path.join(REPO, "tools"))
    import cdt
    from torch.utils.data import DataLoader
    cfg = {"data": dict(cdt.DEFAULTS["data"], format=data,
                        directory=os.path.join(REPO, "benchmarks", "data", data)), "training": {"seed": seed}}
    parts = cdt.load_data(cfg)
    out = []
    for ds in parts[:3] if with_test else parts[:2]:
        xs, ys = zip(*[(x, y) for x, y in DataLoader(ds, batch_size=2048, num_workers=4)])
        out.append((binarize(torch.cat(xs).to(dev), DATA[data]["thresholds"]), torch.cat(ys).to(dev)))
    return out


def model_bytes(net):
    """deployed size: logic = 4 bits per neuron (its gate; the wiring comes from the seed, as in the paper); xnor = 1
    bit per weight + an int16 threshold per hidden neuron + int16 scale and offset per class"""
    if isinstance(net, LogicNet):
        return sum(layer.w.shape[0] for layer in net.layers) * 4 / 8
    hidden = sum(bn.num_features for bn in net.bn[:-1])
    return sum(fc.weight.numel() for fc in net.fc) / 8 + 2 * hidden + 4 * net.bn[-1].num_features


def stored_bytes(net):
    """logic only, the wiring counted too (a count, not a chip measurement): random = 32 bits per neuron (two 14-bit
    indices + the 4-bit gate, logic_chip.py's word); xorshift = the 4-bit gates only (C regenerates the wiring);
    aligned = per 32 neurons the gates as 4 masks (16 B) + u, v (2 B each) + r (1 B) = 21 B"""
    n = sum(layer.w.shape[0] for layer in net.layers)
    return {"random": 4 * n, "xorshift": n // 2, "aligned": n // 32 * 21}[net.layers[0].wiring]


def unused_inputs(net):
    """per layer, the share of its inputs no neuron reads (padding bits not counted)"""
    out = []
    for layer in net.layers:
        used = torch.zeros(layer.n_in, dtype=torch.bool, device=layer.ia.device)
        for idx in (layer.ia, layer.ib):
            used[idx[idx < layer.n_in]] = True
        out.append(round(1 - used.float().mean().item(), 4))
    return out


@torch.no_grad()
def accuracy(net, x, y, hard):
    net.eval()
    ok = sum((net(x[i:i + 2000], hard).argmax(1) == y[i:i + 2000]).sum().item() for i in range(0, len(x), 2000))
    net.train()
    return 100.0 * ok / len(x)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gates", default="all", help="'all' or a comma list of: " + ", ".join(GATES16))
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--test", action="store_true", help="score the test set at the end (once; full set only)")
    ap.add_argument("--data", default="cifar10", choices=sorted(DATA))
    ap.add_argument("--model", default="logic", choices=("logic", "xnor"),
                    help="logic = DiffLogic; xnor = the usual binary MLP on the same input bits (XnorMLP)")
    ap.add_argument("--width", type=int, default=0, help="neurons per layer (default: the paper's small for logic)")
    ap.add_argument("--layers", type=int, default=0, help="layers (logic) / hidden layers (xnor); default as width")
    ap.add_argument("--wiring", default="random", choices=WIRINGS,
                    help="logic only: random = the official wiring (stored); xorshift = regenerated from the seed (A); "
                         "aligned = 32 neurons per pair of input words (B)")
    args = ap.parse_args()
    cfg = DATA[args.data]
    gates = SETS.get(args.gates) or tuple(args.gates.split(","))
    if not set(gates) <= set(GATES16) or len(set(gates)) != len(gates):
        raise SystemExit("[X] --gates: 'all' or distinct names of " + ", ".join(GATES16))
    width, layers = args.width or (cfg["width"] if args.model == "logic" else 256), args.layers or (
        cfg["layers"] if args.model == "logic" else 2)
    if args.model == "xnor":
        name = f"xnor_h{width}x{layers}"
    else:
        name = (args.gates if args.gates in SETS else "-".join(gates))
        name += f"_w{width}x{layers}" if (width, layers) != (cfg["width"], cfg["layers"]) else ""
        name += {"random": "", "xorshift": "_wxs", "aligned": "_wal"}[args.wiring]
    if args.model == "xnor" and args.wiring != "random":
        raise SystemExit("[X] --wiring is for --model logic")
    name = ("" if args.data == "cifar10" else args.data + "_") + name + (f"_e{args.epochs}" if args.epochs != 200 else "")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    data = load(args.seed, args.test, dev, args.data)
    (xt, yt), (xv, yv) = data[0], data[1]
    if args.model == "logic":
        net = LogicNet(gates, torch.Generator().manual_seed(args.seed), n_in=xt.shape[1], width=width, layers=layers,
                       tau=cfg["tau"], wiring=args.wiring, seed=args.seed).to(dev)
        lr = 0.01                                          # the paper's: Adam 0.01, constant
        opt, sched = torch.optim.Adam(net.parameters(), lr=lr), None
    else:
        net = XnorMLP(xt.shape[1], width, layers, 10).to(dev)
        lr = 5e-3                                          # the benchmarks' binary recipe: Adam 5e-3 + cosine
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    probe = torch.randperm(len(xt), generator=torch.Generator().manual_seed(0))[:5000].to(dev)
    history, t0 = [], time.time()
    print(f"[difflogic] {name} seed {args.seed}: {len(gates)} gates, train {len(xt)}, validation {len(xv)}, {dev}")
    for ep in range(args.epochs):
        perm = torch.randperm(len(xt), generator=gen, device=dev)
        loss_sum = torch.zeros((), device=dev)
        for i in range(0, len(xt) - 99, 100):
            j = perm[i:i + 100]
            loss = F.cross_entropy(net(xt[j]), yt[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if args.model == "xnor":
                net.clip()
            loss_sum += loss.detach()
        if sched:
            sched.step()
        hist = [layer.histogram() for layer in net.layers] if args.model == "logic" else []
        row = dict(epoch=ep + 1, loss=loss_sum.item() / (len(xt) // 100),
                   train_soft=accuracy(net, xt[probe], yt[probe], False), train_hard=accuracy(net, xt[probe], yt[probe], True),
                   val_soft=accuracy(net, xv, yv, False), val_hard=accuracy(net, xv, yv, True),
                   gates=[h for h, _ in hist], top_prob=[round(p, 4) for _, p in hist])
        if args.model == "xnor":
            row["frozen"] = net.frozen()
        history.append(row)
        print(f"    epoch {ep + 1:3d} | loss {row['loss']:.3f} | train {row['train_soft']:.2f} / {row['train_hard']:.2f} | "
              f"validation soft {row['val_soft']:.2f} hard {row['val_hard']:.2f} | top p {row['top_prob']} | "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
    last = history[-1]
    info = dict(paper="Petersen et al. 2022 (logic) / the usual binary MLP (xnor)", gates=list(gates), seed=args.seed,
                data=args.data, model=args.model, width=width, layers=layers, n_input_bits=xt.shape[1],
                bytes=model_bytes(net), epochs=args.epochs, lr=lr, batch=100, n_train=len(xt), n_validation=len(xv),
                val_hard=last["val_hard"], val_soft=last["val_soft"], train_hard=last["train_hard"],
                gate_names=list(GATES16), history=history, minutes=round((time.time() - t0) / 60, 2))
    if args.model == "logic":
        info.update(wiring=args.wiring, bytes_stored=stored_bytes(net), unused_inputs=unused_inputs(net))
    if args.test:
        xs, ys = data[2]
        info["test_hard"] = accuracy(net, xs, ys, True)
        info["n_test"] = len(xs)
        print(f"    test (hard) {info['test_hard']:.2f} %")
    os.makedirs(OUT, exist_ok=True)
    models = os.path.join(HERE, "runs", "models")              # trained weights for the C export (runs/ is ignored)
    os.makedirs(models, exist_ok=True)
    torch.save(dict(state=net.state_dict(), info={k: v for k, v in info.items() if k != "history"}, gates=list(gates)),
               os.path.join(models, f"{name}_s{args.seed}.pt"))
    path = os.path.join(OUT, f"{name}_s{args.seed}.json")
    json.dump(info, open(path, "w"), indent=1)
    print(f"    -> {path} | validation hard {last['val_hard']:.2f} % (soft {last['val_soft']:.2f})")


if __name__ == "__main__":
    main()
