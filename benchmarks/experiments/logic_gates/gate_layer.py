"""
gate_layer.py -- one binary layer, different logic gates between its input bits and its weight bits.

The question (Edén, Dec 1): a binary neuron counts XNOR(a, w) over its window and compares the count with a
threshold. What changes if the same stored bits (1-bit weights, 1-bit activations) are read by another gate (AND, OR,
XOR, NAND, NOR), alone or mixed over the neurons of the layer?

The network (Fashion-MNIST, small on purpose so one change is visible):
    784 pixels -> float linear 128 -> BatchNorm -> sign      a in {0, 1}^128   (the input bits)
    gate layer 128 -> 256: count_j = sum_i gate(a_i, w_ji), w in {0, 1}         (the layer under test)
                -> BatchNorm -> sign                                           (threshold per neuron)
    -> float linear 10                                                         (the classifier)
Only the gate layer changes between variants. A mix gives neuron j the gate gates[j % len(gates)].

The counts come from two numbers per neuron, AND = a . w and the input's ones pop(a) (plus pop(w)):
    and  = a.w                  or   = pop(a) + pop(w) - a.w
    xor  = pop(a) + pop(w) - 2 a.w    xnor = n - xor    nand = n - and    nor = n - or
so, algebraically, AND / OR differ from XNOR only by a term in pop(a), and XOR / NAND / NOR are XNOR / AND / OR with
the sign flipped (BatchNorm can absorb it): those three are sanity checks, they should tie their partner.

Variant `fp`: the same layer with float weights and a float dot product (the ceiling of this layer).

Training: Adam 1e-3, cosine, 20 epochs, batch 256, straight-through sign (gradient where |x| <= 1), latent weights
clipped to [-1, 1] (binary_health recorded), seeds 42 43 44, validation = 5000 training images (fixed split); the
test set is not read.

    python gate_layer.py                      # every variant, 3 seeds -> results/gate_layer.json
    python gate_layer.py --variants xnor and --seeds 42
"""
import argparse
import gzip
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from compiler_core.train.health import binary_health, clip_latent  # noqa: E402

GATES = ("xnor", "xor", "and", "nand", "or", "nor")
VARIANTS = {
    "fp": None,
    "xnor": ("xnor",), "xor": ("xor",), "and": ("and",), "nand": ("nand",), "or": ("or",), "nor": ("nor",),
    "xnor+and": ("xnor", "and"), "xnor+or": ("xnor", "or"), "and+or": ("and", "or"),
    "xnor+and+or": ("xnor", "and", "or"), "all6": GATES,
}


def load_fashion(data_dir):
    def read(name, offset):
        path = os.path.join(data_dir, name)
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rb") as f:
            return np.frombuffer(f.read(), np.uint8, offset=offset)
    x = read("train-images-idx3-ubyte", 16).reshape(-1, 784).astype(np.float32) / 255.0
    y = read("train-labels-idx1-ubyte", 8).astype(np.int64)
    perm = np.random.default_rng(0).permutation(len(x))       # fixed split, the same for every variant and seed
    val, tr = perm[:5000], perm[5000:]
    return (x[tr], y[tr]), (x[val], y[val])


def sign01(x):
    """{0, 1} forward, straight-through gradient where |x| <= 1"""
    b = (x >= 0).float()
    return b + (x.clamp(-1, 1) - x.clamp(-1, 1).detach()) * 0.5 - (b - b.detach())


class GateLayer(nn.Module):
    def __init__(self, n_in, n_out, gates):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_out, n_in).uniform_(-0.1, 0.1))
        self.n = n_in
        idx = torch.tensor([GATES.index(gates[j % len(gates)]) for j in range(n_out)])
        self.register_buffer("onehot", F.one_hot(idx, len(GATES)).float())     # (n_out, 6)

    def forward(self, a):
        w = sign01(self.weight)
        dot = a @ w.t()                                      # a . w, AND count
        pa = a.sum(1, keepdim=True)
        pw = w.sum(1)
        n = float(self.n)
        xor = pa + pw - 2 * dot
        orr = pa + pw - dot
        counts = torch.stack([n - xor, xor, dot, n - dot, orr, n - orr], dim=-1)   # GATES order
        return (counts * self.onehot).sum(-1)


class Net(nn.Module):
    def __init__(self, variant, hidden=128, width=256):
        super().__init__()
        self.fc1, self.bn1 = nn.Linear(784, hidden), nn.BatchNorm1d(hidden)
        gates = VARIANTS[variant]
        self.mid = nn.Linear(hidden, width, bias=False) if gates is None else GateLayer(hidden, width, gates)
        self.bn2, self.fc3 = nn.BatchNorm1d(width), nn.Linear(width, 10)

    def forward(self, x, bits=False):
        a = sign01(self.bn1(self.fc1(x)))
        h = sign01(self.bn2(self.mid(a)))
        return (self.fc3(h), h) if bits else self.fc3(h)


def accuracy(net, x, y):
    net.eval()
    with torch.no_grad():
        logits, h = net(x, bits=True)
    net.train()
    always = ((h.mean(0) == 0) | (h.mean(0) == 1)).float().mean().item()   # neurons constant over the split
    return 100.0 * (logits.argmax(1) == y).float().mean().item(), 100.0 * always


def run(variant, seed, data, dev, epochs=20, batch=256, lr=1e-3):
    torch.manual_seed(seed)
    (xt, yt), (xv, yv) = [(torch.tensor(a, device=dev), torch.tensor(b, device=dev)) for a, b in data]
    net = Net(variant).to(dev)
    latent = [net.mid.weight] if VARIANTS[variant] else []
    initial = [w.detach().clone() for w in latent]
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    gen = torch.Generator(device=dev).manual_seed(seed)
    t0 = time.time()
    for _ in range(epochs):
        perm = torch.randperm(len(xt), device=dev, generator=gen)
        for i in range(0, len(xt), batch):
            idx = perm[i:i + batch]
            loss = F.cross_entropy(net(xt[idx]), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            clip_latent(latent)
        sched.step()
    val_acc, constant = accuracy(net, xv, yv)
    train_acc, _ = accuracy(net, xt, yt)
    out = dict(variant=variant, seed=seed, val_acc=round(val_acc, 2), train_acc=round(train_acc, 2),
               constant_neurons=round(constant, 2), minutes=round((time.time() - t0) / 60, 2))
    if latent:
        out["health"] = binary_health(latent, initial)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--data", default=os.path.join(ROOT, "benchmarks", "data", "fashionmnist", "FashionMNIST", "raw"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "gate_layer.json"))
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_fashion(args.data)
    runs = []
    for v in args.variants:
        for s in args.seeds:
            r = run(v, s, data, dev, args.epochs)
            runs.append(r)
            print(f"{v:12s} s{s}  val {r['val_acc']:6.2f}  train {r['train_acc']:6.2f}  "
                  f"constant {r['constant_neurons']:5.1f} %  {r.get('health', '')}", flush=True)
    summary = {}
    for v in args.variants:
        acc = np.array([r["val_acc"] for r in runs if r["variant"] == v])
        summary[v] = dict(mean=round(float(acc.mean()), 2), std=round(float(acc.std(ddof=1)), 2) if len(acc) > 1 else None)
        print(f"{v:12s} {summary[v]['mean']:6.2f} ± {summary[v]['std']}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(dict(epochs=args.epochs, seeds=args.seeds, summary=summary, runs=runs), f, indent=1)
    print("[OK]", args.out)


if __name__ == "__main__":
    main()
