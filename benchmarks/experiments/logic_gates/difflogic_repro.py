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


class LogicLayer(torch.nn.Module):
    def __init__(self, n_in, n_out, gates, gen):
        super().__init__()
        c = torch.randperm(2 * n_out, generator=gen) % n_in      # the official code's random wiring: every input
        c = torch.randperm(n_in, generator=gen)[c]                # used, pairs not neighbors
        self.register_buffer("ia", c[:n_out].clone())
        self.register_buffer("ib", c[n_out:].clone())
        self.register_buffer("coef", torch.tensor([COEF16[GATES16.index(g)] for g in gates], dtype=torch.float32))
        self.register_buffer("idx16", torch.tensor([GATES16.index(g) for g in gates]))
        self.w = torch.nn.Parameter(torch.randn(n_out, len(gates), generator=gen))

    def forward(self, x, hard):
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
    def __init__(self, gates, gen, n_in=9216, width=12000, layers=4, classes=10, tau=1 / 0.03):
        super().__init__()
        dims = [n_in] + [width] * layers
        self.layers = torch.nn.ModuleList(LogicLayer(i, o, gates, gen) for i, o in zip(dims, dims[1:]))
        self.classes, self.tau = classes, tau

    def forward(self, x, hard=False):
        for layer in self.layers:
            x = layer(x, hard)
        return x.view(x.shape[0], self.classes, -1).sum(2) / self.tau


def binarize(x):
    """(N, 3, 32, 32) in [0, 1] -> (N, 9216) bits: each value against 0.25, 0.5, 0.75"""
    t = torch.tensor([0.25, 0.5, 0.75], device=x.device).view(1, 3, 1, 1, 1)
    return (x.unsqueeze(1) > t).float().flatten(1)


def load(seed, with_test, dev):
    sys.path.insert(0, os.path.join(REPO, "tools"))
    import cdt
    from torch.utils.data import DataLoader
    cfg = {"data": dict(cdt.DEFAULTS["data"], format="cifar10",
                        directory=os.path.join(REPO, "benchmarks", "data", "cifar10")), "training": {"seed": seed}}
    parts = cdt.load_data(cfg)
    out = []
    for ds in parts[:3] if with_test else parts[:2]:
        xs, ys = zip(*[(x, y) for x, y in DataLoader(ds, batch_size=2048, num_workers=4)])
        out.append((binarize(torch.cat(xs).to(dev)), torch.cat(ys).to(dev)))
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
    args = ap.parse_args()
    gates = SETS.get(args.gates) or tuple(args.gates.split(","))
    if not set(gates) <= set(GATES16) or len(set(gates)) != len(gates):
        raise SystemExit("[X] --gates: 'all' or distinct names of " + ", ".join(GATES16))
    name = (args.gates if args.gates in SETS else "-".join(gates)) + (f"_e{args.epochs}" if args.epochs != 200 else "")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    data = load(args.seed, args.test, dev)
    (xt, yt), (xv, yv) = data[0], data[1]
    net = LogicNet(gates, torch.Generator().manual_seed(args.seed)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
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
            loss_sum += loss.detach()
        hist = [layer.histogram() for layer in net.layers]
        row = dict(epoch=ep + 1, loss=loss_sum.item() / (len(xt) // 100),
                   train_soft=accuracy(net, xt[probe], yt[probe], False), train_hard=accuracy(net, xt[probe], yt[probe], True),
                   val_soft=accuracy(net, xv, yv, False), val_hard=accuracy(net, xv, yv, True),
                   gates=[h for h, _ in hist], top_prob=[round(p, 4) for _, p in hist])
        history.append(row)
        print(f"    epoch {ep + 1:3d} | loss {row['loss']:.3f} | train {row['train_soft']:.2f} / {row['train_hard']:.2f} | "
              f"validation soft {row['val_soft']:.2f} hard {row['val_hard']:.2f} | top p {row['top_prob']} | "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
    last = history[-1]
    info = dict(paper="Petersen et al. 2022, CIFAR-10 small (4 x 12000, tau 1/0.03)", gates=list(gates), seed=args.seed,
                epochs=args.epochs, lr=0.01, batch=100, n_train=len(xt), n_validation=len(xv),
                val_hard=last["val_hard"], val_soft=last["val_soft"], train_hard=last["train_hard"],
                gate_names=list(GATES16), history=history, minutes=round((time.time() - t0) / 60, 2))
    if args.test:
        xs, ys = data[2]
        info["test_hard"] = accuracy(net, xs, ys, True)
        info["n_test"] = len(xs)
        print(f"    test (hard) {info['test_hard']:.2f} %")
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{name}_s{args.seed}.json")
    json.dump(info, open(path, "w"), indent=1)
    print(f"    -> {path} | validation hard {last['val_hard']:.2f} % (soft {last['val_soft']:.2f})")


if __name__ == "__main__":
    main()
