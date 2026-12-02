"""
gate_ablation.py -- how much does each kind of channel of a gated ResNet-8 matter? (analysis only, no training)

A channel is switched off by fixing its bit sign(BN(gate count)) to its most frequent value on the validation
images (the OR shortcut stays). For the 9 Bop checkpoints of training_gap --gates, validation accuracy with:
    stuck       the channels with ones < 0.1 % or > 99.9 % off: should cost ~0
    sparse      the channels with ones < 5 % or > 95 % (gate_activity.py's "constant") off
    <g> x16     16 alive channels (not sparse) of gate g, chosen at random over the 6 block convs, off; 10 draws
                (switching off every channel of a gate drops the network to chance: the measure saturates)
The control of the OR channels is the XNOR channels of the same network, same count.

    python gate_ablation.py        -> results/gate_ablation.json (Bop); --recipe adam --runs DIR -> gate_ablation_adam.json
"""
import json
import os
import random

import torch

import gate_activity as ga

tg = ga.tg


@torch.no_grad()
def run(name, seed, dev):
    tg.GATES = ga.sets()[name]
    net = tg.build("binary")
    net.load_state_dict(torch.load(os.path.join(tg.RUNS, f"binary_g{name}{ga.suffix()}_s{seed}.pth"),
                                   map_location="cpu"))
    net.to(dev).eval()
    _, val = tg.load_split(seed)
    xv, yv = tg._to_gpu(val, dev)
    base = tg._accuracy(net, xv, yv)
    ones, sizes = {}, {}

    def count(i):
        def f(m, inp, out):
            ones[i] = ones.get(i, 0) + (out > 0).float().sum((0, 2, 3))
            sizes[i] = out.shape[2] * out.shape[3]
        return f
    hs = [b.bn.register_forward_hook(count(i)) for i, b in enumerate(net.blocks)]
    for i in range(0, len(xv), 1000):
        net(xv[i:i + 1000])
    for h in hs:
        h.remove()
    p = {i: (ones[i] / (len(xv) * sizes[i])).cpu() for i in ones}
    gate = {i: ga.channel_gates(b.conv, ga.sets()[name]) for i, b in enumerate(net.blocks)}
    sparse = {i: [(p[i][j] < 0.05 or p[i][j] > 0.95).item() for j in range(len(gate[i]))] for i in gate}
    stuck = {i: [(p[i][j] < 0.001 or p[i][j] > 0.999).item() for j in range(len(gate[i]))] for i in gate}
    def acc_off(off):                                      # off: {block: [channels]}
        hs = []
        for i, chans in off.items():
            if not chans:
                continue
            idx = torch.tensor(chans, device=dev)
            val_ = torch.where(p[i][chans] >= 0.5, 1.0, -1.0).to(dev).view(1, -1, 1, 1)

            def f(m, inp, out, idx=idx, val_=val_):
                out = out.clone()
                out[:, idx] = val_
                return out
            hs.append(net.blocks[i].bn.register_forward_hook(f))
        a = tg._accuracy(net, xv, yv)
        for h in hs:
            h.remove()
        return a

    def pick(cond):
        return {i: [j for j, g in enumerate(gate[i]) if cond(i, j, g)] for i in gate}
    rows = dict(set=name, seed=seed, val_acc=base)
    for k, flag in (("stuck", stuck), ("sparse", sparse)):
        off = pick(lambda i, j, g, flag=flag: flag[i][j])
        nch = sum(len(v) for v in off.values())
        a = acc_off(off)
        rows[k] = dict(channels=nch, acc=a, drop=base - a)
    for g in sorted({g for i in gate for g in gate[i]}):
        alive = [(i, j) for i in gate for j, gg in enumerate(gate[i]) if gg == g and not sparse[i][j]]
        if len(alive) < 16:
            continue
        draws = []
        for d in range(10):
            off = {}
            for i, j in random.Random(1000 * seed + d).sample(alive, 16):
                off.setdefault(i, []).append(j)
            draws.append(base - acc_off(off))
        rows[f"{g} x16"] = dict(alive=len(alive), drops=draws, drop_mean=sum(draws) / len(draws))
    return rows


def main():
    tag = ga.parse()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = [run(n, s, dev) for n in ga.sets() for s in ga.SEEDS]
    out = os.path.join(ga.HERE, "results", f"gate_ablation{tag}.json")
    json.dump(rows, open(out, "w"), indent=1)
    for r in rows:
        print(r["set"], r["seed"], f"base {r['val_acc']:.2f}", "  ".join(
            f"{k} n{v['channels']} drop {v['drop']:.2f}" if "channels" in v else
            f"{k} (of {v['alive']}) drop {v['drop_mean']:.2f}" for k, v in r.items() if isinstance(v, dict)))
    print("->", out)


if __name__ == "__main__":
    main()
