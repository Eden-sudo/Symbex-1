"""
gate_activity.py -- do the OR / AND channels of a gated ResNet-8 carry less information than the XNOR channels?
(analysis only: no training, the validation split, the Bop checkpoints of training_gap --gates)

For every block conv of BoolResNet8 (6 blocks), per output channel, on the seed's validation images:
    ones      share of ones of the channel's bit sign(BN(gate count)), before the OR shortcut
    balance   4 p (1 - p): 1 = half ones, 0 = a constant channel; const = channels with p < 0.05 or p > 0.95
    spread    std of the gate count / window size over images and pixels (a saturated count has a small spread)
    decides   share of positions where the shortcut bit is 0, so the conv bit is the output (OR with 1 masks it)
grouped by the gate each channel uses (fixed: channel j -> gate j mod k; learn: its argmax choice).

    python gate_activity.py                        # the 9 Bop runs (xnor, xnor-or, learn x 3 seeds) -> results/gate_activity.json
    python gate_activity.py --recipe adam --runs DIR   # the 9 Adam gate sets x 3 seeds -> results/gate_activity_adam.json
"""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
GAP = os.path.join(HERE, "..", "training_gap")
sys.path.insert(0, GAP)
sys.path.insert(0, HERE)
import train_gap_study as tg                               # noqa: E402
import gates                                               # noqa: E402

SETS = {"xnor": ("xnor",), "xnor-or": ("xnor", "or"), "learn": ("learn",)}
ADAM_SETS = {"xnor": ("xnor",), "xor": ("xor",), "and": ("and",), "or": ("or",), "and-or": ("and", "or"),
             "xnor-and": ("xnor", "and"), "xnor-or": ("xnor", "or"), "xnor-and-or": ("xnor", "and", "or"),
             "learn": ("learn",)}
SEEDS = (42, 43, 44)
RECIPE = "bop"          # --recipe adam: the Adam checkpoints of every gate set (training_gap/runs/train_gap or --runs)


def suffix():
    return "_bop_g0.0001_t1e-08" if RECIPE == "bop" else ""


def sets():
    return SETS if RECIPE == "bop" else ADAM_SETS


def parse():
    """--recipe bop | adam, --runs DIR: shared by gate_ablation.py; returns the output file name tag"""
    import argparse
    global RECIPE
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", default="bop", choices=("bop", "adam"))
    ap.add_argument("--runs", default="", help="folder of the .pth files (default training_gap/runs/train_gap)")
    a = ap.parse_args()
    RECIPE = a.recipe
    if a.runs:
        tg.RUNS = a.runs
    return "" if RECIPE == "bop" else "_adam"


def channel_gates(conv, gate_set):
    if gate_set == ("learn",):
        return conv.choice()
    return [gate_set[j % len(gate_set)] for j in range(conv.out_channels)]


@torch.no_grad()
def measure(name, seed, dev):
    tg.GATES = sets()[name]
    net = tg.build("binary")
    stem = f"binary_g{name}{suffix()}_s{seed}"
    net.load_state_dict(torch.load(os.path.join(tg.RUNS, stem + ".pth"), map_location="cpu"))
    net.to(dev).eval()
    _, val = tg.load_split(seed)
    xv, yv = tg._to_gpu(val, dev)
    acc = tg._accuracy(net, xv, yv)
    store = {}

    def hook(i):
        def f(blk, inp, out):
            x = inp[0]
            count = blk.conv(x)
            bit = tg.resnet8.sign(blk.bn(count))
            k = blk.conv.kernel_size[0]
            nv = torch.nn.functional.conv2d(torch.ones(1, 1, *x.shape[2:], device=x.device),
                                            torch.ones(1, 1, k, k, device=x.device), None, blk.conv.stride,
                                            blk.conv.padding) * x.shape[1]
            frac = (count + nv) / (2 * nv)                 # the gate count / window size, in [0, 1]
            sc = blk.shortcut(x)
            s = store.setdefault(i, dict(ones=0, n=0, s1=0, s2=0, dec=0))
            s["ones"] += (bit > 0).float().sum((0, 2, 3))
            s["s1"] += frac.sum((0, 2, 3))
            s["s2"] += (frac ** 2).sum((0, 2, 3))
            s["dec"] += (sc < 0).float().sum((0, 2, 3))
            s["n"] += bit.shape[0] * bit.shape[2] * bit.shape[3]
        return f
    hs = [b.register_forward_hook(hook(i)) for i, b in enumerate(net.blocks)]
    for i in range(0, len(xv), 1000):
        net(xv[i:i + 1000])
    for h in hs:
        h.remove()
    blocks = []
    for i, blk in enumerate(net.blocks):
        s, g = store[i], channel_gates(blk.conv, sets()[name])
        p = (s["ones"] / s["n"]).cpu()
        mean = s["s1"] / s["n"]
        spread = (s["s2"] / s["n"] - mean ** 2).clamp_min(0).sqrt().cpu()
        dec = (s["dec"] / s["n"]).cpu()
        per = {}
        for gate in sorted(set(g)):
            idx = torch.tensor([j for j, x in enumerate(g) if x == gate])
            pp = p[idx]
            per[gate] = dict(channels=len(idx), ones=pp.mean().item(), balance=(4 * pp * (1 - pp)).mean().item(),
                             const=((pp < 0.05) | (pp > 0.95)).float().mean().item(),
                             count_mean=mean.cpu()[idx].mean().item(), spread=spread[idx].mean().item(),
                             decides=dec[idx].mean().item())
        blocks.append(per)
    return dict(set=name, seed=seed, val_acc=acc, n_validation=len(xv), blocks=blocks)


def main():
    tag = parse()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = [measure(n, s, dev) for n in sets() for s in SEEDS]
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    out = os.path.join(HERE, "results", f"gate_activity{tag}.json")
    json.dump(rows, open(out, "w"), indent=1)
    for r in rows:
        print(f"{r['set']:8s} s{r['seed']} val {r['val_acc']:.2f}")
        for i, b in enumerate(r["blocks"]):
            print("   block", i, "  ".join(f"{g}: n{v['channels']} ones {v['ones']:.2f} bal {v['balance']:.2f} "
                                         f"const {v['const']:.2f} cnt {v['count_mean']:.2f} spr {v['spread']:.3f} "
                                         f"dec {v['decides']:.2f}" for g, v in b.items()))
    print("->", out)


if __name__ == "__main__":
    main()
