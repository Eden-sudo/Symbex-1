"""
har_gates.py -- the gate question of ResNet-8 (README H2) on a 1D network: UniMiB-SHAR, har_ultracompact's BinaryHAR.

The binary convs after the first one (1-bit inputs and weights) count gate(a, w) instead of XNOR(a, w), gate per output
channel (channel j -> gate j mod k), the same arithmetic as gates.GateConv in 1D (no padding: the window is always
cin * k bits). The first conv (8-bit input) and the classifier stay as they are. Training = har_train.train unchanged
(Adam, 100 epochs, checkpoint chosen on the validation subjects, --no-test: the test subjects are never scored);
the run folder gets _g<gates> (har_ultracompact/runs/, gitignored), the summary goes to results/har_gates.json.

    python har_gates.py --archs max,min --gates xnor,xor,and,or,xnor-and,xnor-or,and-or     # 7 sets x 2 x 3 seeds
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
HAR = os.path.normpath(os.path.join(HERE, "..", "..", "conv1d", "har_ultracompact"))
sys.path.insert(0, HAR)
sys.path.insert(0, HERE)
import har_train                                           # noqa: E402
import model as har_model                                  # noqa: E402
from gates import COEFFS, GATES                            # noqa: E402

GATE_SET = ("xnor",)


class GatedHAR(har_model.BinaryHAR):
    """BinaryHAR whose binary-input convs (index >= 1) count gate(a, w); acts "1" only, pool_first off"""
    def forward(self, x):
        x = x.float().transpose(1, 2)
        for j, (kind, i) in enumerate(self.plan):
            if kind == "pool":
                x = F.max_pool1d(x, i)                     # max of +-1 = OR of the bits
                continue
            w = self.convs[i].weight
            if i == 0:
                w = har_model.int8_weights(w) if self.first == "int8" else har_model.sign(w)
                x = self.bns[i](F.conv1d(x / 127, w))
            else:
                x = self.bns[i](gate_conv(x, har_model.sign(w), GATE_SET))
            x = har_model.quantize(x, self.acts)
        return self.fc_bn(F.linear(x.flatten(1), har_model.sign(self.fc.weight)))


def gate_conv(x, w, gate_set):
    """x, w in +-1; returns 2 count - nv with count = sum of gate(a, b) over the window (XNOR: the plain +-1 sum)"""
    a, b = (x + 1) / 2, (w + 1) / 2
    k = w.shape[-1]
    dot = F.conv1d(a, b)
    pa = F.conv1d(a.sum(1, keepdim=True), torch.ones(1, 1, k, device=x.device))
    pw = b.sum((1, 2)).view(1, -1, 1)
    nv = float(w.shape[1] * k)
    c = torch.tensor([COEFFS[GATES.index(gate_set[j % len(gate_set)])] for j in range(w.shape[0])],
                     dtype=x.dtype, device=x.device).t().reshape(4, 1, -1, 1)
    count = c[0] * nv + c[1] * pa + c[2] * pw + c[3] * dot
    return 2 * count - nv


def main():
    global GATE_SET
    ap = argparse.ArgumentParser()
    ap.add_argument("--archs", default="max,min")
    ap.add_argument("--gates", default="xnor,xor,and,or,xnor-and,xnor-or,and-or", help="sets, gates joined by -")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=5e-3)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = [tuple(torch.as_tensor(a, device=dev) for a in har_train.load(s)) for s in ("train", "validation", "test")]
    data = [(x, y.long()) for x, y in data]
    base_name = har_train.run_name
    har_train.BinaryHAR = GatedHAR
    out = os.path.join(HERE, "results", "har_gates.json")
    rows = json.load(open(out)) if os.path.exists(out) else []
    done = {(r["arch"], r["gates"], r["seed"]) for r in rows}
    for arch in args.archs.split(","):
        for gs in args.gates.split(","):
            GATE_SET = tuple(gs.split("-"))
            assert all(g in GATES for g in GATE_SET), gs
            def named(*a, gs=gs, **k):                     # <base>_g<gates>_s<seed>
                n = base_name(*a, **k)
                cut = n.rindex("_s")
                return n[:cut] + f"_g{gs}" + n[cut:]
            har_train.run_name = named
            for s in (int(v) for v in args.seeds.split(",")):
                if (arch, gs, s) in done:
                    continue
                val, _ = har_train.train(arch, "binary", s, args.epochs, args.lr, dev, data, test=False)
                rows.append(dict(arch=arch, first="binary", gates=gs, seed=s, epochs=args.epochs, lr=args.lr,
                                 validation=val, test=None))
                json.dump(rows, open(out, "w"), indent=1)
    for arch in args.archs.split(","):
        for gs in args.gates.split(","):
            v = np.array([r["validation"] for r in rows if r["arch"] == arch and r["gates"] == gs])
            if len(v):
                print(f"{arch:6s} {gs:10s} {v.mean():6.2f} ± {v.std(ddof=1) if len(v) > 1 else 0:.2f}  (n={len(v)})")
    print("->", out)


if __name__ == "__main__":
    main()
