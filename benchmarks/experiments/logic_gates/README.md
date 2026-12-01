# Logic gates inside one binary layer

**Question (Dec 1, 2026):** a binary neuron counts XNOR(activation bit, weight bit) over its window and compares the
count with a threshold. The stored bits stay 1 bit; only the gate that reads them changes. Does another gate (AND, OR,
XOR, NAND, NOR), alone or mixed over the neurons of one layer, change the accuracy, and by how much compared with
the spread between seeds?

**What:** `gate_layer.py`. Fashion-MNIST, 784 -> float 128 -> sign (the input bits) -> **gate layer 128 -> 256**
(1-bit weights, count of gate(a, w), BatchNorm, sign) -> float 10. Only the gate layer changes. A mix gives neuron j
the gate number j mod k. `fp` = the same layer with float weights (its ceiling). Adam 1e-3 + cosine, 20 epochs,
seeds 42 43 44, validation = 5000 training images; the test set is not read.

**What the algebra says before training:** every count is built from a . w (AND) and the ones of the input pop(a):
OR = pop(a) + pop(w) - AND, XOR = pop(a) + pop(w) - 2 AND, XNOR = n - XOR, NAND = n - AND, NOR = n - OR. So AND and OR
differ from XNOR only by a term in pop(a), and XOR / NAND / NOR are XNOR / AND / OR with the sign flipped, which
BatchNorm can absorb: those three are sanity checks.

**Rule (written before training):** two variants differ only if their means differ by more than the larger of their
two standard deviations (3 seeds). Sanity: XOR must tie XNOR, NAND tie AND, NOR tie OR; if one does not, the
experiment is broken and nothing else is read.

```
python gate_layer.py      # 12 variants x 3 seeds -> results/gate_layer.json
```

**Result (Dec 1):** every gate and every mix ties (validation, 3 seeds; results/gate_layer.json):

| variant | validation | | variant | validation |
|---|---|---|---|---|
| fp (float weights) | 88.48 ± 0.25 | | xnor+and | 88.39 ± 0.36 |
| xnor | 88.13 ± 0.07 | | xnor+or | 88.61 ± 0.23 |
| xor / nand / nor (sanity) | 88.31 / 88.30 / 88.26 | | and+or | 88.05 ± 0.32 |
| and | 88.25 ± 0.42 | | xnor+and+or | 88.08 ± 0.17 |
| or | 88.40 ± 0.43 | | all six | 88.15 ± 0.12 |

The sanity checks pass. But this layer is not a bottleneck: the 1-bit layer already ties its float version (88.13
vs 88.48), so no gate had room to help. Hence the second test, where binary loses the most.

## ResNet-8: the gates in the six block convolutions

**What:** `train_gap_study.py --gates G1,G2,...` (training_gap): the six 3x3 convolutions of the blocks of the binary
ResNet-8 x1 become `GateConv`s (`gates.py`); stem, 1x1 shortcut convolutions and classifier stay XNOR. GateConv with
the XNOR gate gives exactly the original layer's output (checked: `torch.equal`), and its six counts were checked
by brute force on a padded window. Recipe `base` (Adam 5e-3 + cosine, 150 epochs), seeds 42 43 44, validation only.
The float twin fits 92 % of the training set, the binary network 72 % (training_gap): here the layers ARE the
bottleneck. Gate sets: xnor (the reference, run again), xor (sanity: must tie xnor), and, or, xnor+and, xnor+or,
and+or, xnor+and+or.

**Rule (written before training):** as above, against the xnor run of the same day: a gate set differs if the means
differ by more than the larger of the two standard deviations; xor must tie xnor or nothing is read.

```
bash ../training_gap/runs/logs/gates_queue.sh     # 24 runs, three lanes
```

**Result (Dec 1, validation, 3 seeds; `training_gap/results/train_gap/binary_g<gates>_s<seed>.json`):**

| gates (channels mixed j mod k) | channels on XNOR | validation | train |
|---|---|---|---|
| xor (sanity) | all (sign flipped) | 71.60 ± 0.82 | 73.01 |
| **xnor (reference)** | all | **71.35 ± 0.17** | 73.11 |
| xnor+or | 1/2 | 67.91 ± 0.91 | 70.06 |
| xnor+and | 1/2 | 66.66 ± 0.50 | 67.81 |
| xnor+and+or | 1/3 | 65.35 ± 1.22 | 66.70 |
| or | 0 | 57.30 ± 0.96 | 58.95 |
| and+or | 0 | 57.12 ± 3.05 | 57.93 |
| and | 0 | 57.03 ± 1.13 | 58.31 |

**Answer.** The sanity check passes (xor ties xnor). No gate set beats XNOR; every set that takes channels away
from XNOR loses by more than the larger sd, and the loss follows the share of channels left off XNOR: half off
-3.4 / -4.7, two thirds off -6.0, all off -14. The training accuracy falls as much as the validation one: the
network fits less, this is capacity, not overfitting. Mixing AND with OR in one layer does not help either (57.1).

**Why (the algebra; a hypothesis that fits the numbers, not measured apart):** with bits in {0, 1}, the AND count
sums only the inputs whose weight bit is 1, and the OR count only grows with the inputs whose weight bit is 0: both
are monotone (excitatory-only) threshold functions, a neuron that cannot say "this input turns me off". XNOR's
+-1 weights can. Fashion-MNIST did not show it because its input bits came from a float layer that gives every
feature in both polarities. This is the gap noted when the idea started: a {0, 1} gate needs its negation, and with
1-bit weights only XNOR / XOR carry it for free. Next test, if wanted: AND / OR on a per-weight negated input
(2 bits per weight) against ternary weights at the same bytes, and gates between two activations.
