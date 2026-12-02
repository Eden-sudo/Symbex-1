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

## ResNet-8: each channel learns its gate

**Question (Dec 1, 2026):** the best gate may depend on the architecture, the task and the layer. Above, the gate was
fixed by hand (channel j -> gate j mod k). If training chooses it per channel (as DiffLogic does per neuron), does the
network beat XNOR, and which gate does it pick in each layer?

**What:** `train_gap_study.py --gates learn`: the six block convolutions become `LearnedGateConv`s (`gates.py`). Each
output channel has 3 logits over xnor / and / or (xor, nand, nor are their mirrors with 1-bit weights and BN). The
forward uses the hard choice (argmax: the trained network is the one that would be deployed), the gradient goes
through the softmax (straight-through). Logits start at 0.01 x random normal (no gate favored). Base recipe, as above
(Adam lr 5e-3 + cosine, 150 epochs; the logits are trained by Adam too). The JSON records the choice per block conv
(`gate_choice`).

**Rule (written before training):** learn beats XNOR only if its validation mean exceeds xnor's (71.35 ± 0.17, same
day's run) by more than the larger of the two standard deviations; ties otherwise; the test set is not scored. The
choice per layer is reported as it comes out (the 3 seeds side by side), whatever the accuracy.

```bash
for s in 42 43 44; do python ../training_gap/train_gap_study.py --model binary --gates learn --seed $s & done; wait
# ~19 min each, three at once
```

**Result (Dec 1, validation, 3 seeds; `training_gap/results/train_gap/binary_glearn_s<seed>.json`):** learn
**65.44 ± 1.09 %** (train 66.18 ± 0.90) vs xnor 71.35 ± 0.17: 5.9 points worse, more than either spread. Choice per
block conv at the end (xnor / and / or channels; seeds 42 / 43 / 44):

| block conv | channels | seed 42 | seed 43 | seed 44 | channels on OR (mean) |
|---|---|---|---|---|---|
| 1 | 16 | 13 / 0 / 3 | 10 / 1 / 5 | 9 / 0 / 7 | 31 % |
| 2 | 16 | 8 / 0 / 8 | 12 / 0 / 4 | 10 / 0 / 6 | 38 % |
| 3 | 32 | 25 / 0 / 7 | 21 / 0 / 11 | 21 / 0 / 11 | 30 % |
| 4 | 32 | 21 / 0 / 11 | 16 / 0 / 16 | 11 / 3 / 18 | 47 % |
| 5 | 64 | 29 / 0 / 35 | 32 / 0 / 32 | 34 / 0 / 30 | 51 % |
| 6 | 64 | 34 / 2 / 28 | 35 / 2 / 27 | 34 / 1 / 29 | 44 % |

Start: ~1/3 of each gate per conv (random logits); 25-50 % of the channels end on their starting gate. Per epoch
(`history[].gates`): AND empties in the first ~5-20 epochs in every seed; the xnor / or split is set by epoch ~20
and barely moves afterwards.

**Answer.** Learning the gate per channel does not beat XNOR: it is worse (rule: no). What repeats across the 3 seeds
(a real choice, not the random start): AND is dropped everywhere, OR keeps 30-50 % of the channels, more in the
deeper blocks. But those OR channels cost accuracy: the fixed xnor+or mix (half the channels on OR) gave 67.91 ± 0.91,
and here the network that kept ~40 % on OR fits only ~66 % of train. So the per-channel choice settles in a local
optimum early (straight-through argmax, BN adapted to each channel's gate) instead of moving everything to XNOR,
which is better (a hypothesis that fits the per-epoch numbers; not measured apart: e.g. a temperature schedule or a
soft-then-hard phase as in DiffLogic was not tried). For this network the gate choice is XNOR, now with a learned
control and not by habit.

## Prior work: logic gate networks (read Dec 1, 2026, from the PDFs / arXiv HTML)

Petersen et al., *Deep Differentiable Logic Gate Networks*, NeurIPS 2022 (arXiv:2210.08277), read from the PDF:

- A neuron has 2 fixed random inputs and learns which of the 16 two-input gates it is (softmax over 16, the most
  likely gate at test time); no weights. Class score = count of ones in a group of output neurons (a popcount).
- CIFAR-10 (Table 5 / 9, input at 4 levels per channel = 3 thresholds, or 32 levels = 31 thresholds, no
  augmentation): small 51.27 ± 0.26 % (4 x 12 000 gates), medium 57.39, large 60.78, large x4 62.14 % (5 x 1 024 000
  gates). An MLP on the same 4-level input: 50.79 %.
- Gate set: "in all settings, the more expressive full set of 16 operators performed better" (sec. 4.2, no numbers).
- Gates per layer (sec. 6.5, 4-layer CIFAR model): first layer more AND / NAND / OR / NOR, middle layers more
  pass-through (A, B, not A, not B: "a residual / direct connection"), last layer mostly XOR / XNOR; constants and
  implications rare. Depth: trains up to ~8-10 layers, then vanishing gradients (App. C.1).

Petersen et al., *Convolutional Differentiable Logic Gate Networks*, NeurIPS 2024 oral (arXiv:2411.04732), read from
the arXiv HTML: kernels are trees of 7 gates over a 3 x 3 window and 2 input channels, logical OR pooling, gates
initialized as pass-through ("residual initialization"). CIFAR-10 S 60.38 % (0.40 M gates), M 71.01 % (3.08 M),
L 84.99 % (28.9 M), G 86.29 % (61.0 M); B / L / G use a teacher network and 5-bit inputs from fixed edge filters.
Ablation on L (Table 5): Gaussian instead of residual initialization 76.18 % (-8.8), no OR pooling 81.45 (-3.5),
shallower trees -0.9 to -4.0. No seeds on CIFAR-10, no gate-set ablation.

What it means here: neither paper compares gate sets with variance; both keep the negations in the set, and the
2022 histogram puts XOR / XNOR in the layer that feeds the count, as our ResNet-8 result does. Their speed (9 ns per
image) is an FPGA where a gate is wiring; on a microcontroller random 2-input connections mean single-bit gathers
(ESTIMATE: slower per image than XNOR + popcount on words; not measured).
