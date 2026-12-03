# Logic gates inside one binary layer

## Where the idea came from, and what we asked

The work started on November 29-30, 2026, from one question: could a binary network use more logic gates than
XNOR? A search showed that networks of logic gates already exist (Petersen et al., NeurIPS 2022 and 2024; see Prior
work below), so it stayed a hypothesis to test here, with two observations:
- We found no controlled comparison of gate sets (XNOR alone, XNOR + AND, AND + OR, with or without their
  negations) with the spread over seeds.
- A SYMBEX neuron (XNOR + popcount + threshold) is already a threshold function: it can compute the AND of its
  inputs (threshold = n) or their OR (threshold = 1), and the OR pool and OR shortcuts are already gates. So the open
  question is the gate between activation and weight inside the count, and networks built from gates only.

Every test below follows the repository's rules: validation split carved out of training, test set not read, seeds
42 43 44, the rule written before training, the C equal to the integer simulation image by image.

| # | hypothesis | possible results | result |
|---|---|---|---|
| H1 | another gate inside an XNOR layer helps | wins / ties / loses | ties: the algebra predicts it (AND and OR are XNOR plus a term in the input's ones) |
| H2 | in ResNet-8, mixing gates over channels, or learning one per channel, helps | wins / ties / loses | loses (-3 to -14 points, capacity); with Bop xnor,or still -2.3, learn unstable |
| H3 | a network made of gates only (DiffLogic) beats XNOR of the same size | wins / ties / loses, per dataset | wins CIFAR-10 and Fashion-MNIST, ties MNIST (counted without its wiring) |
| H4 | the wiring can cost fewer bytes (A: from the seed, B: word-aligned) without losing accuracy | keeps / loses | MNIST and Fashion-MNIST: both keep it; CIFAR-10: A keeps it, B loses by 0.22 points (rule: 0.15) |
| H5 | on the chip, the gate network is faster than XNOR | faster / same / slower | MNIST: B with weights in RAM faster than XNOR on all 4 cores, in flash slower; Fashion-MNIST: B in RAM 0.51-0.67 ms (one seed: a ranking) |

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

## ResNet-8: do the gates keep their loss with a better recipe (Bop)?

**Question (Dec 2, 2026):** the two sections above lose 3-14 points against XNOR with the base recipe (Adam). Bop
(Helwegen et al. 2019) is the fully binary training fix that gave ResNet-8 the most (+2.5, training_gap). Does it
close the gap of the gate networks, or does it lift XNOR and the gates alike?

**What:** `train_gap_study.py --recipe bop` (gamma 1e-4, tau 1e-8, as training_gap) with `--gates xnor` (sanity: must
tie the plain Bop run, 72.49 ± 0.51), `--gates xnor,or` (the least bad fixed mix) and `--gates learn`, seeds 42 43
44, validation only. Fix found before running: Bop picked its weights by class (BinaryConv / BinaryLinear) and the
GateConv / LearnedGateConv of the six block convs were left out (73 728 of the 120 704 1-bit weights, then trained by
Adam); now they are in. The base-recipe runs above trained every weight with Adam and are not affected; their
training-health shares (flips, frozen) counted only the other layers.

**Rule (written before training):** the gate xnor run must tie the plain Bop run (means within the larger sd), or
nothing is read. For xnor,or and learn, gap = gate set's mean - gate-xnor's mean with the same recipe. Bop closes the
gap if the Bop gap is smaller (in absolute value) than the base gap (xnor,or -3.44, learn -5.91) by more than the
larger sd of the gate set's two runs (base and Bop); otherwise it does not. The test set is not scored.

**Result (Dec 2, validation, 3 seeds; `training_gap/results/train_gap/binary_g<gates>_bop_g0.0001_t1e-08_s*.json`):**

| gate set | base (Adam) | Bop | gap base | gap Bop |
|---|---|---|---|---|
| xnor (sanity; plain Bop 72.49 ± 0.51) | 71.35 ± 0.17 | 72.40 ± 0.52 | - | - |
| xnor,or | 67.91 ± 0.91 | 70.14 ± 0.31 | -3.44 | -2.26 |
| learn | 65.44 ± 1.09 | 63.34 ± 6.59 (70.50, 57.54, 61.98) | -5.91 | -9.06 |

**Answer.** The sanity check passes (gate xnor ties plain Bop). xnor,or: Bop closes part of the gap (1.18 points,
more than the larger sd 0.91) but the mix still loses to XNOR by 2.3 points. learn: no; with Bop it becomes unstable
(57.5 to 70.5 over the seeds, train as low as validation). The channels choose about as with Adam (AND dropped, OR on
30-50 %, more in the deeper blocks): the gate logits are still trained by Adam while the weights go to Bop (a
plausible cause of the spread, not measured apart). With the best fully binary recipe for this network, the gates
still lose to XNOR: Bop lifts both, it does not remove the cause (no negation in AND / OR).

## DiffLogic rebuilt and taken apart (CIFAR-10 small)

**Question (Dec 1, 2026):** DiffLogic says the full set of 16 gates "performed better" than smaller sets, with no
numbers, and shows which gates each layer prefers (sec. 6.5). Rebuilt with our methodology: which gates does each layer
learn, does the network need them all, and what does it lose when the set shrinks?

**What:** `difflogic_repro.py`, plain PyTorch, the paper's CIFAR-10 "small" (Table 6, A.1): 3 thresholds per color
value (9216 input bits), 4 layers x 12 000 neurons with 2 random fixed inputs each, softmax over the gate set, class
sums / tau (1 / 0.03), Adam 0.01, batch 100, 200 epochs, no augmentation; inference with each neuron's most likely
gate (hard). Train 45 000 / validation 5 000 (CDT split), seeds 42 43 44, reported = last epoch's hard validation
accuracy. Per epoch the JSON keeps soft and hard accuracy and the gate histogram per layer.

Sets (fixed before training):

| set | gates | what it tests |
|---|---|---|
| all | the 16 | the replication (test scored once, vs the paper's 51.27 ± 0.26 on test) |
| no_pass | 16 minus a, b, not a, not b | the pass-through gates the middle layers prefer (sec. 6.5) |
| sym6 | and, or, xor, xnor, nand, nor | the classic symmetric gates only |
| andor4 | and, or, nand, nor | monotone gates and their negations |
| andor2 | and, or | monotone only (no negation) |
| xor2 | xor, xnor | parity only (what a 1-bit-weight neuron counts) |
| xnor_pass | xnor, a, b, not a, not b | XNOR plus pass-through |

**Rule (written before training):** a set loses against all if its validation mean is lower by more than the larger
of the two standard deviations; ties otherwise. The test set is scored only for all (the replication). The histograms
are reported as they come out (3 seeds side by side).

```bash
for s in 42 43 44; do python difflogic_repro.py --seed $s --test; done        # all 16 (~33 min each, 3 at once)
for g in no_pass sym6 andor4 andor2 xor2 xnor_pass; do for s in 42 43 44; do python difflogic_repro.py --gates $g --seed $s; done; done
```

**Result (Dec 2, validation hard, 3 seeds; `results/difflogic/<set>_s<seed>.json`):**

| set | gates | validation (hard) | soft | train | vs all (rule) |
|---|---|---|---|---|---|
| all | 16 | **48.67 ± 0.08** | 48.80 ± 0.33 | 63.48 ± 1.09 | test 49.24 ± 0.38 (paper 51.27 ± 0.26) |
| xnor_pass | 5 | 48.01 ± 0.86 | 48.39 ± 0.87 | 57.71 ± 1.41 | ties |
| no_pass | 12 | 46.88 ± 0.57 | 47.14 ± 0.44 | 59.65 ± 0.86 | loses (-1.8) |
| andor4 | 4 | 46.35 ± 0.91 | 46.63 ± 0.91 | 54.21 ± 0.96 | loses (-2.3) |
| sym6 | 6 | 45.99 ± 0.67 | 46.19 ± 0.59 | 57.46 ± 0.61 | loses (-2.7) |
| andor2 | 2 | 44.37 ± 0.76 | 44.40 ± 0.70 | 48.69 ± 1.22 | loses (-4.3) |
| xor2 | 2 | 10.98 ± 0.44 | 10.85 ± 0.30 | 15.82 ± 0.24 | collapses (chance) |

Gates chosen with all 16 (share of the 12 000 neurons per layer, 3 seeds pooled; the rest 4-6 % each):

| gate | layer 1 | layer 2 | layer 3 | layer 4 |
|---|---|---|---|---|
| a, b, not a, not b (each) | 8.2-8.6 | 8.6-8.9 | 9.0-9.3 | 9.1-9.4 |
| xor / xnor | 7.9 / 7.8 | 6.9 / 7.1 | 8.2 / 8.2 | 12.2 / 12.1 |
| and / or | 5.6 / 6.1 | 6.1 / 6.1 | 5.8 / 5.9 | 5.5 / 4.3 |
| false / true | 1.7 / 1.7 | 1.2 / 1.2 | 0.6 / 0.6 | 0.0 / 0.0 |

The neurons do settle on one gate (mean top probability 0.98-0.99 at the end for every set but xor2, 0.77-0.94),
and soft vs hard differ by 0.0-0.4 points: the discretization costs almost nothing.

**Answer.**
- The replication is close but 2 points short on test (49.24 vs 51.27); not explained, candidates not measured apart:
  45 000 training images instead of 50 000, the last epoch instead of an unstated one.
- "The full set performs better" holds against every reduced set but one: **xnor_pass (XNOR + pass-through + their
  negations, 5 gates) ties the 16** (48.01 ± 0.86 vs 48.67 ± 0.08), and it fits train less (57.7 vs 63.5).
- The choice is spread, not concentrated: no gate takes more than ~12 % of a layer. Pass-through (and its negation)
  is the most chosen in every layer, xor / xnor rise in the last layer (as the paper's sec. 6.5 says), and AND / OR
  do not stand out in the first layer here (~6 %).
- xor2 collapses to chance: XOR and XNOR are affine over GF(2), so every neuron of layer 4 is the parity of up to 16
  input bits, a feature that says nothing about an image. xnor_pass is affine too, yet works: pass-through keeps the
  parities short (single bits and pairs). So this network's 48 % is reached by low-order parities of the threshold
  bits summed per class; AND / OR / implications add only ~0.7 points (a reading of the numbers, not measured apart).
- For SYMBEX: a 1-bit-weight neuron is XNOR + pass (weight sign = negation) plus a count and a threshold, which is
  where its nonlinearity comes from; DiffLogic has no count inside the neuron and gets it from AND / OR. The two
  results agree: in ResNet-8 XNOR + count + threshold already covers what the extra gates give.

## Gate network vs the usual binary network (same data, same input bits)

**Question (Dec 2, 2026):** at the same deployed size, does a DiffLogic gate network beat the binary network we
already use (1-bit weights, popcount, threshold), and does the answer hold on other data?

**What:** `difflogic_repro.py --model logic|xnor --data cifar10|mnist|fashionmnist`. Both read the same input bits
(CIFAR-10: 3 thresholds per color value, 9216 bits; MNIST: binarized at 0.5 as in the paper, 784; Fashion-MNIST: 3
thresholds, 2352). logic = the paper's small network (CIFAR 4 x 12 000; MNIST and Fashion 6 x 8 000, tau 1 / 0.1),
16 gates, Adam 0.01 constant (the paper's). xnor = `XnorMLP`: 2 hidden layers of 1-bit weights -> BatchNorm -> sign,
1-bit classifier -> BatchNorm, latent weights clipped to [-1, 1], Adam 5e-3 + cosine (the benchmarks' binary
recipe). Both: 200 epochs, batch 100, seeds 42 43 44, CDT split (CIFAR 45 000 / 5 000, MNIST and Fashion
54 000 / 6 000), last epoch's validation. Size = deployed bytes: logic 4 bits per neuron (its gate; the wiring comes
from the seed, as the paper counts it) = 24 000 B; xnor 1 bit per weight + int16 threshold per hidden neuron + int16
scale and offset per class. Same-size xnor widths: CIFAR h20 (23 235 B), MNIST h190 (~24 170 B), Fashion h77 (~24 000
B); also larger xnor (CIFAR h64 / h256 / h1024, MNIST and Fashion h256) for the accuracy-vs-bytes curve.

**Rule (written before training):** at the same size, one method beats the other if its mean is higher by more than
the larger of the two standard deviations; ties otherwise. The test set is not scored. Chip speed is a later step.

**Result (validation, 3 seeds, mean ± sd; train = 5 000 training images, hard):**

| data | logic (24 000 B counted) | xnor, same size | larger xnor |
|---|---|---|---|
| CIFAR-10 | **48.67 ± 0.08** (train 63.5) | h20 33.78 ± 1.13 (train 60.8) | h64 36.79 ± 1.25 (75 KB), h256 43.83 ± 0.83 (304 KB, train 100), h1024 49.51 ± 0.08 (1.32 MB) |
| MNIST | 97.03 ± 0.13 | h190 97.09 ± 0.20 | h256 97.32 ± 0.26 (35 KB) |
| Fashion-MNIST | **86.77 ± 0.26** | h77 85.70 ± 0.28 | h256 87.48 ± 0.52 (85 KB) |

**Answer:** at the size the paper counts, the gate network wins on CIFAR-10 (+14.9, xnor needs ~55x the bytes to
reach it) and Fashion-MNIST (+1.07 > 0.28), and ties on MNIST. The wide xnor nets fit all of train (100 %) but not
validation: on CIFAR they overfit, the gate network does not (63.5 % train). Caveat found on the chip (branch
exp/logic-chip): the 24 000 B leave out the wiring. Stored, each neuron takes 32 bits (two 14-bit input indices +
its 4-bit gate): 192 000 B for every one of these logic nets. Counted that way, CIFAR still goes to the gate network
(xnor h256, 304 KB: 43.83) but MNIST and Fashion go to xnor (h256 at 35 KB / 85 KB beats logic at 192 KB). Wiring
generated on the chip from a seed (0 B) would restore the first reading: to be measured there.

## Wiring that costs fewer bytes (A: from the seed, B: word-aligned)

**Question (Dec 2, 2026):** stored, the random wiring is 87 % of a gate network's bytes (28 of the 32 bits per
neuron; MNIST 192 000 B). The wiring is never learned. Can a cheaper wiring keep the accuracy?

**What:** `difflogic_repro.py --wiring xorshift|aligned`, everything else as the section above (the paper's small
nets, 16 gates, 200 epochs, seeds 42 43 44, last epoch's validation), on CIFAR-10, MNIST and Fashion-MNIST.
- **A, `xorshift`:** each neuron draws its 2 inputs i.i.d. from one xorshift32 stream per layer (start state from
  the seed and the layer); a C loop regenerates them, so only the 4-bit gates are stored (MNIST 24 000 B, counted).
  Unlike the official wiring, ~13 % of a hidden layer's inputs are read by no neuron (computed, `unused_inputs`).
- **B, `aligned`:** neurons in groups of 32; a group reads one input word as is and one rotated by r (neuron j takes
  bits j and (j + r) % 32), words drawn like the official wiring (all inputs used). Stored per 32 neurons: gates
  as 4 masks (16 B) + 2 word indices + r = 21 B (MNIST 31 500 B, counted). Meant for a word-at-a-time C engine.

**Rule (written before training):** a wiring keeps the accuracy on a dataset if its mean is lower than the random
wiring's (the section above) by no more than the larger of the two standard deviations; otherwise it loses. The
test set is not scored. Speed and bytes on the chip are a later step (exp/logic-chip), only for wirings that keep it.

**Result** (validation, 3 seeds, last epoch, hard inference; results/difflogic/{data_}all_{wxs,wal}_s*.json):

| data | random (192 000 B stored) | A xorshift (24 000 B) | B aligned (31 500 B) |
|---|---|---|---|
| MNIST | 97.03 ± 0.13 | 96.65 ± 0.50 | 96.87 ± 0.16 |
| Fashion-MNIST | 86.77 ± 0.26 | 86.85 ± 0.36 | 87.23 ± 0.24 |
| CIFAR-10 | 48.67 ± 0.08 | 48.26 ± 0.56 | 48.45 ± 0.15 |

**Answer:** by the rule, A keeps the accuracy on all three datasets (on CIFAR-10 only because its own spread is
large: -0.41 within 0.56) and B keeps it on MNIST and Fashion-MNIST and loses on CIFAR-10 by a small margin (-0.22,
the rule allows 0.15). Both cut the stored bytes 6-8x. Against the usual binary MLP at about the same bytes
(section above): Fashion-MNIST A 86.85 ± 0.36 vs XNOR 784-77-77-10 (23 823 B) 85.70 ± 0.28, +1.15; B ties XNOR
256-256 (84 840 B, 87.48 ± 0.52) with 2.7x fewer bytes; MNIST B ties XNOR h190 (25 400 B, 97.09 ± 0.20).

## On the chip: the stored random wiring (engines byte, bits, batch32)

**What:** `logic_chip.py --engine byte|bits|batch32` on 1-epoch MNIST models (time and size do not depend on
training, accuracy does): the gate network 6 x 8000 with its random wiring stored (192 000 B: two 14-bit indices + a
4-bit gate per neuron) and the XNOR MLP 784-190-190-10 (25 400 B). byte: one image, one byte per activation. bits:
one image, 32 neurons of the same gate per word (neurons sorted by gate at export). batch32: 32 images per word
(the paper's way); ms per image = one call of 32 images / 32, its latency is the whole call. 100 validation images,
**all 29 chip runs and 4 PC runs equal to the integer simulation on 100 / 100** (results/chip_smoke/). ms per image, flash / RAM:

| core | byte | bits | batch32 (latency of the call) | XNOR h190 |
|---|---|---|---|---|
| ESP32 | 27.63 / does not fit | 31.02 / does not fit | 1.25 / does not fit (32.5) | 1.54 / 0.61 |
| ESP32-S3 | 13.13 / 3.29 | 13.46 / 6.28 | 0.64 / 0.25 (16.9 / 7.1) | 0.53 / 0.46 |
| Pico 2 M33 | 22.57 / 5.30 | 26.18 / 7.46 | 1.09 / 0.42 (28.8 / 12.1) | 3.12 / 0.82 |
| Pico 2 Hazard3 | 23.06 / 5.52 | 26.08 / 6.77 | 1.16 / 0.47 (30.7 / 13.3) | 2.94 / 0.63 |

- With the wiring stored, the gate network mostly waits on flash (byte 4.0-4.3x faster in RAM) and, one image at a
  time, XNOR is faster than its best engine: 6.5-8.7x in RAM, 7.2-25x in flash. It does not fit the classic ESP32's RAM.
- bits is slower than byte everywhere: gathering 64 scattered bits costs more than the word operation saves.
- batch32 gives more images per second than XNOR in 6 of the 7 cases where both ran (up to 2.9x, M33 flash; loses on the S3 in flash), but every
  answer waits for 32 images, and XNOR was not run 32 images at a time (needed before calling it a win).
- This is why the wiring became the question of the next sections.

## On the chip: wirings A and B (seed 42: a ranking)

**What:** `logic_chip.py --engine seed|aligned` (branch exp/logic-chip). seed: one image, one byte per activation,
the wiring regenerated per neuron from the xorshift stream, gates 4 bits each. aligned: one image, one bit per
activation, per 32 neurons two word reads + a rotation + the 4-mask formula. 100 validation images, weights in flash
and in RAM, ESP32, ESP32-S3, Pico 2 M33 and Hazard3. **All 32 runs: C equal to the integer simulation on 100 / 100
images** (results/chip/{mnist,fashionmnist}_all_w{xs,al}_s42_*.json). ms per image, flash / RAM:

| core | MNIST A | MNIST B | MNIST XNOR h190 ¹ | Fashion A | Fashion B |
|---|---|---|---|---|---|
| ESP32 | 8.64 / 7.63 | 1.86 / 0.57 | 1.54 / 0.61 | 8.02 / 7.60 | 2.03 / 0.67 |
| ESP32-S3 | 7.02 / 6.89 | 0.59 / 0.41 | 0.53 / 0.46 | 6.36 / 6.94 | 0.69 / 0.51 |
| Pico 2 M33 | 10.71 / 7.39 | 5.13 / 0.56 | 3.12 / 0.82 | 10.92 / 7.66 | 4.26 / 0.67 |
| Pico 2 Hazard3 | 11.93 / 8.41 | 5.21 / 0.53 | 2.94 / 0.63 | 12.07 / 8.88 | 5.33 / 0.64 |

¹ XNOR 784-190-190-10 (25 400 B) from the LOGBOOK's step 2, a 1-epoch model (time and size do not depend on
training). The XNOR twins of the Fashion nets were not run on the chips.

Memory of the model (ESP32, from the ELF; the firmware also holds the 100 images and a 64 KB lut16 table, so its
total is not the model's): weights A 24 048 B / B 31 500 B; activations (.bss) A 18.6 KB (bytes) / B 4.6 KB (bits).

- B with the weights in RAM is the fast one: 0.41-0.67 ms on every core, on MNIST faster than XNOR on all four
  (1.07-1.47x). On Fashion-MNIST B ran 7-25 % slower than on MNIST (same shape, other model: the order of gates and
  words changes; not measured apart), so a B vs XNOR verdict needs 3 seeds and the XNOR twin on the chip.
- In flash XNOR wins (1.1-1.8x on MNIST): cause not measured apart (B reads activation words at scattered places and
  its masks through the flash cache).
- A is small but slow (6-12 ms): regenerating the wiring costs more than it saves.
- One odd point: ESP32-S3, A, Fashion-MNIST: RAM 6.94 ms slower than flash 6.36 ms (MNIST the reverse, 6.89 vs
  7.02). Not understood.

## ResNet-8: do the OR / AND channels carry less information? (analysis, no training)

**Question (Edén, Dec 2):** do the gate channels get in the way of the network's channels (and do dead channels matter)? **What:** `gate_activity.py`
loads the 9 Bop checkpoints above (validation accuracy reproduced: 72.40 / 70.14 / 63.34 %) and measures, per block
conv channel and on the seed's validation images: the share of channels whose bit is almost constant (ones < 5 % or
> 95 %), the balance 4p(1-p) of the bit, and the gate count / window size (mean and spread). Channel-weighted over
the 6 blocks and 3 seeds (results/gate_activity.json):

| model | gate | channels | constant | balance | count / window | spread |
|---|---|---|---|---|---|---|
| xnor | XNOR | 672 | 1.6 % | 0.48 | 0.50 | 0.045 |
| xnor,or | OR | 336 | 10.4 % | 0.50 | 0.76 | 0.029 |
| xnor,or | XNOR | 336 | 3.6 % | 0.49 | 0.52 | 0.043 |
| learn | AND | 33 | 27.3 % | 0.29 | 0.12 | 0.032 |
| learn | OR | 254 | 15.0 % | 0.51 | 0.75 | 0.029 |
| learn | XNOR | 385 | 6.0 % | 0.49 | 0.52 | 0.045 |

Here "constant" = ones < 5 % or > 95 %: the test below shows most of those channels are sparse, not dead.

**Test (gate_ablation.py, results/gate_ablation.json):** switch channels off (bit fixed to its most frequent value,
the OR shortcut kept) and measure the validation drop. Switching off every channel of a gate drops the net to
chance (saturated), so 16 alive channels at random over the 6 block convs, 10 draws, mean drop in points:

| model | stuck channels (< 0.1 % ones) off | sparse (< 5 %) off | 16 OR off | 16 XNOR off |
|---|---|---|---|---|
| xnor (3 seeds) | 0-1 ch: 0.00 | 3-4 ch: -0.20 / 1.46 / 0.32 | - | 6.64 / 6.72 / 5.10 |
| xnor,or | 1-2 ch: 0.00 | 11-22 ch: 3.72 / 3.18 / 4.00 | 4.66 / 6.83 / 6.63 | 9.84 / 11.53 / 11.31 |
| learn | 5-13 ch: 0.00 / 0.00 / 0.06 | 16-30 ch: 2.96 / 1.56 / 9.60 | 5.35 / 6.65 / 12.91 | 8.16 / 5.05 / 12.39 |

**Answer:** the truly dead channels do not interfere (switching them off costs 0, as in test_math's fragility
study), and there are few (0-2 per net; learn 5-13 of 336 = wasted width). The sparse channels do carry
information (1.6-9.6 points). What changes is the value of an OR channel: in xnor,or, 16 OR channels off cost about
half of 16 XNOR channels (5.0-6.8 vs 9.8-11.5 points, all 3 seeds), and the XNOR channels of that net matter more
than in the plain xnor net (5.1-6.7). The OR count is saturated (3/4 of the window, ~35 % less spread), so an OR
channel says less: the gated net has fewer useful channels, which fits the capacity loss of the binary ResNet-8
(training_gap). learn is mixed (seed 43 and 44 unstable). Not measured: whether AND / OR plus their negations fix it
(a retraining, after the freeze).

**The same two analyses on the 9 Adam gate sets (H2's checkpoints, 3 seeds, `--recipe adam`;
results/gate_activity_adam.json, gate_ablation_adam.json; validation accuracy reproduced):**

| set | val % | sparse channels (< 5 % ones) | stuck channels off | 16 AND / OR off | 16 XNOR / XOR off |
|---|---|---|---|---|---|
| xnor | 71.4 | 1.5 % | 0.00 | - | 7.4 / 9.5 / 6.5 |
| xor | 71.6 | 1.2 % | 0.00 | - | 6.3 / 6.6 / 8.0 |
| and | 57.0 | 15 % | 11-16 ch: 0.00 | 5.3 / 3.8 / 7.5 | - |
| or | 57.3 | 36 % | 21-23 ch: 0.00 | 6.0 / 4.2 / 8.0 | - |
| and,or | 57.1 | 17 % | 0.00 | and 7.8 / 3.4 / 5.3, or 9.7 / 6.3 / 7.4 | - |
| xnor,and | 66.7 | and 4 %, xnor 0.6 % | 0.00 | 7.7 / 5.1 / 7.4 | 15.4 / 14.0 / 11.1 |
| xnor,or | 67.9 | or 9 %, xnor 1.5 % | 0.00 | 8.7 / 6.2 / 7.6 | 15.2 / 11.2 / 17.1 |
| xnor,and,or | 65.3 | and 5 %, or 11 %, xnor 0.9 % | 0.00 | and 6.6 / 4.3 / 5.9, or 5.0 / 7.9 / 12.2 | 14.1 / 17.2 / 18.5 |
| learn | 65.4 | or 16 %, xnor 3 % | 0.00 | or 3.8 / 10.3 / 7.5 | 8.6 / 12.0 / 10.0 |

The picture holds for every set: XOR = XNOR (the weight sign mirrors it); stuck channels never cost anything
(but AND-only / OR-only nets have 11-23 of 336, wasted width); in every mixed net and every seed, 16 AND / OR
channels off cost less than 16 XNOR (about half), and the XNOR channels of mixed nets matter more (11-18 points)
than in the plain xnor net (6.5-9.5). The more AND / OR channels, the lower the accuracy.

## HAR 1D: does the ResNet-8 gate result hold on a 1D network? (rule written before training, Dec 2)

**Question (Edén):** is what we saw in ResNet-8 (AND / OR channels worth less, the more of them the lower the
accuracy) also true for a 1D convolution? **What:** `har_gates.py`: UniMiB-SHAR, har_ultracompact's fully binary
networks max (32 channels) and min (4 channels), the convs after the first one count gate(a, w) per output channel
(channel j -> gate j mod k), the first conv and the classifier unchanged. Same recipe as har_train.py (Adam, 100
epochs, checkpoint on the validation subjects), seeds 42 43 44, test subjects NOT scored. Sets: xnor (control; checked
identical to BinaryHAR's output), xor, and, or, xnor,and, xnor,or, and,or.

**Rule (fixed before the runs):** the ResNet-8 result holds on HAR if, on both networks, (1) xor ties xnor (means
within the larger sd) and (2) every set with AND or OR is below xnor by more than the larger sd. If (2) fails on a
network, the answer for that network is "AND / OR do not hurt there".

**Result (validation %, mean ± sd over 3 seeds, results/har_gates.json; gap to xnor in brackets):**

| set | max (32 ch) | min (4 ch) |
|---|---|---|
| xnor | 69.51 ± 1.14 | 45.42 ± 2.46 |
| xor | 68.89 ± 0.68 (-0.62) | 44.88 ± 2.06 (-0.54) |
| and | 63.93 ± 1.07 (-5.58) | 38.27 ± 5.74 (-7.15) |
| or | 63.98 ± 1.17 (-5.53) | 41.58 ± 6.40 (-3.84) |
| xnor,and | 67.31 ± 0.35 (-2.20) | 41.71 ± 5.06 (-3.71) |
| xnor,or | 66.77 ± 1.62 (-2.74) | 45.54 ± 3.18 (+0.12) |
| and,or | 63.56 ± 1.47 (-5.95) | 43.46 ± 1.31 (-1.96) |

**Answer (by the rule):** on **max** the ResNet-8 result holds: xor ties xnor, and every set with AND or OR is below
xnor by more than the larger sd (-2.2 to -6.0), the mixed sets losing less than the pure ones, as in ResNet-8. On
**min** (4 channels) only xor-ties and AND alone pass; or, xnor,and, xnor,or and and,or do not lose by more than the
sd, so by the rule the answer for min is "AND / OR do not hurt there". Note: min's seeds spread 1.3-6.4 points, so
this network cannot resolve gaps of 2-4 points with 3 seeds (all means but xnor,or are still below xnor).


## What is still open

| next step | possible results |
|---|---|
| B on the chips with seeds 43 and 44, and the XNOR twins of the same bytes on the chip | B faster / ties / slower than XNOR (a result, not a ranking) |
| not run yet on the chips: CIFAR-10 (A, B, XNOR), Fashion-MNIST with the random wiring | same picture as MNIST / not |
| B in flash (masks next to u, v, r in one struct per group) | closes the flash gap / does not |
| A and XNOR 32 images at a time (batch32 for both) | throughput gain for both / only for gates |
| residual (pass-through) initialization, as the 2024 paper | deeper nets train / no gain |
| a convolutional gate network on the chip (the 2024 paper's kernels) | gets near ResNet-8 binary (73-77 %) / stays at MLP level (~48 %) |
| more architectures and tasks (HAR 1D, ECG) | gates help where XNOR loses / do not |

Gates in the CDT only once a result holds over 3 seeds on the chip. Today a gate network beats the binary MLP at the
same bytes, not the binary ResNet-8 (CIFAR-10 48.7 % vs 73-77 %).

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
(measured here: with random wiring 6.5-9x slower per image than XNOR; with the word-aligned wiring B and the weights
in RAM, as fast or faster; see "On the chip" above).
