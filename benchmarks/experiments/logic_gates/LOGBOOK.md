# logic_gates logbook

Short dated notes, newest last. Results go to README.md once a rule is applied; this is the working record.

## Dec 1, 2026
- ResNet-8 (CIFAR-10, validation, 3 seeds): fixed gates inside the neuron, xor 71.60 ± 0.82 / xnor 71.35 ± 0.17
  (same), xnor+or 67.91, xnor+and 66.66, xnor+and+or 65.35, or / and+or / and ~57. Gate learned per channel
  (xnor / and / or, straight-through argmax): 65.44 ± 1.09, about a third to a half of the channels pick OR, AND ~0.
  -> in this network, any gate other than xnor / xor costs accuracy.
- DiffLogic CIFAR-10 small rebuilt (4 x 12 000, 16 gates): validation 48.67 ± 0.08, test once 49.24 ± 0.38 (paper
  51.27 ± 0.26). Reduced sets: xnor + pass A / B ties (48.01), no_pass 46.88, and/or 4 46.35, sym6 45.99, and/or
  44.37, xor + xnor alone collapses (10.98: only parities over GF(2)).

## Dec 2, 2026
- Gate network vs the usual binary MLP (XNOR) on the same input bits, same deployed bytes (24 KB counted as in the
  paper: 4 bits per neuron, the wiring not counted). Queue vs_queue.sh running (CIFAR / MNIST / Fashion, 3 seeds).
  Partial, validation: CIFAR logic 48.7 vs XNOR h20 33.1 (XNOR needs h1024, 1.3 MB, for 49.4); MNIST 96.95 vs
  96.88 (s42); Fashion 86.6 / 87.1 vs 86.0 (s42).
- Training now saves the weights (runs/models/<name>_s<seed>.pt); the s42 logic runs of MNIST / Fashion started
  before that change and have no weights (retrain s42 for the chip, or use s43 / s44).
- logic_chip.py (branch exp/logic-chip): export to C, integer simulation, C on the PC and on the chips, every class
  score equal image by image. First C version: one byte per activation, one neuron at a time, weights in flash.
  Smoke models (MNIST, 1 epoch: time and size do not depend on training, accuracy does), 100 validation images,
  100 % equal on every core:

  | core | logic 6 x 8000 | XNOR 784-190-190-10 |
  |---|---|---|
  | ESP32 | 27.63 ms | 1.54 ms |
  | ESP32-S3 | 13.13 ms | 0.53 ms |
  | Pico 2 M33 | 22.57 ms | 3.12 ms |
  | Pico 2 Hazard3 | 23.06 ms | 2.94 ms |

  Flash of the model: logic 192 000 B (32 bits per neuron: two 14-bit input indices + 4-bit truth table) vs XNOR
  25 400 B. The paper's 24 KB leaves out the wiring.
- Agreed plan (Edén), so the comparison is fair (each network at its best on each chip, latency AND throughput):
  1. weights in RAM (`--weights ram`);
  2. bit-sliced C: (A) 32 images per word (the paper's way, throughput), (B) one image, 32 neurons of the same gate
     per word (gathering the inputs is the cost: unknown);
  3. wiring generated on the chip from a seed with a cheap generator (0 bytes of wiring; needs retraining, 3 seeds).
- Step 1, weights in RAM (same smoke models, 100 images, 100 % equal everywhere it ran):

  | core | logic flash -> RAM | XNOR flash -> RAM | XNOR faster (RAM) |
  |---|---|---|---|
  | ESP32 | 27.63 -> does not fit (DRAM 40 KB over) | 1.54 -> 0.61 ms | - |
  | ESP32-S3 | 13.13 -> 3.29 ms (4.0x) | 0.53 -> 0.46 ms | 7.2x |
  | Pico 2 M33 | 22.57 -> 5.30 ms (4.3x) | 3.12 -> 0.82 ms | 6.5x |
  | Pico 2 Hazard3 | 23.06 -> 5.52 ms (4.2x) | 2.94 -> 0.63 ms | 8.8x |

  The logic network is mostly waiting on flash (192 KB read once per image). Next: step 2 (bit-sliced C).
- Step 2, bit-sliced engines (`--engine bits|batch32`, neurons sorted by gate at export, next layer renumbered;
  same smoke model, 100 images, 100 % equal on PC and every core). ms per image (batch32: a call of 32 images / 32;
  its latency is the whole call):

  | core | byte flash / RAM | bits flash / RAM | batch32 flash / RAM (latency) | XNOR flash / RAM |
  |---|---|---|---|---|
  | ESP32 | 27.63 / no fit | 31.02 / no fit | 1.25 / no fit (32.5) | 1.54 / 0.61 |
  | ESP32-S3 | 13.13 / 3.29 | 13.46 / 6.28 | 0.64 / 0.25 (16.9 / 7.1) | 0.53 / 0.46 |
  | Pico 2 M33 | 22.57 / 5.30 | 26.18 / 7.46 | 1.09 / 0.42 (28.8 / 12.1) | 3.12 / 0.82 |
  | Pico 2 Hazard3 | 23.06 / 5.52 | 26.08 / 6.77 | 1.16 / 0.47 (30.7 / 13.3) | 2.94 / 0.63 |

  - bits (one image, 32 neurons per word) is SLOWER than byte everywhere: gathering 64 scattered bits costs more
    than the word operation saves. Dropped.
  - batch32 gives more images per second than XNOR on 7 of 8 core / memory cases (S3 flash the exception), up to
    2.9x (M33 flash), but each answer waits for 32 images (7-33 ms). XNOR was NOT run 32 images at a time: an
    XNOR batch engine (weights read once per 32 images) could gain too; needed before calling batch32 a win.
  - One image (latency): XNOR stays 6.5-9x faster than the best logic engine (byte, RAM).

## 2026-12-02

- Size: in the MNIST logic network 28 of the 32 bits per neuron are wiring (87 %). The wiring is NOT learned:
  `difflogic_repro.py` draws it once from the seed (`randperm`) and keeps it fixed. Plan agreed (Edén: try both,
  collect data; 3 seeds, validation, rule written in the README before training):
  - A. wiring regenerated on the chip from the seed: replace `randperm` with a small generator (xorshift) that C
    repeats bit for bit; ~24 KB for MNIST (count, not measured). Cost to measure: time to regenerate the wiring
    in every inference.
  - B. word-aligned wiring: a group of 32 neurons reads word u and word v rotated by r (neuron j takes bit j);
    gates as 4 masks, out = (~A&~B&T0) | (A&~B&T1) | (~A&B&T2) | (A&B&T3); ~5 bits per neuron, ~30 KB for MNIST
    (count, not measured). Risk: less random wiring may lose accuracy.
  - Also pending: XNOR 32 images at a time (fair partner for batch32).
- Engines for A and B (`logic_chip.py --engine seed|aligned`, MNIST models trained with --wiring xorshift /
  aligned, seed 42 only = a ranking, 100 validation images, 100 % equal to the simulation on PC and every core).
  seed: one image, byte activations, wiring regenerated per neuron (two xorshift32 draws, (s * n_in) >> 32), gates
  4 bits each (24 048 B). aligned: one image, 1-bit activations, per 32 neurons 2 word reads + a rotation + the
  4-mask formula (31 500 B). ms per image, flash / RAM; random (stored wiring) and XNOR h190 from step 2 (smoke models,
  same shapes):

  | core | random byte (192 KB) | A seed (24 KB) | B aligned (31.5 KB) | XNOR h190 (25 KB) |
  |---|---|---|---|---|
  | ESP32 | 27.63 / no fit | 8.64 / 7.63 | 1.86 / **0.57** | 1.54 / 0.61 |
  | ESP32-S3 | 13.13 / 3.29 | 7.02 / 6.89 | 0.59 / **0.41** | 0.53 / 0.46 |
  | Pico 2 M33 | 22.57 / 5.30 | 10.71 / 7.39 | 5.13 / **0.56** | 3.12 / 0.82 |
  | Pico 2 Hazard3 | 23.06 / 5.52 | 11.93 / 8.41 | 5.21 / **0.53** | 2.94 / 0.63 |

  - A fits everywhere and is 1.9-3.2x faster than the stored wiring in flash, but regenerating the wiring is slow:
    worse than byte in RAM on S3 / M33 / Hazard3. A as is: small, not fast.
  - B in RAM is faster than XNOR on all 4 cores (1.07-1.47x); in flash XNOR wins (1.1-1.8x): B reads its words of
    activations at random-ish places and its masks through the flash cache (Pico 2: 16 KB XIP cache) - cause not
    measured apart.
  - Accuracy (validation, 3 seeds): B 96.87 ± 0.16 vs XNOR h190 97.09 ± 0.20 (tie), random 97.03 ± 0.13.
  - Next: Fashion / CIFAR training (running), then B on the chips with 3 seeds; B in flash (masks next to u, v, r
    in one struct per group?) and A in batch32 are ideas, not measured.

- Wiring queue done (Dec 2, validation, 3 seeds): MNIST A 96.65 ± 0.50 / B 96.87 ± 0.16 (random 97.03 ± 0.13);
  Fashion A 86.85 ± 0.36 / B 87.23 ± 0.24 (86.77 ± 0.26); CIFAR A 48.26 ± 0.56 / B 48.45 ± 0.15 (48.67 ± 0.08).
  Rule: A keeps everywhere, B loses on CIFAR by 0.22 (allowed 0.15). Fashion on the chips (s42, 16 runs, 100 / 100
  equal everywhere): A 6.36-12.07 ms flash / 6.94-8.88 RAM; B 0.69-5.33 flash / 0.51-0.67 RAM (7-25 % slower than
  MNIST's B). README: result table, "On the chip", "What is still open".
- ResNet-8 gates + Bop (Edén's exception while at the university; rule in README first). Bug fixed before running:
  Bop skipped GateConv / LearnedGateConv weights (73 728 of 120 704). Validation, 3 seeds: gate xnor + Bop 72.40 ±
  0.52 (= plain Bop 72.49, sanity OK); xnor,or 70.14 ± 0.31 (gap -3.44 -> -2.26: closes part, still loses); learn
  63.34 ± 6.59 (unstable, gap -9.06: no). Next for H2, if wanted: AND / OR with a negated input (2 bits per weight)
  vs ternary at the same bytes; it attacks the cause.
