# mlp_fashion -- binary MLP vs. INT8, INT4 and INT2 on the ESP32-S3 (Fashion-MNIST)

**Sized for binary, a SYMBEX MLP (784-128-512-10) runs in 0.15 ms on the ESP32-S3 with its weights in flash: 75x
faster than the official INT8 model of the same network (TensorFlow Lite Micro, 11.45 ms), with 24 KB of flash
instead of 187 KB.** That is the vertical engine, built for the S3; the standard engine runs it in 0.28 ms (41x) with
4.7 KB of RAM. With the weights in RAM SYMBEX is also the fastest on the S3: 0.15 ms, 2.5x faster than TFLite (0.375
ms) and 1.6-1.7x faster than Espressif's own kernels, ESP-DL (0.251 ms) and ESP-NN called directly (0.255 ms), which
need about 5x more RAM. It classifies Fashion-MNIST at 87.5 %; INT8 QAT of the same network, at 90.0 %. Every result
on the chip is identical, image by image, to the integer simulation of its method. Section 0 has every precision, FP32
to binary, on four chips (December 9, 2026; SYMBEX measured again on December 11-12 with the faster uint8 first layer
of `lib_symbex`).

What this benchmark shows, in short:

- **Speed and memory: SYMBEX wins.** With the weights in flash (how a model is usually deployed), every binary model is
  faster than INT8, INT4 and INT2, and needs less flash.
- **Accuracy per byte: low-bit integers win.** INT2 QAT is 1.0-1.6 points more accurate than a binary model of about
  the same size. INT8 QAT is 1.7-2.4 points above the binary ones (labels only).
- **Where the width goes matters more than how much there is.** A narrow first layer and wide binary layers give almost
  the accuracy of the benchmark's x2 model, 13x faster.

## 0. From FP32 to binary, one step at a time (December 9, 2026)

One network, **784-128-512-10**, at every precision: FP32, INT8, INT4, INT2 and binary (SYMBEX). Every model starts
from the same FP32 file (sha256 `86a2c405...`) and uses the same recipe (15 epochs, seeds 42, 43, 44, labels only, the
same 54,000 / 6,000 training / validation split). Every precision runs on the chips, and every chip result is
identical, image by image, to the PC's (TFLite interpreter, or the integer simulation of the method).

All chip runs on December 9, 2026: espressif32 7.1.3 (ESP-IDF 6.1, gcc 15.2.0) and raspberrypi 1.20.0; each result
file records its date, commit, PlatformIO packages and clock. Times are medians per image, in ms. *Flash* = the model
read from flash (how a model is usually deployed); *RAM* = the model copied into RAM (the fastest case, when it fits).
Memory: *model* = the weights and constants; *RAM* = what the chip uses while it runs (buffers, input, stack, tables,
and the model itself in the RAM column).

### Accuracy (PC, 3 seeds, mean +- sd)

| Precision | Tool | Validation | Test |
|---|---|---|---|
| FP32 | PyTorch (one model: the starting point) | 88.75 | 88.92 |
| INT8 QAT | Brevitas (`tools/lowbit`) | 90.17 ± 0.20 | 89.97 ± 0.04 |
| INT4 QAT | Brevitas | 90.18 ± 0.27 | 89.84 ± 0.08 |
| INT2 QAT | Brevitas | 89.31 ± 0.24 | 88.77 ± 0.23 |
| Binary, SYMBEX | the CDT | 87.91 ± 0.38 | 87.51 ± 0.18 |

INT8 TFLite (the official converter, post-training, no seeds): 88.60 % on the 1,000 validation images the chips run
(FP32 TFLite: 88.50 % on the same images). Post-training quantization without retraining (test): INT8 88.83, INT4
88.50, INT2 57.39 % (INT2 needs QAT). INT8 ESP-DL (esp-ppq post-training, calibrated on 1,000 training images,
section 2): validation 88.68, test 88.93 %. Files: `results/studies/lowbit_h128_512_nodistill.json`,
`results/sizing/reproduce_2026-12-09/`, `results/<chip>/tflite_*_h128_512*.json`, `results/tflite/reproduce_2026-12-09/`.

### 1. FP32 (the reference)

TensorFlow Lite Micro, float kernels (`fashion_tflite.py --float`). The model does not fit in RAM on any of these chips.

| Chip | Flash | Model | RAM |
|---|---|---|---|
| ESP32-S3 | 45.363 | 672.5 KB | 4.2 KB |
| ESP32 | 90.230 | 672.5 KB | 4.2 KB |
| Pico 2, Cortex-M33 | 69.681 | 672.5 KB | 4.3 KB |
| Pico 2, Hazard3 | 182.571 | 672.5 KB | 4.2 KB |

### 2. INT8

Two implementations. **TFLite Micro**, the official toolchain (`fashion_tflite.py`; ESP-NN kernels on the ESP32s,
CMSIS-NN on the M33, reference kernels on Hazard3), and **ESP-NN called directly** (`tools/lowbit`: our C on
Espressif's INT8 kernels, no interpreter; ESP32s only).

| Chip | TFLite flash | TFLite RAM | ESP-NN flash | ESP-NN RAM | Model | RAM (flash / RAM) |
|---|---|---|---|---|---|---|
| ESP32-S3 | 11.453 | 0.375 | 11.289 | 0.255 | 187.0 / 174.6 KB | 6.7 / 194 KB; 3.1 / 177.7 KB |
| ESP32 | 31.095 | does not fit | 30.506 | does not fit | 187.0 / 174.6 KB | 6.7 KB; 2.8 KB |
| Pico 2, Cortex-M33 | 31.347 | 2.897 | -- | -- | 187.0 KB | 6.7 / 194 KB |
| Pico 2, Hazard3 | 37.532 | 9.613 | -- | -- | 187.0 KB | 6.7 / 194 KB |

**Kernel library versions.** TFLite Micro and ESP-NN run Espressif's esp-nn kernels, and esp-nn got faster between
our measurements: on the ESP32-S3 with the model in RAM, TFLite INT8 runs in **0.893 ms with esp-nn 1.4.1** (the
version of the October tables) and **0.375 ms with esp-nn 1.6.0** (these tables), same firmware, same model, both
equal to the PC interpreter on 1,000 images (`results/s3/tflite_s3_h128_512_espnn1.4.1_ram.json`). esp-nn 1.6.0
reads each weight row once instead of twice on the S3 (its changelog: "one-pass s8 kernel with the input offset in
the MAC"); with the weights in flash the gain is small (11.7 -> 11.45 ms), because reading flash sets the time there.
Measured again with esp-nn 1.4.1 on December 9, the October numbers come back (TFLite INT8, ms, 1,000 images, 100 %
equal to the PC interpreter; `results/{esp32,s3}/*_espnn1.4.1*.json`):

| Case | October 2026 | esp-nn 1.4.1 (Dec 9) | esp-nn 1.6.0 (Dec 9) |
|---|---|---|---|
| ESP32-S3, model in RAM | 0.887 | 0.893 | **0.375** |
| ESP32-S3, model in flash | 11.672 | 11.675 | 11.453 |
| ESP32, model in flash | 31.108 | 31.098 | 31.095 |

So the October results were right for the esp-nn of that day; only the S3 with the model in RAM changed. esp-nn came
in loose until December 9, 2026; it is now pinned (1.6.0) and every ESP result records its version
(`provenance.platform`). `fashion_tflite.py --esp-nn 1.4.1` measures the older one again.

TFLite's RAM is its arena (+ the model copy in the RAM column). The ESP-NN rows are seed 42 (latency depends on the
shape, not on the weights). On the classic ESP32 neither INT8 model fits in RAM (TFLite: no 191 KB block for the
copy; ESP-NN: DRAM overflowed by 14 KB).

**The QAT model on TFLite Micro** (December 16, 2026). The INT8 accuracy above comes from the quantization-aware
trained model (QAT, Brevitas, `tools/lowbit`), the TFLite latency from the converter's post-training model (PTQ) of
the same shape. To take both from one model, `tools/lowbit/export_tflite.py` writes the QAT model as a `.tflite` with
its own integers (weights, biases, zero points, multipliers: all equal, checked), and `fashion_tflite.py --model ...
--normalize 0.2860 0.3530 --sim <QAT .npy>` runs it. 3 seeds (42, 43, 44), 1,000 images, every run on the chip equal
to the QAT integer simulation class by class (`results/*/tflite_*_int8_qat_h128_512_s*.json`); ms, mean ± sd:

| Chip | QAT model, flash | QAT model, RAM | PTQ model, flash / RAM |
|---|---|---|---|
| ESP32-S3 | 11.432 ± 0.000 | 0.327 ± 0.000 | 11.453 / 0.375 (measured again Dec 16: same) |
| ESP32 | 31.101 ± 0.000 | does not fit | 31.095 / does not fit |
| Pico 2, Cortex-M33 | 31.357 ± 0.002 | 2.895 ± 0.001 | 31.347 / 2.897 |

Same time everywhere except the S3 in RAM, where the QAT model is 13 % faster. Its input zero point is 0 instead of
-128 (a likely cause, not measured). On the PC the interpreter's x86 kernels round a few near-ties differently
(99.3-99.65 % equal int8 outputs, 100 % equal classes on 2,000 images); the chips do not.

**ESP-DL, Espressif's own framework** (`fashion_espdl.py`, December 10, 2026). The same FP32 model, quantized after
training by esp-ppq 1.3.16 (Espressif's quantizer, default setting, nothing tuned, calibrated on 1,000 training
images), run by ESP-DL 3.3.16. Every output (all 10 int8 values) on the chip equals esp-ppq's simulation on the PC,
1,000 / 1,000 images. Following the measurement rule, the classic ESP32 runs it in flash only; the S3 RAM case is kept
because it is where SYMBEX loses.

| Chip | Flash | RAM | Model | RAM (flash / RAM) |
|---|---|---|---|---|
| ESP32-S3 | 11.333 | 0.251 | 172.2 KB | 8.4 / 173.3 KB |
| ESP32 | 26.277 | not run | 172.1 KB | 8.3 KB |

RAM here is the internal memory ESP-DL takes when it builds the model (buffers, plus the weights in the RAM column) +
about 1 KB of stack. Files: `results/<chip>/espdl_*.json`.

### 3. INT4

ESP-NN called directly (`tools/lowbit`, ESP32s only, seed 42). The 4-bit codes stay in flash; they are unpacked to
int8 in a small scratch buffer before each kernel call (flash) or once, at the first call, into RAM (RAM).

| Chip | Flash | RAM | Model | RAM (flash / RAM) |
|---|---|---|---|---|
| ESP32-S3 | 6.836 | 0.251 | 91.1 KB | 11.1 / 178.1 KB |
| ESP32 | 24.722 | --¹ | 91.1 KB | 10.8 KB |

### 4. INT2

The same as INT4, with 2-bit codes (levels -1, 0, +1).

| Chip | Flash | RAM | Model | RAM (flash / RAM) |
|---|---|---|---|---|
| ESP32-S3 | 9.577 | 0.251 | 49.4 KB | 11.1 / 178.1 KB |
| ESP32 | 21.946 | 8.148 | 49.4 KB | 10.8 / 177.8 KB |

With the weights in RAM, INT4 and INT2 run exactly as INT8 (they are unpacked to int8): fewer bits save flash, not
time or RAM.

¹ Measurement rule (December 10, 2026): every rung is measured with the weights in flash, on every chip; the RAM
variant is measured for the main comparison only (INT8 TFLite and SYMBEX). In RAM, INT4 and INT2 run as INT8, so the
rows above that exist (S3, INT2 on the ESP32) were measured earlier and are kept; no new INT4 / INT2 RAM runs.

### 5. Binary, SYMBEX: two engines

SYMBEX has two engines. Both run on every chip, give the same bits (100 % equal to each other and to the simulation)
and so the same accuracy; each was designed for one kind of chip:

- **Standard** (`symbex_and_raw` + `symbex_dense_threshold`): one neuron at a time, counting the ones of 32-bit words. It is the fastest where the
  chip counts bits in one instruction (native popcount, like the Hazard3 core of the Pico 2).
- **Vertical** (`dense_vertical`, `benchmarks/experiments/chip_kernels`): 128 neurons at a time, one per bit of a
  128-bit register, counted with logic operations. It was designed for chips with wide SIMD and no popcount, like the
  ESP32-S3 (PIE, 128 bits).

#### 5a. Standard engine

`tools/chip_test.py`, 1,000 validation images, 3 seeds (mean +- sd), the library of December 12, 2026 (faster uint8
first layer: PIE on the S3, a bit transpose on Hazard3). Counting mode `swar` on the ESP32s, `lut16` (a 64 KB table)
on the M33, the native instruction on Hazard3. Every run 100 % equal to the simulation.

| Chip | Flash | RAM | Model | RAM (flash / RAM) | Dec 9 (flash / RAM) |
|---|---|---|---|---|---|
| ESP32-S3 | **0.279 ± 0.001** | **0.273 ± 0.000** | 27.3 KB | 4.7 / 32.0 KB | 0.418 / 0.411 (1.50x faster now) |
| ESP32 | 3.413 ± 0.000 | 2.110 ± 0.001 | 27.3 KB | 4.4 / 31.7 KB | 3.404 / 2.107 (same) |
| Pico 2, Cortex-M33 | 4.562 ± 0.001 | 1.521 ± 0.001 | 27.3 KB | 68.7 / 96.0 KB | 4.560 / 1.527 (same) |
| Pico 2, Hazard3 | **4.318 ± 0.002** | **1.315 ± 0.000** | 27.3 KB | 4.8 / 32.1 KB | 4.410 / 1.400 (1.02x / 1.06x) |

Files: `results/sizing/final_2026-12-12/` (the Dec 9 files stay in `results/sizing/`).

#### 5b. Vertical engine

`benchmarks/experiments/chip_kernels/mlp_vertical_chip.py`: the 128 -> 512 layer runs vertical (the first layer, uint8
pixels, and the classifier stay standard). The firmware runs both engines on the same 200 validation images (100 on
the ESP32) and checks both against the simulation; the *standard* column here is that firmware's, so the gain is
measured like for like. 3 seeds, labels-only models, the final library (December 11, 2026); every run 100 % equal
to the simulation, both engines.

| Chip | Standard flash | Vertical flash | Gain | Standard RAM | Vertical RAM | Gain |
|---|---|---|---|---|---|---|
| ESP32-S3 | 0.270 | **0.153** | **1.76x** | 0.270 | **0.153** | **1.76x** |
| ESP32 | 2.700 | 2.349 | 1.15x | 2.047 | 1.929 | 1.06x |
| Pico 2, Cortex-M33 | 4.458 | 3.248 | 1.37x | 1.507 | 1.376 | 1.10x |
| Pico 2, Hazard3 | 4.207 | 3.024 | 1.39x | 1.216 | 1.147 | 1.06x |

Memory: the vertical model is smaller (24.1 KB instead of 27.3 KB: one weight bit per neuron and input, thresholds as
12 bit planes, no weight counts) and needs 6.5 KB more RAM (5 KB of it a lookup table of input lists; counted from the
code). With the weights in RAM that is about 35 KB in all on the S3 (24.1 KB model + 9.6 KB static buffers + input
and stack; the stack measured with the standard engine). Files: `benchmarks/experiments/chip_kernels/results/mlp_vertical_chip_h128_512_s4*_nodistill_*_final.json`
(S3) and `*_final2.json` (the other chips); the Dec 9 files (no suffix) stay.

- **With the weights in RAM the gain follows the design:** 1.76x on the S3, which the engine was built for, and
  1.06-1.10x on the other chips.
- **With the weights in flash the vertical engine also gains 1.37x on both Pico 2 cores**, where reading flash is
  slow. Its model is 12 % smaller and read in another order; which of the two explains the gain is not measured.
- The standard engine is the general one: it runs every network SYMBEX exports. The vertical engine for dense layers is
  an experiment, not yet in `lib_symbex` (the convolutional vertical engine is: `docs/en/vertical.md`).

#### 5c. Time per layer on the ESP32-S3, against TFLite INT8

Where does the time go? **With the current library (December 12, 2026)** the S3 first layer in `lib_symbex` is rewritten
with the ideas of `pipe2` below (PIE interleave, pipelined rows, the input total on PIE), for both engines. SYMBEX timed per layer with `mlp_vertical_chip.py --per-layer --tag final_layers` (the 3 seeds of
section 0, labels only, 200 images, 200 / 200 equal to the simulation in every run), µs per image, mean of 3 seeds:

| Layer | TFLite INT8, RAM | TFLite INT8, flash | SYMBEX standard | SYMBEX vertical |
|---|---|---|---|---|
| 784 -> 128 (uint8 input) | **118.8** | 6614 | 128.9 | 129.0 |
| 128 -> 512 (binary input) | 233.5 | 4471 | 130.6 | **14.0** |
| 512 -> 10 | 10.6 | 350 | 10.3 | 10.2 |
| Whole network (median) | 375 ¹ | 11 453 | 269.7 | **152.9** |

The first layer now takes 129 µs in the library (269 µs on December 9), 1.09x the INT8 time; the binary layer is
where SYMBEX wins (17x in the vertical engine). TFLite columns: the December 9 runs below. Files:
`benchmarks/experiments/chip_kernels/results/mlp_vertical_chip_h128_512_s4*_nodistill_s3_layers_final_layers.json`.

The December 9 table (library before the first-layer change; `pipe2` was the experimental kernel). Every layer timed with the cycle counter: SYMBEX with
`mlp_vertical_chip.py --per-layer` (3 seeds, 200 images, models of the distillation recipe: the time depends on the
shape, not on the weights), TFLite with `fashion_tflite.py --per-op` (one INT8 model, 1,000 images, esp-nn 1.6.0).
Every run equal to its PC reference 100 %. µs per image, mean.

| Layer | TFLite INT8, RAM | TFLite INT8, flash | SYMBEX standard | SYMBEX vertical | SYMBEX vertical + `pipe2` first layer |
|---|---|---|---|---|---|
| 784 -> 128 (uint8 input) | **118.8** | 6614 | 268.9 | 269.0 | 126.0 |
| 128 -> 512 (binary input) | 233.5 | 4471 | 130.6 | **13.6** | **13.6** |
| 512 -> 10 | 10.6 | 350 | 10.3 | 10.3 | 10.2 |
| Whole network | 375 ¹ | 11 453 | 409.6 | 292.7 | **149.7** |

SYMBEX times are the same with the weights in flash and in RAM (±0.5 µs). ¹ Without the profiler; with it, 400.5 µs
(the per-layer TFLite RAM numbers may be ~7 % high).

- **The binary layer is where SYMBEX wins:** 128 -> 512 takes 13.6 µs against 233.5 µs (17x).
- **The first layer gets 8-bit pixels**, so it is an 8-bit x 1-bit product. INT8 does it with one SIMD instruction
  per 16 products (its weights are already bytes); SYMBEX first turns each weight bit into a byte mask. The library's
  first layer takes 269 µs. `pipe2`, an experimental kernel (`--first pipe2`: the weight bits reordered at export,
  pipelined PIE loop, threshold fused), brings it to 126.0 µs, close to INT8, and the whole network to **0.150 ms**
  (2.5x faster than TFLite INT8 in RAM, 77x in flash). It is not in `lib_symbex` yet. Two other variants that put
  neurons in the accumulator lanes (`--first vert` / `vert2`) were slower (187.1 / 178.4 µs). Files:
  `benchmarks/experiments/chip_kernels/results/mlp_vertical_chip_h128_512_s4*_layers_first*.json`,
  `results/s3/tflite_s3_h128_512*_ops.json`.

### Summary: the fastest of each precision, per chip

ms; flash / RAM. Every row is 100 % equal to its PC reference.

| Chip | FP32 | INT8 TFLite | INT8 ESP-NN | INT8 ESP-DL | INT4 | INT2 | **SYMBEX** (engine) |
|---|---|---|---|---|---|---|---|
| ESP32-S3 | 45.363 / -- | 11.453 / 0.375 | 11.289 / 0.255 | 11.333 / 0.251 | 6.836 / 0.251 | 9.577 / 0.251 | **0.153 / 0.153** (vertical) |
| ESP32 | 90.230 / -- | 31.095 / -- | 30.506 / -- | 26.277 / n.r. | 24.722 / n.r. | 21.946 / 8.148 | **2.349 / 1.929** (vertical) |
| Pico 2, Cortex-M33 | 69.681 / -- | 31.347 / 2.897 | -- | -- | -- | -- | **3.248 / 1.376** (vertical) |
| Pico 2, Hazard3 | 182.571 / -- | 37.532 / 9.613 | -- | -- | -- | -- | **3.024 / 1.147** (vertical) |

(-- does not fit or does not exist for that chip; n.r. not run, by the measurement rule in section 4: INT4 in RAM
runs as INT8, and ESP-DL is measured in RAM only on the S3.)

- **Weights in flash: SYMBEX is the fastest on every chip**, 75x faster than TFLite INT8 on the S3, 13x on the ESP32,
  9.7x on the M33, 12x on Hazard3, and 45x faster than the fastest low-bit integer model (INT4) on the S3. Against
  ESP-DL, Espressif's own framework: 74x on the S3, 11x on the ESP32.
- **Weights in RAM: SYMBEX is the fastest on every chip.** Against TFLite INT8: S3 2.5x, M33 2.1x, Hazard3 8.4x; on
  the classic ESP32 it is the fastest that fits (4.2x faster than INT2; INT8 does not fit, INT4 in RAM not run, it
  would run as INT8). On the S3 it is also 1.6-1.7x faster than ESP-DL and ESP-NN called directly (0.153 vs 0.251 /
  0.255 ms), with about 5x less RAM (about 35 KB vs 173 / 178 KB). Until the faster uint8 first layer (December 11),
  those two were 1.17x faster than SYMBEX here (0.251 vs 0.293 ms).
- **Accuracy is the cost:** binary is 2.5 points below INT8 QAT on test (87.51 vs 89.97 %), 1.3 below INT2.
- Speed across tables mixes two firmwares (TFLite and low-bit: 1,000 images; vertical: 200 / 100 images). Within each
  table the comparison is like for like.

## Setup

**Data.** Fashion-MNIST. The 60,000 training images are split once into 54,000 for training and 6,000 for validation
(`[data] validation_split = 0.1`, `split_seed = 42` in `symbex.toml`). The split is the same for every seed and every
method. Every choice is made on validation; the 10,000 test images are measured once.

**FP32 model** (`model.py`): 784 -> 256 -> 128 -> 10, hidden layers Linear -> BatchNorm1d -> ReLU, 30 epochs of Adam
(lr 1e-3, seed 42), trained on the 54,000 training images only. Validation 89.00 %, **test 88.51 %**. Every method
starts from this same file (`models/fashion_mlp.pth`, sha256 `d74f32d30cbf661e...`, see *Reproduce*).

**Methods** (all 15 epochs, seeds 42, 43 and 44, each with two recipes: distillation from the FP32 model, and labels
only):

| Method | Weights | Activations | Tool |
|---|---|---|---|
| SYMBEX 1 bit | 1 bit | 1 bit (the first layer takes the 8-bit pixels) | the CDT, method `plain` |
| ternary | -1 / 0 / +1 | 1 bit | the CDT, method `ternary` |
| INT8, INT4, INT2 QAT | 8 / 4 / 2 bits, per channel, symmetric (INT2: levels -1, 0, +1) | 8 bits | `earlier/fashion_int4.py`; `fashion_lowbit.py` (Brevitas, `tools/lowbit`) |
| INT8 TFLite | 8 bits, full-integer post-training quantization | 8 bits | `fashion_tflite.py` (official converter, no retraining) |

**On the chip** (ESP32-S3, 240 MHz, one core): every SYMBEX, ternary, INT4 and INT2 model runs through the same tool,
`tools/chip_test.py`: the same firmware, the same 1,000 test images, the median latency, and the result checked
against the method's integer simulation (**100 % on every run**). The integer models of `fashion_lowbit.py` (INT8, INT4,
INT2) run with ordinary multiply-accumulate on Espressif's ESP-NN kernels (`tools/lowbit`); the earlier INT4 / INT2
rows ran as bit planes summed by the library's HAL (`earlier/int_export.py`), SYMBEX arithmetic, kept for the record. INT8 TFLite runs on TensorFlow Lite Micro with Espressif's ESP-NN kernels, checked against
the TFLite interpreter (100 %). Latency depends on the shape, not on the weight values: it is measured on the seed-42
export of each model.

## 1. Accuracy per byte (PC, 3 seeds)

`lowbit_study.py`. Network 784-256-128-10 (x1; SYMBEX also widened x1.5 and x2). Test: mean +- sd over 3 seeds on the
10,000 test images. *int 2000*: the integer model on the first 2,000 test images, the one measure every row has
(TFLite has no seeds).

| Model | Weights KB | Test, distillation | Test, labels only | int 2000 (labels only) |
|---|---|---|---|---|
| SYMBEX 1 bit x1 (784-256-128-10) | 28.7 | 85.69 ± 0.38 | 87.64 ± 0.36 | 88.00 |
| SYMBEX 1 bit x1.5 (784-384-192-10) | 46.0 | 86.77 ± 0.45 | 88.26 ± 0.13 | 88.88 |
| SYMBEX 1 bit x2 (784-512-256-10) | 65.3 | 87.02 ± 0.28 | 88.31 ± 0.20 | 89.10 |
| ternary x1 | 57.3 | 86.13 ± 1.46 | 87.93 ± 0.27 | 88.72 |
| ternary x1.5 | 92.0 | 86.80 ± 0.28 | 88.37 ± 0.12 | 88.93 |
| INT2 QAT x1 | 57.3 | 88.59 ± 0.04 | 89.26 ± 0.10 | 90.25 |
| INT4 QAT x1 | 114.6 | 88.70 ± 0.11 | 89.95 ± 0.08 | 91.07 |
| INT8 QAT x1 | 229.2 | 88.58 ± 0.02 | 90.04 ± 0.02 | 91.18 |
| INT8 TFLite x1 | 229.2 | -- | -- | 89.70 |

- **Per byte, the low-bit integers are more accurate.** INT2 QAT (57.3 KB) is 1 point above SYMBEX x2 (65.3 KB) with
  either recipe. With 8-bit activations, the integer models keep more information per layer than 1-bit activations.
- **Labels only beats distillation for every method here** (1.3-2.0 points for SYMBEX). The teacher (88.51 %) is not
  stronger than what the students reach alone, so it pulls them down; the rule is the same in `mlp_digits`.
- The binary x1.5 and x2 models trained on the labels are **within 0.3 points of the FP32 original** (88.26-88.31 %
  vs. 88.51 % on the same test images), with 1 bit everywhere after the first layer.

### Binary weights or binary activations? (ablation)

`fashion_lowbit.py --ablation`: the same network, recipe and seeds at every pair of weight bits (1, 2, 4, 8) and
activation bits (int8, binary), QAT with Brevitas from the FP32 model. Fake-quant accuracy on the PC: the mixed cells
(W4A1, W1A8...) have no kernel in either library, so this is an ablation, not a measurement on the chip. Test, mean +-
sd over 3 seeds:

| Weights | Labels only, int8 act. | Labels only, binary act. | Distillation, int8 act. | Distillation, binary act. |
|---|---|---|---|---|
| 8 bits | 89.86 ± 0.04 | 88.35 ± 0.15 | 88.61 ± 0.06 | 87.78 ± 0.25 |
| 4 bits | 89.81 ± 0.12 | 88.48 ± 0.15 | 88.64 ± 0.19 | 87.79 ± 0.16 |
| 2 bits | 89.22 ± 0.13 | 87.20 ± 0.25 | 88.19 ± 0.29 | 86.72 ± 0.09 |
| 1 bit | 89.30 ± 0.12 | **87.77 ± 0.41** (SYMBEX) | 88.45 ± 0.10 | 86.93 ± 0.39 |

- **The binary activations cost the accuracy, not the binary weights:** with int8 activations, 1-bit weights lose
  0.56 points against 8-bit weights (labels only); with 8-bit weights, binary activations lose 1.51.
- W1A1 trained with Brevitas (87.77 %) matches SYMBEX trained with the CDT (87.64 %): the ablation measures the same
  thing.
- Binary weights with int8 activations (W1A8, 89.30 %) are as accurate as INT2 (89.22 %) with half the weight bits.
  SYMBEX's first layer already computes uint8 inputs x 1-bit weights; a whole network of that kind is future work.

## 2. Speed on the ESP32-S3

**Measured in October 2026 with esp-nn 1.4.1** (TFLite INT8 and the ESP-NN rows): with esp-nn 1.6.0 (pinned since
December 9) TFLite is much faster (784-128-512 in RAM 0.888 -> 0.375 ms), so the TFLite ratios below and the claim that
SYMBEX x1 is the fastest in RAM are out of date; the current comparison is section 0.

`earlier/lowbit_chip.py`. Accuracy: the distillation recipe of the table above (the network and its speed are the same with
either recipe). RAM: model buffers, input, stack (and the weights, when they are in RAM), measured on the chip.
SYMBEX runs in the counting mode `swar` (`--popcount swar`): the AND layers count with PIE and need no lookup table;
the 64 KB table of the default `lut16` mode gives the same speed here (measured, within 1 %) and is not counted.

### Weights in flash (the usual deployment)

| Model | Test acc | Latency | vs. INT8 TFLite | Flash | RAM |
|---|---|---|---|---|---|
| **SYMBEX 1 bit x1** | 85.69 | **1.253 ms** | **12.7x** | **34.3 KB** | **3.7 KB** |
| SYMBEX 1 bit x1.5 | 86.77 | 3.852 ms | 4.12x | 54.5 KB | 4.2 KB |
| SYMBEX 1 bit x2 | 87.02 | 5.389 ms | 2.95x | 76.5 KB | 4.7 KB |
| ternary x1 | 86.13 | 14.589 ms | 1.09x | 59.9 KB | 66.6 KB (with a 64 KB count table) |
| ternary x1.5 | 86.80 | 22.400 ms | 0.71x | 95.8 KB | 67.1 KB (with a 64 KB count table) |
| INT8 QAT x1, ESP-NN | 88.61 | 15.601 ms | 1.02x | 233.9 KB | 3.1 KB |
| INT4 QAT x1, ESP-NN | 88.65 | 10.306 ms | 1.54x | 119.2 KB | 11.1 KB |
| INT2 QAT x1, ESP-NN | 88.20 | 13.376 ms | 1.19x | 61.9 KB | 11.1 KB |
| *INT2 QAT x1, bit planes (earlier)* | 88.59 | 5.576 ms | 2.85x | 68.9 KB | 10.1 KB |
| *INT4 QAT x1, bit planes (earlier)* | 88.70 | 10.053 ms | 1.58x | 133.2 KB | 10.1 KB |
| INT8 TFLite x1 | 89.70 (2,000) | 15.885 ms | 1.00x | 242.2 KB | 4.8 KB (arena) |

### Weights in RAM (the fastest case, when the model fits)

| Model | Latency | vs. INT8 TFLite | RAM |
|---|---|---|---|
| **SYMBEX 1 bit x1** | **0.526 ms** | **1.67x** | **38.0 KB** |
| SYMBEX 1 bit x1.5 | 0.775 ms | 1.13x | 58.6 KB |
| SYMBEX 1 bit x2 | 1.037 ms | 0.84x | 81.1 KB |
| ternary x1 | 11.936 ms | 0.07x | 126.6 KB (with a 64 KB count table) |
| ternary x1.5 | 18.172 ms | 0.05x | 163.0 KB (with a 64 KB count table) |
| INT8 QAT x1, ESP-NN | 0.556 ms | 1.58x | 242.6 KB |
| INT4 QAT x1, ESP-NN (unpacked to int8 at the first call) | 0.556 ms | 1.58x | 240.3 KB |
| INT2 QAT x1, ESP-NN (unpacked to int8 at the first call) | 0.556 ms | 1.58x | 240.3 KB |
| *INT2 QAT x1, bit planes (earlier)* | 1.832 ms | 0.48x | 79.1 KB |
| *INT4 QAT x1, bit planes (earlier)* | 2.755 ms | 0.32x | 143.4 KB |
| INT8 TFLite x1 (model copied to RAM) | 0.876 ms | 1.00x | about 247 KB |

- **In flash, SYMBEX is the fastest at every size**, and the gap is large: the binary weights are 8x fewer bytes to
  read from flash than INT8.
- **In RAM, the INT8 kernels of ESP-NN are very fast**: 0.556 ms called directly (0.876 ms through TensorFlow Lite
  Micro, its interpreter included). SYMBEX x1 is still the fastest (0.525 ms, 1.06x the direct ESP-NN call) with 6x
  less RAM; x1.5 and x2 are slower. INT4 and INT2 unpacked to int8 run exactly as INT8: the bits only save flash.
- **In flash, fewer weight bits help INT less than expected:** INT4 / INT2 codes are unpacked to int8 before each
  kernel call (10.3 / 13.4 ms against 15.6 ms for INT8); SYMBEX x1 stays 8.3x faster than the best of them.
- The earlier INT4 / INT2 rows (bit planes, `earlier/int_export.py`) used the library's own counting, not integer
  arithmetic: they are kept for the record, the ESP-NN rows are the integer baseline.
- **The ternary kernel is slow** (12-15 ms): it is the next kernel to rewrite (see *Future work*).

### The classic ESP32 (no SIMD, no popcount)

The same seed-42 exports on the ESP32 (240 MHz, one core), the current library and `tools/lowbit`; board = simulation,
100 % on every run. RAM: as measured on the chip (with the weights when they are in RAM). The 784-128-512 row was
measured again on December 9, 2026 (master `4953550`, 3 seeds, labels only): 3.404 ± 0.000 ms with the weights in flash
(it was 3.546 ms; the earlier result does not record its platform version, so the cause is not known) and 2.107 ms in
RAM (same as before).

| Model | Flash | Weights in flash | RAM | Weights in RAM |
|---|---|---|---|---|
| **SYMBEX 1 bit x1** (`--popcount swar`) | 34.3 KB | **6.583 ms** | 3.4 KB | **3.678 ms** (37.7 KB) |
| SYMBEX 1 bit x1.5 | 54.5 KB | 12.709 ms | 3.9 KB | 5.562 ms (58.3 KB) |
| SYMBEX 1 bit x2 | 76.5 KB | 17.470 ms | 4.4 KB | 7.484 ms (80.8 KB) |
| ternary x1 (`lut16`) | 59.9 KB | 19.997 ms | 66.3 KB | 12.137 ms (126.3 KB) |
| ternary x1.5 (`lut16`) | 95.8 KB | 31.031 ms | 66.9 KB | 18.541 ms (162.7 KB) |
| INT2 QAT x1, ESP-NN | 61.9 KB | 30.352 ms | 11.1 KB | does not start (likely: no 235 KB block for the unpacked weights) |
| INT4 QAT x1, ESP-NN | 119.2 KB | 34.610 ms | 11.1 KB | does not start (same) |
| INT8 QAT x1, ESP-NN | 233.9 KB | 41.377 ms | 3.1 KB | does not fit (DRAM overflowed by 74 KB) |
| INT8 TFLite x1 | 242.2 KB | 41.966 ms | 4.8 KB (arena) | does not fit |
| **SYMBEX 784-128-512** (sized for binary) | 27.3 KB | **3.404 ms** | 4.4 KB | **2.107 ms** (31.6 KB) |
| INT8 TFLite 784-128-512 (same shape) | 187 KB | 31.108 ms | 6.7 KB (arena) | not measured |

- In flash, SYMBEX x1 is 4.6x faster than the fastest integer model (INT2) and 6.4x faster than TFLite INT8; the
  binary-sized 784-128-512 is 9.1x faster than TFLite INT8 of the same shape. With the weights in RAM only the
  binary and ternary models run.
- The ternary kernel is slow here too (20 ms): the next kernel to rewrite.

### The Raspberry Pi Pico 2 (RP2350, 150 MHz)

The same exports on both cores of the Pico 2 (`--board pico2_riscv` / `pico2_arm`); board = simulation, 100 % on every
run. The Hazard3 RISC-V cores count bits with their native instruction; the Cortex-M33 has none and uses the 64 KB table
(`lut16`), with its `usada8` instruction for the 8-bit first layer.

| Model | Hazard3, weights in flash | Cortex-M33, weights in flash | Hazard3, weights in RAM | Cortex-M33, weights in RAM |
|---|---|---|---|---|
| **SYMBEX 784-128-512** (sized for binary, 3 seeds) | **4.414 ms** (4.8 KB RAM) | **4.565 ms** (68.7 KB) | **1.405 ms** (32.1 KB) | **1.529 ms** (96.0 KB) |
| TFLite INT8 784-128-512 (same shape) | 37.53 ms (6.7 KB) | 31.35 ms (6.7 KB) | 9.61 ms | 2.89 ms |
| SYMBEX is faster by | **8.5x** | **6.9x** | **6.8x** | **1.9x** |
| SYMBEX 1 bit x1.5 (3 seeds) | 10.32 ms (4.3 KB) | 11.07 ms (68.2 KB) | -- | -- |
| TFLite INT8 784-256-128 | -- | 42.33 ms (4.9 KB) | -- | 3.71 ms |

- **On the Pico 2 the flash costs 3x:** 784-128-512 runs in 4.4 ms with the weights in flash and 1.4 ms in RAM (on the
  S3: 0.42 / 0.41 ms; 0.28 / 0.27 ms with the December 12 library, section 5a). The weights (21 KB) fit in the RP2350's RAM (520 KB), so RAM is the natural choice there.
- **The two cores are close:** the Hazard3 is 3-8 % faster and needs no table (4.8 KB of RAM against 69 KB).
- On the M33, the `usada8` first layer beats bit planes (4.565 against 7.202 ms in flash, 1.529 against 5.883 in RAM).
- **TFLite INT8 on the Pico 2:** TensorFlow Lite Micro built from source at a pinned commit (`fashion_tflite.py
  --board pico2_arm|pico2_riscv`), with Arm's CMSIS-NN kernels on the M33 (DSP on) and the reference kernels on
  Hazard3 (TFLite Micro has no optimized kernels for it). 1000 validation images, the chip's class equals the PC
  interpreter's on 100 %. SYMBEX is 6.9x faster with the weights in flash and 1.9x in RAM on the M33, where CMSIS-NN
  helps most (2.89 ms against 9.61 ms with the reference kernels). INT8 is more accurate on the same 1000 images: 88.6 % against
  87.2 ± 0.5 % (SYMBEX seeds 42, 43, 44: 87.5, 87.4, 86.6 %).
- The three SYMBEX seeds give the same latency to 0.003 ms.
- **Dates:** these Pico 2 SYMBEX rows were measured in November with the models before the threshold fix (section 3b);
  their files carry no date. The December 9 reproduction gives 4.410 / 4.560 / 1.400 / 1.527 ms
  (`sizing/reproduce_2026-12-09/`), and the current models score 88.47 ± 0.46 % on the same 1000 images (88.1, 88.3,
  89.0; `sizing/final_2026-12-12/`), a tie with INT8's 88.6 %.

### How the ESP32-S3 computes a binary layer

The S3 has no popcount instruction, but its PIE SIMD unit has an 8-bit multiply-accumulate: `ee.vmulas.u8.accx`,
16 pairs per instruction into a 40-bit accumulator -- the same unit ESP-NN uses for INT8. With weights +-1,
`sum x_i s_i = 2 * sum_{s_i=+1} x_i - sum x_i`, so a layer only needs the sum of the inputs whose weight bit is 1:

- **First layer (uint8 pixels x 1-bit weights):** per 16 inputs, `ee.vldbc.16` broadcasts 16 weight bits,
  `ee.andq` + `ee.vcmp.eq` turn each bit into a 0xFF / 0x00 byte, and `ee.vmulas.u8` multiplies the pixels by it:
  the accumulator holds 255 x the sum (divided back exactly).
- **Binary layers (1 bit x 1 bit):** `ee.andq` / `ee.xorq` on 128 bits, a SWAR bit count per byte, then one
  `ee.vmulas.u8` with a vector of ones adds the 16 byte counts.

Per instruction, the first layer does as many multiply-accumulates as INT8 (16) plus three to expand the bits, which
is why the two are close with everything in RAM. The binary model's advantage is memory: 8x fewer weight bytes.

## 3. Sizing the MLP for binary

`fashion_sizing.py`. On the chip the **first layer is the expensive one**: it sums 8-bit pixels, while the hidden
layers are binary. The benchmark's x2 model (784-512-256-10) doubles that first layer. The same width can go to the
second, binary layer instead. Every shape trains its own FP32 model with the same recipe, then the CDT binarizes it
(every layer 1 bit, 15 epochs). Shapes are ranked on validation; test is measured once. Latency is **measured** on the
S3 (seed-42 export, 1,000 test images, 100 % equal to the simulation).

| Shape | Weights KB | Val, labels only | Test, labels only | Test, distillation | ms flash | ms RAM |
|---|---|---|---|---|---|---|
| **784-128-512-10** | **20.9** | 87.88 ± 0.31 | **87.47 ± 0.09** | 86.99 ± 0.09 | **0.420** | **0.414** |
| 784-256-512-10 | 41.1 | 88.60 ± 0.33 | 88.20 ± 0.29 | 88.15 ± 0.23 | 3.529 | 0.673 |
| 784-384-512-10 | 61.4 | 88.69 ± 0.44 | 88.72 ± 0.09 | 88.20 ± 0.14 | 5.104 | 0.933 |
| 784-512-256-10 (the x2 model) | 65.3 | 88.71 ± 0.17 | 88.67 ± 0.13 | 87.16 ± 0.70 | 5.373 | 1.037 |

- **784-128-512-10 is 13x faster than the x2 model with the weights in flash, for 1.2 points.** It needs 27.3 KB of
  flash and 4.6 KB of RAM (counting mode `swar`, no lookup table).

**Against INT8 of the same network** (784-128-512-10, its own FP32 model: test 88.92 %; the same recipe, 15 epochs,
seeds 42-44; on the chip, the official TFLite Micro model, 100 % equal to the PC interpreter):

| 784-128-512-10 | Test, labels only | Test, distillation | Flash | ms flash | ms RAM | RAM |
|---|---|---|---|---|---|---|
| INT8 QAT | 89.81 ± 0.11 | 89.06 ± 0.02 | -- | -- | -- | -- |
| INT8 TFLite Micro | -- (89.60 on the first 2,000) | -- | 187.0 KB | 11.672 | 0.888 | 6.7 KB (arena) |
| **SYMBEX 1 bit** | 87.47 ± 0.09 | 86.99 ± 0.09 | **27.3 KB** | **0.420 (27.8x)** | **0.414 (2.15x)** | **4.6 KB** |

The binary network costs 2.3 points against INT8 of the same shape, and is 28x faster with the weights in flash,
2.1x in RAM, with 6.8x less flash. **Measured again on December 9, 2026 (section 0):** TFLite INT8 now runs in 11.453 ms
in flash and **0.375 ms in RAM**. The cause is Espressif's kernel library esp-nn, 1.4.1 in October and 1.6.0 now (it
was not pinned: see "Kernel library versions" in section 0). With it, the standard engine (0.411 ms) is 1.10x slower
than TFLite in RAM; the vertical engine (0.293 ms) is 1.28x faster. With the faster uint8 first layer of December
11-12 (section 5): standard 0.273 ms (1.37x faster than TFLite in RAM), vertical 0.153 ms (2.5x).
- **784-384-512-10 matches the x2 model's accuracy** (88.72 vs. 88.67 %) and is a little faster and smaller.
- **The flash cost is not linear in the number of weights.** The first layer of 784-128-512 (12 KB of weights) runs
  from flash at the same speed as from RAM (0.273 vs. 0.270 ms); the one of 784-256-512 (25 KB) is 4.4x slower from
  flash (2.070 vs. 0.471 ms). The most likely cause is the flash cache (not verified). That is why the sizing table
  measures every shape instead of predicting it from a per-weight cost: the prediction gave 1.71 ms for 784-128-512.
- Both recipes agree on the ranking except at x2, where distillation is unstable (sd 0.70).

### 3b. Thresholds calibrated one layer at a time (Nov 25, 2026)

**Question.** Does the network lose accuracy to a bug in its starting thresholds? `init_thresholds` (the CDT, run
once before training) measured every threshold in ONE pass, while all of them were still 0. After a ReLU that makes
every input of the second layer +1, so its outputs were constant per unit and those units started dead: 63 % of the
512 units of 784-128-512-10 (seed 42), and training did not bring them back (benchmarks/experiments/test_math,
section 7: they can be removed with the logits 100 % equal). The fix calibrates the thresholds one layer at a time.

**Rule (written before training).** Same shape, same FP32 model (sha256 86a2c405...), same recipe (15 epochs, seeds
42-44, both labels only and distillation); only the threshold start changes. Metric: validation accuracy of the last
epoch (the "Val" column above: labels only 87.88 ± 0.31, distillation 87.28 ± 0.21). The fix **gains** if its mean
beats the old one by more than the larger sd; otherwise it is a correct fix with no accuracy gain. The test set is not
scored again here. Also counted: the share of constant (dead) units after training.

**Result** (validation, 3 seeds; constant = second-layer units whose bit never changes on the 54,000 training images;
results/sizing/init_thresholds.json; every export exact 100 %, C vs integer simulation):

| 784-128-512-10 | Val, labels only | Val, distillation | Constant units, 2nd layer |
|---|---|---|---|
| Thresholds in one pass (before) | 87.88 ± 0.31 | 87.28 ± 0.22 | 60-63 % |
| **One layer at a time** | 87.91 ± 0.38 | **87.77 ± 0.25** | **7.7-9.2 %** |

- **The fix works:** dead units fall from ~61 % to ~8 %.
- **Labels only: no gain** (+0.03, within the spread). The live ~200 units were already enough for this task.
- **Distillation: +0.49, larger than the sd** -> passes the rule. It now ties the labels-only recipe instead of
  losing 0.6 points to it.
- The first layer keeps its 4-8 % constant units: it reads pixels, so the bug never touched it.
- Test scored again on December 9, 2026, as a reproduction check on master `4953550` (same recipe, 3 seeds):
  labels only 87.51 ± 0.18 (before 87.47 ± 0.09: the same), distillation 86.99 ± 0.09 (before 86.83 ± 0.14, with
  the old start). The distillation test in the tables above is the new one. Files: `results/sizing/reproduce_2026-12-09/`.


### 3c. The low-bit study with the fixed start (Nov 25, 2026)

**Question.** Section 1's SYMBEX and ternary rows (784-256-128-10 and wider) have two binary layers, so the old start
left their second layer partly dead too (the CDT runs `init_thresholds` for both methods). Does the fix change them?

**Rule (written before training).** Same FP32 model (sha256 d74f32d3...), same recipe as section 1 (15 epochs, seeds
42-44, both distillation and labels only), only the threshold start changes. Metric: validation accuracy of the last
epoch (old runs, distillation / labels only: x1 86.36 ± 0.11 / 87.88 ± 0.38, x1.5 87.23 ± 0.18 / 88.17 ± 0.24, x2
87.78 ± 0.30 / 88.61 ± 0.30, ternary x1 86.86 ± 1.41 / 88.55 ± 0.19, ternary x1.5 87.20 ± 0.09 / 88.81 ± 0.15).
A row **gains** if its new mean beats the old one by more than the larger sd. The test set is not scored again (the
CDT's test numbers of the new runs are not read); section 1's table keeps the old test numbers.

**Result** (validation, 3 seeds; results/studies/lowbit_initfix.json; every export exact 100 %, C vs integer simulation):

| Model | Val, distillation: before -> fixed | Val, labels only: before -> fixed |
|---|---|---|
| SYMBEX 1 bit x1 | 86.36 ± 0.11 -> **87.46 ± 0.34** (+1.11) | 87.88 ± 0.38 -> 88.08 ± 0.23 (+0.20) |
| SYMBEX 1 bit x1.5 | 87.23 ± 0.18 -> **87.84 ± 0.21** (+0.61) | 88.17 ± 0.24 -> **88.79 ± 0.24** (+0.63) |
| SYMBEX 1 bit x2 | 87.78 ± 0.30 -> **88.17 ± 0.23** (+0.39) | 88.61 ± 0.30 -> **89.00 ± 0.19** (+0.39) |
| ternary x1 | 86.86 ± 1.41 -> 88.13 ± 0.32 (+1.28) | 88.55 ± 0.19 -> 88.58 ± 0.40 (+0.03) |
| ternary x1.5 | 87.20 ± 0.09 -> **88.44 ± 0.23** (+1.24) | 88.81 ± 0.15 -> 88.88 ± 0.04 (+0.07) |

- **Distillation gains 0.4-1.3 points on every row** (4 / 5 pass the rule; ternary x1 gains +1.28 but its old sd is
  1.41). The old start hurt distillation most, as in section 3b.
- **Labels only: the wider binary networks gain** (x1.5 +0.63, x2 +0.39, both > sd); x1 and ternary do not.
- **Per byte against INT2: INT2 still wins, by less.** The INT rows had no validation number (their per-epoch
  accuracy was on the test images), so `earlier/fashion_int4.py --val-split` (new) retrained them, same recipe,
  scored on the same CDT validation split only (results/pc/int*_e15[_nodistill]_valsplit.json; the integer model
  agrees with fake-quant within 0.05 points):

| Model | Weights KB | Val, distillation | Val, labels only |
|---|---|---|---|
| SYMBEX 1 bit x2, fixed start | 65.3 | 88.17 ± 0.23 | 89.00 ± 0.19 |
| ternary x1, fixed start | 57.3 | 88.13 ± 0.32 | 88.58 ± 0.40 |
| INT2 QAT x1 | 57.3 | 89.17 ± 0.04 | 89.66 ± 0.20 |
| INT4 QAT x1 | 114.6 | 89.22 ± 0.18 | 90.19 ± 0.18 |
| INT8 QAT x1 | 229.2 | 89.13 ± 0.06 | 90.28 ± 0.08 |

  INT2 (57.3 KB) stays above SYMBEX x2 (65.3 KB): labels only by 0.66 (was 1.05 with the old start), distillation by
  1.00 (was 1.39). Section 1's conclusion holds; the fix narrows the gap by ~0.4 points. Section 1's table keeps the
  old test numbers.


## Earlier results (previous FP32 model and library)

These were measured before the fixed validation split, with the earlier FP32 model (5 epochs, 88.17 % on test,
trained on all 60,000 training images) and an earlier version of the library. They are kept because they cover what
the sections above do not (a 1-bit input, the classic ESP32); to be measured again (*Future work*).

**Fully binary, 1-bit input.** Every pixel becomes one bit (its most significant bit); labels only, 3 seeds.
x1.5 (784-384-192-10): **83.28 ± 0.26 %**, 49.1 KB of flash; x4 (784-1024-512-10): 84.12 ± 0.15 %, 185 KB. Fed the
same 1-bit pixels, the FP32 original reaches 77.88 %. The cut is one fixed threshold (128) per pixel; in the
`experiments` folder a fully binary network with learned input thresholds reaches 86.3 % on this task.

**8-bit pixels in the first layer, x1.5, 3 seeds:** labels only **88.50 ± 0.09 %** (above that FP32 model, 88.17 %);
distilled from the FP32 model 86.94 ± 0.13 % (87.03 ± 0.32 % on the 1,000 images sent to the chip). INT8 TFLite on
the same 1,000 images: 87.20 %.

On the chip (x1.5, 1,000 images, 100 % equal to the simulation; counting mode `swar`):

| Board | Model | Weights | Latency | vs. TFLite | Flash | RAM |
|---|---|---|---|---|---|---|
| ESP32 | INT8, TFLite Micro | flash | 41.97 ms | 1.00x | 242.2 KB | 4.8 KB |
| ESP32 | SYMBEX, fully binary, XNOR | flash | 8.97 ms | 4.68x | 49.1 KB | 1.5 KB |
| ESP32 | SYMBEX, 8-bit input, XNOR | flash | 12.14 ms | 3.46x | 49.1 KB | 1.4 KB |
| ESP32 | SYMBEX, 8-bit input, AND | flash | 12.95 ms | 3.24x | 54.5 KB | 3.8 KB |
| ESP32 | INT8, TFLite Micro | RAM | does not fit (242 KB of weights) | -- | -- | -- |
| ESP32 | SYMBEX, 8-bit input, AND | RAM | 5.81 ms | -- | -- | 58.3 KB |
| ESP32-S3 | INT8, TFLite Micro | flash | 15.89 ms | 1.00x | 242.2 KB | 4.8 KB |
| ESP32-S3 | SYMBEX, fully binary, XNOR | flash | 3.75 ms | 4.24x | 49.1 KB | 1.7 KB |
| ESP32-S3 | SYMBEX, 8-bit input, AND | flash | 3.87 ms | 4.11x | 54.5 KB | 4.1 KB |
| ESP32-S3 | SYMBEX, 8-bit input, XNOR | flash | 6.22 ms | 2.55x | 49.1 KB | 1.6 KB |

- **Each chip prefers a different arithmetic, and the CDT measures it instead of assuming it**
  (`tools/chip_test.py --kernels` builds a profile per chip; `[output] arithmetic = "auto"` predicts the cost of every
  layer from it). On the S3 the AND arithmetic lets the multiplier do the counting (1.6x faster than XNOR on this
  model). The classic ESP32 has neither popcount nor SIMD: there XNOR wins by 7 %, with rows that need no padding
  (49.1 vs. 54.5 KB).
- **The first layer dominates** (86-89 % of the time). On the ESP32 half of that time is reading 37.6 KB of
  first-layer weights from flash (they do not fit its cache): with the weights in RAM the same model runs in 5.8 ms
  instead of 12.1 ms.
- With everything in RAM, the classic ESP32 runs the SYMBEX model in 5.8 ms; the INT8 model does not fit there at all.

### PopLUT probe: codebook-compressed binary weights (PC only)

`../../experiments/other_probes/poplut_probe.py` tests whether the 1-bit weights of a trained SYMBEX x2 model can be stored as indices into a small
codebook of 32-bit words (each word: a codebook index plus a complement bit). The codebook is learned by binary
k-means in Hamming distance, then the rest of the model is fine-tuned for 3 epochs. Base: SYMBEX x2, seed 42, 86.34 %,
66,880 B of 1-bit weights.

| Codebook K | Post hoc | After fine-tune | Weights |
|---|---|---|---|
| 16 | 34.23 % | 77.30 % | 11,008 B |
| 64 | 51.83 % | 81.02 % | 15,616 B |
| 256 | 73.37 % | 84.04 % | 21,376 B |

Every weight row of `red.1` and `red.4` is cut into 32-bit words; `red.7` stays plain 1 bit. At K = 256 the
compressed layers cost about 0.31-0.34 bits per weight, with 19-20 % of the weight bits changed (Hamming). The
criterion fixed before running (K = 256 losing more than 1 point discards it) was met: it loses 2.30 points, so
PopLUT is **discarded** as a direct replacement.

As a size point it is still of some interest: the binary x1 model (784-256-128-10, 15 epochs, validation held out of
training) reached 82.85 % on test with about 29.3 KB of 1-bit weights (`results/earlier/symbex_x1_e15_train.json`); PopLUT
K = 256 on x2 is 1.19 points more accurate and about 27 % smaller. INT2 QAT still dominates in accuracy. Caveats: the
x2 model was trained before the validation fix (last checkpoint, no selection); a single k-means seed; not tested on
the chip; the C lookup kernel does not exist yet.

```
python ../../experiments/other_probes/poplut_probe.py --modelo runs/symbex_local_s42/model_binarized.pth
```

## Reproduce

**Without training:** [`reference/`](reference/README.md) holds seed 42 of the MLP sized for binary (784-128-512-10), ready to compile or
measure, next to its INT8 model.

**Download the trained models:** the 3 seeds of the MLP sized for binary (784-128-512-10, labels only) are on Hugging
Face, [symbex-lab/mlp-fashion](https://huggingface.co/symbex-lab/mlp-fashion): the FP32 starting model,
and per seed the binarized model (`.pth`), the C header, the configuration, the training / export summaries and the
measurement on every board (S3, ESP32, both Pico 2 cores; weights in flash and in RAM; equal to the simulation 100 %),
with its date (December 9, 2026) and the SYMBEX-1 commit (`4953550`). `SHA256SUMS` checks the files. Those
measurements are the December 9 library; the export code has not changed since, so the same headers run faster with
the December 11-12 library on the S3 and Hazard3 (section 5).

```
pip install -U huggingface_hub
hf download symbex-lab/mlp-fashion --local-dir mlp-fashion
cd mlp-fashion && sha256sum -c SHA256SUMS
```

| Script | What it does |
|---|---|
| `model.py` | the FP32 model and the data both sides share |
| `fashion_symbex.py` / `fashion_tflite.py` | the SYMBEX side (CDT) / the official INT8 side (TFLite) |
| `fashion_sizing.py` | the sizing study: which shape for a binary network |
| `fashion_lowbit.py` | INT8 / INT4 / INT2 with `tools/lowbit` (Brevitas, ESP-NN), the weights-vs-activations ablation |
| `lowbit_study.py` | the SYMBEX x1 / x1.5 / x2 and ternary runs of the low-bit study (and its earlier INT rows) |
| `earlier/` | the earlier INT baselines (`fashion_int4.py`, `int_export.py`: bit planes), their chip table (`lowbit_chip.py`) and the Pareto plot (`pareto.py`): kept so the earlier rows can be reproduced |

From `benchmarks/mlp/mlp_fashion/`, environment `env_bench`.

**Option A -- the same FP32 models (recommended).** The FP32 starting models are published in `models/`.
`model.get_fp32` uses them when present; every result file records the sha256 of the
model it started from (`fp32_sha256`).

| File | Shape | sha256 |
|---|---|---|
| `fashion_mlp.pth` | 784-256-128-10 | `d74f32d30cbf661e2937e46acbe15cd2a1ecbb2a2f57117b8c8bff53abb560d1` |
| `fashion_mlp_128_512.pth` | 784-128-512-10 | `86a2c40513ed4f7f530b72aac9ac8dff12acc9ca9f7142615a26ba98e04ad41a` |
| `fashion_mlp_256_512.pth` | 784-256-512-10 | `e7504e4423d7049ba649f43164bed67cd00fd4d4e59a4db0cd2425df201ca4d2` |
| `fashion_mlp_384_512.pth` | 784-384-512-10 | `fee62a7ab3c33c2720d9123df9e075de17d2d8b080f7d580b9200fcb55dfe56f` |
| `fashion_mlp_512_256.pth` | 784-512-256-10 | `2d87542149f544846e17f4ce64c79f05c2abf48d4f829c1f3ae28d5ae5a626bc` |

**Option B -- everything from scratch.** Delete `models/`: the scripts retrain each FP32 model (30 epochs, about a
minute each). GPU training is not bit-identical across machines, so the FP32 sha256 will differ and the results are
expected to move within the seed noise.

Section 0 (784-128-512-10, labels only, December 9, 2026). Ports: S3 native USB `/dev/ttyACM0` (`--usb`), ESP32
`/dev/ttyUSB0`, Pico 2 `/dev/ttyACM1` (check yours with `ls -l /dev/serial/by-id/`).

```
# PC: binary (3 seeds), INT8 / INT4 / INT2 QAT (3 seeds), TFLite INT8 and FP32
python fashion_sizing.py --shapes 128-512 --seeds 3 --no-distill
python fashion_lowbit.py --shape 128-512 --no-distill
python fashion_tflite.py --shape 128-512
python fashion_tflite.py --shape 128-512 --float

# FP32 and INT8 TFLite on a chip (--board s3 | esp32 | pico2_arm | pico2_riscv; --model-ram: model in RAM)
python fashion_tflite.py --shape 128-512 --float --board s3 --port /dev/ttyACM0 --usb
python fashion_tflite.py --shape 128-512 --board s3 --port /dev/ttyACM0 --usb --model-ram
python fashion_tflite.py --shape 128-512 --board s3 --port /dev/ttyACM0 --usb --model-ram --per-op   # time per layer

# INT8 / INT4 / INT2 on ESP-NN called directly (ESP32s, seed 42)
python fashion_lowbit.py --shape 128-512 --no-distill --chip-only --board s3 --port /dev/ttyACM0 --usb --weights ram

# INT8 ESP-DL (esp-ppq in its own environment, see the docstring of fashion_espdl.py; PC, then each chip)
python fashion_espdl.py --shape 128-512 --ppq-python /path/to/env_espdl/bin/python
python fashion_espdl.py --shape 128-512 --ppq-python /path/to/env_espdl/bin/python --board s3 --port /dev/ttyACM0 --usb --weights both
python fashion_espdl.py --shape 128-512 --ppq-python /path/to/env_espdl/bin/python --board esp32 --port /dev/ttyUSB0

# SYMBEX standard engine (each seed; --weights flash | ram; --popcount lut16 on the Pico 2)
python ../../../tools/chip_test.py runs/sizing/h128_512_s42_nodistill --board s3 --port /dev/ttyACM0 --usb --popcount swar --weights ram

# SYMBEX vertical engine (each seed; --weights ram; --per-layer: time per layer; --first pipe2: the experimental first layer)
python ../../experiments/chip_kernels/mlp_vertical_chip.py runs/sizing/h128_512_s42_nodistill --board s3 --port /dev/ttyACM0
python ../../experiments/chip_kernels/mlp_vertical_chip.py runs/sizing/h128_512_s42 --board s3 --port /dev/ttyACM0 --per-layer --first pipe2
```

Earlier sections:

```
sha256sum models/fashion_mlp*.pth                    # option A: compare with the table

# PC: the FP32 model, TFLite INT8, the low-bit study (both recipes), the sizing study (both recipes)
python fashion_tflite.py
python lowbit_study.py --seeds 3
python lowbit_study.py --seeds 3 --no-distill
python fashion_lowbit.py                             # INT8 / INT4 / INT2 with Brevitas (tools/lowbit), 3 seeds
python fashion_lowbit.py --no-distill
python fashion_sizing.py --shapes 128-512 256-512 384-512 512-256 --seeds 3
python fashion_sizing.py --shapes 128-512 256-512 384-512 512-256 --seeds 3 --no-distill

# ESP32-S3: on its native USB port (/dev/ttyACM0, --usb) or on its UART (/dev/ttyUSB0, without --usb)
python earlier/lowbit_chip.py --board s3 --port /dev/ttyACM0 --usb                     # weights in flash
python earlier/lowbit_chip.py --board s3 --port /dev/ttyACM0 --usb --weights ram
python fashion_lowbit.py --chip-only --board s3 --port /dev/ttyACM0 --usb    # INT8 / INT4 / INT2 on ESP-NN, flash
python fashion_lowbit.py --chip-only --board s3 --port /dev/ttyACM0 --usb --weights ram
python fashion_sizing.py --shapes 128-512 256-512 384-512 512-256 --seeds 3 --measure --board s3 --port /dev/ttyACM0 --usb
python fashion_tflite.py --board s3                                            # INT8 in flash
python fashion_tflite.py --board s3 --model-ram                                # INT8 in RAM
python earlier/fashion_int4.py --bits 8 --epocas 15 --semillas 3 --shape 128-512       # INT8 QAT of the binary-sized MLP
python earlier/fashion_int4.py --bits 8 --epocas 15 --semillas 3 --shape 128-512 --no-distill
python fashion_tflite.py --shape 128-512 --board s3 --port /dev/ttyACM0 --usb  # its TFLite INT8, flash
python fashion_tflite.py --shape 128-512 --board s3 --port /dev/ttyACM0 --usb --model-ram
python ../../../tools/chip_test.py runs/sizing/h128_512_s42 --board s3 --port /dev/ttyACM0 --usb --popcount swar  # minimum RAM
# Raspberry Pi Pico 2 (both cores; also --weights ram); copies of the reports in results/<chip>/
python ../../../tools/chip_test.py runs/sizing/h128_512_s42 --board pico2_riscv --port /dev/ttyACM0 --popcount lut16
python ../../../tools/chip_test.py runs/sizing/h128_512_s42 --board pico2_arm --port /dev/ttyACM0 --popcount lut16
python ../../../tools/chip_test.py runs/symbex_s42 --board pico2_riscv --port /dev/ttyACM0 --popcount lut16   # x1.5; s43, s44
python fashion_tflite.py --shape 128-512 --board pico2_arm --port /dev/ttyACM1      # TFLite INT8 + CMSIS-NN (M33), flash
python fashion_tflite.py --shape 128-512 --board pico2_arm --port /dev/ttyACM1 --model-ram
python fashion_tflite.py --shape 128-512 --board pico2_riscv --port /dev/ttyACM1    # reference kernels (Hazard3)
```

The earlier results (1-bit input, the classic ESP32, the INT baselines of `earlier/fashion_int4.py`, the Pareto plot):

```
python ../../../tools/chip_test.py --kernels --board s3 --popcount swar          # chip profile (once per chip)
python fashion_symbex.py --seeds 3 --input-bits 1 --no-distill --widths 1.5   # fully binary (PC)
python fashion_symbex.py --seeds 3 --input-bits 1 --no-distill --widths 1.5 --board esp32 --weights flash --compare-arithmetic
python fashion_symbex.py --seeds 3 --no-distill                               # 8-bit input, labels only (PC)
python fashion_symbex.py --seeds 3 --board s3 --weights flash --compare-arithmetic
python fashion_symbex.py --seeds 3 --board s3 --weights ram --compare-arithmetic
python fashion_tflite.py --board esp32                                        # TFLite: flash only on the ESP32
python fashion_tflite.py --board s3 --table-only                              # both TFLite tables
python earlier/fashion_int4.py --bits 4 2 --semillas 3 --epocas 15                    # INT PTQ + QAT (PC)
python earlier/pareto.py                                                              # accuracy vs. weight bytes
```

Results land in `results/`, one folder per chip (since December 2026): `pc/` (training, export, integer simulation,
TFLite on the PC), `esp32/`, `s3/`, `pico2_arm/`, `pico2_riscv/` (measured on that board); the file name says the method,
network and seed (`tflite_s3_h128_512_ram.json`, `symbex_h128_512_s42_chip_esp32_swar_flash.json`); tables built from
several runs go to `studies/` (lowbit_study.py, fashion_lowbit.py). Kept as they are: `sizing/` (fashion_sizing.py),
`energy/`, dated checks (`tflite/reproduce_2026-12-09/`) and `earlier/`: the results from before the validation fix or
the current library (the *Earlier results* above), kept for the record. Everything generated goes to `runs/` (`../clean.py` frees the build folders without
touching any result). Measured in October 2026 on an ESP32-S3 (QFN56, rev v0.2), 240 MHz.

## Limitations

- One task; one FP32 model per shape. SYMBEX and the QAT methods with 3 seeds; INT8 TFLite has no training, so no
  seeds.
- The integer models run their requantization with a float multiplier in the simulation (`earlier/fashion_int4.py`); on the
  chip, INT4 / INT2 are checked against their own integer simulation (100 %).
- One board for the current results (ESP32-S3). Energy measured on the classic ESP32 ([ENERGY.md](ENERGY.md): 0.91 vs 10.3 mJ per image, 11×).

## Future work

- **INT4 / INT2 at the binary-sized shape** (`fashion_lowbit.py --shape 128-512 --bits 4 2`), and on the chip.
- **The classic ESP32 and the 1-bit input** again, with the current library and the fixed validation split.
- **The ternary kernel**: one count per word with HAL row functions (today 12-15 ms).
- **Learned input thresholds** for the fully binary network (86.3 % in `experiments`).
- **Energy** on the S3 and the Pico 2 (the classic ESP32 is done: [ENERGY.md](ENERGY.md)).
